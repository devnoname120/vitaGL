/*
 * This file is part of vitaGL
 *
 * Index reordering for the SGX vertex index CAM (HAVE_INDEX_REORDER).
 *
 * Each SGX core keeps the last 12 indices of an indexed draw and skips vertex
 * shading for an index that matches one of them (PS Vita GPU User's Guide,
 * "Vertex Indices and Vertex Input Attributes"). Index lists ordered for a
 * larger LRU cache (desktop or older iOS tools) reuse much less in a window
 * that short, so vertex-heavy scenes shade most vertices several times.
 *
 * For a triangle-list draw from a GL_STATIC_DRAW element buffer, this module
 * builds, once, a copy of the draw's index range with the same triangles
 * (each keeping its own vertex order, so winding is unchanged) in an order
 * that hits the 12-entry window more often, and the draw uses that copy.
 * Only draws whose result cannot depend on the order of their own triangles
 * use it: blending off, stencil test off, depth test on with LESS or LEQUAL
 * (only fragments at exactly equal depth inside one draw could resolve
 * differently).
 *
 * A copy is keyed by the buffer, its current store, the byte offset and the
 * count, and is dropped when the buffer's data changes (glBufferData,
 * glBufferSubData, map, delete). The work is limited per frame; draws wait
 * with their original indices until their turn.
 */
#include "shared.h"
#include <math.h>
#include <stdlib.h>
#if defined(__ARM_NEON__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(HAVE_INDEX_REORDER) || defined(HAVE_CLUSTER_CULL)

#define XXH_INLINE_ALL
#define XXH_NAMESPACE VITAGL_IO_
#define XXH_memcpy vgl_fast_memcpy
#define XXH_memset sceClibMemset
#include "utils/xxhash_utils.h"

#ifdef INDEX_OPT_DUMP_ON
#define INDEX_OPT_DUMP "host0:/bioshock-idx.bin"
#endif
#define IO_SETS 4096u
#define IO_WAYS 4u
#ifdef HAVE_INDEX_REORDER
#define IO_REORDER_MIN_INDICES 12288u
#define IO_REORDER_MAX_INDICES 24576u
#ifdef HAVE_CLUSTER_CULL
#define IO_MIN_INDICES 96
#define IO_CULL_MIN_INDICES 96u
#else
#define IO_MIN_INDICES 12288
#endif
#define IO_FRAME_BUDGET 18000u
#define IO_BYTES_CAP (8u << 20)
#define IO_WINDOW 12u
#else
#define IO_MIN_INDICES 96
#define IO_CULL_MIN_INDICES 96u
#endif

typedef struct {
	const vbo *buf;
	const void *store;
	uint32_t offset, count, last_frame;
#ifdef HAVE_INDEX_REORDER
	uint32_t orig_misses, misses;
	uint16_t *opt; // NULL: kept the original order
#endif
#ifdef HAVE_CLUSTER_CULL
	struct io_cluster *clusters; // over the order the draw uses (opt, else the original)
	uint32_t nclusters;
	const vbo *pos_vbo; // the position source the bounds were computed from
	const void *pos_store;
	uint32_t pos_offset, pos_stride;
	uint8_t cull_tried;
#endif
} io_entry;

static io_entry io_table[IO_SETS][IO_WAYS];
static uint32_t io_bloom[128]; // buffers that may have entries
static uint32_t io_entries;
#ifdef HAVE_INDEX_REORDER
static uint32_t io_bytes, io_budget_frame, io_budget_used, io_model = 0xffffffffu;
static uint32_t io_stats_frame, io_stats[9]; // draws, indices, orig misses, misses, built, kept, no-colour idx, no-depth-write idx, repeat idx
#else
static uint32_t io_stats_frame;
#endif

extern unsigned ml_experiment_knobs2 __attribute__((weak));

static inline uint32_t io_hash_buf(const vbo *buf) {
	return ((uint32_t)buf >> 3) * 2654435761u;
}

static void io_drop(io_entry *e) {
#ifdef HAVE_INDEX_REORDER
	if (e->opt) {
		mark_as_dirty(e->opt);
		io_bytes -= e->count * 2u;
	}
	e->opt = NULL;
#endif
#ifdef HAVE_CLUSTER_CULL
	free(e->clusters);
	e->clusters = NULL;
	e->nclusters = 0;
	e->pos_vbo = NULL;
	e->cull_tried = 0;
#endif
	if (e->buf) {
		if (io_entries)
			io_entries--;
	}
	e->buf = NULL;
}

void vgl_index_opt_invalidate(const vbo *buf) {
	if (!buf || !buf->io_cached)
		return;
	((vbo *)buf)->io_cached = GL_FALSE;
	const uint32_t h = io_hash_buf(buf) >> 20; // 12 bits
	if (!(io_bloom[h >> 5] & (1u << (h & 31))))
		return;
	for (uint32_t s = 0; s < IO_SETS; s++)
		for (uint32_t w = 0; w < IO_WAYS; w++) {
			if (io_table[s][w].buf == buf)
				io_drop(&io_table[s][w]);
#ifdef HAVE_CLUSTER_CULL
			else if (io_table[s][w].pos_vbo == buf) {
				free(io_table[s][w].clusters);
				io_table[s][w].clusters = NULL;
				io_table[s][w].nclusters = 0;
				io_table[s][w].pos_vbo = NULL;
			}
#endif
		}
}

static void io_flush(void) {
	for (uint32_t s = 0; s < IO_SETS; s++)
		for (uint32_t w = 0; w < IO_WAYS; w++)
			if (io_table[s][w].buf)
				io_drop(&io_table[s][w]);
	sceClibMemset(io_bloom, 0, sizeof(io_bloom));
}

// Scratch, grown on demand (only the GL thread gets here)
static int io_in_build;
#ifdef HAVE_INDEX_REORDER
static uint32_t *s_off, *s_stamp, *s_tris;
static uint16_t *s_live, *s_copy;
static uint8_t *s_done;
static uint32_t s_vcap, s_icap;

GLboolean vgl_index_opt_has_entries(void) {
	return (!io_in_build && (io_entries != 0 || s_vcap != 0 || s_icap != 0)) ? GL_TRUE : GL_FALSE;
}

void vgl_index_opt_flush(void) {
	if (io_in_build)
		return;
	io_flush();
	free(s_off); s_off = NULL;
	free(s_stamp); s_stamp = NULL;
	free(s_live); s_live = NULL;
	free(s_tris); s_tris = NULL;
	free(s_copy); s_copy = NULL;
	free(s_done); s_done = NULL;
	s_vcap = 0;
	s_icap = 0;
}
#else
GLboolean vgl_index_opt_has_entries(void) {
	return (!io_in_build && io_entries != 0) ? GL_TRUE : GL_FALSE;
}

void vgl_index_opt_flush(void) {
	if (io_in_build)
		return;
	io_flush();
}
#endif

#ifdef HAVE_INDEX_REORDER

static int io_reserve(uint32_t span, uint32_t count) {
	if (span > s_vcap) {
		free(s_off);
		free(s_stamp);
		free(s_live);
		s_off = malloc((span + 1) * 4);
		s_stamp = malloc(span * 4);
		s_live = malloc(span * 2);
		s_vcap = (s_off && s_stamp && s_live) ? span : 0;
		if (!s_vcap) {
			free(s_off); s_off = NULL;
			free(s_stamp); s_stamp = NULL;
			free(s_live); s_live = NULL;
			return 0;
		}
	}
	if (count > s_icap) {
		free(s_tris);
		free(s_copy);
		free(s_done);
		s_tris = malloc(count * 4);
		s_copy = malloc(count * 2);
		s_done = malloc(count / 3 + 1);
		s_icap = (s_tris && s_copy && s_done) ? count : 0;
		if (!s_icap) {
			free(s_tris); s_tris = NULL;
			free(s_copy); s_copy = NULL;
			free(s_done); s_done = NULL;
			return 0;
		}
	}
	return 1;
}

// Shading misses of an order: fifo 0 = the last IO_WINDOW indices, 1 = a FIFO of the
// last IO_WINDOW shaded vertices. Uses s_stamp (span entries, indices rebased by base).
static uint32_t io_misses(const uint16_t *idx, uint32_t count, uint32_t base, uint32_t span, int fifo) {
	sceClibMemset(s_stamp, 0, span * 4);
	uint32_t now = 0, misses = 0;
	for (uint32_t i = 0; i < count; i++) {
		const uint32_t v = idx[i] - base;
		const int hit = s_stamp[v] && now - s_stamp[v] < IO_WINDOW;
		if (!hit)
			misses++;
		if (!fifo || !hit)
			s_stamp[v] = ++now;
	}
	return misses;
}

// Greedy reorder of whole triangles: next is the not yet emitted triangle around the
// last three triangles' vertices with the fewest misses (ties: the one that finishes
// more vertices), else the first not yet emitted one in the original order.
static uint32_t io_reorder(const uint16_t *in, uint32_t count, uint16_t *out, uint32_t base, uint32_t span, int fifo) {
	const uint32_t n = count / 3;
	sceClibMemset(s_off, 0, (span + 1) * 4);
	for (uint32_t i = 0; i < n * 3; i++)
		s_off[in[i] - base + 1]++;
	for (uint32_t v = 0; v < span; v++) {
		s_live[v] = (uint16_t)(s_off[v + 1] > 0xffff ? 0xffff : s_off[v + 1]);
		s_off[v + 1] += s_off[v];
	}
	// s_stamp as fill cursors
	sceClibMemcpy(s_stamp, s_off, span * 4);
	for (uint32_t t = 0; t < n; t++)
		for (uint32_t k = 0; k < 3; k++)
			s_tris[s_stamp[in[t * 3 + k] - base]++] = t;
	sceClibMemset(s_stamp, 0, span * 4);
	sceClibMemset(s_done, 0, n);

	uint32_t recent[9], nrecent = 0, scan = 0, now = 0, misses = 0;
	for (uint32_t e = 0; e < n; e++) {
		int32_t best = -1, best_score = 0x7fffffff;
		for (uint32_t r = 0; r < nrecent; r++) {
			const uint32_t v = recent[r];
			for (uint32_t j = s_off[v]; j < s_off[v + 1]; j++) {
				const uint32_t t = s_tris[j];
				if (s_done[t])
					continue;
				int32_t score = 0;
				for (uint32_t k = 0; k < 3; k++) {
					const uint32_t u = in[t * 3 + k] - base;
					if (!(s_stamp[u] && now - s_stamp[u] < IO_WINDOW))
						score += 4;
					if (s_live[u] == 1)
						score -= 1;
				}
				if (score < best_score) {
					best_score = score;
					best = (int32_t)t;
				}
			}
		}
		if (best < 0) {
			while (s_done[scan])
				scan++;
			best = (int32_t)scan;
		}
		s_done[best] = 1;
		if (nrecent == 9) {
			for (uint32_t r = 0; r < 6; r++)
				recent[r] = recent[r + 3];
			nrecent = 6;
		}
		for (uint32_t k = 0; k < 3; k++) {
			const uint16_t iv = in[best * 3 + k];
			const uint32_t u = iv - base;
			const int hit = s_stamp[u] && now - s_stamp[u] < IO_WINDOW;
			if (!hit)
				misses++;
			if (!fifo || !hit)
				s_stamp[u] = ++now;
			if (s_live[u])
				s_live[u]--;
			out[e * 3 + k] = iv;
			recent[nrecent++] = u;
		}
	}
	for (uint32_t i = n * 3; i < count; i++)
		out[i] = in[i];
	return misses + (count - n * 3);
}
#endif /* HAVE_INDEX_REORDER */

#ifdef HAVE_CLUSTER_CULL
/* Cluster culling. A built range is cut into clusters of IO_CLUSTER_TRIS consecutive
 * triangles of the order the draw uses, each with a bounding sphere and a normal cone
 * (meshoptimizer's meshlet bounds). At draw time a cluster is skipped when its sphere
 * is entirely outside one of the four side planes of the clip volume, or when back-face
 * culling is on and every triangle of the cluster faces away from the eye: the GPU would
 * shade those vertices and then discard every one of the cluster's triangles. The
 * remaining clusters are drawn as runs of indices with the same state.
 * knobs2 0x40000000 turns it off. */
#define IO_CLUSTER_TRIS 64u
#define IO_RUNS_MAX 256
typedef struct io_cluster {
	float c[3], r;     // bounding sphere
	float axis[3], cosa, sina; // normal cone (half-angle a around axis); cosa <= 0: no cone
	uint32_t first, count; // indices
	uint8_t nbones, bidx[4], has_soft; // GPU-skinned cluster bone set (nbones=255 => >4 bones, uncullable)
} io_cluster;
int32_t vgl_index_opt_runs = -1;
uint32_t vgl_index_opt_run[IO_RUNS_MAX][2];
static uint32_t io_cull_stats[4]; // draws culled-tested, indices in, indices culled, draws fully culled

typedef struct __attribute__((packed)) {
	float c[3];
	float r;
	int8_t axis[3];
	int8_t cosa_q;
} mcl_cluster_disk;

typedef struct __attribute__((packed)) {
	uint64_t hash;
	uint32_t data_offset;
	uint32_t nclusters;
} mcl_table_entry;

static SceUID mcl_fd = -1;
static uint8_t mcl_init_done = 0;
static uint32_t mcl_entry_count = 0;
static mcl_table_entry *mcl_table = NULL;
static uint8_t *mcl_data = NULL;
static uint32_t mcl_data_base = 0;
static uint32_t mcl_data_size = 0;

static void mcl_ensure_open(void) {
	if (mcl_init_done)
		return;
	mcl_init_done = 1;
	static const char *const paths[] = {
		"host0:/loader/mesh-clusters.bin",
		"ux0:data/bioshock/loader/mesh-clusters.bin",
	};
	for (unsigned i = 0; i < 2; i++) {
		SceUID fd = sceIoOpen(paths[i], SCE_O_RDONLY, 0);
		if (fd < 0)
			continue;
		uint32_t hdr[4];
		if (sceIoRead(fd, hdr, sizeof(hdr)) == (int)sizeof(hdr) &&
		    hdr[0] == 0x314C434Du && hdr[1] == 1u &&
		    hdr[2] > 0u && hdr[2] <= 65536u) {
			size_t tbl_sz = (size_t)hdr[2] * sizeof(mcl_table_entry);
			mcl_table_entry *tbl = (mcl_table_entry *)malloc(tbl_sz);
			if (tbl && sceIoRead(fd, tbl, tbl_sz) == (int)tbl_sz) {
				mcl_entry_count = hdr[2];
				mcl_table = tbl;
				mcl_data_base = 16u + (uint32_t)tbl_sz;
				uint32_t dsz = hdr[3];
				if (dsz > 0u && dsz <= (8u << 20)) {
					uint8_t *dbuf = (uint8_t *)malloc(dsz);
					if (dbuf && sceIoRead(fd, dbuf, dsz) == (int)dsz) {
						mcl_data = dbuf;
						mcl_data_size = dsz;
						sceIoClose(fd);
						mcl_fd = -1;
						sceClibPrintf("[mcl] preloaded %u entries (%u KiB) in RAM\n",
						              mcl_entry_count, (unsigned)(dsz >> 10));
						return;
					}
					free(dbuf);
				}
				mcl_fd = fd;
				return;
			}
			free(tbl);
		}
		sceIoClose(fd);
	}
}

static int mcl_try_load_clusters(io_entry *e, const uint16_t *src, uint32_t count, const vgl_io_transform *t) {
	if (!t || !t->vbo || t->vbo->usage != GL_STATIC_DRAW || !t->store || t->stride < 12u || t->components < 3u)
		return 0;
	mcl_ensure_open();
	if ((mcl_data == NULL && mcl_fd < 0) || !mcl_table || mcl_entry_count == 0)
		return 0;
	const uint32_t idxs[3] = { src[0], src[count / 2u], src[count - 1u] };
	float sample_pos[9];
	const uint8_t *base = (const uint8_t *)t->store + t->offset;
	for (int k = 0; k < 3; k++) {
		if (t->offset + idxs[k] * t->stride + 12u > (uint32_t)t->vbo->size)
			return 0;
		vgl_fast_memcpy(&sample_pos[k * 3], base + (size_t)idxs[k] * t->stride, 12u);
	}
	uint64_t h_idx = XXH3_64bits(src, (size_t)count * 2u) ^ ((uint64_t)count * 0x9e3779b97f4a7c15ull);
	uint64_t h = h_idx ^ (XXH3_64bits(sample_pos, sizeof(sample_pos)) * 0xbf58476d1ce4e5b9ull);
	if (!h)
		h = 1ull;

	uint32_t lo = 0, hi = mcl_entry_count;
	const mcl_table_entry *found = NULL;
	while (lo < hi) {
		uint32_t mid = lo + ((hi - lo) >> 1);
		uint64_t mh = mcl_table[mid].hash;
		if (mh == h) {
			found = &mcl_table[mid];
			break;
		} else if (mh < h) {
			lo = mid + 1u;
		} else {
			hi = mid;
		}
	}
	if (!found || found->nclusters == 0 || found->nclusters > 4096u)
		return 0;

	uint32_t nc = found->nclusters;
	mcl_cluster_disk stack_raw[64];
	const mcl_cluster_disk *raw_ro = NULL;
	mcl_cluster_disk *raw = NULL;
	io_cluster *cl = (io_cluster *)malloc((size_t)nc * sizeof(io_cluster));
	if (!cl)
		return 0;
	uint32_t bytes = nc * (uint32_t)sizeof(mcl_cluster_disk);
	if (mcl_data != NULL) {
		if (found->data_offset < mcl_data_base ||
		    (found->data_offset - mcl_data_base) + bytes > mcl_data_size) {
			free(cl);
			return 0;
		}
		raw_ro = (const mcl_cluster_disk *)(mcl_data + (found->data_offset - mcl_data_base));
	} else {
		raw = nc <= 64u ? stack_raw : (mcl_cluster_disk *)malloc(bytes);
		if (!raw) {
			free(cl);
			return 0;
		}
		int r = sceIoPread(mcl_fd, raw, bytes, (SceOff)found->data_offset);
		if (r != (int)bytes) {
			if (raw != stack_raw) free(raw);
			free(cl);
			return 0;
		}
		raw_ro = raw;
	}
	for (uint32_t k = 0; k < nc; k++) {
		io_cluster *c = &cl[k];
		uint32_t first = k * (IO_CLUSTER_TRIS * 3u);
		uint32_t rem = first < count ? count - first : 0u;
		c->first = first;
		c->count = rem > (IO_CLUSTER_TRIS * 3u) ? (IO_CLUSTER_TRIS * 3u) : rem;
		c->c[0] = raw_ro[k].c[0];
		c->c[1] = raw_ro[k].c[1];
		c->c[2] = raw_ro[k].c[2];
		c->r = raw_ro[k].r;
		c->axis[0] = (float)raw_ro[k].axis[0] / 127.0f;
		c->axis[1] = (float)raw_ro[k].axis[1] / 127.0f;
		c->axis[2] = (float)raw_ro[k].axis[2] / 127.0f;
		c->cosa = (float)raw_ro[k].cosa_q / 127.0f;
		c->sina = c->cosa > 0.0f ? sqrtf(fmaxf(0.0f, 1.0f - c->cosa * c->cosa)) : 1.0f;
		c->nbones = 0;
		c->has_soft = 0;
	}
	if (raw && raw != stack_raw)
		free(raw);
	e->clusters = cl;
	e->nclusters = nc;
	e->pos_vbo = t->vbo;
	e->pos_store = t->store;
	e->pos_offset = t->offset;
	e->pos_stride = t->stride;
	if (t->vbo)
		((vbo *)t->vbo)->io_cached = GL_TRUE;
	const uint32_t hb = io_hash_buf(t->vbo) >> 20;
	io_bloom[hb >> 5] |= 1u << (hb & 31);
	return 1;
}

static inline int io_vbo_cacheable(const vgl_io_transform *t) {
	if (!t || !t->vbo || !t->vbo->ptr || t->vbo->mapped)
		return 0;
	if (t->vbo->usage == GL_STATIC_DRAW)
		return 1;
#if defined(HAVE_SCRATCH_MEMORY) && !defined(DISABLE_CIRCULAR_POOL)
	if (t->vbo->scratch)
		return 0;
#endif
	if (!t->bones)
		return 0;
#if !defined(DISABLE_CIRCULAR_POOL) && !defined(CIRCULAR_POOL_SPEEDHACK)
	const uintptr_t p = (uintptr_t)t->vbo->ptr;
	for (int i = 0; i < DISPLAY_MAX_BUFFER_COUNT; i++) {
		if (circular_data_pool[i] && p >= (uintptr_t)circular_data_pool[i] && p < (uintptr_t)circular_data_pool_limit[i])
			return 0;
	}
#endif
	return 1;
}

static void io_clusters(io_entry *e, const uint16_t *order, uint32_t count, uint32_t lo, uint32_t span, const vgl_io_transform *t) {
	if (!io_vbo_cacheable(t) || t->offset + (lo + span - 1) * t->stride + 12u > (uint32_t)t->vbo->size)
		return;
	float *pos = malloc(span * 12u);
	const uint32_t n = count / 3, nc = (n + IO_CLUSTER_TRIS - 1) / IO_CLUSTER_TRIS;
	io_cluster *cl = malloc(nc * sizeof(io_cluster));
	if (!pos || !cl) {
		free(pos);
		free(cl);
		return;
	}
	const uint8_t *base = (const uint8_t *)t->store + t->offset;
	for (uint32_t v = 0; v < span; v++)
		vgl_fast_memcpy(pos + v * 3, base + (lo + v) * t->stride, 12);
	const int scan_bones = (t->bi_store != NULL && t->bw_store != NULL &&
	                        t->bi_offset + (lo + span - 1u) * t->bi_stride + t->bi_components <= t->bi_size &&
	                        t->bw_offset + (lo + span - 1u) * t->bw_stride + 4u <= t->bw_size);
	const uint8_t *bi_base = scan_bones ? ((const uint8_t *)t->bi_store + t->bi_offset) : NULL;
	const uint8_t *bw_base = scan_bones ? ((const uint8_t *)t->bw_store + t->bw_offset) : NULL;
	for (uint32_t k = 0; k < nc; k++) {
		io_cluster *c = &cl[k];
		const uint32_t t0 = k * IO_CLUSTER_TRIS, t1 = t0 + IO_CLUSTER_TRIS < n ? t0 + IO_CLUSTER_TRIS : n;
		c->first = t0 * 3;
		c->count = (t1 - t0) * 3;
		c->nbones = 0;
		c->has_soft = 0;
		if (scan_bones) {
			for (uint32_t i = t0 * 3; i < t1 * 3 && c->nbones != 255u; i++) {
				const uint32_t v = order[i];
				const uint8_t *bi = bi_base + v * t->bi_stride;
				const uint8_t *bw = bw_base + v * t->bw_stride;
				const int rigid = (bw[0] == 255u && bw[1] == 0u && bw[2] == 0u && bw[3] == 0u);
				if (!rigid)
					c->has_soft = 1u;
				const uint32_t ns = rigid ? 1u : 4u;
				for (uint32_t s = 0; s < ns; s++) {
					if (!rigid && bw[s] == 0u)
						continue;
					const uint8_t b = (s < t->bi_components) ? bi[s] : 0u;
					uint8_t found = 0;
					for (uint8_t m = 0; m < c->nbones; m++) {
						if (c->bidx[m] == b) {
							found = 1;
							break;
						}
					}
					if (!found) {
						if (c->nbones < 4u) {
							c->bidx[c->nbones++] = b;
						} else {
							c->nbones = 255u;
							break;
						}
					}
				}
			}
		}
		float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f}, ax[3] = {0, 0, 0};
		for (uint32_t i = t0 * 3; i < t1 * 3; i++) {
			const float *q = pos + (order[i] - lo) * 3;
			for (int a = 0; a < 3; a++) {
				mn[a] = q[a] < mn[a] ? q[a] : mn[a];
				mx[a] = q[a] > mx[a] ? q[a] : mx[a];
			}
		}
		float r2 = 0;
		for (int a = 0; a < 3; a++)
			c->c[a] = (mn[a] + mx[a]) * 0.5f;
		for (uint32_t i = t0 * 3; i < t1 * 3; i++) {
			const float *q = pos + (order[i] - lo) * 3;
			const float dx = q[0] - c->c[0], dy = q[1] - c->c[1], dz = q[2] - c->c[2], d = dx * dx + dy * dy + dz * dz;
			r2 = d > r2 ? d : r2;
		}
		c->r = sqrtf(r2) * 1.0001f + 1e-4f;
		// Cone over the unit normals of the non-degenerate triangles
		float nrm[IO_CLUSTER_TRIS][3];
		uint32_t nn = 0;
		for (uint32_t tr = t0; tr < t1; tr++) {
			const float *a = pos + (order[tr * 3] - lo) * 3, *b = pos + (order[tr * 3 + 1] - lo) * 3, *d = pos + (order[tr * 3 + 2] - lo) * 3;
			const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
			const float x = u[1] * w[2] - u[2] * w[1], y = u[2] * w[0] - u[0] * w[2], z = u[0] * w[1] - u[1] * w[0];
			const float l = sqrtf(x * x + y * y + z * z);
			if (l <= 1e-12f)
				continue; // degenerate: never drawn, no constraint
			nrm[nn][0] = x / l;
			nrm[nn][1] = y / l;
			nrm[nn][2] = z / l;
			ax[0] += nrm[nn][0];
			ax[1] += nrm[nn][1];
			ax[2] += nrm[nn][2];
			nn++;
		}
		const float al = sqrtf(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
		c->cosa = 0.0f;
		c->sina = 1.0f;
		if (nn && al > 1e-6f) {
			float mindp = 1.0f;
			for (int a = 0; a < 3; a++)
				c->axis[a] = ax[a] / al;
			for (uint32_t i = 0; i < nn; i++) {
				const float dp = nrm[i][0] * c->axis[0] + nrm[i][1] * c->axis[1] + nrm[i][2] * c->axis[2];
				mindp = dp < mindp ? dp : mindp;
			}
			if (mindp > 0.1f) { // a little wider than measured
				c->cosa = mindp * 0.999f - 1e-4f;
				c->sina = sqrtf(1.0f - c->cosa * c->cosa);
			}
		}
	}
	free(pos);
	e->clusters = cl;
	e->nclusters = nc;
	e->pos_vbo = t->vbo;
	e->pos_store = t->store;
	e->pos_offset = t->offset;
	e->pos_stride = t->stride;
	if (t->vbo)
		((vbo *)t->vbo)->io_cached = GL_TRUE;
	const uint32_t hb = io_hash_buf(t->vbo) >> 20;
	io_bloom[hb >> 5] |= 1u << (hb & 31);
}

static inline float io_row(const float *m, int i, int j) { return m[j * 4 + i]; } // column-major

/* Fills vgl_index_opt_run for e under the current transform and cull state. */
static void io_cull(const io_entry *e, const vgl_io_transform *t) {
	vgl_index_opt_runs = -1;
	if (!e->clusters || e->nclusters == 0 || t->vbo != e->pos_vbo || t->store != e->pos_store || t->offset != e->pos_offset || t->stride != e->pos_stride)
		return;
	const float *m = t->mvp;
	static uint32_t cache_frame = 0xFFFFFFFFu;
	static float cache_mvp[16];
	static float cache_r[4][4], cache_pl[6][4], cache_pn[6], cache_eye[3];
	static int cache_valid_planes = 0, cache_has_eye = 0, cache_nplanes = 4;
	if (cache_frame != vgl_framecount || memcmp(cache_mvp, m, sizeof(cache_mvp)) != 0) {
		cache_frame = vgl_framecount;
		memcpy(cache_mvp, m, sizeof(cache_mvp));
		for (int i = 0; i < 4; i++)
			for (int j = 0; j < 4; j++)
				cache_r[i][j] = io_row(m, i, j);
		for (int j = 0; j < 4; j++) {
			cache_pl[0][j] = cache_r[3][j] + cache_r[0][j];
			cache_pl[1][j] = cache_r[3][j] - cache_r[0][j];
			cache_pl[2][j] = cache_r[3][j] + cache_r[1][j];
			cache_pl[3][j] = cache_r[3][j] - cache_r[1][j];
			cache_pl[4][j] = cache_r[3][j] + cache_r[2][j];
			cache_pl[5][j] = cache_r[3][j] - cache_r[2][j];
		}
		cache_valid_planes = 1;
		for (int k = 0; k < 4; k++) {
			cache_pn[k] = sqrtf(cache_pl[k][0] * cache_pl[k][0] + cache_pl[k][1] * cache_pl[k][1] + cache_pl[k][2] * cache_pl[k][2]);
			if (!(cache_pn[k] > 0.0f)) {
				cache_valid_planes = 0;
				break;
			}
		}
		cache_nplanes = 4;
		if (cache_valid_planes) {
			cache_pn[4] = sqrtf(cache_pl[4][0] * cache_pl[4][0] + cache_pl[4][1] * cache_pl[4][1] + cache_pl[4][2] * cache_pl[4][2]);
			cache_pn[5] = sqrtf(cache_pl[5][0] * cache_pl[5][0] + cache_pl[5][1] * cache_pl[5][1] + cache_pl[5][2] * cache_pl[5][2]);
			if (cache_pn[4] > 0.0f && cache_pn[5] > 0.0f)
				cache_nplanes = 6;
		}
		cache_has_eye = 0;
		if (cache_valid_planes) {
			// Eye: the object-space point with clip x = y = w = 0 (null vector of rows 0, 1, 3)
			float ev[4];
			const float *a = cache_r[0], *b = cache_r[1], *c = cache_r[3];
			for (int i = 0; i < 4; i++) {
				int col[3], n = 0;
				for (int j = 0; j < 4; j++)
					if (j != i)
						col[n++] = j;
				const int x = col[0], y = col[1], z = col[2];
				const float d = a[x] * (b[y] * c[z] - b[z] * c[y]) - a[y] * (b[x] * c[z] - b[z] * c[x]) + a[z] * (b[x] * c[y] - b[y] * c[x]);
				ev[i] = (i & 1) ? -d : d;
			}
			if (fabsf(ev[3]) > 1e-12f) {
				const float inv_w = 1.0f / ev[3];
				cache_eye[0] = ev[0] * inv_w;
				cache_eye[1] = ev[1] * inv_w;
				cache_eye[2] = ev[2] * inv_w;
				cache_has_eye = 1;
			}
		}
	}
	if (!cache_valid_planes)
		return;
	const float (*r)[4] = cache_r;
	const float (*pl)[4] = cache_pl;
	const float *pn = cache_pn;
	int cone = cull_face_state && (gl_cull_mode == GL_BACK || gl_cull_mode == GL_FRONT) && cache_has_eye;
	const float *eye = cache_eye;
	float sigma = 0.0f;
	if (t->bones)
		cone = 0;
	if (cone) {
		// Screen winding of a test triangle around the first in-front cluster against its object-space facing
		for (uint32_t ck = 0; ck < e->nclusters && sigma == 0.0f; ck++) {
			const io_cluster *cl0 = &e->clusters[ck];
			float c0_buf[3];
			const float *c0 = cl0->c;
			const float s = cl0->r > 1e-3f ? cl0->r : 1.0f;
			if (t->bones) {
				if (cl0->nbones < 1u || cl0->nbones > 4u || cl0->bidx[0] >= t->nbones)
					continue;
				const float *bm0 = t->bones + (uint32_t)cl0->bidx[0] * 12u;
				c0_buf[0] = bm0[0] * c0[0] + bm0[1] * c0[1] + bm0[2] * c0[2] + bm0[3];
				c0_buf[1] = bm0[4] * c0[0] + bm0[5] * c0[1] + bm0[6] * c0[2] + bm0[7];
				c0_buf[2] = bm0[8] * c0[0] + bm0[9] * c0[1] + bm0[10] * c0[2] + bm0[11];
				c0 = c0_buf;
			}
			const float cw = r[3][0] * c0[0] + r[3][1] * c0[1] + r[3][2] * c0[2] + r[3][3];
			if (!(cw > s + 1e-2f))
				continue;
			const float p[3][3] = {{c0[0], c0[1], c0[2]}, {c0[0] + s, c0[1], c0[2]}, {c0[0], c0[1] + s, c0[2]}};
			float h[3][3];
			for (int v = 0; v < 3; v++)
				for (int k = 0; k < 3; k++) {
					const int row = k == 2 ? 3 : k;
					h[v][k] = r[row][0] * p[v][0] + r[row][1] * p[v][1] + r[row][2] * p[v][2] + r[row][3];
				}
			if (h[0][2] > 1e-6f && h[1][2] > 1e-6f && h[2][2] > 1e-6f) {
				const float area = h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1]) - h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0]) +
				                   h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0]);
				const float facing = eye[2] - c0[2]; // normal of the test triangle is +z
				if (fabsf(area) > 1e-20f && fabsf(facing) > 1e-6f)
					sigma = ((area > 0) == (facing > 0)) ? 1.0f : -1.0f;
			}
		}
		// sigma * dot(n, eye - p) > 0: counter-clockwise on screen. Discarded faces:
		// clockwise ones with front CCW and back culling (or the mirrored cases).
		if (sigma != 0) {
			if (gl_front_face == GL_CW)
				sigma = -sigma;
			if (gl_cull_mode == GL_FRONT)
				sigma = -sigma;
		} else
			cone = 0;
	}
	int32_t runs = 0;
	uint32_t culled = 0;
	const int nplanes = cache_nplanes;
#if defined(__ARM_NEON__) || defined(__ARM_NEON)
	const float32x4_t pl_x = {pl[0][0], pl[1][0], pl[2][0], pl[3][0]};
	const float32x4_t pl_y = {pl[0][1], pl[1][1], pl[2][1], pl[3][1]};
	const float32x4_t pl_z = {pl[0][2], pl[1][2], pl[2][2], pl[3][2]};
	const float32x4_t pl_w = {pl[0][3], pl[1][3], pl[2][3], pl[3][3]};
	const float32x4_t pn_v = {pn[0], pn[1], pn[2], pn[3]};
#endif
	const float *bones = t->bones;
	const uint32_t nbones = t->nbones;
	float bone_scale[256];
	uint8_t bone_seen[256];
	uint8_t bone_rot[256];
	if (bones) {
		memset(bone_seen, 0, nbones < 256u ? nbones : 256u);
	}
	for (uint32_t k = 0; k < e->nclusters; k++) {
		const io_cluster *c = &e->clusters[k];
		int out = 0;
		if (!bones) {
#if defined(__ARM_NEON__) || defined(__ARM_NEON)
			{
				float32x4_t d = vmlaq_n_f32(pl_w, pl_x, c->c[0]);
				d = vmlaq_n_f32(d, pl_y, c->c[1]);
				d = vmlaq_n_f32(d, pl_z, c->c[2]);
				const float32x4_t neg_r = vmulq_n_f32(pn_v, -c->r);
				const uint32x4_t cmp = vcltq_f32(d, neg_r);
				const uint32x2_t any2 = vorr_u32(vget_low_u32(cmp), vget_high_u32(cmp));
				out = (vget_lane_u32(any2, 0) | vget_lane_u32(any2, 1)) != 0u;
			}
			if (!out && nplanes == 6) {
				out = (pl[4][0] * c->c[0] + pl[4][1] * c->c[1] + pl[4][2] * c->c[2] + pl[4][3] < -c->r * pn[4]) ||
				      (pl[5][0] * c->c[0] + pl[5][1] * c->c[1] + pl[5][2] * c->c[2] + pl[5][3] < -c->r * pn[5]);
			}
#else
			for (int q = 0; q < nplanes && !out; q++)
				out = pl[q][0] * c->c[0] + pl[q][1] * c->c[1] + pl[q][2] * c->c[2] + pl[q][3] < -c->r * pn[q];
#endif
			if (!out && cone && c->cosa > 0.0f) {
				/* Algebraic equivalent of len * (ct * cosa - st * sina) > r without sqrtf or division:
				 * dot = sigma * dot(d, axis) = len * ct; lhs = dot * cosa - r > 0 and
				 * lhs^2 > (len^2 - dot^2) * sina^2. */
				const float d0 = c->c[0] - eye[0], d1 = c->c[1] - eye[1], d2 = c->c[2] - eye[2];
				const float len2 = d0 * d0 + d1 * d1 + d2 * d2;
				if (len2 > c->r * c->r) {
					const float dot = sigma * (d0 * c->axis[0] + d1 * c->axis[1] + d2 * c->axis[2]);
					const float lhs = dot * c->cosa - c->r;
					if (lhs > 0.0f) {
						const float perp2 = len2 - dot * dot;
						out = perp2 <= 0.0f || lhs * lhs > perp2 * (c->sina * c->sina);
					}
				}
			}
		} else if (c->nbones >= 1u && c->nbones <= 4u) {
			int valid_b = 1;
			for (uint8_t m = 0; m < c->nbones; m++) {
				const uint8_t b = c->bidx[m];
				if ((uint32_t)b >= nbones) {
					valid_b = 0;
					break;
				}
				if (!bone_seen[b]) {
					bone_seen[b] = 1u;
					const float *bm = bones + (uint32_t)b * 12u;
					const float c00 = bm[0], c01 = bm[4], c02 = bm[8];
					const float c10 = bm[1], c11 = bm[5], c12 = bm[9];
					const float c20 = bm[2], c21 = bm[6], c22 = bm[10];
					const float g00 = c00 * c00 + c01 * c01 + c02 * c02;
					const float g11 = c10 * c10 + c11 * c11 + c12 * c12;
					const float g22 = c20 * c20 + c21 * c21 + c22 * c22;
					const float g01 = fabsf(c00 * c10 + c01 * c11 + c02 * c12);
					const float g02 = fabsf(c00 * c20 + c01 * c21 + c02 * c22);
					const float g12 = fabsf(c10 * c20 + c11 * c21 + c12 * c22);
					float s0 = g00 + g01 + g02;
					const float s1 = g11 + g01 + g12;
					const float s2 = g22 + g02 + g12;
					if (s1 > s0) s0 = s1;
					if (s2 > s0) s0 = s2;
					bone_scale[b] = sqrtf(s0 > 0.0f ? s0 : 0.0f) * 1.002f;
					const float det3 = c00 * (c11 * c22 - c12 * c21) - c10 * (c01 * c22 - c02 * c21) + c20 * (c01 * c12 - c02 * c11);
					bone_rot[b] = (fabsf(g00 - 1.0f) < 0.02f && fabsf(g11 - 1.0f) < 0.02f && fabsf(g22 - 1.0f) < 0.02f &&
					               (g01 + g02 + g12) < 0.02f && det3 > 0.95f) ? 1u : 0u;
				}
			}
			if (valid_b) {
				const uint8_t b0 = c->bidx[0];
				const float *bm0 = bones + (uint32_t)b0 * 12u;
				const float cx = c->c[0], cy = c->c[1], cz = c->c[2];
				const float tc0[3] = {
					bm0[0] * cx + bm0[1] * cy + bm0[2] * cz + bm0[3],
					bm0[4] * cx + bm0[5] * cy + bm0[6] * cz + bm0[7],
					bm0[8] * cx + bm0[9] * cy + bm0[10] * cz + bm0[11],
				};
				float tr = c->r * bone_scale[b0];
				for (uint8_t m = 1u; m < c->nbones; m++) {
					const uint8_t bm_i = c->bidx[m];
					const float *bm = bones + (uint32_t)bm_i * 12u;
					const float tx = bm[0] * cx + bm[1] * cy + bm[2] * cz + bm[3] - tc0[0];
					const float ty = bm[4] * cx + bm[5] * cy + bm[6] * cz + bm[7] - tc0[1];
					const float tz = bm[8] * cx + bm[9] * cy + bm[10] * cz + bm[11] - tc0[2];
					const float cand = sqrtf(tx * tx + ty * ty + tz * tz) + c->r * bone_scale[bm_i];
					if (cand > tr) tr = cand;
				}
				if (c->has_soft) {
					tr += 0.008f * (fabsf(tc0[0]) + fabsf(tc0[1]) + fabsf(tc0[2])) + 0.01f;
				}
#if defined(__ARM_NEON__) || defined(__ARM_NEON)
				{
					float32x4_t d = vmlaq_n_f32(pl_w, pl_x, tc0[0]);
					d = vmlaq_n_f32(d, pl_y, tc0[1]);
					d = vmlaq_n_f32(d, pl_z, tc0[2]);
					const float32x4_t neg_r = vmulq_n_f32(pn_v, -tr);
					const uint32x4_t cmp = vcltq_f32(d, neg_r);
					const uint32x2_t any2 = vorr_u32(vget_low_u32(cmp), vget_high_u32(cmp));
					out = (vget_lane_u32(any2, 0) | vget_lane_u32(any2, 1)) != 0u;
				}
				if (!out && nplanes == 6) {
					out = (pl[4][0] * tc0[0] + pl[4][1] * tc0[1] + pl[4][2] * tc0[2] + pl[4][3] < -tr * pn[4]) ||
					      (pl[5][0] * tc0[0] + pl[5][1] * tc0[1] + pl[5][2] * tc0[2] + pl[5][3] < -tr * pn[5]);
				}
#else
				for (int q = 0; q < nplanes && !out; q++)
					out = pl[q][0] * tc0[0] + pl[q][1] * tc0[1] + pl[q][2] * tc0[2] + pl[q][3] < -tr * pn[q];
#endif
				if (!out && cone && c->cosa > 0.0f && c->nbones == 1u && !c->has_soft && bone_rot[b0]) {
					const float ax = bm0[0] * c->axis[0] + bm0[1] * c->axis[1] + bm0[2] * c->axis[2];
					const float ay = bm0[4] * c->axis[0] + bm0[5] * c->axis[1] + bm0[6] * c->axis[2];
					const float az = bm0[8] * c->axis[0] + bm0[9] * c->axis[1] + bm0[10] * c->axis[2];
					const float d0 = tc0[0] - eye[0], d1 = tc0[1] - eye[1], d2 = tc0[2] - eye[2];
					const float len2 = d0 * d0 + d1 * d1 + d2 * d2;
					if (len2 > tr * tr) {
						const float dot = sigma * (d0 * ax + d1 * ay + d2 * az);
						const float lhs = dot * c->cosa - tr;
						if (lhs > 0.0f) {
							const float perp2 = len2 - dot * dot;
							out = perp2 <= 0.0f || lhs * lhs > perp2 * (c->sina * c->sina);
						}
					}
				}
			}
		}
		if (out || !c->count) {
			culled += c->count;
			continue;
		}
		if (runs && vgl_index_opt_run[runs - 1][0] + vgl_index_opt_run[runs - 1][1] == c->first)
			vgl_index_opt_run[runs - 1][1] += c->count;
		else if (runs < IO_RUNS_MAX) {
			vgl_index_opt_run[runs][0] = c->first;
			vgl_index_opt_run[runs][1] = c->count;
			runs++;
		} else
			return; // too fragmented: draw it whole
	}
	io_cull_stats[0]++;
	io_cull_stats[1] += e->count;
	io_cull_stats[2] += culled;
	io_cull_stats[3] += runs == 0;
	vgl_index_opt_runs = culled ? runs : -1;
}
#endif

#ifdef HAVE_INDEX_REORDER
static void io_build_inner(io_entry *e, const uint16_t *src, uint32_t count, int fifo, const void *transform) {
	e->orig_misses = e->misses = count;
	e->opt = NULL;
	if (!io_reserve(0, count))
		return;
	vgl_fast_memcpy(s_copy, src, count * 2);
	uint32_t lo = 0xffff, hi = 0;
	for (uint32_t i = 0; i < count; i++) {
		const uint32_t v = s_copy[i];
		lo = v < lo ? v : lo;
		hi = v > hi ? v : hi;
	}
	const uint32_t span = hi - lo + 1;
	if (!io_reserve(span, count))
		return;
	e->orig_misses = e->misses = io_misses(s_copy, count, lo, span, fifo);
#ifdef INDEX_OPT_DUMP
	{ // diag: every range once, to host0 (count, then the indices)
		static SceUID fd = -1;
		if (fd < 0)
			fd = sceIoOpen(INDEX_OPT_DUMP, SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0666);
		if (fd >= 0) {
			sceIoWrite(fd, &count, 4);
			sceIoWrite(fd, s_copy, count * 2);
		}
	}
#endif
	(void)transform;
	if (io_bytes + count * 2u > IO_BYTES_CAP)
		return;
	uint16_t *out = gpu_alloc_mapped_for_gpu_pools_only(count * 2);
	if (!out)
		return;
	// Built in RAM, then copied in one pass to the GPU-mapped store
	uint16_t *built = malloc(count * 2);
	if (!built) {
		vgl_free(out);
		return;
	}
	const uint32_t misses = io_reorder(s_copy, count, built, lo, span, fifo);
	if (misses >= e->orig_misses) {
		free(built);
		vgl_free(out);
		io_stats[5]++;
		return;
	}
	vgl_fast_memcpy(out, built, count * 2);
	free(built);
	e->misses = misses;
	e->opt = out;
	io_bytes += count * 2u;
	io_stats[4]++;
}

static void io_build(io_entry *e, const uint16_t *src, uint32_t count, int fifo, const void *transform) {
	io_in_build = 1;
	io_build_inner(e, src, count, fifo, transform);
	io_in_build = 0;
}
#endif /* HAVE_INDEX_REORDER */

const uint16_t *vgl_index_opt_lookup(const vbo *buf, uint32_t offset, int32_t count, const uint16_t *src) {
#ifdef INDEX_OPT_DUMP_ON
	{ // diag: one frame in 300, every static triangle draw
		extern uint32_t vgl_index_opt_program_info(uint32_t *vhash, uint32_t *fhash);
		if (vgl_framecount % 300 == 150) {
			uint32_t vh, fh, pr = vgl_index_opt_program_info(&vh, &fh);
			const uint32_t rk = (((uint32_t)buf >> 3) * 2654435761u) ^ (offset * 0x9e3779b1u) ^ ((uint32_t)count * 0x85ebca6bu);
			sceClibPrintf("[index-draw] f %u range %08x count %d prog %u vhash %08x fhash %08x blend %u zfunc %x zw %u cull %u front %x stencil %u tex %u %u %u\n", vgl_framecount, rk, count, pr, vh, fh, blend_state, depth_func, depth_mask_state, cull_face_state, gl_front_face, stencil_test_state, texture_units[0].tex_id[0], texture_units[1].tex_id[0], texture_units[2].tex_id[0]);
		}
	}
#endif
#ifdef HAVE_CLUSTER_CULL
	vgl_index_opt_runs = -1;
#endif
	if (count < IO_MIN_INDICES || buf->usage != GL_STATIC_DRAW || buf->mapped || blend_state || stencil_test_state || !depth_test_state ||
	    (depth_func != SCE_GXM_DEPTH_FUNC_LESS && depth_func != SCE_GXM_DEPTH_FUNC_LESS_EQUAL))
		return src;
	const uint32_t knobs = &ml_experiment_knobs2 ? ml_experiment_knobs2 : 0;
#ifdef HAVE_INDEX_REORDER
	// knobs2 0x10000000: original order; 0x20000000: build for the FIFO model
	const uint32_t model = (knobs >> 28) & 3u;
	if (model != io_model) {
		io_flush();
		io_model = model;
	}
#endif
	if (vgl_framecount - io_stats_frame >= 300) {
#ifdef HAVE_INDEX_REORDER
		if (io_stats[0])
			sceClibPrintf("[index-opt] model %u frames %u draws/f %u idx/f %u misses/f orig %u now %u | built %u kept %u bytes %u | idx/f no-colour %u no-zwrite %u repeat %u\n", model, vgl_framecount - io_stats_frame,
				io_stats[0] / 300, io_stats[1] / 300, io_stats[2] / 300, io_stats[3] / 300, io_stats[4], io_stats[5], io_bytes, io_stats[6] / 300, io_stats[7] / 300, io_stats[8] / 300);
		sceClibMemset(io_stats, 0, sizeof(io_stats));
#endif
#ifdef HAVE_CLUSTER_CULL
		if (io_cull_stats[0])
			sceClibPrintf("[index-cull] draws/f %u idx/f %u culled/f %u whole/f %u\n", io_cull_stats[0] / 300, io_cull_stats[1] / 300, io_cull_stats[2] / 300, io_cull_stats[3] / 300);
		sceClibMemset(io_cull_stats, 0, sizeof(io_cull_stats));
#endif
		io_stats_frame = vgl_framecount;
	}
	const uint32_t h = (io_hash_buf(buf) ^ (offset * 0x9e3779b1u) ^ ((uint32_t)count * 0x85ebca6bu));
	io_entry *set = io_table[(h >> 7) & (IO_SETS - 1)];
	io_entry *e = NULL;
	for (uint32_t w = 0; w < IO_WAYS; w++) {
		io_entry *c = &set[w];
		if (c->buf == buf && c->store == buf->ptr && c->offset == offset && c->count == (uint32_t)count) {
			e = c;
			break;
		}
	}
#ifdef HAVE_CLUSTER_CULL
	static uint32_t mcl_budget_frame = UINT32_MAX;
	static uint32_t mcl_budget_us = 0;
	if (mcl_budget_frame != vgl_framecount) {
		mcl_budget_frame = vgl_framecount;
		mcl_budget_us = 0;
	}
#endif
	if (!e) {
#ifdef HAVE_INDEX_REORDER
		const int do_reorder = ((uint32_t)count >= IO_REORDER_MIN_INDICES && (uint32_t)count <= IO_REORDER_MAX_INDICES);
		if (do_reorder) {
			if (model & 1u)
				return src;
#ifdef HAVE_CLUSTER_CULL
			if (mcl_budget_us >= 800u)
				return src;
#endif
			if (io_budget_frame != vgl_framecount) {
				io_budget_frame = vgl_framecount;
				io_budget_used = 0;
			}
			if (io_budget_used && io_budget_used + (uint32_t)count > IO_FRAME_BUDGET)
				return src;
			io_budget_used += (uint32_t)count;
		}
#ifdef HAVE_CLUSTER_CULL
		else if (mcl_budget_us >= 800u)
			return src;
#endif
#elif defined(HAVE_CLUSTER_CULL)
		if ((uint32_t)count >= IO_CULL_MIN_INDICES && mcl_budget_us >= 800u)
			return src;
#endif
		e = &set[0];
		for (uint32_t w = 0; w < IO_WAYS; w++) {
			if (!set[w].buf) {
				e = &set[w];
				break;
			}
			if (set[w].last_frame < e->last_frame)
				e = &set[w];
		}
		if (e->buf)
			io_drop(e);
		e->buf = buf;
		io_entries++;
		e->store = buf->ptr;
		e->offset = offset;
		e->count = (uint32_t)count;
		((vbo *)buf)->io_cached = GL_TRUE;
		const uint32_t hb = io_hash_buf(buf) >> 20;
		io_bloom[hb >> 5] |= 1u << (hb & 31);
#ifdef HAVE_INDEX_REORDER
		if (do_reorder) {
#ifdef HAVE_CLUSTER_CULL
			uint32_t t0_b = sceKernelGetProcessTimeLow();
#endif
			io_build(e, src, (uint32_t)count, (model >> 1) & 1u, NULL);
#ifdef HAVE_CLUSTER_CULL
			mcl_budget_us += sceKernelGetProcessTimeLow() - t0_b;
#endif
		}
#endif
	}
#ifdef HAVE_CLUSTER_CULL
	if (!e->clusters && !e->cull_tried && e->count >= IO_CULL_MIN_INDICES && mcl_budget_us < 800u) {
		vgl_io_transform t;
		if (vgl_index_opt_transform(&t) && io_vbo_cacheable(&t)) {
			uint32_t t0 = sceKernelGetProcessTimeLow();
			e->cull_tried = 1u;
			io_in_build = 1;
			const uint16_t *ord =
#ifdef HAVE_INDEX_REORDER
				e->opt ? e->opt :
#endif
				src;
			if (t.bones || (ord != src) || !mcl_try_load_clusters(e, src, e->count, &t)) {
				uint32_t lo = 0xffffu, hi = 0u;
				for (uint32_t i = 0; i < e->count; i++) {
					uint32_t v = ord[i];
					if (v < lo) lo = v;
					if (v > hi) hi = v;
				}
				if (lo <= hi)
					io_clusters(e, ord, e->count, lo, hi - lo + 1u, &t);
			}
			io_in_build = 0;
			mcl_budget_us += sceKernelGetProcessTimeLow() - t0;
		}
	}
#endif
#ifdef HAVE_INDEX_REORDER
	if (e->last_frame == vgl_framecount)
		io_stats[8] += (uint32_t)count;
	if (blend_color_mask == SCE_GXM_COLOR_MASK_NONE)
		io_stats[6] += (uint32_t)count;
	if (!depth_mask_state)
		io_stats[7] += (uint32_t)count;
	io_stats[0]++;
	io_stats[1] += (uint32_t)count;
	io_stats[2] += e->orig_misses;
	io_stats[3] += (model & 1u) ? e->orig_misses : e->misses;
#endif
	e->last_frame = vgl_framecount;
#ifdef HAVE_CLUSTER_CULL
	if (e->clusters && e->count >= IO_CULL_MIN_INDICES && !(knobs & 0x40000000u)) {
		vgl_io_transform t;
		if (vgl_index_opt_transform(&t))
			io_cull(e, &t);
	}
#endif
#ifdef HAVE_INDEX_REORDER
	return (model & 1u) || !e->opt ? src : e->opt;
#else
	return src;
#endif
}

#endif
