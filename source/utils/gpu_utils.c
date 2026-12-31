/*
 * This file is part of vitaGL
 * Copyright 2017, 2018, 2019, 2020 Rinnegatamante
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published
 * by the Free Software Foundation, version 3 of the License, or (at your
 * option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

/* 
 * gpu_utils.c:
 * Utilities for GPU usage
 */

#include "../shared.h"
#include <malloc.h>
#ifdef HAVE_DEPTH_TEXTURES
#include "../depth_texture.h"
#endif

#include "texture_swizzler.h"

#ifdef HAVE_TEX_CACHE
#define XXH_STATIC_LINKING_ONLY
#define XXH_NAMESPACE VITAGL_
#include "xxhash_utils.h"
#endif

#define STB_DXT_IMPLEMENTATION
#include "stb_dxt.h"

#ifdef HAVE_TEX_CACHE
uint32_t vgl_tex_cache_freq = 300; // Number of frames prior a texture becomes cacheable if not used
#endif

#define vgl_alloc_attempt(alignment, size, type) \
	res = vgl_memalign(alignment, size, type); \
	if (res) { \
		return res; \
	}

// VRAM usage setting
uint8_t use_vram_for_usse = GL_FALSE;

// Newlib mempool usage setting
GLboolean use_extra_mem = GL_TRUE;

static inline __attribute__((always_inline)) uint64_t morton_1(uint64_t x) {
	x = x & 0x5555555555555555;
	x = (x | (x >> 1)) & 0x3333333333333333;
	x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0F;
	x = (x | (x >> 4)) & 0x00FF00FF00FF00FF;
	x = (x | (x >> 8)) & 0x0000FFFF0000FFFF;
	x = (x | (x >> 16)) & 0xFFFFFFFFFFFFFFFF;
	return x;
}

static inline __attribute__((always_inline)) void d2xy_morton(uint64_t d, uint64_t *x, uint64_t *y) {
	*x = morton_1(d);
	*y = morton_1(d >> 1);
}

static inline __attribute__((always_inline)) void extract_block(const uint8_t *src, int width, uint8_t *block) {
	for (int j = 0; j < 4; j++) {
		vgl_fast_memcpy(&block[j * 4 * 4], src, 16);
		src += width * 4;
	}
}

void dxt_compress(uint8_t *dst, uint8_t *src, int w, int h, int isdxt5) {
	uint8_t block[64];
	int s = MAX(w, h);
	uint32_t num_blocks = (s * s) / 16;
	uint64_t d, offs_x, offs_y;
	for (d = 0; d < num_blocks; d++) {
		d2xy_morton(d, &offs_x, &offs_y);
		if (offs_x * 4 >= h)
			continue;
		if (offs_y * 4 >= w)
			continue;
		extract_block(src + offs_y * 16 + offs_x * w * 16, w, block);
		stb_compress_dxt_block(dst, block, isdxt5, fast_texture_compression ? STB_DXT_NORMAL : STB_DXT_HIGHQUAL);
		dst += isdxt5 ? 16 : 8;
	}
}

// Allocations the pools could not serve and the newlib heap did (totals since start, never decreased)
uint32_t vgl_extra_mem_allocs = 0;
uint32_t vgl_extra_mem_bytes = 0;

// The pools only, without the newlib heap (VGL_MEM_BUDGET is reserved for evictable 2D textures)
static inline __attribute__((always_inline)) void *gpu_alloc_mapped_aligned_for_cpu_pools(size_t alignment, size_t size) {
	void *res;
#ifdef HAVE_CPU_DATA_IN_VRAM
	// CPU-written GPU data (dynamic buffers, the circular vertex pool) in CDRAM first: an
	// application that lends the RAM pool's spare memory to its own CPU heap (BioShock's guest
	// heap) then gets main memory there instead of CDRAM, the slowest memory for the CPU
	vgl_alloc_attempt(alignment, size, VGL_MEM_VRAM)
#endif
	vgl_alloc_attempt(alignment, size, VGL_MEM_RAM)
	vgl_alloc_attempt(alignment, size, VGL_MEM_PHYCONT)
	vgl_alloc_attempt(alignment, size, VGL_MEM_VRAM)
#if defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	vgl_alloc_attempt(alignment, size, VGL_MEM_BUDGET)
#endif
	return res;
}

static inline __attribute__((always_inline)) void *gpu_alloc_mapped_aligned_for_gpu_pools(size_t alignment, size_t size) {
	void *res;
	vgl_alloc_attempt(alignment, size, VGL_MEM_VRAM)
	vgl_alloc_attempt(alignment, size, VGL_MEM_RAM)
	vgl_alloc_attempt(alignment, size, VGL_MEM_PHYCONT)
#if defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	vgl_alloc_attempt(alignment, size, VGL_MEM_BUDGET)
#endif
	return res;
}

#define VGL_TEX_VRAM_CUSHION (3u * 1024u * 1024u)
static inline __attribute__((always_inline)) void *gpu_alloc_mapped_aligned_for_tex_pools(size_t alignment, size_t size) {
	void *res = NULL;
	if (vgl_mem_get_free_space(VGL_MEM_VRAM) >= size + VGL_TEX_VRAM_CUSHION) {
		vgl_alloc_attempt(alignment, size, VGL_MEM_VRAM)
	}
	vgl_alloc_attempt(alignment, size, VGL_MEM_RAM)
	vgl_alloc_attempt(alignment, size, VGL_MEM_PHYCONT)
	vgl_alloc_attempt(alignment, size, VGL_MEM_BUDGET)
	return res;
}

#define VGL_EXTRA_MEM_HEAP_RESERVE (2u * 1024u * 1024u)
#define VGL_EXTRA_MEM_SNAP_STEP (256u * 1024u)
static uint32_t extra_mem_snap_frame = UINT32_MAX;
static size_t extra_mem_snap_used = 0;
static size_t extra_mem_added_since_snap = 0;
static inline void *vgl_extra_mem_alloc(size_t alignment, size_t size) {
	if (!use_extra_mem)
		return NULL;
	size_t total = vgl_mem_get_total_space(VGL_MEM_EXTERNAL);
	if (total > VGL_EXTRA_MEM_HEAP_RESERVE) {
		if (vgl_framecount != extra_mem_snap_frame || extra_mem_added_since_snap >= VGL_EXTRA_MEM_SNAP_STEP) {
			extra_mem_snap_used = (size_t)(uint32_t)mallinfo().uordblks;
			extra_mem_snap_frame = vgl_framecount;
			extra_mem_added_since_snap = 0;
		}
		if (extra_mem_snap_used + extra_mem_added_since_snap + size + VGL_EXTRA_MEM_HEAP_RESERVE > total) {
			if (extra_mem_added_since_snap) {
				extra_mem_snap_used = (size_t)(uint32_t)mallinfo().uordblks;
				extra_mem_snap_frame = vgl_framecount;
				extra_mem_added_since_snap = 0;
			}
			if (extra_mem_snap_used + size + VGL_EXTRA_MEM_HEAP_RESERVE > total)
				return NULL;
		}
	}
	void *res = vgl_memalign(alignment, size, VGL_MEM_EXTERNAL);
	if (res) {
		extra_mem_added_since_snap += size + 32u;
		vgl_extra_mem_allocs++;
		vgl_extra_mem_bytes += size;
	}
	return res;
}

static inline __attribute__((always_inline)) void *gpu_alloc_mapped_aligned_for_cpu_inner(size_t alignment, size_t size) {
	void *res = gpu_alloc_mapped_aligned_for_cpu_pools(alignment, size);
	if (!res)
		res = vgl_extra_mem_alloc(alignment, size);
	return res;
}

void *gpu_alloc_mapped_aligned_for_scratch(size_t alignment, size_t size) {
	return gpu_alloc_mapped_aligned_for_cpu_inner(alignment, size);
}

void *gpu_alloc_mapped_for_gpu_pools_only(size_t size) {
	return gpu_alloc_mapped_aligned_for_gpu_pools(MEM_ALIGNMENT, size);
}

void *gpu_alloc_mapped_for_cpu_pools_only(size_t size) {
	return gpu_alloc_mapped_aligned_for_cpu_pools(MEM_ALIGNMENT, size);
}

static inline __attribute__((always_inline)) void *gpu_alloc_mapped_aligned_for_gpu_inner(size_t alignment, size_t size) {
	void *res = gpu_alloc_mapped_aligned_for_gpu_pools(alignment, size);
	if (!res)
		res = vgl_extra_mem_alloc(alignment, size);
	return res;
}

#ifdef HAVE_TEX_CACHE
#include "tex_lz4.inc"
#include "tex_proxy.inc"
/* No pixels, allocator calls or I/O in this hook. Consumers get a slot id and
 * the exact (offset,size) extent that its disk-only reference enters or leaves.
 * Absent in builds without a measurement consumer. */
void vgl_tex_cache_trace_event(uint32_t op, uint32_t slot, uint64_t where) __attribute__((weak));
static inline void tex_cache_trace_event(uint32_t op, texture *tex) {
    if (vgl_tex_cache_trace_event) vgl_tex_cache_trace_event(op, (uint32_t)(tex-texture_slots), tex->hash);
}
uint32_t vgl_tex_cache_discards = 0;
void vgl_tex_cache_note_discard(texture *tex) {
    tex_cache_trace_event(3, tex);
    vgl_tex_cache_discards++;
}

// Totals since start
uint32_t vgl_tex_cache_short_census[12], vgl_tex_cache_shortfalls = 0, vgl_tex_cache_windows = 0;
void vgl_tex_cache_census(uint32_t out[12]);
static GLboolean tex_cache_eligible(texture *tex, int pass);
uint32_t vgl_tex_cache_evictions = 0, vgl_tex_cache_evicted_kib = 0, vgl_tex_cache_writes = 0;
uint32_t vgl_tex_cache_restores = 0, vgl_tex_cache_restored_kib = 0, vgl_tex_cache_failures = 0;
uint32_t vgl_tex_cache_bad_records = 0; // Records of an earlier session without their data
uint32_t vgl_tex_cache_evict_ms = 0, vgl_tex_cache_restore_ms = 0;
static uint32_t tex_cache_upload_seq = 0;

// A texture just uploaded may still receive its other mip levels: leave the last ones alone
#define TEX_CACHE_RECENT_UPLOADS 8
// Not worth a file
#define TEX_CACHE_MIN_SIZE (16 * 1024)
static uint32_t async_alloc_backoff_until = 0;
static uint32_t async_alloc_backoff_min_size = 0;
static uint32_t tex_win_fail_frame = UINT32_MAX, tex_win_fail_seq = UINT32_MAX, tex_win_fail_min_size = 0;

void vgl_tex_note_2d_ui_draw(texture *tex) {
	if (!tex || tex == &texture_slots[0] || tex->is_ui_tex)
		return;
#ifdef HAVE_BIOSHOCK_RENDERER
	// Its HUD is drawn from buffer objects, depth tested and with DXT atlases of up to 2 MiB:
	// those need one free block to come back, so once evicted the HUD could stay invisible.
	// Two-sided translucent scenery is drawn the same way; TEX_CACHE_UI_FRAMES frees it later
	if (tex->mip_count <= 1)
		tex->is_ui_tex = 1;
#else
	if (depth_test_state && (cur_vao->vertex_attrib_vbo[0] || tex->mip_count > 1))
		return;
	SceGxmTextureFormat fmt = vglGetTexFormat(&tex->gxm_tex);
	// Font pages and menu art may be compressed or single channel: those have no mips and
	// are drawn without depth testing, unlike the scene's textures
	if ((fmt & 0x9F000000u) != SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8 && (depth_test_state || tex->mip_count > 1))
		return;
	uint32_t w = sceGxmTextureGetWidth(&tex->gxm_tex);
	uint32_t h = sceGxmTextureGetHeight(&tex->gxm_tex);
	if (w >= 128u && h >= 128u)
		tex->is_ui_tex = 1;
#endif
}

static void tex_cache_unlink_keep_backoff(texture *tex) {
	if (!tex->prev && !tex->next && vgl_uncached_tex_head != tex)
		return;
	if (tex == vgl_uncached_tex_head)
		vgl_uncached_tex_head = tex->next;
	if (tex == vgl_uncached_tex_tail)
		vgl_uncached_tex_tail = tex->prev;
	if (tex->next)
		tex->next->prev = tex->prev;
	if (tex->prev)
		tex->prev->next = tex->next;
	tex->next = NULL;
	tex->prev = NULL;
}

void vgl_tex_cache_unlink(texture *tex) {
	if (!tex->prev && !tex->next && vgl_uncached_tex_head != tex)
		return;
	async_alloc_backoff_until = 0;
	async_alloc_backoff_min_size = 0;
	tex_win_fail_frame = UINT32_MAX;
	tex_win_fail_min_size = 0;
	tex_cache_unlink_keep_backoff(tex);
}

// (Re)inserts a texture as the newest one in memory
void vgl_tex_cache_link(texture *tex) {
	tex_cache_unlink_keep_backoff(tex);
	tex->upload_frame = vgl_framecount;
	tex->upload_seq = ++tex_cache_upload_seq;
	tex->stored = GL_FALSE;
	tex->prev = vgl_uncached_tex_tail;
	if (tex->prev)
		tex->prev->next = tex;
	else
		vgl_uncached_tex_head = tex;
	tex->next = NULL;
	vgl_uncached_tex_tail = tex;
}

// Storage: one pack file, written at its end only, and one index file with a record per
// stored texture ({content hash, offset << 24 | size}); the index is kept in memory in a
// hash table. Two files however many textures there are: directory operations are slow on
// the memory card and get slower with every file in a directory.
#define TEX_CACHE_MAX_SIZE (16 * 1024 * 1024 - 1) // The record has 24 bits for the size
#define TEX_CACHE_TABLE_SIZE 16384 // Power of two
#define TEX_CACHE_PACK_LIMIT 0x30000000ull // Both files start again at 768 MiB
#define TEX_CACHE_MIN_PACK_HEADROOM (192ull * 1024 * 1024)
#define TEX_CACHE_MIN_SLOT_HEADROOM 3072u
typedef struct {
	uint64_t hash;
	uint64_t where; // offset << 24 | size; 0 = free slot
} tex_cache_record;
static SceUID tex_cache_pack = -1, tex_cache_index = -1;
static uint64_t tex_cache_pack_size = 0, tex_cache_index_size = 0;
static tex_cache_record tex_cache_table[TEX_CACHE_TABLE_SIZE];
static uint32_t tex_cache_table_used = 0;
// Records of an earlier session whose data was not looked at yet
static uint32_t tex_cache_unverified[TEX_CACHE_TABLE_SIZE / 32];
static GLboolean tex_cache_unusable = GL_FALSE;
static uint8_t tex_cache_bounce[128 * 1024] __attribute__((aligned(64)));
static char tex_cache_pack_path[300];

#define TEX_PACK_MAGIC_RAW 0x30574152u /* "RAW0" */
#define TEX_PACK_MAGIC_LZ4 0x345A4C56u /* "VLZ4" */
typedef struct {
	uint32_t magic;
	uint32_t payload;
} tex_pack_hdr;

/* Async low-res proxy + background restore (0=sync exact, 1=16x16 proxy, 2=4x4 proxy). */
#ifndef BIOSHOCK_ASYNC_TEXTURE_PROXY
#define BIOSHOCK_ASYNC_TEXTURE_PROXY 0
#endif
uint8_t vgl_tex_async_mode = (uint8_t)BIOSHOCK_ASYNC_TEXTURE_PROXY;
static GLboolean tex_async_mode_loaded = GL_FALSE;

#define PROXY_MAX_SLOTS 2048u
#define PROXY_SLOT_BYTES 1024u /* 16x16 RGBA8 */
#define PROXY_SLAB_SLOTS 64u   /* 64 KiB per chunked slab */
#define PROXY_NUM_SLABS (PROXY_MAX_SLOTS / PROXY_SLAB_SLOTS)
static uint8_t *proxy_slabs[PROXY_NUM_SLABS];
static uint32_t proxy_bitmap[PROXY_MAX_SLOTS / 32u];

#define ASYNC_Q_CAP 256u
typedef struct {
	uint16_t tex_idx;
	uint32_t gen;
	uint64_t where;
} tex_async_req;

#define ASYNC_READY_CAP 4u
typedef struct {
	uint16_t tex_idx;
	uint32_t gen;
	uint64_t where;
	uint32_t size;
	uint8_t *buf;
} tex_async_ready;

static tex_async_req async_req_q[ASYNC_Q_CAP];
static volatile uint32_t async_req_head = 0, async_req_tail = 0;
static tex_async_ready async_ready_q[ASYNC_READY_CAP];
static volatile uint32_t async_ready_head = 0, async_ready_tail = 0;
static SceUID async_sema = -1, async_thread = -1, async_pack_fd = -1;

void *gpu_alloc_mapped_aligned_for_gpu(size_t alignment, size_t size);
static void *gpu_alloc_mapped_aligned_for_async_tex(size_t alignment, size_t size, GLboolean is_ui_tex);

static void tex_async_load_config(void) {
	if (tex_async_mode_loaded)
		return;
	tex_async_mode_loaded = GL_TRUE;
	SceUID fd = sceIoOpen("ux0:data/bioshock/loader/tex_async.txt", SCE_O_RDONLY, 0);
	if (fd >= 0) {
		char buf[16] = {0};
		int n = sceIoRead(fd, buf, sizeof(buf) - 1);
		sceIoClose(fd);
		if (n > 0 && buf[0] >= '0' && buf[0] <= '2')
			vgl_tex_async_mode = (uint8_t)(buf[0] - '0');
	}
}

static inline uint8_t *proxy_slot_ptr(uint16_t slot) {
	return proxy_slabs[slot / PROXY_SLAB_SLOTS] + (uint32_t)(slot % PROXY_SLAB_SLOTS) * PROXY_SLOT_BYTES;
}

static uint8_t *proxy_alloc_slab(void) {
	/* Allocate permanent 64 KiB proxy slabs from the pre-mapped newlib C heap
	 * (VGL_MEM_EXTERNAL) or VRAM, never VGL_MEM_BUDGET (gl_grown) so grown
	 * extents can always shrink 100% back to OS USER_RW. */
	uint8_t *slab = (uint8_t *)vgl_memalign(4096, PROXY_SLAB_SLOTS * PROXY_SLOT_BYTES, VGL_MEM_EXTERNAL);
	if (!slab)
		slab = (uint8_t *)vgl_memalign(4096, PROXY_SLAB_SLOTS * PROXY_SLOT_BYTES, VGL_MEM_VRAM);
	return slab;
}

static uint16_t proxy_alloc_slot(void) {
	for (uint32_t w = 0; w < PROXY_MAX_SLOTS / 32u; w++) {
		uint32_t inv = ~proxy_bitmap[w];
		if (!inv)
			continue;
		uint32_t bit = (uint32_t)__builtin_ctz(inv);
		uint32_t slot = w * 32u + bit;
		uint32_t slab_idx = slot / PROXY_SLAB_SLOTS;
		if (!proxy_slabs[slab_idx]) {
			/* Non-evicting allocation only: never recurse into vgl_tex_cache_evict. */
			proxy_slabs[slab_idx] = proxy_alloc_slab();
			if (!proxy_slabs[slab_idx])
				return 0xFFFFu;
		}
		proxy_bitmap[w] |= (1u << bit);
		return (uint16_t)slot;
	}
	return 0xFFFFu;
}

static void proxy_free_slot(uint16_t slot) {
	if (slot < PROXY_MAX_SLOTS)
		proxy_bitmap[slot >> 5] &= ~(1u << (slot & 31u));
}

static GLboolean tex_extract_proxy_pixels(texture *tex, uint32_t *tmp_out, uint32_t *dim_out, SceGxmTextureFormat *fmt_out) {
	if (!vgl_tex_async_mode || !tex->data)
		return GL_FALSE;
	SceGxmTextureFormat fmt = vglGetTexFormat(&tex->gxm_tex);
	SceGxmTextureBaseFormat base = (SceGxmTextureBaseFormat)(fmt & 0x9F000000u);
	uint32_t w = sceGxmTextureGetWidth(&tex->gxm_tex);
	uint32_t h = sceGxmTextureGetHeight(&tex->gxm_tex);
	if (w < 8u || h < 8u || (w & (w - 1u)) || (h & (h - 1u)))
		return GL_FALSE;
	GLboolean is_pvrtc4 = (base == SCE_GXM_TEXTURE_BASE_FORMAT_PVRT4BPP);
	GLboolean is_pvrtc2 = (base == SCE_GXM_TEXTURE_BASE_FORMAT_PVRT2BPP && w >= 16u);
	GLboolean is_ubc1 = (base == SCE_GXM_TEXTURE_BASE_FORMAT_UBC1);
	GLboolean is_ubc2 = (base == SCE_GXM_TEXTURE_BASE_FORMAT_UBC2);
	GLboolean is_ubc3 = (base == SCE_GXM_TEXTURE_BASE_FORMAT_UBC3);
	GLboolean is_rgba8 = (base == SCE_GXM_TEXTURE_BASE_FORMAT_U8U8U8U8);
	if (!is_pvrtc4 && !is_pvrtc2 && !is_ubc1 && !is_ubc2 && !is_ubc3 && !is_rgba8)
		return GL_FALSE;
	uint32_t dim = (vgl_tex_async_mode == 2) ? 4u : 16u;
	if (is_pvrtc4) {
		vgl_proxy_from_pvrtc4(tex->data, w, h, tmp_out, dim);
	} else if (is_pvrtc2) {
		vgl_proxy_from_pvrtc2(tex->data, w, h, tmp_out, dim);
	} else if (is_ubc1 || is_ubc2 || is_ubc3) {
		vgl_proxy_from_ubc(tex->data, w, h, is_ubc3 ? 1 : (is_ubc2 ? 2 : 0), tmp_out, dim);
	} else {
		int is_swiz = (sceGxmTextureGetType(&tex->gxm_tex) != SCE_GXM_TEXTURE_LINEAR);
		vgl_proxy_from_rgba8(tex->data, w, h, is_swiz, tmp_out, dim);
	}
	*dim_out = dim;
	*fmt_out = is_rgba8 ? fmt : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
	return GL_TRUE;
}

static GLboolean tex_commit_proxy(texture *tex, const uint32_t *tmp, uint32_t dim, SceGxmTextureFormat proxy_fmt) {
	uint16_t slot = proxy_alloc_slot();
	if (slot == 0xFFFFu)
		return GL_FALSE;
	uint32_t *dst = (uint32_t *)proxy_slot_ptr(slot);
	uint32_t swiz[16 * 16];
	for (uint32_t y = 0; y < dim; y++)
		for (uint32_t x = 0; x < dim; x++)
			swiz[vgl_gxm_morton(x, y, dim, dim)] = tmp[y * dim + x];
	vgl_fast_memcpy(dst, swiz, dim * dim * 4u);
	if (sceGxmTextureInitSwizzled(&tex->proxy_gxm_tex, dst, proxy_fmt, dim, dim, 1u) < 0) {
		proxy_free_slot(slot);
		return GL_FALSE;
	}
	sceGxmTextureSetMinFilter(&tex->proxy_gxm_tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
	sceGxmTextureSetMagFilter(&tex->proxy_gxm_tex, SCE_GXM_TEXTURE_FILTER_LINEAR);
	sceGxmTextureSetMipFilter(&tex->proxy_gxm_tex, SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
	tex->proxy_slot = slot;
	return GL_TRUE;
}

#define TEX_WB_CAP 64u
#define TEX_WB_MAX_BYTES (6u * 1024u * 1024u)
typedef struct {
	uint64_t off;
	uint32_t total;
	uint8_t *buf;
	tex_cache_record rec;
} tex_wb_entry;
static tex_wb_entry tex_wb_q[TEX_WB_CAP];
static volatile uint32_t tex_wb_head = 0, tex_wb_tail = 0, tex_wb_bytes = 0;
static uint32_t tex_wb_stalled = 0;

static SceKernelLwMutexWork tex_wb_mutex, tex_io_mutex;
static uint32_t tex_wb_mutex_state = 0, tex_io_mutex_state = 0;

static void tex_wb_lock(void) {
	if (__atomic_load_n(&tex_wb_mutex_state, __ATOMIC_ACQUIRE) != 2u) {
		uint32_t expected = 0u;
		if (__atomic_compare_exchange_n(&tex_wb_mutex_state, &expected, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
			sceKernelCreateLwMutex(&tex_wb_mutex, "vgl tex wb", 0, 0, NULL);
			__atomic_store_n(&tex_wb_mutex_state, 2u, __ATOMIC_RELEASE);
		} else {
			while (__atomic_load_n(&tex_wb_mutex_state, __ATOMIC_ACQUIRE) != 2u)
				sceKernelDelayThread(10);
		}
	}
	sceKernelLockLwMutex(&tex_wb_mutex, 1, NULL);
}
static void tex_wb_unlock(void) { sceKernelUnlockLwMutex(&tex_wb_mutex, 1); }

static void tex_io_lock(void) {
	if (__atomic_load_n(&tex_io_mutex_state, __ATOMIC_ACQUIRE) != 2u) {
		uint32_t expected = 0u;
		if (__atomic_compare_exchange_n(&tex_io_mutex_state, &expected, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
			sceKernelCreateLwMutex(&tex_io_mutex, "vgl tex io", 0, 0, NULL);
			__atomic_store_n(&tex_io_mutex_state, 2u, __ATOMIC_RELEASE);
		} else {
			while (__atomic_load_n(&tex_io_mutex_state, __ATOMIC_ACQUIRE) != 2u)
				sceKernelDelayThread(10);
		}
	}
	sceKernelLockLwMutex(&tex_io_mutex, 1, NULL);
}
static void tex_io_unlock(void) { sceKernelUnlockLwMutex(&tex_io_mutex, 1); }

static void tex_cache_append_index_locked(tex_cache_record rec);
static void tex_wb_flush_index_worker(void);

static GLboolean tex_wb_has_pending(void) {
	return !__atomic_load_n(&tex_wb_stalled, __ATOMIC_ACQUIRE) &&
		__atomic_load_n(&tex_wb_head, __ATOMIC_ACQUIRE) != __atomic_load_n(&tex_wb_tail, __ATOMIC_RELAXED);
}

static GLboolean tex_wb_try_read(uint64_t where, uint8_t *dst, uint32_t orig_size) {
	uint64_t target_off = where >> 24;
	GLboolean found = GL_FALSE;
	tex_wb_lock();
	uint32_t head = tex_wb_head;
	for (uint32_t i = tex_wb_tail; i != head; i++) {
		tex_wb_entry *e = &tex_wb_q[i & (TEX_WB_CAP - 1u)];
		if (e->off == target_off && e->buf && e->total == (uint32_t)sizeof(tex_pack_hdr) + orig_size) {
			vgl_fast_memcpy(dst, e->buf + sizeof(tex_pack_hdr), orig_size);
			found = GL_TRUE;
			break;
		}
	}
	tex_wb_unlock();
	return found;
}

static void tex_wb_drain_one_worker(void) {
	tex_wb_lock();
	uint32_t tail = tex_wb_tail;
	if (tail == tex_wb_head) {
		tex_wb_unlock();
		return;
	}
	tex_wb_entry e = tex_wb_q[tail & (TEX_WB_CAP - 1u)];
	tex_wb_unlock();

	tex_io_lock();
	if (tex_cache_pack < 0 || !e.buf || !e.total ||
		sceIoPwrite(tex_cache_pack, e.buf, e.total, (SceOff)e.off) != (int)e.total) {
		// Eviction already freed the original allocation. Keep the bounded queue
		// readable via tex_wb_try_read until exit, without spinning on a full card.
		__atomic_store_n(&tex_wb_stalled, 1u, __ATOMIC_RELEASE);
		tex_io_unlock();
		return;
	}
	tex_cache_append_index_locked(e.rec);
	tex_io_unlock();

	tex_wb_lock();
	tex_wb_bytes -= e.total;
	__atomic_store_n(&tex_wb_tail, tail + 1u, __ATOMIC_RELEASE);
	tex_wb_unlock();

	free(e.buf);
}

static GLboolean tex_cache_read_fd(SceUID fd, uint64_t where, uint8_t *dst, uint32_t orig_size,
	GLboolean dst_is_uncached, const volatile uint32_t *gen_ptr, uint32_t expect_gen) {
	if (tex_wb_try_read(where, dst, orig_size))
		return GL_TRUE;
	SceOff off = (SceOff)(where >> 24);
	tex_pack_hdr hdr;
	if (sceIoPread(fd, &hdr, sizeof(hdr), off) != (int)sizeof(hdr))
		return GL_FALSE;
	off += (SceOff)sizeof(hdr);
	if (hdr.magic == TEX_PACK_MAGIC_RAW && hdr.payload == orig_size) {
		for (uint32_t done = 0; done < orig_size;) {
			if (gen_ptr && __atomic_load_n(gen_ptr, __ATOMIC_ACQUIRE) != expect_gen)
				return GL_FALSE;
			if (dst_is_uncached) {
				uint32_t part = orig_size - done < (uint32_t)sizeof(tex_cache_bounce)
					? orig_size - done
					: (uint32_t)sizeof(tex_cache_bounce);
				if (sceIoPread(fd, tex_cache_bounce, part, off + done) != (int)part)
					return GL_FALSE;
				vgl_fast_memcpy(dst + done, tex_cache_bounce, part);
				done += part;
			} else {
				uint32_t part = orig_size - done < 65536u ? orig_size - done : 65536u;
				if (sceIoPread(fd, dst + done, part, off + done) != (int)part)
					return GL_FALSE;
				done += part;
			}
		}
		return GL_TRUE;
	}
	if (hdr.magic == TEX_PACK_MAGIC_LZ4 && hdr.payload > 0 && hdr.payload <= orig_size) {
		uint8_t *comp = (uint8_t *)malloc(hdr.payload);
		if (!comp)
			return GL_FALSE;
		for (uint32_t done = 0; done < hdr.payload;) {
			if (gen_ptr && __atomic_load_n(gen_ptr, __ATOMIC_ACQUIRE) != expect_gen) {
				free(comp);
				return GL_FALSE;
			}
			uint32_t part = hdr.payload - done < 65536u ? hdr.payload - done : 65536u;
			if (sceIoPread(fd, comp + done, part, off + done) != (int)part) {
				free(comp);
				return GL_FALSE;
			}
			done += part;
		}
		uint8_t *dec = dst_is_uncached ? (uint8_t *)malloc(orig_size) : dst;
		if (!dec) {
			free(comp);
			return GL_FALSE;
		}
		uint32_t got = vgl_lz4_decompress_safe(comp, hdr.payload, dec, orig_size);
		free(comp);
		if (got != orig_size) {
			if (dst_is_uncached)
				free(dec);
			return GL_FALSE;
		}
		if (dst_is_uncached) {
			vgl_fast_memcpy(dst, dec, orig_size);
			free(dec);
		}
		return GL_TRUE;
	}
	return GL_FALSE;
}

static uint32_t async_sema_pending = 0;

static int tex_async_worker_main(SceSize args, void *argp) {
	(void)args;
	(void)argp;
	for (;;) {
		sceKernelWaitSema(async_sema, 1, NULL);
		__atomic_store_n(&async_sema_pending, 0u, __ATOMIC_SEQ_CST);
		for (;;) {
			while (tex_wb_has_pending())
				tex_wb_drain_one_worker();
			tex_wb_flush_index_worker();
			uint32_t tail = __atomic_load_n(&async_req_tail, __ATOMIC_RELAXED);
			uint32_t head = __atomic_load_n(&async_req_head, __ATOMIC_ACQUIRE);
			if (tail == head) {
				if (!tex_wb_has_pending())
					break;
				continue;
			}
			tex_async_req req = async_req_q[tail & (ASYNC_Q_CAP - 1u)];
			__atomic_store_n(&async_req_tail, tail + 1u, __ATOMIC_RELEASE);

			if (req.tex_idx >= TEXTURES_NUM)
				continue;
			texture *tex = &texture_slots[req.tex_idx];
			if (__atomic_load_n(&tex->async_gen, __ATOMIC_ACQUIRE) != req.gen)
				continue;
			if (async_pack_fd < 0 && tex_cache_pack_path[0])
				async_pack_fd = sceIoOpen(tex_cache_pack_path, SCE_O_RDONLY, 0);
			if (async_pack_fd < 0) {
				if (__atomic_load_n(&tex->async_gen, __ATOMIC_ACQUIRE) == req.gen) {
					tex->upload_frame = vgl_framecount ? vgl_framecount : 1u;
					__atomic_store_n(&tex->async_state, 1u, __ATOMIC_RELEASE);
				}
				continue;
			}

			uint32_t orig_size = (uint32_t)(req.where & 0xFFFFFFu);
			if (!tex->is_ui_tex && async_alloc_backoff_until && vgl_framecount < async_alloc_backoff_until &&
				orig_size >= async_alloc_backoff_min_size) {
				if (__atomic_load_n(&tex->async_gen, __ATOMIC_ACQUIRE) == req.gen) {
					tex->upload_frame = vgl_framecount ? vgl_framecount : 1u;
					__atomic_store_n(&tex->async_state, 1u, __ATOMIC_RELEASE);
				}
				continue;
			}
			/* Wait if ready queue is full */
			while (__atomic_load_n(&async_ready_head, __ATOMIC_RELAXED) -
				   __atomic_load_n(&async_ready_tail, __ATOMIC_ACQUIRE) >= ASYNC_READY_CAP) {
				if (__atomic_load_n(&tex->async_gen, __ATOMIC_ACQUIRE) != req.gen)
					break;
				sceKernelDelayThread(1000);
			}
			if (__atomic_load_n(&tex->async_gen, __ATOMIC_ACQUIRE) != req.gen)
				continue;

			uint8_t *buf = (uint8_t *)malloc(orig_size);
			if (!buf) {
				if (__atomic_load_n(&tex->async_gen, __ATOMIC_ACQUIRE) == req.gen) {
					tex->upload_frame = vgl_framecount ? vgl_framecount : 1u;
					__atomic_store_n(&tex->async_state, 1u, __ATOMIC_RELEASE);
				}
				continue;
			}
			if (!tex_cache_read_fd(async_pack_fd, req.where, buf, orig_size, GL_FALSE, &tex->async_gen, req.gen)) {
				free(buf);
				if (__atomic_load_n(&tex->async_gen, __ATOMIC_ACQUIRE) == req.gen) {
					tex->upload_frame = vgl_framecount ? vgl_framecount : 1u;
					__atomic_store_n(&tex->async_state, 1u, __ATOMIC_RELEASE);
				}
				continue;
			}
			uint32_t rhead = __atomic_load_n(&async_ready_head, __ATOMIC_RELAXED);
			tex_async_ready *slot = &async_ready_q[rhead & (ASYNC_READY_CAP - 1u)];
			slot->tex_idx = req.tex_idx;
			slot->gen = req.gen;
			slot->where = req.where;
			slot->size = orig_size;
			slot->buf = buf;
			__atomic_store_n(&async_ready_head, rhead + 1u, __ATOMIC_RELEASE);
		}
	}
	return 0;
}

static SceKernelLwMutexWork async_req_mutex;
static uint32_t async_req_mutex_state = 0;

static void async_req_lock(void) {
	if (__atomic_load_n(&async_req_mutex_state, __ATOMIC_ACQUIRE) != 2u) {
		uint32_t expected = 0u;
		if (__atomic_compare_exchange_n(&async_req_mutex_state, &expected, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
			sceKernelCreateLwMutex(&async_req_mutex, "vgl tex async q", 0, 0, NULL);
			__atomic_store_n(&async_req_mutex_state, 2u, __ATOMIC_RELEASE);
		} else {
			while (__atomic_load_n(&async_req_mutex_state, __ATOMIC_ACQUIRE) != 2u)
				sceKernelDelayThread(10);
		}
	}
	sceKernelLockLwMutex(&async_req_mutex, 1, NULL);
}

static void tex_async_ensure_worker(void) {
	if (async_thread >= 0)
		return;
	async_sema = sceKernelCreateSema("vgl-tex-async-sema", 0, 0, ASYNC_Q_CAP, NULL);
	if (async_sema < 0)
		return;
	async_thread = sceKernelCreateThread("vgl-tex-async", tex_async_worker_main, 0x10000100 + 8,
		0x20000, 0, SCE_KERNEL_CPU_MASK_USER_0, NULL);
	if (async_thread >= 0)
		sceKernelStartThread(async_thread, 0, NULL);
}

void vgl_tex_async_request(texture *tex) {
	if (tex->async_state != 1)
		return;
	if (!tex->is_ui_tex) {
		uint32_t orig_size = (uint32_t)(tex->hash & 0xFFFFFFu);
		if (async_alloc_backoff_until && vgl_framecount < async_alloc_backoff_until &&
			orig_size >= async_alloc_backoff_min_size)
			return;
	}
	uint32_t cooldown = tex->is_ui_tex ? 15u : (240u + ((uint32_t)(tex - texture_slots) & 63u));
	if (tex->upload_frame && vgl_framecount >= tex->upload_frame && vgl_framecount - tex->upload_frame < cooldown)
		return;
	async_req_lock();
	if (tex->async_state != 1) {
		sceKernelUnlockLwMutex(&async_req_mutex, 1);
		return;
	}
	tex_async_ensure_worker();
	if (async_thread < 0) {
		sceKernelUnlockLwMutex(&async_req_mutex, 1);
		vgl_tex_cache_restore(tex);
		return;
	}
	uint32_t head = __atomic_load_n(&async_req_head, __ATOMIC_RELAXED);
	uint32_t tail = __atomic_load_n(&async_req_tail, __ATOMIC_ACQUIRE);
	if (head - tail >= ASYNC_Q_CAP) {
		sceKernelUnlockLwMutex(&async_req_mutex, 1);
		return; /* Will re-request on next frame */
	}
	tex_async_req *r = &async_req_q[head & (ASYNC_Q_CAP - 1u)];
	r->tex_idx = (uint16_t)(tex - texture_slots);
	r->gen = tex->async_gen;
	r->where = tex->hash;
	tex->async_state = 2;
	__atomic_store_n(&async_req_head, head + 1u, __ATOMIC_SEQ_CST);
	sceKernelUnlockLwMutex(&async_req_mutex, 1);
	if (__atomic_exchange_n(&async_sema_pending, 1u, __ATOMIC_SEQ_CST) == 0u)
		sceKernelSignalSema(async_sema, 1);
}

void vgl_tex_async_cancel(texture *tex) {
	if (!tex->async_state)
		return;
	__atomic_add_fetch(&tex->async_gen, 1u, __ATOMIC_ACQ_REL);
	if (tex->proxy_slot != 0xFFFFu) {
		proxy_free_slot(tex->proxy_slot);
		tex->proxy_slot = 0xFFFFu;
	}
	tex->async_state = 0;
}

void vgl_tex_async_bind_frag(SceGxmContext *ctx, uint32_t unit, texture *tex) {
	sceGxmTextureSetUAddrMode(&tex->proxy_gxm_tex, sceGxmTextureGetUAddrMode(&tex->gxm_tex));
	sceGxmTextureSetVAddrMode(&tex->proxy_gxm_tex, sceGxmTextureGetVAddrMode(&tex->gxm_tex));
	sceGxmSetFragmentTexture(ctx, unit, &tex->proxy_gxm_tex);
}


static void vgl_tex_async_commit(void) {
	static uint32_t last_commit_frame = UINT32_MAX;
	if (last_commit_frame == vgl_framecount)
		return;
	last_commit_frame = vgl_framecount;
	uint32_t committed_bytes = 0;
	uint32_t committed_count = 0;
	uint32_t frame_commit_start = sceKernelGetProcessTimeLow();
	while (committed_count < 2u && committed_bytes < (512u << 10)) {
		if (committed_count >= 1u && (sceKernelGetProcessTimeLow() - frame_commit_start) >= 3000u)
			break;
		uint32_t tail = __atomic_load_n(&async_ready_tail, __ATOMIC_RELAXED);
		uint32_t head = __atomic_load_n(&async_ready_head, __ATOMIC_ACQUIRE);
		if (tail == head)
			break;
		tex_async_ready item = async_ready_q[tail & (ASYNC_READY_CAP - 1u)];
		__atomic_store_n(&async_ready_tail, tail + 1u, __ATOMIC_RELEASE);

		texture *tex = &texture_slots[item.tex_idx];
		if (__atomic_load_n(&tex->async_gen, __ATOMIC_ACQUIRE) != item.gen || tex->async_state != 2) {
			free(item.buf);
			continue;
		}
		if (!tex->is_ui_tex && async_alloc_backoff_until && vgl_framecount < async_alloc_backoff_until &&
			item.size >= async_alloc_backoff_min_size) {
			free(item.buf);
			tex->upload_frame = vgl_framecount ? vgl_framecount : 1u;
			tex->async_state = 1;
			continue;
		}
		uint32_t start = sceKernelGetProcessTimeLow();
		void *data = gpu_alloc_mapped_aligned_for_async_tex(MEM_ALIGNMENT, item.size, tex->is_ui_tex ? GL_TRUE : GL_FALSE);
		if (!data) {
			uint32_t failed_size = item.size;
			free(item.buf);
			tex->upload_frame = vgl_framecount ? vgl_framecount : 1u;
			tex->async_state = 1; /* Retry on a later frame */
			vgl_tex_cache_failures++;
			vgl_tex_cache_restore_ms += (sceKernelGetProcessTimeLow() - start) / 1000u;
			if (!tex->is_ui_tex) {
				async_alloc_backoff_until = vgl_framecount + 180u;
				if (!async_alloc_backoff_min_size || failed_size < async_alloc_backoff_min_size)
					async_alloc_backoff_min_size = failed_size;
				/* Drain already-read non-UI items of >= failed_size so subsequent swaps don't repeat failed heap walks. */
				for (;;) {
					uint32_t t2 = __atomic_load_n(&async_ready_tail, __ATOMIC_RELAXED);
					uint32_t h2 = __atomic_load_n(&async_ready_head, __ATOMIC_ACQUIRE);
					if (t2 == h2)
						break;
					tex_async_ready *peek = &async_ready_q[t2 & (ASYNC_READY_CAP - 1u)];
					texture *dtex = &texture_slots[peek->tex_idx];
					if (peek->size < failed_size || dtex->is_ui_tex)
						break;
					tex_async_ready drop = *peek;
					__atomic_store_n(&async_ready_tail, t2 + 1u, __ATOMIC_RELEASE);
					free(drop.buf);
					if (__atomic_load_n(&dtex->async_gen, __ATOMIC_ACQUIRE) == drop.gen && dtex->async_state == 2) {
						dtex->upload_frame = vgl_framecount ? vgl_framecount : 1u;
						dtex->async_state = 1;
					}
				}
			}
			break;
		}
		vgl_fast_memcpy(data, item.buf, item.size);
		free(item.buf);
		sceGxmTextureSetData(&tex->gxm_tex, data);
		tex->data = data;
		if (tex->proxy_slot != 0xFFFFu) {
			proxy_free_slot(tex->proxy_slot);
			tex->proxy_slot = 0xFFFFu;
		}
		tex->async_state = 0;
		tex->last_frame = vgl_framecount;
		vgl_tex_cache_link(tex);
		tex->hash = item.where;
		tex->stored = GL_TRUE;
		tex_cache_trace_event(2, tex);
		vgl_tex_cache_restores++;
		vgl_tex_cache_restored_kib += item.size >> 10;
		vgl_tex_cache_restore_ms += (sceKernelGetProcessTimeLow() - start) / 1000;
		committed_bytes += item.size;
		committed_count++;
	}
}

static tex_cache_record *tex_cache_find(uint64_t hash, uint32_t size, GLboolean for_insert) {
	uint32_t slot = (uint32_t)(hash ^ (hash >> 32)) & (TEX_CACHE_TABLE_SIZE - 1);
	for (uint32_t i = 0; i < TEX_CACHE_TABLE_SIZE; i++, slot = (slot + 1) & (TEX_CACHE_TABLE_SIZE - 1)) {
		tex_cache_record *r = &tex_cache_table[slot];
		if (!r->where)
			return for_insert ? r : NULL;
		if (r->hash == hash && (uint32_t)(r->where & 0xFFFFFF) == size)
			return r;
	}
	return NULL;
}

static GLboolean tex_cache_open(void) {
	if (tex_cache_pack >= 0)
		return GL_TRUE;
	if (tex_cache_unusable)
		return GL_FALSE;
	tex_cache_unusable = GL_TRUE;
	char pack_name[300], index_name[300];
	sprintf(pack_name, "%s/textures_v2.pak", vgl_file_cache_path);
	sprintf(index_name, "%s/textures_v2.idx", vgl_file_cache_path);
	tex_async_load_config();
	if (vgl_tex_async_mode && !proxy_slabs[0])
		proxy_slabs[0] = proxy_alloc_slab();
	SceUID pack = sceIoOpen(pack_name, SCE_O_CREAT | SCE_O_RDWR, 0777);
	SceUID index = sceIoOpen(index_name, SCE_O_CREAT | SCE_O_RDWR, 0777);
	if (pack < 0 || index < 0) {
		if (pack >= 0)
			sceIoClose(pack);
		if (index >= 0)
			sceIoClose(index);
		return GL_FALSE;
	}
	SceOff pack_size = sceIoLseek(pack, 0, SCE_SEEK_END);
	SceOff index_size = sceIoLseek(index, 0, SCE_SEEK_END);
	if (pack_size < 0 || index_size < 0 ||
		(uint64_t)pack_size + TEX_CACHE_MIN_PACK_HEADROOM > TEX_CACHE_PACK_LIMIT ||
		(index_size % sizeof(tex_cache_record)) ||
		(uint64_t)index_size / sizeof(tex_cache_record) + TEX_CACHE_MIN_SLOT_HEADROOM > TEX_CACHE_TABLE_SIZE * 3 / 4) {
		// Nearly full, too large, or not ours: start again so this session cannot wedge mid-load
		sceIoClose(pack);
		sceIoClose(index);
		pack = sceIoOpen(pack_name, SCE_O_CREAT | SCE_O_TRUNC | SCE_O_RDWR, 0777);
		index = sceIoOpen(index_name, SCE_O_CREAT | SCE_O_TRUNC | SCE_O_RDWR, 0777);
		if (pack < 0 || index < 0)
			return GL_FALSE;
		pack_size = index_size = 0;
	}
	// Records whose data is fully inside the pack file (a write may have been cut short)
	tex_cache_record chunk[256];
	for (SceOff at = 0; at < index_size;) {
		int got = sceIoPread(index, chunk, sizeof(chunk), at);
		if (got <= 0)
			break;
		for (int i = 0; i < got / (int)sizeof(tex_cache_record); i++) {
			uint32_t size = (uint32_t)(chunk[i].where & 0xFFFFFF);
			if (!size || (chunk[i].where >> 24) + sizeof(tex_pack_hdr) > (uint64_t)pack_size)
				continue;
			tex_cache_record *r = tex_cache_find(chunk[i].hash, size, GL_TRUE);
			if (!r)
				continue;
			// The later record of the same content replaces one found to be bad
			if (!r->where)
				tex_cache_table_used++;
			*r = chunk[i];
			uint32_t at_slot = (uint32_t)(r - tex_cache_table);
			tex_cache_unverified[at_slot / 32] |= 1u << (at_slot % 32);
		}
		at += got;
	}
	tex_cache_pack = pack;
	tex_cache_index = index;
	strcpy(tex_cache_pack_path, pack_name);
	tex_cache_pack_size = (uint64_t)pack_size;
	tex_cache_index_size = (uint64_t)index_size;
	tex_cache_unusable = GL_FALSE;
	return GL_TRUE;
}

#define TEX_IDX_BATCH 32u
static tex_cache_record tex_idx_buf[TEX_IDX_BATCH];
static uint32_t tex_idx_buf_n = 0;
static uint32_t tex_idx_last_flush_frame = 0;
static GLboolean tex_cache_idle = GL_FALSE;
static void tex_async_ensure_worker(void);

static void tex_cache_flush_index_locked(void) {
	if (!tex_idx_buf_n || tex_cache_index < 0)
		return;
	uint32_t bytes = tex_idx_buf_n * (uint32_t)sizeof(tex_cache_record);
	if (sceIoPwrite(tex_cache_index, tex_idx_buf, bytes, (SceOff)tex_cache_index_size) == (int)bytes)
		tex_cache_index_size += bytes;
	tex_idx_buf_n = 0;
	tex_idx_last_flush_frame = vgl_framecount;
}

static void tex_cache_flush_index(void) {
	tex_io_lock();
	tex_cache_flush_index_locked();
	tex_io_unlock();
}

static void tex_wb_flush_index_worker(void) {
	if (tex_idx_buf_n > 0) {
		tex_io_lock();
		tex_cache_flush_index_locked();
		tex_io_unlock();
	}
}

static void tex_cache_append_index_locked(tex_cache_record rec) {
	tex_idx_buf[tex_idx_buf_n++] = rec;
	if (tex_idx_buf_n >= TEX_IDX_BATCH)
		tex_cache_flush_index_locked();
}

// Whether the content of a record is in the pack. After a power cut or a crash the index can
// have records past the end of the pack; the next session writes other textures there, and
// from then on the records look valid. A texture evicted to such a record never came back.
// So the first use of a record of an earlier session compares the header and both ends
static GLboolean tex_cache_record_good(tex_cache_record *r, const void *data, uint32_t size) {
	uint32_t slot = (uint32_t)(r - tex_cache_table), bit = 1u << (slot % 32);
	if (!r->where)
		return GL_FALSE;
	if (!(tex_cache_unverified[slot / 32] & bit))
		return GL_TRUE;
	tex_cache_unverified[slot / 32] &= ~bit; // Good, or about to be replaced
	struct {
		tex_pack_hdr hdr;
		uint8_t data[56];
	} head;
	uint8_t tail[64];
	SceOff off = (SceOff)(r->where >> 24);
	if (size >= sizeof(tail) && sceIoPread(tex_cache_pack, &head, sizeof(head), off) == (int)sizeof(head)) {
		if (head.hdr.magic == TEX_PACK_MAGIC_LZ4 && head.hdr.payload && head.hdr.payload < size)
			return GL_TRUE;
		if (head.hdr.magic == TEX_PACK_MAGIC_RAW && head.hdr.payload == size &&
			!memcmp(head.data, data, sizeof(head.data)) &&
			sceIoPread(tex_cache_pack, tail, sizeof(tail), off + (SceOff)(sizeof(tex_pack_hdr) + size - sizeof(tail))) == (int)sizeof(tail) &&
			!memcmp(tail, (const uint8_t *)data + size - sizeof(tail), sizeof(tail)))
			return GL_TRUE;
	}
	tex_cache_unverified[slot / 32] |= bit; // Until the new copy is written
	vgl_tex_cache_bad_records++;
	return GL_FALSE;
}

// The new copy of a content is written: enter it in the table
static void tex_cache_enter(tex_cache_record *r, tex_cache_record record) {
	uint32_t slot = (uint32_t)(r - tex_cache_table);
	if (!r->where)
		tex_cache_table_used++;
	*r = record;
	tex_cache_unverified[slot / 32] &= ~(1u << (slot % 32));
}

// Stores a block unless one with this content is stored already; where it is, or 0
static uint64_t tex_cache_store(const void *data, uint32_t size, GLboolean compress) {
	if (size > TEX_CACHE_MAX_SIZE || !tex_cache_open())
		return 0;
	if (!tex_cache_idle) {
		uint32_t total = (uint32_t)sizeof(tex_pack_hdr) + size;
		uint8_t *raw_buf = (uint8_t *)malloc(total);
		if (raw_buf) {
			vgl_fast_memcpy(raw_buf + sizeof(tex_pack_hdr), data, size);
			uint64_t hash = XXH3_64bits(raw_buf + sizeof(tex_pack_hdr), size);
			tex_cache_record *r = tex_cache_find(hash, size, GL_TRUE);
			if (!r) {
				free(raw_buf);
				return 0;
			}
			if (tex_cache_record_good(r, raw_buf + sizeof(tex_pack_hdr), size)) {
				free(raw_buf);
				return r->where;
			}
			if (__atomic_load_n(&tex_wb_stalled, __ATOMIC_ACQUIRE) ||
				tex_cache_table_used >= TEX_CACHE_TABLE_SIZE * 3 / 4 || tex_cache_pack_size + total > TEX_CACHE_PACK_LIMIT) {
				free(raw_buf);
				return 0;
			}
			tex_pack_hdr hdr = {TEX_PACK_MAGIC_RAW, size};
			vgl_fast_memcpy(raw_buf, &hdr, sizeof(hdr));
			uint64_t off = tex_cache_pack_size;
			tex_cache_record record = {hash, (off << 24) | size};
			tex_async_ensure_worker();
			tex_wb_lock();
			if (async_thread >= 0 && (tex_wb_head - tex_wb_tail) < TEX_WB_CAP && (tex_wb_bytes + total) <= TEX_WB_MAX_BYTES) {
				uint32_t h = tex_wb_head;
				tex_wb_q[h & (TEX_WB_CAP - 1u)] = (tex_wb_entry){off, total, raw_buf, record};
				tex_wb_bytes += total;
				__atomic_store_n(&tex_wb_head, h + 1u, __ATOMIC_RELEASE);
				tex_wb_unlock();
				if (async_sema >= 0 && __atomic_exchange_n(&async_sema_pending, 1u, __ATOMIC_SEQ_CST) == 0u)
					sceKernelSignalSema(async_sema, 1);
			} else {
				tex_wb_unlock();
				tex_io_lock();
				int ok = (sceIoPwrite(tex_cache_pack, raw_buf, total, (SceOff)off) == (int)total);
				if (ok)
					tex_cache_append_index_locked(record);
				tex_io_unlock();
				free(raw_buf);
				if (!ok)
					return 0;
			}
			tex_cache_enter(r, record);
			tex_cache_pack_size += (uint64_t)((total + 15u) & ~15u);
			vgl_tex_cache_writes++;
			return record.where;
		}
	}
	uint64_t hash = XXH3_64bits(data, size);
	tex_cache_record *r = tex_cache_find(hash, size, GL_TRUE);
	if (!r)
		return 0;
	if (tex_cache_record_good(r, data, size))
		return r->where;
	if (__atomic_load_n(&tex_wb_stalled, __ATOMIC_ACQUIRE) ||
		tex_cache_table_used >= TEX_CACHE_TABLE_SIZE * 3 / 4 || tex_cache_pack_size + size + sizeof(tex_pack_hdr) > TEX_CACHE_PACK_LIMIT)
		return 0;
	tex_pack_hdr hdr = {TEX_PACK_MAGIC_RAW, size};
	uint8_t *staged = NULL;
	const void *payload_ptr = data;
	if (compress && size >= 16384u && size <= (1u << 20)) {
		uint32_t max_out = size - 64u;
		uint8_t *src_cached = (uint8_t *)malloc(size);
		uint8_t *lz4_buf = (uint8_t *)malloc(sizeof(hdr) + max_out);
		if (src_cached && lz4_buf) {
			vgl_fast_memcpy(src_cached, data, size);
			uint32_t csize = vgl_lz4_compress(src_cached, size, lz4_buf + sizeof(hdr), max_out);
			if (csize > 0 && csize + sizeof(tex_pack_hdr) < size) {
				hdr.magic = TEX_PACK_MAGIC_LZ4;
				hdr.payload = csize;
				staged = lz4_buf;
			} else {
				free(lz4_buf);
			}
		} else {
			free(lz4_buf);
		}
		free(src_cached);
	}
	if (!staged) {
		uint8_t *raw_buf = (uint8_t *)malloc(sizeof(hdr) + size);
		if (raw_buf) {
			vgl_fast_memcpy(raw_buf + sizeof(hdr), data, size);
			staged = raw_buf;
		}
	}
	SceOff off = (SceOff)tex_cache_pack_size;
	int ok = 0;
	tex_io_lock();
	if (staged) {
		vgl_fast_memcpy(staged, &hdr, sizeof(hdr));
		uint32_t total = (uint32_t)sizeof(hdr) + hdr.payload;
		ok = (sceIoPwrite(tex_cache_pack, staged, total, off) == (int)total);
		free(staged);
	} else {
		ok = (sceIoPwrite(tex_cache_pack, &hdr, sizeof(hdr), off) == (int)sizeof(hdr) &&
			sceIoPwrite(tex_cache_pack, payload_ptr, hdr.payload, off + (SceOff)sizeof(hdr)) == (int)hdr.payload);
	}
	if (!ok) {
		tex_io_unlock();
		return 0;
	}
	tex_cache_record record = {hash, tex_cache_pack_size << 24 | size};
	tex_cache_enter(r, record);
	tex_cache_pack_size += (uint64_t)((sizeof(hdr) + hdr.payload + 15u) & ~15u);
	vgl_tex_cache_writes++;
	tex_cache_append_index_locked(record);
	tex_io_unlock();
	return record.where;
}

// pass 0: never drawn since its upload; then not drawn for vgl_tex_cache_freq frames, for a
// fifth of that, and last for more frames than the purge delay (nothing queued reads it):
// an application that draws with every texture once after a load would otherwise need
// them all in memory for vgl_tex_cache_freq frames
// Pass 4 only while the GPU is known idle (vgl_tex_cache_idle_begin): every draw submitted
// so far has completed, so any texture may go whenever it was drawn last.
// write_cb is only the upload's format conversion: it says nothing about the memory
#define TEX_CACHE_PASSES 5
// How long a UI texture that is no longer drawn keeps its protection
#define TEX_CACHE_UI_FRAMES 1800u
#if defined(HAVE_BIOSHOCK_RENDERER) && defined(HAVE_CUSTOM_HEAP) && defined(HAVE_GC_BEFORE_EXTRA_MEM)
static GLboolean tex_has_home(const texture *tex);
#else
#define tex_has_home(tex) GL_FALSE
#endif
static GLboolean tex_cache_eligible(texture *tex, int pass) {
	if (tex == &texture_slots[0] || tex_has_home(tex))
		return GL_FALSE;
	if (!tex->data || tex->status != TEX_VALID || tex->ref_counter || tex->palette_data || tex->faces_counter || tex->dirty)
		return GL_FALSE;
	if (pass < 4 && tex->is_ui_tex) {
#ifdef HAVE_BIOSHOCK_RENDERER
		if (tex->last_frame >= OBJ_CACHED || vgl_framecount - tex->last_frame <= TEX_CACHE_UI_FRAMES)
#endif
			return GL_FALSE;
	}
	if (pass == 4) {
		if (!tex_cache_idle || tex->last_frame >= OBJ_CACHED)
			return GL_FALSE;
	} else if (pass == 0) {
		if (tex->last_frame != OBJ_NOT_USED || tex_cache_upload_seq - tex->upload_seq < TEX_CACHE_RECENT_UPLOADS)
			return GL_FALSE;
	} else {
		uint32_t frames = pass == 1 ? vgl_tex_cache_freq : pass == 2 ? vgl_tex_cache_freq / 5 : FRAME_PURGE_FREQ + 1;
		if (frames < FRAME_PURGE_FREQ + 1)
			frames = FRAME_PURGE_FREQ + 1;
		if (tex->last_frame >= OBJ_CACHED || vgl_framecount - tex->last_frame <= frames)
			return GL_FALSE;
	}
#ifdef HAVE_DEPTH_TEXTURES
	if (vgl_is_depth_texture(tex))
		return GL_FALSE;
#endif
	// Memory of the application (vglOverloadTexDataPointer), or a pointer inside another
	// allocation, is not ours to free
	if (!vgl_mem_block_usable(tex->data))
		return GL_FALSE;
	return GL_TRUE;
}

// Cache every mip level before releasing the texture. On success return
// the allocation size. A restore can take the exact block instead of freeing it.
static uint32_t tex_cache_evict_block(texture *tex, GLboolean reuse) {
	vgl_transfer_wait();
	uint32_t size = vgl_malloc_usable_size(tex->data);
	if (size < TEX_CACHE_MIN_SIZE)
		return 0;
	SceGxmTextureFormat fmt = vglGetTexFormat(&tex->gxm_tex);
	GLboolean is_uncompressed = !(fmt >= SCE_GXM_TEXTURE_BASE_FORMAT_PVRT2BPP && fmt <= SCE_GXM_TEXTURE_BASE_FORMAT_UBC3);
	// Unchanged since it was read back: nothing to hash or write
	uint64_t where = tex->stored && (uint32_t)(tex->hash & 0xFFFFFF) == size ? tex->hash : tex_cache_store(tex->data, size, is_uncompressed);
	if (!where) {
		vgl_tex_cache_failures++;
		return 0;
	}
	tex_cache_unlink_keep_backoff(tex);
	uint32_t proxy_tmp[16 * 16];
	uint32_t proxy_dim = 0;
	SceGxmTextureFormat proxy_fmt = 0;
	GLboolean want_proxy = tex_extract_proxy_pixels(tex, proxy_tmp, &proxy_dim, &proxy_fmt);
	// Never drawn, or not for more frames than the purge delay: no queued draw reads it
	if (!reuse)
		vgl_free(tex->data);
	tex->data = (void *)1;
	GLboolean has_proxy = want_proxy && tex_commit_proxy(tex, proxy_tmp, proxy_dim, proxy_fmt);
	{
		extern void *vgl_mem_vram_base(void);
		void *safe_base = (texture_slots[0].status == TEX_VALID && (uintptr_t)texture_slots[0].data > 1u)
			? vglGetTexData(&texture_slots[0].gxm_tex)
			: vgl_mem_vram_base();
		if (safe_base)
			sceGxmTextureSetData(&tex->gxm_tex, safe_base);
	}
	tex->hash = where;
	tex->last_frame = OBJ_CACHED;
	tex->upload_frame = 0;
	__atomic_add_fetch(&tex->async_gen, 1u, __ATOMIC_ACQ_REL);
	if (has_proxy) {
		tex->async_state = 1;
	} else {
		tex->proxy_slot = 0xFFFFu;
		tex->async_state = 0;
	}
	tex_cache_trace_event(1, tex);
	vgl_tex_cache_evictions++;
	vgl_tex_cache_evicted_kib += size >> 10;
	return size;
}

static uint32_t tex_cache_evict_one(texture *tex) {
	return tex_cache_evict_block(tex, GL_FALSE);
}

static uint32_t tex_cache_empty_frame = UINT32_MAX, tex_cache_empty_seq = UINT32_MAX;

uint32_t vgl_tex_cache_evict(uint32_t bytes) {
	if (!tex_cache_idle && vgl_framecount == tex_cache_empty_frame && tex_cache_upload_seq == tex_cache_empty_seq)
		return 0;
	uint32_t freed = 0;
	uint32_t start = sceKernelGetProcessTimeLow();
	for (int pass = 0; pass < TEX_CACHE_PASSES && freed < bytes; pass++) {
		for (int stored_only = 1; stored_only >= 0 && freed < bytes; stored_only--) {
			texture *tex = vgl_uncached_tex_head;
			while (tex && freed < bytes) {
				texture *next = tex->next;
				if ((!stored_only || tex->stored) && tex_cache_eligible(tex, pass))
					freed += tex_cache_evict_one(tex);
				tex = next;
			}
		}
	}
	if (freed)
		vgl_tex_cache_evict_ms += (sceKernelGetProcessTimeLow() - start) / 1000;
	// Fell short: where the rest of the texture memory is, for the application's diagnostics
	if (freed < bytes) {
		if (!freed && !tex_cache_idle) {
			tex_cache_empty_frame = vgl_framecount;
			tex_cache_empty_seq = tex_cache_upload_seq;
		}
		static uint32_t last_short_census_frame = UINT32_MAX;
		if (tex_cache_idle || last_short_census_frame == UINT32_MAX || vgl_framecount - last_short_census_frame >= 60u) {
			vgl_tex_cache_census(vgl_tex_cache_short_census);
			vgl_tex_cache_short_census[9] = bytes >> 10;
			vgl_tex_cache_short_census[10] = freed >> 10;
			last_short_census_frame = vgl_framecount;
		}
		vgl_tex_cache_shortfalls++;
	}
	return freed;
}

static uint32_t vgl_tex_cache_evict_stored_only(uint32_t bytes) {
	uint32_t freed = 0;
	uint32_t start = sceKernelGetProcessTimeLow();
	for (int pass = 0; pass < TEX_CACHE_PASSES && freed < bytes; pass++) {
		texture *tex = vgl_uncached_tex_head;
		while (tex && freed < bytes) {
			texture *next = tex->next;
			if (tex->stored && tex_cache_eligible(tex, pass))
				freed += tex_cache_evict_one(tex);
			tex = next;
		}
	}
	if (freed)
		vgl_tex_cache_evict_ms += (sceKernelGetProcessTimeLow() - start) / 1000;
	return freed;
}

uint32_t vgl_tex_cache_evict_grown(void) {
	uint32_t freed = 0;
	uint32_t start = sceKernelGetProcessTimeLow();
	int first_pass = 0;
	for (int pass = first_pass; pass < TEX_CACHE_PASSES; pass++) {
		texture *tex = vgl_uncached_tex_head;
		while (tex) {
			texture *next = tex->next;
			if (tex->data && vgl_mem_get_type_by_addr(tex->data) == VGL_MEM_BUDGET && tex_cache_eligible(tex, pass))
				freed += tex_cache_evict_one(tex);
			tex = next;
		}
	}
	if (freed)
		vgl_tex_cache_evict_ms += (sceKernelGetProcessTimeLow() - start) / 1000;
	return freed;
}

// For a caller outside any GL call (holding whatever lock serializes the application's GL
// calls): ends the current scene and waits for the GPU, as glFinish, so that every texture
// may be evicted until vgl_tex_cache_idle_end
void vgl_finish_for_tex_cache(void);
void vgl_gc_drain_after_finish(void);
void vgl_tex_cache_idle_begin(void) {
	vgl_finish_for_tex_cache();
#if defined(HAVE_INDEX_REORDER) || defined(HAVE_CLUSTER_CULL)
	vgl_index_opt_flush();
#endif
	vgl_gc_drain_after_finish();
	tex_cache_idle = GL_TRUE;
	async_alloc_backoff_until = 0;
	async_alloc_backoff_min_size = 0;
	tex_win_fail_frame = UINT32_MAX;
	tex_win_fail_min_size = 0;
}
void vgl_tex_cache_idle_end(void) {
	tex_cache_idle = GL_FALSE;
	tex_cache_flush_index();
}

// Room for one contiguous allocation of the application in a pool (vgl_mem_walk): the window
// of at least `size` bytes made only of free blocks and of textures that may be evicted now,
// with the fewest texture bytes in it; those textures are evicted. Returns the bytes evicted,
// or UINT32_MAX when no such window exists. dry_run only measures
typedef struct {
	uintptr_t base;
	texture *tex;
} tex_cache_addr;
static tex_cache_addr tex_cache_addrs[TEXTURES_NUM];
static int tex_cache_addr_count;
static int tex_cache_addr_cmp(const void *a, const void *b) {
	uintptr_t x = ((const tex_cache_addr *)a)->base, y = ((const tex_cache_addr *)b)->base;
	return x < y ? -1 : x > y;
}
static texture *tex_cache_at(uintptr_t base) {
	int lo = 0, hi = tex_cache_addr_count - 1;
	while (lo <= hi) {
		int mid = (lo + hi) / 2;
		if (tex_cache_addrs[mid].base == base)
			return tex_cache_addrs[mid].tex;
		if (tex_cache_addrs[mid].base < base)
			lo = mid + 1;
		else
			hi = mid - 1;
	}
	return NULL;
}
#define TEX_CACHE_RUN_BLOCKS 4096
typedef struct {
	uint32_t need, min_cost, best_evict, run_len, run_evict;
	uint64_t best_cost, run_cost;
	uintptr_t best_lo, best_hi;
	int head, count; // ring of the current window's blocks
	uintptr_t base[TEX_CACHE_RUN_BLOCKS];
	uint32_t size[TEX_CACHE_RUN_BLOCKS], evict[TEX_CACHE_RUN_BLOCKS];
	uint64_t cost[TEX_CACHE_RUN_BLOCKS];
} tex_cache_window;
static tex_cache_window tex_cache_win;
static void tex_cache_window_reset(void *ctx) {
	tex_cache_window *w = (tex_cache_window *)ctx;
	w->head = w->count = 0;
	w->run_len = w->run_evict = 0;
	w->run_cost = 0;
}
static void tex_cache_window_block(void *ctx, uintptr_t base, uint32_t size, GLboolean used) {
	tex_cache_window *w = (tex_cache_window *)ctx;
	uint32_t evict = 0;
	uint64_t cost = 0;
	if (used) {
		texture *tex = tex_cache_at(base);
		if (!tex) {
			tex_cache_window_reset(w);
			return;
		}
		evict = size;
		/* Never prefer recently-drawn on-screen textures (e.g. held weapon) over cold textures,
		 * even when tex->stored == GL_TRUE (prevents evict -> 16x16 gray proxy -> restore blinking). */
		if (tex->last_frame < OBJ_CACHED && (vgl_framecount - tex->last_frame) <= 30u)
			cost = (uint64_t)size * 64ull;
		else if (tex->last_frame < OBJ_CACHED && (vgl_framecount - tex->last_frame) <= 120u)
			cost = (uint64_t)size * 16ull;
		else
			cost = tex->stored ? (uint64_t)size : ((uint64_t)size * 8ull);
	}
	if (w->count == TEX_CACHE_RUN_BLOCKS) { // Too many blocks: drop the oldest
		w->run_len -= w->size[w->head];
		w->run_evict -= w->evict[w->head];
		w->run_cost -= w->cost[w->head];
		w->head = (w->head + 1) % TEX_CACHE_RUN_BLOCKS;
		w->count--;
	}
	int i = (w->head + w->count) % TEX_CACHE_RUN_BLOCKS;
	w->base[i] = base;
	w->size[i] = size;
	w->evict[i] = evict;
	w->cost[i] = cost;
	w->count++;
	w->run_len += size;
	w->run_evict += evict;
	w->run_cost += cost;
	// Shortest window ending here that is still large enough
	while (w->count > 1 && w->run_len - w->size[w->head] >= w->need &&
	       (!w->min_cost || w->run_evict - w->evict[w->head] >= w->min_cost)) {
		w->run_len -= w->size[w->head];
		w->run_evict -= w->evict[w->head];
		w->run_cost -= w->cost[w->head];
		w->head = (w->head + 1) % TEX_CACHE_RUN_BLOCKS;
		w->count--;
	}
	if (w->run_len >= w->need && w->run_evict >= w->min_cost && w->run_cost < w->best_cost) {
		w->best_cost = w->run_cost;
		w->best_evict = w->run_evict;
		w->best_lo = w->base[w->head];
		w->best_hi = base + size;
	}
}
static uint32_t vgl_tex_cache_make_room_opts(vglMemType type, uint32_t size, uint32_t min_cost, GLboolean dry_run, GLboolean stored_only) {
	if (!tex_cache_idle && vgl_framecount == tex_cache_empty_frame && tex_cache_upload_seq == tex_cache_empty_seq)
		return UINT32_MAX;
	if (!vgl_mem_get_total_space(type))
		return UINT32_MAX;
	tex_cache_addr_count = 0;
	for (texture *tex = vgl_uncached_tex_head; tex; tex = tex->next) {
		if (stored_only && !tex->stored)
			continue;
		if (vgl_mem_get_type_by_addr(tex->data) != type || vgl_mem_block_usable(tex->data) < TEX_CACHE_MIN_SIZE)
			continue;
		if (!tex_cache_eligible(tex, 0) && !tex_cache_eligible(tex, 3))
			continue;
		tex_cache_addrs[tex_cache_addr_count].base = (uintptr_t)tex->data - 4; // custom heap block header
		tex_cache_addrs[tex_cache_addr_count++].tex = tex;
	}
	if (!tex_cache_addr_count && tex_cache_idle) {
		for (texture *tex = vgl_uncached_tex_head; tex; tex = tex->next) {
			if (stored_only && !tex->stored)
				continue;
			if (vgl_mem_get_type_by_addr(tex->data) != type || vgl_mem_block_usable(tex->data) < TEX_CACHE_MIN_SIZE)
				continue;
			if (!tex_cache_eligible(tex, 4))
				continue;
			tex_cache_addrs[tex_cache_addr_count].base = (uintptr_t)tex->data - 4; // custom heap block header
			tex_cache_addrs[tex_cache_addr_count++].tex = tex;
		}
	}
	if (!tex_cache_addr_count)
		return UINT32_MAX;
	qsort(tex_cache_addrs, tex_cache_addr_count, sizeof(tex_cache_addr), tex_cache_addr_cmp);
	tex_cache_window *w = &tex_cache_win;
	w->need = size + 4096 + 16; // alignment and the block's header and footer
	w->min_cost = min_cost;
	w->best_cost = UINT64_MAX;
	w->best_evict = UINT32_MAX;
	tex_cache_window_reset(w);
	vgl_mem_walk(type, tex_cache_window_block, tex_cache_window_reset, w);
	if (w->best_cost == UINT64_MAX && tex_cache_idle) {
		uint32_t cold_count = tex_cache_addr_count;
		for (texture *tex = vgl_uncached_tex_head; tex; tex = tex->next) {
			if (stored_only && !tex->stored)
				continue;
			if (vgl_mem_get_type_by_addr(tex->data) != type || vgl_mem_block_usable(tex->data) < TEX_CACHE_MIN_SIZE)
				continue;
			if (tex_cache_eligible(tex, 0) || tex_cache_eligible(tex, 3) || !tex_cache_eligible(tex, 4))
				continue;
			tex_cache_addrs[tex_cache_addr_count].base = (uintptr_t)tex->data - 4;
			tex_cache_addrs[tex_cache_addr_count++].tex = tex;
		}
		if (tex_cache_addr_count > cold_count) {
			qsort(tex_cache_addrs, tex_cache_addr_count, sizeof(tex_cache_addr), tex_cache_addr_cmp);
			tex_cache_window_reset(w);
			vgl_mem_walk(type, tex_cache_window_block, tex_cache_window_reset, w);
		}
	}
	if (w->best_cost == UINT64_MAX || dry_run || !w->best_evict)
		return w->best_evict;
	uint32_t freed = 0, start = sceKernelGetProcessTimeLow();
	for (int i = 0; i < tex_cache_addr_count; i++)
		if (tex_cache_addrs[i].base >= w->best_lo && tex_cache_addrs[i].base < w->best_hi)
			freed += tex_cache_evict_one(tex_cache_addrs[i].tex);
	vgl_tex_cache_evict_ms += (sceKernelGetProcessTimeLow() - start) / 1000;
	vgl_tex_cache_windows++;
	return freed;
}
static uint32_t vgl_tex_cache_make_room_min_cost(vglMemType type, uint32_t size, uint32_t min_cost, GLboolean dry_run) {
	return vgl_tex_cache_make_room_opts(type, size, min_cost, dry_run, GL_FALSE);
}
uint32_t vgl_tex_cache_make_room(vglMemType type, uint32_t size, GLboolean dry_run) {
	return vgl_tex_cache_make_room_min_cost(type, size, 0, dry_run);
}
static inline uint32_t tex_win_min_cost(vglMemType type, size_t size) {
	if (type != VGL_MEM_VRAM)
		return 0;
	size_t free_sp = vgl_mem_get_free_space(VGL_MEM_VRAM);
	size_t target = size + VGL_TEX_VRAM_CUSHION;
	return free_sp < target ? (uint32_t)(target - free_sp) : 0;
}

// Another thread of the application (one that makes no GL calls) asks for memory by setting
// vgl_tex_cache_request to a byte count; the GL thread evicts on its next allocation or swap
// and counts the request in vgl_tex_cache_served
volatile uint32_t vgl_tex_cache_request = 0, vgl_tex_cache_served = 0;
// One line per texture with data in a vitaGL pool: "T block_base usable_size gxm_format width
// height last_frame listed" (block_base = data - 4, as in vgl_mem_walk), for the application's
// diagnostics. Returns the bytes written
uint32_t vgl_tex_dump(char *out, uint32_t room) {
	uint32_t used = 0;
	for (int i = 0; i < TEXTURES_NUM && room - used > 96; i++) {
		texture *tex = &texture_slots[i];
		if (!tex->data || !vgl_mem_block_usable(tex->data))
			continue;
		int n = sceClibSnprintf(out + used, room - used, "T %08X %u %08X %u %u %u %u %d %u\n", (unsigned)((uintptr_t)tex->data - 4),
			(unsigned)vgl_mem_block_usable(tex->data), (unsigned)vglGetTexFormat(&tex->gxm_tex),
			(unsigned)sceGxmTextureGetWidth(&tex->gxm_tex), (unsigned)sceGxmTextureGetHeight(&tex->gxm_tex),
			(unsigned)tex->last_frame, (unsigned)(tex == vgl_uncached_tex_head || tex->prev != NULL),
			i, (unsigned)tex->is_ui_tex);
		if (n <= 0)
			break;
		used += (uint32_t)n;
	}
	return used;
}

// Read-only diagnostic, called from a serialized GL section. Do not open the cache,
// touch texture pixels or restore a texture to inspect it. All fields are LE u32 on Vita.
// Header: SWP1, version, open, pack/index bytes, index keys, rows, truncated.
// Rows: texture slot, pack offset, bytes (whole allocation), format, w, h, mips,
// state (1 = evicted, 2 = resident with a valid backing). Multiple slots can share an extent.
uint32_t vgl_tex_cache_inventory(uint32_t *out, uint32_t words) {
	if (!out || words < 8) return 0;
	out[0] = 0x31505753u; out[1] = 1; out[2] = tex_cache_pack >= 0;
	out[3] = (uint32_t)tex_cache_pack_size; out[4] = (uint32_t)tex_cache_index_size;
	out[5] = tex_cache_table_used; out[6] = out[7] = 0;
	uint32_t pos = 8;
	for (uint32_t i = 0; i < TEXTURES_NUM; i++) {
		texture *tex = &texture_slots[i];
		GLboolean evicted = tex->async_state || tex->last_frame == OBJ_CACHED;
		if (tex->status != TEX_VALID || (!evicted && !tex->stored)) continue;
		if (words - pos < 8) { out[7] = 1; break; }
		out[pos++] = i; out[pos++] = (uint32_t)(tex->hash >> 24);
		out[pos++] = (uint32_t)(tex->hash & 0xFFFFFF); out[pos++] = (uint32_t)vglGetTexFormat(&tex->gxm_tex);
		out[pos++] = (uint32_t)sceGxmTextureGetWidth(&tex->gxm_tex);
		out[pos++] = (uint32_t)sceGxmTextureGetHeight(&tex->gxm_tex);
		out[pos++] = tex->mip_count; out[pos++] = evicted ? 1 : 2;
		out[6]++;
	}
	return pos;
}

// The census every 300 calls (each swap calls this), for the application's diagnostics
uint32_t vgl_tex_cache_census_now[12];
void vgl_tex_cache_service(void) {
	vgl_tex_async_commit();
	static uint32_t last_census_frame = UINT32_MAX;
	if (last_census_frame == UINT32_MAX || vgl_framecount - last_census_frame >= 300u) {
		last_census_frame = vgl_framecount;
		vgl_tex_cache_census(vgl_tex_cache_census_now);
	}
	uint32_t bytes = vgl_tex_cache_request;
	if (bytes) {
		vgl_tex_cache_evict(bytes);
		vgl_tex_cache_request = 0;
		vgl_tex_cache_served++;
	}
}

// Where texture memory is (KiB, count in [7] and [8]): [0] resident in a vitaGL pool, [1] of it
// in the cache list, [2] of that evictable now, [3] drawn in the last FRAME_PURGE_FREQ + 1 frames,
// [4] smaller than TEX_CACHE_MIN_SIZE, [5] not in the list (render targets, palettes, callbacks),
// [6] in the list but not evictable for another reason; [7] resident textures, [8] in the file
// [11] of the resident KiB in uncompressed formats
void vgl_tex_cache_census(uint32_t out[12]) {
	for (int i = 0; i < 12; i++)
		out[i] = 0;
	for (int i = 0; i < TEXTURES_NUM; i++) {
		texture *tex = &texture_slots[i];
		if (tex->async_state || tex->last_frame == OBJ_CACHED) {
			out[8]++;
			continue;
		}
		uint32_t usable = tex->data ? (uint32_t)vgl_mem_block_usable(tex->data) : 0;
		if (!usable)
			continue;
		uint32_t kib = usable >> 10;
		out[0] += kib;
		out[7]++;
		SceGxmTextureFormat fmt = vglGetTexFormat(&tex->gxm_tex);
		if (!(fmt >= SCE_GXM_TEXTURE_BASE_FORMAT_PVRT2BPP && fmt <= SCE_GXM_TEXTURE_BASE_FORMAT_UBC3))
			out[11] += kib;
		if (tex != vgl_uncached_tex_head && !tex->prev) {
			out[5] += kib;
			continue;
		}
		out[1] += kib;
		if (kib < (TEX_CACHE_MIN_SIZE >> 10))
			out[4] += kib;
		else if (tex_cache_eligible(tex, 0) || tex_cache_eligible(tex, 3) || tex_cache_eligible(tex, 4))
			out[2] += kib;
		else if (tex->last_frame != OBJ_NOT_USED && vgl_framecount - tex->last_frame <= FRAME_PURGE_FREQ + 1)
			out[3] += kib;
		else
			out[6] += kib;
	}
}

GLboolean vgl_tex_cache_restore(texture *tex) {
	if (!tex->async_state && tex->last_frame == OBJ_CACHED) {
		uint32_t chk_size = (uint32_t)(tex->hash & 0xFFFFFFu);
		if (tex->upload_frame && vgl_framecount >= tex->upload_frame && vgl_framecount - tex->upload_frame < 120u)
			return GL_FALSE;
		if (!tex->is_ui_tex && async_alloc_backoff_until && vgl_framecount < async_alloc_backoff_until &&
			chk_size >= async_alloc_backoff_min_size)
			return GL_FALSE;
	}
	vgl_tex_async_cancel(tex);
	uint32_t size = (uint32_t)(tex->hash & 0xFFFFFF);
	uint32_t start = sceKernelGetProcessTimeLow();
	void *data = tex_cache_pack >= 0 ? gpu_alloc_mapped_aligned_for_evictable_tex(MEM_ALIGNMENT, size) : NULL;
	if (!data) {
		tex->upload_frame = vgl_framecount ? vgl_framecount : 1u;
		vgl_tex_cache_failures++;
		vgl_tex_cache_restore_ms += (sceKernelGetProcessTimeLow() - start) / 1000u;
		if (!tex->is_ui_tex) {
			async_alloc_backoff_until = vgl_framecount + 180u;
			if (!async_alloc_backoff_min_size || size < async_alloc_backoff_min_size)
				async_alloc_backoff_min_size = size;
		}
		return GL_FALSE;
	}
	if (!tex_cache_read_fd(tex_cache_pack, tex->hash, (uint8_t *)data, size, GL_TRUE, NULL, 0)) {
		vgl_free(data);
		vgl_tex_cache_failures++;
		return GL_FALSE;
	}
	sceGxmTextureSetData(&tex->gxm_tex, data);
	tex->data = data;
	tex->last_frame = OBJ_NOT_USED;
	uint64_t where = tex->hash;
	vgl_tex_cache_link(tex);
	tex->hash = where;
	tex->stored = GL_TRUE;
	tex_cache_trace_event(2, tex);
	vgl_tex_cache_restores++;
	vgl_tex_cache_restored_kib += size >> 10;
	vgl_tex_cache_restore_ms += (sceKernelGetProcessTimeLow() - start) / 1000;
	return GL_TRUE;
}
#endif

int unsafe_allocator_counter = 0;
#if defined(HAVE_BIOSHOCK_RENDERER) && !(defined(HAVE_SINGLE_THREADED_GC) && !defined(HAVE_PTHREAD))

// Returns once the garbage collector has run every cycle queued so far, the
// one just requested included: only then are all its slots free again.
// Waiting for the collector instead of a fixed second keeps level loads, which
// present no frames and so only reclaim memory here, from stalling. With no
// delay, the callers must have waited for the GPU themselves.
static void wait_gc_cycles(void) {
	sceKernelWaitSema(gc_mutex[1], 1, NULL);
	sceKernelSignalSema(gc_mutex[1], 1);
}

#endif
GLboolean vgl_is_scene_open(void);
void *gpu_alloc_mapped_aligned_unsafe_for_cpu(size_t alignment, size_t size) {
	if (vgl_is_scene_open())
		return NULL;
	// Performing a garbage collection cycle prior to attempting to allocate the memory again
	unsafe_allocator_counter++;
	if (unsafe_allocator_counter == 1) {
		glFinish();
#ifdef HAVE_BIOSHOCK_RENDERER
		// glFinish returns without waiting when the last scene change was a flush
		sceGxmFinish(gxm_context);
#endif
		vgl_transfer_wait();
	}
	vgl_gc_submit_cycle();
#if !(defined(HAVE_SINGLE_THREADED_GC) && !defined(HAVE_PTHREAD))
#ifdef HAVE_BIOSHOCK_RENDERER
	wait_gc_cycles();
#else
	sceKernelDelayThread(1000000);
#endif
#endif

	// Allocating requested memblock
	void *res = gpu_alloc_mapped_aligned_for_cpu_inner(alignment, size);

	// Iterating for as many as possible max pending garbage collector cycles
	if (!res && unsafe_allocator_counter < FRAME_PURGE_SLOTS) {
		res = gpu_alloc_mapped_aligned_unsafe_for_cpu(alignment, size);
	}

	return res;
}

void *gpu_alloc_mapped_aligned_unsafe_for_gpu(size_t alignment, size_t size) {
	if (vgl_is_scene_open())
		return NULL;
	// Performing a garbage collection cycle prior to attempting to allocate the memory again
	unsafe_allocator_counter++;
	if (unsafe_allocator_counter == 1) {
		// Ideally we'd want glFinish here, but this would cause a circular dependency if the allocation failing is related to a depthstencil surface allocation
		sceGxmFinish(gxm_context);
		vgl_transfer_wait();
	}
	vgl_gc_submit_cycle();
#if !(defined(HAVE_SINGLE_THREADED_GC) && !defined(HAVE_PTHREAD))
#ifdef HAVE_BIOSHOCK_RENDERER
	wait_gc_cycles();
#else
	sceKernelDelayThread(1000000);
#endif
#endif

	// Allocating requested memblock
	void *res = gpu_alloc_mapped_aligned_for_gpu_inner(alignment, size);

	// Iterating for as many as possible max pending garbage collector cycles
	if (!res && unsafe_allocator_counter < FRAME_PURGE_SLOTS) {
		res = gpu_alloc_mapped_aligned_unsafe_for_gpu(alignment, size);
	}

	return res;
}

#ifdef HAVE_GC_BEFORE_EXTRA_MEM
// Memory freed by the application returns to the pools only FRAME_PURGE_FREQ
// swaps later. A level load deletes the old level's objects and uploads the
// new ones without presenting a frame, so the pools fill up while most of them
// is waiting to be purged, and allocations go to the newlib heap until it is
// full too (the forced collection below only ran once the heap had failed).
// With this flag, full pools and something waiting mean: finish the GPU, run
// the collector cycle by cycle and try the pools again, before the newlib heap.
static inline __attribute__((always_inline)) GLboolean gc_has_pending(void) {
	for (int i = 0; i < FRAME_PURGE_SLOTS; i++) {
		if (frame_purge_list[i][0] || frame_rt_purge_list[i][0])
			return GL_TRUE;
	}
	return GL_FALSE;
}

static void gc_run_cycle(void) {
	vgl_gc_submit_cycle();
#if !(defined(HAVE_SINGLE_THREADED_GC) && !defined(HAVE_PTHREAD))
	sceKernelWaitSema(gc_mutex[1], 1, NULL);
	sceKernelSignalSema(gc_mutex[1], 1);
#endif
}

uint32_t vgl_gc_before_extra_mem_runs = 0; // Times the pools were full with frees pending
uint32_t vgl_gc_before_extra_mem_hits = 0; // Times a collection made room in the pools

static void *gpu_alloc_mapped_aligned_after_gc(size_t alignment, size_t size, GLboolean for_gpu) {
	if (vgl_is_scene_open() || !gc_has_pending())
		return NULL;
	const int max_cycles = FRAME_PURGE_SLOTS;
	vgl_gc_before_extra_mem_runs++;
	sceGxmFinish(gxm_context);
	vgl_transfer_wait();
	for (int i = 0; i < max_cycles; i++) {
		gc_run_cycle();
		void *res = for_gpu ? gpu_alloc_mapped_aligned_for_gpu_pools(alignment, size) : gpu_alloc_mapped_aligned_for_cpu_pools(alignment, size);
		if (res) {
			vgl_gc_before_extra_mem_hits++;
			return res;
		}
	}
	return NULL;
}

void vgl_gc_drain_after_finish(void) {
	for (int i = 0; i < FRAME_PURGE_SLOTS && gc_has_pending(); i++)
		gc_run_cycle();
}
#else
void vgl_gc_drain_after_finish(void) {}
#endif

extern void ml_ios_gl_phycont_provide(void) __attribute__((weak));
static void *vgl_try_lazy_phycont(size_t alignment, size_t size) {
	static int tried = 0;
	if (tried || !ml_ios_gl_phycont_provide)
		return NULL;
	tried = 1;
	ml_ios_gl_phycont_provide();
	return vgl_memalign(alignment, size, VGL_MEM_PHYCONT);
}

void *gpu_alloc_mapped_aligned_for_cpu(size_t alignment, size_t size) {
#ifdef HAVE_TEX_CACHE
	vgl_tex_cache_service();
#endif
#ifdef HAVE_GC_BEFORE_EXTRA_MEM
	void *res = gpu_alloc_mapped_aligned_for_cpu_pools(alignment, size);
	if (res) {
		return res;
	}
	res = gpu_alloc_mapped_aligned_after_gc(alignment, size, GL_FALSE);
	if (res) {
		return res;
	}
#ifdef HAVE_TEX_CACHE
	res = vgl_try_lazy_phycont(alignment, size);
	if (res)
		return res;
#if defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	if (vgl_mem_grow_with_floor(size + alignment, 12u * 1024u * 1024u)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
#endif
#ifdef HAVE_CUSTOM_HEAP
	{
		static const vglMemType cpu_win_types[4] = {VGL_MEM_BUDGET, VGL_MEM_VRAM, VGL_MEM_RAM, VGL_MEM_PHYCONT};
		for (int pass_s = 1; pass_s >= 0; pass_s--) {
			for (int w = 0; w < 4; w++) {
				if (vgl_tex_cache_make_room_opts(cpu_win_types[w], size, 0, GL_FALSE, pass_s ? GL_TRUE : GL_FALSE) != UINT32_MAX) {
					res = vgl_memalign(alignment, size, cpu_win_types[w]);
					if (res)
						return res;
				}
			}
		}
	}
#endif
#if defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	if (vgl_mem_grow(size + alignment)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
#endif
#ifndef HAVE_CUSTOM_HEAP
	// Full: textures nobody draws go to storage before more memory is taken from the
	// system or the newlib heap (a little more each round: freed bytes may be scattered).
	for (int round = 0; round < 4; round++) {
		if (!vgl_tex_cache_evict(size + alignment + (round ? (512 * 1024) << round : 0)))
			break;
		res = gpu_alloc_mapped_aligned_for_cpu_pools(alignment, size);
		if (res) {
			return res;
		}
	}
#endif
#endif
#if defined(HAVE_INDEX_REORDER) || defined(HAVE_CLUSTER_CULL)
	if (!vgl_is_scene_open() && vgl_index_opt_has_entries()) {
		sceGxmFinish(gxm_context);
		vgl_transfer_wait();
		vgl_index_opt_flush();
		vgl_gc_drain_after_finish();
		res = gpu_alloc_mapped_aligned_for_cpu_pools(alignment, size);
		if (res) {
			return res;
		}
	}
#endif
	res = gpu_alloc_mapped_aligned_for_cpu_inner(alignment, size);
#else
	void *res = gpu_alloc_mapped_aligned_for_cpu_inner(alignment, size);
#endif
	if (res) {
		return res;
	}
	
#if defined(HAVE_TEX_CACHE) && !defined(HAVE_CUSTOM_HEAP)
	if (vgl_tex_cache_evict(size + alignment) >= size) {
		return gpu_alloc_mapped_aligned_for_cpu(alignment, size);
	}
#endif

	// Attempt to force garbage collector in order to try to free some mem in an unsafe way
#ifdef HAVE_GC_BEFORE_EXTRA_MEM
	if (!gc_has_pending())
		return NULL;
#endif
#ifdef LOG_ERRORS
	vgl_log("%s:%d gpu_alloc_mapped_aligned_for_cpu failed with a requested size of %u bytes, attempting to forcefully free required memory.\n", __FILE__, __LINE__, size);
#endif
	unsafe_allocator_counter = 0;
	res = gpu_alloc_mapped_aligned_unsafe_for_cpu(alignment, size);

#ifdef LOG_ERRORS
	if (!res) {
		vgl_log("%s:%d gpu_alloc_mapped_aligned_unsafe_for_cpu failed with a requested size of %u bytes.\n", __FILE__, __LINE__, size);
	} else {
		vgl_log("%s:%d gpu_alloc_mapped_aligned_unsafe_for_cpu successfully allocated the requested memory after forcing %d garbage collection cycles.\n", __FILE__, __LINE__, unsafe_allocator_counter);
	}
#endif

	return res;
}

void *gpu_alloc_mapped_aligned_for_gpu(size_t alignment, size_t size) {
#ifdef HAVE_TEX_CACHE
	vgl_tex_cache_service();
#endif
#ifdef HAVE_GC_BEFORE_EXTRA_MEM
	void *res = gpu_alloc_mapped_aligned_for_gpu_pools(alignment, size);
	if (res) {
		return res;
	}
	res = gpu_alloc_mapped_aligned_after_gc(alignment, size, GL_TRUE);
	if (res) {
		return res;
	}
#ifdef HAVE_TEX_CACHE
	res = vgl_try_lazy_phycont(alignment, size);
	if (res)
		return res;
#if defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	if (vgl_mem_grow_with_floor(size + alignment, 12u * 1024u * 1024u)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
#endif
#ifdef HAVE_CUSTOM_HEAP
	{
		static const vglMemType gpu_win_types[4] = {VGL_MEM_BUDGET, VGL_MEM_VRAM, VGL_MEM_RAM, VGL_MEM_PHYCONT};
		for (int pass_s = 1; pass_s >= 0; pass_s--) {
			for (int w = 0; w < 4; w++) {
				if (vgl_tex_cache_make_room_opts(gpu_win_types[w], size, 0, GL_FALSE, pass_s ? GL_TRUE : GL_FALSE) != UINT32_MAX) {
					res = vgl_memalign(alignment, size, gpu_win_types[w]);
					if (res)
						return res;
				}
			}
		}
	}
#endif
#if defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	if (vgl_mem_grow(size + alignment)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
#endif
#ifndef HAVE_CUSTOM_HEAP
	// Full: textures nobody draws go to storage before more memory is taken from the
	// system or the newlib heap (a little more each round: freed bytes may be scattered).
	for (int round = 0; round < 4; round++) {
		if (!vgl_tex_cache_evict(size + alignment + (round ? (512 * 1024) << round : 0)))
			break;
		res = gpu_alloc_mapped_aligned_for_gpu_pools(alignment, size);
		if (res) {
			return res;
		}
	}
#endif
#endif
#if defined(HAVE_INDEX_REORDER) || defined(HAVE_CLUSTER_CULL)
	if (!vgl_is_scene_open() && vgl_index_opt_has_entries()) {
		sceGxmFinish(gxm_context);
		vgl_transfer_wait();
		vgl_index_opt_flush();
		vgl_gc_drain_after_finish();
		res = gpu_alloc_mapped_aligned_for_gpu_pools(alignment, size);
		if (res) {
			return res;
		}
	}
#endif
	res = gpu_alloc_mapped_aligned_for_gpu_inner(alignment, size);
#else
	void *res = gpu_alloc_mapped_aligned_for_gpu_inner(alignment, size);
#endif
	if (res) {
		return res;
	}
	
#if defined(HAVE_TEX_CACHE) && !defined(HAVE_CUSTOM_HEAP)
	if (vgl_tex_cache_evict(size + alignment) >= size) {
		return gpu_alloc_mapped_aligned_for_gpu(alignment, size);
	}
#endif

	// Attempt to force garbage collector in order to try to free some mem in an unsafe way
#ifdef HAVE_GC_BEFORE_EXTRA_MEM
	if (!gc_has_pending())
		return NULL;
#endif
#ifdef LOG_ERRORS
	vgl_log("%s:%d gpu_alloc_mapped_aligned_for_gpu failed with a requested size of %u bytes, attempting to forcefully free required memory.\n", __FILE__, __LINE__, size);
#endif
	unsafe_allocator_counter = 0;
	res = gpu_alloc_mapped_aligned_unsafe_for_gpu(alignment, size);

#ifdef LOG_ERRORS
	if (!res) {
		vgl_log("%s:%d gpu_alloc_mapped_aligned_unsafe_for_gpu failed with a requested size of %u bytes.\n", __FILE__, __LINE__, size);
	} else {
		vgl_log("%s:%d gpu_alloc_mapped_aligned_unsafe_for_gpu successfully allocated the requested memory after forcing %d garbage collection cycles.\n", __FILE__, __LINE__, unsafe_allocator_counter);
	}
#endif

	return res;
}

#if defined(HAVE_BIOSHOCK_RENDERER) && defined(HAVE_TEX_CACHE) && defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
// The window search allows 4 KiB for alignment. A single cold allocation
// that already has the required size and alignment needs no such margin.
// Keep its storage only after the cache has taken ownership of its contents.
static void *tex_reuse_for_restore(size_t alignment, size_t size) {
	if (tex_cache_idle || size < TEX_CACHE_MIN_SIZE)
		return NULL;
	for (texture *tex = vgl_uncached_tex_head; tex; tex = tex->next) {
		if (tex->last_frame != OBJ_NOT_USED || ((uintptr_t)tex->data & (alignment - 1u)))
			continue;
		if (!tex_cache_eligible(tex, 0) || vgl_mem_block_usable(tex->data) != size)
			continue;
		vglMemType type = vgl_mem_get_type_by_addr(tex->data);
		if (type != VGL_MEM_BUDGET && type != VGL_MEM_PHYCONT)
			continue;
		void *data = tex->data;
		return tex_cache_evict_block(tex, GL_TRUE) ? data : NULL;
	}
	return NULL;
}
#endif

static void *gpu_alloc_mapped_aligned_for_async_tex(size_t alignment, size_t size, GLboolean is_ui_tex) {
#if defined(HAVE_TEX_CACHE) && defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	void *res = gpu_alloc_mapped_aligned_for_tex_pools(alignment, size);
	if (res)
		return res;
#ifdef HAVE_GC_BEFORE_EXTRA_MEM
	res = vgl_try_lazy_phycont(alignment, size);
	if (res)
		return res;
	if (vgl_mem_grow_with_floor(size + alignment, 12u * 1024u * 1024u)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
	/* Never call sceGxmFinish inside vglSwapBuffers; normal swap GC drains pending frees every frame.
	 * Try contiguous window eviction FIRST (preferring already-stored zero-I/O textures) so a single
	 * fragmented restore never triggers 4 blind multi-MiB eviction rounds on the main thread. */
	if (tex_cache_idle || vgl_framecount != tex_win_fail_frame || tex_cache_upload_seq != tex_win_fail_seq || size < tex_win_fail_min_size) {
		static const vglMemType win_types[3] = {VGL_MEM_BUDGET, VGL_MEM_VRAM, VGL_MEM_PHYCONT};
		for (int pass_s = 1; pass_s >= 0; pass_s--) {
			for (int w = 0; w < 3; w++) {
				if (win_types[w] == VGL_MEM_VRAM && !is_ui_tex && vgl_mem_get_free_space(VGL_MEM_VRAM) < VGL_TEX_VRAM_CUSHION)
					continue;
				if (vgl_tex_cache_make_room_opts(win_types[w], size, 0, GL_FALSE, pass_s ? GL_TRUE : GL_FALSE) != UINT32_MAX) {
					res = vgl_memalign(alignment, size, win_types[w]);
					if (res)
						return res;
				}
			}
		}
		if (!tex_cache_idle) {
			if (tex_win_fail_frame != vgl_framecount || tex_win_fail_seq != tex_cache_upload_seq) {
				tex_win_fail_frame = vgl_framecount;
				tex_win_fail_seq = tex_cache_upload_seq;
				tex_win_fail_min_size = (uint32_t)size;
			} else if (!tex_win_fail_min_size || size < tex_win_fail_min_size) {
				tex_win_fail_min_size = (uint32_t)size;
			}
		}
	}
	if (vgl_mem_grow(size + alignment)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
	if (is_ui_tex && vgl_mem_grow_with_floor(size + alignment, 4u * 1024u * 1024u)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
#ifdef HAVE_BIOSHOCK_RENDERER
	if (!is_ui_tex)
		return tex_reuse_for_restore(alignment, size);
#endif
#endif
	return NULL;
#else
	(void)is_ui_tex;
	return gpu_alloc_mapped_aligned_for_gpu(alignment, size);
#endif
}

void *gpu_alloc_mapped_aligned_for_evictable_tex(size_t alignment, size_t size) {
#if defined(HAVE_TEX_CACHE) && defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	if (size < TEX_CACHE_MIN_SIZE)
		return gpu_alloc_mapped_aligned_for_gpu(alignment, size);
	vgl_tex_cache_service();
#ifdef HAVE_GC_BEFORE_EXTRA_MEM
	void *res = gpu_alloc_mapped_aligned_for_tex_pools(alignment, size);
	if (res)
		return res;
	if (!vgl_is_scene_open() && gc_has_pending()) {
		vgl_gc_before_extra_mem_runs++;
		sceGxmFinish(gxm_context);
		vgl_transfer_wait();
		for (int i = 0; i < FRAME_PURGE_SLOTS; i++) {
			gc_run_cycle();
			res = gpu_alloc_mapped_aligned_for_tex_pools(alignment, size);
			if (res) {
				vgl_gc_before_extra_mem_hits++;
				return res;
			}
		}
	}
	res = vgl_try_lazy_phycont(alignment, size);
	if (res)
		return res;
	if (vgl_mem_grow_with_floor(size + alignment, 12u * 1024u * 1024u)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
	if (tex_cache_idle || vgl_framecount != tex_win_fail_frame || tex_cache_upload_seq != tex_win_fail_seq || size < tex_win_fail_min_size) {
		static const vglMemType tex_win_types[3] = {VGL_MEM_BUDGET, VGL_MEM_VRAM, VGL_MEM_PHYCONT};
		for (int pass_s = 1; pass_s >= 0; pass_s--) {
			for (int w = 0; w < 3; w++) {
				if (pass_s && tex_win_types[w] == VGL_MEM_VRAM && vgl_mem_get_free_space(VGL_MEM_VRAM) < VGL_TEX_VRAM_CUSHION)
					continue;
				if (vgl_tex_cache_make_room_opts(tex_win_types[w], size, 0, GL_FALSE, pass_s ? GL_TRUE : GL_FALSE) != UINT32_MAX) {
					res = vgl_memalign(alignment, size, tex_win_types[w]);
					if (res)
						return res;
				}
			}
		}
		if (!tex_cache_idle) {
			if (tex_win_fail_frame != vgl_framecount || tex_win_fail_seq != tex_cache_upload_seq) {
				tex_win_fail_frame = vgl_framecount;
				tex_win_fail_seq = tex_cache_upload_seq;
				tex_win_fail_min_size = (uint32_t)size;
			} else if (!tex_win_fail_min_size || size < tex_win_fail_min_size) {
				tex_win_fail_min_size = (uint32_t)size;
			}
		}
	}
	if (vgl_mem_grow(size + alignment)) {
		res = vgl_memalign(alignment, size, VGL_MEM_BUDGET);
		if (res)
			return res;
	}
	if (!vgl_is_scene_open()) {
		vgl_tex_cache_idle_begin();
		static const vglMemType tex_win_types[3] = {VGL_MEM_BUDGET, VGL_MEM_VRAM, VGL_MEM_PHYCONT};
		for (int w = 0; w < 3 && !res; w++) {
			if (vgl_tex_cache_make_room_opts(tex_win_types[w], size, 0, GL_FALSE, GL_FALSE) != UINT32_MAX)
				res = vgl_memalign(alignment, size, tex_win_types[w]);
		}
		vgl_tex_cache_idle_end();
		if (res)
			return res;
	}
	return NULL;
#else
	return gpu_alloc_mapped_aligned_for_gpu(alignment, size);
#endif
#else
	return gpu_alloc_mapped_aligned_for_gpu(alignment, size);
#endif
}

void *gpu_vertex_usse_alloc_mapped(size_t size, unsigned int *usse_offset) {
	// Allocating memblock
	void *addr;
	if (use_vram_for_usse) {
		addr = gpu_alloc_mapped_aligned_for_gpu(4096, size);
	} else {
		addr = gpu_alloc_mapped_aligned_for_cpu(4096, size);
	}

	// Mapping memblock into sceGxm as vertex USSE memory
	sceGxmMapVertexUsseMemory(addr, size, usse_offset);

	// Returning memblock starting address
	return addr;
}

void gpu_vertex_usse_free_mapped(void *addr) {
	// Unmapping memblock from sceGxm as vertex USSE memory
	sceGxmUnmapVertexUsseMemory(addr);

	// Deallocating memblock
	vgl_free(addr);
}

void *gpu_fragment_usse_alloc_mapped(size_t size, unsigned int *usse_offset) {
	// Allocating memblock
	void *addr;
	if (use_vram_for_usse) {
		addr = gpu_alloc_mapped_aligned_for_gpu(4096, size);
	} else {
		addr = gpu_alloc_mapped_aligned_for_cpu(4096, size);
	}

	// Mapping memblock into sceGxm as fragment USSE memory
	sceGxmMapFragmentUsseMemory(addr, size, usse_offset);

	// Returning memblock starting address
	return addr;
}

void gpu_fragment_usse_free_mapped(void *addr) {
	// Unmapping memblock from sceGxm as fragment USSE memory
	sceGxmUnmapFragmentUsseMemory(addr);

	// Deallocating memblock
	vgl_free(addr);
}

static inline __attribute__((always_inline)) int tex_format_to_alignment(SceGxmTextureFormat format) {
	switch (format & 0x9F000000) {
	case SCE_GXM_TEXTURE_BASE_FORMAT_UBC2:
	case SCE_GXM_TEXTURE_BASE_FORMAT_UBC3:
		return 16;
	default:
		return 8;
	}
}

void *gpu_alloc_palette(const void *data, uint32_t w, uint32_t bpe) {
	// Allocating palette data buffer
	void *texture_palette = gpu_alloc_mapped_aligned_for_gpu(SCE_GXM_PALETTE_ALIGNMENT, 256 * sizeof(uint32_t));

	// Initializing palette
	if (data == NULL) {
		vgl_memset(texture_palette, 0, 256 * sizeof(uint32_t));
	} else if (bpe == 4) {
		vgl_fast_memcpy(texture_palette, data, w * sizeof(uint32_t));
	}

	// Returning palette
	return texture_palette;
}

void gpu_alloc_cube_texture(uint32_t w, uint32_t h, SceGxmTextureFormat format, SceGxmTransferFormat src_format, const void *data, texture *tex, uint8_t src_bpp, int index) {
	// If there's already a texture in passed texture object we first dealloc it
	if (tex->status == TEX_VALID && tex->faces_counter >= 6) {
		gpu_free_texture_data(tex);
		tex->faces_counter = 1;
	} else {
		tex->faces_counter++;
	}

	// Getting texture format bpp
	uint8_t bpp = tex_format_to_bytespp(format);

	// Allocating texture data buffer
	const int face_size = VGL_ALIGN(w, 8) * h * bpp;
	void *base_texture_data = tex->faces_counter == 1 ? gpu_alloc_mapped_for_gpu(face_size * 6) : tex->data;

	if (base_texture_data) {
		// Calculating face texture data pointer
		uint8_t *texture_data = (uint8_t *)base_texture_data + face_size * index;

		if (data) {
			const int tex_size = w * h * bpp;
			void *mapped_data = gpu_alloc_mapped_temp(tex_size);
			vgl_fast_memcpy(mapped_data, data, tex_size);
			SceGxmTransferFormat dst_fmt = tex_format_to_transfer(format);
			sceGxmTransferCopy(
				w, h, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
				src_format, SCE_GXM_TRANSFER_LINEAR,
				mapped_data, 0, 0, w * src_bpp,
				dst_fmt, SCE_GXM_TRANSFER_SWIZZLED,
				texture_data, 0, 0, VGL_ALIGN(w, 8) * bpp,
				NULL, 0, NULL);
			vgl_transfer_pending = GL_TRUE;
		} else {
			vgl_memset(texture_data, 0, face_size);
		}

		// Initializing texture and validating it
		tex->mip_count = 0;
		vglInitCubeTexture(&tex->gxm_tex, base_texture_data, format, w, h, tex->mip_count);
		tex->palette_data = NULL;
		tex->status = TEX_VALID;
		tex->data = base_texture_data;
#ifndef TEXTURES_SPEEDHACK
		tex->last_frame = OBJ_NOT_USED;
#endif
#ifdef HAVE_TEX_CACHE
		mark_as_cacheable(tex)
#endif
	}
}

// heap_alloc_top includes trailing alignment bytes in the usable size.
// Eviction hashes that whole block. Clear only the tail of a fresh upload
// allocation so the same texture does not generate a new key on each load.
#if defined(HAVE_BIOSHOCK_RENDERER) && defined(HAVE_TEX_CACHE) && defined(HAVE_CUSTOM_HEAP) && defined(HAVE_GC_BEFORE_EXTRA_MEM)
// Every BioShock level uploads the HUD's two DXT5 atlases (2048x1024 and 1024x1024) again, at
// the end of its load, when no 2 MiB may be left in one piece. They always get the same
// memory: taken at the first upload and never given back to the pools
static struct {
	void *base;
	uint32_t size;
	volatile uint32_t used;
} tex_homes[2] = {{NULL, 2048 * 1024, 0}, {NULL, 1024 * 1024, 0}};

GLboolean vgl_tex_home_release(void *ptr) {
	for (int i = 0; i < 2; i++) {
		if (ptr == tex_homes[i].base) {
			__atomic_store_n(&tex_homes[i].used, 0u, __ATOMIC_RELEASE);
			return GL_TRUE;
		}
	}
	return GL_FALSE;
}

static GLboolean tex_has_home(const texture *tex) {
	return tex->data == tex_homes[0].base || tex->data == tex_homes[1].base;
}

static void *tex_home_take(SceGxmTextureFormat format, uint32_t size) {
	static GLboolean tried = GL_FALSE;
	if (!tried) {
		tried = GL_TRUE;
		for (int i = 0; i < 2; i++)
			tex_homes[i].base = gpu_alloc_mapped_aligned_for_tex_pools(MEM_ALIGNMENT, tex_homes[i].size);
	}
	if (format != SCE_GXM_TEXTURE_FORMAT_UBC3_ABGR)
		return NULL;
	for (int i = 0; i < 2; i++) {
		if (!tex_homes[i].base || tex_homes[i].size != size)
			continue;
		// The atlas of the level before may still wait for the frames that read it
		if (__atomic_load_n(&tex_homes[i].used, __ATOMIC_ACQUIRE) && !vgl_is_scene_open() && gc_has_pending()) {
			sceGxmFinish(gxm_context);
			vgl_transfer_wait();
			vgl_gc_drain_after_finish();
		}
		if (!__atomic_exchange_n(&tex_homes[i].used, 1u, __ATOMIC_ACQ_REL))
			return tex_homes[i].base;
	}
	return NULL;
}
#else
#define tex_home_take(format, size) NULL
#endif

#ifdef HAVE_TEX_CACHE
uint32_t vgl_tex_uploads_cached = 0;
// No memory for an upload whose data is already as the GPU reads it: into the cache file, as
// if it had been uploaded and evicted. The first draw brings it back
static GLboolean tex_upload_to_cache(texture *tex, uint32_t w, uint32_t h, uint32_t mips, SceGxmTextureFormat format, const void *data, uint32_t size) {
	if (!data || size < TEX_CACHE_MIN_SIZE || texture_slots[0].status != TEX_VALID || (uintptr_t)texture_slots[0].data <= 1u)
		return GL_FALSE;
	uint64_t where = tex_cache_store(data, size, GL_FALSE);
	if (!where)
		return GL_FALSE;
	vglInitSwizzledTexture(&tex->gxm_tex, vglGetTexData(&texture_slots[0].gxm_tex), format, w, h, tex->use_mips ? mips : 0);
	tex->mip_count = mips;
	tex->palette_data = NULL;
	tex->status = TEX_VALID;
	tex->data = (void *)1;
	tex->hash = where;
	tex->last_frame = OBJ_CACHED;
	tex->upload_frame = 0;
	tex->proxy_slot = 0xFFFFu;
	tex->async_state = 0;
	__atomic_add_fetch(&tex->async_gen, 1u, __ATOMIC_ACQ_REL);
	vgl_tex_uploads_cached++;
	return GL_TRUE;
}
#else
#define tex_upload_to_cache(tex, w, h, mips, format, data, size) GL_FALSE
#endif

// may_fail: the caller has another way
static void *tex_alloc_upload_or(size_t size, GLboolean may_fail) {
	void *data = gpu_alloc_mapped_for_evictable_tex(size);
#if defined(HAVE_TEX_CACHE) && defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	if (!data && may_fail)
		return NULL;
	// An upload that fails is lost for good, the application has given its copy away: take
	// from the reserve
	if (!data && vgl_mem_grow_with_floor(size + MEM_ALIGNMENT, 4u * 1024u * 1024u))
		data = vgl_memalign(MEM_ALIGNMENT, size, VGL_MEM_BUDGET);
	if (!data)
		vgl_tex_cache_failures++;
#endif
#if defined(HAVE_BIOSHOCK_RENDERER) && defined(HAVE_TEX_CACHE) && defined(HAVE_CUSTOM_HEAP)
	if (data && size >= TEX_CACHE_MIN_SIZE) {
		size_t usable = vgl_mem_block_usable(data);
		if (usable > size)
			memset((uint8_t *)data + size, 0, usable - size);
	}
#endif
	return data;
}
#define tex_alloc_upload(size) tex_alloc_upload_or(size, GL_FALSE)

void gpu_alloc_texture(uint32_t w, uint32_t h, SceGxmTextureFormat format, const void *data, texture *tex, uint8_t src_bpp, uint32_t (*read_cb)(void *), void (*write_cb)(void *, uint32_t), GLboolean fast_store) {
	// If there's already a texture in passed texture object we first dealloc it
	if (tex->status == TEX_VALID) {
		gpu_free_texture_data(tex);
	}

	// Getting texture format bpp
	uint8_t bpp = tex_format_to_bytespp(format);

	// Allocating texture data buffer
	const int aligned_w = VGL_ALIGN(w, 8);
	const int tex_size = aligned_w * h * bpp;
	GLboolean can_grow = (data != NULL && (format & 0x9F000000U) != SCE_GXM_TEXTURE_BASE_FORMAT_P8);
	void *texture_data = can_grow ? tex_alloc_upload(tex_size) : gpu_alloc_mapped_for_gpu(tex_size);

	if (texture_data) {
		// Initializing texture data buffer
		if (data) {
			uint8_t *src = (uint8_t *)data;
			uint8_t *dst;
			if (fast_store) { // Internal Format and Data Format are the same, we can just use vgl_fast_memcpy for better performance
				if (aligned_w == w) // Texture size is already aligned, we can use a single vgl_fast_memcpy for better performance
					vgl_fast_memcpy(texture_data, src, tex_size);
				else {
					uint32_t line_size = w * bpp;
					for (int i = 0; i < h; i++) {
						dst = ((uint8_t *)texture_data) + (aligned_w * bpp) * i;
						vgl_fast_memcpy(dst, src, line_size);
						src += line_size;
					}
				}
			} else { // Different internal and data formats, we need to go with slower callbacks system
				for (int i = 0; i < h; i++) {
					dst = ((uint8_t *)texture_data) + (aligned_w * bpp) * i;
					for (int j = 0; j < w; j++) {
						uint32_t clr = read_cb(src);
						write_cb(dst, clr);
						src += src_bpp;
						dst += bpp;
					}
				}
			}
		} else {
			vgl_memset(texture_data, 0, tex_size);
		}

		// Initializing texture and validating it
		tex->mip_count = 1;
		vglInitLinearTexture(&tex->gxm_tex, texture_data, format, w, h, tex->mip_count);
		if ((format & 0x9F000000U) == SCE_GXM_TEXTURE_BASE_FORMAT_P8) {
			tex->palette_data = color_table;
		} else {
			tex->palette_data = NULL;
		}
		tex->status = TEX_VALID;
		tex->data = texture_data;
#ifndef TEXTURES_SPEEDHACK
		tex->last_frame = OBJ_NOT_USED;
#endif
#ifdef HAVE_TEX_CACHE
		mark_as_cacheable(tex)
#endif
	}
}

void gpu_alloc_paletted_texture(int32_t level, uint32_t w, uint32_t h, SceGxmTextureFormat format, const void *data, texture *tex, uint8_t src_bpp, uint32_t (*read_cb)(void *)) {
	// If there's already a texture in passed texture object we first dealloc it
	if (tex->status == TEX_VALID) {
		gpu_free_texture_data(tex);
	}

	// Check if the texture is P8
	uint8_t is_p8 = tex_format_to_bytespp(format);
	uint32_t orig_w = w;
	uint32_t orig_h = h;

	// Calculating texture data buffer size
	uint32_t tex_size = 0;
	for (int j = 0; j <= level; j++) {
		uint32_t aligned_w = VGL_ALIGN(w, 8);
		tex_size += (is_p8 ? aligned_w : aligned_w / 2) * h;
		if (w > 1) {
			w /= 2;
		}
		if (h > 1) {
			h /= 2;
		}
	}

	// Allocating texture and palette data buffers
	int num_entries = is_p8 ? 256 : 16;
	tex->palette_data = gpu_alloc_mapped_aligned_for_gpu(SCE_GXM_PALETTE_ALIGNMENT, num_entries * sizeof(uint32_t));
	tex->data = gpu_alloc_mapped_for_gpu(tex_size);

	// Populating palette data
	uint32_t *palette_data = (uint32_t *)tex->palette_data;
	if (data) {
		uint8_t *src = (uint8_t *)data;
		for (int i = 0; i < num_entries; i++) {
			palette_data[i] = read_cb(src);
			src += src_bpp;
		}

		// Populating texture data
		uint8_t *dst = (uint8_t *)tex->data;
		uint32_t mip_w = orig_w;
		uint32_t mip_h = orig_h;
		for (int j = 0; j <= level; j++) {
			uint32_t aligned_w = VGL_ALIGN(mip_w, 8);
			uint32_t src_row_size = is_p8 ? mip_w : (mip_w + 1) / 2;
			uint32_t dst_row_size = is_p8 ? aligned_w : aligned_w / 2;
			for (uint32_t y = 0; y < mip_h; y++) {
				if (is_p8) {
					vgl_fast_memcpy(dst, src, src_row_size);
				} else {
					for (uint32_t x = 0; x < src_row_size; x++) {
						dst[x] = ((src[x] & 0x0F) << 4) | (src[x] >> 4);
					}
				}
				src += src_row_size;
				dst += dst_row_size;
			}
			if (mip_w > 1) {
				mip_w /= 2;
			}
			if (mip_h > 1) {
				mip_h /= 2;
			}
		}
	} else {
		vgl_memset(palette_data, 0, num_entries * sizeof(uint32_t));
		vgl_memset(tex->data, 0, tex_size);
	}

	// Initializing texture and validating it
	tex->mip_count = level + 1;
	vglInitLinearTexture(&tex->gxm_tex, tex->data, format, orig_w, orig_h, tex->mip_count);
	tex->status = TEX_VALID;
#ifndef TEXTURES_SPEEDHACK
	tex->last_frame = OBJ_NOT_USED;
#endif
#ifdef HAVE_TEX_CACHE
	mark_as_cacheable(tex)
#endif
}

static inline __attribute__((always_inline)) int gpu_get_compressed_mip_size(int level, int width, int height, SceGxmTextureFormat format) {
	switch (format) {
	case SCE_GXM_TEXTURE_FORMAT_PVRT2BPP_1BGR:
	case SCE_GXM_TEXTURE_FORMAT_PVRT2BPP_ABGR:
		return (MAX(width, 16) * MAX(height, 8) * 2 + 7) / 8;
	case SCE_GXM_TEXTURE_FORMAT_PVRT4BPP_1BGR:
	case SCE_GXM_TEXTURE_FORMAT_PVRT4BPP_ABGR:
		return (MAX(width, 8) * MAX(height, 8) * 4 + 7) / 8;
	case SCE_GXM_TEXTURE_FORMAT_PVRTII2BPP_ABGR:
		return ceil(width / 8.0) * ceil(height / 4.0) * 8;
	case SCE_GXM_TEXTURE_FORMAT_PVRTII4BPP_ABGR:
		return ((width + 3) / 4) * ((height + 3) / 4) * 8;
	case SCE_GXM_TEXTURE_FORMAT_UBC1_1BGR:
	case SCE_GXM_TEXTURE_FORMAT_UBC1_ABGR:
	case SCE_GXM_TEXTURE_FORMAT_ETC1_1BGR:
	case SCE_GXM_TEXTURE_FORMAT_UBC4_R:
		return ((width + 3) / 4) * ((height + 3) / 4) * 8;
	case SCE_GXM_TEXTURE_FORMAT_UBC2_ABGR:
	case SCE_GXM_TEXTURE_FORMAT_UBC3_ABGR:
	case SCE_GXM_TEXTURE_FORMAT_UBC5_GR:
		return ((width + 3) / 4) * ((height + 3) / 4) * 16;
	default:
		return 0;
	}
}

static inline __attribute__((always_inline)) int gpu_get_compressed_mipchain_size(int level, int width, int height, SceGxmTextureFormat format) {
	int size = 0;

	for (int currentLevel = 0; currentLevel <= level; currentLevel++) {
		size += gpu_get_compressed_mip_size(currentLevel, width, height, format);
		if (width > 1) {
			width /= 2;
		}
		if (height > 1) {
			height /= 2;
		}
	}

	return size;
}

static inline __attribute__((always_inline)) int gpu_get_compressed_mip_offset(int level, int width, int height, SceGxmTextureFormat format) {
	return gpu_get_compressed_mipchain_size(level - 1, width, height, format);
}

void gpu_alloc_compressed_cube_texture(uint32_t w, uint32_t h, SceGxmTextureFormat format, uint32_t image_size, const void *data, texture *tex, uint8_t src_bpp, GLboolean uncompressed, int index) {
	// If there's already a texture in passed texture object we first dealloc it
	if (tex->status == TEX_VALID && tex->faces_counter >= 6) {
		gpu_free_texture_data(tex);
		tex->faces_counter = 1;
	} else
		tex->faces_counter++;

	// Calculating swizzled compressed texture size on memory
	if (!image_size)
		image_size = gpu_get_compressed_mip_size(0, w, h, format);

	const uint32_t aligned_width = nearest_po2(w);
	const uint32_t aligned_height = nearest_po2(h);
	uint32_t max_width, max_height, aligned_max_width, aligned_max_height;
	max_width = w;
	max_height = h;
	aligned_max_width = aligned_width;
	aligned_max_height = aligned_height;

	// Allocating texture data buffer
	const int mip_offset = gpu_get_compressed_mip_offset(0, aligned_max_width, aligned_max_height, format);
	const int face_size = gpu_get_compressed_mipchain_size(0, aligned_max_width, aligned_max_height, format);
	const int mip_size = face_size - mip_offset;
	void *base_texture_data = tex->faces_counter == 1 ? gpu_alloc_mapped_for_gpu(face_size * 6) : tex->data;

	// Initializing texture data buffer
	if ((uintptr_t)base_texture_data > 1u) {
		void *texture_data = (uint8_t *)base_texture_data + face_size * index;
		void *mip_data = (void *)((uint8_t *)texture_data + mip_offset);
		if (data) {
			if (uncompressed) {
				// Performing swizzling and DXT compression
				uint8_t alignment = tex_format_to_alignment(format);
				dxt_compress(mip_data, (uint8_t *)data, aligned_width, aligned_height, alignment == 16);
			} else {
				// Perform swizzling if necessary.
				switch (format) {
				case SCE_GXM_TEXTURE_FORMAT_PVRT2BPP_1BGR:
				case SCE_GXM_TEXTURE_FORMAT_PVRT2BPP_ABGR:
				case SCE_GXM_TEXTURE_FORMAT_PVRT4BPP_1BGR:
				case SCE_GXM_TEXTURE_FORMAT_PVRT4BPP_ABGR:
					vgl_fast_memcpy(mip_data, data, image_size);
					break;
				case SCE_GXM_TEXTURE_FORMAT_UBC2_ABGR:
				case SCE_GXM_TEXTURE_FORMAT_UBC3_ABGR:
				case SCE_GXM_TEXTURE_FORMAT_UBC5_GR:
					if (aligned_width == w && aligned_height == h && h <= 2048 && w <= 2048) {
#ifdef TEXTURE_UPLOADS_SPEEDHACK
						void *mapped_src = data;
#else
						void *mapped_src = gpu_alloc_mapped_temp(image_size);
						vgl_fast_memcpy(mapped_src, data, image_size);
#endif
						sceGxmTransferCopy(w / 4, h / 4, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
							SCE_GXM_TRANSFER_FORMAT_RAW128, SCE_GXM_TRANSFER_LINEAR, mapped_src, 0, 0, w * 4,
							SCE_GXM_TRANSFER_FORMAT_RAW128, SCE_GXM_TRANSFER_SWIZZLED, mip_data, 0, 0, w * 4, NULL, 0, NULL);
						vgl_transfer_pending = GL_TRUE;
					} else {
						SwizzleTexData128Bpp((uint8_t *)mip_data, (uint8_t *)data, 0, 0, ALIGNBLOCK(w, 4), ALIGNBLOCK(h, 4), ALIGNBLOCK(w, 4), ALIGNBLOCK(MIN(aligned_width, aligned_height), 4));
					}
					break;
				case SCE_GXM_TEXTURE_FORMAT_ETC1_1BGR:
					SwizzleTexDataETC1((uint8_t *)mip_data, (uint8_t *)data, 0, 0, ALIGNBLOCK(w, 4), ALIGNBLOCK(h, 4), ALIGNBLOCK(w, 4), ALIGNBLOCK(MIN(aligned_width, aligned_height), 4));
					break;
				case SCE_GXM_TEXTURE_FORMAT_PVRTII2BPP_ABGR:
					if (aligned_width == w && aligned_height == h && h <= 2048) {
#ifdef TEXTURE_UPLOADS_SPEEDHACK
						void *mapped_src = data;
#else
						void *mapped_src = gpu_alloc_mapped_temp(image_size);
						vgl_fast_memcpy(mapped_src, data, image_size);
#endif
						sceGxmTransferCopy(w / 8, h / 4, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
							SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_LINEAR, mapped_src, 0, 0, w,
							SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_SWIZZLED, mip_data, 0, 0, w, NULL, 0, NULL);
						vgl_transfer_pending = GL_TRUE;
					} else {
						SwizzleTexData64Bpp((uint8_t *)mip_data, (uint8_t *)data, 0, 0, ALIGNBLOCK(w, 8), ALIGNBLOCK(h, 4), ALIGNBLOCK(w, 8), MIN(ALIGNBLOCK(aligned_width, 8), ALIGNBLOCK(aligned_height, 4)));
					}
					break;
				default:
					if (aligned_width == w && aligned_height == h && h <= 2048) {
#ifdef TEXTURE_UPLOADS_SPEEDHACK
						void *mapped_src = data;
#else
						void *mapped_src = gpu_alloc_mapped_temp(image_size);
						vgl_fast_memcpy(mapped_src, data, image_size);
#endif
						sceGxmTransferCopy(w / 4, h / 4, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
							SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_LINEAR, mapped_src, 0, 0, w * 2,
							SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_SWIZZLED, mip_data, 0, 0, w * 2, NULL, 0, NULL);
						vgl_transfer_pending = GL_TRUE;
					} else {
						SwizzleTexData64Bpp((uint8_t *)mip_data, (uint8_t *)data, 0, 0, ALIGNBLOCK(w, 4), ALIGNBLOCK(h, 4), ALIGNBLOCK(w, 4), ALIGNBLOCK(MIN(aligned_width, aligned_height), 4));
					}
					break;
				}
			}
		} else
			vgl_memset(mip_data, 0, mip_size);

		// Initializing texture and validating it
		tex->mip_count = 0;
		vglInitCubeTexture(&tex->gxm_tex, base_texture_data, format, w, h, tex->mip_count);
		tex->palette_data = NULL;
		tex->status = TEX_VALID;
		tex->data = base_texture_data;
#ifndef TEXTURES_SPEEDHACK
		tex->last_frame = OBJ_NOT_USED;
#endif
#ifdef HAVE_TEX_CACHE
		mark_as_cacheable(tex)
#endif
	}
}

void gpu_alloc_preswizzled_mipchain(uint32_t w, uint32_t h, uint32_t num_mips, SceGxmTextureFormat format, uint32_t total_size, const void *data, texture *tex) {
	if (tex->status == TEX_VALID)
		gpu_free_texture_data(tex);

	if (!num_mips)
		num_mips = 1u;

	const uint32_t aligned_w = nearest_po2(w);
	const uint32_t aligned_h = nearest_po2(h);
	const uint32_t expected_size = (uint32_t)gpu_get_compressed_mipchain_size((int)num_mips - 1, aligned_w, aligned_h, format);
	if (!total_size || total_size != expected_size)
		return;

	void *texture_data = num_mips == 1u ? tex_home_take(format, total_size) : NULL;
	if (!texture_data)
		texture_data = tex_alloc_upload_or(total_size, GL_TRUE);
	if (!texture_data) {
		if (tex_upload_to_cache(tex, w, h, num_mips, format, data, total_size))
			return;
		texture_data = tex_alloc_upload(total_size);
	}
	if (!texture_data)
		return;

	if (data)
		vgl_fast_memcpy(texture_data, data, total_size);
	else
		vgl_memset(texture_data, 0, total_size);

	tex->mip_count = (int)num_mips;
	vglInitSwizzledTexture(&tex->gxm_tex, texture_data, format, w, h, tex->use_mips ? tex->mip_count : 1);
	tex->palette_data = NULL;
	tex->status = TEX_VALID;
	tex->data = texture_data;
#ifndef TEXTURES_SPEEDHACK
	tex->last_frame = OBJ_NOT_USED;
#endif
#ifdef HAVE_TEX_CACHE
	mark_as_cacheable(tex)
#endif
}

void gpu_alloc_compressed_texture(int32_t mip_level, uint32_t w, uint32_t h, SceGxmTextureFormat format, uint32_t image_size, const void *data, texture *tex, uint8_t src_bpp, GLboolean uncompressed) {
#ifdef HAVE_TEX_CACHE
	if (mip_level && (tex->async_state || tex->last_frame == OBJ_CACHED) && !vgl_tex_cache_restore(tex))
		return;
#endif
	if (mip_level && (tex->status != TEX_VALID || (uintptr_t)tex->data <= 1u))
		return;
	// If there's already a texture in passed texture object we first dealloc it
	if (tex->status == TEX_VALID && !mip_level)
		gpu_free_texture_data(tex);

	// Calculating swizzled compressed texture size on memory
	if (!image_size)
		image_size = gpu_get_compressed_mip_size(mip_level, w, h, format);

	const uint32_t aligned_width = nearest_po2(w);
	const uint32_t aligned_height = nearest_po2(h);
	uint32_t max_width, max_height, aligned_max_width, aligned_max_height;
	if (!mip_level) {
		max_width = w;
		max_height = h;
		aligned_max_width = aligned_width;
		aligned_max_height = aligned_height;
	} else {
		vglGetTexSizes(&tex->gxm_tex, &max_width, &max_height);
		aligned_max_width = nearest_po2(max_width);
		aligned_max_height = nearest_po2(max_height);
	}

	// Allocating texture data buffer
	const int mip_offset = gpu_get_compressed_mip_offset(mip_level, aligned_max_width, aligned_max_height, format);
	const int tex_size = gpu_get_compressed_mipchain_size(mip_level, aligned_max_width, aligned_max_height, format);
	const int mip_size = tex_size - mip_offset;

	int mip_count, tex_width, tex_height;
	void *texture_data;
	if (mip_level) {
		mip_count = tex->mip_count - 1;
		tex_width = max_width;
		tex_height = max_height;

		if (mip_count >= mip_level)
			texture_data = tex->data;
		else {
			vgl_transfer_wait();
			texture_data = vgl_realloc(tex->data, tex_size);
			if (!texture_data) {
				// Reallocation in the same mspace failed, try manually.
				texture_data = tex_alloc_upload(tex_size);
				if (!texture_data)
					return;
				const int old_data_size = gpu_get_compressed_mipchain_size(mip_count, aligned_max_width, aligned_max_height, format);
				vgl_memcpy(texture_data, tex->data, old_data_size);
				gpu_free_texture_data(tex);
			}

			// Set new mip count.
			mip_count = mip_level;
		}
	} else {
		mip_count = mip_level;
		tex_width = w;
		tex_height = h;
		texture_data = tex_alloc_upload_or(tex_size, GL_TRUE);
		if (!texture_data) {
			GLboolean as_is = !uncompressed && format >= SCE_GXM_TEXTURE_FORMAT_PVRT2BPP_ABGR && format <= SCE_GXM_TEXTURE_FORMAT_PVRT4BPP_1BGR && (int)image_size == tex_size;
			if (as_is && tex_upload_to_cache(tex, w, h, 1, format, data, tex_size))
				return;
			texture_data = tex_alloc_upload(tex_size);
		}
	}

	// Initializing texture data buffer
	if (texture_data) {
		void *mip_data = (void *)((uint8_t *)texture_data + mip_offset);
		if (data) {
			if (uncompressed) {
				// Performing swizzling and DXT compression
				uint8_t alignment = tex_format_to_alignment(format);
				dxt_compress(mip_data, (uint8_t *)data, aligned_width, aligned_height, alignment == 16);
			} else {
				// Perform swizzling if necessary.
				switch (format) {
				case SCE_GXM_TEXTURE_FORMAT_PVRT2BPP_1BGR:
				case SCE_GXM_TEXTURE_FORMAT_PVRT2BPP_ABGR:
				case SCE_GXM_TEXTURE_FORMAT_PVRT4BPP_1BGR:
				case SCE_GXM_TEXTURE_FORMAT_PVRT4BPP_ABGR:
					vgl_fast_memcpy(mip_data, data, image_size);
					break;
				case SCE_GXM_TEXTURE_FORMAT_UBC2_ABGR:
				case SCE_GXM_TEXTURE_FORMAT_UBC3_ABGR:
				case SCE_GXM_TEXTURE_FORMAT_UBC5_GR:
					if (aligned_width == w && aligned_height == h && h <= 2048 && w <= 2048) {
#ifdef TEXTURE_UPLOADS_SPEEDHACK
						void *mapped_src = data;
#else
						void *mapped_src = gpu_alloc_mapped_temp(image_size);
						vgl_fast_memcpy(mapped_src, data, image_size);
#endif
						sceGxmTransferCopy(w / 4, h / 4, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
							SCE_GXM_TRANSFER_FORMAT_RAW128, SCE_GXM_TRANSFER_LINEAR, mapped_src, 0, 0, w * 4,
							SCE_GXM_TRANSFER_FORMAT_RAW128, SCE_GXM_TRANSFER_SWIZZLED, mip_data, 0, 0, w * 4, NULL, 0, NULL);
						vgl_transfer_pending = GL_TRUE;
					} else {
						SwizzleTexData128Bpp((uint8_t *)mip_data, (uint8_t *)data, 0, 0, ALIGNBLOCK(w, 4), ALIGNBLOCK(h, 4), ALIGNBLOCK(w, 4), ALIGNBLOCK(MIN(aligned_width, aligned_height), 4));
					}
					break;
				case SCE_GXM_TEXTURE_FORMAT_ETC1_1BGR:
					SwizzleTexDataETC1((uint8_t *)mip_data, (uint8_t *)data, 0, 0, ALIGNBLOCK(w, 4), ALIGNBLOCK(h, 4), ALIGNBLOCK(w, 4), ALIGNBLOCK(MIN(aligned_width, aligned_height), 4));
					break;
				case SCE_GXM_TEXTURE_FORMAT_PVRTII2BPP_ABGR:
					if (aligned_width == w && aligned_height == h && h <= 2048) {
#ifdef TEXTURE_UPLOADS_SPEEDHACK
						void *mapped_src = data;
#else
						void *mapped_src = gpu_alloc_mapped_temp(image_size);
						vgl_fast_memcpy(mapped_src, data, image_size);
#endif
						sceGxmTransferCopy(w / 8, h / 4, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
							SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_LINEAR, mapped_src, 0, 0, w,
							SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_SWIZZLED, mip_data, 0, 0, w, NULL, 0, NULL);
						vgl_transfer_pending = GL_TRUE;
					} else {
						SwizzleTexData64Bpp((uint8_t *)mip_data, (uint8_t *)data, 0, 0, ALIGNBLOCK(w, 8), ALIGNBLOCK(h, 4), ALIGNBLOCK(w, 8), MIN(ALIGNBLOCK(aligned_width, 8), ALIGNBLOCK(aligned_height, 4)));
					}
					break;
				default:
					if (aligned_width == w && aligned_height == h && h <= 2048) {
#ifdef TEXTURE_UPLOADS_SPEEDHACK
						void *mapped_src = data;
#else
						void *mapped_src = gpu_alloc_mapped_temp(image_size);
						vgl_fast_memcpy(mapped_src, data, image_size);
#endif
						sceGxmTransferCopy(w / 4, h / 4, 0, 0, SCE_GXM_TRANSFER_COLORKEY_NONE,
							SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_LINEAR, mapped_src, 0, 0, w * 2,
							SCE_GXM_TRANSFER_FORMAT_RAW64, SCE_GXM_TRANSFER_SWIZZLED, mip_data, 0, 0, w * 2, NULL, 0, NULL);
						vgl_transfer_pending = GL_TRUE;
					} else {
						SwizzleTexData64Bpp((uint8_t *)mip_data, (uint8_t *)data, 0, 0, ALIGNBLOCK(w, 4), ALIGNBLOCK(h, 4), ALIGNBLOCK(w, 4), MIN(ALIGNBLOCK(aligned_width, 4), ALIGNBLOCK(aligned_height, 4)));
					}
					break;
				}
			}
		} else {
			vgl_memset(mip_data, 0, mip_size);
		}

		// Initializing texture and validating it
		tex->mip_count = mip_count + 1;
		vglInitSwizzledTexture(&tex->gxm_tex, texture_data, format, tex_width, tex_height, tex->use_mips ? tex->mip_count : 0);
		tex->palette_data = NULL;
		tex->status = TEX_VALID;
		tex->data = texture_data;
#ifndef TEXTURES_SPEEDHACK
		tex->last_frame = OBJ_NOT_USED;
#endif
#ifdef HAVE_TEX_CACHE
		mark_as_cacheable(tex)
#endif
	}
}

void gpu_alloc_mipmaps(int level, texture *tex) {
#ifdef HAVE_TEX_CACHE
	if ((tex->async_state || tex->last_frame == OBJ_CACHED) && !vgl_tex_cache_restore(tex))
		return;
#endif
	if (tex->status != TEX_VALID || (uintptr_t)tex->data <= 1u)
		return;
#ifdef HAVE_DEPTH_TEXTURES
	if (vgl_is_depth_texture(tex)) { SET_GL_ERROR(GL_INVALID_OPERATION) }
#endif
	// Getting current mipmap count in passed texture
	int count = tex->mip_count - 1;

	// Checking if we need at least one more new mipmap level
	if ((level > count) || (level < 0)) { // Note: level < 0 means we will use max possible mipmaps level

		// Getting textures info and calculating bpp
		SceGxmTextureFormat format = vglGetTexFormat(&tex->gxm_tex);
		uint32_t bpp = tex_format_to_bytespp(format);
		uint32_t orig_w, orig_h;
		vglGetTexSizes(&tex->gxm_tex, &orig_w, &orig_h);
		uint32_t w = nearest_po2(orig_w);
		uint32_t h = nearest_po2(orig_h);

		// Calculating new texture data buffer size
		uint32_t jumps[16];
		uint32_t size = 0;
		if (level < 0 || count <= 0) {
			int mips = 0;
			while ((w > 1) && (h > 1)) {
				jumps[mips] = MAX(w, 8) * h * bpp;
				size += jumps[mips];
				w /= 2;
				h /= 2;
				mips++;
			}
			jumps[mips] = MAX(w, 8) * h * bpp;
			size += jumps[mips];
			if (level < 0)
				level = mips;
			else
				level++;
		} else {
			for (int j = 0; j < level; j++) {
				jumps[j] = MAX(w, 8) * h * bpp;
				w /= 2;
				h /= 2;
			}
			level++;
		}

		// Calculating needed sceGxmTransfer format for the downscale process
		SceGxmTransferFormat fmt = tex_format_to_transfer(format);

		// Reallocating texture with full mipchain size
		if (count <= 0)
			vgl_transfer_wait();
		void *texture_data = count <= 0 ? vgl_realloc(tex->data, size) : tex->data;
		if (count <= 0 && !texture_data) {
			// Reallocation in the same mspace failed, try manually.
			texture_data = tex_alloc_upload(size);
			if (!texture_data)
				return;
			vgl_memcpy(texture_data, tex->data, VGL_ALIGN(orig_w, 8) * orig_h * bpp);
			gpu_free_texture_data(tex);
		}

		// Performing a chain downscale process to generate requested mipmaps
		uint8_t *curPtr = (uint8_t *)texture_data;
		uint32_t curWidth = orig_w;
		uint32_t curHeight = orig_h;
		if (curWidth % 2)
			curWidth--;
		if (curHeight % 2)
			curHeight--;
		for (int j = 0; j < level - 1; j++) {
			if (curWidth <= 1 || curHeight <= 1)
				break;
			uint32_t curSrcStride = VGL_ALIGN(curWidth, 8);
			uint32_t curDstStride = VGL_ALIGN(curWidth >> 1, 8);
			uint8_t *dstPtr = curPtr + jumps[j];
			if (curWidth <= 1024 && curHeight <= 1024) {
				sceGxmTransferDownscale(
					fmt, curPtr, 0, 0,
					curWidth, curHeight,
					curSrcStride * bpp,
					fmt, dstPtr, 0, 0,
					curDstStride * bpp,
					NULL, 0, NULL);
				vgl_transfer_pending = GL_TRUE;
			} else { // sceGxmTransferDownscale doesn't support higher sizes, so we go for CPU downscaling
				vgl_transfer_wait();
				for (int y = 0, y2 = 0; y < curHeight; y += 2, y2++) {
					uint8_t *srcLine = curPtr + curSrcStride * bpp * y;
					uint8_t *dstLine = dstPtr + curDstStride * bpp * y2;
					for (int x = 0, x2 = 0; x < curWidth; x += 2, x2++) {
						sceClibMemcpy(dstLine + x2 * bpp, srcLine + x * bpp, bpp);
					}
				}
			}
			curPtr = dstPtr;
			curWidth /= 2;
			curHeight /= 2;
		}

		// Initializing texture in sceGxm
		tex->mip_count = level;
		vglInitLinearTexture(&tex->gxm_tex, texture_data, format, orig_w, orig_h, tex->use_mips ? tex->mip_count : 0);
		tex->palette_data = NULL;
		tex->status = TEX_VALID;
		tex->data = texture_data;
#ifndef TEXTURES_SPEEDHACK
		tex->last_frame = OBJ_NOT_USED;
#endif
#ifdef HAVE_TEX_CACHE
		mark_as_cacheable(tex)
#endif
	}
}

void gpu_free_palette(void *pal) {
	// Deallocating palette memblock and object
	if (pal != NULL)
		vgl_free(pal);
}

void gpu_alloc_planar_texture(uint32_t w, uint32_t h, SceGxmTextureFormat format, const void *data, texture *tex) {
	// If there's already a texture in passed texture object we first dealloc it
	if (tex->status == TEX_VALID)
		gpu_free_texture_data(tex);

	// Allocating texture data buffer
	const int plane_w = MAX(nearest_po2(w), 8);
	const int plane_h = nearest_po2(h);
	const int half_plane_w = MAX(nearest_po2(w / 2), 8);
	const int half_plane_h = MAX(nearest_po2(h / 2), 8);
	const int half_w = w / 2;
	const int half_h = h / 2;
	const int aligned_w = VGL_ALIGN(w, 8);
	const int aligned_half_w = VGL_ALIGN(w / 2, 8);
	const int tex_size = plane_w * plane_h + half_plane_w * half_plane_h * 2;
	void *texture_data = gpu_alloc_mapped_for_gpu(tex_size);

	if (texture_data != NULL) {
		// Initializing texture data buffer
		if (data != NULL) {
			if (plane_w == w && plane_h == h && half_plane_w == half_w && half_plane_h == half_h) // Texture size is already aligned, we can use a single vgl_fast_memcpy for better performance
				vgl_fast_memcpy(texture_data, data, tex_size);
			else if ((format & 0x9F000000) == SCE_GXM_TEXTURE_BASE_FORMAT_YUV420P3) {
				uint8_t *src_y = (uint8_t *)data;
				uint8_t *src_u = src_y + w * h;
				uint8_t *src_v = src_u + half_w * half_h;
				uint8_t *dst_y = (uint8_t *)texture_data;
				uint8_t *dst_u = dst_y + plane_w * plane_h;
				uint8_t *dst_v = dst_u + half_plane_w * half_plane_h;

				if (aligned_w == w && aligned_half_w == half_w) { // Plane size is already aligned, we can use a single vgl_fast_memcpy for better performance
					vgl_fast_memcpy(dst_y, src_y, w * h);
					vgl_fast_memcpy(dst_u, src_u, half_w * half_h);
					vgl_fast_memcpy(dst_v, src_v, half_w * half_h);
				} else {
					// Copy two Y rows and one UV row at a time
					for (int i = 0; i < half_h; i++) {
						vgl_fast_memcpy(dst_y, src_y, w);
						vgl_fast_memcpy(dst_u, src_u, half_w);
						vgl_fast_memcpy(dst_v, src_v, half_w);
						src_y += w;
						src_u += half_w;
						src_v += half_w;
						dst_y += aligned_w;
						dst_u += aligned_half_w;
						dst_v += aligned_half_w;
						vgl_fast_memcpy(dst_y, src_y, w);
						src_y += w;
						dst_y += aligned_w;
					}
				}
			} else {
				uint8_t  *src_y = (uint8_t *)data;
				uint16_t *src_uv = (uint16_t *)(src_y + w * h);
				uint8_t  *dst_y = (uint8_t *)texture_data;
				uint16_t *dst_uv = (uint16_t *)(dst_y + plane_w * plane_h);

				if (aligned_w == w && aligned_half_w == half_w) { // Plane size is already aligned, we can use a single vgl_fast_memcpy for better performance
					vgl_fast_memcpy(dst_y, src_y, w * h);
					vgl_fast_memcpy(dst_uv, src_uv, half_w * half_h * sizeof(uint16_t));
				} else {
					// Copy two Y rows and one UV row at a time
					for (int i = 0; i < half_h; i++) {
						vgl_fast_memcpy(dst_y, src_y, w);
						vgl_fast_memcpy(dst_uv, src_uv, half_w * sizeof(uint16_t));
						src_y += w;
						src_uv += half_w;
						dst_y += aligned_w;
						dst_uv += aligned_half_w;
						vgl_fast_memcpy(dst_y, src_y, w);
						src_y += w;
						dst_y += aligned_w;
					}
				}
			}
		} else
			vgl_memset(texture_data, 0, tex_size);

		// Initializing texture and validating it
		tex->mip_count = 1;
		vglInitLinearTexture(&tex->gxm_tex, texture_data, format, w, h, tex->mip_count);
		tex->palette_data = NULL;
		tex->status = TEX_VALID;
		tex->data = texture_data;
#ifndef TEXTURES_SPEEDHACK
		tex->last_frame = 0xFFFFFFFF;
#endif
#ifdef HAVE_TEX_CACHE
		mark_as_cacheable(tex)
#endif
	}
}
