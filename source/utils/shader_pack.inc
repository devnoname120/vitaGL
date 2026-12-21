/* Index-only shaders_v2.pak + shaders_v2.idx cache for vitaGL.
 * Keeps only a 4096-slot (64 KiB) open-addressed (hash64, where64) index in RAM;
 * never loads .gxp blobs into RAM. Reads individual 2-5 KiB entries via pread.
 * Host-compilable when VGL_SHADER_PACK_HOST_TEST is defined. */
#ifndef VGL_SHADER_PACK_INC
#define VGL_SHADER_PACK_INC

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>

#ifdef VGL_SHADER_PACK_HOST_TEST
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
typedef int shd_fd_t;
#define SHD_FD_INVALID (-1)
#define shd_alloc(sz) malloc(sz)
#define shd_dealloc(p) free(p)
#define shd_lock_init() ((void)0)
#define shd_lock() ((void)0)
#define shd_unlock() ((void)0)
static inline shd_fd_t shd_io_open_rw(const char *path) {
	return open(path, O_CREAT | O_RDWR, 0666);
}
static inline shd_fd_t shd_io_open_ro(const char *path) {
	return open(path, O_RDONLY);
}
static inline void shd_io_close(shd_fd_t fd) {
	if (fd >= 0) close(fd);
}
static inline int64_t shd_io_size(shd_fd_t fd) {
	off_t r = lseek(fd, 0, SEEK_END);
	return r < 0 ? -1 : (int64_t)r;
}
static inline int shd_io_pread_all(shd_fd_t fd, void *buf, uint32_t size, uint64_t offset) {
	uint32_t done = 0;
	while (done < size) {
		ssize_t n = pread(fd, (uint8_t *)buf + done, size - done, (off_t)(offset + done));
		if (n <= 0) return 0;
		done += (uint32_t)n;
	}
	return 1;
}
static inline int shd_io_pwrite_all(shd_fd_t fd, const void *buf, uint32_t size, uint64_t offset) {
	uint32_t done = 0;
	while (done < size) {
		ssize_t n = pwrite(fd, (const uint8_t *)buf + done, size - done, (off_t)(offset + done));
		if (n <= 0) return 0;
		done += (uint32_t)n;
	}
	return 1;
}
#else
typedef SceUID shd_fd_t;
#define SHD_FD_INVALID (-1)
#define shd_alloc(sz) vglMalloc(sz)
#define shd_dealloc(p) vgl_free(p)
static SceKernelLwMutexWork shd_pack_mutex;
static uint8_t shd_pack_mutex_ready = 0;
static inline void shd_lock_init(void) {
	if (!shd_pack_mutex_ready) {
		sceKernelCreateLwMutex(&shd_pack_mutex, "vgl shd pack", 0, 0, NULL);
		shd_pack_mutex_ready = 1;
	}
}
#define shd_lock() sceKernelLockLwMutex(&shd_pack_mutex, 1, NULL)
#define shd_unlock() sceKernelUnlockLwMutex(&shd_pack_mutex, 1)
static inline shd_fd_t shd_io_open_rw(const char *path) {
	return sceIoOpen(path, SCE_O_CREAT | SCE_O_RDWR, 0777);
}
static inline shd_fd_t shd_io_open_ro(const char *path) {
	return sceIoOpen(path, SCE_O_RDONLY, 0);
}
static inline void shd_io_close(shd_fd_t fd) {
	if (fd >= 0) sceIoClose(fd);
}
static inline int64_t shd_io_size(shd_fd_t fd) {
	SceOff r = sceIoLseek(fd, 0, SCE_SEEK_END);
	return r < 0 ? -1 : (int64_t)r;
}
static inline int shd_io_pread_all(shd_fd_t fd, void *buf, uint32_t size, uint64_t offset) {
	uint32_t done = 0;
	while (done < size) {
		int n = sceIoPread(fd, (uint8_t *)buf + done, size - done, (SceOff)(offset + done));
		if (n <= 0) return 0;
		done += (uint32_t)n;
	}
	return 1;
}
static inline int shd_io_pwrite_all(shd_fd_t fd, const void *buf, uint32_t size, uint64_t offset) {
	uint32_t done = 0;
	while (done < size) {
		int n = sceIoPwrite(fd, (const uint8_t *)buf + done, size - done, (SceOff)(offset + done));
		if (n <= 0) return 0;
		done += (uint32_t)n;
	}
	return 1;
}
#endif

#define SHD_PACK_TABLE_SIZE 32768u /* 512 KiB BSS */
#define SHD_PACK_MAX_USED   24576u /* Keep load factor <= 75% */
#define SHD_PACK_SIZE_BITS  20u
#define SHD_PACK_SIZE_MASK  ((1ull << SHD_PACK_SIZE_BITS) - 1ull) /* Max 1 MiB - 1 per entry */
#define SHD_PACK_PREWARM_BIT (1ull << 63)
#define SHD_PACK_WHERE_MASK  (~SHD_PACK_PREWARM_BIT)
#define SHD_PACK_MAX_OFFSET ((1ull << (63u - SHD_PACK_SIZE_BITS)) - 1ull)

typedef struct {
	uint64_t hash;
	uint64_t where; /* (bit63: prewarm) | (offset << 20) | size; 0 = empty slot */
} shd_pack_record;

static shd_fd_t shd_pack_fd = SHD_FD_INVALID;
static shd_fd_t shd_idx_fd = SHD_FD_INVALID;
static shd_fd_t shd_prewarm_pack_fd = SHD_FD_INVALID;
static uint64_t shd_prewarm_pack_size = 0;
static uint8_t shd_prewarm_loaded = 0;
static uint8_t shd_prewarm_ram_enable = 0;
static uint8_t *shd_prewarm_ram_buf = NULL;
static size_t shd_prewarm_ram_size = 0;
static uint8_t *shd_rw_ram_buf = NULL;
static size_t shd_rw_ram_size = 0;
static size_t shd_rw_ram_cap = 0;
#ifndef VGL_SHADER_PACK_HOST_TEST
static SceUID shd_prewarm_ram_blk = -1;
static SceUID shd_rw_ram_blk = -1;
#endif
static inline int shd_pack_ram_cache_enabled(void) {
	return shd_prewarm_ram_enable != 0;
}
static uint8_t shd_rw_opened = 0;
static uint64_t shd_pack_size = 0;
static uint64_t shd_idx_size = 0;
static shd_pack_record shd_pack_table[SHD_PACK_TABLE_SIZE];
static uint32_t shd_pack_used = 0;
static uint8_t shd_pack_unusable = 0;
static uint32_t shd_pack_hits = 0;
static uint32_t shd_pack_stores = 0;

static shd_pack_record *shd_pack_find_unlocked(uint64_t hash, int for_insert) {
	uint32_t slot = (uint32_t)(hash ^ (hash >> 32)) & (SHD_PACK_TABLE_SIZE - 1u);
	for (uint32_t i = 0; i < SHD_PACK_TABLE_SIZE; i++, slot = (slot + 1u) & (SHD_PACK_TABLE_SIZE - 1u)) {
		shd_pack_record *r = &shd_pack_table[slot];
		if (!r->where)
			return for_insert ? r : NULL;
		if (r->hash == hash)
			return r;
	}
	return NULL;
}

static void shd_pack_close_unlocked(void) {
#ifndef VGL_SHADER_PACK_HOST_TEST
	if (shd_prewarm_ram_blk >= 0) {
		sceKernelFreeMemBlock(shd_prewarm_ram_blk);
		shd_prewarm_ram_blk = -1;
	}
	if (shd_rw_ram_blk >= 0) {
		sceKernelFreeMemBlock(shd_rw_ram_blk);
		shd_rw_ram_blk = -1;
	}
#endif
	shd_prewarm_ram_buf = NULL;
	shd_prewarm_ram_size = 0;
	shd_rw_ram_buf = NULL;
	shd_rw_ram_size = 0;
	shd_rw_ram_cap = 0;
	shd_io_close(shd_pack_fd);
	shd_io_close(shd_idx_fd);
	shd_io_close(shd_prewarm_pack_fd);
	shd_pack_fd = SHD_FD_INVALID;
	shd_idx_fd = SHD_FD_INVALID;
	shd_prewarm_pack_fd = SHD_FD_INVALID;
	shd_prewarm_pack_size = 0;
	shd_prewarm_loaded = 0;
	shd_rw_opened = 0;
	shd_pack_size = 0;
	shd_idx_size = 0;
	shd_pack_used = 0;
	memset(shd_pack_table, 0, sizeof(shd_pack_table));
}

static void shd_pack_stream_idx_unlocked(shd_fd_t idx, int64_t isize, int64_t psize, uint64_t flag_bit, uint64_t *out_valid_idx, uint64_t *out_valid_pak) {
	uint64_t valid_idx_bytes = 0;
	uint64_t valid_pak_end = 0;
	const uint64_t full_records = (uint64_t)isize / sizeof(shd_pack_record);
	shd_pack_record chunk[256]; /* 4 KiB on stack */
	uint64_t pos = 0;
	while (pos < full_records) {
		uint32_t batch = (uint32_t)(full_records - pos);
		if (batch > 256u)
			batch = 256u;
		uint32_t bytes = batch * (uint32_t)sizeof(shd_pack_record);
		if (!shd_io_pread_all(idx, chunk, bytes, pos * sizeof(shd_pack_record)))
			break;
		int truncated = 0;
		for (uint32_t i = 0; i < batch; i++) {
			uint64_t w = chunk[i].where & SHD_PACK_WHERE_MASK;
			uint32_t sz = (uint32_t)(w & SHD_PACK_SIZE_MASK);
			uint64_t off = w >> SHD_PACK_SIZE_BITS;
			if (!w || sz == 0 || off + sz > (uint64_t)psize) {
				truncated = 1;
				break;
			}
			shd_pack_record *slot = shd_pack_find_unlocked(chunk[i].hash, 1);
			if (slot) {
				if (!slot->where) {
					if (shd_pack_used < SHD_PACK_MAX_USED) {
						slot->hash = chunk[i].hash;
						slot->where = w | flag_bit;
						shd_pack_used++;
					}
				} else {
					slot->where = w | flag_bit;
				}
			}
			if (off + sz > valid_pak_end)
				valid_pak_end = off + sz;
			valid_idx_bytes += sizeof(shd_pack_record);
		}
		if (truncated)
			break;
		pos += batch;
	}
	if (out_valid_idx) *out_valid_idx = valid_idx_bytes;
	if (out_valid_pak) *out_valid_pak = valid_pak_end;
}

static void shd_pack_load_prewarm_unlocked(void) {
	if (shd_prewarm_loaded)
		return;
	shd_prewarm_loaded = 1;
#ifndef VGL_SHADER_PACK_HOST_TEST
	static const char *const pak_paths[] = {
		"host0:/loader/shaders_v2.pak",
		"ux0:data/bioshock/loader/shaders_v2.pak",
	};
	static const char *const idx_paths[] = {
		"host0:/loader/shaders_v2.idx",
		"ux0:data/bioshock/loader/shaders_v2.idx",
	};
	for (unsigned i = 0; i < 2; i++) {
		shd_fd_t pak = shd_io_open_ro(pak_paths[i]);
		if (pak < 0)
			continue;
		shd_fd_t idx = shd_io_open_ro(idx_paths[i]);
		if (idx < 0) {
			shd_io_close(pak);
			continue;
		}
		int64_t psize = shd_io_size(pak);
		int64_t isize = shd_io_size(idx);
		if (psize > 0 && isize > 0) {
			uint64_t vp = 0, vi = 0;
			shd_pack_stream_idx_unlocked(idx, isize, psize, SHD_PACK_PREWARM_BIT, &vi, &vp);
			shd_io_close(idx);
			if (vi > 0) {
				shd_prewarm_pack_fd = pak;
				shd_prewarm_pack_size = vp;
#ifndef VGL_SHADER_PACK_HOST_TEST
				if (shd_prewarm_ram_enable && vp > 0 && vp <= (32u << 20) && shd_prewarm_ram_blk < 0) {
					SceSize alloc_sz = (SceSize)((vp + 4095u) & ~4095u);
					SceUID blk = sceKernelAllocMemBlock("vgl_shd_pak", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, alloc_sz, NULL);
					if (blk >= 0) {
						void *base = NULL;
						if (sceKernelGetMemBlockBase(blk, &base) >= 0 && base &&
						    shd_io_pread_all(pak, base, (uint32_t)vp, 0)) {
							shd_prewarm_ram_blk = blk;
							shd_prewarm_ram_buf = (uint8_t *)base;
							shd_prewarm_ram_size = (size_t)vp;
							sceClibPrintf("[shd_pack] preloaded %u KiB into RAM\n", (unsigned)(vp >> 10));
						} else {
							sceKernelFreeMemBlock(blk);
						}
					}
				}
#endif
				return;
			}
		} else {
			shd_io_close(idx);
		}
		shd_io_close(pak);
	}
#endif
}

static int shd_pack_open_unlocked(const char *dir, int for_write) {
	shd_pack_load_prewarm_unlocked();
	if (!for_write && shd_prewarm_pack_fd >= 0 && !shd_rw_opened)
		return 1;
	if (shd_pack_fd >= 0 && shd_idx_fd >= 0)
		return 1;
	if (shd_pack_unusable || !dir || !dir[0])
		return (!for_write && shd_prewarm_pack_fd >= 0) ? 1 : 0;
	shd_pack_unusable = 1;

	char pak_path[300], idx_path[300];
	snprintf(pak_path, sizeof(pak_path), "%s/shaders_v2.pak", dir);
	snprintf(idx_path, sizeof(idx_path), "%s/shaders_v2.idx", dir);

	shd_fd_t pak = shd_io_open_rw(pak_path);
	shd_fd_t idx = shd_io_open_rw(idx_path);
	if (pak < 0 || idx < 0) {
		shd_io_close(pak);
		shd_io_close(idx);
		return (!for_write && shd_prewarm_pack_fd >= 0) ? 1 : 0;
	}
	int64_t psize = shd_io_size(pak);
	int64_t isize = shd_io_size(idx);
	if (psize < 0 || isize < 0) {
		shd_io_close(pak);
		shd_io_close(idx);
		return (!for_write && shd_prewarm_pack_fd >= 0) ? 1 : 0;
	}

	uint64_t valid_idx_bytes = 0, valid_pak_end = 0;
	shd_pack_stream_idx_unlocked(idx, isize, psize, 0ull, &valid_idx_bytes, &valid_pak_end);

	shd_pack_fd = pak;
	shd_idx_fd = idx;
	shd_pack_size = valid_pak_end;
	shd_idx_size = valid_idx_bytes;
	shd_rw_opened = 1;
	shd_pack_unusable = 0;
#ifndef VGL_SHADER_PACK_HOST_TEST
	if (shd_prewarm_ram_enable && shd_rw_ram_blk < 0 && valid_pak_end <= (8u << 20)) {
		SceSize alloc_sz = (SceSize)(((size_t)valid_pak_end + (1u << 20) + 4095u) & ~4095u);
		SceUID blk = sceKernelAllocMemBlock("vgl_shd_rw", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, alloc_sz, NULL);
		if (blk >= 0) {
			void *base = NULL;
			if (sceKernelGetMemBlockBase(blk, &base) >= 0 && base &&
			    (valid_pak_end == 0 || shd_io_pread_all(pak, base, (uint32_t)valid_pak_end, 0))) {
				shd_rw_ram_blk = blk;
				shd_rw_ram_buf = (uint8_t *)base;
				shd_rw_ram_size = (size_t)valid_pak_end;
				shd_rw_ram_cap = (size_t)alloc_sz;
				sceClibPrintf("[shd_pack] preloaded rw %u KiB (cap %u KiB) into RAM\n",
				              (unsigned)(valid_pak_end >> 10), (unsigned)(alloc_sz >> 10));
			} else {
				sceKernelFreeMemBlock(blk);
			}
		}
	}
#endif
	return 1;
}

static int shd_pack_open(const char *dir) {
	shd_lock_init();
	shd_lock();
	int ok = shd_pack_open_unlocked(dir, 0);
	shd_unlock();
	return ok;
}

static __attribute__((unused)) int shd_pack_lookup(const char *dir, uint64_t hash, uint64_t *out_offset, uint32_t *out_size) {
	shd_lock_init();
	shd_lock();
	int found = 0;
	if (shd_pack_open_unlocked(dir, 0)) {
		shd_pack_record *r = shd_pack_find_unlocked(hash, 0);
		if (r && r->where) {
			uint64_t w = r->where & SHD_PACK_WHERE_MASK;
			if (out_offset) *out_offset = w >> SHD_PACK_SIZE_BITS;
			if (out_size) *out_size = (uint32_t)(w & SHD_PACK_SIZE_MASK);
			found = 1;
		}
	}
	shd_unlock();
	return found;
}

/* Reads a single entry into a freshly allocated buffer via RAM cache or pread. */
static int shd_pack_read_alloc(const char *dir, uint64_t hash, void **out_buf, size_t *out_size) {
	uint64_t off = 0;
	uint32_t sz = 0;
	shd_fd_t fd = SHD_FD_INVALID;
	int is_prewarm = 0;
	int have_ram = 0;

	shd_lock_init();
	shd_lock();
	if (shd_pack_open_unlocked(dir, 0)) {
		shd_pack_record *r = shd_pack_find_unlocked(hash, 0);
		if ((!r || !r->where) && !shd_rw_opened && dir && dir[0]) {
			if (shd_pack_open_unlocked(dir, 1))
				r = shd_pack_find_unlocked(hash, 0);
		}
		if (r && r->where) {
			uint64_t w = r->where & SHD_PACK_WHERE_MASK;
			off = w >> SHD_PACK_SIZE_BITS;
			sz = (uint32_t)(w & SHD_PACK_SIZE_MASK);
			is_prewarm = (r->where & SHD_PACK_PREWARM_BIT) != 0;
			if (is_prewarm) {
				fd = shd_prewarm_pack_fd;
				have_ram = (shd_prewarm_ram_buf && off + sz <= shd_prewarm_ram_size);
			} else {
				fd = shd_pack_fd;
				have_ram = (shd_rw_ram_buf && off + sz <= shd_rw_ram_size);
			}
		}
	}
	shd_unlock();

	if ((fd < 0 && !have_ram) || sz == 0)
		return 0;
	void *buf = shd_alloc(sz);
	if (!buf)
		return 0;

	int copied = 0;
	shd_lock();
	{
		const uint8_t *ram_base = is_prewarm ? shd_prewarm_ram_buf : shd_rw_ram_buf;
		const size_t ram_sz = is_prewarm ? shd_prewarm_ram_size : shd_rw_ram_size;
		if (ram_base && off + sz <= ram_sz) {
			memcpy(buf, ram_base + off, sz);
			copied = 1;
		}
	}
	shd_unlock();

	if (!copied && (fd < 0 || !shd_io_pread_all(fd, buf, sz, off))) {
		shd_dealloc(buf);
		return 0;
	}
	*out_buf = buf;
	*out_size = sz;
	shd_pack_hits++;
	return 1;
}

static __attribute__((unused)) uint64_t shd_pack_lookup_where(const char *dir, uint64_t hash) {
	if (!hash)
		return 0;
	shd_lock_init();
	shd_lock();
	uint64_t where = 0;
	if (shd_pack_open_unlocked(dir, 0)) {
		shd_pack_record *r = shd_pack_find_unlocked(hash, 0);
		if (r && r->where)
			where = r->where;
	}
	shd_unlock();
	return where;
}

static int shd_pack_alias_unlocked(uint64_t alias_hash, uint64_t where) {
	if (!alias_hash || !where)
		return 0;
	if (where & SHD_PACK_PREWARM_BIT) {
		shd_pack_record *slot = shd_pack_find_unlocked(alias_hash, 1);
		if (!slot)
			return 0;
		if (!slot->where && shd_pack_used < SHD_PACK_MAX_USED) {
			slot->hash = alias_hash;
			slot->where = where;
			shd_pack_used++;
		}
		return 1;
	}
	uint32_t sz = (uint32_t)(where & SHD_PACK_SIZE_MASK);
	uint64_t off = where >> SHD_PACK_SIZE_BITS;
	if (sz == 0 || off + sz > shd_pack_size || shd_idx_fd < 0)
		return 0;
	shd_pack_record *slot = shd_pack_find_unlocked(alias_hash, 1);
	if (!slot)
		return 0;
	if (slot->where == where)
		return 1;
	if (!slot->where && shd_pack_used >= SHD_PACK_MAX_USED)
		return 0;
	shd_pack_record rec;
	rec.hash = alias_hash;
	rec.where = where;
	if (!shd_io_pwrite_all(shd_idx_fd, &rec, (uint32_t)sizeof(rec), shd_idx_size))
		return 0;
	if (!slot->where)
		shd_pack_used++;
	slot->hash = alias_hash;
	slot->where = where;
	shd_idx_size += sizeof(rec);
	return 1;
}

static __attribute__((unused)) int shd_pack_alias(const char *dir, uint64_t alias_hash, uint64_t where) {
	if (!alias_hash || !where)
		return 0;
	shd_lock_init();
	shd_lock();
	int ok = 0;
	if (shd_pack_open_unlocked(dir, (where & SHD_PACK_PREWARM_BIT) ? 0 : 1))
		ok = shd_pack_alias_unlocked(alias_hash, where);
	shd_unlock();
	return ok;
}

static int shd_pack_append_with_alias(const char *dir, uint64_t hash, uint64_t alias_hash, const void *data, uint32_t size) {
	if (!data || size == 0 || size > SHD_PACK_SIZE_MASK)
		return 0;
	shd_lock_init();
	shd_lock();
	if (!shd_pack_open_unlocked(dir, 1)) {
		shd_unlock();
		return 0;
	}
	shd_pack_record *existing = shd_pack_find_unlocked(hash, 1);
	if (!existing) {
		shd_unlock();
		return 0;
	}
	uint64_t where = 0;
	if (existing->where && (uint32_t)(existing->where & SHD_PACK_SIZE_MASK) == size) {
		where = existing->where;
	} else {
		if (!existing->where && shd_pack_used >= SHD_PACK_MAX_USED) {
			shd_unlock();
			return 0;
		}
		uint64_t off = shd_pack_size;
		if (off > SHD_PACK_MAX_OFFSET) {
			shd_unlock();
			return 0;
		}
		if (!shd_io_pwrite_all(shd_pack_fd, data, size, off)) {
			shd_unlock();
			return 0;
		}
		shd_pack_record rec;
		rec.hash = hash;
		rec.where = (off << SHD_PACK_SIZE_BITS) | (uint64_t)size;
		if (!shd_io_pwrite_all(shd_idx_fd, &rec, (uint32_t)sizeof(rec), shd_idx_size)) {
			shd_unlock();
			return 0;
		}
		if (!existing->where)
			shd_pack_used++;
		existing->hash = hash;
		existing->where = rec.where;
		shd_pack_size = off + size;
		shd_idx_size += sizeof(rec);
		shd_pack_stores++;
		if (shd_rw_ram_buf && off + size <= shd_rw_ram_cap) {
			memcpy(shd_rw_ram_buf + off, data, size);
			if (off + size > shd_rw_ram_size)
				shd_rw_ram_size = (size_t)(off + size);
		}
		where = rec.where;
	}
	if (alias_hash && alias_hash != hash && where)
		shd_pack_alias_unlocked(alias_hash, where);
	shd_unlock();
	return 1;
}

static __attribute__((unused)) int shd_pack_append(const char *dir, uint64_t hash, const void *data, uint32_t size) {
	return shd_pack_append_with_alias(dir, hash, 0, data, size);
}

#ifndef VGL_SHADER_PACK_HOST_TEST
void vglShaderPackEnableRamCache(GLboolean enable) {
	shd_prewarm_ram_enable = enable ? 1u : 0u;
}

GLboolean vglShaderPackReleaseRamCache(void) {
	shd_lock_init();
	shd_lock();
	SceUID b0 = shd_prewarm_ram_blk;
	SceUID b1 = shd_rw_ram_blk;
	shd_prewarm_ram_blk = -1;
	shd_rw_ram_blk = -1;
	shd_prewarm_ram_buf = NULL;
	shd_prewarm_ram_size = 0;
	shd_rw_ram_buf = NULL;
	shd_rw_ram_size = 0;
	shd_rw_ram_cap = 0;
	shd_unlock();
	if (b0 >= 0) sceKernelFreeMemBlock(b0);
	if (b1 >= 0) sceKernelFreeMemBlock(b1);
	if (b0 >= 0 || b1 >= 0) {
		sceClibPrintf("[shd_pack] released RAM cache for texture pool growth\n");
		return GL_TRUE;
	}
	return GL_FALSE;
}
#endif

#endif
