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
 * mem_utils.c:
 * Utilities for memory management
 */

#include "../shared.h"

GLboolean has_cached_mem = GL_FALSE; // Flag for whether to use cached memory for mempools or not

#ifndef HAVE_CUSTOM_HEAP
static void *mempool_mspace[VGL_MEM_ALL - 1] = {}; // sceClibMspace heaps
#endif
static void *mempool_addr[VGL_MEM_ALL] = {}; // Base addresses of heap memblocks
void *vgl_mem_vram_base(void) { return mempool_addr[VGL_MEM_VRAM]; }
static void *mempool_end[VGL_MEM_ALL] = {}; // Addresses of heap memblocks ends
static size_t mempool_size[VGL_MEM_ALL] = {}; // Sizes (in bytes) of heap memblocks

GLboolean vgl_has_cdlg_support = GL_TRUE;

#ifdef HAVE_WRAPPED_ALLOCATORS
void *__real_calloc(uint32_t nmember, uint32_t size);
void __real_free(void *addr);
void *__real_malloc(uint32_t size);
void *__real_memalign(uint32_t alignment, uint32_t size);
void *__real_realloc(void *ptr, uint32_t size);
#endif

#define VGL_GC_SPILL_CHUNK_ITEMS 1024
#define VGL_GC_SPILL_MAX_CHUNKS 256

typedef struct vgl_gc_spill_chunk {
	struct vgl_gc_spill_chunk *next;
	size_t count;
	void *items[VGL_GC_SPILL_CHUNK_ITEMS];
} vgl_gc_spill_chunk;

typedef struct {
	vgl_gc_spill_chunk *head;
	vgl_gc_spill_chunk *tail;
	size_t chunk_count;
	size_t dropped;
} vgl_gc_spill_queue;

static vgl_gc_spill_queue frame_purge_spill[FRAME_PURGE_SLOTS];

static void *vgl_gc_metadata_alloc(size_t size) {
#ifdef HAVE_WRAPPED_ALLOCATORS
	return __real_calloc(1, size);
#else
	return calloc(1, size);
#endif
}

static void vgl_gc_metadata_free(void *ptr) {
#ifdef HAVE_WRAPPED_ALLOCATORS
	__real_free(ptr);
#else
	free(ptr);
#endif
}

static int vgl_gc_spill_push(vgl_gc_spill_queue *queue, void *ptr) {
	if (!queue || !ptr)
		return 0;

	vgl_gc_spill_chunk *chunk = queue->tail;
	if (!chunk || chunk->count == VGL_GC_SPILL_CHUNK_ITEMS) {
		if (queue->chunk_count == VGL_GC_SPILL_MAX_CHUNKS) {
			queue->dropped++;
			return 0;
		}
		chunk = vgl_gc_metadata_alloc(sizeof(*chunk));
		if (!chunk) {
			queue->dropped++;
			return 0;
		}
		if (queue->tail)
			queue->tail->next = chunk;
		else
			queue->head = chunk;
		queue->tail = chunk;
		queue->chunk_count++;
	}
	chunk->items[chunk->count++] = ptr;
	return 1;
}

static int vgl_gc_release_spill_sentinel(void *ptr, void (*release)(void *)) {
	for (size_t row = 0; row < FRAME_PURGE_SLOTS; row++) {
		vgl_gc_spill_queue *queue = &frame_purge_spill[row];
		if (ptr != queue)
			continue;

		vgl_gc_spill_chunk *chunk = queue->head;
		while (chunk) {
			vgl_gc_spill_chunk *next = chunk->next;
			if (release) {
				for (size_t i = 0; i < chunk->count; i++)
					release(chunk->items[i]);
			}
			vgl_gc_metadata_free(chunk);
			chunk = next;
		}
#ifdef DEBUG_GC
		if (queue->dropped)
			vgl_log("Garbage collector spill dropped %u deferred frees.\n", (unsigned)queue->dropped);
#endif
		queue->head = NULL;
		queue->tail = NULL;
		queue->chunk_count = 0;
		queue->dropped = 0;
		return 1;
	}
	return 0;
}

void vgl_gc_mark_dirty(void *ptr) {
	if (!ptr || (unsigned)frame_purge_idx >= FRAME_PURGE_SLOTS)
		return;

	const int primary_capacity = FRAME_PURGE_LIST_SIZE - 1;
	if (frame_elem_purge_idx < primary_capacity) {
		frame_purge_list[frame_purge_idx][frame_elem_purge_idx++] = ptr;
		return;
	}

	vgl_gc_spill_queue *queue = &frame_purge_spill[frame_purge_idx];
	if (frame_elem_purge_idx == primary_capacity)
		frame_purge_list[frame_purge_idx][frame_elem_purge_idx++] = queue;
	if (vgl_gc_spill_push(queue, ptr))
		frame_elem_purge_idx++;
}

#ifdef HAVE_CUSTOM_HEAP

// Lightweighted mutexes for thread-safeness
#ifndef HAVE_SINGLE_THREADED_GC
static SceKernelLwMutexWork tm_mutexes[VGL_MEM_ALL - 1] = {};
static SceKernelLwMutexWork header_mutex;
#define tm_lock_mutex(mtx) sceKernelLockLwMutex(mtx, 1, NULL);
#define tm_unlock_mutex(mtx) sceKernelUnlockLwMutex(mtx, 1);
#else
#define tm_lock_mutex(mtx)
#define tm_unlock_mutex(mtx)
#endif

// Minimum size in bytes for a block (header + footer)
#define MIN_FREE_BLOCK_SIZE (8)

// Memblock header
typedef struct tm_block_s {
	struct tm_block_s *next;
	struct tm_block_s *prev;
	uintptr_t base;
	uint32_t size;
	vglMemType type;
	GLboolean used;
} tm_block_t;

static tm_block_t *tm_alloclist[VGL_MEM_ALL - 1] = {}; // Lists of allocated blocks
static tm_block_t *tm_freelist[VGL_MEM_ALL - 1] = {}; // Lists of available free blocks
static uint32_t tm_free[VGL_MEM_ALL - 1] = {}; // Amount of raw free memory per heap type
static uint32_t tm_max_failed_alloc[VGL_MEM_ALL - 1] = {}; // Last requested allocation size in bytes that failed

#define HEADERS_PER_CHUNK (8192) // Number of headers to alloc per chunk when headers list is exhausted
static tm_block_t *tm_free_headers = NULL; // Available memblock headers list
static uintptr_t tm_header_lo = 0, tm_header_hi = 0; // Bounds of the header chunks

/*
 * Get a new memblock header for an allocation.
 * Here we use malloc-ed pointers rather than appending the actual header on the block itself
 * so that these headers are fast to access by the CPU (since vitaGL uses uncached memory by default.
 */
static tm_block_t *heap_blk_new(void) {
	tm_lock_mutex(&header_mutex)
	if (!tm_free_headers) {
		vgl_log("Extending heap headers list with an extra chunk.\n");
#ifdef HAVE_WRAPPED_ALLOCATORS
		tm_block_t *chunk = __real_malloc(sizeof(tm_block_t) * HEADERS_PER_CHUNK);
#else
		tm_block_t *chunk = malloc(sizeof(tm_block_t) * HEADERS_PER_CHUNK);
#endif
		
#ifndef SKIP_ERROR_HANDLING
		if (!chunk) {
			vgl_log("%s:%d Out of memory: cannot allocate new headers for memory blocks!\n", __FILE__, __LINE__);	
			tm_unlock_mutex(&header_mutex)
			return NULL;
		}
#endif
		for (int i = 0; i < HEADERS_PER_CHUNK - 1; i++) {
			chunk[i].next = &chunk[i + 1];
		}
		if (!tm_header_lo || (uintptr_t)chunk < tm_header_lo)
			tm_header_lo = (uintptr_t)chunk;
		if ((uintptr_t)&chunk[HEADERS_PER_CHUNK] > tm_header_hi)
			tm_header_hi = (uintptr_t)&chunk[HEADERS_PER_CHUNK];
		chunk[HEADERS_PER_CHUNK - 1].next = NULL;
		tm_free_headers = &chunk[0];
	}
	tm_block_t *h = tm_free_headers;
	tm_free_headers = h->next;
	tm_unlock_mutex(&header_mutex)
	
	vgl_memset(h, 0, sizeof(tm_block_t));
	return h;
}

// Release a memblock header
#ifdef HAVE_GROW_POOL
// HAVE_GROW_POOL: the VGL_MEM_BUDGET pool is not one block made at init but
// grows by OS memory blocks ("extents") when every pool is full, so memory the
// application left free in the system is reachable before the newlib heap.
// Blocks never merge across two extents: each has its own bounds.
#define VGL_GROW_MAX_EXTENTS 64
#define VGL_GROW_STEP (2 * 1024 * 1024)
#define VGL_GROW_MAX_EXTENTS_OR_0 VGL_GROW_MAX_EXTENTS
static uintptr_t grow_base[VGL_GROW_MAX_EXTENTS], grow_end[VGL_GROW_MAX_EXTENTS];
static unsigned grow_active_extents = 0;
static int grow_count = 0;
#ifndef HAVE_SINGLE_THREADED_GC
static SceKernelLwMutexWork grow_mutex;
#endif
uint32_t vgl_grow_user_floor = 9 * 1024 * 1024; // User memory left to the system and the application (preserves 8.25 MiB TLazyArray window)
uint32_t vgl_grow_cdram_floor = 0; // VGL_MEM_BUDGET holds only evictable 2D textures, so all OS CDRAM can be shrunk back on LoadMap
#endif

#ifndef VGL_GROW_MAX_EXTENTS_OR_0
#define VGL_GROW_MAX_EXTENTS_OR_0 0
#endif

// Bounds of the memory a block of this type at this address may merge within
static inline __attribute__((always_inline)) void heap_bounds(vglMemType type, uintptr_t addr, uintptr_t *lo, uintptr_t *hi) {
#ifdef HAVE_GROW_POOL
	if (type == VGL_MEM_BUDGET && __atomic_load_n(&grow_active_extents, __ATOMIC_ACQUIRE) != 0u) {
		for (int i = 0; i < VGL_GROW_MAX_EXTENTS; i++) {
			uintptr_t g_end = __atomic_load_n(&grow_end[i], __ATOMIC_ACQUIRE);
			if (g_end && addr >= grow_base[i] && addr < g_end) {
				*lo = grow_base[i];
				*hi = g_end;
				return;
			}
		}
	}
#endif
	*lo = (uintptr_t)mempool_addr[type];
	*hi = (uintptr_t)mempool_end[type];
}

static inline __attribute__((always_inline)) void heap_blk_release(tm_block_t *block) {
	tm_lock_mutex(&header_mutex)
	block->next = tm_free_headers;
	tm_free_headers = block;
	tm_unlock_mutex(&header_mutex)
}

// Insert a new block in the free blocks list
static void heap_blk_insert_free(tm_block_t *block) {
	block->used = GL_FALSE;
	uint32_t incoming_size = block->size;

	*(tm_block_t **)block->base = block;
	*(tm_block_t **)(block->base + block->size - 4) = block;
	
	uintptr_t bounds_lo, bounds_hi;
	heap_bounds(block->type, block->base, &bounds_lo, &bounds_hi);

	uintptr_t right_addr = block->base + block->size;
	if (right_addr < bounds_hi) {
		tm_block_t *right = *(tm_block_t **)right_addr;
		if (right->used == GL_FALSE) {
			if (right->prev)
				right->prev->next = right->next;
			else
				tm_freelist[block->type] = right->next;
			if (right->next)
				right->next->prev = right->prev;

			block->size += right->size;
			*(tm_block_t **)(block->base + block->size - 4) = block;
			heap_blk_release(right);
		}
	}

	uintptr_t left_footer_addr = block->base - 4;
	if (left_footer_addr >= bounds_lo) {
		tm_block_t *left = *(tm_block_t **)left_footer_addr;
		if (left->used == GL_FALSE) {
			if (left->prev)
				left->prev->next = left->next;
			else
				tm_freelist[block->type] = left->next;
			if (left->next)
				left->next->prev = left->prev;

			left->size += block->size;
			*(tm_block_t **)(left->base + left->size - 4) = left;
			heap_blk_release(block);
			block = left;
		}
	}

	tm_free[block->type] += incoming_size;

	block->prev = NULL;
	block->next = tm_freelist[block->type];
	if (tm_freelist[block->type])
		tm_freelist[block->type]->prev = block;
	tm_freelist[block->type] = block;
}

// Allocs a new block and returns it
static tm_block_t *heap_blk_alloc(int32_t type, uint32_t size, uint32_t alignment) {
	tm_block_t *curblk = tm_freelist[type];
	tm_block_t *prevblk = NULL;
#ifdef HAVE_TWO_ENDED_HEAP
	// The lowest block that fits: vitaGL fills its pools from the bottom while the application's
	// borrowed blocks come from the top (vgl_memalign_top), so free memory stays in one piece
	// between them instead of between interleaved small blocks
	tm_block_t *lowest = NULL;
	for (tm_block_t *b = curblk; b; b = b->next) {
		if (lowest && b->base >= lowest->base)
			continue;
		uint32_t skip = VGL_ALIGN(b->base + 4, alignment) - 4 - b->base;
		if (skip != 0) {
			while (skip < MIN_FREE_BLOCK_SIZE)
				skip += alignment;
		}
		if (skip + size <= b->size)
			lowest = b;
	}
	if (!lowest)
		return NULL;
	curblk = lowest;
	prevblk = lowest->prev;
#endif

	while (curblk) {
		uint32_t skip = VGL_ALIGN(curblk->base + 4, alignment) - 4 - curblk->base;
		if (skip != 0) {
			while (skip < MIN_FREE_BLOCK_SIZE) {
				skip += alignment;
			}
		}

		if (skip + size <= curblk->size) {
			tm_block_t *skipblk = NULL;
			tm_block_t *unusedblk = NULL;

			uint32_t remaining = curblk->size - skip - size;
			GLboolean has_extra_block = remaining >= MIN_FREE_BLOCK_SIZE;

			if (skip != 0) {
				skipblk = heap_blk_new();
				if (!skipblk)
					return NULL;
			}

			if (has_extra_block) {
				unusedblk = heap_blk_new();
				if (!unusedblk) {
					if (skipblk)
						heap_blk_release(skipblk);
					return NULL;
				}
			}

			if (prevblk)
				prevblk->next = curblk->next;
			else
				tm_freelist[type] = curblk->next;
			if (curblk->next)
				curblk->next->prev = prevblk;
			tm_free[type] -= curblk->size;

			if (skip != 0) {
				skipblk->type = curblk->type;
				skipblk->base = curblk->base;
				skipblk->size = skip;

				curblk->base += skip;
				curblk->size -= skip;
			}

			if (has_extra_block) {
				unusedblk->type = curblk->type;
				unusedblk->base = curblk->base + size;
				unusedblk->size = remaining;
				curblk->size = size;
			}

			curblk->used = GL_TRUE;
			*(tm_block_t **)curblk->base = curblk;
			*(tm_block_t **)(curblk->base + curblk->size - 4) = curblk;
			curblk->prev = NULL;
			curblk->next = tm_alloclist[type];
			if (tm_alloclist[type])
				tm_alloclist[type]->prev = curblk;
			tm_alloclist[type] = curblk;

			if (skip != 0)
				heap_blk_insert_free(skipblk);

			if (has_extra_block)
				heap_blk_insert_free(unusedblk);

			return curblk;
		}

		prevblk = curblk;
		curblk = curblk->next;
	}

	return NULL;
}

// Frees a previously allocated block
static void heap_blk_free(uintptr_t base, vglMemType type) {
	if ((uint32_t)type >= VGL_MEM_EXTERNAL)
		return;
	tm_lock_mutex(&tm_mutexes[type])

	tm_block_t **slot = (tm_block_t **)(base - 4);
	tm_block_t *block = *slot;

#ifndef SKIP_ERROR_HANDLING
	if (!block || block->base + 4 != base) {
		tm_unlock_mutex(&tm_mutexes[type])
		vgl_log("%s:%d A heap overflow or double free was detected on pointer: 0x%08X!\n", __FILE__, __LINE__, base);
		return;
	}
#endif
	*slot = NULL;
	
	if (block->prev)
		block->prev->next = block->next;
	else
		tm_alloclist[type] = block->next;
	if (block->next)
		block->next->prev = block->prev;

	block->next = NULL;
	block->prev = NULL;

	heap_blk_insert_free(block);
	tm_unlock_mutex(&tm_mutexes[type])
}

// Initializes heap setup
static void heap_init(void) {
	for (int i = 0; i < VGL_MEM_ALL - 1; i++) {
		tm_alloclist[i] = NULL;
		tm_freelist[i] = NULL;
		tm_free[i] = 0;
	}
}

// Extends the heap setup with a new heap type
static void heap_extend(int32_t type, void *base, uint32_t size) {
	tm_max_failed_alloc[type] = size + 1;
	tm_block_t *block = heap_blk_new();
	block->next = NULL;
	block->type = type;
	block->base = (uintptr_t)base;
	block->size = size;
	heap_blk_insert_free(block);
}

#ifdef HAVE_TWO_ENDED_HEAP
static void *heap_alloc_top(int32_t type, uint32_t size, uint32_t alignment);
// Blocks under 256 KiB (shader binaries, buffers, small textures) go to the top with the
// application's borrowed blocks, so the bottom holds only large blocks, mostly textures the
// texture cache can move: among large blocks thousands of small ones kept every hole small
// (BioShock: 3983 blocks under 4 KiB in CDRAM, the largest of 2231 free holes 1.3 MiB with
// 16 MiB free; with only those under 16 KiB moved, 100 holes, the largest 1.8 MiB)
#define VGL_SMALL_BLOCK_SIZE (256 * 1024)
#endif

// Allocates memory from the requested heap type
static void *heap_alloc(int32_t type, uint32_t size, uint32_t alignment) {
	size = VGL_ALIGN(size, 4);
	if (alignment < 4)
		alignment = 4;
#ifdef HAVE_TWO_ENDED_HEAP
	if (size < VGL_SMALL_BLOCK_SIZE) {
		void *top = heap_alloc_top(type, size, alignment);
		if (top)
			return top;
	}
#endif
	tm_lock_mutex(&tm_mutexes[type])
	tm_block_t *block = heap_blk_alloc(type, size + MIN_FREE_BLOCK_SIZE, alignment);
	tm_unlock_mutex(&tm_mutexes[type])
	if (!block) {
		tm_max_failed_alloc[type] = size;
		return NULL;
	}

	return (void *)(block->base + 4);
}

#ifdef HAVE_TWO_ENDED_HEAP
// Allocates at the top end of the highest free block that fits (see heap_blk_alloc)
static void *heap_alloc_top(int32_t type, uint32_t size, uint32_t alignment) {
	size = VGL_ALIGN(size, 4);
	if (alignment < 4)
		alignment = 4;
	uint32_t total = size + MIN_FREE_BLOCK_SIZE;
	tm_lock_mutex(&tm_mutexes[type])
	tm_block_t *best = NULL;
	uintptr_t best_at = 0;
	for (tm_block_t *b = tm_freelist[type]; b; b = b->next) {
		uintptr_t end = b->base + b->size;
		if (b->size < total || (best && b->base <= best->base))
			continue;
		uintptr_t at = ((end - total + 4) & ~(uintptr_t)(alignment - 1)) - 4;
		while (at > b->base && at - b->base < MIN_FREE_BLOCK_SIZE && at >= alignment)
			at -= alignment;
		if (at < b->base || (at != b->base && at - b->base < MIN_FREE_BLOCK_SIZE))
			continue;
		best = b;
		best_at = at;
	}
	if (!best) {
		tm_unlock_mutex(&tm_mutexes[type])
		return NULL;
	}
	tm_block_t *low = NULL;
	if (best_at != best->base) {
		low = heap_blk_new();
		if (!low) {
			tm_unlock_mutex(&tm_mutexes[type])
			return NULL;
		}
	}
	if (best->prev)
		best->prev->next = best->next;
	else
		tm_freelist[type] = best->next;
	if (best->next)
		best->next->prev = best->prev;
	tm_free[type] -= best->size;
	uintptr_t end = best->base + best->size;
	if (low) {
		low->type = best->type;
		low->base = best->base;
		low->size = best_at - best->base;
	}
	best->base = best_at;
	best->size = end - best_at; // the few bytes above the aligned end stay with the block
	best->used = GL_TRUE;
	*(tm_block_t **)best->base = best;
	*(tm_block_t **)(best->base + best->size - 4) = best;
	best->prev = NULL;
	best->next = tm_alloclist[type];
	if (tm_alloclist[type])
		tm_alloclist[type]->prev = best;
	tm_alloclist[type] = best;
	if (low)
		heap_blk_insert_free(low);
	tm_unlock_mutex(&tm_mutexes[type])
	return (void *)(best->base + 4);
}
#endif

// Attempt to extend an allocated block with nearby unused blocks
static GLboolean heap_blk_try_extend(vglMemType type, tm_block_t *block, uint32_t new_size) {
	uintptr_t bounds_lo, bounds_hi;
	heap_bounds(type, block->base, &bounds_lo, &bounds_hi);
	uintptr_t target_base = block->base + block->size;
	if (target_base >= bounds_hi)
		return GL_FALSE;

	tm_block_t *curblk = *(tm_block_t **)target_base;
	if (curblk->used == GL_TRUE)
		return GL_FALSE;

	uint32_t available = block->size + curblk->size;
	if (available < new_size)
		return GL_FALSE;

	uint32_t needed_from_free = new_size - block->size;
	if (curblk->prev)
		curblk->prev->next = curblk->next;
	else
		tm_freelist[type] = curblk->next;
	if (curblk->next)
		curblk->next->prev = curblk->prev;

	if (needed_from_free == curblk->size) {
		tm_free[type] -= curblk->size;
		heap_blk_release(curblk);
	} else {
		curblk->base += needed_from_free;
		curblk->size -= needed_from_free;
		tm_free[type] -= needed_from_free;
		*(tm_block_t **)curblk->base = curblk;
		curblk->prev = NULL;
		curblk->next = tm_freelist[type];
		if (tm_freelist[type])
			tm_freelist[type]->prev = curblk;
		tm_freelist[type] = curblk;
	}
	
	block->size = new_size;
	*(tm_block_t **)(block->base + block->size - 4) = block;

	return GL_TRUE;
}

// realloc equivalent for heap
static void *heap_realloc(vglMemType type, void *ptr, uint32_t size) {
	if ((uint32_t)type >= VGL_MEM_EXTERNAL)
		return NULL;
	size = VGL_ALIGN(size, 4);
	// Check for memory corruption
	uint32_t real_size = size + MIN_FREE_BLOCK_SIZE;
	tm_lock_mutex(&tm_mutexes[type]);
	tm_block_t **slot = (tm_block_t **)((uintptr_t)ptr - 4);
	tm_block_t *block = *slot;
#ifndef SKIP_ERROR_HANDLING
	if (!block || block->base + 4 != (uintptr_t)ptr) {
		tm_unlock_mutex(&tm_mutexes[type]);
		vgl_log("%s:%d Corrupted block during realloc: 0x%08X!\n", __FILE__, __LINE__, (uintptr_t)ptr);
		return NULL;
	}
#endif

	// If the block size is big enough to contain the new size, just return the block itself
	if (real_size <= block->size) {
		tm_unlock_mutex(&tm_mutexes[type]);
		return ptr;
	}

	uint32_t old_blk_size = block->size;
	// Attempt to merge nearby blocks to fullfill the request
	int extended = heap_blk_try_extend(type, block, real_size);
	tm_unlock_mutex(&tm_mutexes[type]);
	if (extended) {
		return ptr;
	}

	// Everything failed, so alloc a new block of the requested size and move data on it
	void *newptr = heap_alloc(type, size, MEM_ALIGNMENT);
	if (newptr) {
		uint32_t copy_size = old_blk_size > MIN_FREE_BLOCK_SIZE ? (old_blk_size - MIN_FREE_BLOCK_SIZE) : 0;
		if (copy_size > size)
			copy_size = size;
		if (copy_size)
			vgl_fast_memcpy(newptr, ptr, copy_size);
		heap_blk_free((uintptr_t)ptr, type);
	}
	return newptr;
}
#endif

#ifdef PHYCONT_ON_DEMAND
void *vgl_alloc_phycont_block(uint32_t size) {
	size = VGL_ALIGN(size, 1024 * 1024);
	SceUID blk = sceKernelAllocMemBlock("phycont_blk", has_cached_mem ? SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW : SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW, size, NULL);

	if (blk < 0)
		return NULL;

	void *res;
	sceKernelGetMemBlockBase(blk, &res);
	sceGxmMapMemory(res, size, SCE_GXM_MEMORY_ATTRIB_RW);

	return res;
}
#endif

void vgl_mem_init(size_t size_ram, size_t size_cdram, size_t size_phycont, size_t size_cdlg) {
	vgl_has_cdlg_support = GL_TRUE;

	if (!has_cached_mem && size_ram > 0xC800000) // Vita has a smaller address mapping for uncached mem
		size_ram = 0xC800000;

	mempool_size[VGL_MEM_VRAM] = VGL_ALIGN(size_cdram, 256 * 1024);
	mempool_size[VGL_MEM_RAM] = VGL_ALIGN(size_ram, 4 * 1024);
#ifdef PHYCONT_ON_DEMAND
	mempool_size[VGL_MEM_PHYCONT] = 0;
#else
	mempool_size[VGL_MEM_PHYCONT] = VGL_ALIGN(size_phycont, 1024 * 1024);
#endif
	mempool_size[VGL_MEM_BUDGET] = VGL_ALIGN(size_cdlg, 4 * 1024);

#ifdef HAVE_CUSTOM_HEAP
	// Initialize heap
#ifndef HAVE_SINGLE_THREADED_GC
	sceKernelCreateLwMutex(&header_mutex, "header mutex alloc", 0, 0, NULL);
#ifdef HAVE_GROW_POOL
	sceKernelCreateLwMutex(&grow_mutex, "grow pool mutex", 0, 0, NULL);
	if (!mempool_size[VGL_MEM_BUDGET])
		sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_BUDGET], "cdlg heap mutex", 0, 0, NULL);
#endif
#endif
	heap_init();
#endif

	SceUID mempool_id[VGL_MEM_ALL - 1] = {}; // UIDs of heap memblocks
	if (mempool_size[VGL_MEM_VRAM]) {
		mempool_id[VGL_MEM_VRAM] = sceKernelAllocMemBlock("cdram_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, mempool_size[VGL_MEM_VRAM], NULL);
#if defined(HAVE_CUSTOM_HEAP) && !defined(HAVE_SINGLE_THREADED_GC)
		sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_VRAM], "cdram heap mutex", 0, 0, NULL);
#endif
	}
	if (has_cached_mem) {
		if (mempool_size[VGL_MEM_RAM]) {
			mempool_id[VGL_MEM_RAM] = sceKernelAllocMemBlock("ram_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, mempool_size[VGL_MEM_RAM], NULL);
#if defined(HAVE_CUSTOM_HEAP) && !defined(HAVE_SINGLE_THREADED_GC)
			sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_RAM], "ram heap mutex", 0, 0, NULL);
#endif
		}
		if (mempool_size[VGL_MEM_PHYCONT]) {
			mempool_id[VGL_MEM_PHYCONT] = sceKernelAllocMemBlock("phycont_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW, mempool_size[VGL_MEM_PHYCONT], NULL);
#if defined(HAVE_CUSTOM_HEAP) && !defined(HAVE_SINGLE_THREADED_GC)
			sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_PHYCONT], "phycont heap mutex", 0, 0, NULL);
#endif
		}
		if (mempool_size[VGL_MEM_BUDGET]) {
			mempool_id[VGL_MEM_BUDGET] = sceKernelAllocMemBlock("cdlg_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_CDIALOG_RW, mempool_size[VGL_MEM_BUDGET], NULL);
			vgl_has_cdlg_support = GL_FALSE;
#if defined(HAVE_CUSTOM_HEAP) && !defined(HAVE_SINGLE_THREADED_GC)
			sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_BUDGET], "cdlg heap mutex", 0, 0, NULL);
#endif
		}
	} else {
		if (mempool_size[VGL_MEM_RAM]) {
			mempool_id[VGL_MEM_RAM] = sceKernelAllocMemBlock("ram_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, mempool_size[VGL_MEM_RAM], NULL);
#if defined(HAVE_CUSTOM_HEAP) && !defined(HAVE_SINGLE_THREADED_GC)
			sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_RAM], "ram heap mutex", 0, 0, NULL);
#endif
		}
		if (mempool_size[VGL_MEM_PHYCONT]) {
			mempool_id[VGL_MEM_PHYCONT] = sceKernelAllocMemBlock("phycont_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW, mempool_size[VGL_MEM_PHYCONT], NULL);
#if defined(HAVE_CUSTOM_HEAP) && !defined(HAVE_SINGLE_THREADED_GC)
			sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_PHYCONT], "phycont heap mutex", 0, 0, NULL);
#endif
		}
		if (mempool_size[VGL_MEM_BUDGET]) {
			mempool_id[VGL_MEM_BUDGET] = sceKernelAllocMemBlock("cdlg_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_CDIALOG_NC_RW, mempool_size[VGL_MEM_BUDGET], NULL);
			vgl_has_cdlg_support = GL_FALSE;
#if defined(HAVE_CUSTOM_HEAP) && !defined(HAVE_SINGLE_THREADED_GC)
			sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_BUDGET], "cdlg heap mutex", 0, 0, NULL);
#endif
		}
	}
	for (int i = 0; i < VGL_MEM_EXTERNAL; i++) {
		if (mempool_size[i]) {
			mempool_addr[i] = NULL;
			sceKernelGetMemBlockBase(mempool_id[i], &mempool_addr[i]);

			if (mempool_addr[i]) {
				mempool_end[i] = (void *)((uintptr_t)mempool_addr[i] + mempool_size[i]);
				sceGxmMapMemory(mempool_addr[i], mempool_size[i], SCE_GXM_MEMORY_ATTRIB_RW);
#ifndef HAVE_CUSTOM_HEAP
				mempool_mspace[i] = sceClibMspaceCreate(mempool_addr[i], mempool_size[i]);
#else
				heap_extend(i, mempool_addr[i], mempool_size[i]);
#endif
			}
		}
	}

#ifdef PHYCONT_ON_DEMAND
	// Getting total available phycont mem
	uint32_t phycont_size;
	if (system_app_mode) {
		SceAppMgrBudgetInfo info;
		info.size = sizeof(SceAppMgrBudgetInfo);
		sceAppMgrGetBudgetInfo(&info);
		phycont_size = info.total_phycont_mem;
	} else {
		SceKernelFreeMemorySizeInfo info;
		info.size = sizeof(SceKernelFreeMemorySizeInfo);
		sceKernelGetFreeMemorySize(&info);
		phycont_size = info.size_phycont;
	}
	mempool_size[VGL_MEM_PHYCONT] = phycont_size;
#endif

	// Mapping newlib heap into sceGxm
#ifdef HAVE_WRAPPED_ALLOCATORS
	void *dummy = __real_malloc(1);
	__real_free(dummy);
#else
	void *dummy = malloc(1);
	free(dummy);
#endif
	

	SceKernelMemBlockInfo info;
	info.size = sizeof(SceKernelMemBlockInfo);
	sceKernelGetMemBlockInfoByAddr(dummy, &info);
	sceGxmMapMemory(info.mappedBase, info.mappedSize, SCE_GXM_MEMORY_ATTRIB_RW);

	mempool_size[VGL_MEM_EXTERNAL] = info.mappedSize;
	mempool_addr[VGL_MEM_EXTERNAL] = info.mappedBase;
	mempool_end[VGL_MEM_EXTERNAL] = (void *)((uintptr_t)mempool_addr[VGL_MEM_EXTERNAL] + mempool_size[VGL_MEM_EXTERNAL]);
}

#ifndef PHYCONT_ON_DEMAND
void vgl_mem_provide_phycont(size_t size_phycont) {
	if (mempool_size[VGL_MEM_PHYCONT])
		return;

	size_t aligned_size = VGL_ALIGN(size_phycont, 1024 * 1024);
	if (!aligned_size)
		return;

	SceUID mempool_id;
	if (has_cached_mem) {
		mempool_id = sceKernelAllocMemBlock("phycont_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW, aligned_size, NULL);
	} else {
		mempool_id = sceKernelAllocMemBlock("phycont_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW, aligned_size, NULL);
	}
	if (mempool_id < 0)
		return;

	mempool_size[VGL_MEM_PHYCONT] = aligned_size;
#if defined(HAVE_CUSTOM_HEAP) && !defined(HAVE_SINGLE_THREADED_GC)
	sceKernelCreateLwMutex(&tm_mutexes[VGL_MEM_PHYCONT], "phycont heap mutex", 0, 0, NULL);
#endif
	mempool_addr[VGL_MEM_PHYCONT] = NULL;
	sceKernelGetMemBlockBase(mempool_id, &mempool_addr[VGL_MEM_PHYCONT]);
	if (mempool_addr[VGL_MEM_PHYCONT]) {
		mempool_end[VGL_MEM_PHYCONT] = (void *)((uintptr_t)mempool_addr[VGL_MEM_PHYCONT] + mempool_size[VGL_MEM_PHYCONT]);
		sceGxmMapMemory(mempool_addr[VGL_MEM_PHYCONT], mempool_size[VGL_MEM_PHYCONT], SCE_GXM_MEMORY_ATTRIB_RW);
#ifndef HAVE_CUSTOM_HEAP
		mempool_mspace[VGL_MEM_PHYCONT] = sceClibMspaceCreate(mempool_addr[VGL_MEM_PHYCONT], mempool_size[VGL_MEM_PHYCONT]);
#else
		heap_extend(VGL_MEM_PHYCONT, mempool_addr[VGL_MEM_PHYCONT], mempool_size[VGL_MEM_PHYCONT]);
#endif
	}
}
#endif

#if defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
uint32_t vgl_grow_pool_bytes = 0; // OS memory added to the VGL_MEM_BUDGET pool so far

// Adds one OS memory block that can hold `size` bytes to the VGL_MEM_BUDGET pool:
// user memory while more than vgl_grow_user_floor stays free, else CDRAM
// Gives the grown pool's completely free extents back to the system; returns the bytes freed.
// For an application that needs system memory itself (a large block) when vitaGL no longer
// uses what it grew by
#ifdef HAVE_TEX_CACHE
void vgl_finish_for_tex_cache(void);
#endif
void vgl_gc_drain_after_finish(void);
extern void vgl_mem_unmap_external_alias(void *base, uint32_t size) __attribute__((weak));
extern size_t ml_mmap_pages_purge_empty(void) __attribute__((weak));
uint32_t vgl_mem_shrink(void) {
	uint32_t freed = 0;
	void *free_bases[VGL_GROW_MAX_EXTENTS];
	uint32_t free_sizes[VGL_GROW_MAX_EXTENTS];
	int free_count = 0;
	if (grow_count > 0 && gxm_context) {
#ifdef HAVE_TEX_CACHE
		vgl_finish_for_tex_cache();
#else
		sceGxmFinish(gxm_context);
		vgl_transfer_wait();
#endif
		vgl_gc_drain_after_finish();
	}
	tm_lock_mutex(&grow_mutex)
	tm_lock_mutex(&tm_mutexes[VGL_MEM_BUDGET])
	for (int i = VGL_GROW_MAX_EXTENTS - 1; i >= 0; i--) {
		uintptr_t g_end = grow_end[i];
		if (!g_end)
			continue;
		uint32_t size = g_end - grow_base[i];
		tm_block_t *b = tm_freelist[VGL_MEM_BUDGET];
		while (b && !(b->base == grow_base[i] && b->size == size))
			b = b->next;
		if (!b)
			continue;
		if (b->prev)
			b->prev->next = b->next;
		else
			tm_freelist[VGL_MEM_BUDGET] = b->next;
		if (b->next)
			b->next->prev = b->prev;
		tm_free[VGL_MEM_BUDGET] -= size;
		heap_blk_release(b);
		void *base = (void *)grow_base[i];
		__atomic_store_n(&grow_end[i], (uintptr_t)0, __ATOMIC_RELEASE);
		__atomic_sub_fetch(&grow_active_extents, 1u, __ATOMIC_RELEASE);
		grow_base[i] = 0;
		grow_count--;
		free_bases[free_count] = base;
		free_sizes[free_count] = size;
		free_count++;
	}
	tm_max_failed_alloc[VGL_MEM_BUDGET] = tm_free[VGL_MEM_BUDGET] + 1;
	tm_unlock_mutex(&tm_mutexes[VGL_MEM_BUDGET])
	for (int k = 0; k < free_count; k++) {
		if (vgl_mem_unmap_external_alias)
			vgl_mem_unmap_external_alias(free_bases[k], free_sizes[k]);
		sceGxmUnmapMemory(free_bases[k]);
		SceUID blk = sceKernelFindMemBlockByAddr(free_bases[k], 0);
		if (blk >= 0)
			sceKernelFreeMemBlock(blk);
		mempool_size[VGL_MEM_BUDGET] -= free_sizes[k];
		vgl_grow_pool_bytes -= free_sizes[k];
		freed += free_sizes[k];
	}
	tm_unlock_mutex(&grow_mutex)
	return freed;
}

GLboolean vgl_mem_grow_with_floor(size_t size, uint32_t user_floor) {
	GLboolean res = GL_FALSE;
	tm_lock_mutex(&grow_mutex)
	int slot = -1;
	for (int i = 0; i < VGL_GROW_MAX_EXTENTS; i++) {
		if (grow_end[i] == 0) {
			slot = i;
			break;
		}
	}
	if (slot >= 0 && size < 0x10000000) {
		uint32_t min_block = VGL_ALIGN(size + 16 * 1024, 256 * 1024);
		uint32_t block_size = VGL_ALIGN(size + 64 * 1024, 256 * 1024);
		if (block_size < VGL_GROW_STEP)
			block_size = VGL_GROW_STEP;
		uint32_t alloc_size = block_size;
		SceKernelFreeMemorySizeInfo info;
		info.size = sizeof(SceKernelFreeMemorySizeInfo);
		SceUID blk = -1;
		if (sceKernelGetFreeMemorySize(&info) >= 0) {
			static const uint32_t steps[] = {2 * 1024 * 1024, 1024 * 1024, 512 * 1024, 256 * 1024};
			if (info.size_cdram > 0) {
				if (block_size > VGL_GROW_STEP) {
					if ((uint32_t)info.size_cdram >= block_size + vgl_grow_cdram_floor) {
						blk = sceKernelAllocMemBlock("grow_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, block_size, NULL);
						if (blk >= 0)
							alloc_size = block_size;
					}
				} else {
					for (unsigned s = 0; s < sizeof(steps) / sizeof(steps[0]); s++) {
						uint32_t step = steps[s];
						if (step > block_size)
							continue;
						if (step < min_block)
							break;
						if ((uint32_t)info.size_cdram < step + vgl_grow_cdram_floor)
							continue;
						blk = sceKernelAllocMemBlock("grow_mempool", SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, step, NULL);
						if (blk >= 0) {
							alloc_size = step;
							break;
						}
					}
				}
			}
			if (blk < 0 && info.size_user > 0) {
				if ((uint32_t)info.size_user < block_size + user_floor) {
					int reclaimed = vglShaderPackReleaseRamCache() ? 1 : 0;
					if (ml_mmap_pages_purge_empty && ml_mmap_pages_purge_empty() > 0)
						reclaimed = 1;
					if (reclaimed)
						sceKernelGetFreeMemorySize(&info);
				}
				if (block_size <= 4 * 1024 * 1024 &&
					(uint32_t)info.size_user >= 4u * 1024u * 1024u + user_floor + 12u * 1024u * 1024u) {
					blk = sceKernelAllocMemBlock("grow_mempool", has_cached_mem ? SCE_KERNEL_MEMBLOCK_TYPE_USER_RW : SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, 4 * 1024 * 1024, NULL);
					if (blk >= 0)
						alloc_size = 4 * 1024 * 1024;
				}
				if (blk < 0 && block_size > VGL_GROW_STEP) {
					if ((uint32_t)info.size_user >= block_size + user_floor)
						blk = sceKernelAllocMemBlock("grow_mempool", has_cached_mem ? SCE_KERNEL_MEMBLOCK_TYPE_USER_RW : SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, block_size, NULL);
				} else if (blk < 0) {
					for (unsigned s = 0; s < sizeof(steps) / sizeof(steps[0]); s++) {
						uint32_t step = steps[s];
						if (step > block_size)
							continue;
						if (step < min_block)
							break;
						if ((uint32_t)info.size_user < step + user_floor)
							continue;
						blk = sceKernelAllocMemBlock("grow_mempool", has_cached_mem ? SCE_KERNEL_MEMBLOCK_TYPE_USER_RW : SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, step, NULL);
						if (blk >= 0) {
							alloc_size = step;
							break;
						}
					}
				}
			}
		}
		void *base = NULL;
		if (blk >= 0 && (sceKernelGetMemBlockBase(blk, &base) < 0 || !base || sceGxmMapMemory(base, alloc_size, SCE_GXM_MEMORY_ATTRIB_RW) < 0)) {
			sceKernelFreeMemBlock(blk);
			base = NULL;
		}
		if (base) {
			tm_lock_mutex(&tm_mutexes[VGL_MEM_BUDGET])
			grow_base[slot] = (uintptr_t)base;
			__atomic_store_n(&grow_end[slot], (uintptr_t)base + alloc_size, __ATOMIC_RELEASE);
			__atomic_add_fetch(&grow_active_extents, 1u, __ATOMIC_RELEASE);
			grow_count++;
			heap_extend(VGL_MEM_BUDGET, base, alloc_size);
			tm_unlock_mutex(&tm_mutexes[VGL_MEM_BUDGET])
			mempool_size[VGL_MEM_BUDGET] += alloc_size;
			vgl_grow_pool_bytes += alloc_size;
			res = GL_TRUE;
		}
	}
	tm_unlock_mutex(&grow_mutex)
	return res;
}

GLboolean vgl_mem_grow(size_t size) {
	return vgl_mem_grow_with_floor(size, vgl_grow_user_floor);
}
#endif

#ifdef HAVE_CUSTOM_HEAP
// Visits the blocks of a pool in address order (each extent of the grown pool on its own,
// begin_run() between them) under the pool's lock: the callback must not allocate or free
void vgl_mem_walk(vglMemType type, void (*block_cb)(void *ctx, uintptr_t base, uint32_t size, GLboolean used), void (*begin_run)(void *ctx), void *ctx) {
	if (type >= VGL_MEM_ALL - 1 || !mempool_size[type])
		return;
	tm_lock_mutex(&tm_mutexes[type])
	uintptr_t lo[1 + VGL_GROW_MAX_EXTENTS_OR_0], hi[1 + VGL_GROW_MAX_EXTENTS_OR_0];
	int ranges = 0;
	if (mempool_addr[type] && mempool_end[type] > mempool_addr[type]) {
		lo[ranges] = (uintptr_t)mempool_addr[type];
		hi[ranges++] = (uintptr_t)mempool_end[type];
	}
#ifdef HAVE_GROW_POOL
	if (type == VGL_MEM_BUDGET)
		for (int i = 0; i < VGL_GROW_MAX_EXTENTS; i++) {
			uintptr_t g_end = __atomic_load_n(&grow_end[i], __ATOMIC_ACQUIRE);
			if (g_end) {
				lo[ranges] = grow_base[i];
				hi[ranges++] = g_end;
			}
		}
#endif
	for (int r = 0; r < ranges; r++) {
		begin_run(ctx);
		uintptr_t addr = lo[r];
		while (addr < hi[r]) {
			tm_block_t *block = *(tm_block_t **)addr;
			if (!block || block->base != addr || !block->size)
				break; // Not a block boundary: stop rather than read garbage
			block_cb(ctx, block->base, block->size, block->used);
			addr += block->size;
		}
	}
	tm_unlock_mutex(&tm_mutexes[type])
}
#endif

vglMemType vgl_mem_get_type_by_addr(void *addr) {
	if (addr >= mempool_addr[VGL_MEM_VRAM] && addr < mempool_end[VGL_MEM_VRAM])
		return VGL_MEM_VRAM;
	else if (addr >= mempool_addr[VGL_MEM_RAM] && addr < mempool_end[VGL_MEM_RAM])
		return VGL_MEM_RAM;
#ifndef PHYCONT_ON_DEMAND
	else if (addr >= mempool_addr[VGL_MEM_PHYCONT] && addr < mempool_end[VGL_MEM_PHYCONT])
		return VGL_MEM_PHYCONT;
#endif
	else if (addr >= mempool_addr[VGL_MEM_BUDGET] && addr < mempool_end[VGL_MEM_BUDGET])
		return VGL_MEM_BUDGET;
	if (addr >= mempool_addr[VGL_MEM_EXTERNAL] && addr < mempool_end[VGL_MEM_EXTERNAL])
		return VGL_MEM_EXTERNAL;
#if defined(HAVE_GROW_POOL) && defined(HAVE_CUSTOM_HEAP)
	if (__atomic_load_n(&grow_active_extents, __ATOMIC_ACQUIRE) != 0u) {
		for (int i = 0; i < VGL_GROW_MAX_EXTENTS; i++) {
			uintptr_t g_end = __atomic_load_n(&grow_end[i], __ATOMIC_ACQUIRE);
			if (g_end && (uintptr_t)addr >= grow_base[i] && (uintptr_t)addr < g_end)
				return VGL_MEM_BUDGET;
		}
	}
#endif
#ifdef PHYCONT_ON_DEMAND
	return VGL_MEM_PHYCONT;
#else
	return -1;
#endif
}

size_t vgl_mem_get_free_space(vglMemType type) {
	if (type == VGL_MEM_EXTERNAL) {
		return 0;
#ifdef PHYCONT_ON_DEMAND
	} else if (type == VGL_MEM_PHYCONT) {
		if (system_app_mode) {
			SceAppMgrBudgetInfo info;
			info.size = sizeof(SceAppMgrBudgetInfo);
			sceAppMgrGetBudgetInfo(&info);
			return info.free_phycont_mem;
		} else {
			SceKernelFreeMemorySizeInfo info;
			info.size = sizeof(SceKernelFreeMemorySizeInfo);
			sceKernelGetFreeMemorySize(&info);
			return info.size_phycont;
		}
#endif
	} else if (type == VGL_MEM_ALL) {
		size_t size = 0;
		for (int i = 0; i < VGL_MEM_EXTERNAL; i++) {
			size += vgl_mem_get_free_space(i);
		}
		return size;
#ifdef HAVE_CUSTOM_HEAP
	} else {
		return tm_free[type];
	}
#else
	} else if (mempool_size[type]) {
		SceClibMspaceStats stats;
		sceClibMspaceMallocStats(mempool_mspace[type], &stats);
		return stats.capacity - stats.current_in_use;
	} else
		return 0;
#endif
}

size_t vgl_mem_get_total_space(vglMemType type) {
	if (type == VGL_MEM_ALL) {
		size_t size = 0;
		for (int i = 0; i < VGL_MEM_EXTERNAL; i++) {
			size += vgl_mem_get_total_space(i);
		}
		return size;
	} else {
		return mempool_size[type];
	}
}

#ifdef HAVE_CUSTOM_HEAP
// Usable size when ptr starts a used block of a custom heap pool, else 0: a texture whose
// data points inside another allocation (a movie's chroma plane after its luma plane, an
// overloaded pointer) is not an allocation of its own
size_t vgl_mem_block_usable(void *ptr) {
	vglMemType type = vgl_mem_get_type_by_addr(ptr);
	if (type == (vglMemType)-1 || type == VGL_MEM_EXTERNAL || ((uintptr_t)ptr & 3))
		return 0;
#ifdef PHYCONT_ON_DEMAND
	if (type == VGL_MEM_PHYCONT)
		return 0;
#endif
	tm_block_t *block = *(tm_block_t **)((uintptr_t)ptr - 4);
	if ((uintptr_t)block < tm_header_lo || (uintptr_t)block + sizeof(tm_block_t) > tm_header_hi || ((uintptr_t)block & 3))
		return 0;
	if (block->base + 4 != (uintptr_t)ptr || !block->used)
		return 0;
	return block->size - MIN_FREE_BLOCK_SIZE;
}
#endif

size_t vgl_malloc_usable_size(void *ptr) {
	if ((uintptr_t)ptr <= 1u)
		return 0;
	vglMemType type = vgl_mem_get_type_by_addr(ptr);
	if (type == (vglMemType)-1)
		type = VGL_MEM_EXTERNAL;
	if (type == VGL_MEM_EXTERNAL)
		return malloc_usable_size(ptr);
#ifdef PHYCONT_ON_DEMAND
	else if (type == VGL_MEM_PHYCONT) {
		SceKernelMemBlockInfo info;
		info.size = sizeof(SceKernelMemBlockInfo);
		sceKernelGetMemBlockInfoByAddr(ptr, &info);
		return info.mappedSize;
	}
#endif
#ifdef HAVE_CUSTOM_HEAP
	tm_block_t **hdr = (tm_block_t **)((uintptr_t)ptr - 4);
	tm_block_t *block = *hdr;
	return block->size - MIN_FREE_BLOCK_SIZE;
#else
	return sceClibMspaceMallocUsableSize(ptr);
#endif
}

void vgl_free(void *ptr) {
	if ((uintptr_t)ptr <= 1u)
		return;

	if (vgl_gc_release_spill_sentinel(ptr, vgl_free))
		return;
#if defined(HAVE_BIOSHOCK_RENDERER) && defined(HAVE_TEX_CACHE) && defined(HAVE_CUSTOM_HEAP) && defined(HAVE_GC_BEFORE_EXTRA_MEM)
	extern GLboolean vgl_tex_home_release(void *ptr);
	if (vgl_tex_home_release(ptr))
		return;
#endif
	vglMemType type = vgl_mem_get_type_by_addr(ptr);
	if (type == (vglMemType)-1)
		type = VGL_MEM_EXTERNAL;
	if (type == VGL_MEM_EXTERNAL)
#ifdef HAVE_WRAPPED_ALLOCATORS
		__real_free(ptr);
#else
		free(ptr);
#endif
#ifdef PHYCONT_ON_DEMAND
	else if (type == VGL_MEM_PHYCONT) {
		if (vgl_mem_unmap_external_alias) {
			SceKernelMemBlockInfo mb_info;
			mb_info.size = sizeof(mb_info);
			if (sceKernelGetMemBlockInfoByAddr(ptr, &mb_info) >= 0 && mb_info.mappedBase && mb_info.mappedSize)
				vgl_mem_unmap_external_alias(mb_info.mappedBase, mb_info.mappedSize);
		}
		sceGxmUnmapMemory(ptr);
		SceUID blk = sceKernelFindMemBlockByAddr(ptr, 0);
		if (blk >= 0)
			sceKernelFreeMemBlock(blk);
	}
#endif
#ifdef HAVE_CUSTOM_HEAP
	else {
		heap_blk_free((uintptr_t)ptr, type);
		tm_max_failed_alloc[type] = tm_free[type] + 1;
	}
#else
	else if (mempool_mspace[type])
		sceClibMspaceFree(mempool_mspace[type], ptr);
#endif
}

void *vgl_malloc(size_t size, vglMemType type) {
	if (type == VGL_MEM_EXTERNAL)
#ifdef HAVE_WRAPPED_ALLOCATORS
		return __real_malloc(size);
#else
		return malloc(size);
#endif
#ifdef PHYCONT_ON_DEMAND
	else if (type == VGL_MEM_PHYCONT)
		return vgl_alloc_phycont_block(size);
#endif
#ifdef HAVE_CUSTOM_HEAP
	else if (size <= tm_max_failed_alloc[type])
		return heap_alloc(type, size, MEM_ALIGNMENT);
#else
	else if (mempool_mspace[type])
		return sceClibMspaceMalloc(mempool_mspace[type], size);
#endif
	return NULL;
}

void *vgl_calloc(size_t num, size_t size, vglMemType type) {
	if (type == VGL_MEM_EXTERNAL)
#ifdef HAVE_WRAPPED_ALLOCATORS
		return __real_calloc(num, size);
#else
		return calloc(num, size);
#endif
#ifdef PHYCONT_ON_DEMAND
	else if (type == VGL_MEM_PHYCONT) {
		void *ret = vgl_alloc_phycont_block(num * size);
		if (ret) {
			sceClibMemset(ret, 0, num * size);
		}
		return ret;
	}
#endif
#ifdef HAVE_CUSTOM_HEAP
	else if (num * size <= tm_max_failed_alloc[type]) {
		void *ret = heap_alloc(type, num * size, MEM_ALIGNMENT);
		if (ret) {
			sceClibMemset(ret, 0, num * size);
		}
		return ret;
	}
#else
	else if (mempool_mspace[type])
		return sceClibMspaceCalloc(mempool_mspace[type], num, size);
#endif
	return NULL;
}

#if defined(HAVE_CUSTOM_HEAP) && defined(HAVE_TWO_ENDED_HEAP)
// For memory the application borrows from a pool for a long time: from the top of the pool
void *vgl_memalign_top(size_t alignment, size_t size, vglMemType type) {
	if (type >= VGL_MEM_ALL - 1 || type == VGL_MEM_EXTERNAL)
		return NULL;
	return heap_alloc_top(type, size, alignment);
}
#endif

void *vgl_memalign(size_t alignment, size_t size, vglMemType type) {
	if (type == VGL_MEM_EXTERNAL)
#ifdef HAVE_WRAPPED_ALLOCATORS
		return __real_memalign(alignment, size);
#else
		return memalign(alignment, size);
#endif
#ifdef PHYCONT_ON_DEMAND
	else if (type == VGL_MEM_PHYCONT)
		return vgl_alloc_phycont_block(size);
#endif
#ifdef HAVE_CUSTOM_HEAP
	else if (size <= tm_max_failed_alloc[type])
		return heap_alloc(type, size, alignment);
#else
	else if (mempool_mspace[type])
		return sceClibMspaceMemalign(mempool_mspace[type], alignment, size);
#endif
	return NULL;
}

void *vgl_realloc(void *ptr, size_t size) {
	if ((uintptr_t)ptr <= 1u) {
#ifdef HAVE_WRAPPED_ALLOCATORS
		return __real_memalign(MEM_ALIGNMENT, size);
#else
		return memalign(MEM_ALIGNMENT, size);
#endif
	}
	vglMemType type = vgl_mem_get_type_by_addr(ptr);
#ifndef PHYCONT_ON_DEMAND
	// A block of no pool came from the C heap too: the heap can have memory outside the
	// block recorded at start-up (a client that grows or replaces it), and there is no
	// mspace to hand such a block to.
	if (type == (vglMemType)-1)
		type = VGL_MEM_EXTERNAL;
#endif
	if (type == VGL_MEM_EXTERNAL) {
		size_t old_size = malloc_usable_size(ptr);
		if (old_size >= size && (((uintptr_t)ptr & (MEM_ALIGNMENT - 1)) == 0))
			return ptr;
#ifdef HAVE_WRAPPED_ALLOCATORS
		void *res = __real_memalign(MEM_ALIGNMENT, size);
#else
		void *res = memalign(MEM_ALIGNMENT, size);
#endif
		if (res) {
			size_t copy_size = old_size < size ? old_size : size;
			if (copy_size)
				vgl_fast_memcpy(res, ptr, copy_size);
#ifdef HAVE_WRAPPED_ALLOCATORS
			__real_free(ptr);
#else
			free(ptr);
#endif
		}
		return res;
	}
#ifdef PHYCONT_ON_DEMAND
	if (type == VGL_MEM_PHYCONT) {
		size_t old_size = vgl_malloc_usable_size(ptr);
		if (old_size >= size) {
			return ptr;
		}
		void *res = vgl_alloc_phycont_block(size);
		if (res) {
			vgl_fast_memcpy(res, ptr, old_size);
			vgl_free(ptr);
			return res;
		}
	}
#endif
#ifndef HAVE_CUSTOM_HEAP
	return sceClibMspaceRealloc(mempool_mspace[type], ptr, size);
#else
	return heap_realloc(type, ptr, size);
#endif
}
