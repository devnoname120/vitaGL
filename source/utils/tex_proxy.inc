/* Morton-correct 16x16 / 4x4 low-res proxy generator for vitaGL's async texture
 * cache restore. Host-compilable for unit testing (no Vita SDK headers needed). */
#ifndef VGL_TEX_PROXY_INC
#define VGL_TEX_PROXY_INC

#include <stdint.h>

static inline uint32_t vgl_part1by1(uint32_t x) {
	x &= 0x0000FFFFu;
	x = (x ^ (x << 8)) & 0x00FF00FFu;
	x = (x ^ (x << 4)) & 0x0F0F0F0Fu;
	x = (x ^ (x << 2)) & 0x33333333u;
	x = (x ^ (x << 1)) & 0x55555555u;
	return x;
}

/* GXM / PowerVR 2D Morton index: y in even bits, x in odd bits, with linear
 * high bits for non-square power-of-two textures (w, h >= 1). */
static inline uint32_t vgl_gxm_morton(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
	uint32_t min_dim = w < h ? w : h;
	uint32_t mask = min_dim - 1u;
	uint32_t lo = (vgl_part1by1(x & mask) << 1) | vgl_part1by1(y & mask);
	uint32_t hi = ((x | y) & ~mask) * min_dim;
	return lo | hi;
}

/* Unpack one PVRTC4 64-bit block's colorA and colorB endpoints and return their
 * midpoint as little-endian RGBA8 (U8U8U8U8_ABGR: R in bits 0..7, A in 24..31). */
static inline uint32_t vgl_pvrtc4_block_avg_abgr(uint32_t hi32) {
	uint32_t rA, gA, bA, aA;
	uint32_t rB, gB, bB, aB;

	if (hi32 & (1u << 15)) {
		/* Opaque colorA: R5 (14..10), G5 (9..5), B4 (4..1) */
		uint32_t r = (hi32 >> 10) & 0x1Fu;
		uint32_t g = (hi32 >> 5) & 0x1Fu;
		uint32_t b = (hi32 >> 1) & 0x0Fu;
		rA = (r << 3) | (r >> 2);
		gA = (g << 3) | (g >> 2);
		bA = (b << 4) | b;
		aA = 255u;
	} else {
		/* Translucent colorA: A3 (14..12), R4 (11..8), G4 (7..4), B3 (3..1) */
		uint32_t a = (hi32 >> 12) & 0x07u;
		uint32_t r = (hi32 >> 8) & 0x0Fu;
		uint32_t g = (hi32 >> 4) & 0x0Fu;
		uint32_t b = (hi32 >> 1) & 0x07u;
		aA = (a << 5) | (a << 2) | (a >> 1);
		rA = (r << 4) | r;
		gA = (g << 4) | g;
		bA = (b << 5) | (b << 2) | (b >> 1);
	}

	if (hi32 & (1u << 31)) {
		/* Opaque colorB: R5 (30..26), G5 (25..21), B5 (20..16) */
		uint32_t r = (hi32 >> 26) & 0x1Fu;
		uint32_t g = (hi32 >> 21) & 0x1Fu;
		uint32_t b = (hi32 >> 16) & 0x1Fu;
		rB = (r << 3) | (r >> 2);
		gB = (g << 3) | (g >> 2);
		bB = (b << 3) | (b >> 2);
		aB = 255u;
	} else {
		/* Translucent colorB: A3 (30..28), R4 (27..24), G4 (23..20), B4 (19..16) */
		uint32_t a = (hi32 >> 28) & 0x07u;
		uint32_t r = (hi32 >> 24) & 0x0Fu;
		uint32_t g = (hi32 >> 20) & 0x0Fu;
		uint32_t b = (hi32 >> 16) & 0x0Fu;
		aB = (a << 5) | (a << 2) | (a >> 1);
		rB = (r << 4) | r;
		gB = (g << 4) | g;
		bB = (b << 4) | b;
	}

	uint32_t r = (rA + rB + 1u) >> 1;
	uint32_t g = (gA + gB + 1u) >> 1;
	uint32_t b = (bA + bB + 1u) >> 1;
	uint32_t a = (aA + aB + 1u) >> 1;
	return (a << 24) | (b << 16) | (g << 8) | r;
}

/* Generate a linear dim x dim (dim = 16 or 4) U8U8U8U8_ABGR proxy from a PVRTC4
 * texture (width w, height h, both power-of-two >= 8). */
static void vgl_proxy_from_pvrtc4(const void *src, uint32_t w, uint32_t h, uint32_t *dst_linear, uint32_t dim) {
	uint32_t bw = w >> 2;
	uint32_t bh = h >> 2;
	if (bw < 2u) bw = 2u;
	if (bh < 2u) bh = 2u;
	const uint32_t *words = (const uint32_t *)src;
	for (uint32_t py = 0; py < dim; py++) {
		uint32_t by = (py * bh) / dim;
		for (uint32_t px = 0; px < dim; px++) {
			uint32_t bx = (px * bw) / dim;
			uint32_t bidx = vgl_gxm_morton(bx, by, bw, bh);
			dst_linear[py * dim + px] = vgl_pvrtc4_block_avg_abgr(words[bidx * 2u + 1u]);
		}
	}
}

/* Generate a linear dim x dim (dim = 16 or 4) U8U8U8U8_ABGR proxy from a PVRTC2
 * texture (width w, height h, power-of-two, w >= 16, h >= 8). */
static void vgl_proxy_from_pvrtc2(const void *src, uint32_t w, uint32_t h, uint32_t *dst_linear, uint32_t dim) {
	uint32_t bw = w >> 3;
	uint32_t bh = h >> 2;
	if (bw < 2u) bw = 2u;
	if (bh < 2u) bh = 2u;
	const uint32_t *words = (const uint32_t *)src;
	for (uint32_t py = 0; py < dim; py++) {
		uint32_t by = (py * bh) / dim;
		for (uint32_t px = 0; px < dim; px++) {
			uint32_t bx = (px * bw) / dim;
			uint32_t bidx = vgl_gxm_morton(bx, by, bw, bh);
			dst_linear[py * dim + px] = vgl_pvrtc4_block_avg_abgr(words[bidx * 2u + 1u]);
		}
	}
}

static inline uint32_t vgl_rgb565_avg_abgr(uint16_t c0, uint16_t c1, uint32_t a) {
	uint32_t r0 = (c0 >> 11) & 0x1Fu, g0 = (c0 >> 5) & 0x3Fu, b0 = c0 & 0x1Fu;
	uint32_t r1 = (c1 >> 11) & 0x1Fu, g1 = (c1 >> 5) & 0x3Fu, b1 = c1 & 0x1Fu;
	r0 = (r0 << 3) | (r0 >> 2);
	g0 = (g0 << 2) | (g0 >> 4);
	b0 = (b0 << 3) | (b0 >> 2);
	r1 = (r1 << 3) | (r1 >> 2);
	g1 = (g1 << 2) | (g1 >> 4);
	b1 = (b1 << 3) | (b1 >> 2);
	uint32_t r = (r0 + r1 + 1u) >> 1;
	uint32_t g = (g0 + g1 + 1u) >> 1;
	uint32_t b = (b0 + b1 + 1u) >> 1;
	return (a << 24) | (b << 16) | (g << 8) | r;
}

/* Generate a linear dim x dim U8U8U8U8_ABGR proxy from a GXM-swizzled UBC1 (is_bc3=0),
 * UBC3 (is_bc3=1), or UBC2 (is_bc3=2) texture (width w, height h, power-of-two >= 8). */
static void vgl_proxy_from_ubc(const void *src, uint32_t w, uint32_t h, int is_bc3, uint32_t *dst_linear, uint32_t dim) {
	uint32_t bw = w >> 2;
	uint32_t bh = h >> 2;
	if (bw < 1u) bw = 1u;
	if (bh < 1u) bh = 1u;
	const uint8_t *bytes = (const uint8_t *)src;
	uint32_t stride = is_bc3 ? 16u : 8u;
	for (uint32_t py = 0; py < dim; py++) {
		uint32_t by = (py * bh) / dim;
		for (uint32_t px = 0; px < dim; px++) {
			uint32_t bx = (px * bw) / dim;
			uint32_t bidx = vgl_gxm_morton(bx, by, bw, bh);
			const uint8_t *blk = bytes + bidx * stride;
			uint32_t a = 255u;
			const uint8_t *cblk = blk;
			if (is_bc3 == 1) {
				a = ((uint32_t)blk[0] + (uint32_t)blk[1] + 1u) >> 1;
				cblk = blk + 8;
			} else if (is_bc3 == 2) {
				uint32_t asum = 0u;
				for (uint32_t i = 0; i < 8u; i++) {
					uint8_t b = blk[i];
					asum += (uint32_t)((b & 0x0Fu) * 17u) + (uint32_t)(((b >> 4) & 0x0Fu) * 17u);
				}
				a = (asum + 8u) >> 4;
				cblk = blk + 8;
			}
			uint16_t c0 = (uint16_t)cblk[0] | ((uint16_t)cblk[1] << 8);
			uint16_t c1 = (uint16_t)cblk[2] | ((uint16_t)cblk[3] << 8);
			dst_linear[py * dim + px] = vgl_rgb565_avg_abgr(c0, c1, a);
		}
	}
}

/* Generate a linear dim x dim proxy from a 32-bit RGBA8 texture (preserving channel
 * layout verbatim so proxy_gxm_tex keeps the original SceGxmTextureFormat). */
static void vgl_proxy_from_rgba8(const void *src, uint32_t w, uint32_t h, int is_swizzled, uint32_t *dst_linear, uint32_t dim) {
	const uint32_t *pix = (const uint32_t *)src;
	for (uint32_t py = 0; py < dim; py++) {
		uint32_t sy = (py * h) / dim;
		for (uint32_t px = 0; px < dim; px++) {
			uint32_t sx = (px * w) / dim;
			uint32_t idx = is_swizzled ? vgl_gxm_morton(sx, sy, w, h) : (sy * w + sx);
			dst_linear[py * dim + px] = pix[idx];
		}
	}
}

#endif
