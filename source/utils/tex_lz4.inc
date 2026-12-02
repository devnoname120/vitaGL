/* Minimal, self-contained standard LZ4 block compressor and safe decompressor
 * for vitaGL's texture file cache (uncompressed RGBA8 textures only).
 * 100% bit-exact lossless; no external library dependency. */
#ifndef VGL_TEX_LZ4_INC
#define VGL_TEX_LZ4_INC

#include <stdint.h>
#include <string.h>

#define VGL_LZ4_HASH_LOG 12u
#define VGL_LZ4_HASH_SIZE (1u << VGL_LZ4_HASH_LOG)
#define VGL_LZ4_MIN_MATCH 4u
#define VGL_LZ4_LAST_LITERALS 5u
#define VGL_LZ4_MFLIMIT 12u

static inline uint32_t vgl_lz4_read32(const uint8_t *p) {
	uint32_t v;
	memcpy(&v, p, 4);
	return v;
}

static inline void vgl_lz4_write16(uint8_t *p, uint16_t v) {
	memcpy(p, &v, 2);
}

static inline uint16_t vgl_lz4_read16(const uint8_t *p) {
	uint16_t v;
	memcpy(&v, p, 2);
	return v;
}

static inline uint32_t vgl_lz4_hash(uint32_t v) {
	return (v * 2654435761u) >> (32u - VGL_LZ4_HASH_LOG);
}

/* Returns compressed byte count (> 0), or 0 if output would exceed dst_cap. */
static uint32_t vgl_lz4_compress(const uint8_t *src, uint32_t src_size, uint8_t *dst, uint32_t dst_cap) {
	static uint32_t hash_table[VGL_LZ4_HASH_SIZE];
	if (!src || !dst || !src_size || dst_cap < 16u)
		return 0;
	memset(hash_table, 0, sizeof(hash_table));

	const uint8_t *ip = src;
	const uint8_t *anchor = src;
	const uint8_t *const iend = src + src_size;
	const uint8_t *const mflimit = src_size > VGL_LZ4_MFLIMIT ? iend - VGL_LZ4_MFLIMIT : src;
	const uint8_t *const matchlimit = src_size > VGL_LZ4_LAST_LITERALS ? iend - VGL_LZ4_LAST_LITERALS : src;

	uint8_t *op = dst;
	uint8_t *const oend = dst + dst_cap;

	if (src_size >= VGL_LZ4_MFLIMIT + 1u) {
		hash_table[vgl_lz4_hash(vgl_lz4_read32(ip))] = 0;
		ip++;
		while (ip < mflimit) {
			uint32_t h = vgl_lz4_hash(vgl_lz4_read32(ip));
			uint32_t ref_idx = hash_table[h];
			const uint8_t *ref = src + ref_idx;
			hash_table[h] = (uint32_t)(ip - src);

			uint32_t dist = (uint32_t)(ip - ref);
			if (dist == 0 || dist > 65535u || vgl_lz4_read32(ref) != vgl_lz4_read32(ip)) {
				ip++;
				continue;
			}

			/* Emit literals + token */
			uint32_t lit_len = (uint32_t)(ip - anchor);
			if (op + 1u + (lit_len / 255u) + 1u + lit_len + 2u + 1u > oend)
				return 0;
			uint8_t *token = op++;
			if (lit_len >= 15u) {
				*token = 0xF0u;
				uint32_t rem = lit_len - 15u;
				while (rem >= 255u) {
					*op++ = 255u;
					rem -= 255u;
				}
				*op++ = (uint8_t)rem;
			} else {
				*token = (uint8_t)(lit_len << 4);
			}
			if (lit_len) {
				memcpy(op, anchor, lit_len);
				op += lit_len;
			}

			/* Emit offset */
			vgl_lz4_write16(op, (uint16_t)dist);
			op += 2;

			/* Extend match */
			ip += VGL_LZ4_MIN_MATCH;
			ref += VGL_LZ4_MIN_MATCH;
			const uint8_t *match_start = ip;
			while (ip < matchlimit && *ip == *ref) {
				ip++;
				ref++;
			}
			uint32_t match_len = (uint32_t)(ip - match_start);
			if (match_len >= 15u) {
				*token |= 0x0Fu;
				uint32_t rem = match_len - 15u;
				if (op + (rem / 255u) + 2u > oend)
					return 0;
				while (rem >= 255u) {
					*op++ = 255u;
					rem -= 255u;
				}
				*op++ = (uint8_t)rem;
			} else {
				*token |= (uint8_t)match_len;
			}

			anchor = ip;
			if (ip < mflimit) {
				hash_table[vgl_lz4_hash(vgl_lz4_read32(ip - 2))] = (uint32_t)((ip - 2) - src);
			}
		}
	}

	/* Final literals */
	uint32_t last_lit = (uint32_t)(iend - anchor);
	if (op + 1u + (last_lit / 255u) + 1u + last_lit > oend)
		return 0;
	if (last_lit >= 15u) {
		*op++ = 0xF0u;
		uint32_t rem = last_lit - 15u;
		while (rem >= 255u) {
			*op++ = 255u;
			rem -= 255u;
		}
		*op++ = (uint8_t)rem;
	} else {
		*op++ = (uint8_t)(last_lit << 4);
	}
	if (last_lit) {
		memcpy(op, anchor, last_lit);
		op += last_lit;
	}
	return (uint32_t)(op - dst);
}

/* Returns decompressed byte count on success (must equal dst_cap for exact match), or 0 on error. */
static uint32_t vgl_lz4_decompress_safe(const uint8_t *src, uint32_t src_size, uint8_t *dst, uint32_t dst_cap) {
	if (!src || !dst || !src_size || !dst_cap)
		return 0;
	const uint8_t *ip = src;
	const uint8_t *const iend = src + src_size;
	uint8_t *op = dst;
	uint8_t *const oend = dst + dst_cap;

	while (ip < iend) {
		uint8_t token = *ip++;
		uint32_t lit_len = (uint32_t)(token >> 4);
		if (lit_len == 15u) {
			uint8_t s;
			do {
				if (ip >= iend)
					return 0;
				s = *ip++;
				lit_len += s;
			} while (s == 255u);
		}
		if ((uint32_t)(iend - ip) < lit_len || (uint32_t)(oend - op) < lit_len)
			return 0;
		if (lit_len) {
			memcpy(op, ip, lit_len);
			ip += lit_len;
			op += lit_len;
		}
		if (ip >= iend)
			break;

		if ((uint32_t)(iend - ip) < 2u)
			return 0;
		uint32_t dist = vgl_lz4_read16(ip);
		ip += 2;
		if (dist == 0 || dist > (uint32_t)(op - dst))
			return 0;

		uint32_t match_len = (uint32_t)(token & 0x0Fu) + VGL_LZ4_MIN_MATCH;
		if ((token & 0x0Fu) == 15u) {
			uint8_t s;
			do {
				if (ip >= iend)
					return 0;
				s = *ip++;
				match_len += s;
			} while (s == 255u);
		}
		if ((uint32_t)(oend - op) < match_len)
			return 0;

		const uint8_t *ref = op - dist;
		if (dist >= 8u && (uint32_t)(oend - op) >= match_len) {
			while (match_len >= 8u) {
				memcpy(op, ref, 8);
				op += 8;
				ref += 8;
				match_len -= 8u;
			}
		}
		while (match_len--) {
			*op++ = *ref++;
		}
	}
	return (uint32_t)(op - dst);
}

#endif
