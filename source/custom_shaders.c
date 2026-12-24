/*
 * This file is part of vitaGL
 * Copyright 2017-2023 Rinnegatamante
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
 * custom_shaders.c:
 * Implementation for custom shaders feature
 */

#define _GNU_SOURCE
#include <string.h>
#include "shared.h"
#include "utils/glsl_utils.h"
#include "utils/shacccg_paramquery.h"
#ifdef HAVE_BIOSHOCK_RENDERER
#include "bioshock_renderer.h"
#endif
#if defined(HAVE_SHADER_CACHE) || defined(HAVE_TEX_CACHE)
#define XXH_STATIC_LINKING_ONLY
#define XXH_IMPLEMENTATION
#define XXH_NAMESPACE VITAGL_
#define XXH_memcpy vgl_fast_memcpy
#define XXH_memset sceClibMemset
#include "utils/xxhash_utils.h"
#ifdef HAVE_SHADER_CACHE
char vgl_shader_cache_path[256];
#ifdef HAVE_SHADER_PACK
#include "utils/shader_pack.inc"
#endif
#endif
#ifdef HAVE_TEX_CACHE
char vgl_file_cache_path[256];
#endif
#endif

#ifndef MAX_CUSTOM_SHADERS
#define MAX_CUSTOM_SHADERS 2048 // Maximum number of linkable custom shaders
#endif
#ifndef MAX_CUSTOM_PROGRAMS
#define MAX_CUSTOM_PROGRAMS 1024 // Maximum number of linkable custom programs
#endif
#if defined(STRICT_UNIFORMS_COMPLIANCE) && MAX_CUSTOM_PROGRAMS > 1024
#error STRICT_UNIFORMS_COMPLIANCE encodes program handles in 10 bits
#endif
#define ML_SHADER_HANDLE_BASE MAX_CUSTOM_PROGRAMS

#define set_default_attrib_binding() \
	uint32_t cnt = sceGxmProgramGetParameterCount(p->vshader->prog); \
	uint32_t *ptr = vglProgramGetParameterBase(p->vshader->prog); \
	for (int i = 0; i < cnt; i++) { \
		SceGxmProgramParameter *param = (SceGxmProgramParameter *)ptr; \
		SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(param); \
		if (cat == SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE) { \
			p->attr[p->attr_highest_idx++].regIndex = sceGxmProgramParameterGetResourceIndex(param); \
		} \
		ptr += 4; \
	}

#define disable_draw_attrib(i) \
	streams[i].stride = 0; \
	attributes[i].offset = 0; \
	attributes[i].componentCount = cur_vao->vertex_attrib_size[attr_idx]; \
	attributes[i].format = SCE_GXM_ATTRIBUTE_FORMAT_F32;

#ifdef SAFER_DRAW_SPEEDHACK
#define handle_unpacked_attrib_ret(first, count, ret_stmt) \
	if (cur_vao->vertex_attrib_state & (1 << attr_idx)) { \
		if (cur_vao->vertex_attrib_vbo[attr_idx]) { \
			vbo *gpu_buf = (vbo *)cur_vao->vertex_attrib_vbo[attr_idx]; \
			if (!gpu_buf->ptr) { ret_stmt; } \
			ptrs[i] = (uint8_t *)gpu_buf->ptr + cur_vao->vertex_attrib_offsets[attr_idx] + (first) * streams[i].stride; \
			gpu_buf->last_frame = vgl_framecount; \
			attributes[i].offset = 0; \
		} else { \
			if ((count) * streams[i].stride > SAFE_DRAW_SIZE_THRESHOLD) { \
				ptrs[i] = (void *)cur_vao->vertex_attrib_offsets[attr_idx] + (first) * streams[i].stride; \
			} else { \
				ptrs[i] = gpu_alloc_mapped_temp((count) * streams[i].stride); \
				if (!ptrs[i]) { ret_stmt; } \
				vgl_draw_copy(ptrs[i], (void *)cur_vao->vertex_attrib_offsets[attr_idx] + (first) * streams[i].stride, (count) * streams[i].stride); \
				attributes[i].offset = 0; \
			} \
		} \
	} else { \
		disable_draw_attrib(i) \
	}
#else
#define handle_unpacked_attrib_ret(first, count, ret_stmt) \
	if (cur_vao->vertex_attrib_state & (1 << attr_idx)) { \
		if (cur_vao->vertex_attrib_vbo[attr_idx]) { \
			vbo *gpu_buf = (vbo *)cur_vao->vertex_attrib_vbo[attr_idx]; \
			if (!gpu_buf->ptr) { ret_stmt; } \
			ptrs[i] = (uint8_t *)gpu_buf->ptr + cur_vao->vertex_attrib_offsets[attr_idx] + (first) * streams[i].stride; \
			gpu_buf->last_frame = vgl_framecount; \
			attributes[i].offset = 0; \
		} else { \
			ptrs[i] = gpu_alloc_mapped_temp((count) * streams[i].stride); \
			if (!ptrs[i]) { ret_stmt; } \
			vgl_draw_copy(ptrs[i], (void *)cur_vao->vertex_attrib_offsets[attr_idx] + (first) * streams[i].stride, (count) * streams[i].stride); \
			attributes[i].offset = 0; \
		} \
	} else { \
		disable_draw_attrib(i) \
	}
#endif
#define handle_unpacked_attrib(first, count) handle_unpacked_attrib_ret(first, count, return GL_FALSE)

#define handle_speedhack_attrib() \
	for (int i = 0; i < p->attr_num; i++) { \
		uint8_t attr_idx = p->attr_map[i]; \
		attributes[i].regIndex = p->attr[attr_idx].regIndex; \
		if (cur_vao->vertex_attrib_state & (1 << attr_idx)) { \
			if (cur_vao->vertex_attrib_vbo[attr_idx]) { \
				vbo *gpu_buf = (vbo *)cur_vao->vertex_attrib_vbo[attr_idx]; \
				ptrs[i] = (uint8_t *)gpu_buf->ptr + cur_vao->vertex_attrib_offsets[attr_idx]; \
				gpu_buf->last_frame = vgl_framecount; \
				attributes[i].offset = 0; \
			} else { \
				ptrs[i] = (void *)cur_vao->vertex_attrib_offsets[attr_idx]; \
				attributes[i].offset = 0; \
			} \
		} else { \
			disable_draw_attrib(i) \
		} \
	}

/* GXM attribute offsets are 16-bit. Packed VBO streams start at the first
 * attribute; retain only the validated relative displacement here. */
#define handle_packed_vbo_attrib() \
	if (cur_vao->vertex_attrib_state & (1 << attr_idx)) { \
		attributes[i].offset = cur_vao->vertex_attrib_offsets[attr_idx] - cur_vao->vertex_attrib_offsets[p->attr_map[0]]; \
	} else { \
		disable_draw_attrib(i) \
	}	

#define handle_packed_attrib() \
	if (cur_vao->vertex_attrib_state & (1 << attr_idx)) { \
		attributes[i].offset = cur_vao->vertex_attrib_offsets[attr_idx] - cur_vao->vertex_attrib_offsets[p->attr_map[0]]; \
	} else { \
		disable_draw_attrib(i) \
	}

#ifndef HAVE_FFP_SHADER_SUPPORT
#define upload_uniforms() \
	if (p->vert_uniforms && dirty_shader_vert_unifs) { \
		vgl_refresh_pos_mat_bad(p); \
		void *buffer = vglReserveVertexUniformBuffer(p->vshader->unif_buf_size); \
		vgl_fast_memcpy(buffer, p->unif_vbuffer, p->vshader->unif_buf_size); \
		dirty_shader_vert_unifs = GL_FALSE; \
	} \
	update_lightmap_mask_fast(p); \
	if (p->frag_uniforms && dirty_shader_frag_unifs) { \
		void *buffer = vglReserveFragmentUniformBuffer(p->fshader->unif_buf_size); \
		vgl_fast_memcpy(buffer, p->unif_fbuffer, p->fshader->unif_buf_size); \
		dirty_shader_frag_unifs = GL_FALSE; \
	} \
	if (p->vert_ubos) { \
		ubo *u = p->vert_ubos; \
		while (u) { \
			ubo *b = u->alias ? u->alias : u; \
			if (b->bind < UBOS_NUM && ubo_buf[b->bind] && ubo_buf[b->bind]->ptr) { \
				vgl_set_vert_ubo_cached(b->idx, (uint8_t *)ubo_buf[b->bind]->ptr + ubo_offset[b->bind]); \
				if (ubo_buf[b->bind]->last_frame != vgl_framecount) \
					ubo_buf[b->bind]->last_frame = vgl_framecount; \
			} \
			u = (ubo *)u->chain; \
		} \
	} \
	if (p->frag_ubos) { \
		ubo *u = p->frag_ubos; \
		while (u) { \
			if (u->bind < UBOS_NUM && ubo_buf[u->bind] && ubo_buf[u->bind]->ptr) { \
				vgl_set_frag_ubo_cached(u->idx, (uint8_t *)ubo_buf[u->bind]->ptr + ubo_offset[u->bind]); \
				if (ubo_buf[u->bind]->last_frame != vgl_framecount) \
					ubo_buf[u->bind]->last_frame = vgl_framecount; \
			} \
			u = (ubo *)u->chain; \
		} \
	}
#else
#define upload_uniforms() \
	if (p->vert_uniforms && (dirty_vert_unifs || dirty_shader_vert_unifs)) { \
		void *buffer = vglReserveVertexUniformBuffer(p->vshader->unif_buf_size); \
		if (dirty_vert_unifs) { \
			dirty_vert_unifs = GL_FALSE; \
			if (p->ffp_binds[FFP_MVP_MATRIX]) { \
				if (mvp_modified) { \
					matrix4x4_multiply(vgl_mvp_matrix, projection_matrix, modelview_matrix); \
					recalculate_normal_matrix(); \
					mvp_modified = GL_FALSE; \
				} \
				vglSetUniformData(p->ffp_binds[FFP_MVP_MATRIX]->vptr, SCE_GXM_PARAMETER_TYPE_F32, 0, 4, 4, (const float *)vgl_mvp_matrix, SCE_GXM_PARAMETER_TYPE_F32); \
			} \
			if (p->ffp_binds[FFP_MV_MATRIX]) { \
				vglSetUniformData(p->ffp_binds[FFP_MV_MATRIX]->vptr, SCE_GXM_PARAMETER_TYPE_F32, 0, 4, 4, (const float *)modelview_matrix, SCE_GXM_PARAMETER_TYPE_F32); \
			} \
			if (p->ffp_binds[FFP_NORMAL_MATRIX]) { \
				if (mvp_modified) { \
					matrix4x4_multiply(vgl_mvp_matrix, projection_matrix, modelview_matrix); \
					recalculate_normal_matrix(); \
					mvp_modified = GL_FALSE; \
				} \
				vglSetUniformData(p->ffp_binds[FFP_NORMAL_MATRIX]->vptr, SCE_GXM_PARAMETER_TYPE_F32, 0, 3, 3, (const float *)normal_matrix, SCE_GXM_PARAMETER_TYPE_F32); \
			} \
		} \
		vgl_refresh_pos_mat_bad(p); \
		vgl_fast_memcpy(buffer, p->unif_vbuffer, p->vshader->unif_buf_size); \
		dirty_shader_vert_unifs = GL_FALSE; \
	} \
	update_lightmap_mask_fast(p); \
	if (p->frag_uniforms && dirty_shader_frag_unifs) { \
		void *buffer = vglReserveFragmentUniformBuffer(p->fshader->unif_buf_size); \
		vgl_fast_memcpy(buffer, p->unif_fbuffer, p->fshader->unif_buf_size); \
		dirty_shader_frag_unifs = GL_FALSE; \
	} \
	if (p->vert_ubos) { \
		ubo *u = p->vert_ubos; \
		while (u) { \
			ubo *b = u->alias ? u->alias : u; \
			if (b->bind < UBOS_NUM && ubo_buf[b->bind] && ubo_buf[b->bind]->ptr) { \
				vgl_set_vert_ubo_cached(b->idx, (uint8_t *)ubo_buf[b->bind]->ptr + ubo_offset[b->bind]); \
				if (ubo_buf[b->bind]->last_frame != vgl_framecount) \
					ubo_buf[b->bind]->last_frame = vgl_framecount; \
			} \
			u = (ubo *)u->chain; \
		} \
	} \
	if (p->frag_ubos) { \
		ubo *u = p->frag_ubos; \
		while (u) { \
			if (u->bind < UBOS_NUM && ubo_buf[u->bind] && ubo_buf[u->bind]->ptr) { \
				vgl_set_frag_ubo_cached(u->idx, (uint8_t *)ubo_buf[u->bind]->ptr + ubo_offset[u->bind]); \
				if (ubo_buf[u->bind]->last_frame != vgl_framecount) \
					ubo_buf[u->bind]->last_frame = vgl_framecount; \
			} \
			u = (ubo *)u->chain; \
		} \
	}
#endif
	
static SceGxmVertexProgram *gxm_state_vprog = NULL;
static SceGxmFragmentProgram *gxm_state_fprog = NULL;
static const void *gxm_state_vstream[VERTEX_ATTRIBS_NUM];
static uint32_t gxm_state_vstream_valid = 0;
static SceGxmTexture gxm_state_ftex[TEXTURE_IMAGE_UNITS_NUM];
static texture *gxm_state_ftex_ptr[TEXTURE_IMAGE_UNITS_NUM];
static uint32_t gxm_state_ftex_valid = 0;
static SceGxmTexture gxm_state_vtex[TEXTURE_IMAGE_UNITS_NUM];
static texture *gxm_state_vtex_ptr[TEXTURE_IMAGE_UNITS_NUM];
static uint32_t gxm_state_vtex_valid = 0;
static const void *gxm_state_vubo[16];
static uint32_t gxm_state_vubo_valid = 0;
static const void *gxm_state_fubo[16];
static uint32_t gxm_state_fubo_valid = 0;

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
static struct {
	void *prog;
	vao *vao;
	void *layout;
	vbo *vbo0;
	void *stream_ptr0;
	uint32_t prog_ver;
	uint32_t vao_ver;
	uint32_t tex_gen;
	uint32_t framecount;
	uint32_t ftex_mask;
	uint32_t vstream_mask;
	uint8_t tex2d_ovr;
} g_fast_elem_cache;
#endif

void vgl_reset_gxm_state_cache(void) {
	gxm_state_vprog = NULL;
	gxm_state_fprog = NULL;
	gxm_state_vstream_valid = 0;
	gxm_state_ftex_valid = 0;
	gxm_state_vtex_valid = 0;
	gxm_state_vubo_valid = 0;
	gxm_state_fubo_valid = 0;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	g_fast_elem_cache.prog = NULL;
#endif
	dirty_shader_vert_unifs = GL_TRUE;
	dirty_shader_frag_unifs = GL_TRUE;
}

void vgl_invalidate_fast_elem_cache(const void *buf) {
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if ((const void *)g_fast_elem_cache.vbo0 == buf)
		g_fast_elem_cache.prog = NULL;
#else
	(void)buf;
#endif
}

static inline __attribute__((always_inline)) void vgl_set_vert_ubo_cached(uint32_t idx, const void *ptr) {
	if (idx < 16u) {
		const uint32_t bit = 1u << idx;
		if ((gxm_state_vubo_valid & bit) && gxm_state_vubo[idx] == ptr)
			return;
		gxm_state_vubo_valid |= bit;
		gxm_state_vubo[idx] = ptr;
	}
	sceGxmSetVertexUniformBuffer(gxm_context, idx, ptr);
}

static inline __attribute__((always_inline)) void vgl_set_frag_ubo_cached(uint32_t idx, const void *ptr) {
	if (idx < 16u) {
		const uint32_t bit = 1u << idx;
		if ((gxm_state_fubo_valid & bit) && gxm_state_fubo[idx] == ptr)
			return;
		gxm_state_fubo_valid |= bit;
		gxm_state_fubo[idx] = ptr;
	}
	sceGxmSetFragmentUniformBuffer(gxm_context, idx, ptr);
}

static inline __attribute__((always_inline)) void vgl_set_vert_prog(SceGxmVertexProgram *vp) {
	if (gxm_state_vprog != vp) {
		gxm_state_vprog = vp;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
		g_fast_elem_cache.prog = NULL;
#endif
		sceGxmSetVertexProgram(gxm_context, vp);
	}
}

static inline __attribute__((always_inline)) void vgl_set_frag_prog(SceGxmFragmentProgram *fp) {
	if (gxm_state_fprog != fp) {
		gxm_state_fprog = fp;
		sceGxmSetFragmentProgram(gxm_context, fp);
	}
}

static inline __attribute__((always_inline)) void vgl_set_vert_stream(int idx, const void *ptr) {
	const uint32_t bit = 1u << idx;
	if ((gxm_state_vstream_valid & bit) && gxm_state_vstream[idx] == ptr)
		return;
	gxm_state_vstream_valid |= bit;
	gxm_state_vstream[idx] = ptr;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	g_fast_elem_cache.prog = NULL;
#endif
	sceGxmSetVertexStream(gxm_context, idx, ptr);
}

static inline __attribute__((always_inline)) void vgl_set_frag_tex_cached(int unit, texture *tex) {
#ifdef HAVE_TEX_CACHE
	if (tex->async_state || tex->last_frame == OBJ_CACHED || tex->status != TEX_VALID || (uintptr_t)tex->data <= 1u) {
		gxm_state_ftex_valid &= ~(1u << unit);
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
		g_fast_elem_cache.prog = NULL;
#endif
		vgl_bind_frag_tex(gxm_context, unit, tex);
		return;
	}
#else
	if (tex->status != TEX_VALID || (uintptr_t)tex->data <= 1u) {
		gxm_state_ftex_valid &= ~(1u << unit);
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
		g_fast_elem_cache.prog = NULL;
#endif
		sceGxmSetFragmentTexture(gxm_context, unit, &texture_slots[0].gxm_tex);
		return;
	}
#endif
	const uint32_t bit = 1u << unit;
	if ((gxm_state_ftex_valid & bit) && gxm_state_ftex_ptr[unit] == tex) {
		uint32_t a[4], b[4];
		__builtin_memcpy(a, &gxm_state_ftex[unit], 16);
		__builtin_memcpy(b, &tex->gxm_tex, 16);
		if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3])
			return;
	}
	gxm_state_ftex_valid |= bit;
	gxm_state_ftex_ptr[unit] = tex;
	gxm_state_ftex[unit] = tex->gxm_tex;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	g_fast_elem_cache.prog = NULL;
#endif
	sceGxmSetFragmentTexture(gxm_context, unit, &tex->gxm_tex);
}

static inline __attribute__((always_inline)) void vgl_set_vert_tex_cached(int unit, texture *tex) {
#ifdef HAVE_TEX_CACHE
	if (tex->async_state || tex->last_frame == OBJ_CACHED || tex->status != TEX_VALID || (uintptr_t)tex->data <= 1u) {
		gxm_state_vtex_valid &= ~(1u << unit);
		sceGxmSetVertexTexture(gxm_context, unit, &texture_slots[0].gxm_tex);
		return;
	}
#else
	if (tex->status != TEX_VALID || (uintptr_t)tex->data <= 1u) {
		gxm_state_vtex_valid &= ~(1u << unit);
		sceGxmSetVertexTexture(gxm_context, unit, &texture_slots[0].gxm_tex);
		return;
	}
#endif
	const uint32_t bit = 1u << unit;
	if ((gxm_state_vtex_valid & bit) && gxm_state_vtex_ptr[unit] == tex) {
		uint32_t a[4], b[4];
		__builtin_memcpy(a, &gxm_state_vtex[unit], 16);
		__builtin_memcpy(b, &tex->gxm_tex, 16);
		if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3])
			return;
	}
	gxm_state_vtex_valid |= bit;
	gxm_state_vtex_ptr[unit] = tex;
	gxm_state_vtex[unit] = tex->gxm_tex;
	sceGxmSetVertexTexture(gxm_context, unit, &tex->gxm_tex);
}

#ifdef HAVE_POW1_VARIANT
#define set_frag_program_variant() \
	{ \
		SceGxmFragmentProgram *variant = pow1_variant_fprog(p, is_fbo_float); \
		vgl_set_frag_prog(variant ? variant : p->fprog); \
	}
#else
#define set_frag_program_variant() vgl_set_frag_prog(p->fprog);
#endif
#ifdef HAVE_ACCURATE_MSAA
#define setup_frag_program_checked(ret_stmt) \
	{ \
		const SceGxmMultisampleMode active_msaa = VGL_ACTIVE_MSAA_MODE; \
		if (p->fprog && ((p->blend_info.raw != blend_info.raw) || (is_fbo_float != p->is_fbo_float))) { \
			p->fprog_msaa[0] = p->fprog_msaa[1] = p->fprog_msaa[2] = NULL; \
			p->fprog = NULL; \
		} else if (!p->fprog || p->msaa_mode != active_msaa) { \
			p->fprog = p->fprog_msaa[active_msaa]; \
			p->msaa_mode = active_msaa; \
		} \
		if (!p->fprog) { \
			SceGxmFragmentProgram *new_fprog = NULL; \
			if (!patch_fragment_program_gles(p->fshader->id, is_fbo_float ? SCE_GXM_OUTPUT_REGISTER_FORMAT_HALF4 : SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, active_msaa, &blend_info.info, (SceGxmProgram *)p->vshader->prog, p->has_texcoord_remap ? p->texcoord_map : NULL, &new_fprog)) { \
				ret_stmt; \
			} \
			p->fprog = new_fprog; \
			p->fprog_msaa[active_msaa] = new_fprog; \
			p->is_fbo_float = is_fbo_float; \
			p->blend_info.raw = blend_info.raw; \
			p->msaa_mode = active_msaa; \
		} \
	} \
	set_frag_program_variant();
#else
#define setup_frag_program_checked(ret_stmt) \
	if (!p->fprog || (p->blend_info.raw != blend_info.raw) || (is_fbo_float != p->is_fbo_float)) { \
		SceGxmFragmentProgram *new_fprog = NULL; \
		if (!patch_fragment_program_gles(p->fshader->id, is_fbo_float ? SCE_GXM_OUTPUT_REGISTER_FORMAT_HALF4 : SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, VGL_ACTIVE_MSAA_MODE, &blend_info.info, (SceGxmProgram *)p->vshader->prog, p->has_texcoord_remap ? p->texcoord_map : NULL, &new_fprog)) { \
			ret_stmt; \
		} \
		p->fprog = new_fprog; \
		p->is_fbo_float = is_fbo_float; \
		p->blend_info.raw = blend_info.raw; \
	} \
	if (!p->fprog) { ret_stmt; } \
	set_frag_program_variant();
#endif
#define setup_frag_program() setup_frag_program_checked(return)
	
#define align_attributes(attributes, streams) \
	attributes = temp_attributes; \
	streams = temp_streams; \
	for (int i = 0; i < p->attr_num; i++) { \
		uint8_t attr_idx = p->attr_map[i]; \
		temp_attributes[i] = cur_vao->vertex_attrib_config[attr_idx]; \
		temp_streams[i] = cur_vao->vertex_stream_config[attr_idx]; \
		attributes[i].streamIndex = i; \
	}
	
#ifdef HAVE_FFP_SHADER_SUPPORT
const char *ffp_bind_names[FFP_BINDS_NUM] = {
	"gl_ModelViewProjectionMatrix",
	"gl_ModelViewMatrix",
	"gl_NormalMatrix",
};
#endif

// Internal stuffs
GLboolean is_shark_online = GL_FALSE; // Current vitaShaRK status
static SceGxmVertexAttribute temp_attributes[VERTEX_ATTRIBS_NUM];
static SceGxmVertexStream temp_streams[VERTEX_ATTRIBS_NUM];
static vbo *ubo_buf[UBOS_NUM];
static uint32_t ubo_offset[UBOS_NUM];
static uint32_t ubo_size[UBOS_NUM];
static uint8_t tex2d_override = 0;
GLboolean dirty_shader_frag_unifs = GL_TRUE;
GLboolean dirty_shader_vert_unifs = GL_TRUE;

typedef struct {
	GLuint idx;
	char name[64];
} attr_mapping;

#ifdef STRICT_UNIFORMS_COMPLIANCE
typedef union {
	struct {
		uint32_t offset : 12;
		uint32_t program_idx : 10;
		uint32_t uniform_idx : 8;
		uint32_t is_vertex : 1;
		uint32_t zero : 1;
	};
	int raw;
} uniform_location;
#endif

// Internal runtime shader compiler settings
int32_t compiler_fastmath = GL_TRUE;
int32_t compiler_fastprecision = GL_FALSE;
int32_t compiler_fastint = GL_TRUE;
shark_opt compiler_opts = SHARK_OPT_FAST;

#define VGL_FPS_LOG_CUSTOM_DRAW(prog_ptr, n_idx) do {} while (0)

GLuint cur_program = 0; // Current in use custom program (0 = No custom program)

typedef enum {
	UNIFORM_DATA,
	UNIFORM_SAMPLER,
	UNIFORM_CUBE_SAMPLER
} uniform_type;

// Uniform struct
typedef struct {
	const SceGxmProgramParameter *ptr;
#ifdef HAVE_GLSL_TEXTURE_SIZE
	glsl_samplers_info *sampler;
#endif
	void *fptr;
	void *vptr;
	uniform_type type;
	uint8_t sampler_index;
	uint8_t param_type;
#ifdef HAVE_ASYNC_SHADERS
	uint8_t comp_count;
	uint8_t mat_rows;
	uint16_t gl_type;
	uint16_t array_size;
	char async_name[64];
#endif
} uniform;

// Program status enum
typedef enum {
	PROG_INVALID,
	PROG_UNLINKED,
	PROG_LINKED
} prog_status;

// Uniform buffer object struct
typedef struct {
	const SceGxmProgramParameter *ptr;
	uint32_t bind;
	uint32_t idx;
	void *alias;
	void *chain;
} ubo;

#ifdef ENABLE_LEGACY_PIPELINE
typedef enum {
	VGL_ATTRIB_REGULAR,
	VGL_ATTRIB_PACKED,
	VGL_ATTRIB_UNPACKED
} attrib_mode;
#endif

// Program struct holding vertex/fragment shader info
typedef struct {
	shader *vshader;
	shader *fshader;
	uint8_t status;
	GLboolean vertex_detached, fragment_detached;
	uint8_t max_frag_texunit_idx;
	uint8_t max_vert_texunit_idx;
	uniform *vert_texunits[TEXTURE_IMAGE_UNITS_NUM];
	uniform *frag_texunits[TEXTURE_IMAGE_UNITS_NUM];
	SceGxmVertexAttribute attr[VERTEX_ATTRIBS_NUM];
	SceGxmVertexStream stream[VERTEX_ATTRIBS_NUM];
	uint8_t attr_map[VERTEX_ATTRIBS_NUM];
	SceGxmVertexProgram *vprog;
	SceGxmFragmentProgram *fprog;
#ifdef HAVE_ACCURATE_MSAA
	SceGxmMultisampleMode msaa_mode;
	SceGxmFragmentProgram *fprog_msaa[3];
#endif
	blend_config blend_info;
	GLuint attr_num;
	GLuint attr_idx;
#ifdef ENABLE_LEGACY_PIPELINE
	attrib_mode attr_mode;
#endif
#ifdef HAVE_FFP_SHADER_SUPPORT
	uniform *ffp_binds[FFP_BINDS_NUM];
#endif
#ifdef HAVE_GLSL_TEXTURE_SIZE
	float **samplers_ptr;
#endif
	uniform *vert_uniforms;
	uniform *frag_uniforms;
	uint32_t vert_uniforms_num;
	uint32_t frag_uniforms_num;
	ubo *vert_ubos;
	ubo *frag_ubos;
	GLuint attr_highest_idx;
	GLboolean has_unaligned_attrs;
	GLboolean is_fbo_float;
	uint8_t num_glsl_attr;
	attr_mapping *glsl_attr_map;
	void *unif_fbuffer;
	void *unif_vbuffer;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	uint32_t vertex_layout_version;
#endif
#ifdef HAVE_POW1_VARIANT
	SceGxmFragmentProgram *vfprog; // pow1 variant, patched for vblend/v_is_fbo_float
	uint32_t vblend_raw;
	GLboolean v_is_fbo_float, v_built;
#ifdef HAVE_ACCURATE_MSAA
	SceGxmMultisampleMode v_msaa_mode;
#endif
	int16_t env_word; // EnvironmentParameters (F32 vec3) in unif_fbuffer, -1 none, -2 unknown
#endif
#ifdef HAVE_CLUSTER_CULL
	int8_t io_cull; // index_opt.c: 0 unknown, 1 LocalToProjection, 2 ViewProjection*LocalToWorld, -1 not
	uint8_t io_pos_attr;
	uint8_t io_bi_attr, io_bw_attr, io_has_bones;
	uint16_t io_mvp_word;
	uint16_t io_vp_word;
	uint16_t io_lw_word;
#endif
#ifdef HAVE_BIOSHOCK_RENDERER
	int16_t mask_word; // mlEmptyMask in the default fragment uniform buffer, or -1
	uint8_t mask_slot; // TextureDetail resource index
	uint8_t validation; // Result of glValidateProgram (PROG_NOT_VALIDATED, PROG_VALIDATED, PROG_UBO_MISSING)
	int16_t lmask_word; // LightMasks[0] in the default fragment uniform buffer, or -1
	uint8_t lmask_words; // 12 (1-layer) or 24 (2-layer TextureLightmap2)
	shader *public_vshader; // Attached shaders while vshader and fshader are a substituted pair (coordinate_pair_binary.inc)
	shader *public_fshader;
#endif
	int16_t pos_mvp_word; // LocalToProjection F32 mat4 word offset in unif_vbuffer (-1 none, -2 unknown)
	int16_t pos_lw_word;  // LocalToWorld F32 mat4 word offset in unif_vbuffer (-1 none)
	int16_t pos_vp_word;  // ViewProjection F32 mat4 word offset in unif_vbuffer (-1 none)
	uint8_t pos_mat_bad;  // 1 if active position transform matrix contains NaN/Inf
	uint8_t texcoord_map[10];
	GLboolean has_texcoord_remap;
#ifdef HAVE_ASYNC_SHADERS
	GLboolean async_unfinalized;
	void *async_vshadow;
	void *async_fshadow;
#endif
} program;

static inline GLboolean vgl_mat16_has_nonfinite(const uint32_t *wp) {
	uint32_t bad = 0;
	for (int i = 0; i < 16; i++)
		bad |= (((~wp[i]) & 0x7f800000u) == 0u);
	return bad != 0u;
}

static int16_t vgl_find_vunif_mat4_word(const SceGxmProgram *vprog, uint32_t buf_bytes, const char *name) {
	const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(vprog, name);
	if (!q || sceGxmProgramParameterGetCategory(q) != SCE_GXM_PARAMETER_CATEGORY_UNIFORM ||
	    sceGxmProgramParameterGetContainerIndex(q) != UBOS_NUM ||
	    sceGxmProgramParameterGetType(q) != SCE_GXM_PARAMETER_TYPE_F32)
		return -1;
	uint32_t w = sceGxmProgramParameterGetResourceIndex(q);
	uint32_t n = sceGxmProgramParameterGetComponentCount(q) * sceGxmProgramParameterGetArraySize(q);
	if (n < 16u || w > 32767u || (w + 16u) * 4u > buf_bytes)
		return -1;
	return (int16_t)w;
}

static void vgl_refresh_pos_mat_bad(program *p) {
	if (!p->unif_vbuffer || !p->vshader || !p->vshader->prog) {
		p->pos_mat_bad = 0;
		return;
	}
	if (p->pos_mvp_word == -2) {
		uint32_t sz = p->vshader->unif_buf_size;
		p->pos_mvp_word = vgl_find_vunif_mat4_word(p->vshader->prog, sz, "LocalToProjection");
		p->pos_lw_word = (p->pos_mvp_word < 0) ? vgl_find_vunif_mat4_word(p->vshader->prog, sz, "LocalToWorld") : -1;
		p->pos_vp_word = (p->pos_mvp_word < 0) ? vgl_find_vunif_mat4_word(p->vshader->prog, sz, "ViewProjection") : -1;
	}
	const uint32_t *vb = (const uint32_t *)p->unif_vbuffer;
	if (p->pos_mvp_word >= 0) {
		p->pos_mat_bad = vgl_mat16_has_nonfinite(vb + p->pos_mvp_word) ? 1u : 0u;
	} else {
		uint8_t bad = 0;
		if (p->pos_lw_word >= 0 && vgl_mat16_has_nonfinite(vb + p->pos_lw_word)) bad = 1;
		if (!bad && p->pos_vp_word >= 0 && vgl_mat16_has_nonfinite(vb + p->pos_vp_word)) bad = 1;
		p->pos_mat_bad = bad;
	}
}

#ifdef HAVE_BIOSHOCK_RENDERER
/* Only the lightmap shader rewritten by ml_aggregate_shader_source has
 * this private input. Resolve both offsets after linking, including
 * links from the shader pack. Sampler slots vary between materials. */
static void link_lightmap_mask(program *p) {
	p->mask_word = -1;
	const SceGxmProgram *frag = p->fshader->prog;
	if (!frag || !p->unif_fbuffer)
		return;

	const SceGxmProgramParameter *flag = sceGxmProgramFindParameterByName(frag, "mlEmptyMask");
	if (!flag || sceGxmProgramParameterGetCategory(flag) != SCE_GXM_PARAMETER_CATEGORY_UNIFORM ||
	    sceGxmProgramParameterGetContainerIndex(flag) != UBOS_NUM ||
	    sceGxmProgramParameterGetType(flag) != SCE_GXM_PARAMETER_TYPE_F32 ||
	    sceGxmProgramParameterGetComponentCount(flag) != 1 || sceGxmProgramParameterGetArraySize(flag) != 1)
		return;
	const SceGxmProgramParameter *tex = sceGxmProgramFindParameterByName(frag, "TextureDetail");
	if (!tex || sceGxmProgramParameterGetCategory(tex) != SCE_GXM_PARAMETER_CATEGORY_SAMPLER)
		return;
	const unsigned word = sceGxmProgramParameterGetResourceIndex(flag);
	const unsigned slot = sceGxmProgramParameterGetResourceIndex(tex);
	if (word >= p->fshader->unif_buf_size / 4 || word > 32767 || slot >= TEXTURE_IMAGE_UNITS_NUM)
		return;
	p->mask_word = (int16_t)word;
	p->mask_slot = (uint8_t)slot;
}

static inline GLboolean empty_lightmap_mask(const program *p) {
	const unsigned slot = p->mask_slot;
	if (slot >= p->max_frag_texunit_idx || !p->frag_texunits[slot] || !(gxm_state_ftex_valid & (1u << slot)))
		return GL_FALSE;

	/* Check the descriptor actually bound to GXM. This exact 1x1 linear
	 * U8U8U8U8 placeholder has one mip and no channel constants. Proxies
	 * and unresolved restores invalidate the cached binding. */
	uint32_t words[4];
	__builtin_memcpy(words, &gxm_state_ftex[slot], sizeof(words));
	if (words[0] != 0x03e01490u || words[1] != 0x6c000000u || words[3] != 0x80000000u)
		return GL_FALSE;
	const texture *tex = gxm_state_ftex_ptr[slot];
	if (!tex || tex->status != TEX_VALID || !tex->data || (uintptr_t)tex->data != words[2] ||
	    tex->ref_counter || tex->dirty)
		return GL_FALSE;
	uint32_t pixel;
	__builtin_memcpy(&pixel, tex->data, sizeof(pixel));
	return pixel == 0;
}

static inline void update_lightmap_mask(program *p) {
	if (p->mask_word < 0 || !p->unif_fbuffer)
		return;
	/* A texture change alone can require a new uniform upload. */
	float *flag = (float *)p->unif_fbuffer + p->mask_word;
	const float value = empty_lightmap_mask(p) ? 1.0f : 0.0f;
	if (*flag != value) {
		*flag = value;
		dirty_shader_frag_unifs = GL_TRUE;
	}
}
#else
#define update_lightmap_mask(p) ((void)0)
#endif

#ifdef HAVE_BIOSHOCK_RENDERER
static void link_lightmap_zero_masks(program *p) {
	p->lmask_word = -1;
	p->lmask_words = 0;
	if (p->mask_word < 0 || !p->fshader || !p->fshader->prog || !p->unif_fbuffer)
		return;
	const SceGxmProgram *frag = p->fshader->prog;
	const SceGxmProgramParameter *lm = sceGxmProgramFindParameterByName(frag, "LightMasks");
	if (!lm || sceGxmProgramParameterGetCategory(lm) != SCE_GXM_PARAMETER_CATEGORY_UNIFORM ||
	    sceGxmProgramParameterGetContainerIndex(lm) != UBOS_NUM ||
	    sceGxmProgramParameterGetType(lm) != SCE_GXM_PARAMETER_TYPE_F32)
		return;
	const unsigned word = sceGxmProgramParameterGetResourceIndex(lm);
	const unsigned total_words = sceGxmProgramParameterGetArraySize(lm) * sceGxmProgramParameterGetComponentCount(lm);
	if (total_words == 0 || word > 32767)
		return;
	const SceGxmProgramParameter *lm2 = sceGxmProgramFindParameterByName(frag, "TextureLightmap2");
	unsigned active = (lm2 && sceGxmProgramParameterGetCategory(lm2) == SCE_GXM_PARAMETER_CATEGORY_SAMPLER) ? 24u : 12u;
	if (active > total_words)
		active = total_words;
	if (word + active > p->fshader->unif_buf_size / 4u)
		return;
	p->lmask_word = (int16_t)word;
	p->lmask_words = (uint8_t)active;
}

static inline GLboolean zero_lightmap_masks(const program *p) {
	if (p->lmask_word < 0 || !p->lmask_words || !p->unif_fbuffer)
		return GL_FALSE;
	const uint32_t *w = (const uint32_t *)p->unif_fbuffer + p->lmask_word;
	uint32_t acc = 0;
	for (unsigned i = 0; i < p->lmask_words; i++)
		acc |= (w[i] & 0x7fffffffu);
	return acc == 0u;
}

static inline void update_lightmap_mask_fast(program *p) {
	if (p->mask_word < 0 || !p->unif_fbuffer)
		return;
	float *flag = (float *)p->unif_fbuffer + p->mask_word;
	const float value = (empty_lightmap_mask(p) || zero_lightmap_masks(p)) ? 1.0f : 0.0f;
	if (*flag != value) {
		*flag = value;
		dirty_shader_frag_unifs = GL_TRUE;
	}
}

__attribute__((weak)) int ml_bioshock_fast_fragment_gxp(const void *raw_gxp, uint32_t raw_size,
                                                        const void **out_gxp, uint32_t *out_size,
                                                        const void **out_pow1, uint32_t *out_pow1_size);
#else
#define link_lightmap_zero_masks(p) ((void)0)
#define update_lightmap_mask_fast(p) ((void)0)
#endif

#ifdef HAVE_POW1_VARIANT
static int pow1_variant_register(shader *s, SceGxmProgram *prog);
static SceGxmFragmentProgram *pow1_variant_fprog(program *p, GLboolean is_fbo_float);
#endif

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
enum {
	VERTEX_LAYOUT_MULTI_DRAW,
	VERTEX_LAYOUT_ARRAYS,
	VERTEX_LAYOUT_ELEMENTS
};

typedef struct {
	program *prog;
	vao *vao;
	uint32_t prog_version;
	uint32_t vao_version;
	uint8_t type;
	uint8_t variant;
	GLboolean is_packed;
	GLboolean is_full_vbo;
	SceGxmVertexAttribute attr[VERTEX_ATTRIBS_NUM];
	SceGxmVertexStream stream[VERTEX_ATTRIBS_NUM];
	SceGxmVertexProgram *vprog;
} vertex_layout_cache_entry;

#define VERTEX_LAYOUT_CACHE_SETS 8
#define VERTEX_LAYOUT_CACHE_WAYS 4
static uint32_t vertex_program_layout_current_ver = 0;
static vertex_layout_cache_entry vertex_layout_cache[VERTEX_LAYOUT_CACHE_SETS][VERTEX_LAYOUT_CACHE_WAYS] = {};
static uint8_t vertex_layout_cache_id[VERTEX_LAYOUT_CACHE_SETS] = {};

static inline __attribute__((always_inline)) uint32_t vertex_layout_set_idx(const program *p) {
	return ((uint32_t)(uintptr_t)p >> 6) & (VERTEX_LAYOUT_CACHE_SETS - 1);
}

static inline __attribute__((always_inline)) GLboolean vertex_layout_packed_matches(const program *p, const vertex_layout_cache_entry *entry) {
	if (!entry->is_packed || p->attr_num <= 1)
		return GL_TRUE;
	const uint8_t first_idx = p->attr_map[0];
	const uint32_t first_vbo = cur_vao->vertex_attrib_vbo[first_idx];
	const uint32_t first_off = cur_vao->vertex_attrib_offsets[first_idx];
	for (int i = 1; i < p->attr_num; i++) {
		const uint8_t attr_idx = p->attr_map[i];
		if (cur_vao->vertex_attrib_vbo[attr_idx] != first_vbo ||
			(cur_vao->vertex_attrib_offsets[attr_idx] - first_off) != entry->attr[i].offset)
			return GL_FALSE;
	}
	return GL_TRUE;
}

static inline __attribute__((always_inline)) vertex_layout_cache_entry *vertex_layout_lookup(program *p, uint8_t type, uint8_t variant) {
	vertex_layout_cache_entry *ways = vertex_layout_cache[vertex_layout_set_idx(p)];
	for (uint32_t i = 0; i < VERTEX_LAYOUT_CACHE_WAYS; i++) {
		vertex_layout_cache_entry *entry = &ways[i];
		if (entry->prog == p && entry->vao == cur_vao && entry->type == type && entry->prog_version == p->vertex_layout_version && entry->vao_version == cur_vao->vertex_layout_version && entry->variant == variant && vertex_layout_packed_matches(p, entry)) {
			return entry;
		}
	}
	return NULL;
}

static inline __attribute__((always_inline)) vertex_layout_cache_entry *vertex_layout_lookup_simple(program *p, uint8_t type) {
	vertex_layout_cache_entry *ways = vertex_layout_cache[vertex_layout_set_idx(p)];
	for (uint32_t i = 0; i < VERTEX_LAYOUT_CACHE_WAYS; i++) {
		vertex_layout_cache_entry *entry = &ways[i];
		if (entry->prog == p && entry->vao == cur_vao && entry->type == type && entry->prog_version == p->vertex_layout_version && entry->vao_version == cur_vao->vertex_layout_version && vertex_layout_packed_matches(p, entry)) {
			return entry;
		}
	}
	return NULL;
}

static inline __attribute__((always_inline)) void vertex_layout_cache_insert(program *p, uint8_t type, uint8_t variant,
	GLboolean is_packed, GLboolean is_full_vbo, const SceGxmVertexAttribute *attributes, const SceGxmVertexStream *streams) {
	uint32_t set = vertex_layout_set_idx(p);
	uint8_t idx = vertex_layout_cache_id[set];
	vertex_layout_cache_id[set] = (idx + 1) & (VERTEX_LAYOUT_CACHE_WAYS - 1);
	vertex_layout_cache_entry *entry = &vertex_layout_cache[set][idx];
	entry->prog = p;
	entry->vao = cur_vao;
	entry->prog_version = p->vertex_layout_version;
	entry->vao_version = cur_vao->vertex_layout_version;
	entry->type = type;
	entry->variant = variant;
	entry->is_packed = is_packed;
	entry->is_full_vbo = is_full_vbo;
	vgl_fast_memcpy(entry->attr, attributes, p->attr_num * sizeof(SceGxmVertexAttribute));
	vgl_fast_memcpy(entry->stream, streams, p->attr_num * sizeof(SceGxmVertexStream));
	entry->vprog = p->vprog;
}

static inline __attribute__((always_inline)) GLboolean vertex_layout_setup_ptrs(program *p, GLboolean is_packed,
	uint32_t first, uint32_t packed_count, uint32_t unpacked_count, void **ptrs) {
	uint8_t first_attr_idx = p->attr_map[0];
	vbo *target_vbo = (vbo *)cur_vao->vertex_attrib_vbo[first_attr_idx];

	if (is_packed) {
		uint32_t stride = cur_vao->vertex_stream_config[first_attr_idx].stride;
		if (target_vbo) {
			if (!target_vbo->ptr)
				return GL_FALSE;
			ptrs[0] = (uint8_t *)target_vbo->ptr + cur_vao->vertex_attrib_offsets[first_attr_idx] + first * stride;
			target_vbo->last_frame = vgl_framecount;
		} else {
			uint32_t size = packed_count * stride;
#ifdef SAFER_DRAW_SPEEDHACK
			if (size > SAFE_DRAW_SIZE_THRESHOLD) {
				ptrs[0] = (void *)cur_vao->vertex_attrib_offsets[first_attr_idx] + first * stride;
			} else
#endif
			{
				ptrs[0] = gpu_alloc_mapped_temp(size);
				if (!ptrs[0])
					return GL_FALSE;
				vgl_draw_copy(ptrs[0], (void *)cur_vao->vertex_attrib_offsets[first_attr_idx] + first * stride, size);
			}
		}
	} else {
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			if (cur_vao->vertex_attrib_state & (1 << attr_idx)) {
				uint32_t stride = cur_vao->vertex_stream_config[attr_idx].stride;
				vbo *attr_vbo = (vbo *)cur_vao->vertex_attrib_vbo[attr_idx];
				if (attr_vbo) {
					if (!attr_vbo->ptr)
						return GL_FALSE;
					ptrs[i] = (uint8_t *)attr_vbo->ptr + cur_vao->vertex_attrib_offsets[attr_idx] + first * stride;
					attr_vbo->last_frame = vgl_framecount;
				} else {
					uint32_t size = unpacked_count * stride;
#ifdef SAFER_DRAW_SPEEDHACK
					if (size > SAFE_DRAW_SIZE_THRESHOLD) {
						ptrs[i] = (void *)cur_vao->vertex_attrib_offsets[attr_idx] + first * stride;
					} else
#endif
					{
						ptrs[i] = gpu_alloc_mapped_temp(size);
						if (!ptrs[i])
							return GL_FALSE;
						vgl_draw_copy(ptrs[i], (void *)cur_vao->vertex_attrib_offsets[attr_idx] + first * stride, size);
					}
				}
			}
		}
	}
	return GL_TRUE;
}
#endif

// Internal shaders and array
static shader *shaders[MAX_CUSTOM_SHADERS];
static program *progs;

static GLboolean ensure_custom_shader_storage(void) {
	if (progs)
		return GL_TRUE;
	progs = vglCalloc(MAX_CUSTOM_PROGRAMS, sizeof(*progs));
	return progs ? GL_TRUE : GL_FALSE;
}

#ifdef HAVE_BIOSHOCK_RENDERER
// Validation is separate from link success. An active uniform block without
// backing storage cannot be used by this renderer; let callers defer warmup.
enum {
	PROG_NOT_VALIDATED,
	PROG_VALIDATED,
	PROG_UBO_MISSING
};
static const char program_validation_log[] = "Active uniform buffer has no backing storage";

static GLboolean program_uniform_buffers_ready(const program *p) {
	const ubo *heads[2] = {p->vert_ubos, p->frag_ubos};
	for (unsigned stage = 0; stage < 2; stage++) {
		unsigned visited = 0;
		for (const ubo *u = heads[stage]; u; u = (const ubo *)u->chain) {
			if (++visited > UBOS_NUM)
				return GL_FALSE;
			const ubo *b = stage == 0 && u->alias ? (const ubo *)u->alias : u;
			if (b->bind >= UBOS_NUM || !ubo_buf[b->bind] || !ubo_buf[b->bind]->ptr)
				return GL_FALSE;
		}
	}
	return GL_TRUE;
}

// Private fault-only readout. No binding, draw or error-state modification.
unsigned vgl_bioshock_bone_diag(uint32_t *out, unsigned capacity) {
	if (!out || capacity < 16)
		return 0;
	for (unsigned i = 0; i < 16; i++)
		out[i] = 0;
	out[0] = 1;
	out[1] = cur_program;
	if (!progs || !cur_program || cur_program > MAX_CUSTOM_PROGRAMS)
		return 16;
	program *p = &progs[cur_program - 1];
	out[2] = p->status;
	out[3] = (uint32_t)(uintptr_t)p->vshader;
	out[4] = (uint32_t)(uintptr_t)p->fshader;
	ubo *u = p->vert_ubos;
	out[5] = (uint32_t)(uintptr_t)u;
	if (!u)
		return 16;
	ubo *b = u->alias ? u->alias : u;
	out[6] = (uint32_t)(uintptr_t)b;
	out[7] = b->bind;
	out[8] = b->idx;
	out[14] = (uint32_t)(uintptr_t)u->chain;
	out[15] = (uint32_t)(uintptr_t)b->ptr;
	if (b->bind >= UBOS_NUM)
		return 16;
	vbo *v = ubo_buf[b->bind];
	out[9] = (uint32_t)(uintptr_t)v;
	out[10] = ubo_offset[b->bind];
	if (v) {
		out[11] = (uint32_t)(uintptr_t)v->ptr;
		out[12] = (uint32_t)v->size;
		out[13] = v->last_frame;
	}
	return 16;
}
#endif

static inline __attribute__((always_inline)) GLboolean program_ready_for_draw(const program *p) {
	if (!p || p->status != PROG_LINKED || !p->vshader || !p->fshader || !p->vshader->prog || !p->fshader->prog)
		return GL_FALSE;
	if ((p->vshader->unif_buf_size && !p->unif_vbuffer) || (p->fshader->unif_buf_size && !p->unif_fbuffer))
		return GL_FALSE;
#ifdef HAVE_BIOSHOCK_RENDERER
	if ((p->vert_ubos || p->frag_ubos) && !program_uniform_buffers_ready(p))
		return GL_FALSE;
#endif
	return GL_TRUE;
}

#ifdef HAVE_SHARK_LOG
static char *shark_log = NULL;
#endif
#ifdef HAVE_LINK_TRACE

static void vgl_link_trace_dump_source(const char *path, const char *stage, const shader *s) {
	int result = -1;
	if (s && s->source && s->size) {
		SceUID file = sceIoOpen(path, SCE_O_CREAT | SCE_O_WRONLY | SCE_O_TRUNC, 0777);
		if (file >= 0) {
			result = sceIoWrite(file, s->source, s->size);
			sceIoClose(file);
		}
	}
	sceClibPrintf("VGL_LINK_SOURCE_DUMP stage=%s bytes=%u result=%d path=%s\n",
		stage, s ? (unsigned)s->size : 0u, result, path);
}
#endif

#ifdef STRICT_UNIFORMS_COMPLIANCE
static inline __attribute__((always_inline)) uniform *get_uniform_from_ptr(GLint ptr, uint32_t *offset) {
	uniform_location u;
	u.raw = ptr;
	uniform *ret = u.is_vertex ? &progs[u.program_idx].vert_uniforms[u.uniform_idx] : &progs[u.program_idx].frag_uniforms[u.uniform_idx];
	*offset = u.offset;
	return ret;
}
#else
#define get_uniform_from_ptr(ptr, offs) (-ptr)
#endif

#ifdef HAVE_ASYNC_SHADERS
static void shd_async_cancel_shader(shader *s);
static GLboolean shd_async_prepare_draw(program *p);
static GLboolean shd_async_wait_program(program *p);
#endif

void release_shader(shader *s) {
#ifdef HAVE_ASYNC_SHADERS
	shd_async_cancel_shader(s);
#endif
	// Deallocating shader and unregistering it from sceGxmShaderPatcher
	if (s->prog) {
		vglVertexProgramCacheInvalidate(s->id);
		vgl_free((void *)s->prog);
		while (s->mat) {
			matrix_uniform *m = (matrix_uniform *)s->mat->chain;
			vgl_free(s->mat);
			s->mat = m;
		}
		while (s->unif_blk) {
			block_uniform *b = (block_uniform *)s->unif_blk->chain;
			vgl_free(s->unif_blk);
			s->unif_blk = b;
		}
#ifdef HAVE_SHARK_LOG
		if (s->log) {
			vgl_free(s->log);
		}
#endif
	}
	if (s->source) {
		vgl_free(s->source);
	}
#ifdef HAVE_POW1_VARIANT
	if (s->variant_state > 0 && s->variant_id) {
		sceGxmShaderPatcherForceUnregisterProgram(gxm_shader_patcher, s->variant_id);
		s->variant_id = NULL;
	}
	if (s->variant_prog) {
		vgl_free((void *)s->variant_prog);
		s->variant_prog = NULL;
	}
	if (s->variant_source) {
		vgl_free(s->variant_source);
		s->variant_source = NULL;
	}
	s->variant_state = -1;
#endif
#ifdef HAVE_BIOSHOCK_RENDERER
	// A program's private substituted shader is not in the table
	if (shaders[s->slot] == s)
		shaders[s->slot] = NULL;
#else
	shaders[s->slot] = NULL;
#endif
	vgl_free(s);
}

// Shaders attached to a program, as queries see them
#ifdef HAVE_BIOSHOCK_RENDERER
#include "coordinate_pair_binary.inc"
#define attached_vshader(p) coordinate_public_vertex(p)
#define attached_fshader(p) coordinate_public_fragment(p)
#else
#define attached_vshader(p) ((p)->vshader)
#define attached_fshader(p) ((p)->fshader)
#endif

float *reserve_attrib_pool(uint8_t count) {
	float *res = cur_vao->vertex_attrib_pool_ptr;
	cur_vao->vertex_attrib_pool_ptr += count;
	if (cur_vao->vertex_attrib_pool_ptr > cur_vao->vertex_attrib_pool_limit) {
		cur_vao->vertex_attrib_pool_ptr = cur_vao->vertex_attrib_pool + count;
		return cur_vao->vertex_attrib_pool;
	}
	return res;
}

static inline __attribute__((always_inline)) GLenum gxm_vd_fmt_to_gl(SceGxmAttributeFormat fmt) {
	switch (fmt) {
	case SCE_GXM_ATTRIBUTE_FORMAT_F16:
		return GL_HALF_FLOAT;
	case SCE_GXM_ATTRIBUTE_FORMAT_F32:
		return GL_FLOAT;
	case SCE_GXM_ATTRIBUTE_FORMAT_S16:
	case SCE_GXM_ATTRIBUTE_FORMAT_S16N:
		return GL_SHORT;
	case SCE_GXM_ATTRIBUTE_FORMAT_U16:
	case SCE_GXM_ATTRIBUTE_FORMAT_U16N:
		return GL_UNSIGNED_SHORT;
	case SCE_GXM_ATTRIBUTE_FORMAT_S8:
	case SCE_GXM_ATTRIBUTE_FORMAT_S8N:
		return GL_BYTE;
	case SCE_GXM_ATTRIBUTE_FORMAT_U8:
	case SCE_GXM_ATTRIBUTE_FORMAT_U8N:
		return GL_UNSIGNED_BYTE;
	default:
		return GL_FLOAT;
#ifdef HAVE_CLIENT_ARRAY_GROUPS
	}
}

static inline __attribute__((always_inline)) uint32_t gxm_vd_fmt_size(SceGxmAttributeFormat fmt) {
	switch (fmt) {
	case SCE_GXM_ATTRIBUTE_FORMAT_F32:
		return 4;
	case SCE_GXM_ATTRIBUTE_FORMAT_F16:
	case SCE_GXM_ATTRIBUTE_FORMAT_S16:
	case SCE_GXM_ATTRIBUTE_FORMAT_S16N:
	case SCE_GXM_ATTRIBUTE_FORMAT_U16:
	case SCE_GXM_ATTRIBUTE_FORMAT_U16N:
		return 2;
	case SCE_GXM_ATTRIBUTE_FORMAT_S8:
	case SCE_GXM_ATTRIBUTE_FORMAT_S8N:
	case SCE_GXM_ATTRIBUTE_FORMAT_U8:
	case SCE_GXM_ATTRIBUTE_FORMAT_U8N:
		return 1;
	default:
		return 0;
	}
}

/*
 * The packed paths only recognize interleaved client arrays whose second
 * attribute follows the first. Any other attribute order copies the whole
 * vertex range once per attribute. When every active attribute is client
 * memory with one stride and lies inside one vertex record, copy the records
 * once from the lowest attribute and address each attribute by its offset.
 */
static GLboolean gather_interleaved_client_attribs(program *p, SceGxmVertexAttribute *attributes, SceGxmVertexStream *streams, void **ptrs, uint32_t first, uint32_t count, uint32_t rebase) {
	uint32_t base = 0xFFFFFFFF, stride = 0, active = 0;
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		if (!(cur_vao->vertex_attrib_state & (1 << attr_idx)))
			continue;
		if (cur_vao->vertex_attrib_vbo[attr_idx])
			return GL_FALSE;
		if (stride && streams[i].stride != stride)
			return GL_FALSE;
		stride = streams[i].stride;
		if (cur_vao->vertex_attrib_offsets[attr_idx] < base)
			base = cur_vao->vertex_attrib_offsets[attr_idx];
		active++;
	}
	if (active < 2 || !stride)
		return GL_FALSE;
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		if (!(cur_vao->vertex_attrib_state & (1 << attr_idx)))
			continue;
		uint32_t bytes = gxm_vd_fmt_size(attributes[i].format) * attributes[i].componentCount;
		if (!bytes || cur_vao->vertex_attrib_offsets[attr_idx] - base + bytes > stride)
			return GL_FALSE;
	}
	ptrs[0] = gpu_alloc_mapped_temp(count * stride);
	if (!ptrs[0])
		return GL_FALSE;
	vgl_draw_copy(ptrs[0], (void *)base + first * stride, count * stride);
	ptrs[0] = (uint8_t *)ptrs[0] - rebase * stride;
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		attributes[i].regIndex = p->attr[attr_idx].regIndex;
		if (cur_vao->vertex_attrib_state & (1 << attr_idx)) {
			attributes[i].offset = cur_vao->vertex_attrib_offsets[attr_idx] - base;
		} else {
			disable_draw_attrib(i)
		}
	}
	return GL_TRUE;
}

/* The unpacked path copies the whole vertex range once per client attribute.
 * Attributes read from one client array (same stride, inside one record of a
 * common base) share one copy here and read it at their own offsets; every
 * other attribute is handled as before. */
static GLboolean handle_unpacked_attribs_grouped(program *p, SceGxmVertexAttribute *attributes, SceGxmVertexStream *streams, void **ptrs, uint32_t first, uint32_t count, uint32_t rebase) {
	uint32_t grouped = 0;
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		attributes[i].regIndex = p->attr[attr_idx].regIndex;
		if (grouped & (1 << i))
			continue;
		uint32_t members = 0, base = 0xFFFFFFFF, stride = streams[i].stride;
		if ((cur_vao->vertex_attrib_state & (1 << attr_idx)) && !cur_vao->vertex_attrib_vbo[attr_idx] && stride) {
			uint32_t lead = cur_vao->vertex_attrib_offsets[attr_idx];
			for (int j = i; j < p->attr_num; j++) {
				uint8_t idx = p->attr_map[j];
				uint32_t off = cur_vao->vertex_attrib_offsets[idx];
				if ((grouped & (1 << j)) || !(cur_vao->vertex_attrib_state & (1 << idx)) || cur_vao->vertex_attrib_vbo[idx] ||
					streams[j].stride != stride || off + stride <= lead || lead + stride <= off)
					continue;
				members |= 1 << j;
				if (off < base)
					base = off;
			}
			for (int j = i; j < p->attr_num && members; j++) {
				if (!(members & (1 << j)))
					continue;
				uint32_t bytes = gxm_vd_fmt_size(attributes[j].format) * attributes[j].componentCount;
				if (!bytes || cur_vao->vertex_attrib_offsets[p->attr_map[j]] - base + bytes > stride)
					members = 0;
			}
		}
		if (!(members & (members - 1))) {
			handle_unpacked_attrib(first, count);
			if (rebase && (cur_vao->vertex_attrib_state & (1 << attr_idx)))
				ptrs[i] = (uint8_t *)ptrs[i] - rebase * streams[i].stride;
			continue;
		}
		uint8_t *copy = gpu_alloc_mapped_temp(count * stride);
		if (!copy)
			return GL_FALSE;
		vgl_draw_copy(copy, (void *)base + first * stride, count * stride);
		copy -= rebase * stride;
		for (int j = i; j < p->attr_num; j++) {
			if (!(members & (1 << j)))
				continue;
			ptrs[j] = copy;
			attributes[j].offset = cur_vao->vertex_attrib_offsets[p->attr_map[j]] - base;
		}
		grouped |= members;
#endif
	}
	return GL_TRUE;
}

static inline __attribute__((always_inline)) GLenum gxm_attr_type_to_gl(uint8_t size, uint8_t num) {
	switch (size * num) {
	case 1:
		return GL_FLOAT;
	case 2:
		return GL_FLOAT_VEC2;
	case 3:
		return GL_FLOAT_VEC3;
	case 4:
		return GL_FLOAT_VEC4;
	case 9:
		return GL_FLOAT_MAT3;
	case 16:
		return GL_FLOAT_MAT4;
	default:
		return GL_FLOAT;
	}
}

static inline __attribute__((always_inline)) GLenum gxm_unif_type_to_gl(SceGxmParameterType type, uint8_t count, int *size) {
	switch (type) {
	case SCE_GXM_PARAMETER_TYPE_F32:
	case SCE_GXM_PARAMETER_TYPE_F16:
	case SCE_GXM_PARAMETER_TYPE_C10:
		switch (count) {
		case 1:
			return GL_FLOAT;
		case 2:
			return GL_FLOAT_VEC2;
		case 3:
			return GL_FLOAT_VEC3;
		case 4:
			return GL_FLOAT_VEC4;
		default:
			return GL_FLOAT;
		}
	case SCE_GXM_PARAMETER_TYPE_U32:
	case SCE_GXM_PARAMETER_TYPE_S32:
		switch (count) {
		case 1:
			return GL_INT;
		case 2:
			return GL_INT_VEC2;
		case 3:
			return GL_INT_VEC3;
		case 4:
			return GL_INT_VEC4;
		default:
			return GL_INT;
		}
	default:
		return GL_FLOAT;
	}
}

static inline __attribute__((always_inline)) void gxm_unif_to_mat(GLenum *type, int *size) {
	switch (*type) {
	case GL_FLOAT_VEC2:
		*type = GL_FLOAT_MAT2;
		*size = *size / 2;
		break;
	case GL_FLOAT_VEC3:
		*type = GL_FLOAT_MAT3;
		*size = *size / 3;
		break;
	case GL_FLOAT_VEC4:
		*type = GL_FLOAT_MAT4;
		*size = *size / 4;
		break;
	default:
		break;
	}
}

static inline __attribute__((always_inline)) size_t serialized_shader_size(shader *s, GLboolean have_bindings, uint32_t *matrix_uniforms_num) {
	*matrix_uniforms_num = 0;
	matrix_uniform *m = s->mat;
	while (m) {
		*matrix_uniforms_num = *matrix_uniforms_num + 1;
		m = (matrix_uniform *)m->chain;
	}
	size_t sz = (1 + *matrix_uniforms_num) * sizeof(uint32_t) + s->size;
	if (have_bindings)
		sz += sizeof(binds_map);
#ifdef HAVE_GLSL_TEXTURE_SIZE
	sz += sizeof(glsl_samplers_info) * s->sized_samplers_num + sizeof(uint8_t);
#endif
	sz += sizeof(uint8_t);
	uint8_t ubo_cnt = 0;
	for (block_uniform *b = s->unif_blk; b && ubo_cnt < 16u; b = (block_uniform *)b->chain) {
		size_t nlen = strlen(b->name);
		if (nlen > 127u) nlen = 127u;
		sz += 2u + nlen;
		ubo_cnt++;
	}
	return sz;
}

void *serialize_shader(void *out, size_t *sz, shader *s, GLboolean save_bindings) {
	uint32_t matrix_uniforms_num;
	*sz = serialized_shader_size(s, save_bindings, &matrix_uniforms_num);
	void *_out = out;
	if (!_out) {
		_out = vglMalloc(*sz);
	}
	uint8_t *buf = (uint8_t *)_out;
	vgl_fast_memcpy(buf, &matrix_uniforms_num, sizeof(uint32_t));
	buf += sizeof(uint32_t);
	matrix_uniform *m = s->mat;
	while (m) {
		uint32_t idx = sceGxmProgramParameterGetIndex(s->prog, m->ptr);
		vgl_fast_memcpy(buf, &idx, sizeof(uint32_t));
		buf += sizeof(uint32_t);
		m = (matrix_uniform *)m->chain;
	}
	if (save_bindings) {
		vgl_fast_memcpy(buf, &s->semantics, sizeof(binds_map));
		buf += sizeof(binds_map);
	}
#ifdef HAVE_GLSL_TEXTURE_SIZE
	*buf = s->sized_samplers_num;
	buf++;
	if (s->sized_samplers_num) {
		vgl_fast_memcpy(buf, s->sized_samplers, sizeof(glsl_samplers_info) * s->sized_samplers_num);
		buf += sizeof(glsl_samplers_info) * s->sized_samplers_num;
	}
#endif
	uint8_t ubo_cnt = 0;
	for (block_uniform *b = s->unif_blk; b && ubo_cnt < 16u; b = (block_uniform *)b->chain)
		ubo_cnt++;
	*buf++ = ubo_cnt;
	uint8_t ubo_i = 0;
	for (block_uniform *b = s->unif_blk; b && ubo_i < ubo_cnt; b = (block_uniform *)b->chain, ubo_i++) {
		size_t nlen = strlen(b->name);
		if (nlen > 127u) nlen = 127u;
		*buf++ = b->idx;
		*buf++ = (uint8_t)nlen;
		if (nlen) {
			vgl_fast_memcpy(buf, b->name, nlen);
			buf += nlen;
		}
	}
	vgl_fast_memcpy(buf, s->prog, s->size);
	return _out;
}

void unserialize_shader(void *in, size_t sz, shader *s, GLboolean load_bindings) {
	uint8_t *buf = (uint8_t *)in;
	uint32_t matrix_uniforms_num;
	vgl_fast_memcpy(&matrix_uniforms_num, buf, sizeof(uint32_t));
	buf += sizeof(uint32_t) * (matrix_uniforms_num + 1);
	if (load_bindings) {
		vgl_fast_memcpy(&s->semantics, buf, sizeof(binds_map));
		buf += sizeof(binds_map);
	}
#ifdef HAVE_GLSL_TEXTURE_SIZE
	s->sized_samplers_num = *buf;
	buf++;
	if (s->sized_samplers_num) {
		vgl_fast_memcpy(s->sized_samplers, buf, sizeof(glsl_samplers_info) * s->sized_samplers_num);
		buf += sizeof(glsl_samplers_info) * s->sized_samplers_num;
	}
#endif
	uint8_t ubo_cnt = *buf++;
	for (uint8_t i = 0; i < ubo_cnt; i++) {
		uint8_t u_idx = *buf++;
		uint8_t nlen = *buf++;
		block_uniform *b = (block_uniform *)vglMalloc(sizeof(block_uniform));
		if (b) {
			b->idx = u_idx;
			if (nlen > sizeof(b->name) - 1u) nlen = sizeof(b->name) - 1u;
			if (nlen)
				vgl_fast_memcpy(b->name, buf, nlen);
			b->name[nlen] = 0;
			b->chain = s->unif_blk;
			s->unif_blk = b;
		}
		buf += nlen;
	}
	s->size = sz - ((uintptr_t)buf - (uintptr_t)in);
#ifdef HAVE_BIOSHOCK_RENDERER
	const void *fast_gxp = NULL;
	uint32_t fast_sz = 0;
	const void *fast_p1 = NULL;
	uint32_t fast_p1_sz = 0;
	if (s->type == GL_FRAGMENT_SHADER && ml_bioshock_fast_fragment_gxp &&
	    ml_bioshock_fast_fragment_gxp(buf, s->size, &fast_gxp, &fast_sz, &fast_p1, &fast_p1_sz)) {
		s->size = fast_sz;
		s->prog = (SceGxmProgram *)vglMalloc(s->size);
		vgl_fast_memcpy((SceGxmProgram *)s->prog, fast_gxp, s->size);
	} else
#endif
	{
		s->prog = (SceGxmProgram *)vglMalloc(s->size);
		vgl_fast_memcpy((SceGxmProgram *)s->prog, buf, s->size);
	}
	sceGxmShaderPatcherRegisterProgram(gxm_shader_patcher, s->prog, &s->id);
#if defined(HAVE_BIOSHOCK_RENDERER) && defined(HAVE_POW1_VARIANT)
	if (fast_p1 && fast_p1_sz) {
		SceGxmProgram *p1 = (SceGxmProgram *)vglMalloc(fast_p1_sz);
		if (p1) {
			vgl_fast_memcpy(p1, fast_p1, fast_p1_sz);
			pow1_variant_register(s, p1);
		}
	}
#endif
	s->unif_buf_size = sceGxmProgramGetDefaultUniformBufferSize(s->prog);
	if (matrix_uniforms_num) {
		uint32_t *_m = (uint32_t *)in + 1;
		uint32_t *ptr = vglProgramGetParameterBase(s->prog);
		for (int i = 0; i < matrix_uniforms_num; i++) {
			matrix_uniform *m = vglMalloc(sizeof(matrix_uniform));
			m->chain = s->mat;
			m->ptr = (SceGxmProgramParameter *)(ptr + _m[i] * 4);
			s->mat = m;
		}
	}
	vgl_free(s->source);
	s->source = NULL;
}

#ifdef HAVE_SHADER_CACHE
static GLboolean validate_and_unserialize_shader(void *buffer, size_t size, shader *s, GLboolean load_bindings) {
	if (!buffer || size < sizeof(uint32_t))
		return GL_FALSE;
	uint32_t matrix_count;
	vgl_fast_memcpy(&matrix_count, buffer, sizeof(matrix_count));
	size_t offset = sizeof(matrix_count);
	if (matrix_count > (size - offset) / sizeof(uint32_t))
		return GL_FALSE;
	offset += (size_t)matrix_count * sizeof(uint32_t);
	if (load_bindings) {
		if (sizeof(binds_map) > size - offset)
			return GL_FALSE;
		offset += sizeof(binds_map);
	}
#ifdef HAVE_GLSL_TEXTURE_SIZE
	if (offset == size)
		return GL_FALSE;
	uint8_t sampler_count = ((uint8_t *)buffer)[offset++];
	if (sampler_count > sizeof(s->sized_samplers) / sizeof(s->sized_samplers[0]) ||
			sampler_count > (size - offset) / sizeof(glsl_samplers_info))
		return GL_FALSE;
	offset += (size_t)sampler_count * sizeof(glsl_samplers_info);
#endif
	if (offset >= size)
		return GL_FALSE;
	uint8_t ubo_count = ((uint8_t *)buffer)[offset++];
	if (ubo_count > 16u)
		return GL_FALSE;
	for (uint8_t i = 0; i < ubo_count; i++) {
		if (offset + 2u > size)
			return GL_FALSE;
		uint8_t nlen = ((uint8_t *)buffer)[offset + 1u];
		offset += 2u;
		if (nlen >= 128u || offset + nlen > size)
			return GL_FALSE;
		offset += nlen;
	}
	if (offset + 4u > size)
		return GL_FALSE;
	uint32_t gxp_magic = 0;
	vgl_fast_memcpy(&gxp_magic, (uint8_t *)buffer + offset, sizeof(uint32_t));
	if (gxp_magic != 0x00505847u)
		return GL_FALSE;
	for (uint32_t i = 0; i < matrix_count; ++i) {
		uint32_t index;
		vgl_fast_memcpy(&index, (uint8_t *)buffer + sizeof(uint32_t) * (i + 1), sizeof(index));
		if (index >= (size - offset) / (4 * sizeof(uint32_t)))
			return GL_FALSE;
	}
	unserialize_shader(buffer, size, s, load_bindings);
	return GL_TRUE;
}

static GLboolean load_shader_cache(SceUID file, shader *s, GLboolean load_bindings) {
	GLboolean loaded = GL_FALSE;
	void *buffer = NULL;
	SceOff file_size = sceIoLseek(file, 0, SCE_SEEK_END);
	if (file_size < (SceOff)sizeof(uint32_t) || file_size > INT32_MAX)
		goto done;
	if (sceIoLseek(file, 0, SCE_SEEK_SET) != 0)
		goto done;
	size_t size = (size_t)file_size;
	buffer = vglMalloc(size);
	if (!buffer || sceIoRead(file, buffer, size) != (int)size)
		goto done;
	loaded = validate_and_unserialize_shader(buffer, size, s, load_bindings);
done:
	sceIoClose(file);
	if (buffer)
		vgl_free(buffer);
	return loaded;
}
#endif

#ifdef HAVE_ASYNC_SHADERS
static void shd_sync_ensure_init(void);
static SceKernelLwMutexWork shd_shark_mutex;
#endif
#ifdef HAVE_SHADER_CACHE
#define vgl_compile_shader(shd, sv) compile_shader(shd, sv, fname, fname_len)
static inline __attribute__((always_inline)) void compile_shader(shader *s, GLboolean save_bindings, char *cache_fname, int fname_len) {
#else
#define vgl_compile_shader(shd, sv) compile_shader(shd, sv)
static inline __attribute__((always_inline)) void compile_shader(shader *s, GLboolean save_bindings) {
#endif
#ifdef HAVE_ASYNC_SHADERS
	shd_sync_ensure_init();
	sceKernelLockLwMutex(&shd_shark_mutex, 1, NULL);
#endif
	// Compiling shader source
	s->prog = shark_compile_shader_extended((const char *)s->source, &s->size, s->type == GL_FRAGMENT_SHADER ? SHARK_FRAGMENT_SHADER : SHARK_VERTEX_SHADER, compiler_opts, compiler_fastmath, compiler_fastprecision, compiler_fastint);
	if (s->prog) {
		vgl_free(s->source);
		s->source = NULL;
		SceGxmProgram *res = (SceGxmProgram *)vglMalloc(s->size);
		vgl_fast_memcpy((void *)res, (void *)s->prog, s->size);
		int r = sceGxmShaderPatcherRegisterProgram(gxm_shader_patcher, res, &s->id);
#ifdef LOG_ERRORS
		if (r) {
			vgl_log("%s:%d %s: Program failed to register on sceGxm (%s).\n", __FILE__, __LINE__, __func__, get_gxm_error_literal(r));
		}
#endif
		s->unif_buf_size = sceGxmProgramGetDefaultUniformBufferSize(res);
		s->prog = res;
		SceShaccCgCompileOutput *cout = (SceShaccCgCompileOutput *)shark_get_internal_compile_output();
		SceShaccCgParameter param = sceShaccCgGetFirstParameter(cout);
		while (param) {
			if (sceShaccCgGetParameterClass(param) == SCE_SHACCCG_PARAMETERCLASS_MATRIX) {
				// Reflection includes matrices removed by dead-code elimination.
				// A missing compiled parameter must not become a cache index.
				const SceGxmProgramParameter *compiled = sceGxmProgramFindParameterByName(s->prog, sceShaccCgGetParameterName(param));
				if (compiled) {
					matrix_uniform *m = (matrix_uniform *)vglMalloc(sizeof(matrix_uniform));
					m->ptr = compiled;
					m->chain = s->mat;
					s->mat = m;
				}
			} else if (sceShaccCgGetParameterClass(param) == SCE_SHACCCG_PARAMETERCLASS_UNIFORMBLOCK) {
				block_uniform *b = (block_uniform *)vglMalloc(sizeof(block_uniform));
				b->idx = sceShaccCgGetParameterBufferIndex(param);
				strcpy(b->name, sceShaccCgGetParameterName(param));
				b->chain = s->unif_blk;
				s->unif_blk = b;
			}
			param = sceShaccCgGetNextParameter(param);
		}
	}
#ifdef HAVE_SHARK_LOG
	if (s->log)
		vgl_free(s->log);
	s->log = shark_log;
	shark_log = NULL;
#endif
	shark_clear_output();
#ifdef HAVE_ASYNC_SHADERS
	sceKernelUnlockLwMutex(&shd_shark_mutex, 1);
#endif
#ifdef HAVE_SHADER_CACHE
	if (!s->prog)
		return;
#ifdef HAVE_SHADER_PACK
	if (s->stage_hash) {
		size_t sz;
		void *buf = serialize_shader(NULL, &sz, s, save_bindings);
		if (buf) {
			shd_pack_append_with_alias(vgl_shader_cache_path, s->stage_hash, s->raw_hash, buf, (uint32_t)sz);
			vgl_free(buf);
		}
		return;
	}
#endif
	cache_fname[fname_len - 21] = 0;
	sceIoMkdir(cache_fname, 0777);
	cache_fname[fname_len - 21] = '/';
	SceUID f = sceIoOpen(cache_fname, SCE_O_CREAT | SCE_O_WRONLY | SCE_O_TRUNC, 0777);
	size_t sz;
	void *buf = serialize_shader(NULL, &sz, s, save_bindings);
	sceIoWrite(f, buf, sz);
	sceIoClose(f);
	vgl_free(buf);
#endif
}

void reset_custom_shaders(void) {
	if (!ensure_custom_shader_storage())
		return;

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	sceClibMemset(&vertex_layout_cache, 0, sizeof(vertex_layout_cache));
	sceClibMemset(&vertex_layout_cache_id, 0, sizeof(vertex_layout_cache_id));
#endif

	// Init custom shaders
	sceClibMemset(shaders, 0, sizeof(uint32_t) * MAX_CUSTOM_SHADERS);

	// Init custom programs
	for (int i = 0; i < MAX_CUSTOM_PROGRAMS; i++) {
		progs[i].status = PROG_INVALID;
#ifdef HAVE_BIOSHOCK_RENDERER
		progs[i].validation = PROG_NOT_VALIDATED;
#endif
	}
}

void _glMultiDrawArrays_CustomShadersIMPL(SceGxmPrimitiveType gxm_p, uint16_t *idx_ptr, const GLint *first, const GLsizei *count, GLint lowest, GLsizei highest, GLsizei drawcount) {
#ifdef HAVE_PROFILING
	uint32_t draw_start = sceKernelGetProcessTimeLow();
#endif
	program *p = &progs[cur_program - 1];
#ifdef HAVE_ASYNC_SHADERS
	if (!shd_async_prepare_draw(p))
		return;
#endif
	if (!program_ready_for_draw(p))
		return;

	// Check if a blend info rebuild is required and upload fragment program
	setup_frag_program_checked(return);

	// Uploading fragment textures on relative texture units
	for (int i = 0; i < p->max_frag_texunit_idx; i++) {
#ifndef SAMPLERS_SPEEDHACK
		if (p->frag_texunits[i]) {
#endif
			texture_unit *tex_unit = &texture_units[(int)p->frag_texunits[i]->sampler_index];
			uint8_t tex_type = p->frag_texunits[i]->type == UNIFORM_CUBE_SAMPLER ? 2 : tex2d_override;
			texture *tex = &texture_slots[tex_unit->tex_id[tex_type]];
#ifdef HAVE_TEX_CACHE
			restore_tex_cache(tex);
#endif
#ifndef TEXTURES_SPEEDHACK
			vgl_mark_tex_used(tex);
#endif
			sampler *smp = samplers[(int)p->frag_texunits[i]->sampler_index];
			if (smp) {
				vglSetTexMinFilter(&tex->gxm_tex, smp->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, smp->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, smp->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, smp->u_mode);
				vglSetTexVMode(&tex->gxm_tex, smp->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, smp->use_mips ? tex->mip_count : 0);
				vglSetTexLodBias(&tex->gxm_tex, smp->lod_bias);
				tex->overridden = GL_TRUE;
			} else if (tex->overridden) {
				vglSetTexMinFilter(&tex->gxm_tex, tex->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, tex->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, tex->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, tex->u_mode);
				vglSetTexVMode(&tex->gxm_tex, tex->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, tex->use_mips ? tex->mip_count : 0);
				vglSetTexLodBias(&tex->gxm_tex, tex->lod_bias);
				tex->overridden = GL_FALSE;
			}
			vgl_set_frag_tex_cached(i, tex);
#ifdef HAVE_GLSL_TEXTURE_SIZE
			glsl_samplers_info *info = p->frag_texunits[i]->sampler;
			if (info) {
				uint32_t sizes[2];
				vglGetTexSizes(&tex->gxm_tex, &sizes[0], &sizes[1]);
				float fsizes[2] = {sizes[0], sizes[1]};
				vglSetUniformData(p->frag_texunits[i]->fptr, SCE_GXM_PARAMETER_TYPE_F32, 0, 1, 2, fsizes, SCE_GXM_PARAMETER_TYPE_F32);
				dirty_shader_frag_unifs = GL_TRUE;
			}
#endif
#ifndef SAMPLERS_SPEEDHACK
		}
#endif
	}

	// Uploading vertex textures on relative texture units
	for (int i = 0; i < p->max_vert_texunit_idx; i++) {
#ifndef SAMPLERS_SPEEDHACK
		if (p->vert_texunits[i]) {
#endif
			texture_unit *tex_unit = &texture_units[(int)p->vert_texunits[i]->sampler_index];
			uint8_t tex_type = p->vert_texunits[i]->type == UNIFORM_CUBE_SAMPLER ? 2 : tex2d_override;
			texture *tex = &texture_slots[tex_unit->tex_id[tex_type]];
#ifdef HAVE_TEX_CACHE
			if (tex->async_state || tex->last_frame == OBJ_CACHED)
				vgl_tex_cache_restore(tex);
#endif
#ifndef TEXTURES_SPEEDHACK
			vgl_mark_tex_used(tex);
#endif
			sampler *smp = samplers[(int)p->vert_texunits[i]->sampler_index];
			if (smp) {
				vglSetTexMinFilter(&tex->gxm_tex, smp->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, smp->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, smp->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, smp->u_mode);
				vglSetTexVMode(&tex->gxm_tex, smp->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, smp->use_mips ? tex->mip_count : 0);
				tex->overridden = GL_TRUE;
			} else if (tex->overridden) {
				vglSetTexMinFilter(&tex->gxm_tex, tex->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, tex->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, tex->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, tex->u_mode);
				vglSetTexVMode(&tex->gxm_tex, tex->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, tex->use_mips ? tex->mip_count : 0);
				tex->overridden = GL_FALSE;
			}
			vgl_set_vert_tex_cached(i, tex);
#ifndef SAMPLERS_SPEEDHACK
		}
#endif
	}

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	vertex_layout_cache_entry *layout_entry = vertex_layout_lookup(p, VERTEX_LAYOUT_MULTI_DRAW, 0);
	if (layout_entry) {
		if (!layout_entry->vprog)
			return;
#ifdef HAVE_PROFILING
		vgl_vcache_stats.layout_hits++;
#endif
		void *ptrs[VERTEX_ATTRIBS_NUM];
		SceGxmVertexStream *streams = layout_entry->stream;
		if (!vertex_layout_setup_ptrs(p, layout_entry->is_packed, lowest, highest - lowest, highest, ptrs))
			return;
		p->vprog = layout_entry->vprog;
		vgl_set_vert_prog(p->vprog);
		upload_uniforms();
		if (__builtin_expect(p->pos_mat_bad, 0))
			return;
		for (int j = 0; j < drawcount; j++) {
			for (int i = 0; i < p->attr_num; i++) {
				uint8_t attr_idx = p->attr_map[i];
				if (cur_vao->vertex_attrib_state & (1 << attr_idx)) {
					if (layout_entry->is_packed) {
						vgl_set_vert_stream(i, ptrs[0] + (first[j] - lowest) * streams[0].stride);
					} else {
						vgl_set_vert_stream(i, ptrs[i] + (first[j] - lowest) * streams[i].stride);
					}
				}
			}
			VGL_FPS_LOG_CUSTOM_DRAW(p, count[j]);
			sceGxmDraw(gxm_context, gxm_p, SCE_GXM_INDEX_FORMAT_U16, idx_ptr, count[j]);
		}
#ifdef HAVE_PROFILING
		shaders_draw_profiler_cnt += sceKernelGetProcessTimeLow() - draw_start;
		shaders_draw_cnt++;
#endif
		return;
	}
#ifdef HAVE_PROFILING
	vgl_vcache_stats.layout_misses++;
#endif
#endif

	// Aligning attributes
	SceGxmVertexAttribute *attributes;
	SceGxmVertexStream *streams;
	align_attributes(attributes, streams);

	void *ptrs[VERTEX_ATTRIBS_NUM];
	vbo *target_vbo = (vbo *)cur_vao->vertex_attrib_vbo[p->attr_map[0]];
#ifdef STRICT_DRAW_COMPLIANCE
	GLboolean is_packed[VERTEX_ATTRIBS_NUM];
	vgl_memset(is_packed, GL_TRUE, p->attr_num * sizeof(GLboolean));
#else
	GLboolean is_packed = p->attr_num > 1;
	if (is_packed) {
#endif
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			vbo *attr_vbo = (vbo *)cur_vao->vertex_attrib_vbo[attr_idx];
			if (attr_vbo) {
#ifdef STRICT_DRAW_COMPLIANCE
				vgl_memset(is_packed, 0, p->attr_num * sizeof(GLboolean));
				break;
#else
				if (attr_vbo != target_vbo ||
                    cur_vao->vertex_attrib_offsets[attr_idx] < cur_vao->vertex_attrib_offsets[p->attr_map[0]] ||
                    cur_vao->vertex_attrib_offsets[attr_idx] - cur_vao->vertex_attrib_offsets[p->attr_map[0]] > UINT16_MAX) {
					is_packed = GL_FALSE;
					break;
				}
#endif
#ifdef STRICT_DRAW_COMPLIANCE
			} else {
				if (!(cur_vao->vertex_attrib_offsets[p->attr_map[0]] + streams[0].stride > cur_vao->vertex_attrib_offsets[attr_idx] && cur_vao->vertex_attrib_offsets[attr_idx] >= cur_vao->vertex_attrib_offsets[p->attr_map[0]])) {
					is_packed[attr_idx] = GL_FALSE;
				}
#endif
			}
		}
#ifndef STRICT_DRAW_COMPLIANCE
		if (is_packed && (!(cur_vao->vertex_attrib_offsets[p->attr_map[0]] + streams[0].stride > cur_vao->vertex_attrib_offsets[p->attr_map[1]] && cur_vao->vertex_attrib_offsets[p->attr_map[1]] > cur_vao->vertex_attrib_offsets[p->attr_map[0]])))
			is_packed = GL_FALSE;
	}
#endif
#ifdef STRICT_DRAW_COMPLIANCE
	// Gathering real attribute data pointers
	if (is_packed[0]) {
		ptrs[0] = gpu_alloc_mapped_temp(highest * streams[0].stride);
		if (!ptrs[0])
			return;
		vgl_draw_copy(ptrs[0], (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]] + lowest * streams[0].stride, highest * streams[0].stride);
	}
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		attributes[i].regIndex = p->attr[attr_idx].regIndex;
		if (is_packed[i]) {
			handle_packed_attrib();
		} else {
			handle_unpacked_attrib_ret(lowest, highest, return);
		}
	}
#else
	// Gathering real attribute data pointers
	if (is_packed) {
		if (target_vbo) {
			if (!target_vbo->ptr)
				return;
			ptrs[0] = (uint8_t *)target_vbo->ptr + cur_vao->vertex_attrib_offsets[p->attr_map[0]] + lowest * streams[0].stride;
			target_vbo->last_frame = vgl_framecount;
			for (int i = 0; i < p->attr_num; i++) {
				uint8_t attr_idx = p->attr_map[i];
				attributes[i].regIndex = p->attr[attr_idx].regIndex;
				handle_packed_vbo_attrib();
			}
		} else {
			ptrs[0] = gpu_alloc_mapped_temp((highest - lowest) * streams[0].stride);
			if (!ptrs[0])
				return;
			vgl_draw_copy(ptrs[0], (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]] + lowest * streams[0].stride, (highest - lowest) * streams[0].stride);		
			for (int i = 0; i < p->attr_num; i++) {
				uint8_t attr_idx = p->attr_map[i];
				attributes[i].regIndex = p->attr[attr_idx].regIndex;
				handle_packed_attrib();
			}
		}
	} else {
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			attributes[i].regIndex = p->attr[attr_idx].regIndex;
			handle_unpacked_attrib_ret(lowest, highest, return);
		}
	}
#endif

#ifndef INDICES_SPEEDHACK
	for (int i = 0; i < p->attr_num; i++) {
		streams[i].indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT;
	}
#endif

	// Uploading new vertex program
	SceGxmVertexProgram *new_vprog = NULL;
	if (!patch_vertex_program(p->vshader->id, attributes, p->attr_num, streams, p->attr_num, &new_vprog))
		return;
	p->vprog = new_vprog;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	vertex_layout_cache_insert(p, VERTEX_LAYOUT_MULTI_DRAW, 0, is_packed, GL_FALSE, attributes, streams);
#endif
	vgl_set_vert_prog(p->vprog);

	// Uploading both fragment and vertex uniforms data
	upload_uniforms();
	if (__builtin_expect(p->pos_mat_bad, 0))
		return;
	
	for (int j = 0; j < drawcount; j++) {
		// Uploading vertex streams
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			GLboolean is_active = (cur_vao->vertex_attrib_state & (1 << attr_idx)) ? GL_TRUE : GL_FALSE;
			if (is_active) {
#ifdef STRICT_DRAW_COMPLIANCE
				if (is_packed[i])
					vgl_set_vert_stream(i, ptrs[0] + (first[j] - lowest) * streams[0].stride);
				else
					vgl_set_vert_stream(i, ptrs[i] + (first[j] - lowest) * streams[i].stride);
#else
				if (is_packed)
					vgl_set_vert_stream(i, ptrs[0] + (first[j] - lowest) * streams[0].stride);
				else
					vgl_set_vert_stream(i, ptrs[i] + (first[j] - lowest) * streams[i].stride);
#endif
			}
		}
		
		VGL_FPS_LOG_CUSTOM_DRAW(p, count[j]);
		sceGxmDraw(gxm_context, gxm_p, SCE_GXM_INDEX_FORMAT_U16, idx_ptr, count[j]);
	}
#ifdef HAVE_PROFILING
	shaders_draw_profiler_cnt += sceKernelGetProcessTimeLow() - draw_start;
	shaders_draw_cnt++;
#endif
}

GLboolean _glDrawArrays_CustomShadersIMPL(GLint first, GLsizei count, GLboolean instanced) {
#ifdef HAVE_PROFILING
	uint32_t draw_start = sceKernelGetProcessTimeLow();
#endif
	program *p = &progs[cur_program - 1];
#ifdef HAVE_ASYNC_SHADERS
	if (!shd_async_prepare_draw(p))
		return GL_FALSE;
#endif
	if (!program_ready_for_draw(p))
		return GL_FALSE;

	// Check if a blend info rebuild is required and upload fragment program
	setup_frag_program_checked(return GL_FALSE);

	// Uploading fragment textures on relative texture units
	for (int i = 0; i < p->max_frag_texunit_idx; i++) {
#ifndef SAMPLERS_SPEEDHACK
		if (p->frag_texunits[i]) {
#endif
			texture_unit *tex_unit = &texture_units[(int)p->frag_texunits[i]->sampler_index];
			uint8_t tex_type = p->frag_texunits[i]->type == UNIFORM_CUBE_SAMPLER ? 2 : tex2d_override;
			texture *tex = &texture_slots[tex_unit->tex_id[tex_type]];
#ifdef HAVE_TEX_CACHE
			restore_tex_cache(tex);
#endif
#ifndef TEXTURES_SPEEDHACK
			vgl_mark_tex_used(tex);
#endif
			sampler *smp = samplers[(int)p->frag_texunits[i]->sampler_index];
			if (smp) {
				vglSetTexMinFilter(&tex->gxm_tex, smp->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, smp->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, smp->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, smp->u_mode);
				vglSetTexVMode(&tex->gxm_tex, smp->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, smp->use_mips ? tex->mip_count : 0);
				vglSetTexLodBias(&tex->gxm_tex, smp->lod_bias);
				tex->overridden = GL_TRUE;
			} else if (tex->overridden) {
				vglSetTexMinFilter(&tex->gxm_tex, tex->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, tex->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, tex->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, tex->u_mode);
				vglSetTexVMode(&tex->gxm_tex, tex->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, tex->use_mips ? tex->mip_count : 0);
				vglSetTexLodBias(&tex->gxm_tex, tex->lod_bias);
				tex->overridden = GL_FALSE;
			}
			vgl_set_frag_tex_cached(i, tex);
#ifdef HAVE_GLSL_TEXTURE_SIZE
			glsl_samplers_info *info = p->frag_texunits[i]->sampler;
			if (info) {
				uint32_t sizes[2];
				vglGetTexSizes(&tex->gxm_tex, &sizes[0], &sizes[1]);
				float fsizes[2] = {sizes[0], sizes[1]};
				vglSetUniformData(p->frag_texunits[i]->fptr, SCE_GXM_PARAMETER_TYPE_F32, 0, 1, 2, fsizes, SCE_GXM_PARAMETER_TYPE_F32);
				dirty_shader_frag_unifs = GL_TRUE;
			}
#endif
#ifndef SAMPLERS_SPEEDHACK
		}
#endif
	}

	// Uploading vertex textures on relative texture units
	for (int i = 0; i < p->max_vert_texunit_idx; i++) {
#ifndef SAMPLERS_SPEEDHACK
		if (p->vert_texunits[i]) {
#endif
			texture_unit *tex_unit = &texture_units[(int)p->vert_texunits[i]->sampler_index];
			uint8_t tex_type = p->vert_texunits[i]->type == UNIFORM_CUBE_SAMPLER ? 2 : tex2d_override;
			texture *tex = &texture_slots[tex_unit->tex_id[tex_type]];
#ifdef HAVE_TEX_CACHE
			if (tex->async_state || tex->last_frame == OBJ_CACHED)
				vgl_tex_cache_restore(tex);
#endif
#ifndef TEXTURES_SPEEDHACK
			vgl_mark_tex_used(tex);
#endif
			sampler *smp = samplers[(int)p->vert_texunits[i]->sampler_index];
			if (smp) {
				vglSetTexMinFilter(&tex->gxm_tex, smp->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, smp->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, smp->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, smp->u_mode);
				vglSetTexVMode(&tex->gxm_tex, smp->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, smp->use_mips ? tex->mip_count : 0);
				tex->overridden = GL_TRUE;
			} else if (tex->overridden) {
				vglSetTexMinFilter(&tex->gxm_tex, tex->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, tex->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, tex->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, tex->u_mode);
				vglSetTexVMode(&tex->gxm_tex, tex->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, tex->use_mips ? tex->mip_count : 0);
				tex->overridden = GL_FALSE;
			}
			vgl_set_vert_tex_cached(i, tex);
#ifndef SAMPLERS_SPEEDHACK
		}
#endif
	}

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	uint8_t layout_variant = instanced ? 1 : 0;
	vertex_layout_cache_entry *layout_entry = vertex_layout_lookup(p, VERTEX_LAYOUT_ARRAYS, layout_variant);
	if (layout_entry) {
		if (!layout_entry->vprog)
			return GL_FALSE;
#ifdef HAVE_PROFILING
		vgl_vcache_stats.layout_hits++;
#endif
		void *ptrs[VERTEX_ATTRIBS_NUM];
		if (!vertex_layout_setup_ptrs(p, layout_entry->is_packed, first, count, count, ptrs))
			return GL_FALSE;
		p->vprog = layout_entry->vprog;
		vgl_set_vert_prog(p->vprog);
		upload_uniforms();
		if (__builtin_expect(p->pos_mat_bad, 0))
			return GL_FALSE;
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			if (cur_vao->vertex_attrib_state & (1 << attr_idx)) {
				if (layout_entry->is_packed)
					vgl_set_vert_stream(i, ptrs[0]);
				else
					vgl_set_vert_stream(i, ptrs[i]);
			} else {
				vgl_set_vert_stream(i, cur_vao->vertex_attrib_value[attr_idx]);
			}
		}
#ifdef HAVE_PROFILING
		shaders_draw_profiler_cnt += sceKernelGetProcessTimeLow() - draw_start;
		shaders_draw_cnt++;
#endif
		VGL_FPS_LOG_CUSTOM_DRAW(p, count);
		return GL_TRUE;
	}
#ifdef HAVE_PROFILING
	vgl_vcache_stats.layout_misses++;
#endif
#endif

	// Aligning attributes
	SceGxmVertexAttribute *attributes;
	SceGxmVertexStream *streams;
	align_attributes(attributes, streams);

	void *ptrs[VERTEX_ATTRIBS_NUM];
#ifndef DRAW_SPEEDHACK
	vbo *target_vbo = (vbo *)cur_vao->vertex_attrib_vbo[p->attr_map[0]];
#ifdef STRICT_DRAW_COMPLIANCE
	GLboolean is_packed[VERTEX_ATTRIBS_NUM];
	vgl_memset(is_packed, GL_TRUE, p->attr_num * sizeof(GLboolean));
#else
	GLboolean is_packed = p->attr_num > 1;
	if (is_packed) {
#endif
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			vbo *attr_vbo = (vbo *)cur_vao->vertex_attrib_vbo[attr_idx];
			if (attr_vbo) {
#ifdef STRICT_DRAW_COMPLIANCE
				vgl_memset(is_packed, 0, p->attr_num * sizeof(GLboolean));
				break;
#else
				if (attr_vbo != target_vbo ||
                    cur_vao->vertex_attrib_offsets[attr_idx] < cur_vao->vertex_attrib_offsets[p->attr_map[0]] ||
                    cur_vao->vertex_attrib_offsets[attr_idx] - cur_vao->vertex_attrib_offsets[p->attr_map[0]] > UINT16_MAX) {
					is_packed = GL_FALSE;
					break;
				}
#endif
#ifdef STRICT_DRAW_COMPLIANCE
			} else {
				if (!(cur_vao->vertex_attrib_offsets[p->attr_map[0]] + streams[0].stride > cur_vao->vertex_attrib_offsets[attr_idx] && cur_vao->vertex_attrib_offsets[attr_idx] >= cur_vao->vertex_attrib_offsets[p->attr_map[0]])) {
					is_packed[attr_idx] = GL_FALSE;
				}
#endif
			}
		}
#ifndef STRICT_DRAW_COMPLIANCE
		if (is_packed && (!(cur_vao->vertex_attrib_offsets[p->attr_map[0]] + streams[0].stride > cur_vao->vertex_attrib_offsets[p->attr_map[1]] && cur_vao->vertex_attrib_offsets[p->attr_map[1]] > cur_vao->vertex_attrib_offsets[p->attr_map[0]])))
			is_packed = GL_FALSE;
	}
#endif
#ifdef STRICT_DRAW_COMPLIANCE
	// Gathering real attribute data pointers
	if (is_packed[0]) {
#ifdef SAFER_DRAW_SPEEDHACK
		if (count * streams[0].stride > SAFE_DRAW_SIZE_THRESHOLD) {
			ptrs[0] = (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]] + first * streams[0].stride;
		} else
#endif
		{
			ptrs[0] = gpu_alloc_mapped_temp(count * streams[0].stride);
			if (!ptrs[0])
				return GL_FALSE;
			vgl_draw_copy(ptrs[0], (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]] + first * streams[0].stride, count * streams[0].stride);
		}
	}
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		attributes[i].regIndex = p->attr[attr_idx].regIndex;
		if (is_packed[i]) {
			handle_packed_attrib();
		} else {
			handle_unpacked_attrib(first, count);
		}
	}
#else
	// Gathering real attribute data pointers
	if (is_packed) {
		if (target_vbo) {
			if (!target_vbo->ptr)
				return GL_FALSE;
			ptrs[0] = (uint8_t *)target_vbo->ptr + cur_vao->vertex_attrib_offsets[p->attr_map[0]] + first * streams[0].stride;
			target_vbo->last_frame = vgl_framecount;
			for (int i = 0; i < p->attr_num; i++) {
				uint8_t attr_idx = p->attr_map[i];
				attributes[i].regIndex = p->attr[attr_idx].regIndex;
				handle_packed_vbo_attrib();
			}
		} else {
#ifdef SAFER_DRAW_SPEEDHACK
			if (count * streams[0].stride > SAFE_DRAW_SIZE_THRESHOLD) {
				ptrs[0] = (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]] + first * streams[0].stride;
			} else
#endif
			{
				ptrs[0] = gpu_alloc_mapped_temp(count * streams[0].stride);
				if (!ptrs[0])
					return GL_FALSE;
				vgl_draw_copy(ptrs[0], (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]] + first * streams[0].stride, count * streams[0].stride);
			}
			for (int i = 0; i < p->attr_num; i++) {
				uint8_t attr_idx = p->attr_map[i];
				attributes[i].regIndex = p->attr[attr_idx].regIndex;
				handle_packed_attrib();
			}
		}
#ifdef HAVE_CLIENT_ARRAY_GROUPS
	} else if (gather_interleaved_client_attribs(p, attributes, streams, ptrs, first, count, 0)) {
		is_packed = GL_TRUE;
#endif
	} else {
#ifdef HAVE_CLIENT_ARRAY_GROUPS
		if (!handle_unpacked_attribs_grouped(p, attributes, streams, ptrs, first, count, 0))
			return GL_FALSE;
#else
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			attributes[i].regIndex = p->attr[attr_idx].regIndex;
			handle_unpacked_attrib(first, count);
		}
#endif
	}
#endif
#else // DRAW_SPEEDHACK
	handle_speedhack_attrib();
#endif

#ifndef INDICES_SPEEDHACK
	if (instanced) { // Instanced draw
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			streams[i].indexSource = (cur_vao->vertex_attrib_divisor & (1 << attr_idx)) ? SCE_GXM_INDEX_SOURCE_INSTANCE_16BIT : SCE_GXM_INDEX_SOURCE_INDEX_16BIT;
		}		
	} else {
		for (int i = 0; i < p->attr_num; i++) {
			streams[i].indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT;
		}
	}
#endif

	// Uploading new vertex program
	SceGxmVertexProgram *new_vprog = NULL;
	if (!patch_vertex_program(p->vshader->id, attributes, p->attr_num, streams, p->attr_num, &new_vprog))
		return GL_FALSE;
	p->vprog = new_vprog;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	vertex_layout_cache_insert(p, VERTEX_LAYOUT_ARRAYS, layout_variant, is_packed, GL_FALSE, attributes, streams);
#endif
	vgl_set_vert_prog(p->vprog);

	// Uploading both fragment and vertex uniforms data
	upload_uniforms();
	if (__builtin_expect(p->pos_mat_bad, 0))
		return GL_FALSE;

	// Uploading vertex streams
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		GLboolean is_active = (cur_vao->vertex_attrib_state & (1 << attr_idx)) ? GL_TRUE : GL_FALSE;
		if (is_active) {
#ifdef DRAW_SPEEDHACK
			vgl_set_vert_stream(i, ptrs[i]);
#else
#ifdef STRICT_DRAW_COMPLIANCE
			vgl_set_vert_stream(i, is_packed[i] ? ptrs[0] : ptrs[i]);
#else
			vgl_set_vert_stream(i, is_packed ? ptrs[0] : ptrs[i]);
#endif
#endif
		} else {
			vgl_set_vert_stream(i, cur_vao->vertex_attrib_value[attr_idx]);
		}
	}
#ifdef HAVE_PROFILING
	shaders_draw_profiler_cnt += sceKernelGetProcessTimeLow() - draw_start;
	shaders_draw_cnt++;
#endif
	VGL_FPS_LOG_CUSTOM_DRAW(p, count);
	return GL_TRUE;
}

GLboolean _glDrawElements_CustomShadersIMPL(uint16_t *idx_buf, GLsizei count, uint32_t top_idx, uint32_t base_idx, SceGxmIndexSource index_type) {
#ifdef HAVE_PROFILING
	uint32_t draw_start = sceKernelGetProcessTimeLow();
#endif
	program *p = &progs[cur_program - 1];
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (__builtin_expect(
		(void *)p == g_fast_elem_cache.prog &&
		cur_vao == g_fast_elem_cache.vao &&
		vgl_framecount == g_fast_elem_cache.framecount &&
		vgl_tex_state_gen == g_fast_elem_cache.tex_gen &&
		tex2d_override == g_fast_elem_cache.tex2d_ovr &&
		p->vertex_layout_version == g_fast_elem_cache.prog_ver &&
		cur_vao->vertex_layout_version == g_fast_elem_cache.vao_ver &&
		base_idx == 0 && top_idx < 0xFFFFu &&
		p->fprog != NULL &&
		p->blend_info.raw == blend_info.raw &&
		p->is_fbo_float == is_fbo_float &&
#ifdef HAVE_ACCURATE_MSAA
		p->msaa_mode == VGL_ACTIVE_MSAA_MODE &&
#endif
		(gxm_state_ftex_valid & g_fast_elem_cache.ftex_mask) == g_fast_elem_cache.ftex_mask &&
		(gxm_state_vstream_valid & g_fast_elem_cache.vstream_mask) == g_fast_elem_cache.vstream_mask, 0)) {
		vertex_layout_cache_entry *fe = (vertex_layout_cache_entry *)g_fast_elem_cache.layout;
		if (gxm_state_vprog == fe->vprog &&
			fe->variant == (uint8_t)(index_type & ~1u)) {
			const uint8_t a0 = p->attr_map[0];
			if ((vbo *)cur_vao->vertex_attrib_vbo[a0] == g_fast_elem_cache.vbo0 &&
				g_fast_elem_cache.vbo0->ptr != NULL &&
				gxm_state_vstream[0] == g_fast_elem_cache.stream_ptr0 &&
				((uint8_t *)g_fast_elem_cache.vbo0->ptr + cur_vao->vertex_attrib_offsets[a0]) == (uint8_t *)g_fast_elem_cache.stream_ptr0 &&
				vertex_layout_packed_matches(p, fe)) {
				g_fast_elem_cache.vbo0->last_frame = vgl_framecount;
				for (uint32_t i = 1; i < p->attr_num; i++) {
					vbo *vb = (vbo *)cur_vao->vertex_attrib_vbo[p->attr_map[i]];
					if (vb) vb->last_frame = vgl_framecount;
				}
				if (cur_vao->index_array_unit)
					((vbo *)cur_vao->index_array_unit)->last_frame = vgl_framecount;
				set_frag_program_variant();
				upload_uniforms();
				if (__builtin_expect(p->pos_mat_bad, 0))
					return GL_FALSE;
#ifdef HAVE_PROFILING
				vgl_vcache_stats.layout_hits++;
				shaders_draw_profiler_cnt += sceKernelGetProcessTimeLow() - draw_start;
				shaders_draw_cnt++;
#endif
				VGL_FPS_LOG_CUSTOM_DRAW(p, count);
				return GL_TRUE;
			}
		}
	}
#endif
#ifdef HAVE_ASYNC_SHADERS
	if (!shd_async_prepare_draw(p))
		return GL_FALSE;
#endif
	if (!program_ready_for_draw(p))
		return GL_FALSE;

	// Check if a blend info rebuild is required and upload fragment program
	setup_frag_program_checked(return GL_FALSE);

	// Uploading fragment textures on relative texture units
	for (int i = 0; i < p->max_frag_texunit_idx; i++) {
#ifndef SAMPLERS_SPEEDHACK
		if (p->frag_texunits[i]) {
#endif
			texture_unit *tex_unit = &texture_units[(int)p->frag_texunits[i]->sampler_index];
			uint8_t tex_type = p->frag_texunits[i]->type == UNIFORM_CUBE_SAMPLER ? 2 : tex2d_override;
			texture *tex = &texture_slots[tex_unit->tex_id[tex_type]];
#ifdef HAVE_TEX_CACHE
			restore_tex_cache(tex);
#endif
#ifndef TEXTURES_SPEEDHACK
			vgl_mark_tex_used(tex);
#endif
			sampler *smp = samplers[(int)p->frag_texunits[i]->sampler_index];
			if (smp) {
				vglSetTexMinFilter(&tex->gxm_tex, smp->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, smp->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, smp->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, smp->u_mode);
				vglSetTexVMode(&tex->gxm_tex, smp->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, smp->use_mips ? tex->mip_count : 0);
				vglSetTexLodBias(&tex->gxm_tex, smp->lod_bias);
				tex->overridden = GL_TRUE;
			} else if (tex->overridden) {
				vglSetTexMinFilter(&tex->gxm_tex, tex->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, tex->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, tex->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, tex->u_mode);
				vglSetTexVMode(&tex->gxm_tex, tex->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, tex->use_mips ? tex->mip_count : 0);
				vglSetTexLodBias(&tex->gxm_tex, tex->lod_bias);
				tex->overridden = GL_FALSE;
			}
			vgl_set_frag_tex_cached(i, tex);
#ifdef HAVE_GLSL_TEXTURE_SIZE
			glsl_samplers_info *info = p->frag_texunits[i]->sampler;
			if (info) {
				uint32_t sizes[2];
				vglGetTexSizes(&tex->gxm_tex, &sizes[0], &sizes[1]);
				float fsizes[2] = {sizes[0], sizes[1]};
				vglSetUniformData(p->frag_texunits[i]->fptr, SCE_GXM_PARAMETER_TYPE_F32, 0, 1, 2, fsizes, SCE_GXM_PARAMETER_TYPE_F32);
				dirty_shader_frag_unifs = GL_TRUE;
			}
#endif
#ifndef SAMPLERS_SPEEDHACK
		}
#endif
	}

	// Uploading vertex textures on relative texture units
	for (int i = 0; i < p->max_vert_texunit_idx; i++) {
#ifndef SAMPLERS_SPEEDHACK
		if (p->vert_texunits[i]) {
#endif
			texture_unit *tex_unit = &texture_units[(int)p->vert_texunits[i]->sampler_index];
			uint8_t tex_type = p->vert_texunits[i]->type == UNIFORM_CUBE_SAMPLER ? 2 : tex2d_override;
			texture *tex = &texture_slots[tex_unit->tex_id[tex_type]];
#ifdef HAVE_TEX_CACHE
			if (tex->async_state || tex->last_frame == OBJ_CACHED)
				vgl_tex_cache_restore(tex);
#endif
#ifndef TEXTURES_SPEEDHACK
			vgl_mark_tex_used(tex);
#endif
			sampler *smp = samplers[(int)p->vert_texunits[i]->sampler_index];
			if (smp) {
				vglSetTexMinFilter(&tex->gxm_tex, smp->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, smp->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, smp->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, smp->u_mode);
				vglSetTexVMode(&tex->gxm_tex, smp->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, smp->use_mips ? tex->mip_count : 0);
				tex->overridden = GL_TRUE;
			} else if (tex->overridden) {
				vglSetTexMinFilter(&tex->gxm_tex, tex->min_filter);
				vglSetTexMipFilter(&tex->gxm_tex, tex->mip_filter);
				vglSetTexMagFilter(&tex->gxm_tex, tex->mag_filter);
				vglSetTexUMode(&tex->gxm_tex, tex->u_mode);
				vglSetTexVMode(&tex->gxm_tex, tex->v_mode);
				vglSetTexMipmapCount(&tex->gxm_tex, tex->use_mips ? tex->mip_count : 0);
				tex->overridden = GL_FALSE;
			}
			vgl_set_vert_tex_cached(i, tex);
#ifndef SAMPLERS_SPEEDHACK
		}
#endif
	}

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	vertex_layout_cache_entry *layout_entry = vertex_layout_lookup_simple(p, VERTEX_LAYOUT_ELEMENTS);
	if (layout_entry) {
		if (!layout_entry->is_full_vbo && !top_idx) {
			if ((index_type & 1) == 0) {
				for (int i = 0; i < count; i++) {
					if (idx_buf[i] > top_idx)
						top_idx = idx_buf[i];
				}
			} else {
				uint32_t *_idx_buf = (uint32_t *)idx_buf;
				for (int i = 0; i < count; i++) {
					if (_idx_buf[i] > top_idx)
						top_idx = _idx_buf[i];
				}
			}
			top_idx += base_idx + 1;
		}
#ifndef INDICES_SPEEDHACK
		if (top_idx && top_idx < 0xFFFF)
			index_type &= ~1;
#endif
		if (layout_entry->variant == (uint8_t)index_type) {
			if (!layout_entry->vprog)
				return GL_FALSE;
#ifdef HAVE_PROFILING
			vgl_vcache_stats.layout_hits++;
#endif
			void *ptrs[VERTEX_ATTRIBS_NUM];
			if (!vertex_layout_setup_ptrs(p, layout_entry->is_packed, 0, top_idx, top_idx, ptrs))
				return GL_FALSE;
			p->vprog = layout_entry->vprog;
			vgl_set_vert_prog(p->vprog);
			upload_uniforms();
			if (__builtin_expect(p->pos_mat_bad, 0))
				return GL_FALSE;
			for (int i = 0; i < p->attr_num; i++) {
				uint8_t attr_idx = p->attr_map[i];
				if (cur_vao->vertex_attrib_state & (1 << attr_idx)) {
					if (layout_entry->is_packed)
						vgl_set_vert_stream(i, ptrs[0]);
					else
						vgl_set_vert_stream(i, ptrs[i]);
				} else {
					vgl_set_vert_stream(i, cur_vao->vertex_attrib_value[attr_idx]);
				}
			}
			if (layout_entry->is_full_vbo && layout_entry->is_packed &&
				p->max_vert_texunit_idx == 0 && base_idx == 0 && p->attr_num > 0) {
				vbo *v0 = (vbo *)cur_vao->vertex_attrib_vbo[p->attr_map[0]];
				if (v0 && v0->ptr) {
					uint32_t fmask = 0;
					GLboolean tex_ok = GL_TRUE;
					for (int i = 0; i < p->max_frag_texunit_idx; i++) {
						if (p->frag_texunits[i]) {
#ifdef HAVE_GLSL_TEXTURE_SIZE
							if (p->frag_texunits[i]->sampler) { tex_ok = GL_FALSE; break; }
#endif
							fmask |= (1u << i);
						}
					}
					if (tex_ok && (gxm_state_ftex_valid & fmask) == fmask) {
						g_fast_elem_cache.prog = p;
						g_fast_elem_cache.vao = cur_vao;
						g_fast_elem_cache.layout = layout_entry;
						g_fast_elem_cache.vbo0 = v0;
						g_fast_elem_cache.stream_ptr0 = ptrs[0];
						g_fast_elem_cache.prog_ver = p->vertex_layout_version;
						g_fast_elem_cache.vao_ver = cur_vao->vertex_layout_version;
						g_fast_elem_cache.tex_gen = vgl_tex_state_gen;
						g_fast_elem_cache.framecount = vgl_framecount;
						g_fast_elem_cache.ftex_mask = fmask;
						g_fast_elem_cache.vstream_mask = (1u << p->attr_num) - 1u;
						g_fast_elem_cache.tex2d_ovr = tex2d_override;
					}
				}
			}
#ifdef HAVE_PROFILING
			shaders_draw_profiler_cnt += sceKernelGetProcessTimeLow() - draw_start;
			shaders_draw_cnt++;
#endif
			VGL_FPS_LOG_CUSTOM_DRAW(p, count);
			return GL_TRUE;
		}
	}
#ifdef HAVE_PROFILING
	vgl_vcache_stats.layout_misses++;
#endif
#endif

	// Aligning attributes
	SceGxmVertexAttribute *attributes;
	SceGxmVertexStream *streams;
	align_attributes(attributes, streams);

	void *ptrs[VERTEX_ATTRIBS_NUM];
#ifndef DRAW_SPEEDHACK
	vbo *target_vbo = (vbo *)cur_vao->vertex_attrib_vbo[p->attr_map[0]];
	GLboolean is_full_vbo = GL_TRUE;
#ifdef STRICT_DRAW_COMPLIANCE
	GLboolean is_packed[VERTEX_ATTRIBS_NUM];
	vgl_memset(is_packed, GL_TRUE, p->attr_num * sizeof(GLboolean));
#else
	GLboolean is_packed = p->attr_num > 1;
	if (is_packed) {
#endif
		/* Inspect every attribute: later streams can be client memory even
		 * after different VBOs have ruled out packed storage. */
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			vbo *attr_vbo = (vbo *)cur_vao->vertex_attrib_vbo[attr_idx];
			if (attr_vbo) {
#ifdef STRICT_DRAW_COMPLIANCE
					vgl_memset(is_packed, 0, p->attr_num * sizeof(GLboolean));
#else
				if (attr_vbo != target_vbo ||
                    cur_vao->vertex_attrib_offsets[attr_idx] < cur_vao->vertex_attrib_offsets[p->attr_map[0]] ||
                    cur_vao->vertex_attrib_offsets[attr_idx] - cur_vao->vertex_attrib_offsets[p->attr_map[0]] > UINT16_MAX) {
					is_packed = GL_FALSE;
				}
#endif
			} else {
#ifdef STRICT_DRAW_COMPLIANCE
				if (!(cur_vao->vertex_attrib_offsets[p->attr_map[0]] + streams[0].stride > cur_vao->vertex_attrib_offsets[attr_idx] && cur_vao->vertex_attrib_offsets[attr_idx] >= cur_vao->vertex_attrib_offsets[p->attr_map[0]])) {
					is_packed[attr_idx] = GL_FALSE;
				}
#endif
				is_full_vbo = GL_FALSE;
			}
		}
#ifndef STRICT_DRAW_COMPLIANCE
		if (is_packed && (!(cur_vao->vertex_attrib_offsets[p->attr_map[0]] + streams[0].stride > cur_vao->vertex_attrib_offsets[p->attr_map[1]] && cur_vao->vertex_attrib_offsets[p->attr_map[1]] > cur_vao->vertex_attrib_offsets[p->attr_map[0]])))
			is_packed = GL_FALSE;
	} else if (!target_vbo)
		is_full_vbo = GL_FALSE;
#endif

	/* First vertex the client streams copy. SHADER_INDEX_RANGE: the lowest
	 * index drawn; the copy starts there and its stream address moves back by
	 * as many vertices, so the GPU reads the same data. */
	uint32_t bottom_idx = 0;
	// Detecting highest index value
	if (!is_full_vbo && !top_idx) {
#ifdef SHADER_INDEX_RANGE
		uint32_t low_idx = 0xFFFFFFFF;
		if ((index_type & 1) == 0) {
			for (int i = 0; i < count; i++) {
				const uint32_t v = idx_buf[i];
				if (v > top_idx)
					top_idx = v;
				if (v < low_idx)
					low_idx = v;
			}
		} else {
			uint32_t *_idx_buf = (uint32_t *)idx_buf;
			for (int i = 0; i < count; i++) {
				const uint32_t v = _idx_buf[i];
				if (v > top_idx)
					top_idx = v;
				if (v < low_idx)
					low_idx = v;
			}
		}
		/* Instanced streams are read by instance, not by vertex index. */
		if (count > 0 && !(index_type & 2))
			bottom_idx = low_idx + base_idx;
#else
		if ((index_type & 1) == 0)
		{
			for (int i = 0; i < count; i++) {
				if (idx_buf[i] > top_idx) {
					top_idx = idx_buf[i];
				}
			}
		}
		else
		{
			uint32_t *_idx_buf = (uint32_t *)idx_buf;
			for (int i = 0; i < count; i++) {
				if (_idx_buf[i] > top_idx) {
					top_idx = _idx_buf[i];
				}
			}
		}
#endif
		top_idx += base_idx + 1;
	}

#ifdef STRICT_DRAW_COMPLIANCE
	// Gathering real attribute data pointers
	if (is_packed[0]) {
#ifdef SAFER_DRAW_SPEEDHACK
		if (top_idx * streams[0].stride > SAFE_DRAW_SIZE_THRESHOLD) {
			ptrs[0] = (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]];
		} else
#endif
		{
			ptrs[0] = gpu_alloc_mapped_temp(top_idx * streams[0].stride);
			if (!ptrs[0])
				return GL_FALSE;
			vgl_draw_copy(ptrs[0], (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]], top_idx * streams[0].stride);
		}
	}
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		attributes[i].regIndex = p->attr[attr_idx].regIndex;
		if (is_packed[i]) {
			handle_packed_attrib();
		} else {
			handle_unpacked_attrib(0, top_idx);
		}
	}
#else
	// Gathering real attribute data pointers
	if (is_packed) {
		if (target_vbo) {
			if (!target_vbo->ptr)
				return GL_FALSE;
			ptrs[0] = (uint8_t *)target_vbo->ptr + cur_vao->vertex_attrib_offsets[p->attr_map[0]];
			target_vbo->last_frame = vgl_framecount;
			for (int i = 0; i < p->attr_num; i++) {
				uint8_t attr_idx = p->attr_map[i];
				attributes[i].regIndex = p->attr[attr_idx].regIndex;
				handle_packed_vbo_attrib();
			}
		} else {
#ifdef SAFER_DRAW_SPEEDHACK
			if (top_idx * streams[0].stride > SAFE_DRAW_SIZE_THRESHOLD) {
				ptrs[0] = (void *)cur_vao->vertex_attrib_offsets[p->attr_map[0]];
			} else
#endif
			{
				const uint32_t stride = streams[0].stride;
				ptrs[0] = gpu_alloc_mapped_temp((top_idx - bottom_idx) * stride);
				if (!ptrs[0])
					return GL_FALSE;
				vgl_draw_copy(ptrs[0], (uint8_t *)cur_vao->vertex_attrib_offsets[p->attr_map[0]] + bottom_idx * stride, (top_idx - bottom_idx) * stride);
				ptrs[0] = (uint8_t *)ptrs[0] - bottom_idx * stride;
			}
			for (int i = 0; i < p->attr_num; i++) {
				uint8_t attr_idx = p->attr_map[i];
				attributes[i].regIndex = p->attr[attr_idx].regIndex;
				handle_packed_attrib();
			}
		}	
#ifdef HAVE_CLIENT_ARRAY_GROUPS
	} else if (gather_interleaved_client_attribs(p, attributes, streams, ptrs, bottom_idx, top_idx - bottom_idx, bottom_idx)) {
		is_packed = GL_TRUE;
#endif
	} else {
#ifdef HAVE_CLIENT_ARRAY_GROUPS
		if (!handle_unpacked_attribs_grouped(p, attributes, streams, ptrs, bottom_idx, top_idx - bottom_idx, bottom_idx))
			return GL_FALSE;
#else
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			attributes[i].regIndex = p->attr[attr_idx].regIndex;
			handle_unpacked_attrib(bottom_idx, top_idx - bottom_idx);
			if (bottom_idx && (cur_vao->vertex_attrib_state & (1 << attr_idx)))
				ptrs[i] = (uint8_t *)ptrs[i] - bottom_idx * streams[i].stride;
		}
#endif
	}
#endif
#else // DRAW_SPEEDHACK
	handle_speedhack_attrib();
#endif

#ifndef INDICES_SPEEDHACK
	// Check if highest index is small enough for 16 bit usage and if so, downgrade to 16 bit vertex sources for faster emitted code
	if (top_idx && top_idx < 0xFFFF) {
		index_type &= ~1;
	}

	if (index_type & 2) { // Instanced draw
		for (int i = 0; i < p->attr_num; i++) {
			uint8_t attr_idx = p->attr_map[i];
			streams[i].indexSource = (cur_vao->vertex_attrib_divisor & (1 << attr_idx)) ? index_type : (index_type & 1);
		}		
	} else {
		for (int i = 0; i < p->attr_num; i++) {
			streams[i].indexSource = index_type;
		}
	}
#endif

	// Uploading new vertex program
	SceGxmVertexProgram *new_vprog = NULL;
	if (!patch_vertex_program(p->vshader->id, attributes, p->attr_num, streams, p->attr_num, &new_vprog))
		return GL_FALSE;
	p->vprog = new_vprog;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	vertex_layout_cache_insert(p, VERTEX_LAYOUT_ELEMENTS, (uint8_t)index_type, is_packed, is_full_vbo, attributes, streams);
#endif
	vgl_set_vert_prog(p->vprog);

	// Uploading both fragment and vertex uniforms data
	upload_uniforms();
	if (__builtin_expect(p->pos_mat_bad, 0))
		return GL_FALSE;

	// Uploading vertex streams
	for (int i = 0; i < p->attr_num; i++) {
		uint8_t attr_idx = p->attr_map[i];
		GLboolean is_active = (cur_vao->vertex_attrib_state & (1 << attr_idx)) ? GL_TRUE : GL_FALSE;
		if (is_active) {
#ifdef DRAW_SPEEDHACK
			vgl_set_vert_stream(i, ptrs[i]);
#else
#ifdef STRICT_DRAW_COMPLIANCE
			vgl_set_vert_stream(i, is_packed[i] ? ptrs[0] : ptrs[i]);
#else
			vgl_set_vert_stream(i, is_packed ? ptrs[0] : ptrs[i]);
#endif
#endif
		} else {
			vgl_set_vert_stream(i, cur_vao->vertex_attrib_value[attr_idx]);
		}
	}
#ifdef HAVE_PROFILING
	shaders_draw_profiler_cnt += sceKernelGetProcessTimeLow() - draw_start;
	shaders_draw_cnt++;
#endif
	VGL_FPS_LOG_CUSTOM_DRAW(p, count);
	return GL_TRUE;
}

#ifdef ENABLE_LEGACY_PIPELINE
void _vglDrawObjects_CustomShadersIMPL() {
#ifdef HAVE_PROFILING
	uint32_t draw_start = sceKernelGetProcessTimeLow();
#endif
	program *p = &progs[cur_program - 1];

	// Check if a blend info rebuild is required
	setup_frag_program();

	// Setting up required vertex shader
	vgl_set_vert_prog(p->vprog);

	// Uploading textures on relative texture units
	for (int i = 0; i < p->max_frag_texunit_idx; i++) {
#ifndef SAMPLERS_SPEEDHACK
		if (p->frag_texunits[i]) {
#endif
			texture *tex = &texture_slots[texture_units[i].tex_id[0]];
#ifdef HAVE_TEX_CACHE
			restore_tex_cache(tex);
#endif
#ifndef TEXTURES_SPEEDHACK
			vgl_mark_tex_used(tex);
#endif
			vgl_set_frag_tex_cached(i, tex);
#ifdef HAVE_GLSL_TEXTURE_SIZE
			glsl_samplers_info *info = p->frag_texunits[i]->sampler;
			if (info) {
				uint32_t sizes[2];
				vglGetTexSizes(&tex->gxm_tex, &sizes[0], &sizes[1]);
				float fsizes[2] = {sizes[0], sizes[1]};
				vglSetUniformData(p->frag_texunits[i]->fptr, SCE_GXM_PARAMETER_TYPE_F32, 0, 1, 2, fsizes, SCE_GXM_PARAMETER_TYPE_F32);
				dirty_shader_frag_unifs = GL_TRUE;
			}
#endif
#ifndef SAMPLERS_SPEEDHACK
		}
#endif
	}

	// Uploading both fragment and vertex uniforms data
	upload_uniforms();

#ifdef HAVE_PROFILING
	shaders_draw_profiler_cnt += sceKernelGetProcessTimeLow() - draw_start;
	shaders_draw_cnt++;
#endif
}
#endif

#ifdef HAVE_SHARK_LOG
void shark_log_cb(const char *msg, shark_log_level msg_level, int line) {
#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK_SHARK_LOG level=%d line=%d msg=%s\n",
		(int)msg_level, line, msg ? msg : "(null)");
#endif
	char newline[1024];
	GLboolean is_extra_line = shark_log ? GL_TRUE : GL_FALSE;
	switch (msg_level) {
	case SHARK_LOG_INFO:
		sprintf(newline, "%sI] %s on line %d.", is_extra_line ? "\n" : "", msg, line);
#ifdef LOG_ERRORS
		vgl_log("Shader Compiler: I] %s on line %d.\n", msg, line);
#endif
		break;
	case SHARK_LOG_WARNING:
		sprintf(newline, "%sW] %s on line %d.", is_extra_line ? "\n" : "", msg, line);
#ifdef LOG_ERRORS
		vgl_log("Shader Compiler: W] %s on line %d.\n", msg, line);
#endif
		break;
	case SHARK_LOG_ERROR:
		sprintf(newline, "%sE] %s on line %d.", is_extra_line ? "\n" : "", msg, line);
#ifdef LOG_ERRORS
		vgl_log("Shader Compiler: E] %s on line %d.\n", msg, line);
#endif
		break;
	}
	uint32_t size = (is_extra_line ? strlen(shark_log) : 0) + strlen(newline);
	shark_log = shark_log ? vglRealloc(shark_log, size + 1) : vglMalloc(size + 1);
	if (is_extra_line)
		strcat(shark_log, newline);
	else
		strcpy(shark_log, newline);
}
#elif defined(LOG_ERRORS)
void shark_log_cb(const char *msg, shark_log_level msg_level, int line) {
	switch (msg_level) {
	case SHARK_LOG_INFO:
		vgl_log("Shader Compiler: I] %s on line %d.\n", msg, line);
		break;
	case SHARK_LOG_WARNING:
		vgl_log("Shader Compiler: W] %s on line %d.\n", msg, line);
		break;
	case SHARK_LOG_ERROR:
		vgl_log("Shader Compiler: E] %s on line %d.\n", msg, line);
		break;
	}
}
#endif

static inline __attribute__((always_inline)) float *get_uniform_alias_data_ptr(uniform *src, uint32_t cnt, const char *name) {
	for (int i = 0; i < cnt; i++) {
		uniform *u = &src[i];
		if (!strcmp(name, sceGxmProgramParameterGetName(u->ptr))) {
			return u->fptr;
		}
	}
	return NULL;
}

static inline __attribute__((always_inline)) ubo *has_block_alias(ubo *u, const char *name) {
	while (u) {
		if (!strcmp(name, ((block_uniform*)u->ptr)->name)) {
			return u;
		}
		u = u->chain;
	}
	return NULL;
}

static inline __attribute__((always_inline)) block_uniform *get_block_details(block_uniform *b, uint8_t idx) {
	while (b) {
		if (b->idx == idx)
			return b;
		b = (block_uniform *)b->chain;
	}
	return NULL;
}

/*
 * ------------------------------
 * - IMPLEMENTATION STARTS HERE -
 * ------------------------------
 */
void vglSetupRuntimeShaderCompiler(shark_opt opt_level, int32_t use_fastmath, int32_t use_fastprecision, int32_t use_fastint) {
	compiler_opts = opt_level;
	compiler_fastmath = use_fastmath;
	compiler_fastprecision = use_fastprecision;
	compiler_fastint = use_fastint;
}

GLuint glCreateShader(GLenum shaderType) {
	if (!ensure_custom_shader_storage())
		return 0;
#ifndef SKIP_ERROR_HANDLING
	if (shaderType != GL_FRAGMENT_SHADER && shaderType != GL_VERTEX_SHADER && shaderType != GL_CG_FRAGMENT_SHADER_EXT && shaderType != GL_CG_VERTEX_SHADER_EXT) {
		SET_GL_ERROR_WITH_RET_AND_VALUE(GL_INVALID_ENUM, 0, shaderType)
	}
#endif

	// Looking for a free shader slot
	GLuint res = MAX_CUSTOM_SHADERS;
	for (GLuint i = 0; i < MAX_CUSTOM_SHADERS; i++) {
		if (!shaders[i]) {
			res = i;
			break;
		}
	}

	// All shader slots are busy, exiting call
	if (res == MAX_CUSTOM_SHADERS) {
#ifndef SKIP_ERROR_HANDLING
		vgl_log("%s:%d %s: Out of shaders handles. Consider increasing MAX_CUSTOM_SHADERS...\n", __FILE__, __LINE__, __func__);
#endif
		return 0;
	}

	shaders[res] = vglCalloc(1, sizeof(shader));
	shader *s = shaders[res];
	if (!s) {
		SET_GL_ERROR_WITH_RET(GL_OUT_OF_MEMORY, 0)
	}
	s->slot = res;

	// Reserving and initializing shader slot
	switch (shaderType) {
	case GL_CG_VERTEX_SHADER_EXT:
		s->type = GL_VERTEX_SHADER;
		break;
	case GL_CG_FRAGMENT_SHADER_EXT:
		s->type = GL_FRAGMENT_SHADER;
		break;
	default:
		s->type = shaderType;
		s->is_glsl = GL_TRUE;
		break;
	}

	return res + 1 + ML_SHADER_HANDLE_BASE;
}

void glGetShaderiv(GLuint handle, GLenum pname, GLint *params) {
	THREAD_SAFE()

	// Grabbing passed shader
	shader *s = shaders[handle - ML_SHADER_HANDLE_BASE - 1];
	switch (pname) {
	case GL_SHADER_TYPE:
		*params = s->type;
		break;
	case GL_COMPILE_STATUS:
		if (glsl_sema_mode == VGL_MODE_POSTPONED && s->is_glsl) {
			*params = GL_TRUE;
			break;
		}
#ifdef HAVE_ASYNC_SHADERS
		if (s->async_state == 1) {
			*params = GL_TRUE;
			break;
		}
#endif
		*params = s->prog ? GL_TRUE : GL_FALSE;
		break;
	case GL_DELETE_STATUS:
		*params = s->dirty ? GL_TRUE : GL_FALSE;
		break;
	case GL_INFO_LOG_LENGTH:
#ifdef HAVE_SHARK_LOG
		*params = s->log ? (strlen(s->log) + 1) : 0;
#else
		*params = 0;
#endif
		break;
	case GL_SHADER_SOURCE_LENGTH:
		*params = s->source ? (strlen(s->source) + 1) : 0;
		break;
	default:
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, pname)
	}
}

void glGetShaderInfoLog(GLuint handle, GLsizei maxLength, GLsizei *length, GLchar *infoLog) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (maxLength < 0) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif

	GLsizei len = 0;
#ifdef HAVE_SHARK_LOG
	shader *s = shaders[handle - ML_SHADER_HANDLE_BASE - 1];
	if (s->log && maxLength > 0 && infoLog) {
		len = (GLsizei)min(strlen(s->log), (size_t)(maxLength - 1));
		vgl_fast_memcpy(infoLog, s->log, len);
		infoLog[len] = 0;
	}
#endif
	if (length)
		*length = len;
}

void glGetShaderSource(GLuint handle, GLsizei bufSize, GLsizei *length, GLchar *source) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (bufSize < 0) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif

	// Grabbing passed shader
	shader *s = shaders[handle - ML_SHADER_HANDLE_BASE - 1];

	GLsizei size = 0;
	if (s->source) {
		GLsizei src_len = strlen(s->source);
		if (bufSize <= src_len)
			src_len = bufSize - 1;
		strncpy(source, s->source, src_len);
		size = src_len;
	}
	if (length)
		*length = size;
}

#ifdef HAVE_POW1_VARIANT
/* BioShock's environment-mapped materials compute the Fresnel term per pixel as
 * pow(PerPixelRimTerm, FresnelExponent) with FresnelExponent = EnvironmentParameters.z,
 * which is exactly 1.0 for the materials of the Fontaine levels: pow(x, 1) is x, but
 * the GPU evaluates it as exp2(log2(x)) per pixel (about 4 ms of Fontaine's frame).
 * A fragment shader with that expression gets a second program compiled from the same
 * source with the call replaced by min(x, e), which is x there. It is used only when its
 * parameters (names, types, sizes, resource indices) match the original's exactly, so
 * uniforms and textures carry over unchanged, and only for draws whose
 * EnvironmentParameters.z is exactly 1.0. */
static const char pow1_pattern[] = "pow( PerPixelRimTerm, FresnelExponent )";
// min(x, e) == x for e == 1.0 and x <= 1.0 (x = max(0.01, 1 - |N.E|)); keeping e referenced
// keeps the variant's parameters and uniform layout identical to the original's
static const char pow1_replacement[] = "min( PerPixelRimTerm, FresnelExponent )";
// The same expression after the translator's preprocessor (it drops the whitespace)
static const char pow1_pattern_pp[] = "pow(PerPixelRimTerm,FresnelExponent)";
static const char pow1_replacement_pp[] = "min(PerPixelRimTerm,FresnelExponent)";
uint32_t vgl_pow1_stats[4]; // variants built, rejected, draws with variant, draws without
uint32_t vgl_pow1_reject[4]; // no expression after translation, compile failed, parameters differ, register failed

/* glShaderSource: mark fragment shaders that have the expression (state 0: no variant yet). */
static void pow1_variant_source(shader *s) {
	if (s->variant_source)
		vgl_free(s->variant_source);
	s->variant_source = NULL;
	s->variant_prog = NULL;
	if (s->type == GL_FRAGMENT_SHADER && s->is_glsl) {
		if (s->size > 71285u && !memcmp(s->source + s->size - 71285u, "#line 1000\r\n", 12)) {
			s->variant_state = !memcmp(s->source + s->size - 71285u + 41134u, pow1_pattern, sizeof(pow1_pattern) - 1) ? 0 : -1;
		} else {
			s->variant_state = strstr(s->source, pow1_pattern) ? 0 : -1;
		}
	} else {
		s->variant_state = -1;
	}
}

static int pow1_same_parameters(const SceGxmProgram *a, const SceGxmProgram *b) {
	const uint32_t n = sceGxmProgramGetParameterCount(a);
	if (n != sceGxmProgramGetParameterCount(b) || sceGxmProgramGetDefaultUniformBufferSize(a) != sceGxmProgramGetDefaultUniformBufferSize(b))
		return 0;
	for (uint32_t i = 0; i < n; i++) {
		const SceGxmProgramParameter *p = sceGxmProgramGetParameter(a, i), *q = sceGxmProgramGetParameter(b, i);
		if (strcmp(sceGxmProgramParameterGetName(p), sceGxmProgramParameterGetName(q)) ||
		    sceGxmProgramParameterGetCategory(p) != sceGxmProgramParameterGetCategory(q) ||
		    sceGxmProgramParameterGetType(p) != sceGxmProgramParameterGetType(q) ||
		    sceGxmProgramParameterGetComponentCount(p) != sceGxmProgramParameterGetComponentCount(q) ||
		    sceGxmProgramParameterGetArraySize(p) != sceGxmProgramParameterGetArraySize(q) ||
		    sceGxmProgramParameterGetResourceIndex(p) != sceGxmProgramParameterGetResourceIndex(q) ||
		    sceGxmProgramParameterGetContainerIndex(p) != sceGxmProgramParameterGetContainerIndex(q))
			return 0;
	}
	return 1;
}

/* The variant is built where vitaGL builds the original: at link, from the translated
 * source (same translator state as the original), and cached next to it as raw GXP
 * (<hash>.p1). A cached original without a cached variant is compiled again instead. */
static char *pow1_variant_text(shader *s) {
	if (s->variant_state != 0 || !s->source)
		return NULL;
	const char *pattern = pow1_pattern_pp, *replacement = pow1_replacement_pp;
	if (!strstr(s->source, pattern)) {
		pattern = pow1_pattern;
		replacement = pow1_replacement;
		if (!strstr(s->source, pattern)) {
			s->variant_state = -1;
			vgl_pow1_reject[0]++;
			vgl_pow1_stats[1]++;
			return NULL;
		}
	}
	const size_t len = strlen(s->source), plen = strlen(pattern), rlen = strlen(replacement);
	char *text = (char *)vglMalloc(len + 1);
	if (!text)
		return NULL;
	vgl_fast_memcpy(text, s->source, len + 1);
	for (char *at = text; (at = strstr(at, pattern)) != NULL; at += plen) {
		vgl_fast_memcpy(at, replacement, rlen);
		memset(at + rlen, ' ', plen - rlen);
	}
	return text;
}

static int pow1_variant_register(shader *s, SceGxmProgram *prog) {
	const int same = s->prog && pow1_same_parameters(s->prog, prog);
	if (!same || sceGxmShaderPatcherRegisterProgram(gxm_shader_patcher, prog, &s->variant_id)) {
		vgl_pow1_reject[same ? 3 : 2]++;
		vgl_free(prog);
		s->variant_state = -1;
		vgl_pow1_stats[1]++;
		return 0;
	}
	s->variant_prog = prog;
	s->variant_state = 1;
	vgl_pow1_stats[0]++;
	return 1;
}

static void pow1_variant_write(const char *cache_fname, const void *prog, uint32_t size) {
	SceUID f = sceIoOpen(cache_fname, SCE_O_CREAT | SCE_O_WRONLY | SCE_O_TRUNC, 0777);
	if (f >= 0) {
		if (size)
			sceIoWrite(f, prog, size);
		sceIoClose(f);
	}
}

/* After the original compiled from the translated source: compile text (taken before
 * that compile freed the source), register it, cache it at cache_fname (may be NULL). */
static void pow1_variant_compile(shader *s, char *text, const char *cache_fname) {
	if (!text) {
		if (s->variant_state < 0 && cache_fname) // no expression after translation: no variant
			pow1_variant_write(cache_fname, NULL, 0);
		return;
	}
	s->variant_state = -1;
	uint32_t size = strlen(text); // vitaShaRK takes the source length in *size, returns the program size there
	const SceGxmProgram *compiled = s->prog ? shark_compile_shader_extended(text, &size, SHARK_FRAGMENT_SHADER, compiler_opts, compiler_fastmath, compiler_fastprecision, compiler_fastint) : NULL;
	vgl_free(text);
	SceGxmProgram *copy = compiled ? (SceGxmProgram *)vglMalloc(size) : NULL;
	if (copy)
		vgl_fast_memcpy(copy, compiled, size);
	shark_clear_output();
	const int ok = copy && pow1_variant_register(s, copy);
	if (!copy) {
		vgl_pow1_stats[1]++;
		vgl_pow1_reject[1]++;
	}
	// The cached variant, or an empty file when there is none (no recompiling at every load)
	if (cache_fname)
		pow1_variant_write(cache_fname, copy, ok ? size : 0);
}

/* Cache hit of the original: load the cached variant; 0 when there is none. */
static int pow1_variant_load(shader *s, const char *cache_fname) {
	SceUID f = sceIoOpen(cache_fname, SCE_O_RDONLY, 0777);
	if (f < 0) { // cached before variants existed: none (clear the cache to build them)
		s->variant_state = -1;
		return 0;
	}
	SceOff size = sceIoLseek(f, 0, SCE_SEEK_END);
	SceGxmProgram *prog = NULL;
	if (size > 0 && size < 0x100000 && sceIoLseek(f, 0, SCE_SEEK_SET) == 0) {
		prog = (SceGxmProgram *)vglMalloc((size_t)size);
		if (prog && sceIoRead(f, prog, (SceSize)size) != (int)size) {
			vgl_free(prog);
			prog = NULL;
		}
	}
	sceIoClose(f);
	if (!prog) { // an empty file: this shader has no variant
		s->variant_state = -1;
		return 0;
	}
	return pow1_variant_register(s, prog);
}

static int pow1_variant_ready(shader *s) { return s->variant_state > 0; }

/* Draw time: the variant's patched fragment program, or NULL for the original. */
static SceGxmFragmentProgram *pow1_variant_fprog(program *p, GLboolean is_fbo_float) {
#ifdef INDEX_OPT_DUMP_ON
	static uint32_t calls;
	if (!(++calls & 0x3fffu))
		sceClibPrintf("[pow1] built %u rejected %u (text %u compile %u params %u register %u) used %u not-1 %u\n", vgl_pow1_stats[0], vgl_pow1_stats[1],
			vgl_pow1_reject[0], vgl_pow1_reject[1], vgl_pow1_reject[2], vgl_pow1_reject[3], vgl_pow1_stats[2], vgl_pow1_stats[3]);
#endif
	if (!p->fshader || p->fshader->variant_state < 0 || !p->unif_fbuffer)
		return NULL;
	if (p->env_word == -2) {
		const SceGxmProgramParameter *q = sceGxmProgramFindParameterByName(p->fshader->prog, "EnvironmentParameters");
		p->env_word = -1;
		if (q && sceGxmProgramParameterGetCategory(q) == SCE_GXM_PARAMETER_CATEGORY_UNIFORM && sceGxmProgramParameterGetContainerIndex(q) == UBOS_NUM &&
		    sceGxmProgramParameterGetType(q) == SCE_GXM_PARAMETER_TYPE_F32 && sceGxmProgramParameterGetComponentCount(q) >= 3 &&
		    sceGxmProgramParameterGetArraySize(q) == 1)
			p->env_word = (int16_t)sceGxmProgramParameterGetResourceIndex(q);
	}
	extern unsigned ml_experiment_knobs2 __attribute__((weak));
	if (p->env_word < 0 || (&ml_experiment_knobs2 && (ml_experiment_knobs2 & 0x80000000u)))
		return NULL;
	uint32_t exponent;
	vgl_fast_memcpy(&exponent, (const float *)p->unif_fbuffer + p->env_word + 2, 4);
	if (exponent != 0x3f800000u) { // exactly 1.0
		vgl_pow1_stats[3]++;
		return NULL;
	}
	if (!pow1_variant_ready(p->fshader))
		return NULL;
#ifdef HAVE_ACCURATE_MSAA
	if (!p->v_built || p->vblend_raw != blend_info.raw || p->v_is_fbo_float != is_fbo_float || p->v_msaa_mode != VGL_ACTIVE_MSAA_MODE) {
#else
	if (!p->v_built || p->vblend_raw != blend_info.raw || p->v_is_fbo_float != is_fbo_float) {
#endif
		SceGxmFragmentProgram *vp = NULL;
		if (!patch_fragment_program_gles(p->fshader->variant_id, is_fbo_float ? SCE_GXM_OUTPUT_REGISTER_FORMAT_HALF4 : SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, VGL_ACTIVE_MSAA_MODE, &blend_info.info, (SceGxmProgram *)p->vshader->prog, p->has_texcoord_remap ? p->texcoord_map : NULL, &vp))
			return NULL;
		p->vfprog = vp;
		p->vblend_raw = blend_info.raw;
		p->v_is_fbo_float = is_fbo_float;
#ifdef HAVE_ACCURATE_MSAA
		p->v_msaa_mode = VGL_ACTIVE_MSAA_MODE;
#endif
		p->v_built = GL_TRUE;
	}
	vgl_pow1_stats[2]++;
	return p->vfprog;
}
#endif

static void apply_deferred_attrib_map(program *p) {
	if (!p->glsl_attr_map)
		return;
	for (int i = 0; i < p->num_glsl_attr; i++) {
		const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(p->vshader->prog, p->glsl_attr_map[i].name);
		if (!param || sceGxmProgramParameterGetCategory(param) != SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE)
			continue;
		uint32_t attr_index = sceGxmProgramParameterGetResourceIndex(param);
		uint32_t idx = p->glsl_attr_map[i].idx;
		for (uint32_t k = 0; k < p->attr_highest_idx; k++) {
			if (p->attr[k].regIndex == attr_index) {
				p->attr[k].regIndex = p->attr[idx].regIndex;
				break;
			}
		}
		p->attr[idx].regIndex = attr_index;
		if (p->attr_highest_idx <= idx)
			p->attr_highest_idx = idx + 1;
	}
	vgl_free(p->glsl_attr_map);
	p->glsl_attr_map = NULL;
	p->num_glsl_attr = 0;
}

#ifdef HAVE_ASYNC_SHADERS
#include "utils/shader_async.inc"

static void shd_async_bind_stage_uniforms_inplace(
	const SceGxmProgram *prog,
	void *real_buf,
	uniform *unifs, uint32_t unif_count,
	uniform **texunits, uint8_t *max_texunit,
	uniform *other_unifs, uint32_t other_count,
	GLboolean is_vertex,
	shader *shd) {
	for (uint32_t i = 0; i < unif_count; i++) {
		uniform *u = &unifs[i];
		const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(prog, u->async_name);
		if (!param && u->array_size > 1) {
			char arr_name[72];
			snprintf(arr_name, sizeof(arr_name), "%s[0]", u->async_name);
			param = sceGxmProgramFindParameterByName(prog, arr_name);
		}
		if (!param) {
			u->ptr = NULL;
			u->vptr = NULL;
			u->fptr = NULL;
			continue;
		}
		SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(param);
		if (cat == SCE_GXM_PARAMETER_CATEGORY_SAMPLER) {
			uint8_t texunit_idx = sceGxmProgramParameterGetResourceIndex(param) + 1;
			if (*max_texunit < texunit_idx)
				*max_texunit = texunit_idx;
			u->ptr = param;
			u->type = sceGxmProgramParameterIsSamplerCube(param) ? UNIFORM_CUBE_SAMPLER : UNIFORM_SAMPLER;
			u->param_type = SCE_GXM_PARAMETER_TYPE_S32;
			/* Preserve u->sampler_index set by glUniform1i prior to finalization! */
			texunits[texunit_idx - 1] = u;
		} else if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM && sceGxmProgramParameterGetContainerIndex(param) == UBOS_NUM) {
			void *old_ptr = is_vertex ? u->vptr : u->fptr;
			uint8_t old_type = u->param_type;
			SceGxmParameterType dst_type = sceGxmProgramParameterGetType(param);
			void *new_ptr = (uint8_t *)real_buf + sceGxmProgramParameterGetResourceIndex(param) * 4;
			if (old_ptr && real_buf) {
				uint32_t comp = sceGxmProgramParameterGetComponentCount(param);
				uint32_t arr = sceGxmProgramParameterGetArraySize(param);
				if (comp >= 1 && comp <= 4 && arr >= 1) {
					uint32_t max_words = shd_decl_word_count(u->comp_count, u->mat_rows, u->array_size);
					uint32_t rows = arr;
					if (rows * comp > max_words)
						rows = max_words / comp;
					if (rows > 0)
						vglSetUniformData(new_ptr, dst_type, 0, rows, comp, old_ptr, (SceGxmParameterType)old_type);
				}
			}
			u->ptr = param;
			u->type = UNIFORM_DATA;
			u->param_type = (uint8_t)dst_type;
			if (is_vertex) {
				u->vptr = new_ptr;
				u->fptr = NULL;
				if (other_unifs && other_count) {
					for (uint32_t k = 0; k < other_count; k++) {
						if (other_unifs[k].ptr && !strcmp(u->async_name, other_unifs[k].async_name)) {
							u->fptr = other_unifs[k].fptr;
							if (old_ptr && u->fptr) {
								const SceGxmProgramParameter *fp = other_unifs[k].ptr;
								uint32_t comp = sceGxmProgramParameterGetComponentCount(fp);
								uint32_t arr = sceGxmProgramParameterGetArraySize(fp);
								uint32_t max_words = shd_decl_word_count(u->comp_count, u->mat_rows, u->array_size);
								uint32_t rows = (arr * comp > max_words && comp) ? (max_words / comp) : arr;
								if (comp >= 1 && comp <= 4 && rows > 0)
									vglSetUniformData(u->fptr, sceGxmProgramParameterGetType(fp), 0, rows, comp, old_ptr, (SceGxmParameterType)old_type);
							}
							break;
						}
					}
				}
			} else {
				u->fptr = new_ptr;
				u->vptr = NULL;
			}
		} else {
			u->ptr = NULL;
			u->vptr = NULL;
			u->fptr = NULL;
		}
	}
	(void)shd;
}

#ifdef HAVE_BIOSHOCK_RENDERER
static GLboolean ml_bioshock_bone_buffer_metadata(shader *s);
#endif

static GLboolean shd_async_finalize_program(program *p) {
	if (!p || !p->async_unfinalized)
		return GL_TRUE;
	if (!p->vshader || !p->fshader || !p->vshader->prog || !p->fshader->prog)
		return GL_FALSE;

	unsigned water_family = 0;
#ifdef HAVE_BIOSHOCK_RENDERER
	p->status = PROG_UNLINKED;
	water_family = coordinate_pair_prepare(p);
	p->status = PROG_LINKED;
	if (!ml_bioshock_bone_buffer_metadata(p->vshader)) {
		coordinate_pair_release(p);
		return GL_FALSE;
	}
#endif

	/* Allocate real default uniform buffers */
	if (p->vshader->unif_buf_size)
		p->unif_vbuffer = vglCalloc(1, p->vshader->unif_buf_size);
	if (p->fshader->unif_buf_size)
		p->unif_fbuffer = vglCalloc(1, p->fshader->unif_buf_size);
#ifdef HAVE_BIOSHOCK_RENDERER
	link_lightmap_mask(p);
	link_lightmap_zero_masks(p);
#endif

	for (uint32_t i = 0; i < TEXTURE_IMAGE_UNITS_NUM; i++) {
		p->frag_texunits[i] = NULL;
		p->vert_texunits[i] = NULL;
	}
	p->max_frag_texunit_idx = 0;
	p->max_vert_texunit_idx = 0;

	/* Bind uniforms IN PLACE so cached -((GLint)&j[i]) locations never move */
	if (p->frag_uniforms_num) {
		shd_async_bind_stage_uniforms_inplace(
			p->fshader->prog, p->unif_fbuffer,
			p->frag_uniforms, p->frag_uniforms_num,
			p->frag_texunits, &p->max_frag_texunit_idx,
			NULL, 0, GL_FALSE, p->fshader);
	}
	if (p->vert_uniforms_num) {
		shd_async_bind_stage_uniforms_inplace(
			p->vshader->prog, p->unif_vbuffer,
			p->vert_uniforms, p->vert_uniforms_num,
			p->vert_texunits, &p->max_vert_texunit_idx,
			p->frag_uniforms, p->frag_uniforms_num, GL_TRUE, p->vshader);
	}

	if (p->async_vshadow) { vgl_free(p->async_vshadow); p->async_vshadow = NULL; }
	if (p->async_fshadow) { vgl_free(p->async_fshadow); p->async_fshadow = NULL; }

	/* Resolve real GXM vertex attribute regIndex at exact pre-assigned GLuint locations */
	for (uint32_t j = 0; j < VERTEX_ATTRIBS_NUM; j++)
		p->attr[j].regIndex = 0xDEAD;
	p->attr_highest_idx = 0;
	p->attr_num = 0;
	{
		uint32_t cnt = sceGxmProgramGetParameterCount(p->vshader->prog);
		uint32_t *ptr = vglProgramGetParameterBase(p->vshader->prog);
		for (uint32_t i = 0; i < cnt; i++) {
			SceGxmProgramParameter *param = (SceGxmProgramParameter *)ptr;
			if (sceGxmProgramParameterGetCategory(param) == SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE) {
				p->attr_num++;
				p->attr[p->attr_highest_idx++].regIndex = sceGxmProgramParameterGetResourceIndex(param);
			}
			ptr += 4;
		}
	}
	apply_deferred_attrib_map(p);

	p->has_unaligned_attrs = GL_FALSE;
	for (uint32_t i = 0; i < p->attr_num; i++) {
		p->attr_map[i] = (uint8_t)i;
		if (p->attr[i].regIndex == 0xDEAD) {
			p->has_unaligned_attrs = GL_TRUE;
			break;
		}
	}
	if (p->has_unaligned_attrs) {
		int j = 0;
		for (uint32_t i = 0; i < p->attr_highest_idx; i++) {
			if (p->attr[i].regIndex != 0xDEAD)
				p->attr_map[j++] = (uint8_t)i;
		}
	}
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	p->vertex_layout_version = ++vertex_program_layout_current_ver;
#endif
#ifdef HAVE_CLUSTER_CULL
	p->io_cull = 0;
#endif
	p->pos_mvp_word = -2;
	p->pos_lw_word = -1;
	p->pos_vp_word = -1;
	p->pos_mat_bad = 0;
#ifdef HAVE_POW1_VARIANT
	p->env_word = -2;
	p->v_built = GL_FALSE;
#endif
	p->has_texcoord_remap = water_family ? GL_FALSE : shd_build_texcoord_map(&p->vshader->semantics, &p->fshader->semantics, p->texcoord_map);
	p->async_unfinalized = GL_FALSE;
	dirty_shader_vert_unifs = GL_TRUE;
	dirty_shader_frag_unifs = GL_TRUE;
	return GL_TRUE;
}

/* Drain finished worker jobs on the GL thread and finalize ready async programs immediately. */
static void shd_async_drain_finished(void) {
	if (!shd_sync_inited || !shaders)
		return;
	int consumed = 0;
	for (;;) {
		int ready_idx = -1;
		uint16_t slot = 0;
		uint32_t gen = 0;
		sceKernelLockLwMutex(&shd_q_mutex, 1, NULL);
		for (int i = 0; i < (int)SHD_ASYNC_MAX_JOBS; i++) {
			if (shd_jobs[i].state == 3) {
				ready_idx = i;
				slot = shd_jobs[i].shader_slot;
				gen = shd_jobs[i].gen;
				break;
			}
		}
		if (ready_idx < 0) {
			sceKernelUnlockLwMutex(&shd_q_mutex, 1);
			break;
		}
		shader *sh = (slot < MAX_CUSTOM_SHADERS) ? shaders[slot] : NULL;
		if (!sh || sh->async_state != 1 || sh->async_gen != gen) {
			/* Orphaned/stale finished job: reclaim its buffers directly */
			shd_free_job_payloads(&shd_jobs[ready_idx]);
			shd_jobs[ready_idx].state = 0;
			sceKernelUnlockLwMutex(&shd_q_mutex, 1);
			continue;
		}
		sceKernelUnlockLwMutex(&shd_q_mutex, 1);
		shd_async_consume_shader(sh, GL_FALSE);
		consumed++;
	}
	if (consumed > 0 && progs) {
		for (uint32_t i = 0; i < MAX_CUSTOM_PROGRAMS; i++) {
			program *p = &progs[i];
			if (p->status == PROG_LINKED && p->async_unfinalized &&
			    p->vshader && p->fshader && p->vshader->prog && p->fshader->prog) {
				shd_async_finalize_program(p);
			}
		}
	}
}

static GLboolean shd_async_wait_program(program *p) {
	if (!p || !p->async_unfinalized)
		return p && p->vshader && p->fshader && p->vshader->prog && p->fshader->prog;
	if (p->vshader && p->vshader->async_state == 1)
		shd_async_consume_shader(p->vshader, GL_TRUE);
	if (p->fshader && p->fshader->async_state == 1)
		shd_async_consume_shader(p->fshader, GL_TRUE);
	return shd_async_finalize_program(p);
}

static GLboolean shd_async_prepare_draw(program *p) {
	if (__builtin_expect(!p->async_unfinalized, 1))
		return GL_TRUE;
	if (p->vshader && p->vshader->async_state == 1)
		shd_async_consume_shader(p->vshader, GL_FALSE);
	if (p->fshader && p->fshader->async_state == 1)
		shd_async_consume_shader(p->fshader, GL_FALSE);
	if (p->vshader && p->fshader && p->vshader->prog && p->fshader->prog)
		return shd_async_finalize_program(p);
	/* Mode 1 (BioShock default, zero pop-in) or offscreen FBO in Mode 2: wait & finalize. */
	if (vgl_shader_async_mode <= 1 || active_write_fb != NULL)
		return shd_async_wait_program(p);
	/* Mode 2 on main display: promote to front of worker queue and skip unready draw. */
	shd_async_promote_shader(p->vshader);
	shd_async_promote_shader(p->fshader);
	return GL_FALSE;
}

void shd_async_frame_step(uint32_t max_finalize) {
	if (!progs || vgl_shader_async_mode < 2)
		return;
	uint32_t done = 0;
	for (uint32_t i = 0; i < MAX_CUSTOM_PROGRAMS && done < max_finalize; i++) {
		program *p = &progs[i];
		if (p->status != PROG_LINKED || !p->async_unfinalized)
			continue;
		if (p->vshader && p->vshader->async_state == 1)
			shd_async_consume_shader(p->vshader, GL_FALSE);
		if (p->fshader && p->fshader->async_state == 1)
			shd_async_consume_shader(p->fshader, GL_FALSE);
		if (p->vshader && p->fshader && p->vshader->prog && p->fshader->prog) {
			shd_async_finalize_program(p);
			done++;
		}
	}
}
#endif /* HAVE_ASYNC_SHADERS */

#if defined(HAVE_SHADER_CACHE) && defined(HAVE_SHADER_PACK)
static GLboolean shd_pack_try_load_stage(uint64_t hash, shader *s, GLboolean load_bindings) {
	void *buf = NULL;
	size_t sz = 0;
	if (!shd_pack_read_alloc(vgl_shader_cache_path, hash, &buf, &sz))
		return GL_FALSE;
	GLboolean ok = validate_and_unserialize_shader(buf, sz, s, load_bindings);
#ifdef HAVE_BIOSHOCK_RENDERER
	/* A raw miss can still hit a prewarmed stage after preprocessing.
	 * Its offset belongs to the read-only pack, so the usual alias lives
	 * only until exit. Cache the validated bytes under the raw key in
	 * the writable pack. A failed write still leaves the shader usable. */
	uint64_t prewarm_where = shd_pack_lookup_where(vgl_shader_cache_path, hash);
	if (ok && s->raw_hash && hash == s->stage_hash && hash != s->raw_hash &&
	    (prewarm_where & SHD_PACK_PREWARM_BIT) &&
	    !shd_pack_lookup_where(vgl_shader_cache_path, s->raw_hash)) {
		if (!shd_pack_append(vgl_shader_cache_path, s->raw_hash, buf, (uint32_t)sz))
			shd_pack_alias(vgl_shader_cache_path, s->raw_hash, prewarm_where);
	}
#endif
	vgl_free(buf);
#ifdef HAVE_POW1_VARIANT
	if (ok && s->type == GL_FRAGMENT_SHADER && s->variant_state == 0) {
		void *pbuf = NULL;
		size_t psz = 0;
		if (shd_pack_read_alloc(vgl_shader_cache_path, hash ^ SHD_STAGE_SALT_POW1, &pbuf, &psz)) {
			if (psz == sizeof(uint32_t) && *(uint32_t *)pbuf == SHD_POW1_NONE_MAGIC) {
				vgl_free(pbuf);
				s->variant_state = -1;
			} else if (psz > 0 && psz < 0x100000) {
				pow1_variant_register(s, (SceGxmProgram *)pbuf);
			} else {
				vgl_free(pbuf);
				s->variant_state = -1;
			}
		} else {
			s->variant_state = -1;
		}
	}
#endif
	return ok;
}
#endif

void glShaderSource(GLuint handle, GLsizei count, const GLchar *const *string, const GLint *length) {
	THREAD_SAFE()

	if (!glIsShader(handle)) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#ifndef SKIP_ERROR_HANDLING
	if (count < 0 || count > 512) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif
	// Grabbing passed shader
	shader *s = shaders[handle - ML_SHADER_HANDLE_BASE - 1];
	
	uint32_t size = 1;
	size_t lengths[512];

	for (int i = 0; i < count; i++) {
		if (length && length[i] >= 0) {
			lengths[i] = length[i];
		} else {
			lengths[i] = strlen(string[i]);
			
		}
		size += lengths[i];
	}

	s->source = (char *)vglMalloc(size);
	size = 0;
	for (int i = 0; i < count; i++) {
		vgl_fast_memcpy(&s->source[size], string[i], lengths[i]);
		size += lengths[i];
	}

	s->source[size] = 0;
	s->size = size;
	s->is_preprocessed = GL_FALSE;
#if defined(HAVE_SHADER_PACK) || defined(HAVE_ASYNC_SHADERS)
	s->stage_hash = 0;
	s->raw_hash = 0;
#endif
#ifdef HAVE_ASYNC_SHADERS
	s->async_state = 0;
	s->sync_link = 0;
#endif
#ifdef HAVE_BIOSHOCK_RENDERER
	// The loader may replace a known source in place; the shader cache hashes the result
	s->size = ml_aggregate_shader_source(s->source, s->size, s->type);
#endif
#ifdef HAVE_POW1_VARIANT
	pow1_variant_source(s);
#endif
}

void glShaderBinary(GLsizei count, const GLuint *handles, GLenum binaryFormat, const void *binary, GLsizei length) {
	THREAD_SAFE()

	// Grabbing passed shader
	shader *s = shaders[handles[0] - ML_SHADER_HANDLE_BASE - 1];

	unserialize_shader((void *)binary, length, s, GL_FALSE);
}

#if defined(HAVE_SHADER_PACK) || defined(HAVE_ASYNC_SHADERS)
/* 16-slot ring memo of preprocessed GLSL (~75 KiB max) to skip redundant C++ preprocessing
 * when consecutive material pairs share the same 75 KB raw VS/FS during cold LoadMap. */
#define SHD_PP_MEMO_SLOTS 16u
typedef struct {
	uint64_t raw_hash;
	char *pp_src;
	uint32_t pp_size;
} shd_pp_memo_entry;
static shd_pp_memo_entry shd_pp_memo[SHD_PP_MEMO_SLOTS];
static uint32_t shd_pp_memo_next = 0;

static GLboolean shd_pp_memo_lookup(shader *s) {
	if (!s || !s->raw_hash)
		return GL_FALSE;
	for (uint32_t i = 0; i < SHD_PP_MEMO_SLOTS; i++) {
		if (shd_pp_memo[i].raw_hash == s->raw_hash && shd_pp_memo[i].pp_src) {
			char *copy = (char *)vglMalloc(shd_pp_memo[i].pp_size + 1);
			if (!copy)
				return GL_FALSE;
			vgl_fast_memcpy(copy, shd_pp_memo[i].pp_src, shd_pp_memo[i].pp_size + 1);
			vgl_free(s->source);
			s->source = copy;
			s->size = shd_pp_memo[i].pp_size;
			s->is_preprocessed = GL_TRUE;
			return GL_TRUE;
		}
	}
	return GL_FALSE;
}

static void shd_pp_memo_store(uint64_t raw_hash, const char *pp_src, uint32_t pp_size) {
	if (!raw_hash || !pp_src || pp_size == 0 || pp_size > 16384u)
		return;
	for (uint32_t i = 0; i < SHD_PP_MEMO_SLOTS; i++) {
		if (shd_pp_memo[i].raw_hash == raw_hash && shd_pp_memo[i].pp_src)
			return;
	}
	char *copy = (char *)malloc(pp_size + 1);
	if (!copy)
		return;
	memcpy(copy, pp_src, pp_size + 1);
	uint32_t idx = shd_pp_memo_next++ & (SHD_PP_MEMO_SLOTS - 1u);
	if (shd_pp_memo[idx].pp_src)
		free(shd_pp_memo[idx].pp_src);
	shd_pp_memo[idx].raw_hash = raw_hash;
	shd_pp_memo[idx].pp_src = copy;
	shd_pp_memo[idx].pp_size = pp_size;
}

static GLboolean shd_clone_compiled_stage(shader *dst, const shader *src) {
	if (!dst || !src || !src->prog)
		return GL_FALSE;
#ifdef HAVE_POW1_VARIANT
	if (src->type == GL_FRAGMENT_SHADER && src->variant_state == 0)
		return GL_FALSE;
#endif
	size_t sz = 0;
	void *buf = serialize_shader(NULL, &sz, (shader *)src, GL_TRUE);
	if (!buf)
		return GL_FALSE;
	unserialize_shader(buf, sz, dst, GL_TRUE);
	vgl_free(buf);
	if (!dst->prog)
		return GL_FALSE;
#ifdef HAVE_POW1_VARIANT
	if (src->type == GL_FRAGMENT_SHADER) {
		if (src->variant_prog && src->variant_state > 0) {
			uint32_t psz = sceGxmProgramGetSize(src->variant_prog);
			SceGxmProgram *p1 = psz ? (SceGxmProgram *)vglMalloc(psz) : NULL;
			if (p1) {
				vgl_fast_memcpy(p1, src->variant_prog, psz);
				pow1_variant_register(dst, p1);
			} else {
				dst->variant_state = -1;
			}
		} else {
			dst->variant_state = -1;
		}
	}
#endif
	dst->stage_hash = src->stage_hash;
	dst->is_glsl = GL_FALSE;
	return GL_TRUE;
}
#endif

void glCompileShader(GLuint handle) {
	THREAD_SAFE()

	if (!glIsShader(handle)) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}

	// Grabbing passed shader
	shader *s = shaders[handle - ML_SHADER_HANDLE_BASE - 1];

#ifdef HAVE_ASYNC_SHADERS
	shd_async_drain_finished();
#endif

#if defined(HAVE_SHADER_PACK) || defined(HAVE_ASYNC_SHADERS)
	if (s->is_glsl && s->source && glsl_sema_mode == VGL_MODE_POSTPONED && glsl_custom_bindings_num == 0 && vgl_create_frag_gles != NULL) {
#ifdef HAVE_ASYNC_SHADERS
		shd_async_load_config();
#endif
		/* Compute raw source hash BEFORE C++ preprocessing (5 us) so warm boots
		 * and duplicate stages skip the ~380 ms C++ preprocessor completely! */
		s->raw_hash = shd_compute_raw_stage_hash(s);
#if defined(HAVE_SHADER_CACHE) && defined(HAVE_SHADER_PACK)
		if (shd_pack_try_load_stage(s->raw_hash, s, GL_TRUE)) {
#ifdef HAVE_ASYNC_SHADERS
			s->sync_link = (s->unif_blk != NULL || shd_prog_needs_sync_link(s->prog)) ? 1 : 0;
#endif
			s->is_glsl = GL_FALSE;
			return;
		}
#endif
		/* Same-session duplicate raw stage already compiled in RAM */
		for (GLuint i = 0; i < MAX_CUSTOM_SHADERS; i++) {
			shader *other = shaders[i];
			if (other && other != s && other->type == s->type && other->raw_hash == s->raw_hash && other->prog) {
				if (shd_clone_compiled_stage(s, other)) {
#ifdef HAVE_ASYNC_SHADERS
					s->sync_link = (other->sync_link || shd_prog_needs_sync_link(s->prog)) ? 1 : 0;
#endif
					return;
				}
				break;
			}
		}

		/* Check 16-slot preprocessed GLSL ring memo before running C++ preprocessor */
		if (!s->is_preprocessed && !shd_pp_memo_lookup(s)) {
			if (!glsl_preprocess_shader(s)) {
				return;
			}
			shd_pp_memo_store(s->raw_hash, s->source, s->size);
		}

		s->stage_hash = shd_compute_stage_hash(s);
#if defined(HAVE_SHADER_CACHE) && defined(HAVE_SHADER_PACK)
		if (shd_pack_try_load_stage(s->stage_hash, s, GL_TRUE)) {
#ifdef HAVE_ASYNC_SHADERS
			s->sync_link = (s->unif_blk != NULL || shd_prog_needs_sync_link(s->prog)) ? 1 : 0;
#endif
			uint64_t w = shd_pack_lookup_where(vgl_shader_cache_path, s->stage_hash);
			if (w && s->raw_hash)
				shd_pack_alias(vgl_shader_cache_path, s->raw_hash, w);
#ifdef HAVE_POW1_VARIANT
			if (s->type == GL_FRAGMENT_SHADER && s->raw_hash) {
				uint64_t pw = shd_pack_lookup_where(vgl_shader_cache_path, s->stage_hash ^ SHD_STAGE_SALT_POW1);
				if (pw)
					shd_pack_alias(vgl_shader_cache_path, s->raw_hash ^ SHD_STAGE_SALT_POW1, pw);
			}
#endif
			s->is_glsl = GL_FALSE;
			return;
		}
#endif
#ifdef HAVE_ASYNC_SHADERS
		static shd_decl_info decls;
		if (vgl_shader_async_mode > 0) {
			shd_parse_preprocessed_decls(s->source, s->type, &decls);
			s->sync_link = decls.needs_sync_link;
		} else {
			memset(&decls, 0, sizeof(decls));
			s->sync_link = 1;
		}
#endif
		/* Translate this stage independently (TEXCOORD0..9 remapped via SceGxmInternalForGles at link). */
		binds_map saved_map = glsl_bindings_map;
		GLboolean saved_first = glsl_is_first_shader;
		GLenum saved_mode = glsl_sema_mode;
		vgl_memset(&glsl_bindings_map, 0, sizeof(glsl_bindings_map));
		glsl_is_first_shader = GL_TRUE;
		glsl_sema_mode = VGL_MODE_SHADER_PAIR;
		GLboolean ok = glsl_translator_process(s);
		glsl_bindings_map = saved_map;
		glsl_is_first_shader = saved_first;
		glsl_sema_mode = saved_mode;
		if (!ok) {
			return;
		}

		char *pow1_text = NULL;
#ifdef HAVE_POW1_VARIANT
		if (s->type == GL_FRAGMENT_SHADER)
			pow1_text = pow1_variant_text(s);
#endif
#ifdef HAVE_ASYNC_SHADERS
		if (vgl_shader_async_mode > 0 && !s->sync_link) {
			if (shd_async_enqueue(s, pow1_text, &decls)) {
				return;
			}
		}
#endif
		/* Lazy-init runtime shader compiler ONLY on cache miss */
		if (!is_shark_online && !start_shader_compiler()) {
			if (pow1_text) vgl_free(pow1_text);
			SET_GL_ERROR(GL_INVALID_OPERATION)
		}
		/* Synchronous stage compile (Mode 0, sync_link water/UBO shader, or worker queue full) */
#ifdef HAVE_SHADER_CACHE
		char fname[256];
		int fname_len = sprintf(fname, "%s/%s/%02X/%016llX.gxp", vgl_shader_cache_path, s->type == GL_VERTEX_SHADER ? "v" : "f", (unsigned)(s->stage_hash >> 56), s->stage_hash);
#endif
		vgl_compile_shader(s, GL_TRUE);
#ifdef HAVE_POW1_VARIANT
		if (pow1_text) {
			uint32_t psz = (uint32_t)strlen(pow1_text);
#ifdef HAVE_ASYNC_SHADERS
			shd_sync_ensure_init();
			sceKernelLockLwMutex(&shd_shark_mutex, 1, NULL);
#endif
			const SceGxmProgram *pcomp = s->prog ? shark_compile_shader_extended(pow1_text, &psz, SHARK_FRAGMENT_SHADER, compiler_opts, compiler_fastmath, compiler_fastprecision, compiler_fastint) : NULL;
			vgl_free(pow1_text);
			SceGxmProgram *pcopy = (pcomp && psz > 0) ? (SceGxmProgram *)vglMalloc(psz) : NULL;
			if (pcopy)
				vgl_fast_memcpy(pcopy, pcomp, psz);
			shark_clear_output();
#ifdef HAVE_ASYNC_SHADERS
			sceKernelUnlockLwMutex(&shd_shark_mutex, 1);
#endif
			int pok = pcopy && pow1_variant_register(s, pcopy);
#if defined(HAVE_SHADER_CACHE) && defined(HAVE_SHADER_PACK)
			uint64_t pow1_alias = s->raw_hash ? (s->raw_hash ^ SHD_STAGE_SALT_POW1) : 0;
			if (pok && s->stage_hash) {
				shd_pack_append_with_alias(vgl_shader_cache_path, s->stage_hash ^ SHD_STAGE_SALT_POW1, pow1_alias, pcopy, psz);
			} else if (s->stage_hash) {
				uint32_t sentinel = SHD_POW1_NONE_MAGIC;
				shd_pack_append_with_alias(vgl_shader_cache_path, s->stage_hash ^ SHD_STAGE_SALT_POW1, pow1_alias, &sentinel, sizeof(sentinel));
			}
#endif
		} else if (s->variant_state < 0 && s->stage_hash) {
#if defined(HAVE_SHADER_CACHE) && defined(HAVE_SHADER_PACK)
			uint64_t pow1_alias = s->raw_hash ? (s->raw_hash ^ SHD_STAGE_SALT_POW1) : 0;
			uint32_t sentinel = SHD_POW1_NONE_MAGIC;
			shd_pack_append_with_alias(vgl_shader_cache_path, s->stage_hash ^ SHD_STAGE_SALT_POW1, pow1_alias, &sentinel, sizeof(sentinel));
#endif
		}
#endif
		return;
	}
#endif

	// Preprocess GLSL upfront (shrinks 75 KB megashaders to ~4.7 KB immediately)
	if (s->is_glsl) {
		if (!glsl_preprocess_shader(s))
			return;
	}

	// If we use VGL_MODE_POSTPONED, we compile shaders in glLinkProgram
	if (s->is_glsl && glsl_sema_mode == VGL_MODE_POSTPONED)
		return;
	
#ifdef HAVE_SHADER_CACHE
	char fname[256];
	uint64_t hash = XXH3_64bits(s->source, s->size);
	uint8_t subdir_hash = hash >> 56;
	int fname_len = sprintf(fname, "%s/%s/%02X/%016llX.gxp", vgl_shader_cache_path, s->type == GL_VERTEX_SHADER ? "v" : "f", subdir_hash, hash);
	SceUID f = sceIoOpen(fname, SCE_O_RDONLY, 0777);
	if (f >= 0 && load_shader_cache(f, s, GL_FALSE))
		return;
#endif

	if (s->is_glsl) {
		if (!glsl_translator_process(s)) return;
	}
	if (!is_shark_online && !start_shader_compiler()) {
		SET_GL_ERROR(GL_INVALID_OPERATION)
	}
	vgl_compile_shader(s, GL_FALSE);
}


/* BioShock's lifecycle: attach one shader per stage, link once, optionally
 * detach/delete both shader names, then keep drawing the linked program.
 * vitaGL's executable still references shader metadata, so detached linked
 * references stay alive until program deletion. They are hidden from queries. */
GLboolean glIsShader(GLuint name) {
    if (name <= ML_SHADER_HANDLE_BASE || name > ML_SHADER_HANDLE_BASE + MAX_CUSTOM_SHADERS)
        return GL_FALSE;
    shader *s = shaders[name - ML_SHADER_HANDLE_BASE - 1];
    if (!s) return GL_FALSE;
    if (!s->dirty) return GL_TRUE;
    for (int i = 0; i < MAX_CUSTOM_PROGRAMS; ++i) {
        program *p = &progs[i];
        if (p->status && ((!p->vertex_detached && attached_vshader(p) == s) ||
                          (!p->fragment_detached && attached_fshader(p) == s))) return GL_TRUE;
    }
    return GL_FALSE;
}

void glDeleteShader(GLuint name) {
    THREAD_SAFE()
    if (!name) return;
    if (!glIsShader(name)) { SET_GL_ERROR(GL_INVALID_VALUE) }
    shader *s = shaders[name - ML_SHADER_HANDLE_BASE - 1];
    if (s->ref_counter > 0) s->dirty = GL_TRUE;
    else release_shader(s);
}

void glDetachShader(GLuint prog, GLuint name) {
    THREAD_SAFE()
    if (!prog || prog > MAX_CUSTOM_PROGRAMS || !progs[prog - 1].status || !glIsShader(name)) {
        SET_GL_ERROR(GL_INVALID_VALUE)
    }
    program *p = &progs[prog - 1];
    shader *s = shaders[name - ML_SHADER_HANDLE_BASE - 1];
    shader **slot;
    GLboolean *detached;
#ifdef HAVE_BIOSHOCK_RENDERER
    if (p->status != PROG_LINKED) coordinate_pair_release(p);
#endif
    if (s == attached_vshader(p) && !p->vertex_detached) {slot=&p->vshader;detached=&p->vertex_detached;}
    else if (s == attached_fshader(p) && !p->fragment_detached) {slot=&p->fshader;detached=&p->fragment_detached;}
    else {SET_GL_ERROR(GL_INVALID_OPERATION)}
    *detached = GL_TRUE;
    if (p->status != PROG_LINKED) {
        *slot = NULL;
        if (--s->ref_counter == 0 && s->dirty) release_shader(s);
    }
}

void glAttachShader(GLuint prog, GLuint name) {
    THREAD_SAFE()
    if (!prog || prog > MAX_CUSTOM_PROGRAMS || !progs[prog - 1].status || !glIsShader(name)) {
        SET_GL_ERROR(GL_INVALID_VALUE)
    }
    program *p = &progs[prog - 1];
    shader *s = shaders[name - ML_SHADER_HANDLE_BASE - 1];
    /* The game creates new program instances; it never edits/relinks one. */
    if (p->status != PROG_UNLINKED) {SET_GL_ERROR(GL_INVALID_OPERATION)}
    shader **slot = s->type == GL_VERTEX_SHADER ? &p->vshader : &p->fshader;
    if (*slot) {SET_GL_ERROR(GL_INVALID_OPERATION)}
    *slot = s;
    ++s->ref_counter;
    if (s->type == GL_VERTEX_SHADER) {
        p->vertex_detached = GL_FALSE;
        if (s->prog && (glsl_sema_mode != VGL_MODE_POSTPONED || !s->is_glsl)) { set_default_attrib_binding(); }
    } else p->fragment_detached = GL_FALSE;
}

void glValidateProgram(GLuint name) {
#ifdef HAVE_BIOSHOCK_RENDERER
    /* A linked program validates only while every active uniform buffer has
     * backing storage; the result is GL_VALIDATE_STATUS and the info log. */
    THREAD_SAFE()
    if (!progs || !name || name > MAX_CUSTOM_PROGRAMS || progs[name - 1].status == PROG_INVALID) {
        if (glIsShader(name)) {SET_GL_ERROR(GL_INVALID_OPERATION)}
        SET_GL_ERROR(GL_INVALID_VALUE)
    }
    program *p = &progs[name - 1];
#ifdef HAVE_ASYNC_SHADERS
    if (p->async_unfinalized)
        shd_async_wait_program(p);
#endif
    p->validation = p->status != PROG_LINKED ? PROG_NOT_VALIDATED :
        (program_uniform_buffers_ready(p) ? PROG_VALIDATED : PROG_UBO_MISSING);
#else
    /* Optional shader-cache warmup validation is explicitly out of scope.
     * Keep the original VitaGL VALIDATE_STATUS query based on link status. */
    (void)name;
#endif
}


void glGetAttachedShaders(GLuint name, GLsizei maxCount, GLsizei *count, GLuint *out) {
    THREAD_SAFE()
    if (!name || name > MAX_CUSTOM_PROGRAMS || !progs[name - 1].status) {SET_GL_ERROR(GL_INVALID_VALUE)}
    if (maxCount < 0) {SET_GL_ERROR(GL_INVALID_VALUE)}
    program *p = &progs[name - 1];
    GLsizei n = 0;
    if (p->vshader && !p->vertex_detached && n < maxCount)
        out[n++] = attached_vshader(p)->slot + 1 + ML_SHADER_HANDLE_BASE;
    if (p->fshader && !p->fragment_detached && n < maxCount)
        out[n++] = attached_fshader(p)->slot + 1 + ML_SHADER_HANDLE_BASE;
    if (count) *count = n;
}

GLuint glCreateProgram(void) {
	if (!ensure_custom_shader_storage())
		return 0;

	// Looking for a free program slot
	GLuint i, j, res = 0xFFFFFFFF;
	for (i = 1; i <= MAX_CUSTOM_PROGRAMS; i++) {
		// Program slot found, reserving and initializing it
		if (!(progs[i - 1].status)) {
			res = i--;
			sceClibMemset(&progs[i], 0, sizeof(program));
			progs[i].status = PROG_UNLINKED;
			progs[i].pos_mvp_word = -2;
			progs[i].pos_lw_word = -1;
			progs[i].pos_vp_word = -1;
			progs[i].pos_mat_bad = 0;
#ifdef HAVE_POW1_VARIANT
			progs[i].env_word = -2;
#endif
#ifdef HAVE_BIOSHOCK_RENDERER
			progs[i].mask_word = -1;
			progs[i].lmask_word = -1;
			progs[i].validation = PROG_NOT_VALIDATED;
			progs[i].public_vshader = NULL;
			progs[i].public_fshader = NULL;
#endif
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
			progs[i].vertex_layout_version = ++vertex_program_layout_current_ver;
#endif
			progs[i].vertex_detached = progs[i].fragment_detached = GL_FALSE;
			progs[i].attr_num = 0;
#ifdef ENABLE_LEGACY_PIPELINE
			progs[i].attr_mode = VGL_ATTRIB_REGULAR;
#endif
			progs[i].attr_idx = 0;
			progs[i].max_frag_texunit_idx = 0;
			progs[i].max_vert_texunit_idx = 0;
#ifdef HAVE_FFP_SHADER_SUPPORT
			for (int j = 0; j < FFP_BINDS_NUM; j++) {
				progs[i].ffp_binds[j] = NULL;
			}
#endif
			progs[i].vshader = NULL;
			progs[i].fshader = NULL;
			progs[i].vert_uniforms = NULL;
			progs[i].frag_uniforms = NULL;
			progs[i].unif_vbuffer = NULL;
			progs[i].unif_fbuffer = NULL;
			progs[i].vert_uniforms_num = 0;
			progs[i].frag_uniforms_num = 0;
			progs[i].vert_ubos = NULL;
			progs[i].frag_ubos = NULL;
			progs[i].attr_highest_idx = 0;
			progs[i].num_glsl_attr = 0;
			progs[i].glsl_attr_map = NULL;
			progs[i].is_fbo_float = 0xFF;
			progs[i].has_texcoord_remap = GL_FALSE;
			for (j = 0; j < 10; j++) {
				progs[i].texcoord_map[j] = (uint8_t)j;
			}
#ifdef HAVE_ASYNC_SHADERS
			progs[i].async_unfinalized = GL_FALSE;
			progs[i].async_vshadow = NULL;
			progs[i].async_fshadow = NULL;
#endif
#ifdef HAVE_ACCURATE_MSAA
			progs[i].msaa_mode = VGL_ACTIVE_MSAA_MODE;
			progs[i].fprog_msaa[0] = NULL;
			progs[i].fprog_msaa[1] = NULL;
			progs[i].fprog_msaa[2] = NULL;
#endif
			for (j = 0; j < VERTEX_ATTRIBS_NUM; j++) {
				progs[i].attr[j].regIndex = 0xDEAD;
			}
			break;
		}
	}
	if (res == 0xFFFFFFFF) {
#ifndef SKIP_ERROR_HANDLING
		vgl_log("%s:%d %s: Out of programs handles. Consider increasing MAX_CUSTOM_PROGRAMS...\n", __FILE__, __LINE__, __func__);
#endif
		return 0;
	}
	return res;
}

GLboolean glIsProgram(GLuint i) {
	if (progs && i && i <= MAX_CUSTOM_PROGRAMS && progs[i - 1].status != PROG_INVALID)
		return GL_TRUE;
	return GL_FALSE;
}

void glGetProgramBinary(GLuint prog, GLsizei bufSize, GLsizei *length, GLenum *binaryFormat, void *binary) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (bufSize < 0) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif

	// Grabbing passed program
	program *p = &progs[prog - 1];
#ifdef HAVE_ASYNC_SHADERS
	if (p->async_unfinalized)
		shd_async_wait_program(p);
#endif

	// Saving info related to bound attributes locations
	GLuint *b = (GLuint *)binary;
	b[0] = p->attr_highest_idx;
	vgl_fast_memcpy(&b[1], p->attr, sizeof(SceGxmVertexAttribute) * VERTEX_ATTRIBS_NUM);
	GLsizei size = sizeof(GLuint) + sizeof(SceGxmVertexAttribute) * VERTEX_ATTRIBS_NUM;
	uint8_t *buf = (uint8_t *)binary + size;

	// Dumping vertex binary
	serialize_shader(&buf[sizeof(uint32_t)], (size_t *)buf, attached_vshader(p), GL_FALSE);

	// Dumping fragment binary
	buf += sizeof(uint32_t) + *(uint32_t *)buf;
	serialize_shader(&buf[sizeof(uint32_t)], (size_t *)buf, attached_fshader(p), GL_FALSE);

	if (length)
		*length = ((uintptr_t)buf - (uintptr_t)binary) + sizeof(uint32_t) + *(uint32_t *)buf;
}

void glProgramBinary(GLuint prog, GLenum binaryFormat, const void *binary, GLsizei length) {
	THREAD_SAFE()

	// Grabbing passed program
	program *p = &progs[prog - 1];
	
	// Restoring bound attributes info
	GLuint *b = (GLuint *)binary;
	p->attr_highest_idx = b[0];
	vgl_fast_memcpy(p->attr, &b[1], sizeof(SceGxmVertexAttribute) * VERTEX_ATTRIBS_NUM);
	GLsizei size = sizeof(GLuint) + sizeof(SceGxmVertexAttribute) * VERTEX_ATTRIBS_NUM;

	// Restoring shaders
	GLuint vs = glCreateShader(GL_CG_VERTEX_SHADER_EXT);
	GLuint fs = glCreateShader(GL_CG_FRAGMENT_SHADER_EXT);
	uint32_t *sizeptr = (uint32_t *)((uint8_t *)binary + size);
	glShaderBinary(1, &vs, 0, &sizeptr[1], sizeptr[0]);
	sizeptr = (uint32_t *)((uint8_t *)binary + size + sizeptr[0] + sizeof(uint32_t));
	glShaderBinary(1, &fs, 0, &sizeptr[1], sizeptr[0]);
	glAttachShader(prog, vs);
	glAttachShader(prog, fs);

	// Linking program and marking for deletion temporary shaders
	glLinkProgram(prog);
	glDeleteShader(vs);
	glDeleteShader(fs);
}

void glDeleteProgram(GLuint prog) {
	THREAD_SAFE()

	if (!progs || !prog || prog > MAX_CUSTOM_PROGRAMS)
		return;

	if (cur_program == prog)
		cur_program = 0;

	// Grabbing passed program
	program *p = &progs[prog - 1];

	// Releasing both vertex and fragment programs from sceGxmShaderPatcher
	if (p->status) {
		sceGxmFinish(gxm_context);
#ifdef HAVE_ACCURATE_MSAA
		for (int m = 0; m < 3; m++) {
			if (p->fprog_msaa[m]) {
				sceGxmShaderPatcherReleaseFragmentProgram(gxm_shader_patcher, p->fprog_msaa[m]);
				p->fprog_msaa[m] = NULL;
			}
		}
		p->fprog = NULL;
#else
		if (p->fprog) {
			sceGxmShaderPatcherReleaseFragmentProgram(gxm_shader_patcher, p->fprog);
			p->fprog = NULL;
		}
#endif
#ifdef HAVE_POW1_VARIANT
		if (p->vfprog) {
			sceGxmShaderPatcherReleaseFragmentProgram(gxm_shader_patcher, p->vfprog);
			p->vfprog = NULL;
		}
		p->v_built = GL_FALSE;
#endif
		p->vprog = NULL;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
		{
			uint32_t set = vertex_layout_set_idx(p);
			for (uint32_t k = 0; k < VERTEX_LAYOUT_CACHE_WAYS; k++) {
				if (vertex_layout_cache[set][k].prog == p)
					vertex_layout_cache[set][k].prog = NULL;
			}
		}
#endif
		if (p->vert_uniforms) {
			vgl_free(p->vert_uniforms);
			if (p->unif_vbuffer) {
				vgl_free(p->unif_vbuffer);
			}
		}
		if (p->frag_uniforms) {
			vgl_free(p->frag_uniforms);
			if (p->unif_fbuffer) {
				vgl_free(p->unif_fbuffer);
			}
		}
		while (p->vert_ubos) {
			ubo *old = p->vert_ubos;
			p->vert_ubos = (ubo *)p->vert_ubos->chain;
			vgl_free(old);
		}
		while (p->frag_ubos) {
			ubo *old = p->frag_ubos;
			p->frag_ubos = (ubo *)p->frag_ubos->chain;
			vgl_free(old);
		}
		if (p->glsl_attr_map) {
			vgl_free(p->glsl_attr_map);
		}
#ifdef HAVE_ASYNC_SHADERS
		if (p->async_vshadow) {
			vgl_free(p->async_vshadow);
			p->async_vshadow = NULL;
		}
		if (p->async_fshadow) {
			vgl_free(p->async_fshadow);
			p->async_fshadow = NULL;
		}
		p->async_unfinalized = GL_FALSE;
#endif

#ifdef HAVE_BIOSHOCK_RENDERER
		coordinate_pair_release(p);
#endif
		// Checking if attached shaders are marked for deletion and should be deleted
		if (p->vshader) {
			p->vshader->ref_counter--;
			if (p->vshader->dirty && p->vshader->ref_counter == 0) {
				release_shader(p->vshader);
			}
		}
		if (p->fshader) {
			p->fshader->ref_counter--;
			if (p->fshader->dirty && p->fshader->ref_counter == 0) {
				release_shader(p->fshader);
			}
		}
		p->vshader = NULL;
		p->fshader = NULL;
	}
	p->status = PROG_INVALID;
#ifdef HAVE_BIOSHOCK_RENDERER
	p->validation = PROG_NOT_VALIDATED;
#endif
}

void glGetProgramInfoLog(GLuint program, GLsizei maxLength, GLsizei *length, GLchar *infoLog) {
	THREAD_SAFE()

#ifdef HAVE_BIOSHOCK_RENDERER
	// The only program log is the reason glValidateProgram refused the program
	if (maxLength < 0) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
	if (!progs || !program || program > MAX_CUSTOM_PROGRAMS || progs[program - 1].status == PROG_INVALID) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
	GLsizei copied = 0;
	if (infoLog && maxLength > 0) {
		if (progs[program - 1].validation == PROG_UBO_MISSING) {
			copied = (GLsizei)sizeof(program_validation_log) - 1;
			if (copied >= maxLength)
				copied = maxLength - 1;
			memcpy(infoLog, program_validation_log, (size_t)copied);
		}
		infoLog[copied] = 0;
	}
	if (length)
		*length = copied;
#else
	if (length)
		*length = 0;
#endif
}

void glGetProgramiv(GLuint progr, GLenum pname, GLint *params) {
	THREAD_SAFE()

	// Grabbing passed program
	program *p = &progs[progr - 1];
	int i, cnt;
	matrix_uniform *m;
	uint32_t *ptr;
	uint32_t dummy;

	switch (pname) {
	case GL_LINK_STATUS:
#ifdef HAVE_BIOSHOCK_RENDERER
		*params = p->status == PROG_LINKED;
		break;
	case GL_VALIDATE_STATUS:
		*params = p->validation == PROG_VALIDATED;
		break;
	case GL_INFO_LOG_LENGTH:
		*params = p->validation == PROG_UBO_MISSING ? (GLint)sizeof(program_validation_log) : 0;
		break;
#else
	case GL_VALIDATE_STATUS:
		*params = p->status == PROG_LINKED;
		break;
	case GL_INFO_LOG_LENGTH:
		*params = 0;
		break;
#endif
	case GL_PROGRAM_BINARY_LENGTH:
#ifdef HAVE_ASYNC_SHADERS
		if (p->async_unfinalized)
			shd_async_wait_program(p);
#endif
		*params = serialized_shader_size(attached_vshader(p), GL_FALSE, &dummy) + serialized_shader_size(attached_fshader(p), GL_FALSE, &dummy) + sizeof(GLuint) * 3 + sizeof(SceGxmVertexAttribute) * VERTEX_ATTRIBS_NUM;
		break;
	case GL_ATTACHED_SHADERS:
		*params = (p->vshader && !p->vertex_detached) + (p->fshader && !p->fragment_detached);
		break;
	case GL_ACTIVE_ATTRIBUTES:
		*params = p->attr_num;
		break;
	case GL_ACTIVE_UNIFORM_MAX_LENGTH:
		i = 0;
		for (int j = 0; j < p->vert_uniforms_num; j++) {
#ifdef HAVE_ASYNC_SHADERS
			const char *un = p->vert_uniforms[j].ptr ? sceGxmProgramParameterGetName(p->vert_uniforms[j].ptr) : p->vert_uniforms[j].async_name;
			GLint arr_sz = p->vert_uniforms[j].ptr ? (GLint)sceGxmProgramParameterGetArraySize(p->vert_uniforms[j].ptr) : (GLint)p->vert_uniforms[j].array_size;
#else
			const char *un = sceGxmProgramParameterGetName(p->vert_uniforms[j].ptr);
			GLint arr_sz = (GLint)sceGxmProgramParameterGetArraySize(p->vert_uniforms[j].ptr);
#endif
			int len = (int)strlen(un) + 1;
#ifdef HAVE_UNIFORM_ARRAY_NAMES
			if (arr_sz > 1 && !strchr(un, '['))
				len += 3;
#else
			(void)arr_sz;
#endif
			if (len > i)
				i = len;
		}
		for (int j = 0; j < p->frag_uniforms_num; j++) {
#ifdef HAVE_ASYNC_SHADERS
			const char *un = p->frag_uniforms[j].ptr ? sceGxmProgramParameterGetName(p->frag_uniforms[j].ptr) : p->frag_uniforms[j].async_name;
			GLint arr_sz = p->frag_uniforms[j].ptr ? (GLint)sceGxmProgramParameterGetArraySize(p->frag_uniforms[j].ptr) : (GLint)p->frag_uniforms[j].array_size;
#else
			const char *un = sceGxmProgramParameterGetName(p->frag_uniforms[j].ptr);
			GLint arr_sz = (GLint)sceGxmProgramParameterGetArraySize(p->frag_uniforms[j].ptr);
#endif
			int len = (int)strlen(un) + 1;
#ifdef HAVE_UNIFORM_ARRAY_NAMES
			if (arr_sz > 1 && !strchr(un, '['))
				len += 3;
#else
			(void)arr_sz;
#endif
			if (len > i)
				i = len;
		}
		*params = i;
		break;
	case GL_ACTIVE_ATTRIBUTE_MAX_LENGTH:
		i = 0;
#ifdef HAVE_ASYNC_SHADERS
		if (p->async_unfinalized && p->vshader && !p->vshader->prog) {
			static shd_decl_info di_buf;
			if (shd_get_stage_decls(p->vshader, &di_buf)) {
				for (uint8_t k = 0; k < di_buf.attrib_count; k++) {
					int len = strlen(di_buf.attribs[k].name) + 1;
					if (len > i)
						i = len;
				}
			}
			*params = i;
			break;
		}
#endif
		cnt = sceGxmProgramGetParameterCount(p->vshader->prog);
		uint32_t *ptr = vglProgramGetParameterBase(p->vshader->prog);
		while (cnt--) {
			SceGxmProgramParameter *param = (SceGxmProgramParameter *)ptr;
			if (sceGxmProgramParameterGetCategory(param) == SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE) {
				int len = strlen(sceGxmProgramParameterGetName(param)) + 1;
				if (len > i)
					i = len;
			}
			ptr += 4;
		}
		*params = i;
		break;
	case GL_ACTIVE_UNIFORMS:
		*params = p->vert_uniforms_num + p->frag_uniforms_num;
		break;
	default:
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, pname)
	}
}

#ifdef HAVE_BIOSHOCK_RENDERER
#include "bone_buffer_metadata.inc"

#endif
void glLinkProgram(GLuint progr) {
#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK enter program=%u\n", (unsigned)progr);
#endif
	THREAD_SAFE()
#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK lock_acquired program=%u\n", (unsigned)progr);
#endif

	// Grabbing passed program
	program *p = &progs[progr - 1];
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	p->vertex_layout_version = ++vertex_program_layout_current_ver;
#endif
#ifdef HAVE_BIOSHOCK_RENDERER
	p->validation = PROG_NOT_VALIDATED;
#endif
    if (!p->vshader || !p->fshader || p->vertex_detached || p->fragment_detached) return;
#ifdef HAVE_ASYNC_SHADERS
	/* Drain finished worker jobs continuously so shd_jobs[] never clogs during LoadMap. */
	shd_async_drain_finished();
	/* Poll or wait for any asynchronously compiling stages. */
	if (p->vshader->async_state == 1 || p->fshader->async_state == 1) {
		static shd_decl_info vd_buf, fd_buf;
		GLboolean have_decls = (vgl_shader_async_mode > 0) &&
		                       shd_get_stage_decls(p->vshader, &vd_buf) &&
		                       shd_get_stage_decls(p->fshader, &fd_buf);
		GLboolean must_sync = !have_decls;
		if (p->vshader->async_state == 1)
			shd_async_consume_shader(p->vshader, must_sync);
		if (p->fshader->async_state == 1)
			shd_async_consume_shader(p->fshader, must_sync);
		if ((p->vshader->async_state == 1 || p->fshader->async_state == 1) && !must_sync) {
			/* Link asynchronously in place using parsed/extracted declarations. */
			if (p->status == PROG_LINKED)
				return;
			const shd_decl_info *vd = &vd_buf;
			const shd_decl_info *fd = &fd_buf;
			p->status = PROG_LINKED;
			p->async_unfinalized = GL_TRUE;
			p->has_texcoord_remap = shd_build_texcoord_map(&p->vshader->semantics, &p->fshader->semantics, p->texcoord_map);

			/* Build permanent fragment uniform array + shadow buffer */
			p->frag_uniforms_num = fd->uniform_count;
			if (p->frag_uniforms_num) {
				p->frag_uniforms = (uniform *)vglCalloc(p->frag_uniforms_num, sizeof(uniform));
				uint32_t fwords = 0;
				for (uint32_t k = 0; k < p->frag_uniforms_num; k++) {
					if (fd->uniforms[k].kind == UNIFORM_DATA)
						fwords += shd_decl_word_count(fd->uniforms[k].comp_count, fd->uniforms[k].mat_rows, fd->uniforms[k].array_size);
				}
				if (fwords)
					p->async_fshadow = vglCalloc(fwords, sizeof(uint32_t));
				uint32_t foff = 0;
				for (uint32_t k = 0; k < p->frag_uniforms_num; k++) {
					uniform *u = &p->frag_uniforms[k];
					const shd_decl_uniform *d = &fd->uniforms[k];
					u->ptr = NULL;
					u->type = (uniform_type)d->kind;
					u->param_type = d->param_type;
					u->comp_count = d->comp_count;
					u->mat_rows = d->mat_rows;
					u->gl_type = d->gl_type;
					u->array_size = d->array_size;
					u->sampler_index = 0;
					strcpy(u->async_name, d->name);
					if (d->kind == UNIFORM_DATA && p->async_fshadow) {
						u->fptr = (uint32_t *)p->async_fshadow + foff;
						foff += shd_decl_word_count(d->comp_count, d->mat_rows, d->array_size);
					}
				}
			}

			/* Build permanent vertex uniform array + shadow buffer (aliasing shared FS names) */
			p->vert_uniforms_num = vd->uniform_count;
			if (p->vert_uniforms_num) {
				p->vert_uniforms = (uniform *)vglCalloc(p->vert_uniforms_num, sizeof(uniform));
				uint32_t vwords = 0;
				for (uint32_t k = 0; k < p->vert_uniforms_num; k++) {
					if (vd->uniforms[k].kind == UNIFORM_DATA)
						vwords += shd_decl_word_count(vd->uniforms[k].comp_count, vd->uniforms[k].mat_rows, vd->uniforms[k].array_size);
				}
				if (vwords)
					p->async_vshadow = vglCalloc(vwords, sizeof(uint32_t));
				uint32_t voff = 0;
				for (uint32_t k = 0; k < p->vert_uniforms_num; k++) {
					uniform *u = &p->vert_uniforms[k];
					const shd_decl_uniform *d = &vd->uniforms[k];
					u->ptr = NULL;
					u->type = (uniform_type)d->kind;
					u->param_type = d->param_type;
					u->comp_count = d->comp_count;
					u->mat_rows = d->mat_rows;
					u->gl_type = d->gl_type;
					u->array_size = d->array_size;
					u->sampler_index = 0;
					strcpy(u->async_name, d->name);
					if (d->kind == UNIFORM_DATA && p->async_vshadow) {
						u->vptr = (uint32_t *)p->async_vshadow + voff;
						voff += shd_decl_word_count(d->comp_count, d->mat_rows, d->array_size);
						for (uint32_t fk = 0; fk < p->frag_uniforms_num; fk++) {
							if (p->frag_uniforms[fk].type == UNIFORM_DATA && !strcmp(p->frag_uniforms[fk].async_name, d->name)) {
								u->fptr = p->frag_uniforms[fk].fptr;
								break;
							}
						}
					}
				}
			}

			/* Assign deterministic GLuint locations to all declared VS attributes */
			if (!p->glsl_attr_map && vd->attrib_count > 0)
				p->glsl_attr_map = vglMalloc(sizeof(attr_mapping) * VERTEX_ATTRIBS_NUM);
			uint32_t used_mask = 0;
			for (int k = 0; k < p->num_glsl_attr; k++) {
				if (p->glsl_attr_map[k].idx < VERTEX_ATTRIBS_NUM)
					used_mask |= (1u << p->glsl_attr_map[k].idx);
			}
			for (uint8_t k = 0; k < vd->attrib_count; k++) {
				GLboolean bound = GL_FALSE;
				for (int m = 0; m < p->num_glsl_attr; m++) {
					if (!strcmp(p->glsl_attr_map[m].name, vd->attribs[k].name)) {
						bound = GL_TRUE;
						break;
					}
				}
				if (!bound && p->glsl_attr_map && p->num_glsl_attr < VERTEX_ATTRIBS_NUM) {
					uint32_t loc = 0;
					while (loc < VERTEX_ATTRIBS_NUM && (used_mask & (1u << loc)))
						loc++;
					if (loc < VERTEX_ATTRIBS_NUM) {
						used_mask |= (1u << loc);
						p->glsl_attr_map[p->num_glsl_attr].idx = loc;
						strcpy(p->glsl_attr_map[p->num_glsl_attr].name, vd->attribs[k].name);
						p->num_glsl_attr++;
					}
				}
			}
			p->attr_num = vd->attrib_count;
			return;
		}
		/* Both stages just finished from worker before link: bind attributes now. */
		if (p->vshader->prog && p->attr_highest_idx == 0) {
			set_default_attrib_binding();
			apply_deferred_attrib_map(p);
		}
	}
#endif
#ifndef SKIP_ERROR_HANDLING
	if (glsl_sema_mode == VGL_MODE_POSTPONED) {
		if (!(p->fshader->prog || (p->fshader->is_glsl && p->fshader->source)) || !(p->vshader->prog || (p->vshader->is_glsl && p->vshader->source))) {
			vgl_log("%s:%d: %s: %s shader is missing.\n", __FILE__, __LINE__, __func__, (p->fshader->prog || (p->fshader->is_glsl && p->fshader->source)) ? "vertex" : "fragment");
			return;
		}
	} else {
		if (!p->fshader->prog || !p->vshader->prog) {
			vgl_log("%s:%d: %s: %s shader is missing.\n", __FILE__, __LINE__, __func__, p->fshader->prog ? "vertex" : "fragment");
			return;
		}
	}
#endif

	if (p->vshader->prog && p->fshader->prog && p->attr_highest_idx == 0) {
		set_default_attrib_binding();
		apply_deferred_attrib_map(p);
	}

	// With VGL_MODE_POSTPONED we perform shaders translation+compilation and attributes binding prior actual program linking
	if (glsl_sema_mode == VGL_MODE_POSTPONED && (p->vshader->is_glsl || p->fshader->is_glsl)) {
		glsl_sema_mode = VGL_MODE_SHADER_PAIR;
#ifdef HAVE_SHADER_CACHE
		char frag_fname[256], vert_fname[256];
#ifdef HAVE_POW1_VARIANT
		char pow1_fname[256];
		pow1_fname[0] = 0;
#endif
		int fname_len;
		char *fname;
		if (!p->vshader->prog) {
			uint64_t hash = XXH3_64bits(p->vshader->source, p->vshader->size);
			uint8_t subdir_hash = hash >> 56;
			fname_len = sprintf(vert_fname, "%s/v/%02X/%016llX.gxp", vgl_shader_cache_path, subdir_hash, hash);
#ifdef HAVE_LINK_TRACE
			sceClibPrintf("VGL_LINK vertex_cache_open_begin program=%u\n", (unsigned)progr);
#endif
			SceUID f = sceIoOpen(vert_fname, SCE_O_RDONLY, 0777);
#ifdef HAVE_LINK_TRACE
			sceClibPrintf("VGL_LINK vertex_cache_open_end program=%u fd=%d\n", (unsigned)progr, (int)f);
			if (f >= 0) {
				sceClibPrintf("VGL_LINK vertex_cache_load_begin program=%u\n", (unsigned)progr);
#else
			if (f >= 0)
#endif
				load_shader_cache(f, p->vshader, GL_TRUE);
#ifdef HAVE_LINK_TRACE
				sceClibPrintf("VGL_LINK vertex_cache_load_end program=%u shader=%08X\n",
					(unsigned)progr, (unsigned)(uintptr_t)p->vshader->prog);
			}
#endif
		}
		if (!p->fshader->prog) {
			uint64_t hash = XXH3_64bits(p->fshader->source, p->fshader->size);
			uint8_t subdir_hash = hash >> 56;
			fname_len = sprintf(frag_fname, "%s/f/%02X/%016llX.gxp", vgl_shader_cache_path, subdir_hash, hash);
#ifdef HAVE_POW1_VARIANT
			sprintf(pow1_fname, "%s/f/%02X/%016llX.p1", vgl_shader_cache_path, subdir_hash, hash);
#endif
#ifdef HAVE_LINK_TRACE
			sceClibPrintf("VGL_LINK fragment_cache_open_begin program=%u\n", (unsigned)progr);
#endif
			SceUID f = sceIoOpen(frag_fname, SCE_O_RDONLY, 0777);
#ifdef HAVE_LINK_TRACE
			sceClibPrintf("VGL_LINK fragment_cache_open_end program=%u fd=%d\n", (unsigned)progr, (int)f);
			if (f >= 0) {
				sceClibPrintf("VGL_LINK fragment_cache_load_begin program=%u\n", (unsigned)progr);
#else
			if (f >= 0)
#endif
				load_shader_cache(f, p->fshader, GL_TRUE);
#ifdef HAVE_POW1_VARIANT
			if (p->fshader->prog && p->fshader->variant_state == 0)
				pow1_variant_load(p->fshader, pow1_fname);
#endif
#ifdef HAVE_LINK_TRACE
				sceClibPrintf("VGL_LINK fragment_cache_load_end program=%u shader=%08X\n",
					(unsigned)progr, (unsigned)(uintptr_t)p->fshader->prog);
			}
#endif
		}
#endif
		if (!p->vshader->prog || !p->fshader->prog) {
			if (p->vshader->is_glsl || p->fshader->is_glsl) {
#ifdef HAVE_LINK_TRACE
				sceClibPrintf("VGL_LINK translate_begin program=%u\n", (unsigned)progr);
#endif
				if (!glsl_translator_set_process(p->vshader, p->fshader)) {
					glsl_sema_mode = VGL_MODE_POSTPONED;
					return;
				}
#ifdef HAVE_LINK_TRACE
				sceClibPrintf("VGL_LINK translate_end program=%u\n", (unsigned)progr);
#endif
			}
			if (!p->vshader->prog) {
#ifdef HAVE_SHADER_CACHE
				fname = vert_fname;
#endif
#ifdef HAVE_LINK_TRACE
				vgl_link_trace_dump_source("ux0:data/vgl_link_vertex.cg.log", "vertex", p->vshader);
				sceClibPrintf("VGL_LINK vertex_compile_begin program=%u size=%u\n",
					(unsigned)progr, (unsigned)p->vshader->size);
#endif
				vgl_compile_shader(p->vshader, GL_TRUE);
#ifdef HAVE_LINK_TRACE
				sceClibPrintf("VGL_LINK vertex_compile_end program=%u shader=%08X size=%u\n",
					(unsigned)progr, (unsigned)(uintptr_t)p->vshader->prog, (unsigned)p->vshader->size);
#endif
			}
			if (!p->fshader->prog) {
#ifdef HAVE_SHADER_CACHE
				fname = frag_fname;
#endif
#ifdef HAVE_LINK_TRACE
					vgl_link_trace_dump_source("ux0:data/vgl_link_fragment.cg.log", "fragment", p->fshader);
					sceClibPrintf("VGL_LINK fragment_compile_begin program=%u size=%u\n",
						(unsigned)progr, (unsigned)p->fshader->size);
#endif
#ifdef HAVE_POW1_VARIANT
					char *pow1_text = pow1_variant_text(p->fshader);
#endif
					vgl_compile_shader(p->fshader, GL_TRUE);
#ifdef HAVE_POW1_VARIANT
#ifdef HAVE_SHADER_CACHE
					pow1_variant_compile(p->fshader, pow1_text, pow1_fname[0] ? pow1_fname : NULL);
#else
					pow1_variant_compile(p->fshader, pow1_text, NULL);
#endif
#endif
#ifdef HAVE_LINK_TRACE
					sceClibPrintf("VGL_LINK fragment_compile_end program=%u shader=%08X size=%u\n",
						(unsigned)progr, (unsigned)(uintptr_t)p->fshader->prog, (unsigned)p->fshader->size);
#endif
				}
			}
			if (!p->vshader->prog || !p->fshader->prog) {
				glsl_sema_mode = VGL_MODE_POSTPONED;
				return;
			}

#ifdef HAVE_LINK_TRACE
		sceClibPrintf("VGL_LINK attributes_begin program=%u\n", (unsigned)progr);
		// Setting progressive default attribute bindings
#else
			// Setting progressive default attribute bindings
#endif
		set_default_attrib_binding();
		apply_deferred_attrib_map(p);
#ifdef HAVE_LINK_TRACE
		sceClibPrintf("VGL_LINK attributes_end program=%u count=%u\n",
			(unsigned)progr, (unsigned)p->attr_highest_idx);
#endif
		glsl_sema_mode = VGL_MODE_POSTPONED;
	}

	if (p->status == PROG_LINKED) {
		vgl_log("%s:%d: %s: A program has been re-linked. vitaGL doesn't support re-linking, glitches may happen.\n", __FILE__, __LINE__, __func__);
		return;
	}
#ifdef HAVE_BIOSHOCK_RENDERER
	// Both stages are compiled: substitute a pair the loader knows, then give
	// the vertex program that will run its bone palette block
	unsigned water_family = coordinate_pair_prepare(p);
	if (!ml_bioshock_bone_buffer_metadata(p->vshader)) {
		coordinate_pair_release(p);
		return;
	}
#ifdef HAVE_ASYNC_SHADERS
	p->has_texcoord_remap = water_family ? GL_FALSE : shd_build_texcoord_map(&p->vshader->semantics, &p->fshader->semantics, p->texcoord_map);
#endif
#elif defined(HAVE_ASYNC_SHADERS)
	p->has_texcoord_remap = shd_build_texcoord_map(&p->vshader->semantics, &p->fshader->semantics, p->texcoord_map);
#endif
	p->status = PROG_LINKED;
#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK metadata_begin program=%u vertex=%08X fragment=%08X\n",
		(unsigned)progr, (unsigned)(uintptr_t)p->vshader->prog, (unsigned)(uintptr_t)p->fshader->prog);
#endif
	
	// Set up uniform buffers
	if (p->vshader->unif_buf_size) {
		p->unif_vbuffer = vglCalloc(1, p->vshader->unif_buf_size);
	}
	if (p->fshader->unif_buf_size) {
		p->unif_fbuffer = vglCalloc(1, p->fshader->unif_buf_size);
	}
#ifdef HAVE_BIOSHOCK_RENDERER
	link_lightmap_mask(p);
	link_lightmap_zero_masks(p);
#endif
#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK uniform_buffers_end program=%u vertex=%u fragment=%u\n",
		(unsigned)progr, (unsigned)p->vshader->unif_buf_size, (unsigned)p->fshader->unif_buf_size);
#endif

	// Analyzing fragment shader
	uint32_t i, cnt, j;
	for (i = 0; i < TEXTURE_IMAGE_UNITS_NUM; i++) {
		p->frag_texunits[i] = GL_FALSE;
		p->vert_texunits[i] = GL_FALSE;
	}
	cnt = sceGxmProgramGetParameterCount(p->fshader->prog);
#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK fragment_parameter_count program=%u count=%u\n",
		(unsigned)progr, (unsigned)cnt);
#endif
	uint32_t *_ptr = vglProgramGetParameterBase(p->fshader->prog);
	uint32_t *ptr = _ptr;
	for (i = 0; i < cnt; i++) {
		SceGxmProgramParameter *param = (SceGxmProgramParameter *)ptr;
		SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(param);
		if (cat == SCE_GXM_PARAMETER_CATEGORY_SAMPLER || (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM && sceGxmProgramParameterGetContainerIndex(param) == UBOS_NUM)) {
			p->frag_uniforms_num++;
		} else if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM_BUFFER) {
			ubo *u = (ubo *)vglMalloc(sizeof(ubo));
			u->chain = p->frag_ubos;
			u->idx = sceGxmProgramParameterGetResourceIndex(param);
			u->ptr = (const SceGxmProgramParameter *)get_block_details(p->fshader->unif_blk, u->idx);
			u->bind = 0;
			u->alias = NULL;
			p->frag_ubos = u;
		}
		ptr += 4;
	}
	if (p->frag_uniforms_num) {
		p->frag_uniforms = (uniform *)vglMalloc(sizeof(uniform) * p->frag_uniforms_num);
		ptr = _ptr;
		j = 0;
		for (i = 0; i < cnt; i++) {
			SceGxmProgramParameter *param = (SceGxmProgramParameter *)ptr;
			SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(param);
			if (cat == SCE_GXM_PARAMETER_CATEGORY_SAMPLER) {
				uint8_t texunit_idx = sceGxmProgramParameterGetResourceIndex(param) + 1;
				if (p->max_frag_texunit_idx < texunit_idx)
					p->max_frag_texunit_idx = texunit_idx;
				uniform *u = &p->frag_uniforms[j++];
				u->ptr = param;
				u->type = sceGxmProgramParameterIsSamplerCube(param) ? UNIFORM_CUBE_SAMPLER : UNIFORM_SAMPLER;
				u->param_type = SCE_GXM_PARAMETER_TYPE_S32;
				u->sampler_index = 0;
				p->frag_texunits[texunit_idx - 1] = u;
#ifdef HAVE_GLSL_TEXTURE_SIZE
				u->sampler = NULL;
				const char *pname = sceGxmProgramParameterGetName(param);
				for (uint8_t i = 0; i < p->fshader->sized_samplers_num; i++) {
					if (!strcmp(pname, p->fshader->sized_samplers[i].name)) {
						char smp[16];
						sprintf(smp, "vgl_smp%u", i);
						// If the linked uniform is missing, textureSize usage has been stripped out
						if (sceGxmProgramFindParameterByName(p->fshader->prog, smp))
							u->sampler = &p->fshader->sized_samplers[i];
						break;
					}
				}
#endif
			} else if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM && sceGxmProgramParameterGetContainerIndex(param) == UBOS_NUM) {
				uniform *u = &p->frag_uniforms[j++];
				u->ptr = param;
				u->vptr = NULL;
				u->fptr = (uint8_t *)p->unif_fbuffer + sceGxmProgramParameterGetResourceIndex(param) * 4;
				u->type = UNIFORM_DATA;
				u->param_type = (uint8_t)sceGxmProgramParameterGetType(param);
#ifdef HAVE_GLSL_TEXTURE_SIZE
				u->sampler = NULL;
				const char *pname = sceGxmProgramParameterGetName(param);
				for (uint8_t i = 0; i < p->fshader->sized_samplers_num; i++) {
					char smp[16];
					sprintf(smp, "vgl_smp%u", i);
					if (!strcmp(pname, smp)) {
						u->sampler = &p->fshader->sized_samplers[i];
						break;
					}
				}
#endif
			}
			ptr += 4;
		}
#ifdef HAVE_GLSL_TEXTURE_SIZE
		// Assign to every sampler uniform the uniform buffer ptr of the equivalent data uniform
		for (int i = 0; i < p->frag_uniforms_num; i++) {
			uniform *u1 = &p->frag_uniforms[i];
			if (u1->sampler && u1->type != UNIFORM_DATA) {
				for (int j = 0; j < p->frag_uniforms_num; j++) {
					uniform *u2 = &p->frag_uniforms[j];
					if (u2->sampler == u1->sampler && u2->type == UNIFORM_DATA) {
						u1->fptr = u2->fptr;
						break;
					}
				}
			}
		}
#endif
#ifdef HAVE_FFP_SHADER_SUPPORT
		for (int i = 0; i < FFP_BINDS_NUM; i++) {
			SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(p->fshader->prog, ffp_bind_names[i]);
			if (param) {
				for (int j = 0; j < p->frag_uniforms_num; j++) {
					if (p->frag_uniforms[j].ptr == param) {
						p->ffp_binds[i] = &p->frag_uniforms[j];
						break;
					}
				}
			}
		}
#endif
	}

#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK fragment_metadata_end program=%u uniforms=%u\n",
		(unsigned)progr, (unsigned)p->frag_uniforms_num);

#endif
	// Analyzing vertex shader
	cnt = sceGxmProgramGetParameterCount(p->vshader->prog);
#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK vertex_parameter_count program=%u count=%u\n",
		(unsigned)progr, (unsigned)cnt);
#endif
	_ptr = vglProgramGetParameterBase(p->vshader->prog);
	ptr = _ptr;
	for (i = 0; i < cnt; i++) {
		SceGxmProgramParameter *param = (SceGxmProgramParameter *)ptr;
		SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(param);
		if (cat == SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE) {
			p->attr_num++;
		} else if (cat == SCE_GXM_PARAMETER_CATEGORY_SAMPLER || (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM && sceGxmProgramParameterGetContainerIndex(param) == UBOS_NUM)) {
			p->vert_uniforms_num++;
		} else if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM_BUFFER) {
			ubo *u = (ubo *)vglMalloc(sizeof(ubo));
			u->chain = p->vert_ubos;
			u->idx = sceGxmProgramParameterGetResourceIndex(param);
			u->ptr = (const SceGxmProgramParameter *)get_block_details(p->vshader->unif_blk, u->idx);
			u->bind = 0;
			u->alias = has_block_alias(p->frag_ubos, ((block_uniform *)u->ptr)->name);
			p->vert_ubos = u;
		}
		ptr += 4;
	}
	if (p->vert_uniforms_num) {
		p->vert_uniforms = (uniform *)vglMalloc(sizeof(uniform) * p->vert_uniforms_num);
		j = 0;
		ptr = _ptr;
		for (i = 0; i < cnt; i++) {
			SceGxmProgramParameter *param = (SceGxmProgramParameter *)ptr;
			SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(param);
			if (cat == SCE_GXM_PARAMETER_CATEGORY_SAMPLER) {
				uint8_t texunit_idx = sceGxmProgramParameterGetResourceIndex(param) + 1;
				if (p->max_vert_texunit_idx < texunit_idx)
					p->max_vert_texunit_idx = texunit_idx;
				uniform *u = &p->vert_uniforms[j++];
				u->ptr = param;
				u->type = sceGxmProgramParameterIsSamplerCube(param) ? UNIFORM_CUBE_SAMPLER : UNIFORM_SAMPLER;
				u->param_type = SCE_GXM_PARAMETER_TYPE_S32;
				u->sampler_index = 0;
				p->vert_texunits[texunit_idx - 1] = u;
			} else if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM && sceGxmProgramParameterGetContainerIndex(param) == UBOS_NUM) {
				uniform *u = &p->vert_uniforms[j++];
				u->ptr = param;
				u->type = UNIFORM_DATA;
				u->param_type = (uint8_t)sceGxmProgramParameterGetType(param);
				u->vptr = (uint8_t *)p->unif_vbuffer + sceGxmProgramParameterGetResourceIndex(param) * 4;
				u->fptr = get_uniform_alias_data_ptr(p->frag_uniforms, p->frag_uniforms_num, sceGxmProgramParameterGetName(param));
			}
			ptr += 4;
		}
#ifdef HAVE_FFP_SHADER_SUPPORT
		for (int i = 0; i < FFP_BINDS_NUM; i++) {
			SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(p->vshader->prog, ffp_bind_names[i]);
			if (param) {
				for (int j = 0; j < p->vert_uniforms_num; j++) {
					if (p->vert_uniforms[j].ptr == param) {
						p->ffp_binds[i] = &p->vert_uniforms[j];
						break;
					}
				}
			}
		}
#endif
	}

#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK vertex_metadata_end program=%u uniforms=%u attributes=%u\n",
		(unsigned)progr, (unsigned)p->vert_uniforms_num, (unsigned)p->attr_num);

#endif
#ifdef ENABLE_LEGACY_PIPELINE
	// Creating fragment and vertex program via sceGxmShaderPatcher if using vgl* draw pipeline
	if (p->attr_mode != VGL_ATTRIB_REGULAR) {
		patch_vertex_program(p->vshader->id, p->attr, p->attr_num,
			p->stream, p->attr_mode == VGL_ATTRIB_UNPACKED ? p->attr_num : 1, &p->vprog);
		patch_fragment_program_gles(p->fshader->id, is_fbo_float ? SCE_GXM_OUTPUT_REGISTER_FORMAT_HALF4 : SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, VGL_ACTIVE_MSAA_MODE, &blend_info.info, (SceGxmProgram *)p->vshader->prog, p->has_texcoord_remap ? p->texcoord_map : NULL, &p->fprog);
		p->is_fbo_float = is_fbo_float;
#ifdef HAVE_ACCURATE_MSAA
		p->msaa_mode = VGL_ACTIVE_MSAA_MODE;
		p->fprog_msaa[0] = p->fprog_msaa[1] = p->fprog_msaa[2] = NULL;
		p->fprog_msaa[VGL_ACTIVE_MSAA_MODE] = p->fprog;
#endif

		// Populating current blend settings
		p->blend_info.raw = blend_info.raw;
	} else
#endif
	{
		// Checking if bound attributes are aligned
		p->has_unaligned_attrs = GL_FALSE;
#ifdef HAVE_CLUSTER_CULL
		p->io_cull = 0;
#endif
		p->pos_mvp_word = -2;
		p->pos_lw_word = -1;
		p->pos_vp_word = -1;
		p->pos_mat_bad = 0;
#ifdef HAVE_POW1_VARIANT
		p->env_word = -2;
		p->v_built = GL_FALSE;
#endif

		for (i = 0; i < p->attr_num; i++) {
			p->attr_map[i] = i;
			if (p->attr[i].regIndex == 0xDEAD) {
				p->has_unaligned_attrs = GL_TRUE;
				break;
			}
		}

		// Fixing attributes mapping cache if in presence of unaligned attributes
		if (p->has_unaligned_attrs) {
			int j = 0;
			for (i = 0; i < p->attr_highest_idx; i++) {
				if (p->attr[i].regIndex != 0xDEAD) {
					p->attr_map[j] = i;
					j++;
				}
			}
		}
	}
#ifdef HAVE_LINK_TRACE
	sceClibPrintf("VGL_LINK metadata_end program=%u\n", (unsigned)progr);
	sceClibPrintf("VGL_LINK end program=%u status=%d\n", (unsigned)progr, (int)p->status);
#endif
}

void glUseProgram(GLuint prog) {
	THREAD_SAFE()
	if (prog) {
		if (prog > MAX_CUSTOM_PROGRAMS || progs[prog - 1].status == PROG_INVALID) {
			SET_GL_ERROR_WITH_VALUE(glIsShader(prog) ? GL_INVALID_OPERATION : GL_INVALID_VALUE, prog)
		}
		program *p = &progs[prog - 1];
		if (p->status != PROG_LINKED || !p->vshader || !p->fshader ||
#ifdef HAVE_ASYNC_SHADERS
		    (!p->async_unfinalized && (!p->vshader->prog || !p->fshader->prog))) {
#else
		    !p->vshader->prog || !p->fshader->prog) {
#endif
			SET_GL_ERROR_WITH_VALUE(GL_INVALID_OPERATION, prog)
		}
	}

	if (cur_program == prog) {
		return;
	}

	// Setting current custom program to passed program
	cur_program = prog;
	dirty_shader_frag_unifs = GL_TRUE;
	dirty_shader_vert_unifs = GL_TRUE;
	dirty_vert_unifs = 0xFFFF;
	dirty_frag_unifs = 0xFFFFFFFF;
}

GLuint glGetUniformBlockIndex(GLuint prog, const GLchar *uniformBlockName) {
	// Grabbing passed program
	program *p = &progs[prog - 1];

	// Getting the desired location
	ubo *j = p->vert_ubos;
	while (j) {
		block_uniform *b = (block_uniform *)j->ptr;
		if (!strcmp(b->name, uniformBlockName))
			return j->alias ? (GLuint)j->alias : (GLuint)j;
		j = j->chain;
	}
	j = p->frag_ubos;
	while (j) {
		block_uniform *b = (block_uniform *)j->ptr;
		if (!strcmp(b->name, uniformBlockName))
			return (GLuint)j;
		j = j->chain;
	}

	return GL_INVALID_INDEX;
}

void glUniformBlockBinding(GLuint prog, GLuint uniformBlockIndex, GLuint uniformBlockBinding) {
	THREAD_SAFE()

	ubo *u = (ubo *)uniformBlockIndex;
	u->bind = uniformBlockBinding;
}

GLint glGetUniformLocation(GLuint prog, const GLchar *name) {
	if (!prog || prog > MAX_CUSTOM_PROGRAMS || progs[prog - 1].status == PROG_INVALID) {
		SET_GL_ERROR_WITH_RET_AND_VALUE(glIsShader(prog) ? GL_INVALID_OPERATION : GL_INVALID_VALUE, -1, prog)
	}

	// Grabbing passed program
	program *p = &progs[prog - 1];
	/* Failed compilation/linking leaves no executable for SDK reflection. */
	if (p->status != PROG_LINKED || !p->vshader || !p->fshader ||
#ifdef HAVE_ASYNC_SHADERS
	    (!p->async_unfinalized && (!p->vshader->prog || !p->fshader->prog))) {
#else
	    !p->vshader->prog || !p->fshader->prog) {
#endif
		SET_GL_ERROR_WITH_RET_AND_VALUE(GL_INVALID_OPERATION, -1, prog)
	}


	// texture, sampler and matrix are reserved keywords in CG but are not in GLSL
	if (!strcmp(name, "texture"))
		name = "vgl_tex";
	else if (!strcmp(name, "Texture"))
		name = "Vgl_tex";
	else if (!strcmp(name, "matrix"))
		name = "_matrix";
	else if (!strcmp(name, "Matrix"))
		name = "_Matrix";
	else if (!strcmp(name, "sampler"))
		name = "_sampler";

#ifdef STRICT_UNIFORMS_COMPLIANCE
	int index = 0;
	char tmp[64];
	char *start = strstr(name, "[");
	if (start) {
		strcpy(tmp, name);
		start = tmp + (start - name);
		name = tmp;
		char *end = strstr(start + 1, "]");
		start[0] = end[0] = 0;
		index = atoi(start + 1);
	}

	uniform_location ret;
#endif
#ifdef HAVE_ASYNC_SHADERS
	if (p->async_unfinalized) {
		char lookup_name[64];
		const char *br = strchr(name, '[');
		if (br) {
#ifndef STRICT_UNIFORMS_COMPLIANCE
			if (atoi(br + 1) != 0)
				return -1;
#endif
			size_t n = (size_t)(br - name);
			if (n >= sizeof(lookup_name)) n = sizeof(lookup_name) - 1;
			memcpy(lookup_name, name, n);
			lookup_name[n] = 0;
		} else {
			strncpy(lookup_name, name, sizeof(lookup_name) - 1);
			lookup_name[sizeof(lookup_name) - 1] = 0;
		}
		for (uint32_t i = 0; i < p->vert_uniforms_num; i++) {
			if (!strcmp(p->vert_uniforms[i].async_name, lookup_name)) {
#ifdef STRICT_UNIFORMS_COMPLIANCE
				ret.is_vertex = GL_TRUE;
				ret.offset = index;
				ret.zero = 0;
				ret.program_idx = prog - 1;
				ret.uniform_idx = i;
				return ret.raw;
#else
				return -((GLint)&p->vert_uniforms[i]);
#endif
			}
		}
		for (uint32_t i = 0; i < p->frag_uniforms_num; i++) {
			if (!strcmp(p->frag_uniforms[i].async_name, lookup_name)) {
#ifdef STRICT_UNIFORMS_COMPLIANCE
				ret.is_vertex = GL_FALSE;
				ret.offset = index;
				ret.zero = 0;
				ret.program_idx = prog - 1;
				ret.uniform_idx = i;
				return ret.raw;
#else
				return -((GLint)&p->frag_uniforms[i]);
#endif
			}
		}
		return -1;
	}
#endif
	// Checking if parameter is a vertex or fragment related one
	uniform *j;
	uint32_t cnt;
	const SceGxmProgramParameter *u = sceGxmProgramFindParameterByName(p->vshader->prog, name);
	if (u == NULL) {
		u = sceGxmProgramFindParameterByName(p->fshader->prog, name);
		if (u == NULL) {
			return -1;
		} else {
			j = p->frag_uniforms;
			cnt = p->frag_uniforms_num;
#ifdef STRICT_UNIFORMS_COMPLIANCE
			ret.is_vertex = GL_FALSE;
#endif
		}
	} else {
		j = p->vert_uniforms;
		cnt = p->vert_uniforms_num;
#ifdef STRICT_UNIFORMS_COMPLIANCE
		ret.is_vertex = GL_TRUE;
#endif
	}

	// Getting the desired location
	for (uint32_t i = 0; i < cnt; i++) {
		if (j[i].ptr == u) {
#ifdef STRICT_UNIFORMS_COMPLIANCE			
			ret.offset = index;
			ret.zero = 0;
			ret.program_idx = prog - 1;
			ret.uniform_idx = i;
			return ret.raw;
#else
			return -((GLint)&j[i]);
#endif
		}
	}

	return -1;
}

#define vgl_fill_uniform_data(p, type, size, count) { \
	const SceGxmParameterType dst_type = (SceGxmParameterType)u->param_type; \
	if (count == 1 && size >= 1 && size <= 4 && offs == 0 && (type == SCE_GXM_PARAMETER_TYPE_F32 || type == SCE_GXM_PARAMETER_TYPE_S32)) { \
		if (dst_type == type) { \
			if (u->vptr) { \
				uint32_t *vp = (uint32_t *)u->vptr; \
				const uint32_t *sp = (const uint32_t *)p; \
				int diff = (vp[0] != sp[0]); \
				if (size > 1) diff |= (vp[1] != sp[1]); \
				if (size > 2) diff |= (vp[2] != sp[2]); \
				if (size > 3) diff |= (vp[3] != sp[3]); \
				if (diff) { \
					__builtin_memcpy(u->vptr, p, size * sizeof(uint32_t)); \
					dirty_shader_vert_unifs = GL_TRUE; \
				} \
			} \
			if (u->fptr) { \
				uint32_t *fp = (uint32_t *)u->fptr; \
				const uint32_t *sp = (const uint32_t *)p; \
				int diff = (fp[0] != sp[0]); \
				if (size > 1) diff |= (fp[1] != sp[1]); \
				if (size > 2) diff |= (fp[2] != sp[2]); \
				if (size > 3) diff |= (fp[3] != sp[3]); \
				if (diff) { \
					__builtin_memcpy(u->fptr, p, size * sizeof(uint32_t)); \
					dirty_shader_frag_unifs = GL_TRUE; \
				} \
			} \
		} else { \
			if (u->vptr) { \
				vglSetUniformData(u->vptr, dst_type, offs, count, size, p, type); \
				dirty_shader_vert_unifs = GL_TRUE; \
			} \
			if (u->fptr) { \
				vglSetUniformData(u->fptr, dst_type, offs, count, size, p, type); \
				dirty_shader_frag_unifs = GL_TRUE; \
			} \
		} \
	} else { \
		if (u->vptr) { \
			vglSetUniformData(u->vptr, dst_type, offs, count, size, p, type); \
			dirty_shader_vert_unifs = GL_TRUE; \
		} \
		if (u->fptr) { \
			vglSetUniformData(u->fptr, dst_type, offs, count, size, p, type); \
			dirty_shader_frag_unifs = GL_TRUE; \
		} \
	} \
}

inline void glUniform1i(GLint location, GLint v0) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	if (u->type != UNIFORM_DATA) { // Sampler
		u->sampler_index = v0;
	} else { // Regular Uniform
		vgl_fill_uniform_data(&v0, SCE_GXM_PARAMETER_TYPE_S32, 1, 1)
	}
}

void glProgramUniform1i(GLuint prog, GLint location, GLint v0) {
	glUniform1i(location, v0);
}

inline void glUniform1iv(GLint location, GLsizei count, const GLint *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);
	
	// Setting passed value to desired uniform
	if (u->type != UNIFORM_DATA) { // Sampler
		u->sampler_index = value[0];
	} else { // Regular Uniform
		vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_S32, 1, count)
	}
}

void glProgramUniform1iv(GLuint prog, GLint location, GLsizei count, const GLint *value) {
	glUniform1iv(location, count, value);
}

inline void glUniform1f(GLint location, GLfloat v0) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);
	
	// Setting passed value to desired uniform
	vgl_fill_uniform_data(&v0, SCE_GXM_PARAMETER_TYPE_F32, 1, 1)
}

void glProgramUniform1f(GLuint prog, GLint location, GLfloat v0) {
	glUniform1f(location, v0);
}

inline void glUniform1fv(GLint location, GLsizei count, const GLfloat *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_F32, 1, count)
}

void glProgramUniform1fv(GLuint prog, GLint location, GLsizei count, const GLfloat *value) {
	glUniform1fv(location, count, value);
}

inline void glUniform2i(GLint location, GLint v0, GLint v1) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	GLint src[2] = {v0, v1};
	vgl_fill_uniform_data(src, SCE_GXM_PARAMETER_TYPE_S32, 2, 1)
}

void glProgramUniform2i(GLuint prog, GLint location, GLint v0, GLint v1) {
	glUniform2i(location, v0, v1);
}

inline void glUniform2iv(GLint location, GLsizei count, const GLint *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_S32, 2, count)
}

void glProgramUniform2iv(GLuint prog, GLint location, GLsizei count, const GLint *value) {
	glUniform2iv(location, count, value);
}

inline void glUniform2f(GLint location, GLfloat v0, GLfloat v1) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	GLfloat src[2] = {v0, v1};
	vgl_fill_uniform_data(src, SCE_GXM_PARAMETER_TYPE_F32, 2, 1)
}

void glProgramUniform2f(GLuint prog, GLint location, GLfloat v0, GLfloat v1) {
	glUniform2f(location, v0, v1);
}

inline void glUniform2fv(GLint location, GLsizei count, const GLfloat *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_F32, 2, count)
}

void glProgramUniform2fv(GLuint prog, GLint location, GLsizei count, const GLfloat *value) {
	glUniform2fv(location, count, value);
}

inline void glUniform3i(GLint location, GLint v0, GLint v1, GLint v2) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	GLint src[3] = {v0, v1, v2};
	vgl_fill_uniform_data(src, SCE_GXM_PARAMETER_TYPE_S32, 3, 1)
}

void glProgramUniform3i(GLuint prog, GLint location, GLint v0, GLint v1, GLint v2) {
	glUniform3i(location, v0, v1, v2);
}

inline void glUniform3iv(GLint location, GLsizei count, const GLint *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_S32, 3, count)
}

void glProgramUniform3iv(GLuint prog, GLint location, GLsizei count, const GLint *value) {
	glUniform3iv(location, count, value);
}

inline void glUniform3f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	GLfloat src[3] = {v0, v1, v2};
	vgl_fill_uniform_data(src, SCE_GXM_PARAMETER_TYPE_F32, 3, 1)
}

void glProgramUniform3f(GLuint prog, GLint location, GLfloat v0, GLfloat v1, GLfloat v2) {
	glUniform3f(location, v0, v1, v2);
}

inline void glUniform3fv(GLint location, GLsizei count, const GLfloat *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_F32, 3, count)
}

void glProgramUniform3fv(GLuint prog, GLint location, GLsizei count, const GLfloat *value) {
	glUniform3fv(location, count, value);
}

inline void glUniform4i(GLint location, GLint v0, GLint v1, GLint v2, GLint v3) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	GLint src[4] = {v0, v1, v2, v3};
	vgl_fill_uniform_data(src, SCE_GXM_PARAMETER_TYPE_S32, 4, 1)
}

void glProgramUniform4i(GLuint prog, GLint location, GLint v0, GLint v1, GLint v2, GLint v3) {
	glUniform4i(location, v0, v1, v2, v3);
}

inline void glUniform4iv(GLint location, GLsizei count, const GLint *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_S32, 4, count)
}

void glProgramUniform4iv(GLuint prog, GLint location, GLsizei count, const GLint *value) {
	glUniform4iv(location, count, value);
}

inline void glUniform4f(GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	GLfloat src[4] = {v0, v1, v2, v3};
	vgl_fill_uniform_data(src, SCE_GXM_PARAMETER_TYPE_F32, 4, 1)
}

void glProgramUniform4f(GLuint prog, GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3) {
	glUniform4f(location, v0, v1, v2, v3);
}

inline void glUniform4fv(GLint location, GLsizei count, const GLfloat *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_F32, 4, count)
}

void glProgramUniform4fv(GLuint prog, GLint location, GLsizei count, const GLfloat *value) {
	glUniform4fv(location, count, value);
}

inline void glUniformMatrix2fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	float stack_tmp[4 * 4];
	if (transpose) {
		float *tmp = count <= 4 ? stack_tmp : gpu_alloc_mapped_temp(count * 4 * sizeof(float));
		for (int i = 0; i < count; i++) {
			matrix2x2_transpose(&tmp[i * 4], &value[i * 4]);
		}
		value = tmp;
	}
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_F32, 2, 2 * count)
}

void glProgramUniformMatrix2fv(GLuint prog, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	glUniformMatrix2fv(location, count, transpose, value);
}

inline void glUniformMatrix3fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0)
		return;

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	float stack_tmp[4 * 9];
	if (transpose) {
		float *tmp = count <= 4 ? stack_tmp : gpu_alloc_mapped_temp(count * 9 * sizeof(float));
		for (int i = 0; i < count; i++) {
			matrix3x3_transpose(&tmp[i * 9], &value[i * 9]);
		}
		value = tmp;
	}
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_F32, 3, 3 * count)
}

void glProgramUniformMatrix3fv(GLuint prog, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	glUniformMatrix3fv(location, count, transpose, value);
}

inline void glUniformMatrix4fv(GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	THREAD_SAFE()

	// Checking if the uniform does exist
	if (location == -1 || location == 0) {
		return;
	}

	// Grabbing passed uniform
	int offs = 0;
	uniform *u = (uniform *)get_uniform_from_ptr(location, &offs);

	// Setting passed value to desired uniform
	float stack_tmp[4 * 16];
	if (transpose) {
		float *tmp = count <= 4 ? stack_tmp : gpu_alloc_mapped_temp(count * 16 * sizeof(float));
		for (int i = 0; i < count; i++) {
			matrix4x4_transpose(&tmp[i * 16], &value[i * 16]);
		}
		value = tmp;
	}
	vgl_fill_uniform_data(value, SCE_GXM_PARAMETER_TYPE_F32, 4, 4 * count)
}

void glProgramUniformMatrix4fv(GLuint prog, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value) {
	glUniformMatrix4fv(location, count, transpose, value);
}

void glEnableVertexAttribArray(GLuint index) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (index >= VERTEX_ATTRIBS_NUM) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	uint32_t bit = 1 << index;
	if (!(cur_vao->vertex_attrib_state & bit)) {
		cur_vao->vertex_attrib_state |= bit;
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#else
	cur_vao->vertex_attrib_state |= (1 << index);
#endif
}

void glDisableVertexAttribArray(GLuint index) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (index >= VERTEX_ATTRIBS_NUM) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	uint32_t bit = 1 << index;
	if (cur_vao->vertex_attrib_state & bit) {
		cur_vao->vertex_attrib_state &= ~bit;
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#else
	cur_vao->vertex_attrib_state &= ~(1 << index);
#endif
}

void glGetVertexAttribPointerv(GLuint index, GLenum pname, void **pointer) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (pname != GL_VERTEX_ATTRIB_ARRAY_POINTER) {
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, pname)
	} else if (index >= VERTEX_ATTRIBS_NUM) {
		SET_GL_ERROR(GL_INVALID_VALUE);
	}
#endif
	pointer[0] = (void *)cur_vao->vertex_attrib_offsets[index];
}

void glVertexAttribPointer(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void *pointer) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (size < 1 || size > 4 || stride < 0 || index >= VERTEX_ATTRIBS_NUM) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	uint32_t old_vbo = cur_vao->vertex_attrib_vbo[index];
	SceGxmAttributeFormat old_format = cur_vao->vertex_attrib_config[index].format;
	uint8_t old_component_count = cur_vao->vertex_attrib_config[index].componentCount;
	uint16_t old_stride = cur_vao->vertex_stream_config[index].stride;
#endif
	cur_vao->vertex_attrib_offsets[index] = (uint32_t)pointer;
	cur_vao->vertex_attrib_vbo[index] = vertex_array_unit;

	SceGxmVertexAttribute *attributes = &cur_vao->vertex_attrib_config[index];
	SceGxmVertexStream *streams = &cur_vao->vertex_stream_config[index];

	// Detecting attribute format and size
	unsigned short bpe;
	switch (type) {
	case GL_HALF_FLOAT:
	case GL_HALF_FLOAT_OES:
		attributes->format = SCE_GXM_ATTRIBUTE_FORMAT_F16;
		bpe = 2;
		break;
	case GL_FLOAT:
#ifdef HAVE_FIXED_ATTRIBUTES
	case GL_FIXED:
#endif
		attributes->format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
		bpe = 4;
		break;
	case GL_SHORT:
		attributes->format = normalized ? SCE_GXM_ATTRIBUTE_FORMAT_S16N : SCE_GXM_ATTRIBUTE_FORMAT_S16;
		bpe = 2;
		break;
	case GL_UNSIGNED_SHORT:
		attributes->format = normalized ? SCE_GXM_ATTRIBUTE_FORMAT_U16N : SCE_GXM_ATTRIBUTE_FORMAT_U16;
		bpe = 2;
		break;
	case GL_BYTE:
		attributes->format = normalized ? SCE_GXM_ATTRIBUTE_FORMAT_S8N : SCE_GXM_ATTRIBUTE_FORMAT_S8;
		bpe = 1;
		break;
	case GL_UNSIGNED_BYTE:
		attributes->format = normalized ? SCE_GXM_ATTRIBUTE_FORMAT_U8N : SCE_GXM_ATTRIBUTE_FORMAT_U8;
		bpe = 1;
		break;
	default:
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, type)
	}
	attributes->componentCount = size;
	streams->stride = stride ? stride : bpe * size;
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if ((old_vbo == 0) != (cur_vao->vertex_attrib_vbo[index] == 0) || old_format != attributes->format || old_component_count != attributes->componentCount || old_stride != streams->stride) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
}

void glVertexAttribDivisor(GLuint index, GLuint divisor) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (index >= VERTEX_ATTRIBS_NUM) {
		SET_GL_ERROR(GL_INVALID_VALUE)		
	}
	if (divisor > 1) {
		vgl_log("%s:%d %s: Divisor value higher than 1 is not supported. Downgrading to 1.\n", __FILE__, __LINE__, __func__);
	}
#endif

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	uint32_t bit = 1 << index;
	if (divisor) {
		if (!(cur_vao->vertex_attrib_divisor & bit)) {
			cur_vao->vertex_attrib_divisor |= bit;
			cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
		}
	} else if (cur_vao->vertex_attrib_divisor & bit) {
		cur_vao->vertex_attrib_divisor &= ~bit;
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#else
	if (divisor) {
		cur_vao->vertex_attrib_divisor |= (1 << index);
	} else {
		cur_vao->vertex_attrib_divisor &= ~(1 << index);
	}
#endif
}

void glGetVertexAttribiv(GLuint index, GLenum pname, GLint *params) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (index >= VERTEX_ATTRIBS_NUM) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif
	switch (pname) {
	case GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? cur_vao->vertex_attrib_vbo[index] : 0;
		break;
	case GL_VERTEX_ATTRIB_ARRAY_ENABLED:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? GL_TRUE : GL_FALSE;
		break;
	case GL_VERTEX_ATTRIB_ARRAY_SIZE:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? cur_vao->vertex_attrib_config[index].componentCount : cur_vao->vertex_attrib_size[index];
		break;
	case GL_VERTEX_ATTRIB_ARRAY_STRIDE:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? cur_vao->vertex_stream_config[index].stride : 0;
		break;
	case GL_VERTEX_ATTRIB_ARRAY_TYPE:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? gxm_vd_fmt_to_gl(cur_vao->vertex_attrib_config[index].format) : GL_FLOAT;
		break;
	case GL_VERTEX_ATTRIB_ARRAY_NORMALIZED:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? (cur_vao->vertex_attrib_config[index].format >= SCE_GXM_ATTRIBUTE_FORMAT_U8N && cur_vao->vertex_attrib_config[index].format <= SCE_GXM_ATTRIBUTE_FORMAT_S16N) : GL_FALSE;
		break;
	case GL_CURRENT_VERTEX_ATTRIB:
#ifndef SKIP_ERROR_HANDLING
		if (index == 0) {
			SET_GL_ERROR(GL_INVALID_OPERATION)
		}
#endif
		params[0] = cur_vao->vertex_attrib_value[index][0];
		params[1] = cur_vao->vertex_attrib_size[index] > 1 ? cur_vao->vertex_attrib_value[index][1] : 0;
		params[2] = cur_vao->vertex_attrib_size[index] > 2 ? cur_vao->vertex_attrib_value[index][2] : 0;
		params[3] = cur_vao->vertex_attrib_size[index] > 3 ? cur_vao->vertex_attrib_value[index][3] : 1;
		break;
	default:
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, pname)
	}
}

void glGetVertexAttribfv(GLuint index, GLenum pname, GLfloat *params) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (index >= VERTEX_ATTRIBS_NUM) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif
	switch (pname) {
	case GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? cur_vao->vertex_attrib_vbo[index] : 0;
		break;
	case GL_VERTEX_ATTRIB_ARRAY_ENABLED:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? GL_TRUE : GL_FALSE;
		break;
	case GL_VERTEX_ATTRIB_ARRAY_SIZE:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? cur_vao->vertex_attrib_config[index].componentCount : cur_vao->vertex_attrib_size[index];
		break;
	case GL_VERTEX_ATTRIB_ARRAY_STRIDE:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? cur_vao->vertex_stream_config[index].stride : 0;
		break;
	case GL_VERTEX_ATTRIB_ARRAY_TYPE:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? gxm_vd_fmt_to_gl(cur_vao->vertex_attrib_config[index].format) : GL_FLOAT;
		break;
	case GL_VERTEX_ATTRIB_ARRAY_NORMALIZED:
		params[0] = (cur_vao->vertex_attrib_state & (1 << index)) ? (cur_vao->vertex_attrib_config[index].format >= SCE_GXM_ATTRIBUTE_FORMAT_U8N && cur_vao->vertex_attrib_config[index].format <= SCE_GXM_ATTRIBUTE_FORMAT_S16N) : GL_FALSE;
		break;
	case GL_CURRENT_VERTEX_ATTRIB:
#ifndef SKIP_ERROR_HANDLING
		if (index == 0) {
			SET_GL_ERROR(GL_INVALID_OPERATION)
		}
#endif
		params[0] = cur_vao->vertex_attrib_value[index][0];
		params[1] = cur_vao->vertex_attrib_size[index] > 1 ? cur_vao->vertex_attrib_value[index][1] : 0;
		params[2] = cur_vao->vertex_attrib_size[index] > 2 ? cur_vao->vertex_attrib_value[index][2] : 0;
		params[3] = cur_vao->vertex_attrib_size[index] > 3 ? cur_vao->vertex_attrib_value[index][3] : 1;
		break;
	default:
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, pname)
	}
}

void glVertexAttrib1f(GLuint index, GLfloat v0) {
	THREAD_SAFE()

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (cur_vao->vertex_attrib_size[index] != 1) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
	cur_vao->vertex_attrib_value[index] = reserve_attrib_pool(1);
	cur_vao->vertex_attrib_size[index] = 1;
	cur_vao->vertex_attrib_value[index][0] = v0;
}

void glVertexAttrib2f(GLuint index, GLfloat v0, GLfloat v1) {
	THREAD_SAFE()

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (cur_vao->vertex_attrib_size[index] != 2) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
	cur_vao->vertex_attrib_value[index] = reserve_attrib_pool(2);
	cur_vao->vertex_attrib_size[index] = 2;
	cur_vao->vertex_attrib_value[index][0] = v0;
	cur_vao->vertex_attrib_value[index][1] = v1;
}

void glVertexAttrib3f(GLuint index, GLfloat v0, GLfloat v1, GLfloat v2) {
	THREAD_SAFE()

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (cur_vao->vertex_attrib_size[index] != 3) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
	cur_vao->vertex_attrib_value[index] = reserve_attrib_pool(3);
	cur_vao->vertex_attrib_size[index] = 3;
	cur_vao->vertex_attrib_value[index][0] = v0;
	cur_vao->vertex_attrib_value[index][1] = v1;
	cur_vao->vertex_attrib_value[index][2] = v2;
}

void glVertexAttrib4f(GLuint index, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3) {
	THREAD_SAFE()

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (cur_vao->vertex_attrib_size[index] != 4) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
	cur_vao->vertex_attrib_value[index] = reserve_attrib_pool(4);
	cur_vao->vertex_attrib_size[index] = 4;
	cur_vao->vertex_attrib_value[index][0] = v0;
	cur_vao->vertex_attrib_value[index][1] = v1;
	cur_vao->vertex_attrib_value[index][2] = v2;
	cur_vao->vertex_attrib_value[index][3] = v3;
}

void glVertexAttrib1fv(GLuint index, const GLfloat *v) {
	THREAD_SAFE()

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (cur_vao->vertex_attrib_size[index] != 1) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
	cur_vao->vertex_attrib_value[index] = reserve_attrib_pool(1);
	cur_vao->vertex_attrib_size[index] = 1;
	cur_vao->vertex_attrib_value[index][0] = v[0];
}

void glVertexAttrib2fv(GLuint index, const GLfloat *v) {
	THREAD_SAFE()

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (cur_vao->vertex_attrib_size[index] != 2) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
	cur_vao->vertex_attrib_value[index] = reserve_attrib_pool(2);
	cur_vao->vertex_attrib_size[index] = 2;
	cur_vao->vertex_attrib_value[index][0] = v[0];
	cur_vao->vertex_attrib_value[index][1] = v[1];
}

void glVertexAttrib3fv(GLuint index, const GLfloat *v) {
	THREAD_SAFE()

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (cur_vao->vertex_attrib_size[index] != 3) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
	cur_vao->vertex_attrib_value[index] = reserve_attrib_pool(3);
	cur_vao->vertex_attrib_size[index] = 3;
	cur_vao->vertex_attrib_value[index][0] = v[0];
	cur_vao->vertex_attrib_value[index][1] = v[1];
	cur_vao->vertex_attrib_value[index][2] = v[2];
}

void glVertexAttrib4fv(GLuint index, const GLfloat *v) {
	THREAD_SAFE()

#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	if (cur_vao->vertex_attrib_size[index] != 4) {
		cur_vao->vertex_layout_version = ++vertex_layout_cur_ver;
	}
#endif
	cur_vao->vertex_attrib_value[index] = reserve_attrib_pool(4);
	cur_vao->vertex_attrib_size[index] = 4;
	cur_vao->vertex_attrib_value[index][0] = v[0];
	cur_vao->vertex_attrib_value[index][1] = v[1];
	cur_vao->vertex_attrib_value[index][2] = v[2];
	cur_vao->vertex_attrib_value[index][3] = v[3];
}

void glBindBufferRange(GLenum target, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (target != GL_UNIFORM_BUFFER) {
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, target)
	} else if (index >= UBOS_NUM) {
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_VALUE, index)
	} else if (size <= 0) {
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_VALUE, size)
	}
#endif

	ubo_buf[index] = (vbo *)buffer;
	ubo_offset[index] = offset;
	ubo_size[index] = (uint32_t)size;
}

void glBindBufferBase(GLenum target, GLuint index, GLuint buffer) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (target != GL_UNIFORM_BUFFER) {
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, target)
	} else if (index >= UBOS_NUM) {
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_VALUE, index)
	}
#endif

	ubo_buf[index] = (vbo *)buffer;
	ubo_offset[index] = 0;
	ubo_size[index] = ubo_buf[index] ? (uint32_t)ubo_buf[index]->size : 0u;
}

void glBindAttribLocation(GLuint prog, GLuint index, const GLchar *name) {
	THREAD_SAFE()

	// Grabbing passed program
	program *p = &progs[prog - 1];
	
	// If we use VGL_MODE_POSTPONED (or vertex shader is still compiling async / defaults not yet bound), defer binding to link/finalize
	if ((glsl_sema_mode == VGL_MODE_POSTPONED && p->vshader && p->vshader->is_glsl) || !p->vshader || !p->vshader->prog || p->attr_highest_idx == 0) {
		if (!p->glsl_attr_map)
			p->glsl_attr_map = vglMalloc(sizeof(attr_mapping) * VERTEX_ATTRIBS_NUM);
		for (int i = 0; i < p->num_glsl_attr; i++) {
			if (!strcmp(p->glsl_attr_map[i].name, name)) {
				p->glsl_attr_map[i].idx = index;
				return;
			}
		}
		if (p->num_glsl_attr < VERTEX_ATTRIBS_NUM) {
			p->glsl_attr_map[p->num_glsl_attr].idx = index;
			strcpy(p->glsl_attr_map[p->num_glsl_attr++].name, name);
		}
		return;
	}

	// Looking for desired parameter in requested program
	const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(p->vshader->prog, name);
	if (param == NULL || sceGxmProgramParameterGetCategory(param) != SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE)
		return;
	uint32_t attr_index = sceGxmProgramParameterGetResourceIndex(param);
	
	// Swapping any previously made bind to the requested attribute
	for (int i = 0; i < p->attr_highest_idx; i++) {
		if (p->attr[i].regIndex == attr_index) {
			p->attr[i].regIndex = p->attr[index].regIndex;
			break;
		}
	}
	
	// Set new binding to the requested attribute
	p->attr[index].regIndex = attr_index;
	if (p->attr_highest_idx <= index) {
		p->attr_highest_idx = index + 1;
	}
#if defined(HAVE_VERTEX_LAYOUT_CACHE) && !defined(STRICT_DRAW_COMPLIANCE) && !defined(DRAW_SPEEDHACK)
	p->vertex_layout_version = ++vertex_program_layout_current_ver;
#endif
}

GLint glGetAttribLocation(GLuint prog, const GLchar *name) {
	if (!prog || prog > MAX_CUSTOM_PROGRAMS || progs[prog - 1].status == PROG_INVALID) {
		SET_GL_ERROR_WITH_RET_AND_VALUE(glIsShader(prog) ? GL_INVALID_OPERATION : GL_INVALID_VALUE, -1, prog)
	}

	program *p = &progs[prog - 1];
	/* Failed compilation/linking leaves no executable for SDK reflection. */
	if (p->status != PROG_LINKED || !p->vshader || !p->fshader ||
#ifdef HAVE_ASYNC_SHADERS
	    (!p->async_unfinalized && (!p->vshader->prog || !p->fshader->prog))) {
#else
	    !p->vshader->prog || !p->fshader->prog) {
#endif
		SET_GL_ERROR_WITH_RET_AND_VALUE(GL_INVALID_OPERATION, -1, prog)
	}

#ifdef HAVE_ASYNC_SHADERS
	if (p->async_unfinalized) {
		if (p->glsl_attr_map) {
			for (int i = 0; i < p->num_glsl_attr; i++) {
				if (!strcmp(p->glsl_attr_map[i].name, name))
					return (GLint)p->glsl_attr_map[i].idx;
			}
		}
		return -1;
	}
#endif

	const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(p->vshader->prog, name);
	if (param == NULL || sceGxmProgramParameterGetCategory(param) != SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE)
		return -1;
	uint32_t index = sceGxmProgramParameterGetResourceIndex(param);

	// Return requested attribute location
	for (int i = 0; i < p->attr_highest_idx; i++) {
		if (p->attr[i].regIndex == index)
			return i;
	}

	return -1;
}

void glGetActiveAttrib(GLuint prog, GLuint index, GLsizei bufSize, GLsizei *length, GLint *size, GLenum *type, GLchar *name) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (bufSize < 0) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif

	// Grabbing passed program
	program *p = &progs[prog - 1];

#ifdef HAVE_ASYNC_SHADERS
	if (p->async_unfinalized && p->vshader && !p->vshader->prog) {
		static shd_decl_info di_buf;
		if (shd_get_stage_decls(p->vshader, &di_buf) && index < di_buf.attrib_count) {
			const char *pname = di_buf.attribs[index].name;
			GLsizei copy_len = (bufSize > 0 && name) ? (GLsizei)min(strlen(pname), (size_t)(bufSize - 1)) : 0;
			if (length)
				*length = copy_len;
			if (bufSize > 0 && name) {
				strncpy(name, pname, copy_len);
				name[copy_len] = 0;
			}
			if (type)
				*type = di_buf.attribs[index].gl_type;
			if (size)
				*size = 1;
		}
		return;
	}
#endif

	if (!p->vshader || !p->vshader->prog)
		return;

	int i, cnt = sceGxmProgramGetParameterCount(p->vshader->prog);
	uint32_t *ptr = vglProgramGetParameterBase(p->vshader->prog);
	SceGxmProgramParameter *param = NULL;
	SceGxmProgramParameter *nth_attr = NULL;
	GLuint attr_seen = 0;
	for (i = 0; i < cnt; i++) {
		SceGxmProgramParameter *cand = (SceGxmProgramParameter *)ptr;
		if (sceGxmProgramParameterGetCategory(cand) == SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE) {
			if (attr_seen == index)
				nth_attr = cand;
			attr_seen++;
			if ((sceGxmProgramParameterGetResourceIndex(cand) / 4) == index) {
				param = cand;
				break;
			}
		}
		ptr += 4;
	}
	if (!param)
		param = nth_attr;
	if (!param)
		return;

	// Copying attribute name
	const char *pname = sceGxmProgramParameterGetName(param);
	GLsizei copy_len = (bufSize > 0 && name) ? (GLsizei)min(strlen(pname), (size_t)(bufSize - 1)) : 0;
	if (length)
		*length = copy_len;
	if (bufSize > 0 && name) {
		strncpy(name, pname, copy_len);
		name[copy_len] = 0;
	}

	if (type)
		*type = gxm_attr_type_to_gl(sceGxmProgramParameterGetComponentCount(param), sceGxmProgramParameterGetArraySize(param));
	if (size)
		*size = 1;
}

static GLsizei copy_active_uniform_name(GLchar *name, GLsizei bufSize, const char *pname, GLint array_size) {
	if (!name || bufSize <= 0 || !pname)
		return 0;
#ifdef HAVE_UNIFORM_ARRAY_NAMES
	// GL reports an active uniform array as "name[0]". Clients written against the plain
	// name this library has always returned take other paths when they see the suffix.
	const char *suffix = array_size > 1 && !strchr(pname, '[') ? "[0]" : "";
#else
	const char *suffix = "";
	(void)array_size;
#endif
	size_t capacity = (size_t)bufSize - 1;
	size_t name_length = strlen(pname);
	size_t copied = name_length < capacity ? name_length : capacity;
	memcpy(name, pname, copied);
	size_t suffix_length = strlen(suffix);
	size_t suffix_capacity = capacity - copied;
	size_t suffix_copied = suffix_length < suffix_capacity ? suffix_length : suffix_capacity;
	memcpy(name + copied, suffix, suffix_copied);
	copied += suffix_copied;
	name[copied] = 0;
	return (GLsizei)copied;
}

void glGetActiveUniform(GLuint prog, GLuint index, GLsizei bufSize, GLsizei *length, GLint *size, GLenum *type, GLchar *name) {
	THREAD_SAFE()

	// Grabbing passed program
	program *p = &progs[prog - 1];

#ifndef SKIP_ERROR_HANDLING
	if (bufSize < 0 || (index >= p->vert_uniforms_num + p->frag_uniforms_num)) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif

	// Grabbing desired uniform
	uniform *u;
	if (index >= p->vert_uniforms_num) {
		u = &p->frag_uniforms[index - p->vert_uniforms_num];
	} else {
		u = &p->vert_uniforms[index];
	}

	// Detecting uniform type
	const char *pname;
#ifdef HAVE_ASYNC_SHADERS
	if (!u->ptr) {
		pname = u->async_name;
		*type = u->gl_type;
		*size = u->array_size ? u->array_size : 1;
	} else
#endif
	{
		pname = sceGxmProgramParameterGetName(u->ptr);
		if (sceGxmProgramParameterGetCategory(u->ptr) == SCE_GXM_PARAMETER_CATEGORY_SAMPLER) {
			*type = sceGxmProgramParameterIsSamplerCube(u->ptr) ? GL_SAMPLER_CUBE : GL_SAMPLER_2D;
			*size = 1;
		} else {
			*size = sceGxmProgramParameterGetArraySize(u->ptr);
			*type = gxm_unif_type_to_gl(sceGxmProgramParameterGetType(u->ptr), sceGxmProgramParameterGetComponentCount(u->ptr), size);
			if (*type >= GL_FLOAT_VEC2 && *type <= GL_FLOAT_VEC4 && *size > 1) {
				matrix_uniform *m = p->vshader->mat;
				while (m) {
					if (m->ptr == u->ptr) {
						gxm_unif_to_mat(type, size);
						break;
					}
					m = (matrix_uniform *)m->chain;
				}
				if (!m) {
					m = p->fshader->mat;
					while (m) {
						if (m->ptr == u->ptr) {
							gxm_unif_to_mat(type, size);
							break;
						}
						m = (matrix_uniform *)m->chain;
					}
				}
			}
		}
	}
	
	// Copying uniform name
	if (bufSize == 0) {
		if (length)
			*length = 0;
		return;
	}
	// texture, sampler and matrix are reserved keywords in CG but are not in GLSL
	if (!strcmp(pname, "vgl_tex"))
		pname = "texture";
	else if (!strcmp(pname, "Vgl_tex"))
		pname = "Texture";
	else if (!strcmp(pname, "_matrix"))
		pname = "matrix";
	else if (!strcmp(pname, "_sampler"))
		pname = "sampler";

	GLsizei copied = copy_active_uniform_name(name, bufSize, pname, *size);
	if (length)
		*length = copied;
}

/*
 * ------------------------------
 * -    VGL_EXT_gxp_shaders     -
 * ------------------------------
 */

// Equivalent of glBindAttribLocation but for sceGxm architecture
void vglBindAttribLocation(GLuint prog, GLuint index, const GLchar *name, const GLuint num, const GLenum type) {
	THREAD_SAFE()

#ifdef ENABLE_LEGACY_PIPELINE
	// Grabbing passed program
	program *p = &progs[prog - 1];
	SceGxmVertexAttribute *attributes = &p->attr[index];
	SceGxmVertexStream *streams = &p->stream[index];

	// Looking for desired parameter in requested program
	const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(p->vshader->prog, name);
	if (param == NULL)
		return;

	// Setting stream index and offset values
	attributes->streamIndex = index;
	attributes->offset = 0;

	// Detecting attribute format and size
	int bpe;
	switch (type) {
	case GL_FLOAT:
		attributes->format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
		bpe = sizeof(float);
		break;
	case GL_SHORT:
		attributes->format = SCE_GXM_ATTRIBUTE_FORMAT_S16N;
		bpe = sizeof(int16_t);
		break;
	case GL_UNSIGNED_BYTE:
		attributes->format = SCE_GXM_ATTRIBUTE_FORMAT_U8N;
		bpe = sizeof(uint8_t);
		break;
	default:
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, type)
	}

	// Setting various info about the stream
	attributes->componentCount = num;
	attributes->regIndex = sceGxmProgramParameterGetResourceIndex(param);
	streams->stride = bpe * num;
	streams->indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT;
	p->attr_mode = VGL_ATTRIB_UNPACKED;
#endif
}

// Equivalent of glBindAttribLocation but for sceGxm architecture when packed attributes are used
GLint vglBindPackedAttribLocation(GLuint prog, const GLchar *name, const GLuint num, const GLenum type, GLuint offset, GLint stride) {
#ifdef ENABLE_LEGACY_PIPELINE
	// Grabbing passed program
	program *p = &progs[prog - 1];
	SceGxmVertexAttribute *attributes = &p->attr[p->attr_idx];
	SceGxmVertexStream *streams = &p->stream[0];

	// Looking for desired parameter in requested program
	const SceGxmProgramParameter *param = sceGxmProgramFindParameterByName(p->vshader->prog, name);
	if (param == NULL)
		return GL_FALSE;

	// Setting stream index and offset values
	attributes->streamIndex = 0;
	attributes->offset = offset;

	// Detecting attribute format and size
	int bpe;
	switch (type) {
	case GL_FLOAT:
		attributes->format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
		bpe = sizeof(float);
		break;
	case GL_SHORT:
		attributes->format = SCE_GXM_ATTRIBUTE_FORMAT_S16N;
		bpe = sizeof(int16_t);
		break;
	case GL_UNSIGNED_BYTE:
		attributes->format = SCE_GXM_ATTRIBUTE_FORMAT_U8N;
		bpe = sizeof(uint8_t);
		break;
	default:
		SET_GL_ERROR_WITH_RET(GL_INVALID_ENUM, GL_FALSE)
	}

	// Setting various info about the stream
	attributes->componentCount = num;
	attributes->regIndex = sceGxmProgramParameterGetResourceIndex(param);
	streams->stride = stride ? stride : bpe * num;
	streams->indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT;
	p->attr_mode = VGL_ATTRIB_PACKED;
	p->attr_idx++;
#endif
	return GL_TRUE;
}

// Equivalent of glVertexAttribPointer but for sceGxm architecture
void vglVertexAttribPointer(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, GLuint count, const GLvoid *pointer) {
	THREAD_SAFE()

#ifdef ENABLE_LEGACY_PIPELINE
#ifndef SKIP_ERROR_HANDLING
	// Error handling
	if (stride < 0) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif

	// Detecting type size
	int bpe;
	switch (type) {
	case GL_FLOAT:
		bpe = sizeof(GLfloat);
		break;
	case GL_SHORT:
		bpe = sizeof(GLshort);
		break;
	default:
		SET_GL_ERROR_WITH_VALUE(GL_INVALID_ENUM, type)
	}

	// Allocating enough memory on vitaGL mempool
	void *ptr = gpu_alloc_mapped_temp(count * bpe * size);

	// Copying passed data to vitaGL mempool
	if (stride == 0)
		vgl_fast_memcpy(ptr, pointer, count * bpe * size); // Faster if stride == 0
	else {
		int i;
		uint8_t *dst = (uint8_t *)ptr;
		uint8_t *src = (uint8_t *)pointer;
		for (i = 0; i < count; i++) {
			vgl_fast_memcpy(dst, src, bpe * size);
			dst += (bpe * size);
			src += stride;
		}
	}

	// Setting vertex stream to passed index in sceGxm
	gxm_state_vstream_valid &= ~(1u << index);
	sceGxmSetVertexStream(gxm_context, index, ptr);
#endif
}

void vglVertexAttribPointerMapped(GLuint index, const GLvoid *pointer) {
	THREAD_SAFE()

#ifdef ENABLE_LEGACY_PIPELINE
	// Setting vertex stream to passed index in sceGxm
	gxm_state_vstream_valid &= ~(1u << index);
	sceGxmSetVertexStream(gxm_context, index, pointer);
#endif
}

void vglGetShaderBinary(GLuint handle, GLsizei bufSize, GLsizei *length, void *binary) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (bufSize < 0) {
		SET_GL_ERROR(GL_INVALID_VALUE)
	}
#endif

	// Grabbing passed shader
	shader *s = shaders[handle - ML_SHADER_HANDLE_BASE - 1];

#ifndef SKIP_ERROR_HANDLING
	if (s->prog == NULL) {
		SET_GL_ERROR(GL_INVALID_OPERATION)
	}
#endif

	size_t sz;
	serialize_shader(binary, length ? (size_t *)length : &sz, s, GL_FALSE);
}

void vglAddSemanticBinding(const GLchar *const *varying, GLint index, GLenum type) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (glsl_custom_bindings_num >= MAX_CUSTOM_BINDINGS) {
		vgl_log("%s:%d %s: Too many custom bindings supplied. Consider increasing MAX_CUSTOM_BINDINGS.\n", __FILE__, __LINE__, __func__);
		return;
	}			
#endif
	strcpy(glsl_custom_bindings[glsl_custom_bindings_num].name, varying);
	glsl_custom_bindings[glsl_custom_bindings_num].idx = index;
	glsl_custom_bindings[glsl_custom_bindings_num].type = type;
	glsl_custom_bindings[glsl_custom_bindings_num++].ref_idx = glsl_current_ref_idx;
}

void vglAddSemanticBindingHint(const GLchar *const *varying, GLenum type) {
	THREAD_SAFE()

#ifndef SKIP_ERROR_HANDLING
	if (glsl_custom_bindings_num >= MAX_CUSTOM_BINDINGS) {
		vgl_log("%s:%d %s: Too many custom bindings supplied. Consider increasing MAX_CUSTOM_BINDINGS.\n", __FILE__, __LINE__, __func__);
		return;
	}			
#endif
	strcpy(glsl_custom_bindings[glsl_custom_bindings_num].name, varying);
	glsl_custom_bindings[glsl_custom_bindings_num].idx = -1;
	glsl_custom_bindings[glsl_custom_bindings_num].type = type;
	glsl_custom_bindings[glsl_custom_bindings_num++].ref_idx = glsl_current_ref_idx;
}

void vglUseLowPrecision(GLboolean val) {
	glsl_precision_low = val;
}

void vglSetSemanticBindingMode(GLenum mode) {
	glsl_sema_mode = mode;
}

void vglOverrideTexFormat(GLenum target) {
	THREAD_SAFE()

#ifdef HAVE_UNPURE_TEXFORMATS
	switch (target) {
	case GL_TEXTURE_1D:
		tex2d_override = 1;
		break;
	default:
		tex2d_override = 0;
		break;
	}
#endif
}

void vglShaderGxpBinary(GLsizei count, const GLuint *handles, const void *binary, GLsizei length) {
	THREAD_SAFE()

	// Grabbing passed shader
	shader *s = shaders[handles[0] - ML_SHADER_HANDLE_BASE - 1];
	
	s->size = length;
	s->prog = (SceGxmProgram *)vglMalloc(s->size);
	vgl_fast_memcpy((SceGxmProgram *)s->prog, binary, s->size);
	sceGxmShaderPatcherRegisterProgram(gxm_shader_patcher, s->prog, &s->id);
	s->unif_buf_size = sceGxmProgramGetDefaultUniformBufferSize(s->prog);
}

#ifdef HAVE_INDEX_REORDER
// index_opt.c diag: the current program and a hash of its vertex default uniform buffer
uint32_t vgl_index_opt_program_info(uint32_t *vhash, uint32_t *fhash) {
	*vhash = *fhash = 0;
	if (!cur_program)
		return 0;
	program *p = &progs[cur_program - 1];
	uint32_t h = 2166136261u;
	if (p->unif_vbuffer && p->vshader) {
		const uint8_t *b = (const uint8_t *)p->unif_vbuffer;
		for (uint32_t i = 0; i < p->vshader->unif_buf_size; i++)
			h = (h ^ b[i]) * 16777619u;
	}
	*vhash = h;
	h = 2166136261u;
	if (p->unif_fbuffer && p->fshader) {
		const uint8_t *b = (const uint8_t *)p->unif_fbuffer;
		for (uint32_t i = 0; i < p->fshader->unif_buf_size; i++)
			h = (h ^ b[i]) * 16777619u;
	}
	*fhash = h;
	return cur_program;
}
#endif

#ifdef HAVE_CLUSTER_CULL
/* index_opt.c cluster culling: where the current draw's object-space positions are and
 * the matrix that takes them to clip space. Only for vertex programs whose uniforms
 * are all on this list (none moves a vertex; LocalToProjection required, so
 * gl_Position = LocalToProjection * Position) and that sample no texture, with
 * Position read from a VBO as 3 or 4 floats. */
static const char *const io_plain_uniforms[] = {
	"LocalToProjection", "LocalToWorld", "ViewProjection",
	"AmbientColorLow", "AmbientColorHigh", "AmbientControls", "LocalToWorldRotation",
	"LightmapLightColors", "LightMasks", "LightMapScale", "LightmapCoordinateScaleBias",
	"CameraWorldPosition", "SpotLightMask", "TextureTransform", "TextureTransform2",
	"DynamicLightVectors", "DynamicLightInvRadiuses", "UniformMultiplyColor", "CanvasColor",
	"EnvironmentParameters", "RimLightingColorAndExponent",
	"SpecularPower", "LightColorTimesSpecularColor",
	"DirectionalLightColor", "LightDirectionAndbDirectional",
	"LowerSkyColor", "UpperSkyColor",
	"FogOneOverSquaredRange", "FogStartSquared", "FogColor",
	"DecalMatrix", "DecalLocation", "DecalOffset"
};

int vgl_index_opt_transform(vgl_io_transform *t) {
	if (!cur_program)
		return 0;
	program *p = &progs[cur_program - 1];
#ifdef HAVE_ASYNC_SHADERS
	if (p->async_unfinalized && !shd_async_prepare_draw(p))
		return 0;
#endif
	if (!p->vshader || !p->vshader->prog || !p->unif_vbuffer)
		return 0;
	if (p->io_cull == 0) {
		p->io_cull = -1;
		p->io_has_bones = 0;
		const SceGxmProgram *vp = p->vshader->prog;
		int mvp = -1, vp_idx = -1, lw_idx = -1, ok = 1, has_bones = 0;
		const uint32_t n = sceGxmProgramGetParameterCount(vp);
		for (uint32_t i = 0; i < n && ok; i++) {
			const SceGxmProgramParameter *q = sceGxmProgramGetParameter(vp, i);
			const SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(q);
			if (cat == SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE)
				continue;
			if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM && sceGxmProgramParameterGetContainerIndex(q) == 0 &&
			    !strcmp(sceGxmProgramParameterGetName(q), "BoneMatrices")) {
				has_bones = 1;
				continue;
			}
			if (cat != SCE_GXM_PARAMETER_CATEGORY_UNIFORM || sceGxmProgramParameterGetContainerIndex(q) != UBOS_NUM) {
				ok = 0;
				break;
			}
			const char *name = sceGxmProgramParameterGetName(q);
			int known = 0;
			for (uint32_t k = 0; k < sizeof(io_plain_uniforms) / sizeof(io_plain_uniforms[0]); k++)
				known |= !strcmp(name, io_plain_uniforms[k]);
			if (!known)
				ok = 0;
			else if (!strcmp(name, "LocalToProjection")) {
				if (sceGxmProgramParameterGetType(q) != SCE_GXM_PARAMETER_TYPE_F32 || sceGxmProgramParameterGetComponentCount(q) != 4 ||
				    sceGxmProgramParameterGetArraySize(q) != 4)
					ok = 0;
				else
					mvp = (int)sceGxmProgramParameterGetResourceIndex(q);
			} else if (!strcmp(name, "ViewProjection")) {
				if (sceGxmProgramParameterGetType(q) != SCE_GXM_PARAMETER_TYPE_F32 || sceGxmProgramParameterGetComponentCount(q) != 4 ||
				    sceGxmProgramParameterGetArraySize(q) != 4)
					ok = 0;
				else
					vp_idx = (int)sceGxmProgramParameterGetResourceIndex(q);
			} else if (!strcmp(name, "LocalToWorld")) {
				if (sceGxmProgramParameterGetType(q) != SCE_GXM_PARAMETER_TYPE_F32 || sceGxmProgramParameterGetComponentCount(q) != 4 ||
				    sceGxmProgramParameterGetArraySize(q) != 4)
					ok = 0;
				else
					lw_idx = (int)sceGxmProgramParameterGetResourceIndex(q);
			}
		}
		const GLint loc = ok && (mvp >= 0 || (vp_idx >= 0 && lw_idx >= 0)) ? glGetAttribLocation(cur_program, "Position") : -1;
		GLint bi_loc = -1, bw_loc = -1;
		if (has_bones && loc >= 0) {
			bi_loc = glGetAttribLocation(cur_program, "BlendIndices");
			bw_loc = glGetAttribLocation(cur_program, "BlendWeight");
			if (bi_loc < 0 || bi_loc >= VERTEX_ATTRIBS_NUM || bw_loc < 0 || bw_loc >= VERTEX_ATTRIBS_NUM)
				ok = 0;
		}
		if (ok && loc >= 0 && loc < VERTEX_ATTRIBS_NUM) {
			if (mvp >= 0 && mvp < 0xffff) {
				p->io_cull = 1;
				p->io_pos_attr = (uint8_t)loc;
				p->io_mvp_word = (uint16_t)mvp;
			} else if (vp_idx >= 0 && vp_idx < 0xffff && lw_idx >= 0 && lw_idx < 0xffff) {
				p->io_cull = 2;
				p->io_pos_attr = (uint8_t)loc;
				p->io_vp_word = (uint16_t)vp_idx;
				p->io_lw_word = (uint16_t)lw_idx;
			}
			if (p->io_cull > 0 && has_bones) {
				p->io_has_bones = 1;
				p->io_bi_attr = (uint8_t)bi_loc;
				p->io_bw_attr = (uint8_t)bw_loc;
			}
		}
	}
	if (p->io_cull < 1)
		return 0;
	const uint8_t a = p->io_pos_attr;
	if (!(cur_vao->vertex_attrib_state & (1 << a)) || !cur_vao->vertex_attrib_vbo[a])
		return 0;
	const SceGxmVertexAttribute *c = &cur_vao->vertex_attrib_config[a];
	if (c->format != SCE_GXM_ATTRIBUTE_FORMAT_F32 || c->componentCount < 3)
		return 0;
	vbo *b = (vbo *)cur_vao->vertex_attrib_vbo[a];
	if (!b->ptr)
		return 0;
	t->vbo = b;
	t->store = b->ptr;
	t->offset = cur_vao->vertex_attrib_offsets[a];
	t->stride = cur_vao->vertex_stream_config[a].stride;
	t->components = c->componentCount;
	t->bones = NULL;
	t->nbones = 0;
	t->bi_store = NULL;
	t->bi_offset = 0;
	t->bi_stride = 0;
	t->bi_components = 0;
	t->bi_size = 0;
	t->bw_store = NULL;
	t->bw_offset = 0;
	t->bw_stride = 0;
	t->bw_size = 0;
	const float *base_mvp;
	if (p->io_cull == 1) {
		base_mvp = (const float *)p->unif_vbuffer + p->io_mvp_word;
	} else {
		static float io_combined_mvp[16];
		const float *vp_m = (const float *)p->unif_vbuffer + p->io_vp_word;
		const float *lw_m = (const float *)p->unif_vbuffer + p->io_lw_word;
		for (int col = 0; col < 4; col++) {
			const float l0 = lw_m[col * 4 + 0], l1 = lw_m[col * 4 + 1], l2 = lw_m[col * 4 + 2], l3 = lw_m[col * 4 + 3];
			for (int row = 0; row < 4; row++)
				io_combined_mvp[col * 4 + row] = vp_m[0 + row] * l0 + vp_m[4 + row] * l1 + vp_m[8 + row] * l2 + vp_m[12 + row] * l3;
		}
		base_mvp = io_combined_mvp;
	}
	if (p->io_has_bones) {
		vbo *ub = ubo_buf[0];
		const uint32_t uoff = ubo_offset[0];
		const uint32_t usz = ubo_size[0];
		if (!ub || !ub->ptr || usz < 48u || (usz % 48u) != 0u || usz > 256u * 48u || uoff + usz > (uint32_t)ub->size)
			return 0;
		const uint8_t bi = p->io_bi_attr, bw = p->io_bw_attr;
		if (!(cur_vao->vertex_attrib_state & (1 << bi)) || !cur_vao->vertex_attrib_vbo[bi])
			return 0;
		if (!(cur_vao->vertex_attrib_state & (1 << bw)) || !cur_vao->vertex_attrib_vbo[bw])
			return 0;
		const SceGxmVertexAttribute *cbi = &cur_vao->vertex_attrib_config[bi];
		const SceGxmVertexAttribute *cbw = &cur_vao->vertex_attrib_config[bw];
		if ((cbi->format != SCE_GXM_ATTRIBUTE_FORMAT_U8 && cbi->format != SCE_GXM_ATTRIBUTE_FORMAT_U8N) ||
		    cbi->componentCount < 1 || cbi->componentCount > 4)
			return 0;
		if ((cbw->format != SCE_GXM_ATTRIBUTE_FORMAT_U8 && cbw->format != SCE_GXM_ATTRIBUTE_FORMAT_U8N) ||
		    cbw->componentCount != 4)
			return 0;
		vbo *bbi = (vbo *)cur_vao->vertex_attrib_vbo[bi];
		vbo *bbw = (vbo *)cur_vao->vertex_attrib_vbo[bw];
		if (!bbi->ptr || !bbw->ptr)
			return 0;
		const float *bones = (const float *)((const uint8_t *)ub->ptr + uoff);
		if (usz == 48u) {
			static float io_skinned_mvp[16];
			const float bcol[4][4] = {
				{bones[0], bones[4], bones[8], 0.0f},
				{bones[1], bones[5], bones[9], 0.0f},
				{bones[2], bones[6], bones[10], 0.0f},
				{bones[3], bones[7], bones[11], 1.0f},
			};
			for (int col = 0; col < 4; col++) {
				const float l0 = bcol[col][0], l1 = bcol[col][1], l2 = bcol[col][2], l3 = bcol[col][3];
				for (int row = 0; row < 4; row++)
					io_skinned_mvp[col * 4 + row] = base_mvp[0 + row] * l0 + base_mvp[4 + row] * l1 + base_mvp[8 + row] * l2 + base_mvp[12 + row] * l3;
			}
			t->mvp = io_skinned_mvp;
			return 1;
		}
		if (bbi != b || bbw != b)
			return 0;
		t->bones = bones;
		t->nbones = usz / 48u;
		t->bi_store = bbi->ptr;
		t->bi_offset = cur_vao->vertex_attrib_offsets[bi];
		t->bi_stride = cur_vao->vertex_stream_config[bi].stride;
		t->bi_components = cbi->componentCount;
		t->bi_size = (uint32_t)bbi->size;
		t->bw_store = bbw->ptr;
		t->bw_offset = cur_vao->vertex_attrib_offsets[bw];
		t->bw_stride = cur_vao->vertex_stream_config[bw].stride;
		t->bw_size = (uint32_t)bbw->size;
	}
	t->mvp = base_mvp;
	return 1;
}
#endif
