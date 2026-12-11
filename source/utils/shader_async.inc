/* Stage-independent texCoordMap[10] builder, preprocessed GLSL interface
 * scanner, and background SceShaccCg compilation pipeline for vitaGL.
 * Pure-C core compiles on host when VGL_SHADER_ASYNC_HOST_TEST is defined. */
#ifndef VGL_SHADER_ASYNC_INC
#define VGL_SHADER_ASYNC_INC

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdio.h>

#ifdef VGL_SHADER_ASYNC_HOST_TEST
typedef uint8_t GLboolean;
typedef uint32_t GLenum;
typedef int32_t GLint;
typedef uint32_t GLuint;
#ifndef GL_TRUE
#define GL_TRUE 1
#define GL_FALSE 0
#endif
#ifndef GL_VERTEX_SHADER
#define GL_VERTEX_SHADER   0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_FLOAT           0x1406
#define GL_FLOAT_VEC2      0x8B50
#define GL_FLOAT_VEC3      0x8B51
#define GL_FLOAT_VEC4      0x8B52
#define GL_INT             0x1404
#define GL_INT_VEC2        0x8B53
#define GL_INT_VEC3        0x8B54
#define GL_INT_VEC4        0x8B55
#define GL_BOOL            0x8B56
#define GL_BOOL_VEC2       0x8B57
#define GL_BOOL_VEC3       0x8B58
#define GL_BOOL_VEC4       0x8B59
#define GL_FLOAT_MAT2      0x8B5A
#define GL_FLOAT_MAT3      0x8B5B
#define GL_FLOAT_MAT4      0x8B5C
#define GL_SAMPLER_2D      0x8B5E
#define GL_SAMPLER_CUBE    0x8B60
#endif
#ifndef SCE_GXM_PARAMETER_TYPE_F32
#define SCE_GXM_PARAMETER_TYPE_F32 0
#define SCE_GXM_PARAMETER_TYPE_F16 1
#define SCE_GXM_PARAMETER_TYPE_S32 8
#endif
#ifndef MAX_CG_TEXCOORD_ID
#define MAX_CG_TEXCOORD_ID 10
#define MAX_CG_COLOR_ID 2
typedef struct {
	char texcoord_names[MAX_CG_TEXCOORD_ID][64];
	char color_names[MAX_CG_COLOR_ID][64];
	GLboolean texcoord_used[MAX_CG_TEXCOORD_ID];
	GLboolean color_used[MAX_CG_COLOR_ID];
} binds_map;
#endif
#ifndef UNIFORM_DATA_DEFINED
#define UNIFORM_DATA_DEFINED
typedef enum {
	UNIFORM_DATA,
	UNIFORM_SAMPLER,
	UNIFORM_CUBE_SAMPLER
} uniform_type;
#endif
#endif /* VGL_SHADER_ASYNC_HOST_TEST */

#ifndef GL_BOOL
#define GL_BOOL            0x8B56
#define GL_BOOL_VEC2       0x8B57
#define GL_BOOL_VEC3       0x8B58
#define GL_BOOL_VEC4       0x8B59
#endif

/* Build hardware texCoordMap[10] for sceGxmShaderPatcherCreateFragmentProgramForGles.
 * Every entry in out_map[0..9] is guaranteed to be in [0, 9].
 * Returns GL_TRUE iff at least one active fragment varying remaps to j != i. */
static GLboolean shd_build_texcoord_map(const binds_map *vs_sem, const binds_map *fs_sem, uint8_t out_map[10]) {
	GLboolean has_remap = GL_FALSE;
	for (int i = 0; i < 10; i++)
		out_map[i] = (uint8_t)i;
	if (!vs_sem || !fs_sem)
		return GL_FALSE;
	for (int i = 0; i < MAX_CG_TEXCOORD_ID; i++) {
		if (!fs_sem->texcoord_used[i] || !fs_sem->texcoord_names[i][0])
			continue;
		for (int j = 0; j < MAX_CG_TEXCOORD_ID; j++) {
			if (vs_sem->texcoord_used[j] && !strcmp(vs_sem->texcoord_names[j], fs_sem->texcoord_names[i])) {
				out_map[i] = (uint8_t)j;
				if (j != i)
					has_remap = GL_TRUE;
				break;
			}
		}
	}
	return has_remap;
}

#define SHD_MAX_DECL_UNIFORMS 64
#define SHD_MAX_DECL_ATTRIBS  16

typedef struct {
	char name[64];
	uint8_t kind;       /* UNIFORM_DATA / UNIFORM_SAMPLER / UNIFORM_CUBE_SAMPLER */
	uint8_t param_type; /* SCE_GXM_PARAMETER_TYPE_F32 / S32 */
	uint8_t comp_count; /* 1..4 */
	uint8_t mat_rows;   /* 1 for scalar/vec, 2/3/4 for mat2/3/4 */
	uint16_t gl_type;   /* GL_FLOAT_VEC4, GL_SAMPLER_2D, ... */
	uint16_t array_size;
} shd_decl_uniform;

typedef struct {
	char name[64];
	uint16_t gl_type;
	uint8_t comp_count;
} shd_decl_attrib;

typedef struct {
	shd_decl_uniform uniforms[SHD_MAX_DECL_UNIFORMS];
	uint16_t uniform_count;
	shd_decl_attrib attribs[SHD_MAX_DECL_ATTRIBS];
	uint8_t attrib_count;
	uint8_t needs_sync_link;
} shd_decl_info;

typedef struct {
	uint8_t uniform_count;
	uint8_t attrib_count;
	uint8_t needs_sync_link;
	uint8_t pad;
	/* Followed immediately by uniform_count * shd_decl_uniform + attrib_count * shd_decl_attrib */
} shd_decl_compact;

static inline size_t shd_decl_compact_bytes(uint8_t ucnt, uint8_t acnt) {
	return sizeof(shd_decl_compact) +
	       (size_t)ucnt * sizeof(shd_decl_uniform) +
	       (size_t)acnt * sizeof(shd_decl_attrib);
}

static void *shd_decl_pack_alloc(const shd_decl_info *src, void *(*alloc_fn)(size_t)) {
	if (!src || !alloc_fn)
		return NULL;
	uint8_t ucnt = src->uniform_count > SHD_MAX_DECL_UNIFORMS ? SHD_MAX_DECL_UNIFORMS : (uint8_t)src->uniform_count;
	uint8_t acnt = src->attrib_count > SHD_MAX_DECL_ATTRIBS ? SHD_MAX_DECL_ATTRIBS : src->attrib_count;
	size_t bytes = shd_decl_compact_bytes(ucnt, acnt);
	uint8_t *buf = (uint8_t *)alloc_fn(bytes);
	if (!buf)
		return NULL;
	shd_decl_compact *hdr = (shd_decl_compact *)buf;
	hdr->uniform_count = ucnt;
	hdr->attrib_count = acnt;
	hdr->needs_sync_link = src->needs_sync_link;
	hdr->pad = 0;
	uint8_t *p = buf + sizeof(shd_decl_compact);
	if (ucnt) {
		memcpy(p, src->uniforms, (size_t)ucnt * sizeof(shd_decl_uniform));
		p += (size_t)ucnt * sizeof(shd_decl_uniform);
	}
	if (acnt)
		memcpy(p, src->attribs, (size_t)acnt * sizeof(shd_decl_attrib));
	return buf;
}

static GLboolean shd_decl_unpack(const void *packed, shd_decl_info *out) {
	if (!packed || !out)
		return GL_FALSE;
	const shd_decl_compact *hdr = (const shd_decl_compact *)packed;
	if (hdr->uniform_count > SHD_MAX_DECL_UNIFORMS || hdr->attrib_count > SHD_MAX_DECL_ATTRIBS)
		return GL_FALSE;
	memset(out, 0, sizeof(*out));
	out->uniform_count = hdr->uniform_count;
	out->attrib_count = hdr->attrib_count;
	out->needs_sync_link = hdr->needs_sync_link;
	const uint8_t *p = (const uint8_t *)packed + sizeof(shd_decl_compact);
	if (hdr->uniform_count) {
		memcpy(out->uniforms, p, (size_t)hdr->uniform_count * sizeof(shd_decl_uniform));
		p += (size_t)hdr->uniform_count * sizeof(shd_decl_uniform);
	}
	if (hdr->attrib_count)
		memcpy(out->attribs, p, (size_t)hdr->attrib_count * sizeof(shd_decl_attrib));
	return GL_TRUE;
}

static const char *shd_cg_rename_name(const char *name) {
	if (!strcmp(name, "texture")) return "vgl_tex";
	if (!strcmp(name, "Texture")) return "Vgl_tex";
	if (!strcmp(name, "matrix"))  return "_matrix";
	if (!strcmp(name, "Matrix"))  return "_Matrix";
	if (!strcmp(name, "sampler")) return "_sampler";
	return name;
}

static inline uint32_t shd_decl_word_count(uint8_t comp_count, uint8_t mat_rows, uint16_t array_size) {
	uint32_t c = comp_count ? comp_count : 1u;
	uint32_t r = mat_rows ? mat_rows : 1u;
	uint32_t a = array_size ? array_size : 1u;
	return c * r * a;
}

static const char *shd_skip_ws_comments(const char *p) {
	for (;;) {
		while (*p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n'))
			p++;
		if (p[0] == '/' && p[1] == '/') {
			p += 2;
			while (*p && *p != '\n') p++;
		} else if (p[0] == '/' && p[1] == '*') {
			p += 2;
			while (*p && !(p[0] == '*' && p[1] == '/')) p++;
			if (*p) p += 2;
		} else {
			break;
		}
	}
	return p;
}

static const char *shd_read_ident(const char *p, char *out, size_t cap) {
	p = shd_skip_ws_comments(p);
	size_t n = 0;
	if (*p && (isalpha((unsigned char)*p) || *p == '_')) {
		while (*p && (isalnum((unsigned char)*p) || *p == '_')) {
			if (n + 1 < cap)
				out[n++] = *p;
			p++;
		}
	}
	out[n] = 0;
	return p;
}

static int shd_is_precision_qual(const char *tok) {
	return !strcmp(tok, "lowp") || !strcmp(tok, "mediump") || !strcmp(tok, "highp") ||
	       !strcmp(tok, "const") || !strcmp(tok, "invariant");
}

static int shd_parse_glsl_type(const char *tok, uint8_t *kind, uint8_t *param_type,
                               uint8_t *comp, uint8_t *rows, uint16_t *gl_type) {
	*kind = UNIFORM_DATA;
	*param_type = SCE_GXM_PARAMETER_TYPE_F32;
	*rows = 1;
	if (!strcmp(tok, "float") || !strcmp(tok, "half")) {
		*comp = 1; *gl_type = GL_FLOAT; return 1;
	}
	if (!strcmp(tok, "vec2") || !strcmp(tok, "float2") || !strcmp(tok, "half2")) {
		*comp = 2; *gl_type = GL_FLOAT_VEC2; return 1;
	}
	if (!strcmp(tok, "vec3") || !strcmp(tok, "float3") || !strcmp(tok, "half3")) {
		*comp = 3; *gl_type = GL_FLOAT_VEC3; return 1;
	}
	if (!strcmp(tok, "vec4") || !strcmp(tok, "float4") || !strcmp(tok, "half4")) {
		*comp = 4; *gl_type = GL_FLOAT_VEC4; return 1;
	}
	if (!strcmp(tok, "int") || !strcmp(tok, "bool")) {
		*param_type = SCE_GXM_PARAMETER_TYPE_S32; *comp = 1; *gl_type = !strcmp(tok, "bool") ? GL_BOOL : GL_INT; return 1;
	}
	if (!strcmp(tok, "ivec2") || !strcmp(tok, "bvec2") || !strcmp(tok, "int2")) {
		*param_type = SCE_GXM_PARAMETER_TYPE_S32; *comp = 2; *gl_type = tok[0] == 'b' ? GL_BOOL_VEC2 : GL_INT_VEC2; return 1;
	}
	if (!strcmp(tok, "ivec3") || !strcmp(tok, "bvec3") || !strcmp(tok, "int3")) {
		*param_type = SCE_GXM_PARAMETER_TYPE_S32; *comp = 3; *gl_type = tok[0] == 'b' ? GL_BOOL_VEC3 : GL_INT_VEC3; return 1;
	}
	if (!strcmp(tok, "ivec4") || !strcmp(tok, "bvec4") || !strcmp(tok, "int4")) {
		*param_type = SCE_GXM_PARAMETER_TYPE_S32; *comp = 4; *gl_type = tok[0] == 'b' ? GL_BOOL_VEC4 : GL_INT_VEC4; return 1;
	}
	if (!strcmp(tok, "mat2") || !strcmp(tok, "float2x2")) {
		*comp = 2; *rows = 2; *gl_type = GL_FLOAT_MAT2; return 1;
	}
	if (!strcmp(tok, "mat3") || !strcmp(tok, "float3x3")) {
		*comp = 3; *rows = 3; *gl_type = GL_FLOAT_MAT3; return 1;
	}
	if (!strcmp(tok, "mat4") || !strcmp(tok, "float4x4")) {
		*comp = 4; *rows = 4; *gl_type = GL_FLOAT_MAT4; return 1;
	}
	if (!strcmp(tok, "sampler2D") || !strcmp(tok, "samplerExternalOES")) {
		*kind = UNIFORM_SAMPLER; *param_type = SCE_GXM_PARAMETER_TYPE_S32;
		*comp = 1; *gl_type = GL_SAMPLER_2D; return 1;
	}
	if (!strcmp(tok, "samplerCube")) {
		*kind = UNIFORM_CUBE_SAMPLER; *param_type = SCE_GXM_PARAMETER_TYPE_S32;
		*comp = 1; *gl_type = GL_SAMPLER_CUBE; return 1;
	}
	return 0;
}

static void shd_parse_preprocessed_decls(const char *src, GLenum stage, shd_decl_info *out) {
	memset(out, 0, sizeof(*out));
	if (!src) {
		out->needs_sync_link = 1;
		return;
	}
	int depth = 0;
	const char *p = src;
	while (*p) {
		p = shd_skip_ws_comments(p);
		if (!*p) break;
		if (*p == '{') { depth++; p++; continue; }
		if (*p == '}') { if (depth > 0) depth--; p++; continue; }
		if (depth > 0) { p++; continue; }
		if (*p == '#') {
			while (*p && *p != '\n') p++;
			continue;
		}
		if (!(isalpha((unsigned char)*p) || *p == '_')) {
			p++;
			continue;
		}
		char kw[64];
		p = shd_read_ident(p, kw, sizeof(kw));
		int is_uniform = !strcmp(kw, "uniform");
		int is_attrib = (stage == GL_VERTEX_SHADER) && !strcmp(kw, "attribute");
		if (!is_uniform && !is_attrib)
			continue;

		char typ[64];
		for (;;) {
			p = shd_read_ident(p, typ, sizeof(typ));
			if (!typ[0] || !shd_is_precision_qual(typ))
				break;
		}
		p = shd_skip_ws_comments(p);
		if (is_uniform && *p == '{') {
			/* Uniform Buffer Object block: link synchronously so UBO reflection is exact */
			out->needs_sync_link = 1;
			continue;
		}
		uint8_t kind = 0, ptype = 0, comp = 1, rows = 1;
		uint16_t gl_type = GL_FLOAT;
		if (!shd_parse_glsl_type(typ, &kind, &ptype, &comp, &rows, &gl_type)) {
			/* Unknown struct or custom type -> sync link */
			out->needs_sync_link = 1;
			while (*p && *p != ';' && *p != '{') p++;
			if (*p == ';') p++;
			continue;
		}

		for (;;) {
			char name[64];
			p = shd_read_ident(p, name, sizeof(name));
			if (!name[0]) {
				while (*p && *p != ';') p++;
				if (*p == ';') p++;
				break;
			}
			uint16_t arr = 1;
			p = shd_skip_ws_comments(p);
			if (*p == '[') {
				p++;
				p = shd_skip_ws_comments(p);
				long v = strtol(p, NULL, 10);
				if (v > 0 && v < 4096)
					arr = (uint16_t)v;
				else
					out->needs_sync_link = 1;
				while (*p && *p != ']') p++;
				if (*p == ']') p++;
			}
			p = shd_skip_ws_comments(p);
			if (*p == '=') {
				/* Initializer expression; skip to ',' or ';' */
				int paren = 0;
				while (*p && !(*p == ';' || (*p == ',' && paren == 0))) {
					if (*p == '(') paren++;
					else if (*p == ')' && paren > 0) paren--;
					p++;
				}
			} else if (*p == ':') {
				/* Cg semantic (e.g. BoneMatrices[768] : BUFFER[0]); force sync link */
				out->needs_sync_link = 1;
				int paren = 0;
				while (*p && !(*p == ';' || (*p == ',' && paren == 0))) {
					if (*p == '(') paren++;
					else if (*p == ')' && paren > 0) paren--;
					p++;
				}
			}
			if (is_uniform) {
				if (!strcmp(name, "BoneMatrices") || !strcmp(name, "ViewportWH"))
					out->needs_sync_link = 1;
				if (out->uniform_count < SHD_MAX_DECL_UNIFORMS) {
					const char *cg_name = shd_cg_rename_name(name);
					shd_decl_uniform *u = &out->uniforms[out->uniform_count++];
					strncpy(u->name, cg_name, sizeof(u->name) - 1);
					u->name[sizeof(u->name) - 1] = 0;
					u->kind = kind;
					u->param_type = ptype;
					u->comp_count = comp;
					u->mat_rows = rows;
					u->gl_type = gl_type;
					u->array_size = arr;
				} else {
					out->needs_sync_link = 1;
				}
			} else if (is_attrib) {
				if (out->attrib_count < SHD_MAX_DECL_ATTRIBS) {
					shd_decl_attrib *a = &out->attribs[out->attrib_count++];
					strncpy(a->name, name, sizeof(a->name) - 1);
					a->name[sizeof(a->name) - 1] = 0;
					a->gl_type = gl_type;
					a->comp_count = comp;
				} else {
					out->needs_sync_link = 1;
				}
			}
			p = shd_skip_ws_comments(p);
			if (*p == ',') {
				p++;
				continue;
			}
			if (*p == ';')
				p++;
			break;
		}
	}
}

#ifndef VGL_SHADER_ASYNC_HOST_TEST

/* Runtime mode: 0 = sync, 1 = pipelined async link w/ draw barrier (BioShock default),
 * 2 = full mid-frame non-blocking on display (blocks only on offscreen FBOs). */
static int vgl_shader_async_mode = HAVE_ASYNC_SHADERS;
static GLboolean vgl_shader_async_cfg_loaded = GL_FALSE;

static void shd_async_load_config(void) {
	if (vgl_shader_async_cfg_loaded)
		return;
	vgl_shader_async_cfg_loaded = GL_TRUE;
	char buf[32] = {0};
	SceUID fd = sceIoOpen("ux0:data/bioshock/loader/shader_async.txt", SCE_O_RDONLY, 0);
	if (fd < 0 && vgl_shader_cache_path[0]) {
		char alt[300];
		snprintf(alt, sizeof(alt), "%s/shader_async.txt", vgl_shader_cache_path);
		fd = sceIoOpen(alt, SCE_O_RDONLY, 0);
	}
	if (fd >= 0) {
		int n = sceIoRead(fd, buf, sizeof(buf) - 1);
		sceIoClose(fd);
		if (n > 0) {
			int v = atoi(buf);
			if (v >= 0 && v <= 2)
				vgl_shader_async_mode = v;
		}
	}
}

#define SHD_STAGE_SALT_VS   0x565348445F563231ull
#define SHD_STAGE_SALT_FS   0x465348445F563231ull
#define SHD_RAW_SALT_VS     0x524157565F563231ull
#define SHD_RAW_SALT_FS     0x524157465F563231ull
#define SHD_STAGE_SALT_POW1 0x504F57315F563231ull
#define SHD_POW1_NONE_MAGIC 0x30315056u /* "VP10" sentinel: no pow1 variant */

static inline uint64_t shd_compute_stage_hash(const shader *s) {
	uint64_t salt = (s->type == GL_VERTEX_SHADER ? SHD_STAGE_SALT_VS : SHD_STAGE_SALT_FS) ^
	                (glsl_precision_low ? 0x504C4F57ull : 0ull);
	return XXH3_64bits(s->source, s->size) ^ salt;
}

static inline uint64_t shd_compute_raw_stage_hash(const shader *s) {
	uint64_t salt = (s->type == GL_VERTEX_SHADER ? SHD_RAW_SALT_VS : SHD_RAW_SALT_FS) ^
	                (glsl_precision_low ? 0x504C4F57ull : 0ull) ^
	                ((uint64_t)compiler_opts << 16) ^
	                ((uint64_t)(compiler_fastmath & 1) << 8) ^
	                ((uint64_t)(compiler_fastprecision & 1) << 4) ^
	                (uint64_t)(compiler_fastint & 1);
	return XXH3_64bits(s->source, s->size) ^ salt;
}

static void *shd_decl_vgl_alloc(size_t sz) {
	return vglMalloc(sz);
}

static GLboolean shd_prog_needs_sync_link(const SceGxmProgram *prog) {
	if (!prog)
		return GL_TRUE;
	uint32_t cnt = sceGxmProgramGetParameterCount(prog);
	uint32_t *ptr = vglProgramGetParameterBase(prog);
	for (uint32_t i = 0; i < cnt; i++, ptr += 4) {
		const SceGxmProgramParameter *param = (const SceGxmProgramParameter *)ptr;
		SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(param);
		if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM_BUFFER)
			return GL_TRUE;
		if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM &&
		    sceGxmProgramParameterGetContainerIndex(param) != UBOS_NUM)
			return GL_TRUE;
		const char *pname = sceGxmProgramParameterGetName(param);
		if (pname && (!strcmp(pname, "BoneMatrices") || !strcmp(pname, "ViewportWH")))
			return GL_TRUE;
	}
	return GL_FALSE;
}

/* Extract shd_decl_info directly from a registered SceGxmProgram, or unpack compact decl_info. */
static GLboolean shd_get_stage_decls(const shader *s, shd_decl_info *out) {
	if (!s || !out || s->sync_link)
		return GL_FALSE;
	if (s->prog) {
		if (s->unif_blk)
			return GL_FALSE;
		memset(out, 0, sizeof(*out));
		uint32_t cnt = sceGxmProgramGetParameterCount(s->prog);
		uint32_t *ptr = vglProgramGetParameterBase(s->prog);
		for (uint32_t i = 0; i < cnt; i++, ptr += 4) {
			const SceGxmProgramParameter *param = (const SceGxmProgramParameter *)ptr;
			SceGxmParameterCategory cat = sceGxmProgramParameterGetCategory(param);
			if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM_BUFFER)
				return GL_FALSE;
			if (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM &&
			    sceGxmProgramParameterGetContainerIndex(param) != UBOS_NUM)
				return GL_FALSE;
			const char *pname = sceGxmProgramParameterGetName(param);
			if (!pname)
				continue;
			if (cat == SCE_GXM_PARAMETER_CATEGORY_SAMPLER ||
			    (cat == SCE_GXM_PARAMETER_CATEGORY_UNIFORM && sceGxmProgramParameterGetContainerIndex(param) == UBOS_NUM)) {
				if (!strcmp(pname, "BoneMatrices") || !strcmp(pname, "ViewportWH"))
					return GL_FALSE;
				if (out->uniform_count >= SHD_MAX_DECL_UNIFORMS)
					return GL_FALSE;
				shd_decl_uniform *u = &out->uniforms[out->uniform_count++];
				const char *br = strchr(pname, '[');
				size_t nlen = br ? (size_t)(br - pname) : strlen(pname);
				if (nlen >= sizeof(u->name))
					nlen = sizeof(u->name) - 1;
				memcpy(u->name, pname, nlen);
				u->name[nlen] = 0;
				if (cat == SCE_GXM_PARAMETER_CATEGORY_SAMPLER) {
					GLboolean is_cube = sceGxmProgramParameterIsSamplerCube(param);
					u->kind = is_cube ? UNIFORM_CUBE_SAMPLER : UNIFORM_SAMPLER;
					u->param_type = SCE_GXM_PARAMETER_TYPE_S32;
					u->comp_count = 1;
					u->mat_rows = 1;
					u->gl_type = is_cube ? GL_SAMPLER_CUBE : GL_SAMPLER_2D;
					u->array_size = 1;
				} else {
					uint8_t comp = (uint8_t)sceGxmProgramParameterGetComponentCount(param);
					uint32_t gxm_arr = sceGxmProgramParameterGetArraySize(param);
					SceGxmParameterType ptype = sceGxmProgramParameterGetType(param);
					GLboolean is_mat = GL_FALSE;
					for (matrix_uniform *m = s->mat; m; m = (matrix_uniform *)m->chain) {
						if (m->ptr == param) {
							is_mat = GL_TRUE;
							break;
						}
					}
					u->kind = UNIFORM_DATA;
					u->param_type = (uint8_t)ptype;
					u->comp_count = comp ? comp : 1;
					if (is_mat && comp >= 2 && comp <= 4 && gxm_arr >= comp) {
						u->mat_rows = comp;
						u->array_size = (uint16_t)(gxm_arr / comp);
						u->gl_type = (comp == 2) ? GL_FLOAT_MAT2 : (comp == 3 ? GL_FLOAT_MAT3 : GL_FLOAT_MAT4);
					} else {
						u->mat_rows = 1;
						u->array_size = gxm_arr > 0 ? (uint16_t)gxm_arr : 1;
						if (ptype == SCE_GXM_PARAMETER_TYPE_S32 || ptype == SCE_GXM_PARAMETER_TYPE_U32 ||
						    ptype == SCE_GXM_PARAMETER_TYPE_S16 || ptype == SCE_GXM_PARAMETER_TYPE_U16 ||
						    ptype == SCE_GXM_PARAMETER_TYPE_S8  || ptype == SCE_GXM_PARAMETER_TYPE_U8) {
							u->gl_type = (comp == 1) ? GL_INT : (comp == 2 ? GL_INT_VEC2 : (comp == 3 ? GL_INT_VEC3 : GL_INT_VEC4));
						} else {
							u->gl_type = (comp == 1) ? GL_FLOAT : (comp == 2 ? GL_FLOAT_VEC2 : (comp == 3 ? GL_FLOAT_VEC3 : GL_FLOAT_VEC4));
						}
					}
				}
			} else if (cat == SCE_GXM_PARAMETER_CATEGORY_ATTRIBUTE && s->type == GL_VERTEX_SHADER) {
				if (out->attrib_count >= SHD_MAX_DECL_ATTRIBS)
					return GL_FALSE;
				shd_decl_attrib *a = &out->attribs[out->attrib_count++];
				strncpy(a->name, pname, sizeof(a->name) - 1);
				a->name[sizeof(a->name) - 1] = 0;
				uint8_t comp = (uint8_t)sceGxmProgramParameterGetComponentCount(param);
				a->comp_count = comp ? comp : 1;
				a->gl_type = (comp == 1) ? GL_FLOAT : (comp == 2 ? GL_FLOAT_VEC2 : (comp == 3 ? GL_FLOAT_VEC3 : GL_FLOAT_VEC4));
			}
		}
		return GL_TRUE;
	}
	if (s->decl_info && shd_decl_unpack(s->decl_info, out))
		return !out->needs_sync_link;
	return GL_FALSE;
}

#define SHD_ASYNC_MAX_JOBS 256u
#define SHD_MAX_JOB_MATS   32u
#define SHD_MAX_JOB_UBOS   8u

typedef struct {
	uint8_t idx;
	char name[128];
} shd_job_ubo;

/* Serialize raw compiled GXP + reflection metadata on the worker thread (matches serialize_shader). */
static void *shd_worker_serialize(const void *gxp, uint32_t gxp_size,
                                  const uint32_t *mat_indices, uint32_t mat_count,
                                  const binds_map *sem,
#ifdef HAVE_GLSL_TEXTURE_SIZE
                                  const glsl_samplers_info *sized_samplers, uint8_t sized_samplers_num,
#endif
                                  const shd_job_ubo *ubos, uint32_t ubo_count,
                                  uint32_t *out_sz) {
	if (ubo_count > 16u)
		ubo_count = 16u;
	size_t sz = (1u + mat_count) * sizeof(uint32_t) + sizeof(binds_map) + sizeof(uint8_t) + gxp_size;
#ifdef HAVE_GLSL_TEXTURE_SIZE
	sz += sizeof(uint8_t) + sizeof(glsl_samplers_info) * sized_samplers_num;
#endif
	for (uint32_t i = 0; i < ubo_count; i++) {
		size_t nlen = strlen(ubos[i].name);
		if (nlen > 127u) nlen = 127u;
		sz += 2u + nlen;
	}
	uint8_t *buf = (uint8_t *)malloc(sz);
	if (!buf)
		return NULL;
	uint8_t *p = buf;
	memcpy(p, &mat_count, sizeof(uint32_t));
	p += sizeof(uint32_t);
	if (mat_count) {
		memcpy(p, mat_indices, mat_count * sizeof(uint32_t));
		p += mat_count * sizeof(uint32_t);
	}
	memcpy(p, sem, sizeof(binds_map));
	p += sizeof(binds_map);
#ifdef HAVE_GLSL_TEXTURE_SIZE
	*p++ = sized_samplers_num;
	if (sized_samplers_num) {
		memcpy(p, sized_samplers, sizeof(glsl_samplers_info) * sized_samplers_num);
		p += sizeof(glsl_samplers_info) * sized_samplers_num;
	}
#endif
	*p++ = (uint8_t)ubo_count;
	for (uint32_t i = 0; i < ubo_count; i++) {
		size_t nlen = strlen(ubos[i].name);
		if (nlen > 127u) nlen = 127u;
		*p++ = ubos[i].idx;
		*p++ = (uint8_t)nlen;
		if (nlen) {
			memcpy(p, ubos[i].name, nlen);
			p += nlen;
		}
	}
	memcpy(p, gxp, gxp_size);
	*out_sz = (uint32_t)sz;
	return buf;
}

typedef struct {
	uint8_t state; /* 0=free, 1=queued, 2=compiling, 3=done */
	uint8_t cancelled;
	uint8_t priority;
	uint16_t shader_slot;
	uint32_t gen;
	GLenum type;
	uint64_t stage_hash;
	uint64_t raw_hash;
	shark_opt opt_level;
	int32_t fastmath, fastprecision, fastint;
	char *cg_src;
	uint32_t cg_size;
	char *pow1_src;
	uint8_t want_pow1;
	binds_map semantics;
#ifdef HAVE_GLSL_TEXTURE_SIZE
	glsl_samplers_info sized_samplers[SCE_GXM_MAX_TEXTURE_UNITS];
	uint8_t sized_samplers_num;
#endif
	/* Worker outputs (heap-allocated with malloc, consumed on GL thread) */
	void *out_gxp;
	uint32_t out_gxp_size;
	uint32_t mat_indices[SHD_MAX_JOB_MATS];
	uint32_t mat_count;
	shd_job_ubo ubos[SHD_MAX_JOB_UBOS];
	uint32_t ubo_count;
	void *out_pow1_gxp;
	uint32_t out_pow1_size;
	int8_t out_pow1_state; /* 1=ready, -1=none */
} shd_async_job;

static shd_async_job shd_jobs[SHD_ASYNC_MAX_JOBS];
static SceKernelLwMutexWork shd_q_mutex;
static SceKernelLwMutexWork shd_shark_mutex;
static SceUID shd_work_sema = -1;
static SceUID shd_done_evf = -1;
static SceUID shd_worker_thread = -1;
static uint8_t shd_sync_inited = 0;

static void shd_sync_ensure_init(void) {
	if (shd_sync_inited)
		return;
	sceKernelCreateLwMutex(&shd_q_mutex, "vgl shd q", 0, 0, NULL);
	sceKernelCreateLwMutex(&shd_shark_mutex, "vgl shark lock", 0, 0, NULL);
	shd_work_sema = sceKernelCreateSema("vgl-shd-work", 0, 0, SHD_ASYNC_MAX_JOBS, NULL);
	shd_done_evf = sceKernelCreateEventFlag("vgl-shd-done", 0, 0, NULL);
	shd_sync_inited = 1;
}

static void shd_free_job_payloads(shd_async_job *j) {
	if (j->cg_src) { free(j->cg_src); j->cg_src = NULL; }
	if (j->pow1_src) { free(j->pow1_src); j->pow1_src = NULL; }
	if (j->out_gxp) { free(j->out_gxp); j->out_gxp = NULL; }
	if (j->out_pow1_gxp) { free(j->out_pow1_gxp); j->out_pow1_gxp = NULL; }
	j->out_gxp_size = 0;
	j->out_pow1_size = 0;
}

static uint32_t shd_wake_pending = 0;

static int shd_worker_main(SceSize args, void *argp) {
	(void)args;
	(void)argp;
	vgl_bg_shader_worker_tid = sceKernelGetThreadId();

	for (;;) {
		sceKernelWaitSema(shd_work_sema, 1, NULL);
		__atomic_store_n(&shd_wake_pending, 0u, __ATOMIC_SEQ_CST);

		for (;;) {
			/* Pick highest-priority queued job */
			int best = -1;
			sceKernelLockLwMutex(&shd_q_mutex, 1, NULL);
			for (int i = 0; i < (int)SHD_ASYNC_MAX_JOBS; i++) {
				if (shd_jobs[i].state == 1) {
					if (shd_jobs[i].cancelled) {
						shd_free_job_payloads(&shd_jobs[i]);
						shd_jobs[i].state = 0;
						continue;
					}
					if (best < 0 || shd_jobs[i].priority > shd_jobs[best].priority) {
						best = i;
						if (shd_jobs[i].priority)
							break;
					}
				}
			}
			if (best >= 0)
				shd_jobs[best].state = 2;
			sceKernelUnlockLwMutex(&shd_q_mutex, 1);

			if (best < 0)
				break;

		shd_async_job *j = &shd_jobs[best];
		uint32_t gxp_sz = j->cg_size;
		void *gxp_copy = NULL;
		uint32_t mat_cnt = 0;
		uint32_t ubo_cnt = 0;
		uint32_t mat_idx[SHD_MAX_JOB_MATS];
		shd_job_ubo ubo_list[SHD_MAX_JOB_UBOS];

		sceKernelLockLwMutex(&shd_shark_mutex, 1, NULL);
		if (!is_shark_online)
			start_shader_compiler();
		const SceGxmProgram *compiled = is_shark_online ? shark_compile_shader_extended(
			j->cg_src, &gxp_sz,
			j->type == GL_FRAGMENT_SHADER ? SHARK_FRAGMENT_SHADER : SHARK_VERTEX_SHADER,
			j->opt_level, j->fastmath, j->fastprecision, j->fastint) : NULL;
		if (compiled && gxp_sz > 0) {
			gxp_copy = malloc(gxp_sz);
			if (gxp_copy) {
				memcpy(gxp_copy, compiled, gxp_sz);
				SceShaccCgCompileOutput *cout = (SceShaccCgCompileOutput *)shark_get_internal_compile_output();
				SceShaccCgParameter param = cout ? sceShaccCgGetFirstParameter(cout) : NULL;
				while (param) {
					SceShaccCgParameterClass cls = sceShaccCgGetParameterClass(param);
					if (cls == SCE_SHACCCG_PARAMETERCLASS_MATRIX && mat_cnt < SHD_MAX_JOB_MATS) {
						const SceGxmProgramParameter *cp = sceGxmProgramFindParameterByName((const SceGxmProgram *)gxp_copy, sceShaccCgGetParameterName(param));
						if (cp)
							mat_idx[mat_cnt++] = sceGxmProgramParameterGetIndex((const SceGxmProgram *)gxp_copy, cp);
					} else if (cls == SCE_SHACCCG_PARAMETERCLASS_UNIFORMBLOCK && ubo_cnt < SHD_MAX_JOB_UBOS) {
						ubo_list[ubo_cnt].idx = sceShaccCgGetParameterBufferIndex(param);
						strncpy(ubo_list[ubo_cnt].name, sceShaccCgGetParameterName(param), sizeof(ubo_list[ubo_cnt].name) - 1);
						ubo_list[ubo_cnt].name[sizeof(ubo_list[ubo_cnt].name) - 1] = 0;
						ubo_cnt++;
					}
					param = sceShaccCgGetNextParameter(param);
				}
			}
		}
		shark_clear_output();

		void *pow1_copy = NULL;
		uint32_t pow1_sz = 0;
		int8_t pow1_state = -1;
#ifdef HAVE_POW1_VARIANT
		if (gxp_copy && j->pow1_src) {
			uint32_t psz = (uint32_t)strlen(j->pow1_src);
			const SceGxmProgram *pcomp = shark_compile_shader_extended(
				j->pow1_src, &psz, SHARK_FRAGMENT_SHADER,
				j->opt_level, j->fastmath, j->fastprecision, j->fastint);
			if (pcomp && psz > 0 && pow1_same_parameters((const SceGxmProgram *)gxp_copy, pcomp)) {
				pow1_copy = malloc(psz);
				if (pow1_copy) {
					memcpy(pow1_copy, pcomp, psz);
					pow1_sz = psz;
					pow1_state = 1;
				}
			}
			shark_clear_output();
		}
#endif
		sceKernelUnlockLwMutex(&shd_shark_mutex, 1);

		/* Write directly to shaders_v2.pak on the worker thread (zero GL-thread disk stall). */
#if defined(HAVE_SHADER_CACHE) && defined(HAVE_SHADER_PACK)
		if (gxp_copy && j->stage_hash) {
			uint32_t ser_sz = 0;
			void *ser = shd_worker_serialize(
				gxp_copy, gxp_sz, mat_idx, mat_cnt, &j->semantics,
#ifdef HAVE_GLSL_TEXTURE_SIZE
				j->sized_samplers, j->sized_samplers_num,
#endif
				ubo_list, ubo_cnt,
				&ser_sz);
			if (ser) {
				shd_pack_append_with_alias(vgl_shader_cache_path, j->stage_hash, j->raw_hash, ser, ser_sz);
				free(ser);
			}
#ifdef HAVE_POW1_VARIANT
			if (j->want_pow1) {
				uint64_t pow1_alias = j->raw_hash ? (j->raw_hash ^ SHD_STAGE_SALT_POW1) : 0;
				if (pow1_copy && pow1_sz > 0) {
					shd_pack_append_with_alias(vgl_shader_cache_path, j->stage_hash ^ SHD_STAGE_SALT_POW1, pow1_alias, pow1_copy, pow1_sz);
				} else {
					uint32_t sentinel = SHD_POW1_NONE_MAGIC;
					shd_pack_append_with_alias(vgl_shader_cache_path, j->stage_hash ^ SHD_STAGE_SALT_POW1, pow1_alias, &sentinel, sizeof(sentinel));
				}
			}
#endif
		}
#endif

		free(j->cg_src); j->cg_src = NULL;
		if (j->pow1_src) { free(j->pow1_src); j->pow1_src = NULL; }

		sceKernelLockLwMutex(&shd_q_mutex, 1, NULL);
		if (j->cancelled) {
			if (gxp_copy) free(gxp_copy);
			if (pow1_copy) free(pow1_copy);
			j->state = 0;
		} else {
			j->out_gxp = gxp_copy;
			j->out_gxp_size = gxp_copy ? gxp_sz : 0;
			j->mat_count = mat_cnt;
			if (mat_cnt) memcpy(j->mat_indices, mat_idx, mat_cnt * sizeof(uint32_t));
			j->ubo_count = ubo_cnt;
			if (ubo_cnt) memcpy(j->ubos, ubo_list, ubo_cnt * sizeof(shd_job_ubo));
			j->out_pow1_gxp = pow1_copy;
			j->out_pow1_size = pow1_sz;
			j->out_pow1_state = pow1_state;
			j->state = 3;
		}
		sceKernelUnlockLwMutex(&shd_q_mutex, 1);
		sceKernelSetEventFlag(shd_done_evf, 1u);
		}
	}
	return 0;
}

static GLboolean shd_async_ensure_worker(void) {
	shd_sync_ensure_init();
	if (shd_worker_thread >= 0)
		return GL_TRUE;
	shd_worker_thread = sceKernelCreateThread(
		"vgl-shd-async", shd_worker_main, 0x10000100 + 6, 0x40000, 0,
		SCE_KERNEL_CPU_MASK_USER_0 | SCE_KERNEL_CPU_MASK_USER_1 | SCE_KERNEL_CPU_MASK_USER_2, NULL);
	if (shd_worker_thread < 0)
		return GL_FALSE;
	sceKernelStartThread(shd_worker_thread, 0, NULL);
	return GL_TRUE;
}

static void shd_async_drain_finished(void);

static GLboolean shd_async_enqueue(shader *s, char *pow1_text, const shd_decl_info *decls) {
	if (!shd_async_ensure_worker())
		return GL_FALSE;

	/* Reclaim any completed worker jobs before looking for a free queue slot. */
	shd_async_drain_finished();

	char *cg_copy = (char *)malloc(s->size + 1);
	if (!cg_copy)
		return GL_FALSE;
	memcpy(cg_copy, s->source, s->size + 1);

	char *p1_copy = NULL;
	if (pow1_text) {
		size_t plen = strlen(pow1_text);
		p1_copy = (char *)malloc(plen + 1);
		if (p1_copy)
			memcpy(p1_copy, pow1_text, plen + 1);
	}

	void *di = NULL;
	if (decls)
		di = shd_decl_pack_alloc(decls, shd_decl_vgl_alloc);

	int slot = -1;
	sceKernelLockLwMutex(&shd_q_mutex, 1, NULL);
	for (int i = 0; i < (int)SHD_ASYNC_MAX_JOBS; i++) {
		if (shd_jobs[i].state == 0) {
			slot = i;
			break;
		}
	}
	if (slot < 0) {
		sceKernelUnlockLwMutex(&shd_q_mutex, 1);
		free(cg_copy);
		if (p1_copy) free(p1_copy);
		if (di) vgl_free(di);
		return GL_FALSE;
	}

	s->async_gen++;
	s->async_state = 1;
	if (s->decl_info)
		vgl_free(s->decl_info);
	s->decl_info = di;

	shd_async_job *j = &shd_jobs[slot];
	memset(j, 0, sizeof(*j));
	j->state = 1;
	j->shader_slot = s->slot;
	j->gen = s->async_gen;
	j->type = s->type;
	j->stage_hash = s->stage_hash;
	j->raw_hash = s->raw_hash;
	j->opt_level = compiler_opts;
	j->fastmath = compiler_fastmath;
	j->fastprecision = compiler_fastprecision;
	j->fastint = compiler_fastint;
	j->cg_src = cg_copy;
	j->cg_size = s->size;
	j->pow1_src = p1_copy;
#ifdef HAVE_POW1_VARIANT
	j->want_pow1 = (s->type == GL_FRAGMENT_SHADER && s->variant_state == 0) ? 1 : 0;
#endif
	memcpy(&j->semantics, &s->semantics, sizeof(binds_map));
#ifdef HAVE_GLSL_TEXTURE_SIZE
	j->sized_samplers_num = s->sized_samplers_num;
	if (s->sized_samplers_num)
		memcpy(j->sized_samplers, s->sized_samplers, sizeof(glsl_samplers_info) * s->sized_samplers_num);
#endif
	sceKernelUnlockLwMutex(&shd_q_mutex, 1);

	/* Free GL-thread copies immediately */
	vgl_free(s->source);
	s->source = NULL;
	if (pow1_text)
		vgl_free(pow1_text);

	if (__atomic_exchange_n(&shd_wake_pending, 1u, __ATOMIC_SEQ_CST) == 0u)
		sceKernelSignalSema(shd_work_sema, 1);
	return GL_TRUE;
}

/* Consume a finished worker job on the GL thread and register with SceGxmShaderPatcher. */
static GLboolean shd_async_consume_shader(shader *s, GLboolean wait) {
	if (!s || s->async_state != 1)
		return s && s->prog != NULL;

	for (;;) {
		int found = -1;
		int ready = 0;
		sceKernelLockLwMutex(&shd_q_mutex, 1, NULL);
		for (int i = 0; i < (int)SHD_ASYNC_MAX_JOBS; i++) {
			if (shd_jobs[i].state != 0 && shd_jobs[i].shader_slot == s->slot && shd_jobs[i].gen == s->async_gen) {
				found = i;
				if (shd_jobs[i].state == 3)
					ready = 1;
				else if (wait)
					shd_jobs[i].priority = 1;
				break;
			}
		}
		if (found < 0) {
			sceKernelUnlockLwMutex(&shd_q_mutex, 1);
			s->async_state = 2;
			return s->prog != NULL;
		}
		if (ready) {
			shd_async_job job = shd_jobs[found];
			shd_jobs[found].state = 0;
			shd_jobs[found].out_gxp = NULL;
			shd_jobs[found].out_pow1_gxp = NULL;
			sceKernelUnlockLwMutex(&shd_q_mutex, 1);

			if (job.out_gxp && job.out_gxp_size > 0) {
				SceGxmProgram *res = (SceGxmProgram *)vglMalloc(job.out_gxp_size);
				if (res) {
					vgl_fast_memcpy(res, job.out_gxp, job.out_gxp_size);
					int r = sceGxmShaderPatcherRegisterProgram(gxm_shader_patcher, res, &s->id);
					if (r == 0) {
						s->prog = res;
						s->size = job.out_gxp_size;
						s->unif_buf_size = sceGxmProgramGetDefaultUniformBufferSize(res);
						uint32_t *pbase = vglProgramGetParameterBase(s->prog);
						for (uint32_t k = 0; k < job.mat_count; k++) {
							matrix_uniform *m = (matrix_uniform *)vglMalloc(sizeof(matrix_uniform));
							if (m) {
								m->ptr = (const SceGxmProgramParameter *)(pbase + job.mat_indices[k] * 4u);
								m->chain = s->mat;
								s->mat = m;
							}
						}
						for (uint32_t k = 0; k < job.ubo_count; k++) {
							block_uniform *b = (block_uniform *)vglMalloc(sizeof(block_uniform));
							if (b) {
								b->idx = job.ubos[k].idx;
								strcpy(b->name, job.ubos[k].name);
								b->chain = s->unif_blk;
								s->unif_blk = b;
							}
						}
#ifdef HAVE_POW1_VARIANT
						if (job.out_pow1_gxp && job.out_pow1_size > 0) {
							SceGxmProgram *p1 = (SceGxmProgram *)vglMalloc(job.out_pow1_size);
							if (p1) {
								vgl_fast_memcpy(p1, job.out_pow1_gxp, job.out_pow1_size);
								pow1_variant_register(s, p1);
							}
						} else if (job.want_pow1) {
							s->variant_state = -1;
						}
#endif
					} else {
						vgl_free(res);
					}
				}
			}
			if (job.out_gxp) free(job.out_gxp);
			if (job.out_pow1_gxp) free(job.out_pow1_gxp);
			s->async_state = 2;
			if (s->decl_info) {
				vgl_free(s->decl_info);
				s->decl_info = NULL;
			}
			return s->prog != NULL;
		}
		sceKernelUnlockLwMutex(&shd_q_mutex, 1);

		if (!wait)
			return GL_FALSE;
		SceUInt32 out_bits = 0;
		SceUInt32 timeout = 2000; /* 2 ms fallback wakeup */
		sceKernelWaitEventFlag(shd_done_evf, 1u, SCE_EVENT_WAITOR | SCE_EVENT_WAITCLEAR, &out_bits, &timeout);
	}
}

static void shd_async_promote_shader(shader *s) {
	if (!s || s->async_state != 1 || !shd_sync_inited)
		return;
	sceKernelLockLwMutex(&shd_q_mutex, 1, NULL);
	for (int i = 0; i < (int)SHD_ASYNC_MAX_JOBS; i++) {
		if (shd_jobs[i].state == 1 && shd_jobs[i].shader_slot == s->slot && shd_jobs[i].gen == s->async_gen) {
			shd_jobs[i].priority = 1;
			break;
		}
	}
	sceKernelUnlockLwMutex(&shd_q_mutex, 1);
}

static void shd_async_cancel_shader(shader *s) {
	if (!s)
		return;
	if (s->async_state == 1 && shd_sync_inited) {
		sceKernelLockLwMutex(&shd_q_mutex, 1, NULL);
		for (int i = 0; i < (int)SHD_ASYNC_MAX_JOBS; i++) {
			if (shd_jobs[i].state != 0 && shd_jobs[i].shader_slot == s->slot && shd_jobs[i].gen == s->async_gen) {
				if (shd_jobs[i].state == 1 || shd_jobs[i].state == 3) {
					shd_free_job_payloads(&shd_jobs[i]);
					shd_jobs[i].state = 0;
				} else {
					shd_jobs[i].cancelled = 1;
				}
				break;
			}
		}
		sceKernelUnlockLwMutex(&shd_q_mutex, 1);
		s->async_state = 0;
	}
	if (s->decl_info) {
		vgl_free(s->decl_info);
		s->decl_info = NULL;
	}
}

#endif /* !VGL_SHADER_ASYNC_HOST_TEST */
#endif /* VGL_SHADER_ASYNC_INC */
