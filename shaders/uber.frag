#version 450

struct Primitive {
    vec4 rect;
    vec4 clip;
    vec4 uv;
    uint color0;
    uint color1;
    uint rbk;
    uint border;
};

layout(set = 0, binding = 0, std430) readonly buffer Primitives {
    Primitive prims[];
};

layout(set = 0, binding = 1) uniform sampler2D u_glyph_atlas;
layout(set = 0, binding = 2) uniform sampler2D u_image_atlas;
layout(set = 0, binding = 3) uniform sampler2D u_stage_tex;

layout(location = 0) in vec2 v_pos;
layout(location = 1) in vec2 v_uv;
layout(location = 2) flat in uint v_idx;

layout(location = 0) out vec4 out_color;

const uint KIND_RECT     = 0u;
const uint KIND_GRADIENT = 1u;
const uint KIND_GLYPH    = 2u;
const uint KIND_SHADOW   = 3u;
const uint KIND_IMAGE    = 4u;
const uint KIND_STAGE    = 5u;

vec4 unpack_rgba(uint c) {
    return vec4(
        float((c >> 24u) & 0xFFu),
        float((c >> 16u) & 0xFFu),
        float((c >> 8u)  & 0xFFu),
        float(c & 0xFFu)
    ) / 255.0;
}

float sd_rounded_box(vec2 p, vec2 half_size, float r) {
    vec2 q = abs(p) - half_size + vec2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
    Primitive p = prims[v_idx];

    // Per-primitive scissor clip — never breaks the single draw call!
    if (v_pos.x < p.clip.x || v_pos.y < p.clip.y || v_pos.x > p.clip.z || v_pos.y > p.clip.w) {
        discard;
    }

    uint kind     = (p.rbk >> 16u) & 0xFFu;
    float radius  = float(p.rbk & 0xFFu);
    float blur    = float((p.rbk >> 8u) & 0xFFu);
    float bw      = float(p.border & 0xFFu);
    float sdy     = float((p.border >> 8u) & 0xFFu);

    vec4 c0 = unpack_rgba(p.color0);
    vec4 c1 = unpack_rgba(p.color1);

    if (kind == KIND_GLYPH) {
        float cov = texture(u_glyph_atlas, v_uv).r;
        if (cov < 0.004) discard;
        out_color = vec4(c0.rgb, c0.a * cov);
        return;
    }

    // Crisp axis-aligned rects: bypass SDF smoothstep AA feather so adjacent terminal cells,
    // half-block graphics, and 1px box-drawing strokes have zero subpixel seams.
    if (kind == KIND_RECT && radius < 0.5 && bw < 0.5) {
        if (c0.a < 0.003) discard;
        out_color = c0;
        return;
    }

    vec2 half_sz = p.rect.zw * 0.5;
    vec2 center  = p.rect.xy + half_sz;
    float r = min(radius, min(half_sz.x, half_sz.y));

    if (kind == KIND_SHADOW) {
        float d = sd_rounded_box(v_pos - (center + vec2(0.0, sdy)), half_sz, r);
        float alpha = 1.0 - smoothstep(-blur * 0.35, max(blur, 1.0), d);
        if (alpha < 0.003) discard;
        out_color = vec4(c0.rgb, c0.a * alpha);
        return;
    }

    float d = sd_rounded_box(v_pos - center, half_sz, r);
    float aa = 0.75;
    float fill_mask = 1.0 - smoothstep(-aa, aa, d);
    if (fill_mask < 0.003) discard;

    vec4 fill = c0;
    if (kind == KIND_GRADIENT) {
        vec2 rel = clamp((v_pos - p.rect.xy) / max(p.rect.zw, vec2(1.0)), 0.0, 1.0);
        float t = rel.y;
        vec4 p0 = vec4(c0.rgb * c0.a, c0.a);
        vec4 p1 = vec4(c1.rgb * c1.a, c1.a);
        vec4 pm = mix(p0, p1, t);
        fill = pm.a > 1e-4 ? vec4(pm.rgb / pm.a, pm.a) : vec4(0.0);
        if (fill.a > 1e-4) {
            float dither = (ign(gl_FragCoord.xy) - 0.5) / 255.0 * 1.5;
            fill.rgb = clamp(fill.rgb + vec3(dither), 0.0, 1.0);
        }
    } else if (kind == KIND_IMAGE) {
        vec4 tex = texture(u_image_atlas, v_uv);
        fill = vec4(tex.rgb, tex.a * c0.a);
    } else if (kind == KIND_STAGE) {
        vec4 tex = texture(u_stage_tex, v_uv);
        fill = vec4(tex.rgb, tex.a * c0.a);
    }

    if (bw > 0.0) {
        float inner_mask = 1.0 - smoothstep(-aa, aa, d + bw);
        float ba = c1.a * (1.0 - inner_mask);
        vec4 pm_fill = vec4(fill.rgb * fill.a, fill.a);
        vec4 pm_border = vec4(c1.rgb * ba, ba);
        vec4 pm = pm_border + pm_fill * (1.0 - ba);
        float out_a = pm.a * fill_mask;
        if (out_a < 0.003) discard;
        out_color = vec4(pm.rgb / pm.a, out_a);
    } else {
        float out_a = fill.a * fill_mask;
        if (out_a < 0.003) discard;
        out_color = vec4(fill.rgb, out_a);
    }
}
