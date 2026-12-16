#include <metal_stdlib>
using namespace metal;

struct Primitive {
    float4 rect;   // x, y, w, h (physical px)
    float4 clip;   // min_x, min_y, max_x, max_y (physical px)
    float4 uv;     // u0, v0, u1, v1
    uint color0;   // RGBA8 primary / gradient start
    uint color1;   // RGBA8 border / gradient end
    uint rbk;      // [0..8] radius | [8..16] blur | [16..24] kind | [24..32] flags
    uint border;   // [0..8] border_px | [8..16] shadow_dy | [16..32] reserved
};

struct Push {
    float2 viewport;
};

struct VsOut {
    float4 position [[position]];
    float2 v_pos;
    float2 v_uv;
    uint v_idx [[flat]];
};

constant float2 CORNERS[6] = {
    float2(0.0, 0.0),
    float2(1.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 1.0),
};

constant uint KIND_RECT     = 0u;
constant uint KIND_GRADIENT = 1u;
constant uint KIND_GLYPH    = 2u;
constant uint KIND_SHADOW   = 3u;
constant uint KIND_IMAGE    = 4u;
constant uint KIND_STAGE    = 5u;

static inline float4 unpack_rgba(uint c) {
    return float4(
        float((c >> 24u) & 0xFFu),
        float((c >> 16u) & 0xFFu),
        float((c >> 8u)  & 0xFFu),
        float(c & 0xFFu)
    ) / 255.0;
}

static inline float sd_rounded_box(float2 p, float2 half_size, float r) {
    float2 q = abs(p) - half_size + float2(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

static inline float ign(float2 p) {
    return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715))));
}

vertex VsOut uber_vert(
    uint vertex_id [[vertex_id]],
    uint instance_id [[instance_id]],
    const device Primitive *prims [[buffer(0)]],
    constant Push &pc [[buffer(1)]]
) {
    Primitive p = prims[instance_id];
    float2 c = CORNERS[vertex_id];
    float blur = float((p.rbk >> 8u) & 0xFFu);
    float sdy  = float((p.border >> 8u) & 0xFFu);

    // Expand quad by blur radius + shadow offset so analytical shadow fits cleanly.
    float2 p0 = p.rect.xy - float2(blur, blur);
    float2 p1 = p.rect.xy + p.rect.zw + float2(blur, blur + sdy);
    float2 pos = mix(p0, p1, c);

    // Metal NDC has +Y pointing up, while vellum pixel coordinates have +Y pointing down.
    float2 ndc = float2(
        (pos.x / pc.viewport.x) * 2.0 - 1.0,
        1.0 - (pos.y / pc.viewport.y) * 2.0
    );

    VsOut out;
    out.position = float4(ndc, 0.0, 1.0);
    out.v_pos = pos;
    out.v_uv  = mix(p.uv.xy, p.uv.zw, c);
    out.v_idx = instance_id;
    return out;
}

fragment float4 uber_frag(
    VsOut in [[stage_in]],
    const device Primitive *prims [[buffer(0)]],
    texture2d<float> u_glyph_atlas [[texture(0)]],
    texture2d<float> u_image_atlas [[texture(1)]],
    texture2d<float> u_stage_tex [[texture(2)]],
    sampler s_glyph [[sampler(0)]],
    sampler s_image [[sampler(1)]],
    sampler s_stage [[sampler(2)]]
) {
    Primitive p = prims[in.v_idx];

    // Per-primitive scissor clip — never breaks the single draw call!
    if (in.v_pos.x < p.clip.x || in.v_pos.y < p.clip.y || in.v_pos.x > p.clip.z || in.v_pos.y > p.clip.w) {
        discard_fragment();
    }

    uint kind     = (p.rbk >> 16u) & 0xFFu;
    float radius  = float(p.rbk & 0xFFu);
    float blur    = float((p.rbk >> 8u) & 0xFFu);
    float bw      = float(p.border & 0xFFu);
    float sdy     = float((p.border >> 8u) & 0xFFu);

    float4 c0 = unpack_rgba(p.color0);
    float4 c1 = unpack_rgba(p.color1);

    if (kind == KIND_GLYPH) {
        float cov = u_glyph_atlas.sample(s_glyph, in.v_uv).r;
        if (cov < 0.004) discard_fragment();
        return float4(c0.rgb, c0.a * cov);
    }

    // Crisp axis-aligned rects: bypass SDF smoothstep AA feather so adjacent terminal cells,
    // half-block graphics, and 1px box-drawing strokes have zero subpixel seams.
    if (kind == KIND_RECT && radius < 0.5 && bw < 0.5) {
        if (c0.a < 0.003) discard_fragment();
        return c0;
    }

    float2 half_sz = p.rect.zw * 0.5;
    float2 center  = p.rect.xy + half_sz;
    float r = min(radius, min(half_sz.x, half_sz.y));

    if (kind == KIND_SHADOW) {
        float d = sd_rounded_box(in.v_pos - (center + float2(0.0, sdy)), half_sz, r);
        float alpha = 1.0 - smoothstep(-blur * 0.35, max(blur, 1.0), d);
        if (alpha < 0.003) discard_fragment();
        return float4(c0.rgb, c0.a * alpha);
    }

    float d = sd_rounded_box(in.v_pos - center, half_sz, r);
    float aa = 0.75;
    float fill_mask = 1.0 - smoothstep(-aa, aa, d);
    if (fill_mask < 0.003) discard_fragment();

    float4 fill = c0;
    if (kind == KIND_GRADIENT) {
        float2 rel = clamp((in.v_pos - p.rect.xy) / max(p.rect.zw, float2(1.0)), 0.0, 1.0);
        float t = rel.y;
        float4 p0 = float4(c0.rgb * c0.a, c0.a);
        float4 p1 = float4(c1.rgb * c1.a, c1.a);
        float4 pm = mix(p0, p1, t);
        fill = pm.a > 1e-4 ? float4(pm.rgb / pm.a, pm.a) : float4(0.0);
        if (fill.a > 1e-4) {
            float dither = (ign(in.position.xy) - 0.5) / 255.0 * 1.5;
            fill.rgb = clamp(fill.rgb + float3(dither), 0.0, 1.0);
        }
    } else if (kind == KIND_IMAGE) {
        float4 tex = u_image_atlas.sample(s_image, in.v_uv);
        fill = float4(tex.rgb, tex.a * c0.a);
    } else if (kind == KIND_STAGE) {
        float4 tex = u_stage_tex.sample(s_stage, in.v_uv);
        fill = float4(tex.rgb, tex.a * c0.a);
    }

    if (bw > 0.0) {
        float inner_mask = 1.0 - smoothstep(-aa, aa, d + bw);
        float ba = c1.a * (1.0 - inner_mask);
        float4 pm_fill = float4(fill.rgb * fill.a, fill.a);
        float4 pm_border = float4(c1.rgb * ba, ba);
        float4 pm = pm_border + pm_fill * (1.0 - ba);
        float out_a = pm.a * fill_mask;
        if (out_a < 0.003) discard_fragment();
        return float4(pm.rgb / pm.a, out_a);
    } else {
        float out_a = fill.a * fill_mask;
        if (out_a < 0.003) discard_fragment();
        return float4(fill.rgb, out_a);
    }
}
