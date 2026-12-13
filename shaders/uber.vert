#version 450

struct Primitive {
    vec4 rect;    // x, y, w, h (physical px)
    vec4 clip;    // min_x, min_y, max_x, max_y (physical px)
    vec4 uv;      // u0, v0, u1, v1
    uint color0;  // RGBA8 primary / gradient start
    uint color1;  // RGBA8 border / gradient end
    uint rbk;     // [0..8] radius | [8..16] blur | [16..24] kind | [24..32] flags
    uint border;  // [0..8] border_px | [8..16] shadow_dy | [16..32] reserved
};

layout(set = 0, binding = 0, std430) readonly buffer Primitives {
    Primitive prims[];
};

layout(push_constant) uniform Push {
    vec2 viewport;
} pc;

layout(location = 0) out vec2 v_pos;
layout(location = 1) out vec2 v_uv;
layout(location = 2) flat out uint v_idx;

const vec2 CORNERS[6] = vec2[6](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(1.0, 1.0),
    vec2(0.0, 0.0),
    vec2(1.0, 1.0),
    vec2(0.0, 1.0)
);

void main() {
    Primitive p = prims[gl_InstanceIndex];
    vec2 c = CORNERS[gl_VertexIndex];
    float blur = float((p.rbk >> 8u) & 0xFFu);
    float sdy  = float((p.border >> 8u) & 0xFFu);

    // Expand quad by blur radius + shadow offset so analytical shadow fits cleanly.
    vec2 p0 = p.rect.xy - vec2(blur, blur);
    vec2 p1 = p.rect.xy + p.rect.zw + vec2(blur, blur + sdy);
    vec2 pos = mix(p0, p1, c);

    v_pos = pos;
    v_uv  = mix(p.uv.xy, p.uv.zw, c);
    v_idx = gl_InstanceIndex;

    vec2 ndc = (pos / pc.viewport) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
