//! 64-byte GPU primitive and zero-allocation draw list emitted straight into
//! the persistently mapped Vulkan SSBO.

use bytemuck::{Pod, Zeroable};

pub const KIND_RECT: u32 = 0;
pub const KIND_GRADIENT: u32 = 1;
pub const KIND_GLYPH: u32 = 2;
pub const KIND_SHADOW: u32 = 3;
pub const KIND_IMAGE: u32 = 4;
pub const KIND_STAGE: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Primitive {
    pub rect: [f32; 4],
    pub clip: [f32; 4],
    pub uv: [f32; 4],
    pub color0: u32,
    pub color1: u32,
    pub rbk: u32,
    pub border: u32,
}

const _: () = assert!(std::mem::size_of::<Primitive>() == 64);

#[inline]
pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
    ((r as u32) << 24) | ((g as u32) << 16) | ((b as u32) << 8) | (a as u32)
}

#[inline]
pub fn modulate_alpha(color: u32, factor: f32) -> u32 {
    let base_a = (color & 0xFF) as f32;
    let next_a = (base_a * factor).round().clamp(0.0, 255.0) as u32;
    (color & 0xFFFF_FF00) | next_a
}

#[inline]
pub fn hit_rect(rect: [f32; 4], x: f32, y: f32) -> bool {
    x >= rect[0] && x <= rect[0] + rect[2] && y >= rect[1] && y <= rect[1] + rect[3]
}

#[inline]
fn pack_rbk(radius: f32, blur: f32, kind: u32) -> u32 {
    let r = (radius.round().clamp(0.0, 255.0)) as u32;
    let b = (blur.round().clamp(0.0, 255.0)) as u32;
    r | (b << 8) | ((kind & 0xFF) << 16)
}

#[inline]
fn pack_border(border_px: f32, shadow_dy: f32) -> u32 {
    let bw = (border_px.round().clamp(0.0, 255.0)) as u32;
    let dy = (shadow_dy.round().clamp(0.0, 255.0)) as u32;
    bw | (dy << 8)
}

pub struct DrawList {
    pub prims: Vec<Primitive>,
    clips: Vec<[f32; 4]>,
    pub max_prims: usize,
}

impl DrawList {
    pub fn new(max_prims: usize) -> Self {
        Self {
            prims: Vec::with_capacity(max_prims.min(2048)),
            clips: Vec::with_capacity(16),
            max_prims,
        }
    }

    pub fn begin(&mut self, width: f32, height: f32) {
        self.prims.clear();
        self.clips.clear();
        self.clips.push([0.0, 0.0, width, height]);
    }

    pub fn push_clip(&mut self, x: f32, y: f32, w: f32, h: f32) {
        let cur = *self.clips.last().unwrap_or(&[0.0, 0.0, 1e6, 1e6]);
        let next = [
            cur[0].max(x),
            cur[1].max(y),
            cur[2].min(x + w),
            cur[3].min(y + h),
        ];
        self.clips.push(next);
    }

    pub fn pop_clip(&mut self) {
        if self.clips.len() > 1 {
            self.clips.pop();
        }
    }

    #[inline]
    pub fn clip(&self) -> [f32; 4] {
        *self.clips.last().unwrap_or(&[0.0, 0.0, 1e6, 1e6])
    }

    #[inline]
    fn push(&mut self, p: Primitive) {
        if self.prims.len() < self.max_prims {
            self.prims.push(p);
        }
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, color: u32) {
        self.rect_bordered(x, y, w, h, radius, color, 0.0, 0);
    }

    pub fn rect_bordered(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        fill: u32,
        border_px: f32,
        border_color: u32,
    ) {
        self.push(Primitive {
            rect: [x, y, w, h],
            clip: self.clip(),
            uv: [0.0; 4],
            color0: fill,
            color1: border_color,
            rbk: pack_rbk(radius, 0.0, KIND_RECT),
            border: pack_border(border_px, 0.0),
        });
    }

    pub fn shadow(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        blur: f32,
        dy: f32,
        color: u32,
    ) {
        self.push(Primitive {
            rect: [x, y, w, h],
            clip: self.clip(),
            uv: [0.0; 4],
            color0: color,
            color1: 0,
            rbk: pack_rbk(radius, blur, KIND_SHADOW),
            border: pack_border(0.0, dy),
        });
    }

    pub fn gradient(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, top: u32, bottom: u32) {
        self.push(Primitive {
            rect: [x, y, w, h],
            clip: self.clip(),
            uv: [0.0; 4],
            color0: top,
            color1: bottom,
            rbk: pack_rbk(radius, 0.0, KIND_GRADIENT),
            border: 0,
        });
    }

    pub fn glyph(&mut self, x: f32, y: f32, w: f32, h: f32, uv: [f32; 4], color: u32) {
        self.push(Primitive {
            rect: [x, y, w, h],
            clip: self.clip(),
            uv,
            color0: color,
            color1: 0,
            rbk: pack_rbk(0.0, 0.0, KIND_GLYPH),
            border: 0,
        });
    }

    pub fn image(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        uv: [f32; 4],
        color: u32,
        border_px: f32,
        border_color: u32,
    ) {
        self.push(Primitive {
            rect: [x, y, w, h],
            clip: self.clip(),
            uv,
            color0: color,
            color1: border_color,
            rbk: pack_rbk(radius, 0.0, KIND_IMAGE),
            border: pack_border(border_px, 0.0),
        });
    }

    pub fn stage(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        uv: [f32; 4],
        color: u32,
        border_px: f32,
        border_color: u32,
    ) {
        self.push(Primitive {
            rect: [x, y, w, h],
            clip: self.clip(),
            uv,
            color0: color,
            color1: border_color,
            rbk: pack_rbk(radius, 0.0, KIND_STAGE),
            border: pack_border(border_px, 0.0),
        });
    }
}
