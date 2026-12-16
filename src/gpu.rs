//! Cross-platform 1-draw-call GPU renderer facade (`VkRenderer` on Linux, `MetalRenderer` on macOS).

use crate::prim::Primitive;
use crate::text::{ATLAS_DIM, AtlasUpload};
use crate::window::Window;
use std::ffi::CStr;

pub const MAX_PRIMS: usize = 65536;
pub const TILE_ATLAS_DIM: u32 = 4096;
pub const STAGE_TEX_DIM: u32 = 1920;
pub const STAGE_MAX_PIXELS: usize = 1920 * 1200;
pub const MAX_TILE_UPLOADS_PER_FRAME: usize = 16;
pub const GLYPH_STAGING_ROWS: u32 = ATLAS_DIM;

/// Returns half-texel-inset UV coordinates into the `STAGE_TEX_DIM × STAGE_TEX_DIM`
/// stage texture for a frame uploaded at `(0, 0, w, h)`. Safe when `w == 1 || h == 1`.
#[inline]
pub fn stage_uv(w: u32, h: u32) -> [f32; 4] {
    let w = w.clamp(1, STAGE_TEX_DIM);
    let h = h.clamp(1, STAGE_TEX_DIM);
    let inv = 1.0 / STAGE_TEX_DIM as f32;
    let u0 = 0.5 * inv;
    let v0 = 0.5 * inv;
    let u1 = (w as f32 - 0.5).max(0.5) * inv;
    let v1 = (h as f32 - 0.5).max(0.5) * inv;
    [u0, v0, u1, v1]
}

#[cfg(target_os = "linux")]
use crate::vulkan::VkRenderer as BackendRenderer;
#[cfg(target_os = "macos")]
use crate::metal::MetalRenderer as BackendRenderer;

pub struct Renderer {
    inner: BackendRenderer,
}

impl Renderer {
    pub fn new(
        app_name: &CStr,
        window: &Window,
        bench_mode: bool,
        transparent: bool,
    ) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        {
            let (pw, ph) = window.phys_size();
            let inner = unsafe {
                BackendRenderer::new_with_options(
                    app_name,
                    window.display_ptr(),
                    window.surface_ptr(),
                    pw,
                    ph,
                    bench_mode,
                    transparent,
                )?
            };
            Ok(Self { inner })
        }

        #[cfg(target_os = "macos")]
        {
            let _ = app_name;
            let inner = BackendRenderer::new(window.inner(), bench_mode, transparent)?;
            Ok(Self { inner })
        }
    }

    pub fn gpu_name(&self) -> &str {
        &self.inner.gpu_name
    }

    pub fn is_transparent(&self) -> bool {
        self.inner.is_transparent()
    }

    pub fn extent(&self) -> (u32, u32) {
        self.inner.extent()
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        self.inner.resize(width, height)
    }

    pub fn queue_tile_upload(&mut self, x: u32, y: u32, w: u32, h: u32, rgba: Vec<u8>) {
        self.inner.queue_tile_upload(x, y, w, h, rgba);
    }

    pub fn has_pending_tile_uploads(&self) -> bool {
        self.inner.has_pending_tile_uploads()
    }

    pub fn queue_stage_upload(&mut self, w: u32, h: u32, rgba: Vec<u8>) {
        self.inner.queue_stage_upload(w, h, rgba);
    }

    pub fn has_pending_stage_upload(&self) -> bool {
        self.inner.has_pending_stage_upload()
    }

    pub fn render(
        &mut self,
        clear_rgb: [f32; 3],
        prims: &[Primitive],
        atlas_upload: Option<AtlasUpload<'_>>,
    ) -> Result<bool, String> {
        self.inner.render(clear_rgb, prims, atlas_upload)
    }

    pub fn render_rgba(
        &mut self,
        clear_rgba: [f32; 4],
        prims: &[Primitive],
        atlas_upload: Option<AtlasUpload<'_>>,
    ) -> Result<bool, String> {
        self.inner.render_rgba(clear_rgba, prims, atlas_upload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_uv_half_texel_bounds() {
        let uv1 = stage_uv(1, 1);
        assert!(uv1[0] > 0.0 && uv1[0] == uv1[2]);
        assert!(uv1[1] > 0.0 && uv1[1] == uv1[3]);

        let uv = stage_uv(STAGE_TEX_DIM, STAGE_TEX_DIM);
        assert!(uv[0] > 0.0 && uv[2] < 1.0 && uv[2] > uv[0]);
        assert!(uv[1] > 0.0 && uv[3] < 1.0 && uv[3] > uv[1]);
    }
}
