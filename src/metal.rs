//! Native macOS Metal single-pipeline renderer for `CAMetalLayer`.
//!
//! Mirrors `VkRenderer` 1:1 on Apple Silicon / macOS:
//! - Single instanced `drawPrimitives` call per frame from a double-buffered shared SSBO
//! - Dirty-row R8 glyph atlas upload via unified-memory `replaceRegion`
//! - Incremental 4096x4096 RGBA8 thumbnail/cover atlas + 1920x1920 stage texture
//! - Premultiplied alpha blending matching Vulkan's `PRE_MULTIPLIED` transparency

#[cfg(feature = "media")]
use crate::gpu::TILE_ATLAS_DIM;
use crate::gpu::{
    GLYPH_STAGING_ROWS, MAX_PRIMS, MAX_TILE_UPLOADS_PER_FRAME, STAGE_MAX_PIXELS, STAGE_TEX_DIM,
};
use crate::macos_window::CocoaWindow;
use crate::prim::Primitive;
use crate::text::{ATLAS_DIM, AtlasUpload};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::CGSize;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLClearColor, MTLCommandBuffer,
    MTLCommandEncoder, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType, MTLRegion, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLResourceOptions, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerState, MTLSize, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
    MTLViewport,
};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::NonNull;

const UBER_METAL_SRC: &str = include_str!("../shaders/uber.metal");
const MAX_FRAMES: usize = 2;

#[cfg(feature = "media")]
const MAX_PENDING_TILE_UPLOADS: usize = crate::atlas::MAX_SLOTS;

#[allow(dead_code)]
struct TileUpload {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

#[allow(dead_code)]
struct StageUpload {
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

struct FrameSlot {
    ssbo: Retained<ProtocolObject<dyn MTLBuffer>>,
    ssbo_ptr: *mut Primitive,
    in_flight: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
}

#[repr(C)]
struct PushConstants {
    viewport: [f32; 2],
}

pub struct MetalRenderer {
    _device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    layer: Retained<CAMetalLayer>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,

    atlas_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    atlas_sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,

    tile_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    tile_sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    pending_tile_uploads: VecDeque<TileUpload>,

    stage_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    stage_sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
    pending_stage_upload: Option<StageUpload>,

    frames: Vec<FrameSlot>,
    frame_idx: usize,
    extent: (u32, u32),
    transparent: bool,
    pub gpu_name: String,
}

impl MetalRenderer {
    pub fn new(
        window: &CocoaWindow,
        bench_mode: bool,
        transparent: bool,
    ) -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| "no Metal GPU device available".to_owned())?;
        let gpu_name = device.name().to_string();
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| "MTLDevice::newCommandQueue failed".to_owned())?;

        let layer = window.metal_layer();
        layer.setDevice(Some(&device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(true);
        layer.setOpaque(!transparent);
        layer.setDisplaySyncEnabled(!bench_mode);
        window.set_window_opaque(!transparent);

        let (width, height) = window.phys_size();
        let width = width.max(1);
        let height = height.max(1);
        layer.setDrawableSize(CGSize {
            width: width as f64,
            height: height as f64,
        });

        let src = NSString::from_str(UBER_METAL_SRC);
        let library = device
            .newLibraryWithSource_options_error(&src, None)
            .map_err(|e| format!("Metal shader compile failed: {e}"))?;
        let vert_fn = library
            .newFunctionWithName(&NSString::from_str("uber_vert"))
            .ok_or_else(|| "missing Metal function uber_vert".to_owned())?;
        let frag_fn = library
            .newFunctionWithName(&NSString::from_str("uber_frag"))
            .ok_or_else(|| "missing Metal function uber_frag".to_owned())?;

        let pipe_desc = MTLRenderPipelineDescriptor::new();
        pipe_desc.setVertexFunction(Some(&vert_fn));
        pipe_desc.setFragmentFunction(Some(&frag_fn));
        let color_att = unsafe { pipe_desc.colorAttachments().objectAtIndexedSubscript(0) };
        color_att.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        color_att.setBlendingEnabled(true);
        color_att.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
        color_att.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        color_att.setRgbBlendOperation(MTLBlendOperation::Add);
        color_att.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        color_att.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        color_att.setAlphaBlendOperation(MTLBlendOperation::Add);

        let pipeline = device
            .newRenderPipelineStateWithDescriptor_error(&pipe_desc)
            .map_err(|e| format!("create Metal render pipeline failed: {e}"))?;

        let atlas_tex = create_texture(&device, MTLPixelFormat::R8Unorm, ATLAS_DIM, ATLAS_DIM)?;
        zero_texture(&atlas_tex, ATLAS_DIM, ATLAS_DIM, 1);
        let atlas_sampler = create_sampler(&device, MTLSamplerMinMagFilter::Nearest)?;

        #[cfg(feature = "media")]
        let (tile_dim, stage_dim) = (TILE_ATLAS_DIM, STAGE_TEX_DIM);
        #[cfg(not(feature = "media"))]
        let (tile_dim, stage_dim) = (1u32, 1u32);

        let tile_tex = create_texture(&device, MTLPixelFormat::RGBA8Unorm, tile_dim, tile_dim)?;
        zero_texture(&tile_tex, tile_dim, tile_dim, 4);
        let tile_sampler = create_sampler(&device, MTLSamplerMinMagFilter::Linear)?;

        let stage_tex = create_texture(&device, MTLPixelFormat::RGBA8Unorm, stage_dim, stage_dim)?;
        zero_texture(&stage_tex, stage_dim, stage_dim, 4);
        let stage_sampler = create_sampler(&device, MTLSamplerMinMagFilter::Linear)?;

        let ssbo_bytes = MAX_PRIMS * std::mem::size_of::<Primitive>();
        let mut frames = Vec::with_capacity(MAX_FRAMES);
        for _ in 0..MAX_FRAMES {
            let ssbo = device
                .newBufferWithLength_options(ssbo_bytes, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| "failed to allocate Metal primitive SSBO".to_owned())?;
            let ssbo_ptr = ssbo.contents().as_ptr().cast::<Primitive>();
            frames.push(FrameSlot {
                ssbo,
                ssbo_ptr,
                in_flight: None,
            });
        }

        Ok(Self {
            _device: device,
            queue,
            layer,
            pipeline,
            atlas_tex,
            atlas_sampler,
            tile_tex,
            tile_sampler,
            pending_tile_uploads: VecDeque::new(),
            stage_tex,
            stage_sampler,
            pending_stage_upload: None,
            frames,
            frame_idx: 0,
            extent: (width, height),
            transparent,
            gpu_name,
        })
    }

    pub fn is_transparent(&self) -> bool {
        self.transparent
    }

    pub fn extent(&self) -> (u32, u32) {
        self.extent
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        let w = width.max(1);
        let h = height.max(1);
        self.extent = (w, h);
        self.layer.setDrawableSize(CGSize {
            width: w as f64,
            height: h as f64,
        });
        Ok(())
    }

    pub fn queue_tile_upload(&mut self, x: u32, y: u32, w: u32, h: u32, rgba: Vec<u8>) {
        if w == 0 || h == 0 || rgba.len() != (w as usize) * (h as usize) * 4 {
            return;
        }
        #[cfg(feature = "media")]
        while self.pending_tile_uploads.len() >= MAX_PENDING_TILE_UPLOADS {
            self.pending_tile_uploads.pop_front();
        }
        self.pending_tile_uploads
            .push_back(TileUpload { x, y, w, h, rgba });
    }

    pub fn has_pending_tile_uploads(&self) -> bool {
        !self.pending_tile_uploads.is_empty()
    }

    pub fn queue_stage_upload(&mut self, w: u32, h: u32, rgba: Vec<u8>) {
        if w == 0
            || h == 0
            || w > STAGE_TEX_DIM
            || h > STAGE_TEX_DIM
            || (w as usize).saturating_mul(h as usize) > STAGE_MAX_PIXELS
            || rgba.len() != (w as usize) * (h as usize) * 4
        {
            return;
        }
        self.pending_stage_upload = Some(StageUpload { w, h, rgba });
    }

    pub fn has_pending_stage_upload(&self) -> bool {
        self.pending_stage_upload.is_some()
    }

    pub fn render(
        &mut self,
        clear_rgb: [f32; 3],
        prims: &[Primitive],
        atlas_upload: Option<AtlasUpload<'_>>,
    ) -> Result<bool, String> {
        self.render_rgba(
            [clear_rgb[0], clear_rgb[1], clear_rgb[2], 1.0],
            prims,
            atlas_upload,
        )
    }

    pub fn render_rgba(
        &mut self,
        clear_rgba: [f32; 4],
        prims: &[Primitive],
        atlas_upload: Option<AtlasUpload<'_>>,
    ) -> Result<bool, String> {
        // Wait for the previous frame that used this slot so we never overwrite live SSBO/textures.
        if let Some(prev) = self.frames[self.frame_idx].in_flight.take() {
            prev.waitUntilCompleted();
        }

        // If we are updating shared textures (`replaceRegion`), ensure the other in-flight frame
        // has finished sampling them too to prevent visual tearing on atlas resets/tiles.
        let updating_textures = atlas_upload.is_some()
            || !self.pending_tile_uploads.is_empty()
            || self.pending_stage_upload.is_some();
        if updating_textures {
            let other = (self.frame_idx + 1) % MAX_FRAMES;
            if let Some(prev) = self.frames[other].in_flight.take() {
                prev.waitUntilCompleted();
            }
        }

        // Upload dirty R8 glyph atlas rows.
        if let Some(up) = atlas_upload {
            if up.clear {
                zero_texture(&self.atlas_tex, ATLAS_DIM, ATLAS_DIM, 1);
            }
            let y0 = up.y0.min(ATLAS_DIM);
            let y1 = up.y1.min(ATLAS_DIM);
            let rows = y1.saturating_sub(y0).min(GLYPH_STAGING_ROWS);
            if rows > 0 {
                let row_bytes = ATLAS_DIM as usize;
                let byte_len = (rows as usize) * row_bytes;
                if byte_len <= up.bytes.len() {
                    let region = MTLRegion {
                        origin: MTLOrigin {
                            x: 0,
                            y: y0 as usize,
                            z: 0,
                        },
                        size: MTLSize {
                            width: ATLAS_DIM as usize,
                            height: rows as usize,
                            depth: 1,
                        },
                    };
                    if let Some(ptr) = NonNull::new(up.bytes.as_ptr() as *mut c_void) {
                        unsafe {
                            self.atlas_tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                                region, 0, ptr, row_bytes,
                            );
                        }
                    }
                }
            }
        }

        // Upload up to MAX_TILE_UPLOADS_PER_FRAME RGBA8 tile slices.
        for _ in 0..MAX_TILE_UPLOADS_PER_FRAME {
            let Some(tile) = self.pending_tile_uploads.pop_front() else {
                break;
            };
            #[cfg(feature = "media")]
            if tile.x + tile.w <= TILE_ATLAS_DIM && tile.y + tile.h <= TILE_ATLAS_DIM {
                let region = MTLRegion {
                    origin: MTLOrigin {
                        x: tile.x as usize,
                        y: tile.y as usize,
                        z: 0,
                    },
                    size: MTLSize {
                        width: tile.w as usize,
                        height: tile.h as usize,
                        depth: 1,
                    },
                };
                if let Some(ptr) = NonNull::new(tile.rgba.as_ptr() as *mut c_void) {
                    unsafe {
                        self.tile_tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                            region,
                            0,
                            ptr,
                            (tile.w as usize) * 4,
                        );
                    }
                }
            }
            #[cfg(not(feature = "media"))]
            let _ = tile;
        }

        // Upload pending stage frame if present.
        if let Some(stage) = self.pending_stage_upload.take() {
            #[cfg(feature = "media")]
            {
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: stage.w as usize,
                        height: stage.h as usize,
                        depth: 1,
                    },
                };
                if let Some(ptr) = NonNull::new(stage.rgba.as_ptr() as *mut c_void) {
                    unsafe {
                        self.stage_tex
                            .replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                                region,
                                0,
                                ptr,
                                (stage.w as usize) * 4,
                            );
                    }
                }
            }
            #[cfg(not(feature = "media"))]
            let _ = stage;
        }

        let Some(drawable) = self.layer.nextDrawable() else {
            return Ok(false);
        };
        let target_tex = drawable.texture();
        let draw_w = target_tex.width() as u32;
        let draw_h = target_tex.height() as u32;
        if draw_w == 0 || draw_h == 0 {
            return Ok(false);
        }
        self.extent = (draw_w, draw_h);

        let count = prims.len().min(MAX_PRIMS);
        if count > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    prims.as_ptr(),
                    self.frames[self.frame_idx].ssbo_ptr,
                    count,
                );
            }
        }

        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| "MTLCommandQueue::commandBuffer failed".to_owned())?;

        let clear_a = if self.transparent {
            clear_rgba[3].clamp(0.0, 1.0)
        } else {
            1.0
        };
        let pass = MTLRenderPassDescriptor::new();
        let color_att = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        color_att.setTexture(Some(&target_tex));
        color_att.setLoadAction(MTLLoadAction::Clear);
        color_att.setStoreAction(MTLStoreAction::Store);
        color_att.setClearColor(MTLClearColor {
            red: (clear_rgba[0] * clear_a) as f64,
            green: (clear_rgba[1] * clear_a) as f64,
            blue: (clear_rgba[2] * clear_a) as f64,
            alpha: clear_a as f64,
        });

        let enc = cmd
            .renderCommandEncoderWithDescriptor(&pass)
            .ok_or_else(|| "renderCommandEncoderWithDescriptor failed".to_owned())?;

        enc.setRenderPipelineState(&self.pipeline);
        enc.setViewport(MTLViewport {
            originX: 0.0,
            originY: 0.0,
            width: draw_w as f64,
            height: draw_h as f64,
            znear: 0.0,
            zfar: 1.0,
        });

        if count > 0 {
            let push = PushConstants {
                viewport: [draw_w as f32, draw_h as f32],
            };
            unsafe {
                enc.setVertexBuffer_offset_atIndex(
                    Some(&self.frames[self.frame_idx].ssbo),
                    0,
                    0,
                );
                if let Some(push_ptr) = NonNull::new((&push as *const PushConstants) as *mut c_void)
                {
                    enc.setVertexBytes_length_atIndex(
                        push_ptr,
                        std::mem::size_of::<PushConstants>(),
                        1,
                    );
                }
                enc.setFragmentBuffer_offset_atIndex(
                    Some(&self.frames[self.frame_idx].ssbo),
                    0,
                    0,
                );
                enc.setFragmentTexture_atIndex(Some(&self.atlas_tex), 0);
                enc.setFragmentTexture_atIndex(Some(&self.tile_tex), 1);
                enc.setFragmentTexture_atIndex(Some(&self.stage_tex), 2);
                enc.setFragmentSamplerState_atIndex(Some(&self.atlas_sampler), 0);
                enc.setFragmentSamplerState_atIndex(Some(&self.tile_sampler), 1);
                enc.setFragmentSamplerState_atIndex(Some(&self.stage_sampler), 2);
                enc.drawPrimitives_vertexStart_vertexCount_instanceCount(
                    MTLPrimitiveType::Triangle,
                    0,
                    6,
                    count,
                );
            }
        }

        enc.endEncoding();
        cmd.presentDrawable(ProtocolObject::from_ref(&*drawable));
        cmd.commit();

        self.frames[self.frame_idx].in_flight = Some(cmd);
        self.frame_idx = (self.frame_idx + 1) % MAX_FRAMES;
        Ok(true)
    }
}

impl Drop for MetalRenderer {
    fn drop(&mut self) {
        for slot in &mut self.frames {
            if let Some(cmd) = slot.in_flight.take() {
                cmd.waitUntilCompleted();
            }
        }
    }
}

fn create_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    pixel_format: MTLPixelFormat,
    width: u32,
    height: u32,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, String> {
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            pixel_format,
            width.max(1) as usize,
            height.max(1) as usize,
            false,
        )
    };
    desc.setUsage(MTLTextureUsage::ShaderRead);
    desc.setStorageMode(objc2_metal::MTLStorageMode::Shared);
    device
        .newTextureWithDescriptor(&desc)
        .ok_or_else(|| format!("MTLDevice::newTextureWithDescriptor({width}x{height}) failed"))
}

fn zero_texture(tex: &ProtocolObject<dyn MTLTexture>, width: u32, height: u32, bpp: usize) {
    let row_bytes = (width as usize) * bpp;
    // Clear in small strips to avoid allocating a huge temporary buffer for 4096x4096 RGBA8.
    let strip_rows = 64u32.min(height).max(1);
    let zeros = vec![0u8; row_bytes * (strip_rows as usize)];
    let Some(ptr) = NonNull::new(zeros.as_ptr() as *mut c_void) else {
        return;
    };
    let mut y = 0u32;
    while y < height {
        let rows = strip_rows.min(height - y);
        let region = MTLRegion {
            origin: MTLOrigin {
                x: 0,
                y: y as usize,
                z: 0,
            },
            size: MTLSize {
                width: width as usize,
                height: rows as usize,
                depth: 1,
            },
        };
        unsafe {
            tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, ptr, row_bytes);
        }
        y += rows;
    }
}

fn create_sampler(
    device: &ProtocolObject<dyn MTLDevice>,
    filter: MTLSamplerMinMagFilter,
) -> Result<Retained<ProtocolObject<dyn MTLSamplerState>>, String> {
    let desc = MTLSamplerDescriptor::new();
    desc.setMinFilter(filter);
    desc.setMagFilter(filter);
    desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
    desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
    device
        .newSamplerStateWithDescriptor(&desc)
        .ok_or_else(|| "MTLDevice::newSamplerStateWithDescriptor failed".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_uber_shader_compiles_and_builds_pipeline() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return;
        };
        let src = NSString::from_str(UBER_METAL_SRC);
        let library = device
            .newLibraryWithSource_options_error(&src, None)
            .expect("uber.metal should compile cleanly");
        let vert_fn = library
            .newFunctionWithName(&NSString::from_str("uber_vert"))
            .expect("uber_vert missing");
        let frag_fn = library
            .newFunctionWithName(&NSString::from_str("uber_frag"))
            .expect("uber_frag missing");

        let pipe_desc = MTLRenderPipelineDescriptor::new();
        pipe_desc.setVertexFunction(Some(&vert_fn));
        pipe_desc.setFragmentFunction(Some(&frag_fn));
        let color_att = unsafe { pipe_desc.colorAttachments().objectAtIndexedSubscript(0) };
        color_att.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        color_att.setBlendingEnabled(true);

        let _pipe = device
            .newRenderPipelineStateWithDescriptor_error(&pipe_desc)
            .expect("Metal render pipeline should build cleanly");
    }
}
