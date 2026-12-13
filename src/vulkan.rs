//! Bare Vulkan 1.3 (`ash`) single-pipeline renderer for Wayland surfaces.
//!
//! - Vulkan 1.3 dynamic rendering (zero `VkRenderPass`, zero `VkFramebuffer`)
//! - Pre-compiled SPIR-V shaders (zero runtime shader compiler)
//! - Single `vkCmdDraw(6, prim_count, 0, 0)` per frame from a persistently mapped SSBO
//! - Dirty-row R8 glyph atlas upload via a 1 MiB host-coherent staging buffer (full atomic atlas)
//! - Incremental 4096x4096 RGBA8 image/thumbnail atlas upload via per-frame staging slices

use crate::prim::Primitive;
use crate::text::{ATLAS_DIM, AtlasUpload};
use ash::khr;
use ash::vk;
use std::collections::VecDeque;
use std::ffi::{CStr, c_void};

const VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uber.vert.spv"));
const FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uber.frag.spv"));

pub const MAX_PRIMS: usize = 65536;
pub const TILE_ATLAS_DIM: u32 = 4096;
pub const STAGE_TEX_DIM: u32 = 1920;
pub const STAGE_MAX_PIXELS: usize = 1920 * 1200;
pub const MAX_TILE_UPLOADS_PER_FRAME: usize = 16;
pub const GLYPH_STAGING_ROWS: u32 = ATLAS_DIM;
const GLYPH_STAGING_BYTES: usize = (ATLAS_DIM * GLYPH_STAGING_ROWS) as usize;
const MAX_FRAMES: usize = 2;
#[cfg(feature = "media")]
const MAX_PENDING_TILE_UPLOADS: usize = crate::atlas::MAX_SLOTS;
const TILE_BYTES: usize = 160 * 160 * 4;
const TILE_STAGING_SLICE_BYTES: usize = MAX_TILE_UPLOADS_PER_FRAME * TILE_BYTES;
const STAGE_STAGING_BYTES: usize = STAGE_MAX_PIXELS * 4;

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

struct TileUpload {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

struct StageUpload {
    w: u32,
    h: u32,
    rgba: Vec<u8>,
}

struct FrameSync {
    cmd: vk::CommandBuffer,
    img_avail: vk::Semaphore,
    fence: vk::Fence,
    ssbo: vk::Buffer,
    ssbo_mem: vk::DeviceMemory,
    ssbo_ptr: *mut Primitive,
    desc_set: vk::DescriptorSet,
}

pub struct VkRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    pdevice: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    swapchain_loader: khr::swapchain::Device,

    swapchain: vk::SwapchainKHR,
    swap_format: vk::Format,
    swap_extent: vk::Extent2D,
    swap_images: Vec<vk::Image>,
    swap_views: Vec<vk::ImageView>,
    swap_render_done: Vec<vk::Semaphore>,

    cmd_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    desc_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,

    atlas_img: vk::Image,
    atlas_mem: vk::DeviceMemory,
    atlas_view: vk::ImageView,
    atlas_sampler: vk::Sampler,
    atlas_layout: vk::ImageLayout,
    staging_buf: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_ptr: *mut u8,
    last_atlas_upload_frame: Option<usize>,

    tile_img: vk::Image,
    tile_mem: vk::DeviceMemory,
    tile_view: vk::ImageView,
    tile_sampler: vk::Sampler,
    tile_layout: vk::ImageLayout,
    tile_staging_buf: vk::Buffer,
    tile_staging_mem: vk::DeviceMemory,
    tile_staging_ptr: *mut u8,
    pending_tile_uploads: VecDeque<TileUpload>,

    stage_img: vk::Image,
    stage_mem: vk::DeviceMemory,
    stage_view: vk::ImageView,
    stage_sampler: vk::Sampler,
    stage_layout: vk::ImageLayout,
    stage_staging_buf: vk::Buffer,
    stage_staging_mem: vk::DeviceMemory,
    stage_staging_ptr: *mut u8,
    pending_stage_upload: Option<StageUpload>,

    frames: Vec<FrameSync>,
    frame_idx: usize,
    bench_mode: bool,
    transparent: bool,
    composite_alpha: vk::CompositeAlphaFlagsKHR,
    pub gpu_name: String,
}

impl VkRenderer {
    /// # Safety
    /// `wl_display` and `wl_surface` must be valid Wayland pointers outliving `VkRenderer`.
    pub unsafe fn new(
        app_name: &CStr,
        wl_display: *mut c_void,
        wl_surface: *mut c_void,
        width: u32,
        height: u32,
        bench_mode: bool,
    ) -> Result<Self, String> {
        unsafe {
            Self::new_with_options(
                app_name,
                wl_display,
                wl_surface,
                width,
                height,
                bench_mode,
                false,
            )
        }
    }

    /// Creates a Vulkan renderer with opt-in Wayland surface transparency (`PRE_MULTIPLIED` alpha).
    ///
    /// # Safety
    /// `wl_display` and `wl_surface` must be valid Wayland pointers outliving `VkRenderer`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new_with_options(
        app_name: &CStr,
        wl_display: *mut c_void,
        wl_surface: *mut c_void,
        width: u32,
        height: u32,
        bench_mode: bool,
        transparent: bool,
    ) -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("load libvulkan: {e}"))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let exts = [
            khr::surface::NAME.as_ptr(),
            khr::wayland_surface::NAME.as_ptr(),
        ];
        let inst_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&exts);

        let instance = unsafe { entry.create_instance(&inst_info, None) }
            .map_err(|e| format!("vkCreateInstance: {e}"))?;

        let surface_loader = khr::surface::Instance::new(&entry, &instance);
        let wl_loader = khr::wayland_surface::Instance::new(&entry, &instance);
        let wl_info = vk::WaylandSurfaceCreateInfoKHR::default()
            .display(wl_display)
            .surface(wl_surface);
        let surface = unsafe { wl_loader.create_wayland_surface(&wl_info, None) }
            .map_err(|e| format!("create_wayland_surface: {e}"))?;

        let (pdevice, queue_family, gpu_name) =
            pick_physical_device(&instance, &surface_loader, surface)?;
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdevice) };

        let prio = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prio)];
        let dev_exts = [khr::swapchain::NAME.as_ptr()];

        let mut feat13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut feat2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut feat13);
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&dev_exts)
            .push_next(&mut feat2);

        let device = unsafe { instance.create_device(pdevice, &dev_info, None) }
            .map_err(|e| format!("vkCreateDevice: {e}"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);

        let ((swapchain, swap_format, swap_extent, swap_images, swap_views), composite_alpha) =
            create_swapchain(
                &surface_loader,
                &swapchain_loader,
                &device,
                pdevice,
                surface,
                width,
                height,
                vk::SwapchainKHR::null(),
                bench_mode,
                transparent,
            )?;

        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| format!("create_command_pool: {e}"))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let desc_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("create_descriptor_set_layout: {e}"))?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(8)];
        let layouts = [desc_layout];
        let pipe_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push_range),
                None,
            )
        }
        .map_err(|e| format!("create_pipeline_layout: {e}"))?;

        let pipeline = create_pipeline(&device, pipe_layout, swap_format)?;

        let (atlas_img, atlas_mem, atlas_view, atlas_sampler) =
            create_glyph_atlas(&device, &mem_props)?;
        let staging_size = GLYPH_STAGING_BYTES as u64;
        let (staging_buf, staging_mem, staging_raw) = create_mapped_buffer(
            &device,
            &mem_props,
            staging_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            false,
        )?;
        let staging_ptr = staging_raw as *mut u8;

        #[cfg(feature = "media")]
        let (tile_dim, tile_staging_size, stage_dim, stage_staging_size) = (
            TILE_ATLAS_DIM,
            (TILE_STAGING_SLICE_BYTES * MAX_FRAMES) as u64,
            STAGE_TEX_DIM,
            (STAGE_STAGING_BYTES * MAX_FRAMES) as u64,
        );
        #[cfg(not(feature = "media"))]
        let (tile_dim, tile_staging_size, stage_dim, stage_staging_size) = (1u32, 64u64, 1u32, 64u64);

        let (tile_img, tile_mem, tile_view, tile_sampler) =
            create_rgba_texture(&device, &mem_props, tile_dim, "tile")?;
        let (tile_staging_buf, tile_staging_mem, tile_staging_raw) = create_mapped_buffer(
            &device,
            &mem_props,
            tile_staging_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            false,
        )?;
        let tile_staging_ptr = tile_staging_raw as *mut u8;

        let (stage_img, stage_mem, stage_view, stage_sampler) =
            create_rgba_texture(&device, &mem_props, stage_dim, "stage")?;
        let (stage_staging_buf, stage_staging_mem, stage_staging_raw) = create_mapped_buffer(
            &device,
            &mem_props,
            stage_staging_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            false,
        )?;
        let stage_staging_ptr = stage_staging_raw as *mut u8;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(MAX_FRAMES as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count((MAX_FRAMES * 3) as u32),
        ];
        let desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(MAX_FRAMES as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("create_descriptor_pool: {e}"))?;

        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(MAX_FRAMES as u32),
            )
        }
        .map_err(|e| format!("allocate_command_buffers: {e}"))?;

        let set_layouts = [desc_layout; MAX_FRAMES];
        let desc_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(|e| format!("allocate_descriptor_sets: {e}"))?;

        let ssbo_bytes = (MAX_PRIMS * std::mem::size_of::<Primitive>()) as u64;
        let mut frames = Vec::with_capacity(MAX_FRAMES);
        for i in 0..MAX_FRAMES {
            let (ssbo, ssbo_mem, ptr) = create_mapped_buffer(
                &device,
                &mem_props,
                ssbo_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                true,
            )?;
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(ssbo)
                .offset(0)
                .range(ssbo_bytes)];
            let img_info = [vk::DescriptorImageInfo::default()
                .image_view(atlas_view)
                .sampler(atlas_sampler)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let tile_info = [vk::DescriptorImageInfo::default()
                .image_view(tile_view)
                .sampler(tile_sampler)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let stage_info = [vk::DescriptorImageInfo::default()
                .image_view(stage_view)
                .sampler(stage_sampler)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_sets[i])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&tile_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_sets[i])
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&stage_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };

            let sem_info = vk::SemaphoreCreateInfo::default();
            let fence_info =
                vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let img_avail = unsafe { device.create_semaphore(&sem_info, None) }
                .map_err(|e| format!("create_semaphore: {e}"))?;
            let fence = unsafe { device.create_fence(&fence_info, None) }
                .map_err(|e| format!("create_fence: {e}"))?;

            frames.push(FrameSync {
                cmd: cmds[i],
                img_avail,
                fence,
                ssbo,
                ssbo_mem,
                ssbo_ptr: ptr as *mut Primitive,
                desc_set: desc_sets[i],
            });
        }

        let swap_render_done = create_swap_semaphores(&device, swap_images.len())?;

        Ok(Self {
            _entry: entry,
            instance,
            surface_loader,
            surface,
            pdevice,
            device,
            queue,
            swapchain_loader,
            swapchain,
            swap_format,
            swap_extent,
            swap_images,
            swap_views,
            swap_render_done,
            cmd_pool,
            desc_pool,
            desc_layout,
            pipe_layout,
            pipeline,
            atlas_img,
            atlas_mem,
            atlas_view,
            atlas_sampler,
            atlas_layout: vk::ImageLayout::UNDEFINED,
            staging_buf,
            staging_mem,
            staging_ptr,
            last_atlas_upload_frame: None,
            tile_img,
            tile_mem,
            tile_view,
            tile_sampler,
            tile_layout: vk::ImageLayout::UNDEFINED,
            tile_staging_buf,
            tile_staging_mem,
            tile_staging_ptr,
            pending_tile_uploads: VecDeque::new(),
            stage_img,
            stage_mem,
            stage_view,
            stage_sampler,
            stage_layout: vk::ImageLayout::UNDEFINED,
            stage_staging_buf,
            stage_staging_mem,
            stage_staging_ptr,
            pending_stage_upload: None,
            frames,
            frame_idx: 0,
            bench_mode,
            transparent,
            composite_alpha,
            gpu_name,
        })
    }

    /// Returns `true` when the active Wayland swapchain supports transparent compositing.
    pub fn is_transparent(&self) -> bool {
        self.composite_alpha != vk::CompositeAlphaFlagsKHR::OPAQUE
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            for view in self.swap_views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            for sem in self.swap_render_done.drain(..) {
                self.device.destroy_semaphore(sem, None);
            }
        }
        self.last_atlas_upload_frame = None;
        let old = self.swapchain;
        let ((sc, fmt, ext, imgs, views), composite_alpha) = create_swapchain(
            &self.surface_loader,
            &self.swapchain_loader,
            &self.device,
            self.pdevice,
            self.surface,
            width,
            height,
            old,
            self.bench_mode,
            self.transparent,
        )?;
        unsafe {
            self.swapchain_loader.destroy_swapchain(old, None);
        }
        self.swapchain = sc;
        self.swap_format = fmt;
        self.swap_extent = ext;
        self.swap_images = imgs;
        self.swap_views = views;
        self.composite_alpha = composite_alpha;
        self.swap_render_done = create_swap_semaphores(&self.device, self.swap_images.len())?;
        Ok(())
    }

    pub fn queue_tile_upload(&mut self, x: u32, y: u32, w: u32, h: u32, rgba: Vec<u8>) {
        #[cfg(feature = "media")]
        enqueue_tile_upload(&mut self.pending_tile_uploads, x, y, w, h, rgba);
        #[cfg(not(feature = "media"))]
        {
            let _ = (x, y, w, h, rgba);
        }
    }

    pub fn has_pending_tile_uploads(&self) -> bool {
        !self.pending_tile_uploads.is_empty()
    }

    pub fn queue_stage_upload(&mut self, w: u32, h: u32, rgba: Vec<u8>) {
        #[cfg(not(feature = "media"))]
        {
            let _ = (w, h, rgba);
        }
        #[cfg(feature = "media")]
        {
            let expected = (w as usize)
                .saturating_mul(h as usize)
                .saturating_mul(4);
            if !(1..=STAGE_TEX_DIM).contains(&w)
                || !(1..=STAGE_TEX_DIM).contains(&h)
                || rgba.len() != expected
                || rgba.len() > STAGE_STAGING_BYTES
            {
                return;
            }
            self.pending_stage_upload = Some(StageUpload { w, h, rgba });
        }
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

    /// Renders a frame with a straight-alpha RGBA clear color (premultiplied internally to satisfy
    /// Wayland `PRE_MULTIPLIED` swapchain invariants).
    pub fn render_rgba(
        &mut self,
        clear_rgba: [f32; 4],
        prims: &[Primitive],
        atlas_upload: Option<AtlasUpload<'_>>,
    ) -> Result<bool, String> {
        let f = &self.frames[self.frame_idx];
        let cmd = f.cmd;
        let fence = f.fence;
        let img_avail = f.img_avail;
        let desc_set = f.desc_set;

        unsafe {
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences: {e}"))?;
        }
        if self.last_atlas_upload_frame == Some(self.frame_idx) {
            self.last_atlas_upload_frame = None;
        }

        let acquire = unsafe {
            self.swapchain_loader
                .acquire_next_image(self.swapchain, u64::MAX, img_avail, vk::Fence::null())
        };
        let img_idx = match acquire {
            Ok((idx, _)) => idx as usize,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(false),
            Err(e) => return Err(format!("acquire_next_image: {e}")),
        };
        let render_done = self.swap_render_done[img_idx];

        let has_atlas_rows = atlas_upload.is_some_and(|up| clamped_glyph_copy_rows(&up) > 0);
        if has_atlas_rows
            && let Some(other_idx) = self.last_atlas_upload_frame
            && other_idx != self.frame_idx
        {
            unsafe {
                self.device
                    .wait_for_fences(&[self.frames[other_idx].fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences (atlas staging): {e}"))?;
            }
            self.last_atlas_upload_frame = None;
        }

        let count = prims.len().min(MAX_PRIMS);
        if count > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(prims.as_ptr(), f.ssbo_ptr, count);
            }
        }

        unsafe {
            self.device
                .reset_fences(&[fence])
                .map_err(|e| format!("reset_fences: {e}"))?;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e}"))?;
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_command_buffer: {e}"))?;

            // Clear and/or upload dirty R8 glyph atlas rows only when needed.
            let atlas_needs_init = self.atlas_layout == vk::ImageLayout::UNDEFINED;
            if let Some(up) = atlas_upload {
                let do_clear = up.clear || atlas_needs_init;
                let copy_rows = clamped_glyph_copy_rows(&up);
                let do_copy = copy_rows > 0;
                if do_clear || do_copy {
                    let (src_stage, src_access) = if atlas_needs_init {
                        (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE)
                    } else {
                        (
                            vk::PipelineStageFlags2::FRAGMENT_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                        )
                    };
                    let to_dst = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src_access)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(self.atlas_layout)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .image(self.atlas_img)
                        .subresource_range(color_subresource())];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                    );

                    if do_clear {
                        let clear_zero = vk::ClearColorValue {
                            float32: [0.0, 0.0, 0.0, 0.0],
                        };
                        let range = [color_subresource()];
                        self.device.cmd_clear_color_image(
                            cmd,
                            self.atlas_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &clear_zero,
                            &range,
                        );
                        if do_copy {
                            let clear_to_copy = [vk::ImageMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                                .image(self.atlas_img)
                                .subresource_range(color_subresource())];
                            self.device.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default()
                                    .image_memory_barriers(&clear_to_copy),
                            );
                        }
                    }

                    if do_copy {
                        std::ptr::copy_nonoverlapping(
                            up.bytes.as_ptr(),
                            self.staging_ptr,
                            (copy_rows * ATLAS_DIM) as usize,
                        );
                        let region = [vk::BufferImageCopy::default()
                            .buffer_offset(0)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_offset(vk::Offset3D {
                                x: 0,
                                y: up.y0 as i32,
                                z: 0,
                            })
                            .image_extent(vk::Extent3D {
                                width: ATLAS_DIM,
                                height: copy_rows,
                                depth: 1,
                            })];
                        self.device.cmd_copy_buffer_to_image(
                            cmd,
                            self.staging_buf,
                            self.atlas_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &region,
                        );
                    }

                    let to_read = [vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image(self.atlas_img)
                        .subresource_range(color_subresource())];
                    self.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                    );
                    self.atlas_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
            } else if atlas_needs_init {
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(self.atlas_img)
                    .subresource_range(color_subresource())];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
                let clear_zero = vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                };
                let range = [color_subresource()];
                self.device.cmd_clear_color_image(
                    cmd,
                    self.atlas_img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear_zero,
                    &range,
                );
                let to_read = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(self.atlas_img)
                    .subresource_range(color_subresource())];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
                self.atlas_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }

            // Initialize and/or upload queued tiles to the 4096x4096 RGBA8 tile atlas.
            let tile_needs_init = self.tile_layout == vk::ImageLayout::UNDEFINED;
            let mut tile_regions = Vec::new();
            if !self.pending_tile_uploads.is_empty() {
                let slice_base = self.frame_idx * TILE_STAGING_SLICE_BYTES;
                let mut cursor = 0usize;
                while tile_regions.len() < MAX_TILE_UPLOADS_PER_FRAME {
                    let Some(front) = self.pending_tile_uploads.front() else {
                        break;
                    };
                    if cursor + front.rgba.len() > TILE_STAGING_SLICE_BYTES {
                        break;
                    }
                    let Some(item) = self.pending_tile_uploads.pop_front() else {
                        break;
                    };
                    let dst_off = slice_base + cursor;
                    std::ptr::copy_nonoverlapping(
                        item.rgba.as_ptr(),
                        self.tile_staging_ptr.add(dst_off),
                        item.rgba.len(),
                    );
                    tile_regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(dst_off as u64)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_offset(vk::Offset3D {
                                x: item.x as i32,
                                y: item.y as i32,
                                z: 0,
                            })
                            .image_extent(vk::Extent3D {
                                width: item.w,
                                height: item.h,
                                depth: 1,
                            }),
                    );
                    cursor = (cursor + item.rgba.len() + 3) & !3;
                }
            }

            if tile_needs_init || !tile_regions.is_empty() {
                let (src_stage, src_access) = if tile_needs_init {
                    (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE)
                } else {
                    (
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    )
                };
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(self.tile_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(self.tile_img)
                    .subresource_range(color_subresource())];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );

                if tile_needs_init {
                    let clear_zero = vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 0.0],
                    };
                    let range = [color_subresource()];
                    self.device.cmd_clear_color_image(
                        cmd,
                        self.tile_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &clear_zero,
                        &range,
                    );
                    if !tile_regions.is_empty() {
                        let clear_to_copy = [vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .image(self.tile_img)
                            .subresource_range(color_subresource())];
                        self.device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&clear_to_copy),
                        );
                    }
                }

                if !tile_regions.is_empty() {
                    self.device.cmd_copy_buffer_to_image(
                        cmd,
                        self.tile_staging_buf,
                        self.tile_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &tile_regions,
                    );
                }

                let to_read = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(self.tile_img)
                    .subresource_range(color_subresource())];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
                self.tile_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }

            // Initialize and/or upload the latest full-resolution stage frame.
            let stage_needs_init = self.stage_layout == vk::ImageLayout::UNDEFINED;
            let stage_upload = self.pending_stage_upload.take();
            let did_stage_copy = stage_upload.is_some();
            if stage_needs_init || did_stage_copy {
                let (src_stage, src_access) = if stage_needs_init {
                    (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE)
                } else {
                    (
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    )
                };
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(self.stage_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(self.stage_img)
                    .subresource_range(color_subresource())];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );

                if stage_needs_init {
                    let clear_zero = vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 0.0],
                    };
                    let range = [color_subresource()];
                    self.device.cmd_clear_color_image(
                        cmd,
                        self.stage_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &clear_zero,
                        &range,
                    );
                    if did_stage_copy {
                        let clear_to_copy = [vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .image(self.stage_img)
                            .subresource_range(color_subresource())];
                        self.device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&clear_to_copy),
                        );
                    }
                }

                if let Some(up) = stage_upload {
                    let dst_off = self.frame_idx * STAGE_STAGING_BYTES;
                    std::ptr::copy_nonoverlapping(
                        up.rgba.as_ptr(),
                        self.stage_staging_ptr.add(dst_off),
                        up.rgba.len(),
                    );
                    let region = [vk::BufferImageCopy::default()
                        .buffer_offset(dst_off as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                        .image_extent(vk::Extent3D {
                            width: up.w,
                            height: up.h,
                            depth: 1,
                        })];
                    self.device.cmd_copy_buffer_to_image(
                        cmd,
                        self.stage_staging_buf,
                        self.stage_img,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }

                let to_read = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(self.stage_img)
                    .subresource_range(color_subresource())];
                self.device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
                self.stage_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }

            let to_color = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(self.swap_images[img_idx])
                .subresource_range(color_subresource())];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_color),
            );

            let clear_a = if self.is_transparent() {
                clear_rgba[3].clamp(0.0, 1.0)
            } else {
                1.0
            };
            let clear = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [
                        clear_rgba[0] * clear_a,
                        clear_rgba[1] * clear_a,
                        clear_rgba[2] * clear_a,
                        clear_a,
                    ],
                },
            };
            let color_att = [vk::RenderingAttachmentInfo::default()
                .image_view(self.swap_views[img_idx])
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear)];
            let render_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.swap_extent,
                })
                .layer_count(1)
                .color_attachments(&color_att);

            self.device.cmd_begin_rendering(cmd, &render_info);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipe_layout,
                0,
                &[desc_set],
                &[],
            );
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.swap_extent.width as f32,
                height: self.swap_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swap_extent,
            }];
            self.device.cmd_set_viewport(cmd, 0, &vp);
            self.device.cmd_set_scissor(cmd, 0, &sc);
            let push = [self.swap_extent.width as f32, self.swap_extent.height as f32];
            self.device.cmd_push_constants(
                cmd,
                self.pipe_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&push),
            );
            if count > 0 {
                self.device.cmd_draw(cmd, 6, count as u32, 0, 0);
            }
            self.device.cmd_end_rendering(cmd);

            let to_present = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(self.swap_images[img_idx])
                .subresource_range(color_subresource())];
            self.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_present),
            );

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer: {e}"))?;

            let wait_sems = [img_avail];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [render_done];
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems)];
            self.device
                .queue_submit(self.queue, &submit, fence)
                .map_err(|e| format!("queue_submit: {e}"))?;
            if has_atlas_rows {
                self.last_atlas_upload_frame = Some(self.frame_idx);
            }

            let swapchains = [self.swapchain];
            let indices = [img_idx as u32];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);
            let res = self.swapchain_loader.queue_present(self.queue, &present);
            self.frame_idx = (self.frame_idx + 1) % MAX_FRAMES;
            match res {
                Ok(suboptimal) => Ok(!suboptimal),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(false),
                Err(e) => Err(format!("queue_present: {e}")),
            }
        }
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.swap_extent.width, self.swap_extent.height)
    }
}

impl Drop for VkRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for f in &self.frames {
                self.device.destroy_fence(f.fence, None);
                self.device.destroy_semaphore(f.img_avail, None);
                self.device.unmap_memory(f.ssbo_mem);
                self.device.destroy_buffer(f.ssbo, None);
                self.device.free_memory(f.ssbo_mem, None);
            }
            for sem in self.swap_render_done.drain(..) {
                self.device.destroy_semaphore(sem, None);
            }
            self.device.unmap_memory(self.stage_staging_mem);
            self.device.destroy_buffer(self.stage_staging_buf, None);
            self.device.free_memory(self.stage_staging_mem, None);
            self.device.destroy_sampler(self.stage_sampler, None);
            self.device.destroy_image_view(self.stage_view, None);
            self.device.destroy_image(self.stage_img, None);
            self.device.free_memory(self.stage_mem, None);
            self.device.unmap_memory(self.tile_staging_mem);
            self.device.destroy_buffer(self.tile_staging_buf, None);
            self.device.free_memory(self.tile_staging_mem, None);
            self.device.destroy_sampler(self.tile_sampler, None);
            self.device.destroy_image_view(self.tile_view, None);
            self.device.destroy_image(self.tile_img, None);
            self.device.free_memory(self.tile_mem, None);
            self.device.unmap_memory(self.staging_mem);
            self.device.destroy_buffer(self.staging_buf, None);
            self.device.free_memory(self.staging_mem, None);
            self.device.destroy_sampler(self.atlas_sampler, None);
            self.device.destroy_image_view(self.atlas_view, None);
            self.device.destroy_image(self.atlas_img, None);
            self.device.free_memory(self.atlas_mem, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.desc_layout, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            for view in self.swap_views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(feature = "media")]
fn enqueue_tile_upload(
    queue: &mut VecDeque<TileUpload>,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
) {
    let expected = (w as usize)
        .saturating_mul(h as usize)
        .saturating_mul(4);
    if w == 0
        || h == 0
        || x.saturating_add(w) > TILE_ATLAS_DIM
        || y.saturating_add(h) > TILE_ATLAS_DIM
        || rgba.len() != expected
        || rgba.len() > TILE_STAGING_SLICE_BYTES
    {
        return;
    }
    if let Some(existing) = queue.iter_mut().find(|u| u.x == x && u.y == y) {
        existing.w = w;
        existing.h = h;
        existing.rgba = rgba;
        return;
    }
    while queue.len() >= MAX_PENDING_TILE_UPLOADS {
        queue.pop_front();
    }
    queue.push_back(TileUpload { x, y, w, h, rgba });
}

fn clamped_glyph_copy_rows(up: &AtlasUpload<'_>) -> u32 {
    if up.y0 >= ATLAS_DIM || up.bytes.is_empty() {
        return 0;
    }
    let bytes_rows = (up.bytes.len().min(GLYPH_STAGING_BYTES) as u32) / ATLAS_DIM;
    let max_rows = ATLAS_DIM
        .saturating_sub(up.y0)
        .min(up.y1.saturating_sub(up.y0));
    bytes_rows.min(max_rows)
}

fn create_swap_semaphores(
    device: &ash::Device,
    count: usize,
) -> Result<Vec<vk::Semaphore>, String> {
    let sem_info = vk::SemaphoreCreateInfo::default();
    let mut sems = Vec::with_capacity(count);
    for _ in 0..count {
        match unsafe { device.create_semaphore(&sem_info, None) } {
            Ok(sem) => sems.push(sem),
            Err(e) => {
                for sem in sems {
                    unsafe { device.destroy_semaphore(sem, None) };
                }
                return Err(format!("create_semaphore (swap): {e}"));
            }
        }
    }
    Ok(sems)
}

fn color_subresource() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32, String), String> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate_physical_devices: {e}"))?;

    let mut best: Option<(u32, vk::PhysicalDevice, u32, String)> = None;
    for pd in devices {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let Some(qf) = families.iter().enumerate().find_map(|(i, q)| {
            let graphics = q.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(pd, i as u32, surface)
                    .unwrap_or(false)
            };
            (graphics && present).then_some(i as u32)
        }) else {
            continue;
        };
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            _ => 1,
        };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if best.as_ref().is_none_or(|b| score > b.0) {
            best = Some((score, pd, qf, name));
        }
    }
    best.map(|(_, pd, qf, name)| (pd, qf, name))
        .ok_or_else(|| "no Vulkan 1.3 GPU with Wayland present support found".to_owned())
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
        {
            return Ok(i);
        }
    }
    Err("no suitable Vulkan memory type".to_owned())
}

fn create_mapped_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    prefer_device_local: bool,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut c_void), String> {
    let buf = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("create_buffer: {e}"))?;
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    let host_flags =
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mem_type = if prefer_device_local {
        find_memory_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL | host_flags,
        )
        .or_else(|_| find_memory_type(mem_props, req.memory_type_bits, host_flags))?
    } else {
        find_memory_type(mem_props, req.memory_type_bits, host_flags)?
    };
    let mem = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        )
    }
    .map_err(|e| format!("allocate_memory: {e}"))?;
    unsafe {
        device
            .bind_buffer_memory(buf, mem, 0)
            .map_err(|e| format!("bind_buffer_memory: {e}"))?;
        let ptr = device
            .map_memory(mem, 0, size, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("map_memory: {e}"))?;
        Ok((buf, mem, ptr))
    }
}

fn create_glyph_atlas(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView, vk::Sampler), String> {
    let img = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8_UNORM)
                .extent(vk::Extent3D {
                    width: ATLAS_DIM,
                    height: ATLAS_DIM,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .map_err(|e| format!("create_image: {e}"))?;
    let req = unsafe { device.get_image_memory_requirements(img) };
    let mem_type = find_memory_type(
        mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let mem = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        )
    }
    .map_err(|e| format!("allocate_memory (atlas): {e}"))?;
    unsafe {
        device
            .bind_image_memory(img, mem, 0)
            .map_err(|e| format!("bind_image_memory: {e}"))?;
    }
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8_UNORM)
                .subresource_range(color_subresource()),
            None,
        )
    }
    .map_err(|e| format!("create_image_view: {e}"))?;
    let sampler = unsafe {
        device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
            None,
        )
    }
    .map_err(|e| format!("create_sampler: {e}"))?;
    Ok((img, mem, view, sampler))
}

fn create_rgba_texture(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    dim: u32,
    label: &str,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView, vk::Sampler), String> {
    let img = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: dim,
                    height: dim,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .map_err(|e| format!("create_image ({label}): {e}"))?;
    let req = unsafe { device.get_image_memory_requirements(img) };
    let mem_type = find_memory_type(
        mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let mem = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        )
    }
    .map_err(|e| format!("allocate_memory ({label}): {e}"))?;
    unsafe {
        device
            .bind_image_memory(img, mem, 0)
            .map_err(|e| format!("bind_image_memory ({label}): {e}"))?;
    }
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(color_subresource()),
            None,
        )
    }
    .map_err(|e| format!("create_image_view ({label}): {e}"))?;
    let sampler = unsafe {
        device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
            None,
        )
    }
    .map_err(|e| format!("create_sampler ({label}): {e}"))?;
    Ok((img, mem, view, sampler))
}

type SwapchainBundle = (
    vk::SwapchainKHR,
    vk::Format,
    vk::Extent2D,
    Vec<vk::Image>,
    Vec<vk::ImageView>,
);

fn pick_present_mode(modes: &[vk::PresentModeKHR], bench_mode: bool) -> vk::PresentModeKHR {
    if bench_mode {
        if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            return vk::PresentModeKHR::IMMEDIATE;
        }
        if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            return vk::PresentModeKHR::MAILBOX;
        }
        return vk::PresentModeKHR::FIFO;
    }
    if modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else {
        vk::PresentModeKHR::FIFO
    }
}

fn pick_composite_alpha(
    supported: vk::CompositeAlphaFlagsKHR,
    transparent: bool,
) -> vk::CompositeAlphaFlagsKHR {
    if transparent {
        if supported.contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED) {
            return vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED;
        }
        if supported.contains(vk::CompositeAlphaFlagsKHR::INHERIT) {
            return vk::CompositeAlphaFlagsKHR::INHERIT;
        }
    }
    if supported.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
        vk::CompositeAlphaFlagsKHR::OPAQUE
    } else if supported.contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED) {
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
    } else if supported.contains(vk::CompositeAlphaFlagsKHR::INHERIT) {
        vk::CompositeAlphaFlagsKHR::INHERIT
    } else {
        vk::CompositeAlphaFlagsKHR::OPAQUE
    }
}

#[allow(clippy::too_many_arguments)]
fn create_swapchain(
    surface_loader: &khr::surface::Instance,
    swapchain_loader: &khr::swapchain::Device,
    device: &ash::Device,
    pdevice: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    width: u32,
    height: u32,
    old: vk::SwapchainKHR,
    bench_mode: bool,
    transparent: bool,
) -> Result<(SwapchainBundle, vk::CompositeAlphaFlagsKHR), String> {
    let caps = unsafe { surface_loader.get_physical_device_surface_capabilities(pdevice, surface) }
        .map_err(|e| format!("surface_capabilities: {e}"))?;
    let formats = unsafe { surface_loader.get_physical_device_surface_formats(pdevice, surface) }
        .map_err(|e| format!("surface_formats: {e}"))?;
    let present_modes =
        unsafe { surface_loader.get_physical_device_surface_present_modes(pdevice, surface) }
            .map_err(|e| format!("surface_present_modes: {e}"))?;
    let present_mode = pick_present_mode(&present_modes, bench_mode);
    let fmt = formats
        .iter()
        .copied()
        .find(|f| {
            matches!(f.format, vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM)
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .unwrap_or(formats[0]);

    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };
    let mut image_count = caps.min_image_count.max(2);
    if caps.max_image_count > 0 {
        image_count = image_count.min(caps.max_image_count);
    }

    let composite_alpha = pick_composite_alpha(caps.supported_composite_alpha, transparent);
    let sc_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(fmt.format)
        .image_color_space(fmt.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(composite_alpha)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old);

    let swapchain = unsafe { swapchain_loader.create_swapchain(&sc_info, None) }
        .map_err(|e| format!("create_swapchain: {e}"))?;
    let images = unsafe { swapchain_loader.get_swapchain_images(swapchain) }
        .map_err(|e| format!("get_swapchain_images: {e}"))?;
    let mut views = Vec::with_capacity(images.len());
    for &img in &images {
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(fmt.format)
                    .subresource_range(color_subresource()),
                None,
            )
        }
        .map_err(|e| format!("create_image_view (swap): {e}"))?;
        views.push(view);
    }
    Ok(((swapchain, fmt.format, extent, images, views), composite_alpha))
}

fn create_shader_module(device: &ash::Device, bytes: &[u8]) -> Result<vk::ShaderModule, String> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    assert!(remainder.is_empty(), "SPIR-V length must be multiple of 4");
    let words: Vec<u32> = chunks.iter().map(|c| u32::from_le_bytes(*c)).collect();
    unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
        .map_err(|e| format!("create_shader_module: {e}"))
}

fn create_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    format: vk::Format,
) -> Result<vk::Pipeline, String> {
    let vert = create_shader_module(device, VERT_SPV)?;
    let frag = create_shader_module(device, FRAG_SPV)?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let formats = [format];
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);

    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_asm)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering)];

    let res = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) };
    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    res.map(|v| v[0])
        .map_err(|(_, e)| format!("create_graphics_pipelines: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_uv_half_texel_bounds() {
        let inv = 1.0 / STAGE_TEX_DIM as f32;

        let uv_hd = stage_uv(1920, 1080);
        assert_eq!(uv_hd[0], 0.5 * inv);
        assert_eq!(uv_hd[1], 0.5 * inv);
        assert_eq!(uv_hd[2], 1919.5 * inv);
        assert_eq!(uv_hd[3], 1079.5 * inv);
        assert!(uv_hd[0] > 0.0 && uv_hd[2] < 1.0 && uv_hd[0] < uv_hd[2]);
        assert!(uv_hd[1] > 0.0 && uv_hd[3] < 1.0 && uv_hd[1] < uv_hd[3]);

        let uv_portrait = stage_uv(1080, 1920);
        assert_eq!(uv_portrait[2], 1079.5 * inv);
        assert_eq!(uv_portrait[3], 1919.5 * inv);
        assert!(uv_portrait[0] < uv_portrait[2] && uv_portrait[1] < uv_portrait[3]);

        // 1x1 edge case must not invert or leave [0, 1].
        let uv_one = stage_uv(1, 1);
        assert_eq!(uv_one[0], uv_one[2]);
        assert_eq!(uv_one[1], uv_one[3]);
        assert!(uv_one[0] > 0.0 && uv_one[0] < 1.0);

        // Defensive clamp on 0 or > STAGE_TEX_DIM.
        assert_eq!(stage_uv(0, 0), uv_one);
        let uv_max = stage_uv(4096, 4096);
        assert_eq!(uv_max, stage_uv(STAGE_TEX_DIM, STAGE_TEX_DIM));
        assert!(uv_max[2] < 1.0 && uv_max[3] < 1.0);
    }

    #[cfg(feature = "media")]
    #[test]
    fn enqueue_tile_upload_dedups_and_caps_queue() {
        let mut q = VecDeque::new();
        enqueue_tile_upload(&mut q, 4, 4, 2, 2, vec![1u8; 16]);
        enqueue_tile_upload(&mut q, 4, 4, 4, 2, vec![2u8; 32]);
        assert_eq!(q.len(), 1);
        assert_eq!((q[0].w, q[0].h, q[0].rgba.len(), q[0].rgba[0]), (4, 2, 32, 2));

        // Exceeding MAX_PENDING_TILE_UPLOADS drops oldest entries.
        q.clear();
        for i in 0..(MAX_PENDING_TILE_UPLOADS as u32 + 12) {
            let x = (i % 64) * 4;
            let y = (i / 64) * 4;
            enqueue_tile_upload(&mut q, x, y, 2, 2, vec![i as u8; 16]);
        }
        assert_eq!(q.len(), MAX_PENDING_TILE_UPLOADS);
        // Oldest 12 entries (i = 0..12) were evicted; front is i = 12 => x = 48, y = 0.
        assert_eq!((q.front().unwrap().x, q.front().unwrap().y), (48, 0));
    }

    #[test]
    fn clamped_glyph_copy_rows_prevents_oob_atlas_writes() {
        let buf = vec![0u8; GLYPH_STAGING_BYTES];
        // Normal in-bounds range.
        assert_eq!(
            clamped_glyph_copy_rows(&AtlasUpload {
                clear: false,
                y0: 10,
                y1: 20,
                bytes: &buf,
            }),
            10
        );
        // y0 >= ATLAS_DIM skips copy.
        assert_eq!(
            clamped_glyph_copy_rows(&AtlasUpload {
                clear: false,
                y0: ATLAS_DIM,
                y1: ATLAS_DIM + 8,
                bytes: &buf,
            }),
            0
        );
        // y1 beyond ATLAS_DIM clamps to remaining atlas rows.
        assert_eq!(
            clamped_glyph_copy_rows(&AtlasUpload {
                clear: false,
                y0: ATLAS_DIM - 5,
                y1: ATLAS_DIM + 100,
                bytes: &buf,
            }),
            5
        );
        // Inverted range skips copy.
        assert_eq!(
            clamped_glyph_copy_rows(&AtlasUpload {
                clear: false,
                y0: 40,
                y1: 20,
                bytes: &buf,
            }),
            0
        );
    }

    #[test]
    fn pick_composite_alpha_prefers_pre_multiplied_when_transparent() {
        let all = vk::CompositeAlphaFlagsKHR::OPAQUE
            | vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
            | vk::CompositeAlphaFlagsKHR::INHERIT;
        assert_eq!(
            pick_composite_alpha(all, false).as_raw(),
            vk::CompositeAlphaFlagsKHR::OPAQUE.as_raw()
        );
        assert_eq!(
            pick_composite_alpha(all, true).as_raw(),
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED.as_raw()
        );
        assert_eq!(
            pick_composite_alpha(
                vk::CompositeAlphaFlagsKHR::OPAQUE | vk::CompositeAlphaFlagsKHR::INHERIT,
                true
            )
            .as_raw(),
            vk::CompositeAlphaFlagsKHR::INHERIT.as_raw()
        );
        assert_eq!(
            pick_composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE, true).as_raw(),
            vk::CompositeAlphaFlagsKHR::OPAQUE.as_raw()
        );
    }
}
