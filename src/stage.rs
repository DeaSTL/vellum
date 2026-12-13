//! Off-thread `eventfd`-driven full-resolution image loader and real-time
//! streaming video player backing the Vulkan stage texture (`KIND_STAGE`).

use crate::vulkan::{STAGE_MAX_PIXELS, STAGE_TEX_DIM};
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, UNIX_EPOCH};

const MAX_IMAGE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_IMAGE_DIM: u32 = 16384;
const MAX_IMAGE_PIXELS: u64 = 64_000_000;
const MAX_IMAGE_ALLOC_BYTES: u64 = 128 * 1024 * 1024;
const IMAGE_LRU_CAPACITY: usize = 5;
const IMAGE_LRU_MAX_BYTES: usize = 48 * 1024 * 1024;
const MAX_PREFETCH_ITEMS: usize = 2;
pub const VIDEO_MAX_W: u32 = 1280;
pub const VIDEO_MAX_H: u32 = 720;
pub const VIDEO_FPS: f64 = 24.0;
const MIN_SPEED: f32 = 0.25;
const MAX_SPEED: f32 = 4.0;

#[derive(Debug, Clone)]
pub struct StageFrame {
    /// Generation token matching the `load_image` / `open_video` request
    /// (named `generation` because `gen` is a reserved keyword in Rust 2024).
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub pts_secs: f64,
    pub duration_secs: Option<f64>,
    pub ended: bool,
    pub from_cache: bool,
}

#[derive(Debug, Clone)]
pub enum StageEvent {
    Frame(StageFrame),
    Failed { generation: u64, message: String },
    Ended { generation: u64 },
}

enum StageTask {
    Image {
        generation: u64,
        path: PathBuf,
    },
    Video {
        generation: u64,
        path: PathBuf,
        known_dims: Option<(u32, u32)>,
        seek_secs: f64,
        duration_secs: Option<f64>,
    },
}

type ImageCacheKey = (PathBuf, u64, u64);

struct CachedStageImage {
    key: ImageCacheKey,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

struct ImageLru {
    entries: VecDeque<CachedStageImage>,
    total_bytes: usize,
}

impl ImageLru {
    fn new() -> Self {
        Self {
            entries: VecDeque::with_capacity(IMAGE_LRU_CAPACITY),
            total_bytes: 0,
        }
    }

    fn contains(&self, key: &ImageCacheKey) -> bool {
        self.entries.iter().any(|e| &e.key == key)
    }

    fn get(&mut self, key: &ImageCacheKey) -> Option<(u32, u32, Vec<u8>)> {
        let pos = self.entries.iter().position(|e| &e.key == key)?;
        let entry = self.entries.remove(pos)?;
        let res = (entry.width, entry.height, entry.rgba.clone());
        self.entries.push_back(entry);
        Some(res)
    }

    fn insert(&mut self, key: ImageCacheKey, width: u32, height: u32, rgba: Vec<u8>) {
        if let Some(pos) = self.entries.iter().position(|e| e.key.0 == key.0)
            && let Some(prev) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(prev.rgba.len());
        }
        let bytes = rgba.len();
        if bytes > IMAGE_LRU_MAX_BYTES {
            return;
        }
        while self.entries.len() >= IMAGE_LRU_CAPACITY
            || self.total_bytes.saturating_add(bytes) > IMAGE_LRU_MAX_BYTES
        {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.rgba.len());
        }
        self.total_bytes += bytes;
        self.entries.push_back(CachedStageImage {
            key,
            width,
            height,
            rgba,
        });
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }
}

struct WorkerState {
    epoch: u64,
    task: Option<StageTask>,
    prefetch_queue: VecDeque<PathBuf>,
    clear_cache: bool,
    needs_trim: bool,
    paused: bool,
    speed: f32,
    looping: bool,
    /// PID of the active `ffmpeg` child owned exclusively by the worker thread.
    /// UI-thread callers only send non-blocking `SIGKILL` under this lock; the worker
    /// clears this field under the lock before reaping with `child.wait()`.
    active_child_pid: Option<u32>,
    shutdown: bool,
}

pub struct StageLoader {
    state: Arc<(Mutex<WorkerState>, Condvar)>,
    events: Arc<Mutex<VecDeque<StageEvent>>>,
    event_fd: RawFd,
    worker: Option<JoinHandle<()>>,
}

impl StageLoader {
    pub fn new(on_idle_trim: Option<fn()>) -> io::Result<Self> {
        let event_fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if event_fd < 0 {
            return Err(io::Error::last_os_error());
        }

        let state = Arc::new((
            Mutex::new(WorkerState {
                epoch: 0,
                task: None,
                prefetch_queue: VecDeque::with_capacity(MAX_PREFETCH_ITEMS),
                clear_cache: false,
                needs_trim: false,
                paused: false,
                speed: 1.0,
                looping: false,
                active_child_pid: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let events = Arc::new(Mutex::new(VecDeque::new()));

        let st = Arc::clone(&state);
        let ev = Arc::clone(&events);
        let handle = match thread::Builder::new()
            .name("vellum-stage".to_owned())
            .spawn(move || worker_loop(st, ev, event_fd, on_idle_trim))
        {
            Ok(h) => h,
            Err(e) => {
                unsafe {
                    libc::close(event_fd);
                }
                return Err(e);
            }
        };

        Ok(Self {
            state,
            events,
            event_fd,
            worker: Some(handle),
        })
    }

    pub fn event_fd(&self) -> RawFd {
        self.event_fd
    }

    /// Reads and resets the `eventfd` readiness counter after `epoll` wakes up.
    pub fn drain_eventfd(&self) {
        let mut val: u64 = 0;
        unsafe {
            libc::read(
                self.event_fd,
                (&mut val as *mut u64).cast::<c_void>(),
                std::mem::size_of::<u64>(),
            );
        }
    }

    /// Cancels any running image/video task and decodes a full-resolution image off-thread.
    pub fn load_image(&self, generation: u64, path: PathBuf) {
        {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.epoch = guard.epoch.wrapping_add(1);
            guard.prefetch_queue.retain(|p| p != &path);
            guard.task = Some(StageTask::Image { generation, path });
            kill_pid_nonblocking(guard.active_child_pid.take());
            cvar.notify_all();
        }
        {
            let mut ev = self.events.lock().unwrap_or_else(|p| p.into_inner());
            ev.clear();
        }
    }

    /// Queues up to 2 low-priority idle prefetch paths (e.g. `[next, prev]`) decoded
    /// into the worker's LRU cache when idle and preempted immediately on new commands.
    pub fn prefetch_images(&self, paths: Vec<PathBuf>) {
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        guard.prefetch_queue.clear();
        for path in paths.into_iter().take(MAX_PREFETCH_ITEMS) {
            if !guard.prefetch_queue.contains(&path) {
                guard.prefetch_queue.push_back(path);
            }
        }
        if !guard.prefetch_queue.is_empty() {
            cvar.notify_all();
        }
    }

    /// Cancels any running video cleanly and starts streaming video playback via `ffmpeg`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_video(
        &self,
        generation: u64,
        path: PathBuf,
        known_dims: Option<(u32, u32)>,
        seek_secs: f64,
        duration_secs: Option<f64>,
        paused: bool,
        speed: f32,
        looping: bool,
    ) {
        {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.epoch = guard.epoch.wrapping_add(1);
            guard.prefetch_queue.clear();
            guard.paused = paused;
            guard.speed = clamp_speed(speed);
            guard.looping = looping;
            guard.task = Some(StageTask::Video {
                generation,
                path,
                known_dims,
                seek_secs: sanitize_seek(seek_secs),
                duration_secs,
            });
            kill_pid_nonblocking(guard.active_child_pid.take());
            cvar.notify_all();
        }
        {
            let mut ev = self.events.lock().unwrap_or_else(|p| p.into_inner());
            ev.clear();
        }
    }

    pub fn set_paused(&self, paused: bool) {
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        if guard.paused != paused {
            guard.paused = paused;
            cvar.notify_all();
        }
    }

    pub fn set_speed(&self, speed: f32) {
        let clamped = clamp_speed(speed);
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        if (guard.speed - clamped).abs() > f32::EPSILON {
            guard.speed = clamped;
            cvar.notify_all();
        }
    }

    pub fn set_looping(&self, looping: bool) {
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        if guard.looping != looping {
            guard.looping = looping;
            cvar.notify_all();
        }
    }

    /// Non-blockingly cancels any active `ffmpeg` child (reaped off-thread by the worker),
    /// drops buffered frames, clears the decoded image LRU cache, and schedules `on_idle_trim`.
    pub fn stop(&self) {
        {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.epoch = guard.epoch.wrapping_add(1);
            guard.task = None;
            guard.prefetch_queue.clear();
            guard.clear_cache = true;
            guard.needs_trim = true;
            kill_pid_nonblocking(guard.active_child_pid.take());
            cvar.notify_all();
        }
        {
            let mut ev = self.events.lock().unwrap_or_else(|p| p.into_inner());
            ev.clear();
        }
    }

    /// Drains all pending events produced by the background stage worker.
    pub fn poll_events(&self) -> Vec<StageEvent> {
        let mut ev = self.events.lock().unwrap_or_else(|p| p.into_inner());
        ev.drain(..).collect()
    }
}

impl Drop for StageLoader {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.shutdown = true;
            guard.epoch = guard.epoch.wrapping_add(1);
            guard.task = None;
            guard.prefetch_queue.clear();
            guard.clear_cache = true;
            kill_pid_nonblocking(guard.active_child_pid.take());
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        unsafe {
            libc::close(self.event_fd);
        }
    }
}

/// Computes scaled even video dimensions `(vw, vh)` (`>= 2`) fitting inside
/// `VIDEO_MAX_W × VIDEO_MAX_H` (`1280×720`) while preserving aspect ratio.
pub fn compute_video_dims(src_w: u32, src_h: u32) -> (u32, u32) {
    if src_w == 0 || src_h == 0 {
        return (640, 360);
    }
    let scale = (VIDEO_MAX_W as f64 / src_w as f64)
        .min(VIDEO_MAX_H as f64 / src_h as f64)
        .min(1.0);
    let rw = ((src_w as f64 * scale).round() as u32).min(VIDEO_MAX_W);
    let rh = ((src_h as f64 * scale).round() as u32).min(VIDEO_MAX_H);
    let vw = (rw & !1).clamp(2, VIDEO_MAX_W);
    let vh = (rh & !1).clamp(2, VIDEO_MAX_H);
    (vw, vh)
}

/// Computes stage-capped image dimensions fitting within `STAGE_TEX_DIM` on each
/// axis and `STAGE_MAX_PIXELS` total pixels, preserving aspect ratio.
pub fn compute_stage_image_dims(src_w: u32, src_h: u32) -> Option<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return None;
    }
    let pixels = (src_w as usize).saturating_mul(src_h as usize);
    if src_w <= STAGE_TEX_DIM && src_h <= STAGE_TEX_DIM && pixels <= STAGE_MAX_PIXELS {
        return Some((src_w, src_h));
    }

    let dim_scale = (STAGE_TEX_DIM as f64 / src_w as f64).min(STAGE_TEX_DIM as f64 / src_h as f64);
    let pix_scale = (STAGE_MAX_PIXELS as f64 / (src_w as f64 * src_h as f64)).sqrt();
    let scale = dim_scale.min(pix_scale).min(1.0);

    let rw = ((src_w as f64 * scale).round() as u32).clamp(1, STAGE_TEX_DIM);
    let rh = ((src_h as f64 * scale).round() as u32).clamp(1, STAGE_TEX_DIM);
    if (rw as usize).saturating_mul(rh as usize) <= STAGE_MAX_PIXELS {
        return Some((rw, rh));
    }

    let fw = ((src_w as f64 * scale).floor() as u32).clamp(1, STAGE_TEX_DIM);
    let fh = ((src_h as f64 * scale).floor() as u32).clamp(1, STAGE_TEX_DIM);
    Some((fw, fh))
}

#[inline]
fn clamp_speed(speed: f32) -> f32 {
    if speed.is_finite() {
        speed.clamp(MIN_SPEED, MAX_SPEED)
    } else {
        1.0
    }
}

#[inline]
fn sanitize_seek(seek_secs: f64) -> f64 {
    if seek_secs.is_finite() && seek_secs > 0.0 {
        seek_secs
    } else {
        0.0
    }
}

#[inline]
fn frame_interval(speed: f32) -> Duration {
    Duration::from_secs_f64(1.0 / (VIDEO_FPS * clamp_speed(speed) as f64))
}

fn kill_pid_nonblocking(pid: Option<u32>) {
    if let Some(pid) = pid
        && let Ok(pid_t) = libc::pid_t::try_from(pid)
        && pid_t > 0
    {
        unsafe {
            libc::kill(pid_t, libc::SIGKILL);
        }
    }
}

fn image_cache_key(path: &Path) -> Option<ImageCacheKey> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    Some((path.to_path_buf(), mtime_secs, meta.len()))
}

fn signal_eventfd(event_fd: RawFd) {
    let one: u64 = 1;
    unsafe {
        libc::write(
            event_fd,
            (&one as *const u64).cast::<c_void>(),
            std::mem::size_of::<u64>(),
        );
    }
}

fn push_event(events: &Mutex<VecDeque<StageEvent>>, event_fd: RawFd, event: StageEvent) {
    {
        let mut guard = events.lock().unwrap_or_else(|p| p.into_inner());
        match event {
            StageEvent::Frame(frame) => {
                // Latest-frame overwrite: never let unconsumed video frames pile up in RAM.
                if let Some(slot) = guard
                    .iter_mut()
                    .rev()
                    .find(|e| matches!(e, StageEvent::Frame(_)))
                {
                    *slot = StageEvent::Frame(frame);
                } else {
                    guard.push_back(StageEvent::Frame(frame));
                }
            }
            other => guard.push_back(other),
        }
    }
    signal_eventfd(event_fd);
}

fn is_epoch_current(state: &(Mutex<WorkerState>, Condvar), my_epoch: u64) -> bool {
    let guard = state.0.lock().unwrap_or_else(|p| p.into_inner());
    guard.epoch == my_epoch && !guard.shutdown
}

fn worker_loop(
    state: Arc<(Mutex<WorkerState>, Condvar)>,
    events: Arc<Mutex<VecDeque<StageEvent>>>,
    event_fd: RawFd,
    on_idle_trim: Option<fn()>,
) {
    let mut resizer = Resizer::new();
    let mut cache = ImageLru::new();
    let mut did_work = false;

    loop {
        let (do_clear, my_epoch, task, prefetch) = {
            let (lock, cvar) = &*state;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            while !guard.clear_cache
                && guard.task.is_none()
                && guard.prefetch_queue.is_empty()
                && !guard.shutdown
            {
                if did_work || guard.needs_trim {
                    guard.needs_trim = false;
                    drop(guard);
                    if let Some(trim) = on_idle_trim {
                        trim();
                    }
                    did_work = false;
                    guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                    continue;
                }
                guard = cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
            }
            if guard.shutdown {
                break;
            }
            let do_clear = std::mem::take(&mut guard.clear_cache);
            let epoch = guard.epoch;
            let task = guard.task.take();
            let prefetch = if task.is_none() {
                guard.prefetch_queue.pop_front()
            } else {
                None
            };
            (do_clear, epoch, task, prefetch)
        };

        if do_clear {
            cache.clear();
            did_work = true;
        }

        if let Some(task) = task {
            did_work = true;
            match task {
                StageTask::Image { generation, path } => {
                    run_image(
                        &state,
                        &events,
                        event_fd,
                        &mut resizer,
                        &mut cache,
                        my_epoch,
                        generation,
                        &path,
                    );
                }
                StageTask::Video {
                    generation,
                    path,
                    known_dims,
                    seek_secs,
                    duration_secs,
                } => {
                    run_video(
                        &state,
                        &events,
                        event_fd,
                        my_epoch,
                        generation,
                        &path,
                        known_dims,
                        seek_secs,
                        duration_secs,
                    );
                }
            }
        } else if let Some(path) = prefetch
            && run_prefetch(&state, &mut resizer, &mut cache, my_epoch, &path)
        {
            did_work = true;
        }
    }
}

fn can_store_in_cache(state: &(Mutex<WorkerState>, Condvar)) -> bool {
    let guard = state.0.lock().unwrap_or_else(|p| p.into_inner());
    !guard.clear_cache && !guard.shutdown
}

fn run_prefetch(
    state: &(Mutex<WorkerState>, Condvar),
    resizer: &mut Resizer,
    cache: &mut ImageLru,
    my_epoch: u64,
    path: &Path,
) -> bool {
    if !is_epoch_current(state, my_epoch) {
        return false;
    }
    let Some(key) = image_cache_key(path) else {
        return false;
    };
    if cache.contains(&key) {
        return false;
    }
    if let Ok((width, height, rgba)) = decode_stage_image(path, resizer) {
        if can_store_in_cache(state) {
            cache.insert(key, width, height, rgba);
        }
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn run_image(
    state: &(Mutex<WorkerState>, Condvar),
    events: &Mutex<VecDeque<StageEvent>>,
    event_fd: RawFd,
    resizer: &mut Resizer,
    cache: &mut ImageLru,
    my_epoch: u64,
    generation: u64,
    path: &Path,
) {
    let cache_key = image_cache_key(path);
    if let Some(ref key) = cache_key
        && let Some((width, height, rgba)) = cache.get(key)
    {
        if is_epoch_current(state, my_epoch) {
            push_event(
                events,
                event_fd,
                StageEvent::Frame(StageFrame {
                    generation,
                    width,
                    height,
                    rgba,
                    pts_secs: 0.0,
                    duration_secs: None,
                    ended: false,
                    from_cache: true,
                }),
            );
        }
        return;
    }

    match decode_stage_image(path, resizer) {
        Ok((width, height, rgba)) => {
            if let Some(key) = cache_key
                && rgba.len() <= IMAGE_LRU_MAX_BYTES
                && can_store_in_cache(state)
            {
                cache.insert(key, width, height, rgba.clone());
            }
            if is_epoch_current(state, my_epoch) {
                push_event(
                    events,
                    event_fd,
                    StageEvent::Frame(StageFrame {
                        generation,
                        width,
                        height,
                        rgba,
                        pts_secs: 0.0,
                        duration_secs: None,
                        ended: false,
                        from_cache: false,
                    }),
                );
            }
        }
        Err(message) => {
            if is_epoch_current(state, my_epoch) {
                push_event(
                    events,
                    event_fd,
                    StageEvent::Failed {
                        generation,
                        message,
                    },
                );
            }
        }
    }
}

fn stage_image_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC_BYTES);
    limits
}

fn decode_stage_image(path: &Path, resizer: &mut Resizer) -> Result<(u32, u32, Vec<u8>), String> {
    let pre_meta = std::fs::metadata(path).map_err(|e| format!("stat image: {e}"))?;
    if !pre_meta.is_file() {
        return Err("path is not a regular file".to_owned());
    }
    let mut file = File::open(path).map_err(|e| format!("open image: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("stat image: {e}"))?;
    if !meta.is_file() {
        return Err("path is not a regular file".to_owned());
    }
    let len = meta.len();
    if len == 0 {
        return Err("image file is empty".to_owned());
    }
    if len > MAX_IMAGE_BYTES {
        return Err(format!(
            "image exceeds {} MiB limit",
            MAX_IMAGE_BYTES / (1024 * 1024)
        ));
    }

    let ext_format = image::ImageFormat::from_path(path).ok();
    let probe_file = file
        .try_clone()
        .map_err(|e| format!("clone image handle: {e}"))?;
    let mut probe = image::ImageReader::new(BufReader::new(probe_file));
    if let Some(fmt) = ext_format {
        probe.set_format(fmt);
    }
    let mut probe = probe
        .with_guessed_format()
        .map_err(|e| format!("guess image format: {e}"))?;
    probe.limits(stage_image_limits());
    let (hdr_w, hdr_h) = probe
        .into_dimensions()
        .map_err(|e| format!("probe image dimensions: {e}"))?;
    if hdr_w == 0
        || hdr_h == 0
        || hdr_w > MAX_IMAGE_DIM
        || hdr_h > MAX_IMAGE_DIM
        || u64::from(hdr_w) * u64::from(hdr_h) > MAX_IMAGE_PIXELS
    {
        return Err(format!(
            "image dimensions {hdr_w}x{hdr_h} exceed pixel safety limit"
        ));
    }

    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("rewind image: {e}"))?;
    let mut reader = image::ImageReader::new(BufReader::new(file));
    if let Some(fmt) = ext_format {
        reader.set_format(fmt);
    }
    let mut reader = reader
        .with_guessed_format()
        .map_err(|e| format!("guess image format: {e}"))?;
    reader.limits(stage_image_limits());
    let img = reader.decode().map_err(|e| format!("decode image: {e}"))?;

    let rgba = img.into_rgba8();
    let (src_w, src_h) = (rgba.width(), rgba.height());
    let (dst_w, dst_h) =
        compute_stage_image_dims(src_w, src_h).ok_or_else(|| "invalid image dimensions".to_owned())?;

    if src_w == dst_w && src_h == dst_h {
        return Ok((src_w, src_h, rgba.into_raw()));
    }

    let src_image = Image::from_vec_u8(src_w, src_h, rgba.into_raw(), PixelType::U8x4)
        .map_err(|e| format!("resize source buffer: {e}"))?;
    let mut dst_image = Image::new(dst_w, dst_h, PixelType::U8x4);
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
    resizer
        .resize(&src_image, &mut dst_image, Some(&options))
        .map_err(|e| format!("SIMD resize image: {e}"))?;
    Ok((dst_w, dst_h, dst_image.into_vec()))
}

fn probe_video_dims(path: &Path) -> Option<(u32, u32)> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = std::str::from_utf8(&out.stdout).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split('x');
        let w = parts.next()?.trim().parse::<u32>().ok()?;
        let h = parts.next()?.trim().parse::<u32>().ok()?;
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn run_video(
    state: &(Mutex<WorkerState>, Condvar),
    events: &Mutex<VecDeque<StageEvent>>,
    event_fd: RawFd,
    my_epoch: u64,
    generation: u64,
    path: &Path,
    known_dims: Option<(u32, u32)>,
    seek_secs: f64,
    duration_secs: Option<f64>,
) {
    let meta = match std::fs::metadata(path) {
        Ok(m) if m.is_file() && m.len() > 0 => m,
        Ok(m) if !m.is_file() => {
            if is_epoch_current(state, my_epoch) {
                push_event(
                    events,
                    event_fd,
                    StageEvent::Failed {
                        generation,
                        message: "video path is not a regular file".to_owned(),
                    },
                );
            }
            return;
        }
        Ok(_) => {
            if is_epoch_current(state, my_epoch) {
                push_event(
                    events,
                    event_fd,
                    StageEvent::Failed {
                        generation,
                        message: "video file is empty".to_owned(),
                    },
                );
            }
            return;
        }
        Err(e) => {
            if is_epoch_current(state, my_epoch) {
                push_event(
                    events,
                    event_fd,
                    StageEvent::Failed {
                        generation,
                        message: format!("stat video: {e}"),
                    },
                );
            }
            return;
        }
    };
    let _ = meta;

    let raw_dims = known_dims
        .filter(|&(w, h)| w > 0 && h > 0)
        .or_else(|| probe_video_dims(path));

    if !is_epoch_current(state, my_epoch) {
        return;
    }

    let Some((src_w, src_h)) = raw_dims else {
        push_event(
            events,
            event_fd,
            StageEvent::Failed {
                generation,
                message: "failed to probe video dimensions".to_owned(),
            },
        );
        return;
    };

    let (vw, vh) = compute_video_dims(src_w, src_h);
    let frame_bytes = (vw as usize) * (vh as usize) * 4;
    let vf = format!("scale={vw}:{vh}:flags=fast_bilinear,fps={VIDEO_FPS:.0}");

    let mut current_seek = seek_secs;

    loop {
        if !is_epoch_current(state, my_epoch) {
            return;
        }

        let seek_arg = format!("{current_seek:.3}");
        let mut child = match Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-ss",
                &seek_arg,
                "-i",
            ])
            .arg(path)
            .args([
                "-vf",
                &vf,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                if is_epoch_current(state, my_epoch) {
                    push_event(
                        events,
                        event_fd,
                        StageEvent::Failed {
                            generation,
                            message: format!("spawn ffmpeg: {e}"),
                        },
                    );
                }
                return;
            }
        };

        let Some(mut stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            if is_epoch_current(state, my_epoch) {
                push_event(
                    events,
                    event_fd,
                    StageEvent::Failed {
                        generation,
                        message: "ffmpeg stdout unavailable".to_owned(),
                    },
                );
            }
            return;
        };

        // Publish child PID under the lock so stop()/load_image()/open_video()/Drop can
        // send non-blocking SIGKILL while the worker retains sole ownership for wait().
        let registered = {
            let mut guard = state.0.lock().unwrap_or_else(|p| p.into_inner());
            if guard.epoch == my_epoch && !guard.shutdown {
                guard.active_child_pid = Some(child.id());
                true
            } else {
                false
            }
        };
        if !registered {
            drop(stdout);
            let _ = child.kill();
            let _ = child.wait();
            return;
        }

        let mut frame_index: u64 = 0;
        let mut next_frame_at = Instant::now();
        let mut canceled = false;

        loop {
            let mut rgba = vec![0u8; frame_bytes];
            if stdout.read_exact(&mut rgba).is_err() {
                break;
            }

            if !is_epoch_current(state, my_epoch) {
                canceled = true;
                break;
            }

            let pts_secs = current_seek + (frame_index as f64) / VIDEO_FPS;
            push_event(
                events,
                event_fd,
                StageEvent::Frame(StageFrame {
                    generation,
                    width: vw,
                    height: vh,
                    rgba,
                    pts_secs,
                    duration_secs,
                    ended: false,
                    from_cache: false,
                }),
            );
            frame_index += 1;

            // Pace subsequent frames or sleep cleanly on Condvar while paused.
            let (lock, cvar) = state;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            if guard.epoch != my_epoch || guard.shutdown {
                canceled = true;
                break;
            }

            if frame_index == 1 {
                next_frame_at = Instant::now() + frame_interval(guard.speed);
            } else {
                let now = Instant::now();
                next_frame_at += frame_interval(guard.speed);
                if next_frame_at < now {
                    next_frame_at = now;
                }
            }

            loop {
                if guard.epoch != my_epoch || guard.shutdown {
                    canceled = true;
                    break;
                }
                if guard.paused {
                    guard = cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
                    next_frame_at = Instant::now();
                    continue;
                }
                let now = Instant::now();
                if now >= next_frame_at {
                    break;
                }
                let rem = (next_frame_at - now).min(frame_interval(guard.speed));
                let (g, _) = cvar
                    .wait_timeout(guard, rem)
                    .unwrap_or_else(|p| p.into_inner());
                guard = g;
            }

            if canceled {
                break;
            }
        }

        drop(stdout);

        // Clear published PID under lock BEFORE calling child.wait() so no caller can
        // ever signal a reused PID, then kill (if canceled) and reap off the UI thread.
        {
            let mut guard = state.0.lock().unwrap_or_else(|p| p.into_inner());
            if guard.active_child_pid == Some(child.id()) {
                guard.active_child_pid = None;
            }
        }
        if canceled || !is_epoch_current(state, my_epoch) {
            let _ = child.kill();
        }
        let _ = child.wait();

        if canceled || !is_epoch_current(state, my_epoch) {
            return;
        }

        if frame_index == 0 {
            if current_seek > 0.0 {
                let looping = state.0.lock().unwrap_or_else(|p| p.into_inner()).looping;
                if looping {
                    current_seek = 0.0;
                    continue;
                }
                push_event(events, event_fd, StageEvent::Ended { generation });
                wait_until_epoch_changes(state, my_epoch);
                return;
            }
            push_event(
                events,
                event_fd,
                StageEvent::Failed {
                    generation,
                    message: "ffmpeg produced no video frames".to_owned(),
                },
            );
            return;
        }

        let looping = state.0.lock().unwrap_or_else(|p| p.into_inner()).looping;
        if looping {
            current_seek = 0.0;
            continue;
        }

        push_event(events, event_fd, StageEvent::Ended { generation });
        wait_until_epoch_changes(state, my_epoch);
        return;
    }
}

fn wait_until_epoch_changes(state: &(Mutex<WorkerState>, Condvar), my_epoch: u64) {
    let (lock, cvar) = state;
    let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
    while guard.epoch == my_epoch && !guard.shutdown {
        guard = cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "vellum-stage-test-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    fn wait_eventfd(fd: RawFd, timeout_ms: i32) -> bool {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        rc > 0 && (pfd.revents & libc::POLLIN) != 0
    }

    #[test]
    fn load_image_decodes_png_signals_eventfd_and_matches_rgba() {
        let dir = unique_tmp_dir("png");
        let png_path = dir.join("sample.png");
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_fn(320, 180, |x, y| {
            Rgba([
                (x % 256) as u8,
                (y % 256) as u8,
                ((x + y) % 256) as u8,
                255,
            ])
        });
        let expected_rgba = img.as_raw().clone();
        img.save(&png_path).unwrap();

        let loader = StageLoader::new(None).expect("create StageLoader");
        loader.load_image(42, png_path);

        assert!(
            wait_eventfd(loader.event_fd(), 5000),
            "eventfd should become readable once image decode completes"
        );
        loader.drain_eventfd();

        let events = loader.poll_events();
        assert_eq!(events.len(), 1);
        match &events[0] {
            StageEvent::Frame(frame) => {
                assert_eq!(frame.generation, 42);
                assert_eq!(frame.width, 320);
                assert_eq!(frame.height, 180);
                assert_eq!(frame.rgba, expected_rgba);
                assert_eq!(frame.pts_secs, 0.0);
                assert_eq!(frame.duration_secs, None);
                assert!(!frame.ended);
                assert!(!frame.from_cache);
            }
            other => panic!("expected StageEvent::Frame, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn image_lru_hits_prefetches_and_clears_on_stop() {
        let dir = unique_tmp_dir("lru");
        let save_png = |name: &str, r: u8| -> (PathBuf, Vec<u8>) {
            let p = dir.join(name);
            let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
                ImageBuffer::from_fn(64, 48, |x, y| Rgba([r, x as u8, y as u8, 255]));
            let raw = img.as_raw().clone();
            img.save(&p).unwrap();
            (p, raw)
        };
        let (p1, raw1) = save_png("one.png", 10);
        let (p2, raw2) = save_png("two.png", 200);

        let loader = StageLoader::new(None).expect("create StageLoader");

        // Initial load: cache miss.
        loader.load_image(1, p1.clone());
        assert!(wait_eventfd(loader.event_fd(), 5000));
        loader.drain_eventfd();
        let evs = loader.poll_events();
        match &evs[0] {
            StageEvent::Frame(f) => {
                assert_eq!(f.generation, 1);
                assert!(!f.from_cache);
                assert_eq!(f.rgba, raw1);
            }
            other => panic!("expected Frame, got {other:?}"),
        }

        // Queue idle prefetch for p2 and let worker populate LRU.
        loader.prefetch_images(vec![p2.clone()]);
        std::thread::sleep(Duration::from_millis(120));

        // Loading p2 should now be an instant LRU hit.
        loader.load_image(2, p2);
        assert!(wait_eventfd(loader.event_fd(), 5000));
        loader.drain_eventfd();
        let evs = loader.poll_events();
        match &evs[0] {
            StageEvent::Frame(f) => {
                assert_eq!(f.generation, 2);
                assert!(f.from_cache, "prefetched image should be served from LRU");
                assert_eq!(f.rgba, raw2);
            }
            other => panic!("expected Frame, got {other:?}"),
        }

        // Re-loading p1 hits LRU cache as well.
        loader.load_image(3, p1.clone());
        assert!(wait_eventfd(loader.event_fd(), 5000));
        loader.drain_eventfd();
        let evs = loader.poll_events();
        match &evs[0] {
            StageEvent::Frame(f) => {
                assert_eq!(f.generation, 3);
                assert!(f.from_cache, "recently loaded image should hit LRU");
                assert_eq!(f.rgba, raw1);
            }
            other => panic!("expected Frame, got {other:?}"),
        }

        // stop() clears the LRU cache so next load of p1 is a miss.
        loader.stop();
        loader.load_image(4, p1);
        assert!(wait_eventfd(loader.event_fd(), 5000));
        loader.drain_eventfd();
        let evs = loader.poll_events();
        match &evs[0] {
            StageEvent::Frame(f) => {
                assert_eq!(f.generation, 4);
                assert!(!f.from_cache, "stop() must clear LRU cache");
            }
            other => panic!("expected Frame, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn image_lru_respects_slot_and_byte_caps() {
        let mut lru = ImageLru::new();
        for i in 0..7u64 {
            lru.insert(
                (PathBuf::from(format!("img_{i}.png")), i, 100),
                4,
                4,
                vec![i as u8; 64],
            );
        }
        assert_eq!(lru.entries.len(), IMAGE_LRU_CAPACITY);
        assert!(lru.get(&(PathBuf::from("img_0.png"), 0, 100)).is_none());
        assert!(lru.get(&(PathBuf::from("img_1.png"), 1, 100)).is_none());
        assert!(lru.get(&(PathBuf::from("img_2.png"), 2, 100)).is_some());

        // Byte cap eviction: 3 x 20 MiB > 48 MiB -> keeps at most 2.
        lru.clear();
        let chunk = 20 * 1024 * 1024;
        for i in 0..3u64 {
            lru.insert(
                (PathBuf::from(format!("big_{i}.png")), i, chunk as u64),
                1,
                1,
                vec![0u8; chunk],
            );
        }
        assert_eq!(lru.entries.len(), 2);
        assert!(lru.total_bytes <= IMAGE_LRU_MAX_BYTES);
    }

    #[test]
    fn load_image_rejects_empty_file_with_failed_event() {
        let dir = unique_tmp_dir("empty");
        let empty_path = dir.join("empty.png");
        std::fs::write(&empty_path, []).unwrap();

        let loader = StageLoader::new(None).expect("create StageLoader");
        loader.load_image(7, empty_path);

        assert!(
            wait_eventfd(loader.event_fd(), 5000),
            "eventfd should signal on failure"
        );
        loader.drain_eventfd();

        let events = loader.poll_events();
        assert_eq!(events.len(), 1);
        match &events[0] {
            StageEvent::Failed {
                generation,
                message,
            } => {
                assert_eq!(*generation, 7);
                assert!(!message.is_empty());
            }
            other => panic!("expected StageEvent::Failed, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_video_dims_produces_even_aspect_preserving_bounds() {
        let cases = [
            (1920, 1080, (1280, 720)),
            (3840, 2160, (1280, 720)),
            (1280, 720, (1280, 720)),
            (640, 480, (640, 480)),
            (1080, 1920, (404, 720)),
            (1000, 1000, (720, 720)),
            (3, 3, (2, 2)),
        ];
        for (sw, sh, expected) in cases {
            let (vw, vh) = compute_video_dims(sw, sh);
            assert_eq!((vw, vh), expected, "for {sw}x{sh}");
            assert_eq!(vw % 2, 0, "width must be even");
            assert_eq!(vh % 2, 0, "height must be even");
            assert!((2..=VIDEO_MAX_W).contains(&vw));
            assert!((2..=VIDEO_MAX_H).contains(&vh));
            let src_ar = sw as f64 / sh as f64;
            let dst_ar = vw as f64 / vh as f64;
            assert!(
                (src_ar - dst_ar).abs() / src_ar < 0.05,
                "aspect drift too large for {sw}x{sh} -> {vw}x{vh}"
            );
        }
    }

    #[test]
    fn compute_stage_image_dims_caps_axis_and_pixel_budget() {
        assert_eq!(compute_stage_image_dims(1920, 1080), Some((1920, 1080)));
        assert_eq!(compute_stage_image_dims(1080, 1920), Some((1080, 1920)));
        assert_eq!(compute_stage_image_dims(3840, 2160), Some((1920, 1080)));
        assert_eq!(compute_stage_image_dims(2160, 3840), Some((1080, 1920)));

        let (sq_w, sq_h) = compute_stage_image_dims(2000, 2000).unwrap();
        assert_eq!(sq_w, sq_h);
        assert!(sq_w <= STAGE_TEX_DIM && sq_h <= STAGE_TEX_DIM);
        assert!((sq_w as usize) * (sq_h as usize) <= STAGE_MAX_PIXELS);
    }

    #[test]
    fn decode_stage_image_rejects_oversized_and_corrupt_headers() {
        fn crc32(bytes: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }
        let make_ihdr = |w: u32, h: u32| -> Vec<u8> {
            let mut out = Vec::from([0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
            out.extend_from_slice(&13u32.to_be_bytes());
            let mut chunk = Vec::with_capacity(17);
            chunk.extend_from_slice(b"IHDR");
            chunk.extend_from_slice(&w.to_be_bytes());
            chunk.extend_from_slice(&h.to_be_bytes());
            chunk.extend_from_slice(&[8, 0, 0, 0, 0]);
            out.extend_from_slice(&chunk);
            out.extend_from_slice(&crc32(&chunk).to_be_bytes());
            out
        };

        let dir = unique_tmp_dir("bomb");
        let bomb_100mp = dir.join("bomb_100mp.png");
        let bomb_wide = dir.join("bomb_wide.png");
        let corrupt = dir.join("corrupt.png");
        std::fs::write(&bomb_100mp, make_ihdr(10_000, 10_000)).unwrap();
        std::fs::write(&bomb_wide, make_ihdr(MAX_IMAGE_DIM + 1, 64)).unwrap();
        std::fs::write(&corrupt, b"not-a-valid-image").unwrap();

        let mut resizer = Resizer::new();
        assert!(decode_stage_image(&bomb_100mp, &mut resizer).is_err());
        assert!(decode_stage_image(&bomb_wide, &mut resizer).is_err());
        assert!(decode_stage_image(&corrupt, &mut resizer).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
