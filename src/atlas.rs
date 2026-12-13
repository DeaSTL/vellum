//! 24x24 (576-slot) LRU RGBA8 image/video thumbnail atlas allocator + off-thread
//! decode worker pool with optional disk cache, priority queue, and non-blocking
//! Linux `eventfd` completion signaling.

use crate::video;
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::ImageFormat;
use image::codecs::jpeg::JpegEncoder;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::fs::File;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const ATLAS_SIZE: u32 = 4096;
pub const TILE_SIZE: u32 = 160;
pub const TILE_PAD: u32 = 4;
/// Stride per tile cell: 4px margin on each side of the 160px tile = 168px.
/// 24 * 168 = 4032 <= 4096, giving 24x24 = 576 slots with 8px inter-tile gutters.
pub const TILE_STRIDE: u32 = TILE_SIZE + TILE_PAD * 2;
pub const GRID_DIM: u32 = 24;
pub const MAX_SLOTS: usize = (GRID_DIM * GRID_DIM) as usize;

const WORKER_THREADS: usize = 2;
const MAX_PENDING_JOBS: usize = 192;
const MAX_FAILED_KEYS: usize = 4096;
const MAX_IMAGE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_IMAGE_DIM: u32 = 16384;
const MAX_IMAGE_PIXELS: u64 = 64_000_000;
const MAX_IMAGE_ALLOC_BYTES: u64 = 128 * 1024 * 1024;
const MAX_CACHE_JPEG_BYTES: u64 = 512 * 1024;
const MAX_TILE_JPEG_ALLOC_BYTES: u64 = 2 * 1024 * 1024;
const DISK_CACHE_MIN_SOURCE_BYTES: u64 = 64 * 1024;

const _: () = assert!(TILE_STRIDE == 168);
const _: () = assert!(GRID_DIM * TILE_STRIDE <= ATLAS_SIZE);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileInfo {
    pub uv: [f32; 4],
    pub width: u32,
    pub height: u32,
}

struct Job {
    key: String,
    path: PathBuf,
}

struct DecodedTile {
    key: String,
    tile: Option<(u32, u32, Vec<u8>)>,
}

#[derive(Default)]
struct DecodeResults {
    ready: VecDeque<DecodedTile>,
    dropped: Vec<String>,
}

struct WorkerQueue {
    jobs: VecDeque<Job>,
    shutdown: bool,
}

impl WorkerQueue {
    fn enqueue(
        &mut self,
        in_flight: &mut HashSet<String>,
        key: String,
        path: PathBuf,
        high_priority: bool,
    ) -> bool {
        if !high_priority && self.jobs.len() >= MAX_PENDING_JOBS {
            return false;
        }
        while self.jobs.len() >= MAX_PENDING_JOBS {
            if let Some(dropped) = self.jobs.pop_back() {
                in_flight.remove(&dropped.key);
            }
        }
        in_flight.insert(key.clone());
        let job = Job { key, path };
        if high_priority {
            self.jobs.push_front(job);
        } else {
            self.jobs.push_back(job);
        }
        true
    }

    fn promote(&mut self, key: &str) {
        if let Some(pos) = self.jobs.iter().position(|j| j.key == key)
            && pos > 0
            && let Some(job) = self.jobs.remove(pos)
        {
            self.jobs.push_front(job);
        }
    }
}

#[derive(Clone, Default)]
struct AtlasSlot {
    key: Option<String>,
    last_used_frame: u64,
    width: u32,
    height: u32,
    uv: [f32; 4],
}

pub struct ThumbAtlas {
    slots: Vec<AtlasSlot>,
    key_to_slot: HashMap<String, usize>,
    in_flight: HashSet<String>,
    failed: HashSet<String>,
    last_frame: u64,

    queue: Arc<(Mutex<WorkerQueue>, Condvar)>,
    results: Arc<Mutex<DecodeResults>>,
    event_fd: RawFd,
    workers: Vec<JoinHandle<()>>,
}

impl ThumbAtlas {
    pub fn new(thread_prefix: &str, on_idle_trim: Option<fn()>) -> io::Result<Self> {
        Self::with_cache_dir(thread_prefix, None, on_idle_trim)
    }

    pub fn with_cache_dir(
        thread_prefix: &str,
        cache_dir: Option<PathBuf>,
        on_idle_trim: Option<fn()>,
    ) -> io::Result<Self> {
        let event_fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if event_fd < 0 {
            return Err(io::Error::last_os_error());
        }

        let cache_dir = cache_dir.map(Arc::new);
        let queue = Arc::new((
            Mutex::new(WorkerQueue {
                jobs: VecDeque::with_capacity(MAX_PENDING_JOBS),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let results = Arc::new(Mutex::new(DecodeResults::default()));
        let mut workers = Vec::with_capacity(WORKER_THREADS);

        for idx in 0..WORKER_THREADS {
            let q = Arc::clone(&queue);
            let res = Arc::clone(&results);
            let cdir = cache_dir.as_ref().map(Arc::clone);
            let efd = event_fd;
            match thread::Builder::new()
                .name(format!("{thread_prefix}-{idx}"))
                .spawn(move || worker_loop(q, res, efd, cdir, on_idle_trim))
            {
                Ok(handle) => workers.push(handle),
                Err(e) => {
                    {
                        let (lock, cvar) = &*queue;
                        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                        guard.shutdown = true;
                        cvar.notify_all();
                    }
                    for w in workers {
                        let _ = w.join();
                    }
                    unsafe {
                        libc::close(event_fd);
                    }
                    return Err(e);
                }
            }
        }

        Ok(Self {
            slots: vec![AtlasSlot::default(); MAX_SLOTS],
            key_to_slot: HashMap::with_capacity(MAX_SLOTS),
            in_flight: HashSet::new(),
            failed: HashSet::new(),
            last_frame: 0,
            queue,
            results,
            event_fd,
            workers,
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

    /// Looks up cached tile metadata (UVs + decoded pixel size) for `key` and bumps its LRU timestamp.
    pub fn get_tile(&mut self, key: &str, frame: u64) -> Option<TileInfo> {
        self.last_frame = self.last_frame.max(frame);
        let &slot_idx = self.key_to_slot.get(key)?;
        let slot = &mut self.slots[slot_idx];
        slot.last_used_frame = frame;
        Some(TileInfo {
            uv: slot.uv,
            width: slot.width,
            height: slot.height,
        })
    }

    /// Looks up cached UV coordinates for `key` and bumps its LRU timestamp.
    pub fn get_uv(&mut self, key: &str, frame: u64) -> Option<[f32; 4]> {
        self.get_tile(key, frame).map(|t| t.uv)
    }

    /// True if `key` is not cached, not currently queued/decoding, and not marked failed.
    pub fn needs_decode(&self, key: &str) -> bool {
        !self.key_to_slot.contains_key(key)
            && !self.in_flight.contains(key)
            && !self.failed.contains(key)
    }

    /// Enqueues a normal-priority off-thread decode job for `key` at `path`.
    pub fn submit_path(&mut self, key: String, path: PathBuf) {
        self.submit_path_priority(key, path, false);
    }

    fn count_recently_used(&self, frame: u64) -> usize {
        self.slots
            .iter()
            .filter(|s| s.key.is_some() && s.last_used_frame.saturating_add(2) >= frame)
            .count()
    }

    pub fn is_frame_saturated(&self, frame: u64) -> bool {
        self.count_recently_used(frame) >= MAX_SLOTS
    }

    /// Enqueues an off-thread decode job for `key` at `path`.
    /// When `high_priority` is true, pushes to the front of the queue and evicts
    /// from the back if the queue is full.
    pub fn submit_path_priority(&mut self, key: String, path: PathBuf, high_priority: bool) {
        if self.key_to_slot.contains_key(&key) || self.failed.contains(&key) {
            return;
        }
        if self.in_flight.contains(&key) {
            if high_priority {
                let (lock, _) = &*self.queue;
                let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                guard.promote(&key);
            }
            return;
        }
        if self.is_frame_saturated(self.last_frame) {
            return;
        }

        let (lock, cvar) = &*self.queue;
        let enqueued = {
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.enqueue(&mut self.in_flight, key, path, high_priority)
        };
        if enqueued {
            cvar.notify_one();
        }
    }

    pub fn is_loading(&self, key: &str) -> bool {
        self.in_flight.contains(key)
    }

    pub fn is_failed(&self, key: &str) -> bool {
        self.failed.contains(key)
    }

    pub fn has_pending(&self) -> bool {
        !self.in_flight.is_empty()
    }

    pub fn invalidate(&mut self, key: &str) {
        self.failed.remove(key);
        if let Some(slot_idx) = self.key_to_slot.remove(key) {
            self.slots[slot_idx].key = None;
        }
    }

    /// Drains decoded tiles, allocates/evicts LRU atlas slots, and returns
    /// `(x, y, w, h, rgba)` tiles ready for `VkRenderer::queue_tile_upload`.
    pub fn poll_decoded(&mut self, frame: u64) -> Vec<(u32, u32, u32, u32, Vec<u8>)> {
        self.last_frame = self.last_frame.max(frame);
        let (finished, dropped): (Vec<DecodedTile>, Vec<String>) = {
            let mut guard = self.results.lock().unwrap_or_else(|p| p.into_inner());
            (
                guard.ready.drain(..).collect(),
                std::mem::take(&mut guard.dropped),
            )
        };
        for key in dropped {
            self.in_flight.remove(&key);
        }
        let mut uploads = Vec::with_capacity(finished.len());
        for item in finished {
            self.in_flight.remove(&item.key);
            let Some((w, h, rgba)) = item.tile else {
                if self.failed.len() >= MAX_FAILED_KEYS {
                    self.failed.clear();
                }
                self.failed.insert(item.key);
                continue;
            };
            if let Some((x, y)) = self.insert_slot(item.key, frame, w, h) {
                uploads.push((x, y, w, h, rgba));
            }
        }
        uploads
    }

    fn insert_slot(
        &mut self,
        key: String,
        frame: u64,
        width: u32,
        height: u32,
    ) -> Option<(u32, u32)> {
        self.last_frame = self.last_frame.max(frame);
        let slot_idx = if let Some(&existing) = self.key_to_slot.get(&key) {
            existing
        } else if let Some(free) = self.slots.iter().position(|s| s.key.is_none()) {
            free
        } else {
            let (min_idx, min_slot) = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_frame)?;
            if min_slot.last_used_frame.saturating_add(2) >= frame {
                return None;
            }
            min_idx
        };

        if let Some(prev) = self.slots[slot_idx].key.take()
            && prev != key
        {
            self.key_to_slot.remove(&prev);
        }

        let (x, y) = slot_origin(slot_idx);
        let uv = slot_uv_sized(x, y, width, height);
        self.slots[slot_idx] = AtlasSlot {
            key: Some(key.clone()),
            last_used_frame: frame,
            width,
            height,
            uv,
        };
        self.key_to_slot.insert(key, slot_idx);
        Some((x, y))
    }
}

impl Drop for ThumbAtlas {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.queue;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        unsafe {
            libc::close(self.event_fd);
        }
    }
}

#[inline]
pub const fn slot_origin(slot_idx: usize) -> (u32, u32) {
    let idx = slot_idx as u32;
    let col = idx % GRID_DIM;
    let row = idx / GRID_DIM;
    (col * TILE_STRIDE + TILE_PAD, row * TILE_STRIDE + TILE_PAD)
}

#[inline]
pub fn slot_uv_sized(x: u32, y: u32, w: u32, h: u32) -> [f32; 4] {
    let inv = 1.0 / ATLAS_SIZE as f32;
    let u0 = (x as f32 + 0.5) * inv;
    let v0 = (y as f32 + 0.5) * inv;
    let u1 = ((x + w) as f32 - 0.5).max(x as f32 + 0.5) * inv;
    let v1 = ((y + h) as f32 - 0.5).max(y as f32 + 0.5) * inv;
    [u0, v0, u1, v1]
}

#[inline]
pub fn slot_uv(x: u32, y: u32) -> [f32; 4] {
    slot_uv_sized(x, y, TILE_SIZE, TILE_SIZE)
}

fn worker_loop(
    queue: Arc<(Mutex<WorkerQueue>, Condvar)>,
    results: Arc<Mutex<DecodeResults>>,
    event_fd: RawFd,
    cache_dir: Option<Arc<PathBuf>>,
    on_idle_trim: Option<fn()>,
) {
    let (lock, cvar) = &*queue;
    let mut resizer = Resizer::new();
    let mut did_work = false;
    loop {
        let job = {
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            while guard.jobs.is_empty() && !guard.shutdown {
                if did_work {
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
            guard.jobs.pop_front()
        };

        let Some(job) = job else {
            continue;
        };

        let tile = decode_tile(
            &job.key,
            &job.path,
            cache_dir.as_deref().map(PathBuf::as_path),
            &mut resizer,
        );
        did_work = true;
        {
            let mut res = results.lock().unwrap_or_else(|p| p.into_inner());
            push_decoded_result(&mut res, DecodedTile { key: job.key, tile });
        }
        let one: u64 = 1;
        unsafe {
            libc::write(
                event_fd,
                (&one as *const u64).cast::<c_void>(),
                std::mem::size_of::<u64>(),
            );
        }
    }
}

fn cache_path_for(cache_dir: &Path, key: &str) -> PathBuf {
    let mut h: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    for &b in key.as_bytes() {
        h ^= b as u128;
        h = h.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }
    cache_dir.join(format!("{h:032x}.jpg"))
}

fn save_jpeg_bytes_atomic(cache_path: &Path, jpeg_bytes: &[u8]) {
    if let Some(parent) = cache_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{}.{}.{}.tmp",
        cache_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("thumb"),
        std::process::id(),
        seq,
    );
    let tmp_path = cache_path.with_file_name(tmp_name);
    if std::fs::write(&tmp_path, jpeg_bytes).is_ok() {
        if std::fs::rename(&tmp_path, cache_path).is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
    } else {
        let _ = std::fs::remove_file(&tmp_path);
    }
}

fn is_image_ext(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "gif"
    )
}

fn push_decoded_result(results: &mut DecodeResults, item: DecodedTile) {
    while results.ready.len() >= MAX_SLOTS {
        if let Some(evicted) = results.ready.pop_front() {
            results.dropped.push(evicted.key);
        }
    }
    results.ready.push_back(item);
}

fn image_decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC_BYTES);
    limits
}

fn read_bounded_file(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
    let pre_meta = std::fs::metadata(path).ok()?;
    if !pre_meta.is_file() || pre_meta.len() == 0 || pre_meta.len() > max_bytes {
        return None;
    }
    let file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > max_bytes {
        return None;
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(max_bytes as usize));
    file.take(max_bytes + 1).read_to_end(&mut buf).ok()?;
    if buf.is_empty() || buf.len() as u64 > max_bytes {
        return None;
    }
    Some(buf)
}

fn decode_tile_jpeg(bytes: &[u8]) -> Option<image::DynamicImage> {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(TILE_SIZE);
    limits.max_image_height = Some(TILE_SIZE);
    limits.max_alloc = Some(MAX_TILE_JPEG_ALLOC_BYTES);
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), ImageFormat::Jpeg);
    reader.limits(limits);
    reader.decode().ok()
}

fn decode_image_bounded(path: &Path) -> Option<image::DynamicImage> {
    let mut file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_IMAGE_BYTES {
        return None;
    }

    let ext_format = ImageFormat::from_path(path).ok();
    let probe_file = file.try_clone().ok()?;
    let mut probe = image::ImageReader::new(BufReader::new(probe_file));
    if let Some(fmt) = ext_format {
        probe.set_format(fmt);
    }
    let mut probe = probe.with_guessed_format().ok()?;
    probe.limits(image_decode_limits());
    let (w, h) = probe.into_dimensions().ok()?;
    if w == 0
        || h == 0
        || w > MAX_IMAGE_DIM
        || h > MAX_IMAGE_DIM
        || u64::from(w) * u64::from(h) > MAX_IMAGE_PIXELS
    {
        return None;
    }

    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = image::ImageReader::new(BufReader::new(file));
    if let Some(fmt) = ext_format {
        reader.set_format(fmt);
    }
    let mut reader = reader.with_guessed_format().ok()?;
    reader.limits(image_decode_limits());
    reader.decode().ok()
}

fn rgba_from_dynamic(img: image::DynamicImage) -> Option<(u32, u32, Vec<u8>)> {
    let rgba = img.into_rgba8();
    let (w, h) = (rgba.width(), rgba.height());
    if (1..=TILE_SIZE).contains(&w) && (1..=TILE_SIZE).contains(&h) {
        Some((w, h, rgba.into_raw()))
    } else {
        None
    }
}

fn resize_rgba_simd(
    resizer: &mut Resizer,
    img: image::DynamicImage,
    max_dim: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    if max_dim == 0 {
        return None;
    }
    let rgba = img.into_rgba8();
    let (src_w, src_h) = (rgba.width(), rgba.height());
    if src_w == 0 || src_h == 0 {
        return None;
    }

    let (dst_w, dst_h) = if src_w <= max_dim && src_h <= max_dim {
        (src_w, src_h)
    } else {
        let scale = (max_dim as f64 / src_w as f64).min(max_dim as f64 / src_h as f64);
        let w = ((src_w as f64 * scale).round() as u32).clamp(1, max_dim);
        let h = ((src_h as f64 * scale).round() as u32).clamp(1, max_dim);
        (w, h)
    };

    if src_w == dst_w && src_h == dst_h {
        return Some((src_w, src_h, rgba.into_raw()));
    }

    let src_image = Image::from_vec_u8(src_w, src_h, rgba.into_raw(), PixelType::U8x4).ok()?;
    let mut dst_image = Image::new(dst_w, dst_h, PixelType::U8x4);
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    resizer
        .resize(&src_image, &mut dst_image, Some(&options))
        .ok()?;
    Some((dst_w, dst_h, dst_image.into_vec()))
}

fn decode_tile(
    key: &str,
    path: &Path,
    cache_dir: Option<&Path>,
    resizer: &mut Resizer,
) -> Option<(u32, u32, Vec<u8>)> {
    let cache_path = cache_dir.map(|dir| cache_path_for(dir, key));

    // 1. Fast disk-cache hit (already <= 160x160 JPEG).
    if let Some(ref cpath) = cache_path
        && let Some(bytes) = read_bounded_file(cpath, MAX_CACHE_JPEG_BYTES)
        && let Some(img) = decode_tile_jpeg(&bytes)
        && let Some(tile) = rgba_from_dynamic(img)
    {
        return Some(tile);
    }

    // Guard against non-regular files (FIFOs, sockets, devices, directories)
    // before opening or passing to ffmpeg/ImageReader.
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let file_len = meta.len();
    if file_len == 0 {
        return None;
    }

    // 2. Video poster-frame extraction via the dedicated video seam (no 128 MiB cap).
    if video::is_video_path(path) {
        let jpeg_bytes = video::extract_poster_jpeg(path, TILE_SIZE)?;
        let img = decode_tile_jpeg(&jpeg_bytes)?;
        if let Some(ref cpath) = cache_path {
            save_jpeg_bytes_atomic(cpath, &jpeg_bytes);
        }
        return resize_rgba_simd(resizer, img, TILE_SIZE);
    }

    // 3. Image decode (known image extensions or extensionless magic-byte blobs).
    let ext = path.extension().and_then(|e| e.to_str());
    if let Some(ext_str) = ext
        && !is_image_ext(ext_str)
    {
        return None;
    }

    if file_len > MAX_IMAGE_BYTES {
        return None;
    }

    let img = decode_image_bounded(path)?;
    let (w, h, rgba) = resize_rgba_simd(resizer, img, TILE_SIZE)?;

    if let Some(ref cpath) = cache_path
        && file_len > DISK_CACHE_MIN_SOURCE_BYTES
    {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for px in rgba.as_chunks::<4>().0 {
            rgb.extend_from_slice(&px[..3]);
        }
        let mut buf = Vec::with_capacity(8192);
        if JpegEncoder::new_with_quality(&mut buf, 82)
            .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
            .is_ok()
        {
            save_jpeg_bytes_atomic(cpath, &buf);
        }
    }

    Some((w, h, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};
    use std::time::{Duration, Instant};

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "vellum-atlas-test-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn slot_uv_math_in_bounds() {
        for idx in 0..MAX_SLOTS {
            let (x, y) = slot_origin(idx);
            assert!(x + TILE_SIZE + TILE_PAD <= ATLAS_SIZE);
            assert!(y + TILE_SIZE + TILE_PAD <= ATLAS_SIZE);
            let uv = slot_uv(x, y);
            assert!(uv[0] < uv[2] && uv[1] < uv[3]);
            let uv1 = slot_uv_sized(x, y, 1, 1);
            assert_eq!(uv1[0], uv1[2]);
            assert_eq!(uv1[1], uv1[3]);
        }
    }

    #[test]
    fn aspect_ratio_preserved_for_nonsquare_png() {
        let dir = unique_tmp_dir("aspect");
        let png_path = dir.join("wide.png");
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_fn(200, 100, |x, y| Rgba([x as u8, y as u8, 180, 255]));
        img.save(&png_path).unwrap();

        let mut resizer = Resizer::new();
        let (w, h, rgba) =
            decode_tile("wide-key", &png_path, None, &mut resizer).expect("decode wide png");
        assert_eq!((w, h), (160, 80));
        assert_eq!(rgba.len(), (w * h * 4) as usize);

        // Also verify end-to-end through ThumbAtlas + get_tile.
        let mut atlas = ThumbAtlas::new("test-aspect", None).unwrap();
        atlas.submit_path_priority("wide-key".to_owned(), png_path, true);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut uploaded = Vec::new();
        while uploaded.is_empty() && Instant::now() < deadline {
            uploaded = atlas.poll_decoded(1);
            if uploaded.is_empty() {
                thread::sleep(Duration::from_millis(5));
            }
        }
        assert_eq!(uploaded.len(), 1);
        assert_eq!((uploaded[0].2, uploaded[0].3), (160, 80));
        let info = atlas.get_tile("wide-key", 2).expect("tile cached");
        assert_eq!((info.width, info.height), (160, 80));
        assert_eq!(atlas.get_uv("wide-key", 3), Some(info.uv));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_thumbnail_cache_hits_on_second_decode() {
        let dir = unique_tmp_dir("cache");
        let cache_dir = dir.join("cache");
        let png_path = dir.join("big_noisy.png");

        // Create a non-trivial noisy PNG > 64 KiB so the disk cache is populated.
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_fn(320, 240, |x, y| {
            let v = ((x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663)) >> 8) as u8;
            Rgba([v, v.wrapping_mul(3), v.wrapping_add(97), 255])
        });
        img.save(&png_path).unwrap();
        assert!(
            std::fs::metadata(&png_path).unwrap().len() > DISK_CACHE_MIN_SOURCE_BYTES,
            "test fixture must exceed 64 KiB cache threshold"
        );

        let key = "cache-hit-key";
        let mut resizer = Resizer::new();
        let (w1, h1, _) = decode_tile(key, &png_path, Some(&cache_dir), &mut resizer)
            .expect("first decode populates cache");
        assert_eq!((w1, h1), (160, 120));

        let cached_file = cache_path_for(&cache_dir, key);
        assert!(cached_file.is_file(), "cache JPEG should be written");

        // Remove the original source file; second decode must succeed from disk cache alone!
        std::fs::remove_file(&png_path).unwrap();
        let (w2, h2, rgba2) = decode_tile(key, &png_path, Some(&cache_dir), &mut resizer)
            .expect("second decode hits disk cache");
        assert_eq!((w2, h2), (160, 120));
        assert_eq!(rgba2.len(), (160 * 120 * 4) as usize);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn priority_queue_jumps_ahead_and_evicts_correctly() {
        let mut q = WorkerQueue {
            jobs: VecDeque::new(),
            shutdown: false,
        };
        let mut in_flight = HashSet::new();

        q.enqueue(&mut in_flight, "low-1".into(), PathBuf::from("a.png"), false);
        q.enqueue(&mut in_flight, "low-2".into(), PathBuf::from("b.png"), false);
        q.enqueue(&mut in_flight, "hi-1".into(), PathBuf::from("c.png"), true);
        q.enqueue(&mut in_flight, "hi-2".into(), PathBuf::from("d.png"), true);

        let order: Vec<String> = q.jobs.iter().map(|j| j.key.clone()).collect();
        assert_eq!(order, vec!["hi-2", "hi-1", "low-1", "low-2"]);

        // Fill to capacity and verify high_priority evicts from back, while normal skips when full.
        q.jobs.clear();
        in_flight.clear();
        for i in 0..MAX_PENDING_JOBS {
            assert!(q.enqueue(
                &mut in_flight,
                format!("k-{i}"),
                PathBuf::from("x.png"),
                false,
            ));
        }
        assert!(q.enqueue(&mut in_flight, "urgent".into(), PathBuf::from("u.png"), true));
        assert_eq!(q.jobs.len(), MAX_PENDING_JOBS);
        assert_eq!(q.jobs.front().unwrap().key, "urgent");
        assert!(!in_flight.contains(&format!("k-{}", MAX_PENDING_JOBS - 1)));

        assert!(!q.enqueue(&mut in_flight, "bg".into(), PathBuf::from("bg.png"), false));
        assert_eq!(q.jobs.len(), MAX_PENDING_JOBS);
        assert_eq!(q.jobs.front().unwrap().key, "urgent");
        assert!(in_flight.contains("urgent"));
        assert!(!in_flight.contains("bg"));
    }

    #[test]
    fn low_priority_queue_full_does_not_evict_front_jobs() {
        let mut q = WorkerQueue {
            jobs: VecDeque::new(),
            shutdown: false,
        };
        let mut in_flight = HashSet::new();

        for i in 0..(MAX_PENDING_JOBS + 20) {
            let added = q.enqueue(
                &mut in_flight,
                format!("job-{i}"),
                PathBuf::from("x.png"),
                false,
            );
            assert_eq!(added, i < MAX_PENDING_JOBS);
        }

        assert_eq!(q.jobs.len(), MAX_PENDING_JOBS);
        assert_eq!(in_flight.len(), MAX_PENDING_JOBS);
        for (i, job) in q.jobs.iter().enumerate() {
            let key = format!("job-{i}");
            assert_eq!(job.key, key);
            assert!(in_flight.contains(&key));
        }
        for i in MAX_PENDING_JOBS..(MAX_PENDING_JOBS + 20) {
            assert!(!in_flight.contains(&format!("job-{i}")));
        }

        // High-priority job still preempts by entering at the front and evicting from the back.
        assert!(q.enqueue(
            &mut in_flight,
            "urgent-preview".into(),
            PathBuf::from("u.png"),
            true,
        ));
        assert_eq!(q.jobs.len(), MAX_PENDING_JOBS);
        assert_eq!(q.jobs.front().unwrap().key, "urgent-preview");
        assert!(in_flight.contains("urgent-preview"));
        assert!(!in_flight.contains(&format!("job-{}", MAX_PENDING_JOBS - 1)));
    }

    #[test]
    fn insert_slot_refuses_to_evict_currently_visible_frame_slots() {
        let mut atlas = ThumbAtlas::new("test-thrash-guard", None).unwrap();
        for i in 0..MAX_SLOTS {
            assert!(
                atlas
                    .insert_slot(format!("vis-{i}"), 100, 16, 16)
                    .is_some()
            );
        }
        assert_eq!(atlas.key_to_slot.len(), MAX_SLOTS);
        assert_eq!(atlas.count_recently_used(100), MAX_SLOTS);

        // Overflow insertion in the same frame (or within 2 frames) must NOT evict visible slots.
        assert!(atlas.insert_slot("overflow-100".into(), 100, 16, 16).is_none());
        assert!(atlas.insert_slot("overflow-102".into(), 102, 16, 16).is_none());
        assert!(!atlas.key_to_slot.contains_key("overflow-100"));
        assert!(!atlas.key_to_slot.contains_key("overflow-102"));
        for i in 0..MAX_SLOTS {
            assert!(atlas.key_to_slot.contains_key(&format!("vis-{i}")));
        }

        // Both low- and high-priority submits are skipped while all slots are recently used.
        assert!(atlas.is_frame_saturated(100));
        assert!(atlas.is_frame_saturated(102));
        assert!(!atlas.is_frame_saturated(103));
        atlas.submit_path_priority("skip-low".into(), PathBuf::from("x.png"), false);
        atlas.submit_path_priority("skip-high".into(), PathBuf::from("x.png"), true);
        assert!(!atlas.is_loading("skip-low"));
        assert!(!atlas.is_loading("skip-high"));

        // Once >2 frames have passed without touching the old slots, normal LRU eviction resumes.
        assert!(atlas.insert_slot("fresh-105".into(), 105, 16, 16).is_some());
        assert!(atlas.key_to_slot.contains_key("fresh-105"));
        assert_eq!(atlas.key_to_slot.len(), MAX_SLOTS);
    }

    #[test]
    fn resize_rgba_simd_preserves_aspect_ratio_and_pixels() {
        let mut resizer = Resizer::new();

        // Landscape 400x200 -> 160x80 with non-zero RGBA output.
        let wide: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_fn(400, 200, |x, y| {
                Rgba([((x % 200) + 40) as u8, ((y % 180) + 50) as u8, 190, 255])
            });
        let (w, h, rgba) =
            resize_rgba_simd(&mut resizer, image::DynamicImage::ImageRgba8(wide), TILE_SIZE)
                .expect("simd resize wide");
        assert_eq!((w, h), (160, 80));
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        assert!(rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
        assert!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 0 && px[1] > 0 && px[2] > 0)
        );

        // Portrait 200x400 -> 80x160 reusing the same resizer.
        let tall: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_fn(200, 400, |_, _| Rgba([120, 80, 210, 255]));
        let (tw, th, trgba) =
            resize_rgba_simd(&mut resizer, image::DynamicImage::ImageRgba8(tall), TILE_SIZE)
                .expect("simd resize tall");
        assert_eq!((tw, th), (80, 160));
        assert_eq!(trgba.len(), (tw * th * 4) as usize);
        assert!(
            trgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[0] >= 118 && px[1] >= 78 && px[2] >= 208 && px[3] == 255)
        );

        // Already <= max_dim returns unchanged dimensions and exact pixels.
        let small: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_fn(64, 32, |_, _| Rgba([12, 34, 56, 255]));
        let expected = small.as_raw().clone();
        let (sw, sh, srgba) = resize_rgba_simd(
            &mut resizer,
            image::DynamicImage::ImageRgba8(small),
            TILE_SIZE,
        )
        .expect("simd passthrough small");
        assert_eq!((sw, sh), (64, 32));
        assert_eq!(srgba, expected);
    }

    #[test]
    fn worker_queue_promote_moves_queued_job_to_front() {
        let mut q = WorkerQueue {
            jobs: VecDeque::new(),
            shutdown: false,
        };
        let mut in_flight = HashSet::new();

        q.enqueue(&mut in_flight, "low-1".into(), PathBuf::from("a.png"), false);
        q.enqueue(&mut in_flight, "low-2".into(), PathBuf::from("b.png"), false);
        q.enqueue(&mut in_flight, "low-3".into(), PathBuf::from("c.png"), false);

        q.promote("low-3");
        let order: Vec<&str> = q.jobs.iter().map(|j| j.key.as_str()).collect();
        assert_eq!(order, vec!["low-3", "low-1", "low-2"]);

        // Promoting an already-front or absent key is a safe no-op.
        q.promote("low-3");
        q.promote("missing");
        let order: Vec<&str> = q.jobs.iter().map(|j| j.key.as_str()).collect();
        assert_eq!(order, vec!["low-3", "low-1", "low-2"]);
    }

    #[test]
    fn decode_tile_rejects_empty_files_and_directories() {
        let dir = unique_tmp_dir("invalid-inputs");
        let empty_png = dir.join("empty.png");
        let empty_mp4 = dir.join("empty.mp4");
        let dir_png = dir.join("dir.png");
        let dir_mp4 = dir.join("dir.mp4");

        std::fs::write(&empty_png, b"").unwrap();
        std::fs::write(&empty_mp4, b"").unwrap();
        std::fs::create_dir(&dir_png).unwrap();
        std::fs::create_dir(&dir_mp4).unwrap();

        let mut resizer = Resizer::new();
        assert!(decode_tile("empty-png", &empty_png, None, &mut resizer).is_none());
        assert!(decode_tile("empty-mp4", &empty_mp4, None, &mut resizer).is_none());
        assert!(decode_tile("dir-png", &dir_png, None, &mut resizer).is_none());
        assert!(decode_tile("dir-mp4", &dir_mp4, None, &mut resizer).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn synthetic_png_ihdr(width: u32, height: u32) -> Vec<u8> {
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
        let mut out = Vec::from([0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        out.extend_from_slice(&13u32.to_be_bytes());
        let mut chunk = Vec::with_capacity(17);
        chunk.extend_from_slice(b"IHDR");
        chunk.extend_from_slice(&width.to_be_bytes());
        chunk.extend_from_slice(&height.to_be_bytes());
        chunk.extend_from_slice(&[8, 0, 0, 0, 0]); // 8-bit grayscale L8
        out.extend_from_slice(&chunk);
        out.extend_from_slice(&crc32(&chunk).to_be_bytes());
        out
    }

    #[test]
    fn failed_set_and_results_queue_are_capped() {
        let mut atlas = ThumbAtlas::new("test-caps", None).unwrap();
        {
            let mut guard = atlas.results.lock().unwrap();
            for i in 0..(MAX_SLOTS + 25) {
                push_decoded_result(
                    &mut guard,
                    DecodedTile {
                        key: format!("res-{i}"),
                        tile: None,
                    },
                );
            }
            assert_eq!(guard.ready.len(), MAX_SLOTS);
            assert_eq!(guard.ready.front().unwrap().key, "res-25");
            assert_eq!(
                guard.ready.back().unwrap().key,
                format!("res-{}", MAX_SLOTS + 24)
            );
            assert_eq!(guard.dropped.len(), 25);
            guard.ready.clear();
            guard.dropped.clear();
        }

        // Feed MAX_FAILED_KEYS + 10 failures across batches and confirm failed clears at cap.
        let total = MAX_FAILED_KEYS + 10;
        let mut fed = 0;
        while fed < total {
            let batch = (total - fed).min(MAX_SLOTS);
            {
                let mut guard = atlas.results.lock().unwrap();
                for j in 0..batch {
                    guard.ready.push_back(DecodedTile {
                        key: format!("fail-{}", fed + j),
                        tile: None,
                    });
                }
            }
            let uploads = atlas.poll_decoded(1);
            assert!(uploads.is_empty());
            assert!(atlas.failed.len() <= MAX_FAILED_KEYS);
            fed += batch;
        }
        assert_eq!(atlas.failed.len(), 10);
        assert!(atlas.is_failed(&format!("fail-{}", total - 1)));
    }

    #[test]
    fn image_limits_reject_oversized_and_corrupt_buffers_without_panicking() {
        // Corrupt JPEG bytes are safely rejected.
        assert!(decode_tile_jpeg(b"").is_none());
        assert!(decode_tile_jpeg(b"\xFF\xD8\xFF\xE0not-a-valid-jpeg").is_none());

        // Oversized valid JPEG (> TILE_SIZE) is rejected by tile JPEG limits.
        let mut oversized_jpg = Vec::new();
        let big_rgb = vec![128u8; (TILE_SIZE as usize + 16) * (TILE_SIZE as usize + 16) * 3];
        JpegEncoder::new_with_quality(&mut oversized_jpg, 75)
            .encode(
                &big_rgb,
                TILE_SIZE + 16,
                TILE_SIZE + 16,
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();
        assert!(decode_tile_jpeg(&oversized_jpg).is_none());

        // Crafted PNG headers exceeding max_image_width or 64 MP cap are rejected cleanly.
        let dir = unique_tmp_dir("limits");
        let wide_png = dir.join("bomb_wide.png");
        let mega_png = dir.join("bomb_100mp.png");
        let corrupt_png = dir.join("corrupt.png");
        std::fs::write(&wide_png, synthetic_png_ihdr(MAX_IMAGE_DIM + 1, 64)).unwrap();
        std::fs::write(&mega_png, synthetic_png_ihdr(10_000, 10_000)).unwrap();
        std::fs::write(&corrupt_png, b"\x89PNG\r\n\x1a\ncorrupt-payload").unwrap();

        let mut resizer = Resizer::new();
        assert!(decode_tile("wide-bomb", &wide_png, None, &mut resizer).is_none());
        assert!(decode_tile("mega-bomb", &mega_png, None, &mut resizer).is_none());
        assert!(decode_tile("corrupt", &corrupt_png, None, &mut resizer).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn result_overflow_cleans_in_flight_without_marking_failed() {
        let mut atlas = ThumbAtlas::new("test-overflow", None).unwrap();
        {
            let mut guard = atlas.results.lock().unwrap();
            for i in 0..(MAX_SLOTS + 3) {
                let key = format!("ov-{i}");
                atlas.in_flight.insert(key.clone());
                push_decoded_result(
                    &mut guard,
                    DecodedTile {
                        key,
                        tile: Some((1, 1, vec![255, 0, 0, 255])),
                    },
                );
            }
        }
        let uploads = atlas.poll_decoded(1);
        assert_eq!(uploads.len(), MAX_SLOTS);
        assert!(!atlas.has_pending());
        for i in 0..3 {
            let evicted = format!("ov-{i}");
            assert!(!atlas.is_loading(&evicted));
            assert!(!atlas.is_failed(&evicted));
            assert!(atlas.needs_decode(&evicted));
        }
    }
}
