//! Zero-bloat bundled-first text rasterizer (`swash`) + 1024x1024 R8 glyph atlas
//! with lazy `mmap` system font fallback via `fc-match` and generic SDF vector icon packing.

use crate::icon::{IconBuilder, rasterize_prims};
use crate::prim::DrawList;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
#[cfg(not(target_os = "macos"))]
use std::process::Command;
use std::sync::Arc;
use swash::scale::image::{Content, Image};
use swash::scale::{Render, ScaleContext, Source, StrikeWith};
use swash::zeno::{Angle, Format, Transform};
use swash::{FontRef, GlyphId};

pub const ATLAS_DIM: u32 = 1024;
const BUNDLED_COUNT: u16 = FONT_BYTES.len() as u16;
const MAX_FONT_FILE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_GLYPH_DIM: u32 = 128;
const MAX_CHAR_FONT_CACHE: usize = 8192;
const MAX_MISSING_CHARS: usize = 8192;
const MAX_FALLBACK_FONTS: usize = 24;
const MAX_GLYPH_CACHE: usize = 16384;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FontFace {
    UiRegular = 0,
    UiSemiBold = 1,
    Display = 2,
    Mono = 3,
    MonoBold = 4,
    MonoBoldItalic = 5,
    MonoItalic = 6,
}

const FONT_BYTES: [&[u8]; 6] = [
    include_bytes!("../assets/fonts/PlusJakartaSans-400.ttf"),
    include_bytes!("../assets/fonts/PlusJakartaSans-600.ttf"),
    include_bytes!("../assets/fonts/Fraunces-500.ttf"),
    include_bytes!("../assets/fonts/JetBrainsMono-400.ttf"),
    include_bytes!("../assets/fonts/JetBrainsMono-Bold.ttf"),
    include_bytes!("../assets/fonts/JetBrainsMono-BoldItalic.ttf"),
];

struct MappedFile {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    fn open(path: &Path) -> Option<Self> {
        let file = File::open(path).ok()?;
        let len_u64 = file.metadata().ok()?.len();
        if len_u64 == 0 || len_u64 > MAX_FONT_FILE_BYTES {
            return None;
        }
        let len = usize::try_from(len_u64).ok()?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return None;
        }
        Some(Self {
            ptr: ptr.cast::<u8>(),
            len,
        })
    }

    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

struct FallbackFont {
    file: Arc<MappedFile>,
    index: u32,
    mono: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GlyphKey {
    font_id: u16,
    glyph_id: GlyphId,
    size_q: u16,
    oblique: bool,
}

#[derive(Clone, Copy)]
struct CachedGlyph {
    uv: [f32; 4],
    w: f32,
    h: f32,
    left: f32,
    top: f32,
    advance: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct GlyphStamp {
    pub uv: [f32; 4],
    pub w: f32,
    pub h: f32,
    pub left: f32,
    pub top: f32,
    pub advance: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct IconGlyph {
    pub uv: [f32; 4],
    pub w: f32,
    pub h: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct AtlasUpload<'a> {
    pub clear: bool,
    pub y0: u32,
    pub y1: u32,
    pub bytes: &'a [u8],
}

pub struct TextEngine {
    ctx: ScaleContext,
    atlas: Vec<u8>,
    cursor_x: u32,
    cursor_y: u32,
    row_h: u32,
    cache: HashMap<GlyphKey, CachedGlyph>,
    icons: HashMap<(u32, u16), IconGlyph>,
    char_font_cache: HashMap<(FontFace, char), (u16, GlyphId)>,
    mapped_files: HashMap<PathBuf, Arc<MappedFile>>,
    fallback_keys: HashMap<(PathBuf, u32), u16>,
    fallbacks: Vec<FallbackFont>,
    missing_chars: HashSet<(char, bool)>,
    #[cfg(not(target_os = "macos"))]
    fc_match_path: Option<Option<PathBuf>>,
    dirty_y_min: u32,
    dirty_y_max: u32,
    atlas_needs_clear: bool,
    atlas_overflowed: bool,
    pub dirty: bool,
}

#[cfg(not(target_os = "macos"))]
fn find_fc_match() -> Option<PathBuf> {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("fc-match");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let fallback = PathBuf::from("/usr/bin/fc-match");
    fallback.is_file().then_some(fallback)
}

fn font_ref_from<'a>(fallbacks: &'a [FallbackFont], font_id: u16) -> Option<FontRef<'a>> {
    let idx = font_id as usize;
    if idx < FONT_BYTES.len() {
        FontRef::from_index(FONT_BYTES[idx], 0)
    } else {
        let fb = fallbacks.get(idx - FONT_BYTES.len())?;
        FontRef::from_index(fb.file.bytes(), fb.index as usize)
    }
}

fn extract_alpha_at(img: &Image, x: u32, y: u32) -> u8 {
    let w = img.placement.width;
    let idx = (y * w + x) as usize;
    match img.content {
        Content::Mask => img.data.get(idx).copied().unwrap_or(0),
        Content::Color => img.data.get(idx * 4 + 3).copied().unwrap_or(0),
        Content::SubpixelMask => {
            let base = idx * 4;
            if base + 2 < img.data.len() {
                ((img.data[base] as u16 + img.data[base + 1] as u16 + img.data[base + 2] as u16)
                    / 3) as u8
            } else {
                img.data.get(idx).copied().unwrap_or(0)
            }
        }
    }
}

fn prepare_glyph_alpha(img: &Image, size_f: f32) -> (u32, u32, f32, f32, Option<Vec<u8>>) {
    let src_w = img.placement.width;
    let src_h = img.placement.height;
    let is_bitmap = matches!(img.source, Source::Bitmap(_) | Source::ColorBitmap(_));
    let target = (size_f.ceil() as u32).clamp(1, MAX_GLYPH_DIM);
    let needs_downscale = src_w > MAX_GLYPH_DIM
        || src_h > MAX_GLYPH_DIM
        || (is_bitmap && (src_w > target || src_h > target));

    if !needs_downscale
        && img.content == Content::Mask
        && img.data.len() >= (src_w * src_h) as usize
    {
        return (
            src_w,
            src_h,
            img.placement.left as f32,
            img.placement.top as f32,
            None,
        );
    }

    if !needs_downscale {
        let mut buf = vec![0u8; (src_w * src_h) as usize];
        for y in 0..src_h {
            for x in 0..src_w {
                buf[(y * src_w + x) as usize] = extract_alpha_at(img, x, y);
            }
        }
        return (
            src_w,
            src_h,
            img.placement.left as f32,
            img.placement.top as f32,
            Some(buf),
        );
    }

    let max_dim = src_w.max(src_h).max(1);
    let scale = target as f32 / max_dim as f32;
    let dst_w = ((src_w as f32 * scale).round() as u32).clamp(1, MAX_GLYPH_DIM);
    let dst_h = ((src_h as f32 * scale).round() as u32).clamp(1, MAX_GLYPH_DIM);
    let mut buf = vec![0u8; (dst_w * dst_h) as usize];
    for dy in 0..dst_h {
        let sy0 = (dy * src_h / dst_h).min(src_h - 1);
        let sy1 = ((dy + 1) * src_h).div_ceil(dst_h).clamp(sy0 + 1, src_h);
        for dx in 0..dst_w {
            let sx0 = (dx * src_w / dst_w).min(src_w - 1);
            let sx1 = ((dx + 1) * src_w).div_ceil(dst_w).clamp(sx0 + 1, src_w);
            let mut sum = 0u32;
            let mut count = 0u32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    sum += extract_alpha_at(img, sx, sy) as u32;
                    count += 1;
                }
            }
            buf[(dy * dst_w + dx) as usize] = (sum / count.max(1)) as u8;
        }
    }
    let scale_x = dst_w as f32 / src_w as f32;
    let scale_y = dst_h as f32 / src_h as f32;
    (
        dst_w,
        dst_h,
        img.placement.left as f32 * scale_x,
        img.placement.top as f32 * scale_y,
        Some(buf),
    )
}

impl Default for TextEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TextEngine {
    pub fn new() -> Self {
        Self {
            ctx: ScaleContext::new(),
            atlas: vec![0u8; (ATLAS_DIM * ATLAS_DIM) as usize],
            cursor_x: 1,
            cursor_y: 1,
            row_h: 0,
            cache: HashMap::with_capacity(512),
            icons: HashMap::with_capacity(64),
            char_font_cache: HashMap::with_capacity(512),
            mapped_files: HashMap::new(),
            fallback_keys: HashMap::new(),
            fallbacks: Vec::new(),
            missing_chars: HashSet::new(),
            #[cfg(not(target_os = "macos"))]
            fc_match_path: None,
            dirty_y_min: u32::MAX,
            dirty_y_max: 0,
            atlas_needs_clear: true,
            atlas_overflowed: false,
            dirty: true,
        }
    }

    fn mark_dirty_rows(&mut self, y: u32, h: u32) {
        if h == 0 {
            return;
        }
        let y0 = y.min(ATLAS_DIM);
        let y1 = y.saturating_add(h).min(ATLAS_DIM);
        if y0 < y1 {
            self.dirty_y_min = self.dirty_y_min.min(y0);
            self.dirty_y_max = self.dirty_y_max.max(y1);
            self.dirty = true;
        }
    }

    pub fn peek_atlas_upload(&self, max_rows: u32) -> Option<AtlasUpload<'_>> {
        let has_rows = self.dirty_y_min < self.dirty_y_max && max_rows > 0;
        if !self.atlas_needs_clear && !has_rows {
            return None;
        }
        if has_rows {
            let y0 = self.dirty_y_min;
            let y1 = self
                .dirty_y_max
                .min(y0.saturating_add(max_rows))
                .min(ATLAS_DIM);
            let start = (y0 * ATLAS_DIM) as usize;
            let end = (y1 * ATLAS_DIM) as usize;
            Some(AtlasUpload {
                clear: self.atlas_needs_clear,
                y0,
                y1,
                bytes: &self.atlas[start..end],
            })
        } else {
            Some(AtlasUpload {
                clear: true,
                y0: 0,
                y1: 0,
                bytes: &[],
            })
        }
    }

    pub fn commit_atlas_upload(&mut self, uploaded_y1: u32, cleared: bool) {
        if cleared {
            self.atlas_needs_clear = false;
        }
        if self.dirty_y_min < self.dirty_y_max {
            if uploaded_y1 >= self.dirty_y_max {
                self.dirty_y_min = u32::MAX;
                self.dirty_y_max = 0;
            } else if uploaded_y1 > self.dirty_y_min {
                self.dirty_y_min = uploaded_y1;
            }
        }
        self.dirty = self.atlas_needs_clear || self.dirty_y_min < self.dirty_y_max;
    }

    pub fn has_pending_upload(&self) -> bool {
        self.atlas_needs_clear || self.dirty_y_min < self.dirty_y_max || self.atlas_overflowed
    }

    pub fn maybe_reset_atlas(&mut self) {
        if self.atlas_overflowed
            || self.cursor_y + 96 >= ATLAS_DIM
            || self.cache.len() >= MAX_GLYPH_CACHE
        {
            self.cache.clear();
            self.icons.clear();
            self.atlas.fill(0);
            self.cursor_x = 1;
            self.cursor_y = 1;
            self.row_h = 0;
            self.dirty_y_min = u32::MAX;
            self.dirty_y_max = 0;
            self.atlas_needs_clear = true;
            self.atlas_overflowed = false;
            self.dirty = true;
        }
    }

    fn cache_char_font(&mut self, face: FontFace, ch: char, res: (u16, GlyphId)) -> (u16, GlyphId) {
        if self.char_font_cache.len() >= MAX_CHAR_FONT_CACHE {
            self.char_font_cache.clear();
        }
        self.char_font_cache.insert((face, ch), res);
        res
    }

    #[cfg(not(target_os = "macos"))]
    fn fc_match_bin(&mut self) -> Option<&Path> {
        if self.fc_match_path.is_none() {
            self.fc_match_path = Some(find_fc_match());
        }
        self.fc_match_path.as_ref().and_then(|p| p.as_deref())
    }

    #[cfg(target_os = "macos")]
    fn load_system_fallback(&mut self, face: FontFace, ch: char) -> Option<(u16, GlyphId)> {
        if self.fallbacks.len() >= MAX_FALLBACK_FONTS {
            return None;
        }
        let is_mono = matches!(
            face,
            FontFace::Mono
                | FontFace::MonoBold
                | FontFace::MonoItalic
                | FontFace::MonoBoldItalic
        );
        const MAC_FALLBACKS: &[&str] = &[
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Apple Symbols.ttf",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/AppleSDGothicNeo.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
        ];
        for path_str in MAC_FALLBACKS {
            let path = PathBuf::from(path_str);
            let key = (path.clone(), 0u32);
            if let Some(&existing_id) = self.fallback_keys.get(&key) {
                let Some(font) = font_ref_from(&self.fallbacks, existing_id) else {
                    continue;
                };
                let gid = font.charmap().map(ch);
                if gid != 0 {
                    return Some((existing_id, gid));
                }
                continue;
            }
            let (file, already_mapped) = if let Some(existing) = self.mapped_files.get(&path) {
                (Arc::clone(existing), true)
            } else {
                let Some(mapped) = MappedFile::open(&path) else {
                    continue;
                };
                (Arc::new(mapped), false)
            };
            let Some(font) = FontRef::from_index(file.bytes(), 0) else {
                continue;
            };
            let gid = font.charmap().map(ch);
            if gid == 0 {
                continue;
            }
            let font_id = BUNDLED_COUNT.checked_add(u16::try_from(self.fallbacks.len()).ok()?)?;
            if !already_mapped {
                self.mapped_files.insert(path, Arc::clone(&file));
            }
            self.fallbacks.push(FallbackFont {
                file,
                index: 0,
                mono: is_mono,
            });
            self.fallback_keys.insert(key, font_id);
            return Some((font_id, gid));
        }
        None
    }

    #[cfg(not(target_os = "macos"))]
    fn load_system_fallback(&mut self, face: FontFace, ch: char) -> Option<(u16, GlyphId)> {
        if self.fallbacks.len() >= MAX_FALLBACK_FONTS {
            return None;
        }
        let is_mono = matches!(
            face,
            FontFace::Mono
                | FontFace::MonoBold
                | FontFace::MonoItalic
                | FontFace::MonoBoldItalic
        );
        let family = if is_mono { "monospace" } else { "sans-serif" };
        let pattern = format!("{family}:charset={:x}", ch as u32);
        let fc_match = self.fc_match_bin()?.to_path_buf();
        let output = Command::new(&fc_match)
            .args(["-f", "%{file}\t%{index}\n", &pattern])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let stdout = std::str::from_utf8(&output.stdout).ok()?;
        let line = stdout.lines().next()?.trim_end_matches(['\r', '\n']);
        let (path_str, idx_str) = line.split_once('\t')?;
        if path_str.is_empty() {
            return None;
        }
        let index: u32 = idx_str.trim().parse().ok()?;
        let path = PathBuf::from(path_str);

        let key = (path.clone(), index);
        if let Some(&existing_id) = self.fallback_keys.get(&key) {
            let font = font_ref_from(&self.fallbacks, existing_id)?;
            let gid = font.charmap().map(ch);
            return (gid != 0).then_some((existing_id, gid));
        }

        let (file, already_mapped) = if let Some(existing) = self.mapped_files.get(&path) {
            (Arc::clone(existing), true)
        } else {
            (Arc::new(MappedFile::open(&path)?), false)
        };

        let gid = FontRef::from_index(file.bytes(), index as usize)?
            .charmap()
            .map(ch);
        if gid == 0 {
            return None;
        }

        let font_id = BUNDLED_COUNT.checked_add(u16::try_from(self.fallbacks.len()).ok()?)?;
        if !already_mapped {
            self.mapped_files.insert(path, Arc::clone(&file));
        }
        self.fallbacks.push(FallbackFont {
            file,
            index,
            mono: is_mono,
        });
        self.fallback_keys.insert(key, font_id);
        Some((font_id, gid))
    }

    fn resolve_char(&mut self, face: FontFace, ch: char) -> (u16, GlyphId) {
        if let Some(&cached) = self.char_font_cache.get(&(face, ch)) {
            return cached;
        }

        let primary_id = match face {
            FontFace::MonoItalic => FontFace::Mono as u16,
            other => other as u16,
        };
        if let Some(font) = font_ref_from(&self.fallbacks, primary_id) {
            let gid = font.charmap().map(ch);
            if gid != 0 {
                return self.cache_char_font(face, ch, (primary_id, gid));
            }
        }

        if ch.is_control() {
            return self.cache_char_font(face, ch, (primary_id, 0));
        }

        let is_mono = matches!(
            face,
            FontFace::Mono
                | FontFace::MonoBold
                | FontFace::MonoItalic
                | FontFace::MonoBoldItalic
        );
        // Never fall back from Mono* into proportional UI/Display bundled faces before
        // checking system monospace fallbacks.
        let bundled_order: &[u16] = if is_mono {
            &[
                FontFace::Mono as u16,
                FontFace::MonoBold as u16,
                FontFace::MonoBoldItalic as u16,
            ]
        } else {
            &[
                FontFace::UiRegular as u16,
                FontFace::UiSemiBold as u16,
                FontFace::Display as u16,
                FontFace::Mono as u16,
                FontFace::MonoBold as u16,
                FontFace::MonoBoldItalic as u16,
            ]
        };
        for &other_id in bundled_order {
            if other_id == primary_id {
                continue;
            }
            if let Some(font) = font_ref_from(&self.fallbacks, other_id) {
                let gid = font.charmap().map(ch);
                if gid != 0 {
                    return self.cache_char_font(face, ch, (other_id, gid));
                }
            }
        }

        // Prefer loaded system fallback fonts matching the requested family (mono vs sans).
        for (i, fb) in self.fallbacks.iter().enumerate() {
            if fb.mono != is_mono {
                continue;
            }
            if let Some(font) = FontRef::from_index(fb.file.bytes(), fb.index as usize) {
                let gid = font.charmap().map(ch);
                if gid != 0 {
                    let font_id = BUNDLED_COUNT + i as u16;
                    return self.cache_char_font(face, ch, (font_id, gid));
                }
            }
        }

        if !self.missing_chars.contains(&(ch, is_mono))
            && let Some(resolved) = self.load_system_fallback(face, ch)
        {
            return self.cache_char_font(face, ch, resolved);
        }

        // Last resort for non-mono or already-loaded cross-family fallbacks (e.g. emoji/symbols).
        for (i, fb) in self.fallbacks.iter().enumerate() {
            if fb.mono == is_mono {
                continue;
            }
            if let Some(font) = FontRef::from_index(fb.file.bytes(), fb.index as usize) {
                let gid = font.charmap().map(ch);
                if gid != 0 {
                    let font_id = BUNDLED_COUNT + i as u16;
                    return self.cache_char_font(face, ch, (font_id, gid));
                }
            }
        }

        if self.missing_chars.len() >= MAX_MISSING_CHARS {
            self.missing_chars.clear();
        }
        self.missing_chars.insert((ch, is_mono));
        self.cache_char_font(face, ch, (primary_id, 0))
    }

    fn get_or_rasterize(&mut self, face: FontFace, ch: char, px: f32) -> CachedGlyph {
        let (font_id, glyph_id) = self.resolve_char(face, ch);
        let size_q = (px * 4.0).round().clamp(4.0, 1024.0) as u16;
        let oblique = face == FontFace::MonoItalic;
        let key = GlyphKey {
            font_id,
            glyph_id,
            size_q,
            oblique,
        };
        if let Some(&g) = self.cache.get(&key) {
            return g;
        }

        let size_f = size_q as f32 * 0.25;
        let Some(font) = font_ref_from(&self.fallbacks, font_id) else {
            return CachedGlyph {
                uv: [0.0; 4],
                w: 0.0,
                h: 0.0,
                left: 0.0,
                top: 0.0,
                advance: 0.0,
            };
        };
        let mut advance = font.glyph_metrics(&[]).scale(size_f).advance_width(glyph_id);

        let mut scaler = self.ctx.builder(font).size(size_f).hint(true).build();
        let mut render = Render::new(&[
            Source::Outline,
            Source::Bitmap(StrikeWith::BestFit),
            Source::ColorOutline(0),
            Source::ColorBitmap(StrikeWith::BestFit),
        ]);
        render.format(Format::Alpha);
        if oblique {
            render.transform(Some(Transform::skew(
                Angle::from_degrees(-12.0),
                Angle::ZERO,
            )));
        }
        let img = render.render(&mut scaler, glyph_id);

        let cached = if let Some(img) = img
            && img.placement.width > 0
            && img.placement.height > 0
        {
            let (w, h, left, top, owned_alpha) = prepare_glyph_alpha(&img, size_f);
            if advance <= 0.0 {
                advance = w as f32;
            }
            let src_alpha: &[u8] = owned_alpha.as_deref().unwrap_or(&img.data);
            if let Some((ax, ay)) = self.alloc_rect(w, h) {
                for row in 0..h {
                    let src_off = (row * w) as usize;
                    let dst_off = ((ay + row) * ATLAS_DIM + ax) as usize;
                    self.atlas[dst_off..dst_off + w as usize]
                        .copy_from_slice(&src_alpha[src_off..src_off + w as usize]);
                }
                self.mark_dirty_rows(ay, h);
                let inv = 1.0 / ATLAS_DIM as f32;
                CachedGlyph {
                    uv: [
                        ax as f32 * inv,
                        ay as f32 * inv,
                        (ax + w) as f32 * inv,
                        (ay + h) as f32 * inv,
                    ],
                    w: w as f32,
                    h: h as f32,
                    left,
                    top,
                    advance,
                }
            } else {
                // Atlas full: flag overflow so has_pending_upload() triggers an immediate
                // reset+redraw on the next frame instead of silently dropping glyphs.
                self.cursor_y = ATLAS_DIM;
                self.atlas_overflowed = true;
                self.dirty = true;
                return CachedGlyph {
                    uv: [0.0; 4],
                    w: 0.0,
                    h: 0.0,
                    left: 0.0,
                    top: 0.0,
                    advance,
                };
            }
        } else {
            CachedGlyph {
                uv: [0.0; 4],
                w: 0.0,
                h: 0.0,
                left: 0.0,
                top: 0.0,
                advance,
            }
        };

        self.cache.insert(key, cached);
        cached
    }

    fn alloc_rect(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        let pad = 1;
        if self.cursor_x + w + pad >= ATLAS_DIM {
            self.cursor_x = 1;
            self.cursor_y += self.row_h + pad;
            self.row_h = 0;
        }
        if self.cursor_y + h + pad >= ATLAS_DIM {
            return None;
        }
        let pos = (self.cursor_x, self.cursor_y);
        self.cursor_x += w + pad;
        self.row_h = self.row_h.max(h);
        Some(pos)
    }

    pub fn resolve_stamp(&mut self, face: FontFace, px: f32, ch: char) -> GlyphStamp {
        let g = self.get_or_rasterize(face, ch, px);
        GlyphStamp {
            uv: g.uv,
            w: g.w,
            h: g.h,
            left: g.left,
            top: g.top,
            advance: g.advance,
        }
    }

    #[inline]
    pub fn draw_stamp(
        list: &mut DrawList,
        stamp: GlyphStamp,
        x: f32,
        baseline_y: f32,
        color: u32,
    ) -> f32 {
        if stamp.w > 0.0 && stamp.h > 0.0 {
            let gx = (x + stamp.left).round();
            let gy = (baseline_y - stamp.top).round();
            list.glyph(gx, gy, stamp.w, stamp.h, stamp.uv, color);
        }
        stamp.advance
    }

    pub fn draw_char(
        &mut self,
        list: &mut DrawList,
        face: FontFace,
        px: f32,
        x: f32,
        baseline_y: f32,
        color: u32,
        ch: char,
    ) -> f32 {
        let stamp = self.resolve_stamp(face, px, ch);
        Self::draw_stamp(list, stamp, x, baseline_y, color)
    }

    pub fn draw_line(
        &mut self,
        list: &mut DrawList,
        face: FontFace,
        px: f32,
        x: f32,
        baseline_y: f32,
        max_width: f32,
        color: u32,
        text: &str,
    ) -> f32 {
        let mut pen = x;
        let limit = x + max_width;
        for ch in text.chars() {
            let g = self.get_or_rasterize(face, ch, px);
            if pen + g.advance > limit {
                break;
            }
            if g.w > 0.0 && g.h > 0.0 {
                let gx = (pen + g.left).round();
                let gy = (baseline_y - g.top).round();
                list.glyph(gx, gy, g.w, g.h, g.uv, color);
            }
            pen += g.advance;
        }
        pen - x
    }

    pub fn draw_elided(
        &mut self,
        list: &mut DrawList,
        face: FontFace,
        px: f32,
        x: f32,
        baseline_y: f32,
        max_width: f32,
        color: u32,
        text: &str,
    ) -> f32 {
        if max_width <= 0.0 || text.is_empty() {
            return 0.0;
        }
        if self.measure(face, px, text) <= max_width {
            return self.draw_line(list, face, px, x, baseline_y, max_width, color, text);
        }
        let ell = self.resolve_stamp(face, px, '…');
        if ell.advance >= max_width {
            return 0.0;
        }
        let budget = max_width - ell.advance;
        let mut acc = 0.0f32;
        let mut cut = 0usize;
        for (idx, ch) in text.char_indices() {
            let cw = self.get_or_rasterize(face, ch, px).advance;
            if acc + cw > budget {
                break;
            }
            acc += cw;
            cut = idx + ch.len_utf8();
        }
        let prefix = text[..cut].trim_end_matches(' ');
        let mut pen = x;
        for ch in prefix.chars() {
            let g = self.get_or_rasterize(face, ch, px);
            if g.w > 0.0 && g.h > 0.0 {
                let gx = (pen + g.left).round();
                let gy = (baseline_y - g.top).round();
                list.glyph(gx, gy, g.w, g.h, g.uv, color);
            }
            pen += g.advance;
        }
        pen += Self::draw_stamp(list, ell, pen, baseline_y, color);
        pen - x
    }

    pub fn measure(&mut self, face: FontFace, px: f32, text: &str) -> f32 {
        let mut w = 0.0;
        for ch in text.chars() {
            w += self.get_or_rasterize(face, ch, px).advance;
        }
        w
    }

    /// Rasterizes a caller-defined vector icon (`id`) at `size_px × size_px` on first use
    /// and caches it in the shared R8 glyph atlas so it renders in the single pass.
    pub fn get_icon_with<F>(&mut self, id: u32, size_px: u16, build: F) -> Option<IconGlyph>
    where
        F: FnOnce(&mut IconBuilder),
    {
        if size_px == 0 {
            return None;
        }
        if let Some(&cached) = self.icons.get(&(id, size_px)) {
            return Some(cached);
        }
        let dim = size_px as u32;
        let Some((ax, ay)) = self.alloc_rect(dim, dim) else {
            self.cursor_y = ATLAS_DIM;
            self.atlas_overflowed = true;
            self.dirty = true;
            return None;
        };
        let mut builder = IconBuilder::new();
        build(&mut builder);
        let bmp = rasterize_prims(&builder.finish(), size_px);
        let row_len = dim as usize;
        for row in 0..dim {
            let src_off = row as usize * row_len;
            let dst_off = ((ay + row) * ATLAS_DIM + ax) as usize;
            self.atlas[dst_off..dst_off + row_len]
                .copy_from_slice(&bmp[src_off..src_off + row_len]);
        }
        self.mark_dirty_rows(ay, dim);
        let inv = 1.0 / ATLAS_DIM as f32;
        let glyph = IconGlyph {
            uv: [
                ax as f32 * inv,
                ay as f32 * inv,
                (ax + dim) as f32 * inv,
                (ay + dim) as f32 * inv,
            ],
            w: dim as f32,
            h: dim as f32,
        };
        self.icons.insert((id, size_px), glyph);
        Some(glyph)
    }

    pub fn draw_icon_with<F>(
        &mut self,
        list: &mut DrawList,
        id: u32,
        x: f32,
        y: f32,
        size_px: u16,
        color: u32,
        build: F,
    ) where
        F: FnOnce(&mut IconBuilder),
    {
        if let Some(g) = self.get_icon_with(id, size_px, build) {
            list.glyph(x.round(), y.round(), g.w, g.h, g.uv, color);
        }
    }

    pub fn draw_icon_centered_with<F>(
        &mut self,
        list: &mut DrawList,
        id: u32,
        cx: f32,
        cy: f32,
        logical_size: f32,
        scale: f32,
        color: u32,
        build: F,
    ) where
        F: FnOnce(&mut IconBuilder),
    {
        let px = (logical_size * scale).round().clamp(8.0, 128.0) as u16;
        let sz = px as f32;
        self.draw_icon_with(list, id, cx - sz * 0.5, cy - sz * 0.5, px, color, build);
    }
}

/// Returns the suffix of `s` that fits within `max_width` (great for live input fields & paths).
pub fn tail_fitting(text: &mut TextEngine, face: FontFace, px: f32, s: &str, max_width: f32) -> String {
    if text.measure(face, px, s) <= max_width {
        return s.to_owned();
    }
    let chars: Vec<char> = s.chars().collect();
    let mut start = chars.len();
    let mut w = 0.0;
    let mut buf = [0u8; 4];
    for i in (0..chars.len()).rev() {
        let cw = text.measure(face, px, chars[i].encode_utf8(&mut buf));
        if w + cw > max_width {
            break;
        }
        w += cw;
        start = i;
    }
    chars[start..].iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_uses_bundled_fonts_with_zero_fallbacks() {
        let mut engine = TextEngine::new();
        for face in [
            FontFace::UiRegular,
            FontFace::UiSemiBold,
            FontFace::Display,
            FontFace::Mono,
        ] {
            for ch in ' '..='~' {
                let (font_id, glyph_id) = engine.resolve_char(face, ch);
                assert!(font_id < BUNDLED_COUNT);
                assert_ne!(glyph_id, 0);
            }
        }
        assert!(engine.fallbacks.is_empty());
        assert!(engine.mapped_files.is_empty());
    }

    #[test]
    fn maybe_reset_atlas_triggers_on_glyph_cache_cap() {
        let mut engine = TextEngine::new();
        engine.atlas_needs_clear = false;
        engine.dirty = false;
        let dummy = CachedGlyph {
            uv: [0.0; 4],
            w: 1.0,
            h: 1.0,
            left: 0.0,
            top: 0.0,
            advance: 1.0,
        };
        for i in 0..MAX_GLYPH_CACHE {
            engine.cache.insert(
                GlyphKey {
                    font_id: 0,
                    glyph_id: (i & 0xFFFF) as GlyphId,
                    size_q: ((i >> 16) + 1) as u16,
                    oblique: false,
                },
                dummy,
            );
        }
        assert!(engine.cursor_y + 96 < ATLAS_DIM);
        assert_eq!(engine.cache.len(), MAX_GLYPH_CACHE);
        engine.maybe_reset_atlas();
        assert!(engine.cache.is_empty());
        assert!(engine.atlas_needs_clear);
    }

    #[test]
    fn missing_chars_and_fallbacks_respect_caps() {
        let mut engine = TextEngine::new();
        for i in 0..MAX_MISSING_CHARS {
            engine
                .missing_chars
                .insert((char::from_u32(0x100000 + i as u32).unwrap(), false));
        }
        assert_eq!(engine.missing_chars.len(), MAX_MISSING_CHARS);

        // Simulate hitting MAX_FALLBACK_FONTS so load_system_fallback returns None immediately
        // without shelling out to fc-match.
        let dummy_file = {
            let path = std::env::temp_dir().join(format!(
                "vellum-text-cap-test-{}.bin",
                std::process::id()
            ));
            std::fs::write(&path, [0u8; 16]).unwrap();
            let mf = Arc::new(MappedFile::open(&path).unwrap());
            let _ = std::fs::remove_file(&path);
            mf
        };
        for _ in 0..MAX_FALLBACK_FONTS {
            engine.fallbacks.push(FallbackFont {
                file: Arc::clone(&dummy_file),
                index: 0,
                mono: false,
            });
        }
        assert!(engine.load_system_fallback(FontFace::UiRegular, '\u{10FFFF}').is_none());

        // Resolving an unmapped char clears missing_chars at cap and inserts the new char.
        let (_, gid) = engine.resolve_char(FontFace::UiRegular, '\u{10FFFE}');
        assert_eq!(gid, 0);
        assert_eq!(engine.missing_chars.len(), 1);
        assert!(engine.missing_chars.contains(&('\u{10FFFE}', false)));
    }

    #[test]
    fn resolve_and_draw_stamp_matches_draw_char() {
        let mut engine = TextEngine::new();
        let mut dl_stamp = DrawList::new(64);
        let mut dl_char = DrawList::new(64);
        dl_stamp.begin(640.0, 480.0);
        dl_char.begin(640.0, 480.0);

        let stamp = engine.resolve_stamp(FontFace::Mono, 14.0, '#');
        assert!(stamp.w > 0.0 && stamp.h > 0.0 && stamp.advance > 0.0);
        let adv_stamp = TextEngine::draw_stamp(&mut dl_stamp, stamp, 10.0, 30.0, 0xFFFF_FFFF);
        let adv_char = engine.draw_char(&mut dl_char, FontFace::Mono, 14.0, 10.0, 30.0, 0xFFFF_FFFF, '#');
        assert_eq!(adv_stamp, adv_char);
        assert_eq!(dl_stamp.prims.len(), 1);
        assert_eq!(dl_stamp.prims.len(), dl_char.prims.len());
        assert_eq!(dl_stamp.prims[0].rect, dl_char.prims[0].rect);
        assert_eq!(dl_stamp.prims[0].uv, dl_char.prims[0].uv);
    }

    #[test]
    fn draw_elided_fits_and_truncates_with_ellipsis() {
        let mut engine = TextEngine::new();
        let mut dl = DrawList::new(256);
        dl.begin(800.0, 200.0);

        let full_w = engine.measure(FontFace::UiRegular, 14.0, "hello world");
        let drawn_fit = engine.draw_elided(
            &mut dl,
            FontFace::UiRegular,
            14.0,
            10.0,
            40.0,
            full_w + 10.0,
            0xFFFF_FFFF,
            "hello world",
        );
        assert!((drawn_fit - full_w).abs() < 0.01);
        assert_eq!(dl.prims.len(), 10); // 11 chars minus space

        dl.begin(800.0, 200.0);
        let tight_w = full_w * 0.55;
        let drawn_trunc = engine.draw_elided(
            &mut dl,
            FontFace::UiRegular,
            14.0,
            10.0,
            40.0,
            tight_w,
            0xFFFF_FFFF,
            "hello world",
        );
        assert!(drawn_trunc > 0.0 && drawn_trunc <= tight_w + 0.01);
        let ell_uv = engine.resolve_stamp(FontFace::UiRegular, 14.0, '…').uv;
        assert_eq!(dl.prims.last().unwrap().uv, ell_uv);
    }

    #[test]
    fn atlas_overflow_flags_pending_upload_and_resets_cleanly() {
        let mut engine = TextEngine::new();
        engine.atlas_needs_clear = false;
        engine.dirty_y_min = u32::MAX;
        engine.dirty_y_max = 0;
        engine.dirty = false;
        assert!(!engine.has_pending_upload());

        // Force atlas near bottom so the next rasterization overflows alloc_rect.
        engine.cursor_y = ATLAS_DIM - 2;
        let g = engine.get_or_rasterize(FontFace::Mono, 'A', 16.0);
        assert_eq!(g.w, 0.0);
        assert!(engine.atlas_overflowed);
        assert!(engine.has_pending_upload());

        engine.maybe_reset_atlas();
        assert!(!engine.atlas_overflowed);
        assert!(engine.atlas_needs_clear);
        let g2 = engine.get_or_rasterize(FontFace::Mono, 'A', 16.0);
        assert!(g2.w > 0.0 && g2.h > 0.0);
    }
}
