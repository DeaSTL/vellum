//! Reusable terminal-editorial UI helpers for `vellum`:
//! hit-testing, scrollbar geometry, Braille dot-matrix throbber, ASCII shimmer
//! text reveal, bracketed toast, pill buttons, and empty-state cards.

use crate::prim::{DrawList, hit_rect, modulate_alpha, rgba};
use crate::text::{FontFace, TextEngine};
use crate::theme::{Palette, to_u32, with_alpha};
use std::time::Instant;

const FRONTIER_GLYPHS: [char; 8] = ['#', '%', '/', '+', '=', ':', '>', '▓'];
const TRAIL_GLYPHS: [char; 3] = ['░', '·', '-'];
pub const TILE_DISSOLVE_SECS: f32 = 0.32;

#[inline]
fn shimmer_budget(dl: &DrawList) -> usize {
    dl.max_prims.saturating_sub(dl.max_prims / 4)
}

const THROBBER_FRAMES: [u8; 10] = [
    0b0000_1011, // ⠋
    0b0001_1001, // ⠙
    0b0011_1000, // ⠹
    0b0011_0100, // ⠸
    0b0010_0110, // ⠼
    0b0000_0111, // ⠴
    0b0000_0011 | 0b0100_0000, // ⠦
    0b0100_0111, // ⠧
    0b0000_1111, // ⠇
    0b0000_1011, // ⠏
];

const THROBBER_DOTS: [(f32, f32, u8); 8] = [
    (8.0, 5.0, 0),
    (8.0, 9.7, 1),
    (8.0, 14.3, 2),
    (16.0, 5.0, 3),
    (16.0, 9.7, 4),
    (16.0, 14.3, 5),
    (8.0, 19.0, 6),
    (16.0, 19.0, 7),
];

#[derive(Debug, Clone)]
pub struct HitRegion<T> {
    pub rect: [f32; 4],
    pub target: T,
}

pub struct HitList<T> {
    regions: Vec<HitRegion<T>>,
}

impl<T> Default for HitList<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> HitList<T> {
    pub fn new() -> Self {
        Self {
            regions: Vec::with_capacity(256),
        }
    }

    pub fn clear(&mut self) {
        self.regions.clear();
    }

    pub fn push(&mut self, rect: [f32; 4], target: T) {
        if rect[2] > 0.0 && rect[3] > 0.0 {
            self.regions.push(HitRegion { rect, target });
        }
    }

    pub fn push_clipped(&mut self, rect: [f32; 4], clip: [f32; 4], target: T) {
        let x0 = rect[0].max(clip[0]);
        let y0 = rect[1].max(clip[1]);
        let x1 = (rect[0] + rect[2]).min(clip[0] + clip[2]);
        let y1 = (rect[1] + rect[3]).min(clip[1] + clip[3]);
        if x1 > x0 && y1 > y0 {
            self.push([x0, y0, x1 - x0, y1 - y0], target);
        }
    }

    /// Topmost hit region containing `(x, y)` (reverse draw order).
    pub fn hit_at(&self, x: f32, y: f32) -> Option<&T> {
        self.regions
            .iter()
            .rev()
            .find(|r| hit_rect(r.rect, x, y))
            .map(|r| &r.target)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScrollbarGeom {
    pub track: [f32; 4],
    pub thumb: [f32; 4],
    pub max_scroll: f32,
}

impl ScrollbarGeom {
    pub fn compute(
        track_x: f32,
        track_y: f32,
        track_w: f32,
        track_h: f32,
        content_h: f32,
        scroll_y: f32,
        min_thumb_h: f32,
    ) -> Option<Self> {
        let max_scroll = (content_h - track_h).max(0.0);
        if max_scroll <= 1.0 || track_h <= 1.0 {
            return None;
        }
        let ratio = (track_h / content_h).clamp(0.0, 1.0);
        let thumb_h = (track_h * ratio).max(min_thumb_h).min(track_h);
        let travel = (track_h - thumb_h).max(1.0);
        let t = (scroll_y / max_scroll).clamp(0.0, 1.0);
        let thumb_y = track_y + t * travel;
        Some(Self {
            track: [track_x, track_y, track_w, track_h],
            thumb: [track_x, thumb_y, track_w, thumb_h],
            max_scroll,
        })
    }

    pub fn scroll_from_pointer(&self, mouse_y: f32, grab_offset: f32) -> f32 {
        let travel = (self.track[3] - self.thumb[3]).max(1.0);
        let rel = ((mouse_y - grab_offset - self.track[1]) / travel).clamp(0.0, 1.0);
        rel * self.max_scroll
    }
}

#[inline]
pub fn hash_str(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
pub fn hash_key(tag: &str, id: &str) -> u64 {
    mix_u64(hash_str(tag) ^ hash_str(id).rotate_left(17))
}

#[inline]
pub fn mix_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub fn hash01(seed: u64, a: usize, b: usize) -> f32 {
    let h = mix_u64(
        seed ^ (a as u64).wrapping_mul(0x9e37_79b9) ^ (b as u64).wrapping_mul(0x85eb_ca6b),
    );
    ((h >> 40) as f32) / ((1u64 << 24) as f32)
}

#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn mix_rgba(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

/// Renders one frame of the 10-frame Braille dot-matrix throbber (`⠋..⠏`)
/// centered at `(cx, cy)`.
pub fn draw_throbber(dl: &mut DrawList, cx: f32, cy: f32, size: f32, tick: u64, color: u32) {
    let mask = THROBBER_FRAMES[(tick as usize) % THROBBER_FRAMES.len()];
    let scale = size / 24.0;
    let ox = cx - size * 0.5;
    let oy = cy - size * 0.5;
    for (dx, dy, bit) in THROBBER_DOTS {
        let active = ((mask >> bit) & 1) != 0;
        let r = if active { 1.9 * scale } else { 1.35 * scale };
        let col = if active {
            color
        } else {
            modulate_alpha(color, 0.16)
        };
        dl.rect(
            ox + dx * scale - r,
            oy + dy * scale - r,
            r * 2.0,
            r * 2.0,
            r,
            col,
        );
    }
}

/// Terminal ASCII shimmer reveal: unresolved trailing glyphs scramble briefly
/// before snapping into crisp text.
pub fn draw_shimmer_line(
    text: &mut TextEngine,
    dl: &mut DrawList,
    face: FontFace,
    px: f32,
    x: f32,
    baseline_y: f32,
    max_width: f32,
    color: u32,
    pal: &Palette,
    seed: u64,
    phase: f32,
    progress: f32,
    s: &str,
) -> f32 {
    if progress >= 1.0 || s.is_empty() || max_width <= 1.0 || dl.prims.len() >= shimmer_budget(dl)
    {
        return text.draw_line(dl, face, px, x, baseline_y, max_width, color, s);
    }

    let mut visible_chars = 0usize;
    let mut acc_w = 0.0f32;
    let mut utf8_buf = [0u8; 4];
    for ch in s.chars() {
        let cw = text.measure(face, px, ch.encode_utf8(&mut utf8_buf));
        if acc_w + cw > max_width {
            break;
        }
        acc_w += cw;
        visible_chars += 1;
    }
    if visible_chars == 0 {
        return 0.0;
    }

    let resolved = ((visible_chars as f32) * progress).floor() as usize;
    let frontier_end = (resolved + 2).min(visible_chars);
    let phase_step = (phase * 22.0) as u64;
    let acc_col = to_u32(pal.acc);
    let trail_col = to_u32(with_alpha(pal.ph, 0.45));
    let mono_px = (px * 0.92).max(8.0);
    let mono_adv_est = mono_px * 0.62;

    let mut cx = x;
    let limit = x + max_width;
    for (idx, ch) in s.chars().take(visible_chars).enumerate() {
        if ch.is_whitespace() {
            let adv = text.draw_char(dl, face, px, cx, baseline_y, color, ' ');
            cx += adv;
            if cx >= limit {
                break;
            }
            continue;
        }
        if idx < resolved {
            cx += text.draw_char(dl, face, px, cx, baseline_y, color, ch);
        } else if idx < frontier_end {
            if cx + mono_adv_est > limit {
                break;
            }
            let h = mix_u64(
                seed ^ (idx as u64).wrapping_mul(0x9e37_79b9)
                    ^ phase_step.wrapping_mul(0x517c_c1b7),
            );
            let gch = FRONTIER_GLYPHS[(h as usize) % FRONTIER_GLYPHS.len()];
            cx += text.draw_char(dl, FontFace::Mono, mono_px, cx, baseline_y, acc_col, gch);
        } else {
            if cx + mono_adv_est > limit {
                break;
            }
            let h = mix_u64(
                seed ^ (idx as u64).wrapping_mul(0x27d4_eb2d)
                    ^ (phase_step / 3).wrapping_mul(0x1656_67b1),
            );
            let gch = TRAIL_GLYPHS[(h as usize) % TRAIL_GLYPHS.len()];
            cx += text.draw_char(dl, FontFace::Mono, mono_px, cx, baseline_y, trail_col, gch);
        }
        if cx >= limit {
            break;
        }
    }
    (cx - x).min(max_width)
}

/// Renders a bracketed `[TAG] detail` floating terminal toast.
/// Returns `true` while the toast is still alive, `false` once expired.
pub fn draw_toast(
    text: &mut TextEngine,
    dl: &mut DrawList,
    pal: &Palette,
    w: f32,
    bottom_y: f32,
    s: f32,
    now: Instant,
    shimmer_phase: f32,
    tag: &str,
    detail: &str,
    created: Instant,
) -> (bool, bool) {
    let elapsed = now.saturating_duration_since(created).as_secs_f32();
    if elapsed >= 2.4 {
        return (false, false);
    }
    let elapsed_ms = (elapsed * 1000.0) as u64;
    let animating = elapsed_ms < 180 || (2180..=2420).contains(&elapsed_ms);
    let alpha = if elapsed <= 2.2 {
        1.0
    } else {
        ((2.4 - elapsed) / 0.2).clamp(0.0, 1.0)
    };
    let tag_str = format!("[{tag}]");
    let full_str = if detail.is_empty() {
        tag_str.clone()
    } else {
        format!("{tag_str} {detail}")
    };

    let px_sz = 12.0 * s;
    let tw = text.measure(FontFace::Mono, px_sz, &full_str);
    let cursor_pad = 10.0 * s;
    let pw = (tw + 24.0 * s + cursor_pad).min((w - 32.0 * s).max(100.0 * s));
    let ph = 32.0 * s;
    let px = w - pw - 20.0 * s;
    let py = (bottom_y - ph - 14.0 * s).max(14.0 * s);
    let shadow_a = ((if pal.light { 0x30 } else { 0x70 }) as f32 * alpha).round() as u8;
    dl.shadow(
        px,
        py,
        pw,
        ph,
        6.0 * s,
        12.0 * s,
        4.0 * s,
        rgba(0, 0, 0, shadow_a),
    );
    dl.rect_bordered(
        px,
        py,
        pw,
        ph,
        6.0 * s,
        to_u32(with_alpha(pal.sec, alpha)),
        1.0 * s,
        to_u32(with_alpha(pal.bdr, alpha)),
    );

    let tx = px + 12.0 * s;
    let ty = py + 20.5 * s;
    let max_tw = (pw - 24.0 * s - cursor_pad).max(20.0 * s);
    if elapsed < 0.14 {
        let p = (elapsed / 0.14).clamp(0.0, 1.0);
        let dw = draw_shimmer_line(
            text,
            dl,
            FontFace::Mono,
            px_sz,
            tx,
            ty,
            max_tw,
            to_u32(with_alpha(pal.fg, alpha)),
            pal,
            hash_key("toast", &full_str),
            shimmer_phase,
            p,
            &full_str,
        );
        let _ = text.draw_char(
            dl,
            FontFace::Mono,
            px_sz,
            tx + dw + 2.0 * s,
            ty,
            to_u32(with_alpha(pal.acc, alpha)),
            '█',
        );
    } else {
        let tag_w = text.draw_line(
            dl,
            FontFace::Mono,
            px_sz,
            tx,
            ty,
            max_tw,
            to_u32(with_alpha(pal.acc, alpha)),
            &tag_str,
        );
        if !detail.is_empty() && max_tw - tag_w > 6.0 * s {
            let rest = format!(" {detail}");
            text.draw_line(
                dl,
                FontFace::Mono,
                px_sz,
                tx + tag_w,
                ty,
                max_tw - tag_w,
                to_u32(with_alpha(pal.fg, alpha)),
                &rest,
            );
        }
    }
    (true, animating)
}

/// Renders an animated ASCII matrix shimmer placeholder
/// for loading media tiles.
pub fn draw_ascii_matrix_shimmer(
    text: &mut TextEngine,
    dl: &mut DrawList,
    pal: &Palette,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    s: f32,
    seed: u64,
    phase: f32,
) {
    dl.rect_bordered(
        x,
        y,
        w,
        h,
        radius,
        to_u32(pal.sec),
        1.0 * s,
        to_u32(pal.bdr),
    );
    let budget = shimmer_budget(dl);
    if dl.prims.len() >= budget || w < 30.0 * s || h < 24.0 * s {
        return;
    }

    let (cols, rows, px, pad) = if w < 72.0 * s {
        (3usize, 2usize, (w * 0.28).clamp(8.0 * s, 11.0 * s).round(), 3.0 * s)
    } else {
        let pad = (6.0 * s).min(w * 0.06).min(h * 0.06);
        let cw0 = 15.0 * s;
        let ch0 = 19.5 * s;
        let raw_c = ((w - pad * 2.0) / cw0).floor().max(4.0);
        let raw_r = ((h - pad * 2.0) / ch0).floor().max(3.0);
        let area = raw_c * raw_r;
        let max_cells = 3600.0f32;
        let k = if area > max_cells {
            (max_cells / area).sqrt()
        } else {
            1.0
        };
        let cols = (raw_c * k).floor().clamp(4.0, 96.0) as usize;
        let rows = (raw_r * k).floor().clamp(3.0, 64.0) as usize;
        let ch = ((h - pad * 2.0) / rows as f32).max(1.0);
        let px = (ch * 0.66).clamp(11.0 * s, 24.0 * s).round();
        (cols, rows, px, pad)
    };

    let cw = ((w - pad * 2.0) / cols as f32).max(1.0);
    let ch = ((h - pad * 2.0) / rows as f32).max(1.0);
    let gw = 0.6 * px;
    let phase_step = (phase * 14.0) as u64;

    let col_dim = to_u32(with_alpha(pal.ph, 0.32));
    let col_low = to_u32(with_alpha(pal.mut_fg, 0.42));
    let col_mid = to_u32(with_alpha(pal.mut_fg, 0.62));
    let col_hi = to_u32(with_alpha(pal.acc, 0.72));

    let dim_stamps = [
        text.resolve_stamp(FontFace::Mono, px, '·'),
        text.resolve_stamp(FontFace::Mono, px, ':'),
    ];
    let low_stamps = [
        text.resolve_stamp(FontFace::Mono, px, '░'),
        text.resolve_stamp(FontFace::Mono, px, '-'),
        text.resolve_stamp(FontFace::Mono, px, '+'),
    ];
    let mid_stamps = [
        text.resolve_stamp(FontFace::Mono, px, '▒'),
        text.resolve_stamp(FontFace::Mono, px, '='),
        text.resolve_stamp(FontFace::Mono, px, '/'),
    ];
    let hi_stamps = [
        text.resolve_stamp(FontFace::Mono, px, '▓'),
        text.resolve_stamp(FontFace::Mono, px, '#'),
    ];

    let inv_cols = 1.0 / cols as f32;
    let inv_rows = 1.0 / rows as f32;

    dl.push_clip(
        x + 2.0 * s,
        y + 2.0 * s,
        (w - 4.0 * s).max(1.0),
        (h - 4.0 * s).max(1.0),
    );
    'rows: for r in 0..rows {
        let v = r as f32 * inv_rows;
        let cell_y = y + pad + r as f32 * ch + (ch + px * 0.72) * 0.5;
        for c in 0..cols {
            if dl.prims.len() >= budget {
                break 'rows;
            }
            let u = c as f32 * inv_cols;
            let wave = ((u * 4.2 + v * 3.0 - phase * 3.8).sin() * 0.5
                + 0.5
                + (c as f32 * 0.22 - r as f32 * 0.18 + phase * 2.1).sin() * 0.12
                + (hash01(seed, c, r) - 0.5) * 0.22)
                .clamp(0.0, 1.0);
            let sel_h =
                mix_u64(seed ^ ((c as u64) << 16) ^ (r as u64) ^ (phase_step / 2)) as usize;
            let (stamp, col) = if wave < 0.30 {
                (dim_stamps[sel_h % 2], col_dim)
            } else if wave < 0.62 {
                (low_stamps[sel_h % 3], col_low)
            } else if wave < 0.84 {
                (mid_stamps[sel_h % 3], col_mid)
            } else {
                (hi_stamps[sel_h % 2], col_hi)
            };
            let cell_x = x + pad + c as f32 * cw + (cw - gw) * 0.5;
            TextEngine::draw_stamp(dl, stamp, cell_x, cell_y, col);
        }
    }
    dl.pop_clip();
}

/// Renders an ASCII-curtain dissolve reveal overlay over a newly
/// decoded tile (`progress` in `0.0..=1.0`, duration [`TILE_DISSOLVE_SECS`]).
pub fn draw_tile_dissolve_overlay(
    text: &mut TextEngine,
    dl: &mut DrawList,
    pal: &Palette,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    s: f32,
    seed: u64,
    phase: f32,
    progress: f32,
) {
    let budget = shimmer_budget(dl);
    if progress >= 1.0 || dl.prims.len() >= budget || w < 24.0 * s || h < 24.0 * s {
        return;
    }

    let t = progress.clamp(0.0, 1.0);
    let (cols, rows, px) = if w < 72.0 * s {
        (3usize, 2usize, (w * 0.28).clamp(8.0 * s, 11.0 * s).round())
    } else {
        let cw0 = 15.0 * s;
        let ch0 = 19.5 * s;
        let raw_c = (w / cw0).floor().max(4.0);
        let raw_r = (h / ch0).floor().max(3.0);
        let area = raw_c * raw_r;
        let max_cells = 3200.0f32;
        let k = if area > max_cells {
            (max_cells / area).sqrt()
        } else {
            1.0
        };
        let cols = (raw_c * k).floor().clamp(4.0, 96.0) as usize;
        let rows = (raw_r * k).floor().clamp(3.0, 64.0) as usize;
        let ch = (h / rows as f32).max(1.0);
        let px = (ch * 0.66).clamp(11.0 * s, 24.0 * s).round();
        (cols, rows, px)
    };

    let cw = (w / cols as f32).max(1.0);
    let ch = (h / rows as f32).max(1.0);
    let gw = px * 0.6;
    let phase_step = (phase * 24.0) as u64;
    let backing_col = to_u32(with_alpha(pal.sec, (1.0 - t * 0.65).clamp(0.15, 0.85)));
    let muted_col = to_u32(with_alpha(
        pal.mut_fg,
        (0.68 * (1.0 - t * 0.45)).clamp(0.20, 0.70),
    ));
    let muted_stamps = [
        text.resolve_stamp(FontFace::Mono, px, '░'),
        text.resolve_stamp(FontFace::Mono, px, '▒'),
        text.resolve_stamp(FontFace::Mono, px, ':'),
        text.resolve_stamp(FontFace::Mono, px, '+'),
        text.resolve_stamp(FontFace::Mono, px, '/'),
    ];
    let frontier_stamps = [
        text.resolve_stamp(FontFace::Mono, px, '▓'),
        text.resolve_stamp(FontFace::Mono, px, '#'),
        text.resolve_stamp(FontFace::Mono, px, '='),
        text.resolve_stamp(FontFace::Mono, px, '+'),
        text.resolve_stamp(FontFace::Mono, px, '>'),
    ];

    let inv_cols = 1.0 / cols as f32;
    let inv_rows = 1.0 / rows as f32;
    let half_w = w * 0.5;
    let half_h = h * 0.5;
    let center_x = x + half_w;
    let center_y = y + half_h;
    let r_corner = radius.clamp(0.0, half_w.min(half_h));
    let r_sq = r_corner * r_corner;
    let inner_hw = half_w - r_corner;
    let inner_hh = half_h - r_corner;

    dl.push_clip(
        x + 1.0 * s,
        y + 1.0 * s,
        (w - 2.0 * s).max(1.0),
        (h - 2.0 * s).max(1.0),
    );
    'rows: for r in 0..rows {
        let v = r as f32 * inv_rows;
        let cy = y + r as f32 * ch;
        let gy = cy + (ch + px * 0.72) * 0.5;
        let dy = ((cy + ch * 0.5) - center_y).abs();
        let qy = (dy - inner_hh).max(0.0);
        for c in 0..cols {
            if dl.prims.len() >= budget {
                break 'rows;
            }
            let cx = x + c as f32 * cw;
            if r_corner > 0.0 {
                let dx = ((cx + cw * 0.5) - center_x).abs();
                let qx = (dx - inner_hw).max(0.0);
                if qx * qx + qy * qy > r_sq {
                    continue;
                }
            }
            let u = c as f32 * inv_cols;
            let thresh = 0.42 * v + 0.14 * u + hash01(seed, c, r) * 0.28;
            let gx = cx + (cw - gw) * 0.5;
            let hval = mix_u64(
                seed ^ (c as u64).wrapping_mul(0x9e37_79b9)
                    ^ (r as u64).wrapping_mul(0x85eb_ca6b)
                    ^ phase_step,
            ) as usize;
            if t < thresh {
                dl.rect(cx, cy, cw + 0.5, ch + 0.5, 0.0, backing_col);
                if dl.prims.len() >= budget {
                    break 'rows;
                }
                let stamp = muted_stamps[hval % muted_stamps.len()];
                TextEngine::draw_stamp(dl, stamp, gx, gy, muted_col);
            } else if t < thresh + 0.16 {
                let fade = (1.0 - (t - thresh) / 0.16).clamp(0.0, 1.0);
                let fcol = to_u32(with_alpha(pal.acc, fade));
                let stamp = frontier_stamps[hval % frontier_stamps.len()];
                TextEngine::draw_stamp(dl, stamp, gx, gy, fcol);
            }
        }
    }
    dl.pop_clip();
}

pub fn draw_empty_state(
    text: &mut TextEngine,
    dl: &mut DrawList,
    pal: &Palette,
    x: f32,
    y: f32,
    w: f32,
    s: f32,
    msg: &str,
) {
    dl.rect_bordered(
        x,
        y,
        w,
        84.0 * s,
        6.0 * s,
        to_u32(pal.sec),
        1.0 * s,
        to_u32(pal.bdr),
    );
    text.draw_line(
        dl,
        FontFace::UiRegular,
        13.5 * s,
        x + 20.0 * s,
        y + 47.0 * s,
        (w - 40.0 * s).max(40.0 * s),
        to_u32(pal.mut_fg),
        msg,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prim::KIND_GLYPH;
    use crate::theme::ThemeKind;

    fn count_glyphs(dl: &DrawList) -> usize {
        dl.prims
            .iter()
            .filter(|p| ((p.rbk >> 16) & 0xFF) == KIND_GLYPH)
            .count()
    }

    #[test]
    fn ascii_matrix_shimmer_emits_glyphs_and_respects_budget() {
        let mut text = TextEngine::new();
        let mut dl = DrawList::new(32768);
        let budget = shimmer_budget(&dl);
        assert_eq!(budget, 24576);
        let pal = ThemeKind::Monolith.palette();

        dl.begin(1280.0, 720.0);
        draw_ascii_matrix_shimmer(
            &mut text, &mut dl, &pal, 10.0, 20.0, 140.0, 140.0, 8.0, 1.0, 0x1234, 0.75,
        );
        assert!(
            count_glyphs(&dl) >= 30,
            "tile shimmer should emit a full ASCII glyph matrix"
        );
        assert!(dl.prims.len() <= budget);

        // Adaptive high-res stage (1200x700) must emit a rich matrix (>300 cells, not 36).
        dl.begin(1280.0, 720.0);
        draw_ascii_matrix_shimmer(
            &mut text, &mut dl, &pal, 40.0, 10.0, 1200.0, 700.0, 12.0, 1.0, 0x1234, 0.75,
        );
        assert!(
            count_glyphs(&dl) > 300,
            "1200x700 stage shimmer should emit >300 cells, got {}",
            count_glyphs(&dl)
        );
        assert!(dl.prims.len() <= budget);

        // Dynamic primitive budget: pre-fill near budget and verify shimmer stops cleanly.
        let mut small_dl = DrawList::new(8192);
        let small_budget = shimmer_budget(&small_dl);
        assert_eq!(small_budget, 6144);
        small_dl.begin(1280.0, 720.0);
        for _ in 0..(small_budget - 5) {
            small_dl.rect(0.0, 0.0, 2.0, 2.0, 0.0, 0xFFFF_FFFF);
        }
        draw_ascii_matrix_shimmer(
            &mut text, &mut small_dl, &pal, 10.0, 20.0, 140.0, 140.0, 8.0, 1.0, 0x5678, 1.25,
        );
        assert_eq!(small_dl.prims.len(), small_budget);
    }

    #[test]
    fn tile_dissolve_overlay_emits_glyphs_and_respects_budget() {
        let mut text = TextEngine::new();
        let mut dl = DrawList::new(32768);
        let budget = shimmer_budget(&dl);
        let pal = ThemeKind::Monolith.palette();

        dl.begin(1280.0, 720.0);
        draw_tile_dissolve_overlay(
            &mut text, &mut dl, &pal, 10.0, 20.0, 120.0, 120.0, 12.0, 1.0, 0x9999, 0.5, 0.35,
        );
        assert!(
            count_glyphs(&dl) > 0,
            "mid-dissolve overlay must emit curtain/frontier glyphs"
        );

        // High-res stage (1200x700) dissolve emits >300 cells at early progress.
        dl.begin(1280.0, 720.0);
        draw_tile_dissolve_overlay(
            &mut text, &mut dl, &pal, 40.0, 10.0, 1200.0, 700.0, 16.0, 1.0, 0x9999, 0.5, 0.05,
        );
        assert!(
            count_glyphs(&dl) > 300,
            "1200x700 stage dissolve should emit >300 cells, got {}",
            count_glyphs(&dl)
        );

        // Rounded corner SDF clips corner cells compared to square radius = 0.
        dl.begin(1280.0, 720.0);
        draw_tile_dissolve_overlay(
            &mut text, &mut dl, &pal, 0.0, 0.0, 300.0, 300.0, 0.0, 1.0, 0x4242, 0.1, 0.0,
        );
        let square_prims = dl.prims.len();
        dl.begin(1280.0, 720.0);
        draw_tile_dissolve_overlay(
            &mut text, &mut dl, &pal, 0.0, 0.0, 300.0, 300.0, 60.0, 1.0, 0x4242, 0.1, 0.0,
        );
        assert!(
            dl.prims.len() < square_prims,
            "rounded corner SDF should skip cells outside corner arcs"
        );

        // At progress >= 1.0, nothing should be emitted.
        let before = dl.prims.len();
        draw_tile_dissolve_overlay(
            &mut text, &mut dl, &pal, 10.0, 20.0, 120.0, 120.0, 12.0, 1.0, 0x9999, 0.5, 1.0,
        );
        assert_eq!(dl.prims.len(), before);

        // Pre-fill near dynamic budget: dissolve must never exceed shimmer_budget(dl).
        dl.begin(1280.0, 720.0);
        for _ in 0..(budget - 5) {
            dl.rect(0.0, 0.0, 2.0, 2.0, 0.0, 0xFFFF_FFFF);
        }
        draw_tile_dissolve_overlay(
            &mut text, &mut dl, &pal, 10.0, 20.0, 120.0, 120.0, 12.0, 1.0, 0x9999, 0.5, 0.25,
        );
        assert!(dl.prims.len() <= budget);
    }
}
