//! Crisp 4×4-supersampled anti-aliased SDF rasterizer for 24×24 vector icons.
//!
//! Apps build icons from geometric primitives (`IconBuilder`) and cache the
//! resulting R8 alpha bitmaps directly inside `TextEngine`'s glyph atlas so
//! icons draw in the same single `vkCmdDraw` pass as text and tint cleanly.

use std::f32::consts::{PI, TAU};

pub const VIEWBOX: f32 = 24.0;
pub const DEFAULT_STROKE_W: f32 = 1.9;
const CUBIC_STEPS: usize = 12;

pub enum IconPrim {
    Line {
        a: (f32, f32),
        b: (f32, f32),
        half_w: f32,
        opacity: f32,
    },
    Polyline {
        pts: Vec<(f32, f32)>,
        closed: bool,
        half_w: f32,
        opacity: f32,
    },
    Circle {
        cx: f32,
        cy: f32,
        r: f32,
        filled: bool,
        half_w: f32,
        opacity: f32,
    },
    Arc {
        cx: f32,
        cy: f32,
        r: f32,
        mid: f32,
        half_sweep: f32,
        p0: (f32, f32),
        p1: (f32, f32),
        half_w: f32,
        opacity: f32,
    },
    RoundedRect {
        cx: f32,
        cy: f32,
        bx: f32,
        by: f32,
        rx: f32,
        filled: bool,
        half_w: f32,
        opacity: f32,
    },
    FilledPoly {
        pts: Vec<(f32, f32)>,
        pad: f32,
        opacity: f32,
    },
    FilledHalfDisk {
        cx: f32,
        cy: f32,
        r: f32,
        right: bool,
        opacity: f32,
    },
}

pub struct IconBuilder {
    prims: Vec<IconPrim>,
}

impl Default for IconBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl IconBuilder {
    pub fn new() -> Self {
        Self {
            prims: Vec::with_capacity(12),
        }
    }

    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32) {
        self.line_styled(x1, y1, x2, y2, DEFAULT_STROKE_W, 1.0);
    }

    pub fn line_styled(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, stroke_w: f32, opacity: f32) {
        self.prims.push(IconPrim::Line {
            a: (x1, y1),
            b: (x2, y2),
            half_w: stroke_w * 0.5,
            opacity,
        });
    }

    pub fn polyline(&mut self, pts: &[(f32, f32)], closed: bool) {
        self.polyline_styled(pts, closed, DEFAULT_STROKE_W, 1.0);
    }

    pub fn polyline_styled(
        &mut self,
        pts: &[(f32, f32)],
        closed: bool,
        stroke_w: f32,
        opacity: f32,
    ) {
        self.prims.push(IconPrim::Polyline {
            pts: pts.to_vec(),
            closed,
            half_w: stroke_w * 0.5,
            opacity,
        });
    }

    pub fn circle(&mut self, cx: f32, cy: f32, r: f32, filled: bool) {
        self.circle_styled(cx, cy, r, filled, DEFAULT_STROKE_W, 1.0);
    }

    pub fn circle_styled(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        filled: bool,
        stroke_w: f32,
        opacity: f32,
    ) {
        self.prims.push(IconPrim::Circle {
            cx,
            cy,
            r,
            filled,
            half_w: stroke_w * 0.5,
            opacity,
        });
    }

    pub fn arc(&mut self, cx: f32, cy: f32, r: f32, a0: f32, a1: f32) {
        self.arc_styled(cx, cy, r, a0, a1, DEFAULT_STROKE_W, 1.0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn arc_styled(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        a0: f32,
        a1: f32,
        stroke_w: f32,
        opacity: f32,
    ) {
        let mid = 0.5 * (a0 + a1);
        let half_sweep = 0.5 * (a1 - a0).abs();
        let p0 = (cx + r * a0.cos(), cy + r * a0.sin());
        let p1 = (cx + r * a1.cos(), cy + r * a1.sin());
        self.prims.push(IconPrim::Arc {
            cx,
            cy,
            r,
            mid,
            half_sweep,
            p0,
            p1,
            half_w: stroke_w * 0.5,
            opacity,
        });
    }

    pub fn rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32, rx: f32, filled: bool) {
        self.rounded_rect_styled(x, y, w, h, rx, filled, DEFAULT_STROKE_W, 1.0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rounded_rect_styled(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        rx: f32,
        filled: bool,
        stroke_w: f32,
        opacity: f32,
    ) {
        let r = rx.min(w * 0.5).min(h * 0.5);
        self.prims.push(IconPrim::RoundedRect {
            cx: x + w * 0.5,
            cy: y + h * 0.5,
            bx: w * 0.5 - r,
            by: h * 0.5 - r,
            rx: r,
            filled,
            half_w: stroke_w * 0.5,
            opacity,
        });
    }

    pub fn filled_poly(&mut self, pts: &[(f32, f32)], pad: f32) {
        self.filled_poly_styled(pts, pad, 1.0);
    }

    pub fn filled_poly_styled(&mut self, pts: &[(f32, f32)], pad: f32, opacity: f32) {
        self.prims.push(IconPrim::FilledPoly {
            pts: pts.to_vec(),
            pad,
            opacity,
        });
    }

    pub fn cubic(&mut self, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), p3: (f32, f32)) {
        let mut pts = Vec::with_capacity(CUBIC_STEPS + 1);
        for i in 0..=CUBIC_STEPS {
            let t = i as f32 / CUBIC_STEPS as f32;
            let u = 1.0 - t;
            let u2 = u * u;
            let t2 = t * t;
            let x = u2 * u * p0.0 + 3.0 * u2 * t * p1.0 + 3.0 * u * t2 * p2.0 + t2 * t * p3.0;
            let y = u2 * u * p0.1 + 3.0 * u2 * t * p1.1 + 3.0 * u * t2 * p2.1 + t2 * t * p3.1;
            pts.push((x, y));
        }
        self.prims.push(IconPrim::Polyline {
            pts,
            closed: false,
            half_w: DEFAULT_STROKE_W * 0.5,
            opacity: 1.0,
        });
    }

    pub fn filled_half_disk(&mut self, cx: f32, cy: f32, r: f32, right: bool) {
        self.prims.push(IconPrim::FilledHalfDisk {
            cx,
            cy,
            r,
            right,
            opacity: 1.0,
        });
    }

    pub fn finish(self) -> Vec<IconPrim> {
        self.prims
    }
}

#[inline]
fn dist_segment(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let px = p.0 - a.0;
    let py = p.1 - a.1;
    let bx = b.0 - a.0;
    let by = b.1 - a.1;
    let denom = bx * bx + by * by;
    let t = if denom > 1e-8 {
        ((px * bx + py * by) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (px - bx * t).hypot(py - by * t)
}

#[inline]
fn sd_polygon(p: (f32, f32), pts: &[(f32, f32)]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 1e6;
    }
    let mut min_d2 = f32::INFINITY;
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = pts[i];
        let b = pts[j];
        let ex = b.0 - a.0;
        let ey = b.1 - a.1;
        let wx = p.0 - a.0;
        let wy = p.1 - a.1;
        let denom = ex * ex + ey * ey;
        let t = if denom > 1e-8 {
            ((wx * ex + wy * ey) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = wx - ex * t;
        let dy = wy - ey * t;
        let d2 = dx * dx + dy * dy;
        if d2 < min_d2 {
            min_d2 = d2;
        }
        if (a.1 > p.1) != (b.1 > p.1) {
            let x_int = a.0 + (p.1 - a.1) * (b.0 - a.0) / (b.1 - a.1);
            if p.0 < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    let dist = min_d2.sqrt();
    if inside { -dist } else { dist }
}

#[inline]
fn sample_prim(p: (f32, f32), prim: &IconPrim) -> f32 {
    match prim {
        IconPrim::Line {
            a,
            b,
            half_w,
            opacity,
        } => {
            if dist_segment(p, *a, *b) <= *half_w {
                *opacity
            } else {
                0.0
            }
        }
        IconPrim::Polyline {
            pts,
            closed,
            half_w,
            opacity,
        } => {
            let n = pts.len();
            if n < 2 {
                return 0.0;
            }
            for i in 0..(n - 1) {
                if dist_segment(p, pts[i], pts[i + 1]) <= *half_w {
                    return *opacity;
                }
            }
            if *closed && dist_segment(p, pts[n - 1], pts[0]) <= *half_w {
                return *opacity;
            }
            0.0
        }
        IconPrim::Circle {
            cx,
            cy,
            r,
            filled,
            half_w,
            opacity,
        } => {
            let sd = (p.0 - cx).hypot(p.1 - cy) - r;
            let hit = if *filled {
                sd <= 0.0
            } else {
                sd.abs() <= *half_w
            };
            if hit { *opacity } else { 0.0 }
        }
        IconPrim::Arc {
            cx,
            cy,
            r,
            mid,
            half_sweep,
            p0,
            p1,
            half_w,
            opacity,
        } => {
            let vx = p.0 - cx;
            let vy = p.1 - cy;
            let ang = vy.atan2(vx);
            let da = (ang - mid + PI).rem_euclid(TAU) - PI;
            let d = if da.abs() <= *half_sweep {
                (vx.hypot(vy) - r).abs()
            } else {
                (p.0 - p0.0)
                    .hypot(p.1 - p0.1)
                    .min((p.0 - p1.0).hypot(p.1 - p1.1))
            };
            if d <= *half_w { *opacity } else { 0.0 }
        }
        IconPrim::RoundedRect {
            cx,
            cy,
            bx,
            by,
            rx,
            filled,
            half_w,
            opacity,
        } => {
            let qx = (p.0 - cx).abs() - bx;
            let qy = (p.1 - cy).abs() - by;
            let sd = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - rx;
            let hit = if *filled {
                sd <= 0.0
            } else {
                sd.abs() <= *half_w
            };
            if hit { *opacity } else { 0.0 }
        }
        IconPrim::FilledPoly { pts, pad, opacity } => {
            if sd_polygon(p, pts) <= *pad {
                *opacity
            } else {
                0.0
            }
        }
        IconPrim::FilledHalfDisk {
            cx,
            cy,
            r,
            right,
            opacity,
        } => {
            let side_ok = if *right { p.0 >= *cx } else { p.0 <= *cx };
            if side_ok && (p.0 - cx).hypot(p.1 - cy) <= *r {
                *opacity
            } else {
                0.0
            }
        }
    }
}

/// Rasterizes `prims` (authored in a `24×24` viewbox) at `size_px × size_px`
/// into an R8 alpha bitmap using 4×4 stratified supersampling.
pub fn rasterize_prims(prims: &[IconPrim], size_px: u16) -> Vec<u8> {
    let dim = size_px as usize;
    if dim == 0 {
        return Vec::new();
    }
    let mut out = vec![0u8; dim * dim];
    let scale = VIEWBOX / dim as f32;
    const SUB: [f32; 4] = [0.125, 0.375, 0.625, 0.875];

    for py in 0..dim {
        let row_off = py * dim;
        for px in 0..dim {
            let mut sum = 0.0f32;
            for &sy in &SUB {
                let vy = (py as f32 + sy) * scale;
                for &sx in &SUB {
                    let vx = (px as f32 + sx) * scale;
                    let mut alpha = 0.0f32;
                    for prim in prims {
                        let a = sample_prim((vx, vy), prim);
                        if a > alpha {
                            alpha = a;
                            if alpha >= 1.0 {
                                break;
                            }
                        }
                    }
                    sum += alpha;
                }
            }
            let cov = (sum * (1.0 / 16.0)).clamp(0.0, 1.0);
            out[row_off + px] = (cov * 255.0).round() as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rasterizes_basic_icon_primitives_with_antialiasing() {
        let mut b = IconBuilder::new();
        b.rounded_rect_styled(3.0, 3.0, 18.0, 18.0, 4.0, false, 1.6, 0.55);
        b.circle(12.0, 12.0, 3.0, true);
        let bmp = rasterize_prims(&b.finish(), 24);
        assert_eq!(bmp.len(), 24 * 24);
        assert!(bmp.contains(&255));
        assert!(bmp.iter().any(|&a| (100..=180).contains(&a)));
    }
}
