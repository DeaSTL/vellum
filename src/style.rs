//! Canonical editorial design tokens and reusable chrome drawing helpers
//! (modal scrim, modal card, text input field, ghost button, accented list row,
//! and unboxed inline tags).

use crate::input::TextInputState;
use crate::opacity::zone_tint;
use crate::prim::{DrawList, modulate_alpha, rgba};
use crate::text::{FontFace, TextEngine};
use crate::theme::{Palette, to_u32, with_alpha};

// Canonical editorial typography scale (logical px)
pub const FONT_TITLE: f32 = 14.0;
pub const FONT_BODY: f32 = 12.5;
pub const FONT_META: f32 = 11.0;
pub const FONT_MICRO: f32 = 10.0;

// Canonical corner-radius & chrome tokens (logical px)
pub const R_NONE: f32 = 0.0;
pub const R_SM: f32 = 4.0;
pub const R_MD: f32 = 6.0;
pub const BAR_H: f32 = 26.0;
pub const ACCENT_BAR_W: f32 = 2.0;

/// Computes a vertically centered text baseline inside a band `[y, y + h]`.
#[inline]
pub fn baseline_center(y: f32, h: f32, font_px: f32) -> f32 {
    y + h * 0.5 + font_px * 0.34
}

/// Draws a full-viewport modal backdrop scrim modulated by `scrim_alpha`.
pub fn draw_modal_scrim(dl: &mut DrawList, w: f32, h: f32, pal: &Palette, scrim_alpha: f32) {
    let base = if pal.light {
        rgba(18, 16, 14, 90)
    } else {
        rgba(0, 0, 0, 150)
    };
    let scrim = modulate_alpha(base, scrim_alpha.clamp(0.0, 1.0));
    if (scrim & 0xFF) > 0 {
        dl.rect(0.0, 0.0, w, h, R_NONE, scrim);
    }
}

/// Draws a floating editorial modal card with soft drop shadow and 1px hairline border.
#[allow(clippy::too_many_arguments)]
pub fn draw_modal_card(
    dl: &mut DrawList,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    scale: f32,
    pal: &Palette,
    overlays_alpha: f32,
) {
    let bdr = (1.0 * scale).max(1.0);
    let r = R_MD * scale;
    let alpha = overlays_alpha.clamp(0.0, 1.0);
    let shadow_a = if pal.light { 28 } else { 92 };
    dl.rect(
        x + 2.0 * scale,
        y + 4.0 * scale,
        w,
        h,
        r,
        modulate_alpha(rgba(0, 0, 0, shadow_a), alpha),
    );
    dl.rect_bordered(
        x,
        y,
        w,
        h,
        r,
        to_u32(with_alpha(pal.sec, alpha)),
        bdr,
        to_u32(pal.bdr),
    );
}

/// Draws a labeled single-line modal text input field with horizontal caret scrolling.
///
/// If `label` is non-empty, reserves a left label column (`76 * scale`) inside `rect`
/// before drawing the bordered text field; otherwise the input fills `rect`.
#[allow(clippy::too_many_arguments)]
pub fn draw_modal_input(
    dl: &mut DrawList,
    text: &mut TextEngine,
    pal: &Palette,
    rect: [f32; 4],
    scale: f32,
    label: &str,
    input: &TextInputState,
    placeholder: &str,
    focused: bool,
    overlays_alpha: f32,
) {
    let [x, y, w, h] = rect;
    let bdr = (1.0 * scale).max(1.0);
    let meta_px = FONT_META * scale;
    let body_px = FONT_BODY * scale;

    let (bx, bw) = if label.is_empty() {
        (x, w)
    } else {
        let lbl_col = (76.0 * scale).min(w * 0.4);
        text.draw_elided(
            dl,
            FontFace::Mono,
            meta_px,
            x,
            baseline_center(y, h, meta_px),
            (lbl_col - 4.0 * scale).max(16.0 * scale),
            to_u32(if focused { pal.fg } else { pal.mut_fg }),
            label,
        );
        (x + lbl_col, (w - lbl_col).max(40.0 * scale))
    };

    let alpha = overlays_alpha.clamp(0.0, 1.0);
    dl.rect_bordered(
        bx,
        y,
        bw,
        h,
        R_SM * scale,
        to_u32(with_alpha(pal.bg, alpha)),
        bdr,
        to_u32(if focused { pal.acc } else { pal.bdr }),
    );

    let inner_x = bx + 10.0 * scale;
    let inner_w = (bw - 20.0 * scale).max(16.0 * scale);
    let baseline = baseline_center(y, h, body_px);
    let caret_pad = (h * 0.2).max(4.0 * scale);
    let caret_w = (1.8 * scale).max(1.5);
    let caret_h = (h - caret_pad * 2.0).max(8.0 * scale);

    dl.push_clip(
        inner_x - 2.0 * scale,
        y + 1.0 * scale,
        inner_w + 4.0 * scale,
        (h - 2.0 * scale).max(1.0),
    );
    if input.is_empty() {
        if focused {
            dl.rect(
                inner_x,
                y + caret_pad,
                caret_w,
                caret_h,
                1.0 * scale,
                to_u32(pal.acc),
            );
            if !placeholder.is_empty() {
                text.draw_elided(
                    dl,
                    FontFace::Mono,
                    body_px,
                    inner_x + 4.0 * scale,
                    baseline,
                    (inner_w - 6.0 * scale).max(10.0 * scale),
                    to_u32(pal.ph),
                    placeholder,
                );
            }
        } else if !placeholder.is_empty() {
            text.draw_elided(
                dl,
                FontFace::Mono,
                body_px,
                inner_x,
                baseline,
                inner_w,
                to_u32(pal.ph),
                placeholder,
            );
        }
    } else if focused {
        let cursor_byte = input.cursor_byte();
        let before = &input.as_str()[..cursor_byte];
        let before_w = text.measure(FontFace::Mono, body_px, before);
        let scroll_x = (before_w - (inner_w - 16.0 * scale)).max(0.0);
        let draw_x = inner_x - scroll_x;
        text.draw_line(
            dl,
            FontFace::Mono,
            body_px,
            draw_x,
            baseline,
            inner_w + scroll_x,
            to_u32(pal.fg),
            input.as_str(),
        );
        let caret_x = (draw_x + before_w).clamp(inner_x, inner_x + inner_w - 2.0 * scale);
        dl.rect(
            caret_x,
            y + caret_pad,
            caret_w,
            caret_h,
            1.0 * scale,
            to_u32(pal.acc),
        );
    } else {
        text.draw_elided(
            dl,
            FontFace::Mono,
            body_px,
            inner_x,
            baseline,
            inner_w,
            to_u32(pal.fg),
            input.as_str(),
        );
    }
    dl.pop_clip();
}

/// Draws a restrained editorial button (solid accent when `primary`, ghost bordered otherwise).
#[allow(clippy::too_many_arguments)]
pub fn draw_ghost_button(
    dl: &mut DrawList,
    text: &mut TextEngine,
    pal: &Palette,
    rect: [f32; 4],
    scale: f32,
    label: &str,
    hovered: bool,
    primary: bool,
    zone_alpha: f32,
) {
    let [x, y, w, h] = rect;
    let bdr = (1.0 * scale).max(1.0);
    let font_px = FONT_META * scale;
    let face = if primary {
        FontFace::MonoBold
    } else {
        FontFace::Mono
    };

    let (fill, border, fg) = if primary {
        let fill_col = if hovered {
            with_alpha(pal.acc, 0.86)
        } else {
            pal.acc
        };
        (to_u32(fill_col), to_u32(pal.acc), to_u32(pal.acc_fg))
    } else {
        let fill_col = if hovered {
            zone_tint(pal.sel, zone_alpha)
        } else {
            with_alpha(pal.bg, zone_alpha.clamp(0.0, 1.0))
        };
        let fg_col = if hovered { pal.fg } else { pal.mut_fg };
        (to_u32(fill_col), to_u32(pal.bdr), to_u32(fg_col))
    };

    dl.rect_bordered(x, y, w, h, R_SM * scale, fill, bdr, border);
    let label_w = text.measure(face, font_px, label);
    let pad = 8.0 * scale;
    let max_w = (w - pad * 2.0).max(8.0 * scale);
    let tx = if label_w < max_w {
        x + (w - label_w) * 0.5
    } else {
        x + pad
    };
    text.draw_elided(
        dl,
        face,
        font_px,
        tx,
        baseline_center(y, h, font_px),
        max_w,
        fg,
        label,
    );
}

/// Draws a list row highlight background with a 2px left accent bar when selected.
#[allow(clippy::too_many_arguments)]
pub fn draw_list_row_bg(
    dl: &mut DrawList,
    rect: [f32; 4],
    scale: f32,
    pal: &Palette,
    selected: bool,
    hovered: bool,
    zone_alpha: f32,
) {
    if !selected && !hovered {
        return;
    }
    let [x, y, w, h] = rect;
    let base = if selected { pal.sel } else { pal.hov };
    dl.rect(
        x,
        y,
        w,
        h,
        R_SM * scale,
        to_u32(zone_tint(base, zone_alpha)),
    );
    if selected {
        let bar_w = (ACCENT_BAR_W * scale).max(2.0);
        let inset = (4.0 * scale).min(h * 0.25);
        dl.rect(
            x,
            y + inset,
            bar_w,
            (h - inset * 2.0).max(2.0),
            1.0 * scale,
            to_u32(pal.acc),
        );
    }
}

/// Draws a quiet unboxed typographic metadata tag (no pill box or border) and returns its width.
#[allow(clippy::too_many_arguments)]
pub fn draw_unboxed_tag(
    text: &mut TextEngine,
    dl: &mut DrawList,
    _pal: &Palette,
    x: f32,
    baseline_y: f32,
    font_px: f32,
    label: &str,
    color: [f32; 4],
) -> f32 {
    if label.is_empty() {
        return 0.0;
    }
    let w = text.measure(FontFace::MonoBold, font_px, label);
    text.draw_line(
        dl,
        FontFace::MonoBold,
        font_px,
        x,
        baseline_y,
        w + 4.0,
        to_u32(color),
        label,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::ThemeKind;

    #[test]
    fn style_helpers_emit_primitives_cleanly() {
        let mut dl = DrawList::new(1024);
        dl.begin(1280.0, 720.0);
        let mut text = TextEngine::new();
        let pal = ThemeKind::Atelier.palette();
        let input = TextInputState::new("hello vellum");

        draw_modal_scrim(&mut dl, 1280.0, 720.0, &pal, 0.85);
        let after_scrim = dl.prims.len();
        assert_eq!(after_scrim, 1);

        draw_modal_card(&mut dl, 300.0, 140.0, 680.0, 400.0, 1.0, &pal, 0.95);
        assert!(dl.prims.len() > after_scrim);

        let before_input = dl.prims.len();
        draw_modal_input(
            &mut dl,
            &mut text,
            &pal,
            [320.0, 200.0, 640.0, 30.0],
            1.0,
            "NAME",
            &input,
            "placeholder",
            true,
            0.95,
        );
        assert!(dl.prims.len() > before_input);

        let before_btn = dl.prims.len();
        draw_ghost_button(
            &mut dl,
            &mut text,
            &pal,
            [320.0, 250.0, 100.0, 28.0],
            1.0,
            "Save",
            true,
            true,
            0.9,
        );
        draw_ghost_button(
            &mut dl,
            &mut text,
            &pal,
            [430.0, 250.0, 100.0, 28.0],
            1.0,
            "Cancel",
            false,
            false,
            0.9,
        );
        assert!(dl.prims.len() > before_btn);

        let before_row = dl.prims.len();
        draw_list_row_bg(&mut dl, [20.0, 20.0, 240.0, 28.0], 1.0, &pal, true, false, 0.85);
        assert_eq!(dl.prims.len(), before_row + 2); // fill + 2px accent bar

        let tag_w = draw_unboxed_tag(
            &mut text,
            &mut dl,
            &pal,
            20.0,
            60.0,
            FONT_MICRO,
            "LIVE",
            pal.ok,
        );
        assert!(tag_w > 0.0);
    }
}
