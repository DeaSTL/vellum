//! Selective per-region surface transparency (`OpacityConfig`), presets,
//! command-bar argument parsing & completions, and comment-preserving TOML persistence.

use crate::cmdbar::{Suggestion, fuzzy_match, split_shell_tokens};
use crate::theme::with_alpha;
use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};

/// Per-region surface opacity (`0.0..=1.0`, default `1.0` = fully opaque).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpacityConfig {
    /// Primary content area (terminal pane, directory list, media library).
    pub content: f32,
    /// Left sidebar rail.
    pub rail: f32,
    /// Secondary pane (preview pane, playback queue, inspector).
    pub secondary: f32,
    /// Top window/view header strip.
    pub header: f32,
    /// Bottom 26px Vim statusline & command dock.
    pub bar: f32,
    /// Floating modals, drawers, and review cards.
    pub overlays: f32,
    /// Modal backdrop scrim multiplier (`1.0` = theme default dim, `0.0` = none).
    pub scrim: f32,
    /// Explicit ANSI/256/RGB terminal cell backgrounds (`1.0` keeps diff hunks crisp).
    pub cell_bg: f32,
    /// Multiplier applied to region backgrounds when the window loses compositor focus.
    pub unfocused: f32,
}

impl Default for OpacityConfig {
    fn default() -> Self {
        Self::solid()
    }
}

impl OpacityConfig {
    pub const ZONES: &'static [&'static str] = &[
        "content",
        "rail",
        "secondary",
        "header",
        "bar",
        "overlays",
        "scrim",
        "cell_bg",
        "unfocused",
    ];

    pub const PRESETS: &'static [&'static str] = &["solid", "content-only", "frosted", "glass"];

    pub const fn solid() -> Self {
        Self {
            content: 1.0,
            rail: 1.0,
            secondary: 1.0,
            header: 1.0,
            bar: 1.0,
            overlays: 1.0,
            scrim: 1.0,
            cell_bg: 1.0,
            unfocused: 1.0,
        }
    }

    pub fn preset(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "solid" | "opaque" | "reset" => Some(Self::solid()),
            "content-only" | "terminal-only" | "term-only" => Some(Self {
                content: 0.82,
                ..Self::solid()
            }),
            "frosted" => Some(Self {
                content: 0.82,
                rail: 0.90,
                secondary: 0.88,
                header: 0.92,
                bar: 0.94,
                overlays: 0.95,
                scrim: 0.85,
                cell_bg: 1.0,
                unfocused: 1.0,
            }),
            "glass" | "hud" => Some(Self {
                content: 0.72,
                rail: 0.78,
                secondary: 0.78,
                header: 0.82,
                bar: 0.86,
                overlays: 0.90,
                scrim: 0.70,
                cell_bg: 0.88,
                unfocused: 0.95,
            }),
            _ => None,
        }
    }

    /// Sets a named zone (or `"all"` for the 6 main surface regions) to `val` clamped to `0.0..=1.0`.
    pub fn set_zone(&mut self, zone: &str, val: f32) -> bool {
        if !val.is_finite() {
            return false;
        }
        let v = val.clamp(0.0, 1.0);
        match zone.trim().to_ascii_lowercase().as_str() {
            "content" | "terminal" | "term" | "pane" | "list" | "library" => self.content = v,
            "rail" | "sidebar" => self.rail = v,
            "secondary" | "preview" | "queue" => self.secondary = v,
            "header" | "top" => self.header = v,
            "bar" | "dock" | "status" => self.bar = v,
            "overlays" | "overlay" | "modals" | "modal" => self.overlays = v,
            "scrim" => self.scrim = v,
            "cell_bg" | "cell-bg" | "cells" => self.cell_bg = v,
            "unfocused" | "inactive" | "blur" => self.unfocused = v,
            "all" => {
                self.content = v;
                self.rail = v;
                self.secondary = v;
                self.header = v;
                self.bar = v;
                self.overlays = v;
            }
            _ => return false,
        }
        true
    }

    pub fn get_zone(&self, zone: &str) -> Option<f32> {
        match zone.trim().to_ascii_lowercase().as_str() {
            "content" | "terminal" | "term" | "pane" | "list" | "library" => Some(self.content),
            "rail" | "sidebar" => Some(self.rail),
            "secondary" | "preview" | "queue" => Some(self.secondary),
            "header" | "top" => Some(self.header),
            "bar" | "dock" | "status" => Some(self.bar),
            "overlays" | "overlay" | "modals" | "modal" => Some(self.overlays),
            "scrim" => Some(self.scrim),
            "cell_bg" | "cell-bg" | "cells" => Some(self.cell_bg),
            "unfocused" | "inactive" | "blur" => Some(self.unfocused),
            _ => None,
        }
    }

    /// Returns the effective opacity for a zone, applying `unfocused` when the window is unfocused.
    #[inline]
    pub fn effective(&self, zone_alpha: f32, focused: bool) -> f32 {
        let base = zone_alpha.clamp(0.0, 1.0);
        if focused {
            base
        } else {
            (base * self.unfocused.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        }
    }

    /// Formats a compact status summary for the requested zone names (preserving caller labels).
    pub fn summary_for(&self, zones: &[&str]) -> String {
        let mut out = String::new();
        for &zone in zones {
            let Some(val) = self.get_zone(zone) else {
                continue;
            };
            if !out.is_empty() {
                out.push(' ');
            }
            let _ = write!(out, "{zone}={val:.2}");
        }
        out
    }

    /// Compact summary across all canonical zones.
    pub fn summary(&self) -> String {
        self.summary_for(Self::ZONES)
    }
}

/// Modulates interactive row/button highlight alpha proportionally when the parent zone
/// is translucent while preserving subtle glass contrast.
#[inline]
pub fn zone_tint(color: [f32; 4], zone_alpha: f32) -> [f32; 4] {
    if zone_alpha < 0.999 {
        with_alpha(color, (color[3] * zone_alpha.clamp(0.0, 1.0)).max(0.22))
    } else {
        color
    }
}

/// Parses an opacity value from either `0.0..=1.0` float or `0..=100%` percentage string.
pub fn parse_opacity_value(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if let Some(pct_str) = trimmed.strip_suffix('%') {
        let pct: f32 = pct_str.trim().parse().ok()?;
        if !pct.is_finite() || !(0.0..=100.0).contains(&pct) {
            return None;
        }
        return Some((pct / 100.0).clamp(0.0, 1.0));
    }
    let val: f32 = trimmed.parse().ok()?;
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return None;
    }
    Some(val)
}

/// Parsed sub-action for `:opacity` / `:op` / `:alpha`.
#[derive(Debug, Clone, PartialEq)]
pub enum OpacityAction {
    Show,
    ShowZone(String),
    Preset(String),
    Set { zone: String, value: f32 },
}

/// Parses the argument tail after `:opacity` into an [`OpacityAction`].
pub fn parse_opacity_args(rest: &str) -> Result<OpacityAction, String> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Ok(OpacityAction::Show);
    }
    let parts = split_shell_tokens(trimmed);
    match parts.as_slice() {
        [] => Ok(OpacityAction::Show),
        [single] => {
            let arg = single.trim();
            let low = arg.to_ascii_lowercase();
            if OpacityConfig::preset(&low).is_some() {
                Ok(OpacityAction::Preset(low))
            } else if let Some(value) = parse_opacity_value(arg) {
                Ok(OpacityAction::Set {
                    zone: "all".to_owned(),
                    value,
                })
            } else if low == "all" {
                Ok(OpacityAction::Show)
            } else if OpacityConfig::solid().get_zone(&low).is_some() {
                Ok(OpacityAction::ShowZone(low))
            } else {
                Err(format!(
                    "unknown opacity preset or zone: {arg} (try :op frosted | :op content 0.80)"
                ))
            }
        }
        [zone_raw, val_raw] => {
            let zone = zone_raw.trim().to_ascii_lowercase();
            if zone != "all" && OpacityConfig::solid().get_zone(&zone).is_none() {
                return Err(format!(
                    "unknown opacity zone: {zone_raw} (zones: all, {})",
                    OpacityConfig::ZONES.join(", ")
                ));
            }
            match parse_opacity_value(val_raw) {
                Some(value) => Ok(OpacityAction::Set { zone, value }),
                None => Err(format!(
                    "invalid opacity value: {val_raw} (expected 0.0..=1.0 or 0..=100%)"
                )),
            }
        }
        _ => Err("usage: :opacity [preset|zone] [0.0..1.0|%]".to_owned()),
    }
}

fn zone_description(zone: &str) -> &'static str {
    match zone.trim().to_ascii_lowercase().as_str() {
        "all" => "All main surface regions",
        "content" => "Primary content surface",
        "terminal" | "term" | "pane" => "Terminal pane & welcome backdrop",
        "list" => "Directory listing pane",
        "library" => "Media library grid & list",
        "rail" | "sidebar" => "Left sidebar rail",
        "secondary" => "Secondary inspector pane",
        "preview" => "File preview pane",
        "queue" => "Playback queue pane",
        "header" | "top" => "Top header & banner",
        "bar" | "dock" | "status" => "Bottom status & command bar",
        "overlays" | "overlay" | "modals" | "modal" => "Floating modals & drawers",
        "scrim" => "Modal backdrop dim multiplier",
        "cell_bg" | "cell-bg" | "cells" => "Explicit ANSI/RGB cell backgrounds",
        "unfocused" | "inactive" | "blur" => "Multiplier when window unfocused",
        _ => "Surface opacity zone",
    }
}

/// Builds reusable command-bar completion suggestions for `:opacity` arguments using the
/// caller's app-specific `zones` list (e.g. `&["terminal", "rail", "header", "bar", ...]`).
pub fn complete_opacity_args(typed_verb: &str, rest: &str, zones: &[&str]) -> Vec<Suggestion> {
    let (prefix, cur_token, prior_tokens) = split_active_arg(rest);
    let mut out = Vec::new();

    if prior_tokens.is_empty() {
        const PRESET_ITEMS: &[(&str, &str)] = &[
            ("solid", "100% opaque everywhere"),
            ("content-only", "82% content, solid chrome"),
            ("frosted", "82% content · 90% rail · 92% hdr · 94% bar"),
            ("glass", "72% content · 78% rail · 82% hdr · 86% bar"),
        ];

        for (idx, (name, desc)) in PRESET_ITEMS.iter().enumerate() {
            let Some((score, indices)) = fuzzy_match(cur_token, name) else {
                continue;
            };
            let cmd = format!("{typed_verb} {name}");
            let mut sug = Suggestion::new(*name, cmd.clone(), *desc);
            sug.submit_text = Some(cmd);
            sug.badge = Some("PRE".to_owned());
            sug.match_indices = indices;
            sug.score = score
                + if cur_token.is_empty() {
                    20 - idx as i32
                } else {
                    0
                };
            out.push(sug);
        }

        let mut zone_list: Vec<&str> = Vec::with_capacity(zones.len() + 1);
        if !zones.iter().any(|z| z.eq_ignore_ascii_case("all")) {
            zone_list.push("all");
        }
        zone_list.extend_from_slice(zones);

        for (idx, &zone) in zone_list.iter().enumerate() {
            let Some((score, indices)) = fuzzy_match(cur_token, zone) else {
                continue;
            };
            let insert = format!("{typed_verb} {zone} ");
            let mut sug = Suggestion::new(zone, insert, zone_description(zone));
            sug.arg_hint = "<0.0..1.0|%>".to_owned();
            sug.badge = Some("ZON".to_owned());
            sug.match_indices = indices;
            sug.score = score
                + if cur_token.is_empty() {
                    10 - idx as i32
                } else {
                    0
                };
            out.push(sug);
        }
    } else if prior_tokens.len() == 1 {
        let first = prior_tokens[0].to_ascii_lowercase();
        if first == "all" || OpacityConfig::solid().get_zone(&first).is_some() {
            const VALUE_STOPS: &[(&str, &str)] = &[
                ("1.00", "100% — fully opaque"),
                ("0.95", "95% — subtle glass"),
                ("0.90", "90% — frosted chrome"),
                ("0.85", "85% — balanced translucent"),
                ("0.80", "80% — clear surface"),
                ("0.70", "70% — light HUD"),
                ("0.55", "55% — heavy see-through"),
            ];
            for (idx, (val, desc)) in VALUE_STOPS.iter().enumerate() {
                let Some((score, indices)) = fuzzy_match(cur_token, val) else {
                    continue;
                };
                let cmd = join_cmd(typed_verb, prefix, val);
                let mut sug = Suggestion::new(*val, cmd.clone(), *desc);
                sug.submit_text = Some(cmd);
                sug.match_indices = indices;
                sug.score = score + (VALUE_STOPS.len() - idx) as i32;
                out.push(sug);
            }
        }
    }

    out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
    out
}

fn split_active_arg(rest: &str) -> (&str, &str, Vec<String>) {
    if rest.ends_with(char::is_whitespace) {
        let prefix = rest.trim_end();
        let prior = split_shell_tokens(prefix);
        return (prefix, "", prior);
    }
    let mut quote: Option<char> = None;
    let mut last_ws: Option<(usize, usize)> = None;
    for (idx, ch) in rest.char_indices() {
        match quote {
            Some(q) if ch == q => quote = None,
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch.is_whitespace() => last_ws = Some((idx, ch.len_utf8())),
            Some(_) | None => {}
        }
    }
    match last_ws {
        Some((pos, ws_len)) => {
            let prefix = rest[..pos].trim_end();
            let cur = rest[pos + ws_len..].trim_start();
            (prefix, cur, split_shell_tokens(prefix))
        }
        None => ("", rest.trim_start(), Vec::new()),
    }
}

fn join_cmd(verb: &str, prefix: &str, arg: &str) -> String {
    if prefix.is_empty() {
        format!("{verb} {arg}")
    } else {
        format!("{verb} {prefix} {arg}")
    }
}

fn config_path(app_name: &str) -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join(app_name).join("config.toml"))
}

/// Loads `[opacity]` from `$XDG_CONFIG_HOME/<app_name>/config.toml`, falling back to solid.
pub fn load_opacity(app_name: &str) -> OpacityConfig {
    let Some(path) = config_path(app_name) else {
        return OpacityConfig::solid();
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return OpacityConfig::solid();
    };
    parse_opacity_from_toml(&text)
}

/// Atomically persists `[opacity]` into `$XDG_CONFIG_HOME/<app_name>/config.toml`
/// while preserving user comments and unrelated keys/sections.
pub fn save_opacity(app_name: &str, op: &OpacityConfig) -> io::Result<()> {
    let path = config_path(app_name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no config directory"))?;
    save_opacity_to(&path, op)
}

/// Atomically persists `[opacity]` into `path`, preserving existing comments and sections.
pub fn save_opacity_to(path: &Path, op: &OpacityConfig) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let existing = std::fs::read_to_string(path).unwrap_or_default();
    let updated = upsert_opacity_toml(&existing, op);
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("config.toml"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, updated)?;
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Parses the `[opacity]` table out of a TOML document. Unknown keys are ignored safely.
pub fn parse_opacity_from_toml(text: &str) -> OpacityConfig {
    let mut op = OpacityConfig::solid();
    let mut in_opacity = false;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let clean = strip_inline_comment(trimmed).trim();
        if clean.starts_with('[') && clean.ends_with(']') {
            in_opacity = clean == "[opacity]";
            continue;
        }
        if !in_opacity {
            continue;
        }
        let Some((raw_k, raw_v)) = clean.split_once('=') else {
            continue;
        };
        let key = raw_k.trim();
        let val_str = raw_v
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .trim();
        if let Some(val) = parse_opacity_value(val_str) {
            let _ = op.set_zone(key, val);
        }
    }
    op
}

/// Replaces or appends the `[opacity]` table in a TOML document without clobbering
/// user comments, root keys, `theme`, or other sections.
pub fn upsert_opacity_toml(existing: &str, op: &OpacityConfig) -> String {
    let mut block = String::with_capacity(200);
    let _ = writeln!(block, "[opacity]");
    let _ = writeln!(block, "content = {:.2}", op.content.clamp(0.0, 1.0));
    let _ = writeln!(block, "rail = {:.2}", op.rail.clamp(0.0, 1.0));
    let _ = writeln!(block, "secondary = {:.2}", op.secondary.clamp(0.0, 1.0));
    let _ = writeln!(block, "header = {:.2}", op.header.clamp(0.0, 1.0));
    let _ = writeln!(block, "bar = {:.2}", op.bar.clamp(0.0, 1.0));
    let _ = writeln!(block, "overlays = {:.2}", op.overlays.clamp(0.0, 1.0));
    let _ = writeln!(block, "scrim = {:.2}", op.scrim.clamp(0.0, 1.0));
    let _ = writeln!(block, "cell_bg = {:.2}", op.cell_bg.clamp(0.0, 1.0));
    let _ = writeln!(block, "unfocused = {:.2}", op.unfocused.clamp(0.0, 1.0));

    let lines: Vec<&str> = existing.lines().collect();
    let mut out = String::with_capacity(existing.len() + block.len() + 4);
    let mut i = 0usize;
    let mut replaced = false;

    while i < lines.len() {
        let header = strip_inline_comment(lines[i].trim()).trim();
        if header == "[opacity]" {
            out.push_str(&block);
            replaced = true;
            i += 1;
            while i < lines.len() {
                let next_hdr = strip_inline_comment(lines[i].trim()).trim();
                if next_hdr.starts_with('[') && next_hdr.ends_with(']') {
                    if !out.ends_with("\n\n") {
                        out.push('\n');
                    }
                    break;
                }
                i += 1;
            }
            continue;
        }
        out.push_str(lines[i]);
        out.push('\n');
        i += 1;
    }

    if !replaced {
        if !out.is_empty() && !out.ends_with("\n\n") {
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push('\n');
        }
        out.push_str(&block);
    }
    out
}

fn strip_inline_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_aliases_and_effective_opacity() {
        let mut op = OpacityConfig::preset("frosted").unwrap();
        assert!((op.content - 0.82).abs() < 1e-5);
        assert!((op.rail - 0.90).abs() < 1e-5);
        assert!((op.secondary - 0.88).abs() < 1e-5);

        assert!(op.set_zone("terminal", 0.75));
        assert!((op.get_zone("list").unwrap() - 0.75).abs() < 1e-5);
        assert!(op.set_zone("preview", 0.80));
        assert!((op.get_zone("queue").unwrap() - 0.80).abs() < 1e-5);
        assert!(op.set_zone("inactive", 0.90));
        assert!((op.effective(op.content, true) - 0.75).abs() < 1e-5);
        assert!((op.effective(op.content, false) - 0.675).abs() < 1e-4);
        assert!(!op.set_zone("nope", 0.5));
        assert!(!op.set_zone("content", f32::NAN));

        assert!(op.set_zone("all", 0.60));
        assert!((op.content - 0.60).abs() < 1e-5);
        assert!((op.secondary - 0.60).abs() < 1e-5);
        assert!((op.overlays - 0.60).abs() < 1e-5);
        assert_eq!(op.summary_for(&["terminal", "rail"]), "terminal=0.60 rail=0.60");
    }

    #[test]
    fn parses_opacity_values_and_command_args() {
        assert_eq!(parse_opacity_value("0.85"), Some(0.85));
        assert_eq!(parse_opacity_value("85%"), Some(0.85));
        assert_eq!(parse_opacity_value("100%"), Some(1.0));
        assert_eq!(parse_opacity_value("1.5"), None);
        assert_eq!(parse_opacity_value("120%"), None);
        assert_eq!(parse_opacity_value("-0.1"), None);

        assert_eq!(parse_opacity_args(""), Ok(OpacityAction::Show));
        assert_eq!(parse_opacity_args("all"), Ok(OpacityAction::Show));
        assert_eq!(
            parse_opacity_args("frosted"),
            Ok(OpacityAction::Preset("frosted".into()))
        );
        assert_eq!(
            parse_opacity_args("terminal-only"),
            Ok(OpacityAction::Preset("terminal-only".into()))
        );
        assert_eq!(
            parse_opacity_args("80%"),
            Ok(OpacityAction::Set {
                zone: "all".into(),
                value: 0.80,
            })
        );
        assert_eq!(
            parse_opacity_args("rail"),
            Ok(OpacityAction::ShowZone("rail".into()))
        );
        assert_eq!(
            parse_opacity_args("preview 90%"),
            Ok(OpacityAction::Set {
                zone: "preview".into(),
                value: 0.90,
            })
        );
        assert!(parse_opacity_args("bogus 0.5").is_err());
        assert!(parse_opacity_args("rail 2.0").is_err());
    }

    #[test]
    fn completes_opacity_presets_zones_and_values() {
        let zones = &["terminal", "rail", "header", "bar"];
        let first = complete_opacity_args("op", "", zones);
        assert!(first.iter().any(|s| s.label == "frosted" && s.badge.as_deref() == Some("PRE")));
        assert!(first.iter().any(|s| s.label == "all" && s.badge.as_deref() == Some("ZON")));
        assert!(first.iter().any(|s| s.label == "terminal" && s.insert == "op terminal "));

        let vals = complete_opacity_args("op", "terminal ", zones);
        assert!(vals.iter().any(|s| s.label == "0.80" && s.submit_text.as_deref() == Some("op terminal 0.80")));
    }

    #[test]
    fn toml_upsert_round_trip_preserves_comments_and_sections() {
        let src = r#"# User config
theme = "monolith"

[opacity]
terminal = 0.80 # legacy alias
rail = 90%
preview = 0.84
header = 0.92
bar = 0.94
overlays = 0.95
scrim = 0.85
cell_bg = 0.90
unfocused = 0.95

[other]
foo = "bar"
"#;
        let parsed = parse_opacity_from_toml(src);
        assert!((parsed.content - 0.80).abs() < 1e-5);
        assert!((parsed.rail - 0.90).abs() < 1e-5);
        assert!((parsed.secondary - 0.84).abs() < 1e-5);
        assert!((parsed.cell_bg - 0.90).abs() < 1e-5);

        let mut updated_cfg = OpacityConfig::preset("glass").unwrap();
        updated_cfg.set_zone("content", 0.77);
        let rewritten = upsert_opacity_toml(src, &updated_cfg);
        assert!(rewritten.contains("# User config"));
        assert!(rewritten.contains("theme = \"monolith\""));
        assert!(rewritten.contains("[other]\nfoo = \"bar\""));

        let reparsed = parse_opacity_from_toml(&rewritten);
        assert!((reparsed.content - 0.77).abs() < 1e-5);
        assert!((reparsed.rail - 0.78).abs() < 1e-5);
        assert!((reparsed.secondary - 0.78).abs() < 1e-5);
    }

    #[test]
    fn zone_tint_preserves_opaque_and_modulates_translucent() {
        let col = [0.2, 0.3, 0.4, 1.0];
        assert_eq!(zone_tint(col, 1.0), col);
        let mid = zone_tint(col, 0.5);
        assert!((mid[3] - 0.5).abs() < 1e-5);
        let floor = zone_tint(col, 0.05);
        assert!((floor[3] - 0.22).abs() < 1e-5);
    }
}
