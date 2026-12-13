//! Built-in restrained editorial palettes (Monolith, Atelier, Espresso, Paper)
//! with XDG state/config persistence parameterized by application name.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ThemeKind {
    #[default]
    Monolith,
    Atelier,
    Espresso,
    Paper,
}

impl ThemeKind {
    pub const ALL: [Self; 4] = [Self::Monolith, Self::Atelier, Self::Espresso, Self::Paper];

    pub const fn all() -> &'static [Self] {
        &Self::ALL
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Monolith => Self::Atelier,
            Self::Atelier => Self::Espresso,
            Self::Espresso => Self::Paper,
            Self::Paper => Self::Monolith,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Monolith => "Monolith",
            Self::Atelier => "Atelier",
            Self::Espresso => "Espresso",
            Self::Paper => "Paper",
        }
    }

    pub const fn id(self) -> &'static str {
        match self {
            Self::Monolith => "monolith",
            Self::Atelier => "atelier",
            Self::Espresso => "espresso",
            Self::Paper => "paper",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "monolith" | "noir" => Some(Self::Monolith),
            "atelier" | "amber" => Some(Self::Atelier),
            "espresso" | "brass" => Some(Self::Espresso),
            "paper" | "light" => Some(Self::Paper),
            _ => None,
        }
    }

    pub const fn is_light(self) -> bool {
        matches!(self, Self::Paper)
    }

    pub const fn palette(self) -> Palette {
        Palette::from_kind(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Palette {
    pub bg: [f32; 4],
    pub sec: [f32; 4],
    pub sel: [f32; 4],
    pub hov: [f32; 4],
    pub bdr: [f32; 4],
    pub fg: [f32; 4],
    pub mut_fg: [f32; 4],
    pub ph: [f32; 4],
    pub acc: [f32; 4],
    pub acc_fg: [f32; 4],
    pub ok: [f32; 4],
    pub err: [f32; 4],
    pub light: bool,
}

#[inline]
const fn hex_rgba(hex: u32) -> [f32; 4] {
    let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
    let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
    let b = (hex & 0xFF) as f32 / 255.0;
    [r, g, b, 1.0]
}

#[inline]
pub const fn with_alpha(color: [f32; 4], a: f32) -> [f32; 4] {
    [color[0], color[1], color[2], a]
}

#[inline]
pub fn to_u32(color: [f32; 4]) -> u32 {
    let ch = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    (ch(color[0]) << 24) | (ch(color[1]) << 16) | (ch(color[2]) << 8) | ch(color[3])
}

#[inline]
pub const fn to_rgb3(color: [f32; 4]) -> [f32; 3] {
    [color[0], color[1], color[2]]
}

impl Palette {
    pub const fn from_kind(kind: ThemeKind) -> Self {
        match kind {
            // Pure gallery monochrome: content owns the color.
            ThemeKind::Monolith => Self {
                bg: hex_rgba(0x0a0a0b),
                sec: hex_rgba(0x121214),
                sel: hex_rgba(0x1c1c1f),
                hov: hex_rgba(0x17171a),
                bdr: hex_rgba(0x28282c),
                fg: hex_rgba(0xf4f3ef),
                mut_fg: hex_rgba(0x92918e),
                ph: hex_rgba(0x5e5d5a),
                acc: hex_rgba(0xf0ede6),
                acc_fg: hex_rgba(0x0a0a0b),
                ok: hex_rgba(0x4ade80),
                err: hex_rgba(0xe56b5f),
                light: false,
            },
            // Warm anodized charcoal + Braun signal amber.
            ThemeKind::Atelier => Self {
                bg: hex_rgba(0x111214),
                sec: hex_rgba(0x17181c),
                sel: hex_rgba(0x202228),
                hov: hex_rgba(0x1c1e24),
                bdr: hex_rgba(0x2a2c33),
                fg: hex_rgba(0xeeece6),
                mut_fg: hex_rgba(0x98968f),
                ph: hex_rgba(0x666560),
                acc: hex_rgba(0xe87a35),
                acc_fg: hex_rgba(0x111214),
                ok: hex_rgba(0x4ade80),
                err: hex_rgba(0xe05d4e),
                light: false,
            },
            // Deep espresso + champagne brass.
            ThemeKind::Espresso => Self {
                bg: hex_rgba(0x0f0d0c),
                sec: hex_rgba(0x161311),
                sel: hex_rgba(0x221e1a),
                hov: hex_rgba(0x1d1a16),
                bdr: hex_rgba(0x2d2721),
                fg: hex_rgba(0xf2efe9),
                mut_fg: hex_rgba(0xa1988e),
                ph: hex_rgba(0x6d655d),
                acc: hex_rgba(0xd4a853),
                acc_fg: hex_rgba(0x0f0d0c),
                ok: hex_rgba(0x5fa876),
                err: hex_rgba(0xd65e4c),
                light: false,
            },
            // Warm Paper Light: cotton stock + kiln terracotta.
            ThemeKind::Paper => Self {
                bg: hex_rgba(0xf6f4ef),
                sec: hex_rgba(0xece8df),
                sel: hex_rgba(0xe1dcd0),
                hov: hex_rgba(0xe6e1d7),
                bdr: hex_rgba(0xd3cdc0),
                fg: hex_rgba(0x1b1917),
                mut_fg: hex_rgba(0x6b655c),
                ph: hex_rgba(0x7b7468),
                acc: hex_rgba(0xc85d1e),
                acc_fg: hex_rgba(0xffffff),
                ok: hex_rgba(0x2e7d52),
                err: hex_rgba(0xc44536),
                light: true,
            },
        }
    }
}

/// Returns `true` for achromatic monochrome dark palettes (i.e. `ThemeKind::Monolith`).
#[inline]
pub fn is_monochrome_palette(pal: &Palette) -> bool {
    !pal.light && (pal.acc[0] - pal.acc[2]).abs() < 0.08 && pal.acc[0] > 0.85
}

/// Builds reusable command-bar completion suggestions for `:theme <name>`.
pub fn complete_theme_args(typed_verb: &str, rest: &str) -> Vec<crate::cmdbar::Suggestion> {
    let q = rest.trim();
    let mut out = Vec::new();
    for kind in ThemeKind::ALL {
        let name = kind.name();
        let Some((score, indices)) = crate::cmdbar::fuzzy_match(q, name) else {
            continue;
        };
        let cmd = format!("{typed_verb} {name}");
        let mut sug = crate::cmdbar::Suggestion::new(name, cmd.clone(), "Switch color palette");
        sug.submit_text = Some(cmd);
        sug.match_indices = indices;
        sug.score = score;
        out.push(sug);
    }
    out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.label.cmp(&b.label)));
    out
}

fn state_theme_path(app_name: &str) -> Option<PathBuf> {
    dirs::state_dir()
        .or_else(dirs::data_local_dir)
        .map(|d| d.join(app_name).join("theme"))
}

fn config_path(app_name: &str) -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join(app_name).join("config.toml"))
}

/// Resolves the persisted theme for `app_name`:
/// `$XDG_STATE_HOME/<app>/theme` first, then `$XDG_CONFIG_HOME/<app>/config.toml`,
/// defaulting to `ThemeKind::Monolith`.
pub fn load_saved_theme(app_name: &str) -> ThemeKind {
    let state = state_theme_path(app_name);
    let cfg = config_path(app_name);
    load_saved_theme_from_paths(state.as_deref(), cfg.as_deref())
}

fn load_saved_theme_from_paths(state_path: Option<&Path>, cfg_path: Option<&Path>) -> ThemeKind {
    if let Some(path) = state_path
        && let Ok(text) = std::fs::read_to_string(path)
        && let Some(kind) = ThemeKind::from_name(&text)
    {
        return kind;
    }
    if let Some(path) = cfg_path
        && let Ok(text) = std::fs::read_to_string(path)
        && let Some(kind) = parse_theme_from_toml(&text)
    {
        return kind;
    }
    ThemeKind::Monolith
}

/// Persists `kind` to `$XDG_STATE_HOME/<app>/theme` and best-effort updates
/// `$XDG_CONFIG_HOME/<app>/config.toml` while preserving comments and sections.
pub fn save_theme(app_name: &str, kind: ThemeKind) -> io::Result<()> {
    let state_path = state_theme_path(app_name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no state directory"))?;
    if let Some(parent) = state_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&state_path, format!("{}\n", kind.id()))?;

    if let Some(cfg) = config_path(app_name) {
        let _ = save_theme_to_config(&cfg, kind);
    }
    Ok(())
}

fn save_theme_to_config(path: &Path, kind: ThemeKind) -> io::Result<()> {
    match std::fs::read_to_string(path) {
        Ok(existing) => {
            let updated = upsert_theme_in_toml(&existing, kind);
            let tmp_name = format!(
                ".{}.tmp.{}",
                path.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("config.toml"),
                std::process::id()
            );
            let tmp_path = path.with_file_name(tmp_name);
            std::fs::write(&tmp_path, updated)?;
            std::fs::rename(&tmp_path, path)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let content = format!("theme = \"{}\"\n", kind.id());
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(path)?;
                file.write_all(content.as_bytes())
            }
            #[cfg(not(unix))]
            {
                std::fs::write(path, content)
            }
        }
        Err(e) => Err(e),
    }
}

fn upsert_theme_in_toml(text: &str, kind: ThemeKind) -> String {
    let new_line = format!("theme = \"{}\"", kind.id());
    let mut out: Vec<String> = Vec::new();
    let mut in_root = true;
    let mut replaced = false;
    let mut insert_idx: Option<usize> = None;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if in_root && trimmed.starts_with('[') {
            in_root = false;
            if !replaced && insert_idx.is_none() {
                insert_idx = Some(out.len());
            }
        }
        if in_root
            && !trimmed.is_empty()
            && !trimmed.starts_with('#')
            && let Some((key, _)) = trimmed.split_once('=')
            && key.trim() == "theme"
        {
            if !replaced {
                out.push(new_line.clone());
                replaced = true;
            }
            continue;
        }
        out.push(raw_line.to_owned());
    }

    if !replaced {
        if let Some(idx) = insert_idx {
            let pos = if idx > 0 && out[idx - 1].trim().is_empty() {
                idx - 1
            } else {
                idx
            };
            out.insert(pos, new_line);
        } else {
            out.push(new_line);
        }
    }

    let mut result = out.join("\n");
    result.push('\n');
    result
}

fn parse_theme_from_toml(text: &str) -> Option<ThemeKind> {
    let mut in_root = true;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            in_root = false;
            continue;
        }
        if !in_root {
            continue;
        }
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "theme" {
            continue;
        }
        let val = val.trim();
        let unquoted = if let Some(rest) = val.strip_prefix('"') {
            rest.split('"').next()?
        } else if let Some(rest) = val.strip_prefix('\'') {
            rest.split('\'').next()?
        } else {
            val.split('#').next()?.trim()
        };
        if let Some(kind) = ThemeKind::from_name(unquoted) {
            return Some(kind);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theme_cycle_palette_hex_monochrome_and_completions() {
        assert_eq!(ThemeKind::Monolith.next(), ThemeKind::Atelier);
        assert_eq!(to_u32(ThemeKind::Monolith.palette().bg), 0x0a0a0bff);
        assert_eq!(to_u32(ThemeKind::Atelier.palette().acc), 0xe87a35ff);
        assert_eq!(to_u32(ThemeKind::Paper.palette().bg), 0xf6f4efff);
        assert_eq!(to_u32(ThemeKind::Paper.palette().ph), 0x7b7468ff);
        assert!(is_monochrome_palette(&ThemeKind::Monolith.palette()));
        assert!(!is_monochrome_palette(&ThemeKind::Atelier.palette()));
        assert!(!is_monochrome_palette(&ThemeKind::Paper.palette()));

        let sugs = complete_theme_args("theme", "at");
        assert_eq!(sugs.len(), 1);
        assert_eq!(sugs[0].label, "Atelier");
        assert_eq!(sugs[0].submit_text.as_deref(), Some("theme Atelier"));

        let src = "# comment\n[opacity]\ncontent = 0.80\n";
        let updated = upsert_theme_in_toml(src, ThemeKind::Espresso);
        assert!(updated.contains("# comment"));
        assert!(updated.contains("theme = \"espresso\""));
        assert_eq!(parse_theme_from_toml(&updated), Some(ThemeKind::Espresso));
    }
}
