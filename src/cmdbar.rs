//! Reusable Vim-style command bar primitive (`:` Ex commands, `/` fuzzy jump, `>` prompts)
//! with subsequence fuzzy matching, inline ghost-text autosuggestions, per-mode command history,
//! unified 26px bottom dock chrome, and single-draw-call Vulkan SDF rendering.
//!
//! 100% domain-agnostic: host apps supply dynamic `Suggestion` items whenever
//! `CommandBar::handle_key` emits `CommandBarEvent::Changed`.

use crate::opacity::zone_tint;
use crate::prim::{DrawList, rgba};
use crate::style::{FONT_META, FONT_MICRO, R_NONE, baseline_center};
use crate::text::{FontFace, TextEngine};
use crate::theme::{Palette, to_u32, with_alpha};
use crate::wayland::{
    KEY_A, KEY_BACKSPACE, KEY_DELETE, KEY_DOWN, KEY_E, KEY_END, KEY_ENTER, KEY_ESC, KEY_HOME,
    KEY_KPENTER, KEY_LEFT, KEY_N, KEY_P, KEY_RIGHT, KEY_TAB, KEY_U, KEY_UP, KEY_W, Modifiers,
};

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const MAX_HISTORY: usize = 64;
const MAX_VISIBLE_SUGGESTIONS: usize = 8;
const DIR_CACHE_TTL: Duration = Duration::from_secs(2);
const DIR_CACHE_MAX_ENTRIES: usize = 256;

struct DirCacheEntry {
    fetched_at: Instant,
    dirs: Vec<(String, PathBuf)>,
}

static DIR_LIST_CACHE: OnceLock<Mutex<HashMap<PathBuf, DirCacheEntry>>> = OnceLock::new();

fn cached_subdirs(scan_dir: &Path) -> Vec<(String, PathBuf)> {
    let cache = DIR_LIST_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let now = Instant::now();
    if let Ok(guard) = cache.lock()
        && let Some(entry) = guard.get(scan_dir)
        && now.saturating_duration_since(entry.fetched_at) < DIR_CACHE_TTL
    {
        return entry.dirs.clone();
    }

    let Ok(entries) = std::fs::read_dir(scan_dir) else {
        return Vec::new();
    };
    let mut dirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        dirs.push((name, path));
    }

    if let Ok(mut guard) = cache.lock() {
        let inserted_at = Instant::now();
        if guard.len() >= DIR_CACHE_MAX_ENTRIES && !guard.contains_key(scan_dir) {
            guard.retain(|_, v| inserted_at.saturating_duration_since(v.fetched_at) < DIR_CACHE_TTL);
            if guard.len() >= DIR_CACHE_MAX_ENTRIES
                && let Some(oldest_key) = guard
                    .iter()
                    .min_by_key(|(_, v)| v.fetched_at)
                    .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        guard.insert(
            scan_dir.to_path_buf(),
            DirCacheEntry {
                fetched_at: inserted_at,
                dirs: dirs.clone(),
            },
        );
    }

    dirs
}

/// A single candidate in the command bar's completion drawer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suggestion {
    /// Primary text shown in the drawer (e.g. `spawn`, `rail-freight`, `Monolith`).
    pub label: String,
    /// Full input buffer text inserted when pressing `Tab` (e.g. `"spawn claude "`).
    pub insert: String,
    /// Optional command string executed directly on `Enter` when this row is highlighted.
    pub submit_text: Option<String>,
    /// Right-aligned description or metadata (e.g. `"Spawn a new agent session"`).
    pub detail: String,
    /// Optional ghost syntax hint shown after a trailing space (e.g. `"<tool> [--wt] [name]"`).
    pub arg_hint: String,
    /// Optional compact 2–4 char pill badge (`CL`, `AG`, `CMD`, `GRP`).
    pub badge: Option<String>,
    /// Optional RGBA tint for the badge border and text.
    pub badge_color: Option<u32>,
    /// Character indices inside `label` matched by `fuzzy_match` (highlighted in accent color).
    pub match_indices: Vec<usize>,
    /// Ranking score (higher is better).
    pub score: i32,
}

impl Suggestion {
    pub fn new(label: impl Into<String>, insert: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            insert: insert.into(),
            submit_text: None,
            detail: detail.into(),
            arg_hint: String::new(),
            badge: None,
            badge_color: None,
            match_indices: Vec::new(),
            score: 0,
        }
    }
}

/// Outcome of feeding a key event into `CommandBar`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandBarEvent {
    None,
    /// Input buffer changed; caller should refresh `suggestions` and call `refresh_ghost()`.
    Changed,
    /// Highlighted suggestion moved; caller should redraw.
    SelectionChanged,
    /// User pressed Enter; caller should execute the returned text.
    Submit(String),
    /// User pressed Escape; caller should close the command bar.
    Cancel,
}

/// Hit rectangles produced during `draw()` so the host app can wire pointer clicks/hover.
#[derive(Debug, Clone, Default)]
pub struct CommandBarLayout {
    pub bar_rect: [f32; 4],
    pub drawer_rect: Option<[f32; 4]>,
    /// `(rect, suggestion_index)` for each visible row in the completion drawer.
    pub row_rects: Vec<([f32; 4], usize)>,
}

/// Stateful Vim-style command bar with inline ghost suggestions and history.
#[derive(Debug, Clone)]
pub struct CommandBar {
    pub prefix: char,
    pub mode_label: String,
    pub placeholder: String,
    pub input: String,
    /// Character index (not byte index) of the caret within `input`.
    pub cursor: usize,
    pub suggestions: Vec<Suggestion>,
    pub selected: usize,
    pub scroll: usize,
    /// Dimmed inline autosuggestion suffix rendered right after `input`.
    pub ghost: String,
    /// True when `ghost` is a fillable completion (accepted by `→` / `Ctrl+E`),
    /// false when it is only a visual syntax hint (e.g. `<tool> [name]`).
    pub ghost_fillable: bool,
    /// True once the user explicitly navigated the completion drawer (`Up`/`Down`/`Ctrl+N`/`Ctrl+P`/`Tab`).
    pub user_picked: bool,
    /// True while cycling through `suggestions` with `Tab`/`Shift+Tab` (keeps current candidate list intact).
    cycling: bool,
    history: Vec<String>,
    history_bucket: String,
    history_buckets: HashMap<String, Vec<String>>,
    history_idx: Option<usize>,
    saved_draft: String,
}

impl CommandBar {
    pub fn new(prefix: char, mode_label: impl Into<String>, placeholder: impl Into<String>) -> Self {
        Self {
            prefix,
            mode_label: mode_label.into(),
            placeholder: placeholder.into(),
            input: String::new(),
            cursor: 0,
            suggestions: Vec::new(),
            selected: 0,
            scroll: 0,
            ghost: String::new(),
            ghost_fillable: false,
            user_picked: false,
            cycling: false,
            history: Vec::new(),
            history_bucket: prefix.to_string(),
            history_buckets: HashMap::new(),
            history_idx: None,
            saved_draft: String::new(),
        }
    }

    pub fn open(
        &mut self,
        prefix: char,
        mode_label: impl Into<String>,
        placeholder: impl Into<String>,
        initial: impl Into<String>,
    ) {
        self.prefix = prefix;
        self.mode_label = mode_label.into();
        self.placeholder = placeholder.into();
        self.input = initial.into();
        self.cursor = self.input.chars().count();
        self.suggestions.clear();
        self.selected = 0;
        self.scroll = 0;
        self.ghost.clear();
        self.ghost_fillable = false;
        self.user_picked = false;
        self.cycling = false;
        self.history_idx = None;
        self.saved_draft.clear();
    }

    pub fn set_suggestions(&mut self, suggestions: Vec<Suggestion>) {
        self.suggestions = suggestions;
        self.selected = 0;
        self.scroll = 0;
        self.user_picked = false;
        self.cycling = false;
        self.refresh_ghost();
    }

    pub fn push_history(&mut self, entry: &str) {
        let trimmed = entry.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("__session:")
            || trimmed.starts_with("__group:")
        {
            return;
        }
        self.history.retain(|h| h != trimmed);
        self.history.push(trimmed.to_owned());
        if self.history.len() > MAX_HISTORY {
            let overflow = self.history.len() - MAX_HISTORY;
            self.history.drain(0..overflow);
        }
    }

    pub fn history(&self) -> &[String] {
        &self.history
    }

    /// Replaces the internal history list for the active bucket, returning the previous history.
    /// Useful when a host app manages external persistence or separate histories per mode.
    pub fn replace_history(&mut self, history: Vec<String>) -> Vec<String> {
        self.history_idx = None;
        self.saved_draft.clear();
        std::mem::replace(&mut self.history, history)
    }

    /// Switches the active command history bucket (e.g. `":"`, `"/"`, `"g"`),
    /// stashing the current bucket's history and restoring the target bucket's isolated history.
    pub fn set_history_bucket(&mut self, bucket: &str) {
        if self.history_bucket == bucket {
            return;
        }
        let prev_bucket = std::mem::replace(&mut self.history_bucket, bucket.to_owned());
        let prev_history = std::mem::take(&mut self.history);
        self.history_buckets.insert(prev_bucket, prev_history);
        self.history = self.history_buckets.remove(bucket).unwrap_or_default();
        self.history_idx = None;
        self.saved_draft.clear();
    }

    /// Returns the name of the currently active history bucket.
    #[inline]
    pub fn history_bucket(&self) -> &str {
        &self.history_bucket
    }

    /// Returns the history slice for a specific bucket without changing the active bucket.
    pub fn history_for(&self, bucket: &str) -> &[String] {
        if self.history_bucket == bucket {
            &self.history
        } else {
            self.history_buckets
                .get(bucket)
                .map(Vec::as_slice)
                .unwrap_or(&[])
        }
    }

    /// Pastes text at the current caret position, normalizing `\r\n`, `\r`, `\n`, and `\t`
    /// into single spaces and stripping remaining control characters.
    pub fn paste(&mut self, text: &str) -> bool {
        let mut clean = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\r' {
                if chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                clean.push(' ');
            } else if matches!(ch, '\n' | '\t') {
                clean.push(' ');
            } else if !ch.is_control() {
                clean.push(ch);
            }
        }
        if clean.is_empty() {
            return false;
        }
        let pos = char_to_byte_idx(&self.input, self.cursor);
        self.input.insert_str(pos, &clean);
        self.cursor += clean.chars().count();
        self.history_idx = None;
        self.cycling = false;
        self.refresh_ghost();
        true
    }

    /// Inserts arbitrary text (e.g. from clipboard paste) at the current caret position.
    /// Newlines and tabs are collapsed to spaces and control characters are stripped.
    pub fn insert_text(&mut self, s: &str) -> bool {
        self.paste(s)
    }

    /// Recomputes the dimmed inline ghost text shown after the cursor.
    pub fn refresh_ghost(&mut self) {
        self.ghost.clear();
        self.ghost_fillable = false;

        let char_len = self.input.chars().count();
        if self.cursor != char_len || self.input.is_empty() {
            return;
        }

        let input_lower = self.input.to_ascii_lowercase();

        // 1. Prefer the currently selected completion if it cleanly extends `input`.
        if let Some(sel) = self.suggestions.get(self.selected) {
            if sel.insert.len() > self.input.len()
                && sel.insert.to_ascii_lowercase().starts_with(&input_lower)
                && sel.insert.is_char_boundary(self.input.len())
            {
                self.ghost = sel.insert[self.input.len()..].to_owned();
                self.ghost_fillable = true;
                return;
            }
            if !sel.arg_hint.is_empty() && self.input.ends_with(' ') {
                self.ghost = sel.arg_hint.clone();
                self.ghost_fillable = false;
                return;
            }
        }

        // 2. Otherwise check most recent matching command history entry.
        for h in self.history.iter().rev() {
            if h.len() > self.input.len()
                && h.to_ascii_lowercase().starts_with(&input_lower)
                && h.is_char_boundary(self.input.len())
            {
                self.ghost = h[self.input.len()..].to_owned();
                self.ghost_fillable = true;
                return;
            }
        }
    }

    pub fn handle_key(
        &mut self,
        keycode: u32,
        mods: Modifiers,
        text: Option<char>,
    ) -> CommandBarEvent {
        if keycode == KEY_ESC {
            return CommandBarEvent::Cancel;
        }

        if matches!(keycode, KEY_ENTER | KEY_KPENTER) {
            let cmd = if let Some(sel) = self.suggestions.get(self.selected) {
                if let Some(sub) = &sel.submit_text {
                    sub.clone()
                } else if self.user_picked {
                    sel.insert.clone()
                } else {
                    self.input.clone()
                }
            } else {
                self.input.clone()
            };
            let trimmed = cmd.trim().to_owned();
            if !trimmed.is_empty() {
                self.push_history(&trimmed);
            }
            return CommandBarEvent::Submit(trimmed);
        }

        // Ctrl editing chords (Vim / readline conventions)
        if mods.ctrl && !mods.alt {
            match keycode {
                KEY_A => {
                    self.cursor = 0;
                    self.cycling = false;
                    self.refresh_ghost();
                    return CommandBarEvent::SelectionChanged;
                }
                KEY_E => {
                    let len = self.input.chars().count();
                    if self.cursor == len {
                        if self.cycling {
                            self.cycling = false;
                            return CommandBarEvent::Changed;
                        }
                        if self.ghost_fillable && !self.ghost.is_empty() {
                            let g = std::mem::take(&mut self.ghost);
                            self.input.push_str(&g);
                            self.cursor = self.input.chars().count();
                            self.ghost_fillable = false;
                            self.history_idx = None;
                            return CommandBarEvent::Changed;
                        }
                    }
                    self.cursor = len;
                    self.cycling = false;
                    self.refresh_ghost();
                    return CommandBarEvent::SelectionChanged;
                }
                KEY_U => {
                    let byte_pos = char_to_byte_idx(&self.input, self.cursor);
                    if byte_pos > 0 {
                        self.input.drain(0..byte_pos);
                        self.cursor = 0;
                        self.history_idx = None;
                        self.cycling = false;
                        return CommandBarEvent::Changed;
                    }
                    return CommandBarEvent::None;
                }
                KEY_W => {
                    if self.delete_prev_word() {
                        self.history_idx = None;
                        self.cycling = false;
                        return CommandBarEvent::Changed;
                    }
                    return CommandBarEvent::None;
                }
                KEY_N => {
                    return self.step_selection_from_nav(1);
                }
                KEY_P => {
                    return self.step_selection_from_nav(-1);
                }
                _ => return CommandBarEvent::None,
            }
        }

        match keycode {
            KEY_TAB => {
                if self.suggestions.is_empty() {
                    return CommandBarEvent::None;
                }
                // Single suggestion: insert immediately and trigger Changed so multi-stage
                // completions (e.g. `:sp<Tab>` -> `spawn ` -> tool list) advance automatically.
                if self.suggestions.len() == 1 {
                    self.user_picked = true;
                    self.cycling = false;
                    if let Some(sel) = self.suggestions.first()
                        && sel.insert != self.input
                    {
                        self.input = sel.insert.clone();
                        self.cursor = self.input.chars().count();
                        self.history_idx = None;
                        return CommandBarEvent::Changed;
                    }
                    return CommandBarEvent::SelectionChanged;
                }
                // Multiple suggestions: cycle through the existing drawer list without
                // clobbering `self.suggestions` on each Tab/Shift+Tab press.
                let dir = if mods.shift { -1 } else { 1 };
                if self.cycling {
                    let _ = self.step_selection(dir);
                } else {
                    if !self.user_picked && mods.shift {
                        let _ = self.step_selection(-1);
                    } else {
                        self.user_picked = true;
                    }
                    self.cycling = true;
                }
                if let Some(sel) = self.suggestions.get(self.selected) {
                    self.input = sel.insert.clone();
                    self.cursor = self.input.chars().count();
                    self.history_idx = None;
                    self.refresh_ghost();
                }
                CommandBarEvent::SelectionChanged
            }
            KEY_DOWN => {
                if self.history_idx.is_some() {
                    self.cycling = false;
                    return self.step_history(1);
                }
                if !self.suggestions.is_empty() {
                    return self.step_selection_from_nav(1);
                }
                self.cycling = false;
                CommandBarEvent::None
            }
            KEY_UP => {
                if (self.input.is_empty() && !self.user_picked && !self.history.is_empty())
                    || self.history_idx.is_some()
                {
                    self.cycling = false;
                    return self.step_history(-1);
                }
                if !self.suggestions.is_empty() {
                    return self.step_selection_from_nav(-1);
                }
                self.cycling = false;
                if !self.history.is_empty() {
                    return self.step_history(-1);
                }
                CommandBarEvent::None
            }
            KEY_LEFT => {
                self.cycling = false;
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.refresh_ghost();
                    return CommandBarEvent::SelectionChanged;
                }
                CommandBarEvent::None
            }
            KEY_RIGHT => {
                let len = self.input.chars().count();
                if self.cursor < len {
                    self.cursor += 1;
                    self.cycling = false;
                    self.refresh_ghost();
                    return CommandBarEvent::SelectionChanged;
                }
                if self.cycling {
                    self.cycling = false;
                    return CommandBarEvent::Changed;
                }
                if self.ghost_fillable && !self.ghost.is_empty() {
                    let g = std::mem::take(&mut self.ghost);
                    self.input.push_str(&g);
                    self.cursor = self.input.chars().count();
                    self.ghost_fillable = false;
                    self.history_idx = None;
                    return CommandBarEvent::Changed;
                }
                CommandBarEvent::None
            }
            KEY_HOME => {
                self.cursor = 0;
                self.cycling = false;
                self.refresh_ghost();
                CommandBarEvent::SelectionChanged
            }
            KEY_END => {
                self.cursor = self.input.chars().count();
                self.cycling = false;
                self.refresh_ghost();
                CommandBarEvent::SelectionChanged
            }
            KEY_BACKSPACE => {
                self.cycling = false;
                if self.cursor > 0 {
                    let end = char_to_byte_idx(&self.input, self.cursor);
                    let start = char_to_byte_idx(&self.input, self.cursor - 1);
                    self.input.drain(start..end);
                    self.cursor -= 1;
                    self.history_idx = None;
                    return CommandBarEvent::Changed;
                }
                CommandBarEvent::None
            }
            KEY_DELETE => {
                self.cycling = false;
                let len = self.input.chars().count();
                if self.cursor < len {
                    let start = char_to_byte_idx(&self.input, self.cursor);
                    let end = char_to_byte_idx(&self.input, self.cursor + 1);
                    self.input.drain(start..end);
                    self.history_idx = None;
                    return CommandBarEvent::Changed;
                }
                CommandBarEvent::None
            }
            _ => {
                if let Some(ch) = text
                    && !ch.is_control()
                {
                    self.cycling = false;
                    let pos = char_to_byte_idx(&self.input, self.cursor);
                    self.input.insert(pos, ch);
                    self.cursor += 1;
                    self.history_idx = None;
                    return CommandBarEvent::Changed;
                }
                CommandBarEvent::None
            }
        }
    }

    pub fn scroll_suggestions(&mut self, delta: isize) {
        if self.suggestions.is_empty() {
            return;
        }
        let max_s = self.suggestions.len().saturating_sub(MAX_VISIBLE_SUGGESTIONS);
        self.scroll = (self.scroll as isize + delta).clamp(0, max_s as isize) as usize;
    }

    pub fn select_and_submit(&mut self, idx: usize) -> Option<String> {
        let sel = self.suggestions.get(idx)?;
        let out = sel
            .submit_text
            .clone()
            .unwrap_or_else(|| sel.insert.clone());
        let trimmed = out.trim().to_owned();
        if !trimmed.is_empty() {
            self.push_history(&trimmed);
        }
        Some(trimmed)
    }

    fn step_selection_from_nav(&mut self, delta: isize) -> CommandBarEvent {
        let was_cycling = self.cycling;
        self.cycling = false;
        let ev = self.step_selection(delta);
        if was_cycling
            && let Some(sel) = self.suggestions.get(self.selected)
        {
            self.input = sel.insert.clone();
            self.cursor = self.input.chars().count();
            self.history_idx = None;
            self.refresh_ghost();
        }
        ev
    }

    fn step_selection(&mut self, delta: isize) -> CommandBarEvent {
        let len = self.suggestions.len();
        if len == 0 {
            return CommandBarEvent::None;
        }
        self.user_picked = true;
        self.selected = ((self.selected as isize + delta).rem_euclid(len as isize)) as usize;
        if self.selected < self.scroll {
            self.scroll = self.selected;
        } else if self.selected >= self.scroll + MAX_VISIBLE_SUGGESTIONS {
            self.scroll = self.selected + 1 - MAX_VISIBLE_SUGGESTIONS;
        }
        self.refresh_ghost();
        CommandBarEvent::SelectionChanged
    }

    fn step_history(&mut self, delta: isize) -> CommandBarEvent {
        if self.history.is_empty() {
            return CommandBarEvent::None;
        }
        match self.history_idx {
            None if delta < 0 => {
                self.saved_draft = self.input.clone();
                let idx = self.history.len() - 1;
                self.history_idx = Some(idx);
                self.input = self.history[idx].clone();
                self.cursor = self.input.chars().count();
                CommandBarEvent::Changed
            }
            Some(idx) => {
                let next = idx as isize + delta;
                if next < 0 {
                    return CommandBarEvent::None;
                }
                if next as usize >= self.history.len() {
                    self.history_idx = None;
                    self.input = std::mem::take(&mut self.saved_draft);
                    self.cursor = self.input.chars().count();
                    return CommandBarEvent::Changed;
                }
                let next_u = next as usize;
                self.history_idx = Some(next_u);
                self.input = self.history[next_u].clone();
                self.cursor = self.input.chars().count();
                CommandBarEvent::Changed
            }
            None => CommandBarEvent::None,
        }
    }

    fn delete_prev_word(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let chars: Vec<char> = self.input.chars().collect();
        let mut i = self.cursor.min(chars.len());
        while i > 0 && chars[i - 1].is_whitespace() {
            i -= 1;
        }
        while i > 0 && !chars[i - 1].is_whitespace() {
            i -= 1;
        }
        let start = char_to_byte_idx(&self.input, i);
        let end = char_to_byte_idx(&self.input, self.cursor);
        self.input.drain(start..end);
        self.cursor = i;
        true
    }

    /// Renders the command bar docked permanently into a dedicated Vim bottom strip (`cmdheight=1`).
    ///
    /// - When `active == false`: renders either `idle_echo` (`(tag, message, is_error)`) or a subtle
    ///   clickable prompt cue (`idle_hint`).
    /// - When `active == true`: activates the command line in-place with prefix, caret, inline ghost
    ///   completion, and an upward-growing fuzzy completion drawer anchored at `drawer_bottom_y`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_docked(
        &self,
        text: &mut TextEngine,
        dl: &mut DrawList,
        pal: &Palette,
        bar_rect: [f32; 4],
        drawer_bottom_y: f32,
        s: f32,
        active: bool,
        idle_echo: Option<(&str, &str, bool)>,
        idle_hint: &str,
        hovered_row: Option<usize>,
    ) -> CommandBarLayout {
        let mut layout = CommandBarLayout {
            bar_rect,
            drawer_rect: None,
            row_rects: Vec::new(),
        };
        let [bx, by, bw, bh] = bar_rect;
        let bdr = (1.0 * s).max(1.0);

        // Flush bottom command line background
        dl.rect(bx, by, bw, bh, 0.0, to_u32(pal.bg));
        dl.rect(bx, by, bw, bdr, 0.0, to_u32(pal.bdr));

        if !active {
            let baseline = by + bh * 0.5 + 11.5 * s * 0.34;
            if let Some((tag, detail, is_err)) = idle_echo {
                let tag_col = if is_err { to_u32(pal.err) } else { to_u32(pal.fg) };
                let bracket = format!("[{tag}]");
                let tw = text.draw_line(
                    dl,
                    FontFace::MonoBold,
                    10.5 * s,
                    bx + 10.0 * s,
                    baseline,
                    120.0 * s,
                    tag_col,
                    &bracket,
                );
                text.draw_elided(
                    dl,
                    FontFace::Mono,
                    11.5 * s,
                    bx + 10.0 * s + tw + 8.0 * s,
                    baseline,
                    (bw - tw - 28.0 * s).max(40.0 * s),
                    to_u32(if is_err { pal.err } else { pal.fg }),
                    detail,
                );
            } else {
                let cw = text.draw_line(
                    dl,
                    FontFace::MonoBold,
                    11.5 * s,
                    bx + 10.0 * s,
                    baseline,
                    14.0 * s,
                    to_u32(with_alpha(pal.mut_fg, 0.72)),
                    ":",
                );
                text.draw_elided(
                    dl,
                    FontFace::Mono,
                    10.5 * s,
                    bx + 10.0 * s + cw + 6.0 * s,
                    baseline,
                    (bw - cw - 28.0 * s).max(40.0 * s),
                    to_u32(with_alpha(pal.mut_fg, 0.78)),
                    idle_hint,
                );
            }
            return layout;
        }

        // Active command bar: 2px accent left rail indicator + upward completion drawer
        dl.rect(bx, by, (2.0 * s).max(2.0), bh, 0.0, to_u32(pal.acc));

        let drawer_margin = (8.0 * s).min(bw * 0.02);
        let drawer_w = (bw - drawer_margin * 2.0).max(240.0 * s);
        let drawer_x = bx + drawer_margin;
        self.draw_drawer(
            text,
            dl,
            pal,
            drawer_x,
            drawer_w,
            drawer_bottom_y - 4.0 * s,
            s,
            hovered_row,
            &mut layout,
        );

        let pref_x = bx + 11.0 * s;
        self.draw_input_strip(
            text,
            dl,
            pal,
            bx,
            by,
            bw,
            bh,
            pref_x,
            11.5 * s,
            s,
            bdr,
        );

        layout
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_drawer(
        &self,
        text: &mut TextEngine,
        dl: &mut DrawList,
        pal: &Palette,
        bar_x: f32,
        bar_w: f32,
        bottom_y: f32,
        s: f32,
        hovered_row: Option<usize>,
        layout: &mut CommandBarLayout,
    ) {
        let bdr = (1.0 * s).max(1.0);
        let vis_count = self.suggestions.len().min(MAX_VISIBLE_SUGGESTIONS);
        if vis_count == 0 {
            return;
        }
        let row_h = 28.0 * s;
        let pad_v = 5.0 * s;
        let drawer_h = vis_count as f32 * row_h + pad_v * 2.0;
        let drawer_y = (bottom_y - drawer_h).max(10.0 * s);
        let actual_h = (bottom_y - drawer_y).max(row_h);
        layout.drawer_rect = Some([bar_x, drawer_y, bar_w, actual_h]);

        dl.rect(
            bar_x + 2.0 * s,
            drawer_y + 3.0 * s,
            bar_w,
            actual_h,
            6.0 * s,
            rgba(0, 0, 0, if pal.light { 30 } else { 95 }),
        );
        dl.rect_bordered(
            bar_x,
            drawer_y,
            bar_w,
            actual_h,
            6.0 * s,
            to_u32(pal.sec),
            bdr,
            to_u32(pal.bdr),
        );

        let start = self
            .scroll
            .min(self.suggestions.len().saturating_sub(vis_count));
        let end = (start + vis_count).min(self.suggestions.len());

        let has_overflow = self.suggestions.len() > vis_count;
        let sb_reserve = if has_overflow { 6.0 * s } else { 0.0 };
        let monochrome_acc = color_dist_sq(pal.acc, pal.fg) < 0.04;
        let match_bg = monochrome_acc.then(|| to_u32(with_alpha(pal.acc, 0.16)));
        let match_underline = monochrome_acc.then(|| to_u32(with_alpha(pal.acc, 0.85)));

        dl.push_clip(
            bar_x + 2.0 * s,
            drawer_y + 2.0 * s,
            bar_w - 4.0 * s,
            actual_h - 4.0 * s,
        );
        for (slot, idx) in (start..end).enumerate() {
            let item = &self.suggestions[idx];
            let ry = drawer_y + pad_v + slot as f32 * row_h;
            let row_rect = [
                bar_x + 6.0 * s,
                ry,
                bar_w - 12.0 * s - sb_reserve,
                row_h - 2.0 * s,
            ];
            let is_sel = idx == self.selected;
            let is_hov = hovered_row == Some(idx);

            if is_sel || is_hov {
                dl.rect(
                    row_rect[0],
                    row_rect[1],
                    row_rect[2],
                    row_rect[3],
                    4.0 * s,
                    to_u32(if is_sel { pal.sel } else { pal.hov }),
                );
            }
            if is_sel {
                dl.rect(
                    row_rect[0],
                    row_rect[1] + 4.0 * s,
                    (2.0 * s).max(2.0),
                    row_rect[3] - 8.0 * s,
                    1.0 * s,
                    to_u32(pal.acc),
                );
            }

            let mut lx = row_rect[0] + 10.0 * s;
            let baseline = row_rect[1] + row_rect[3] * 0.5 + 11.5 * s * 0.34;

            if let Some(badge) = item.badge.as_deref().filter(|b| !b.is_empty()) {
                let bw = text
                    .measure(FontFace::MonoBold, 10.5 * s, badge)
                    .max(22.0 * s);
                let bcol = item.badge_color.unwrap_or_else(|| to_u32(pal.mut_fg));
                text.draw_line(
                    dl,
                    FontFace::MonoBold,
                    10.5 * s,
                    lx,
                    baseline,
                    bw + 4.0 * s,
                    bcol,
                    badge,
                );
                lx += bw + 8.0 * s;
            }

            let detail_max_w = (row_rect[2] * 0.46).max(80.0 * s);
            let detail_w = if item.detail.is_empty() {
                0.0
            } else {
                text.measure(FontFace::Mono, 10.5 * s, &item.detail)
                    .min(detail_max_w)
            };
            if detail_w > 0.0 {
                text.draw_elided(
                    dl,
                    FontFace::Mono,
                    10.5 * s,
                    row_rect[0] + row_rect[2] - detail_w - 10.0 * s,
                    baseline,
                    detail_w + 4.0 * s,
                    to_u32(pal.mut_fg),
                    &item.detail,
                );
            }

            let label_max_w =
                (row_rect[2] - (lx - row_rect[0]) - detail_w - 22.0 * s).max(60.0 * s);
            draw_highlighted_label(
                text,
                dl,
                FontFace::Mono,
                FontFace::MonoBold,
                11.5 * s,
                s,
                lx,
                baseline,
                label_max_w,
                to_u32(pal.fg),
                to_u32(pal.acc),
                match_bg,
                match_underline,
                &item.label,
                &item.match_indices,
            );

            layout.row_rects.push((row_rect, idx));
        }

        if has_overflow {
            let track_x = bar_x + bar_w - 5.5 * s;
            let track_y = drawer_y + pad_v;
            let track_h = (actual_h - pad_v * 2.0).max(1.0);
            let total = self.suggestions.len() as f32;
            let thumb_h = (track_h * (vis_count as f32 / total))
                .max(16.0 * s)
                .min(track_h);
            let max_s = (self.suggestions.len().saturating_sub(vis_count)).max(1) as f32;
            let frac = (start as f32 / max_s).clamp(0.0, 1.0);
            let thumb_y = track_y + frac * (track_h - thumb_h);
            dl.rect(
                track_x,
                track_y,
                2.5 * s,
                track_h,
                1.25 * s,
                to_u32(with_alpha(pal.bdr, 0.45)),
            );
            dl.rect(
                track_x,
                thumb_y,
                2.5 * s,
                thumb_h,
                1.25 * s,
                to_u32(with_alpha(pal.mut_fg, 0.65)),
            );
        }
        dl.pop_clip();
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_input_strip(
        &self,
        text: &mut TextEngine,
        dl: &mut DrawList,
        pal: &Palette,
        bar_x: f32,
        bar_y: f32,
        bar_w: f32,
        bar_h: f32,
        pref_x: f32,
        font_px: f32,
        s: f32,
        _bdr: f32,
    ) {
        let baseline = bar_y + bar_h * 0.5 + font_px * 0.34;
        let mut pref_buf = [0u8; 4];
        let pref_str = self.prefix.encode_utf8(&mut pref_buf);
        let pref_w = text.draw_line(
            dl,
            FontFace::MonoBold,
            font_px,
            pref_x,
            baseline,
            16.0 * s,
            to_u32(pal.acc),
            pref_str,
        );

        let hint = if !self.suggestions.is_empty() {
            format!(
                "{}/{} · Tab complete · → accept · Esc",
                self.selected + 1,
                self.suggestions.len()
            )
        } else {
            "Enter run · ↑↓ history · Esc".to_owned()
        };
        let hint_w = text.measure(FontFace::Mono, 10.5 * s, &hint);
        let show_hint = bar_w > hint_w + 260.0 * s;
        let right_reserve = if show_hint {
            hint_w + 18.0 * s
        } else {
            14.0 * s
        };
        if show_hint {
            text.draw_line(
                dl,
                FontFace::Mono,
                10.5 * s,
                bar_x + bar_w - hint_w - 12.0 * s,
                bar_y + bar_h * 0.5 + 10.5 * s * 0.34,
                hint_w + 4.0 * s,
                to_u32(pal.mut_fg),
                &hint,
            );
        }

        let input_x = pref_x + pref_w + 6.0 * s;
        let input_max_w = (bar_x + bar_w - right_reserve - input_x).max(60.0 * s);
        let caret_pad = (bar_h * 0.2).max(4.0 * s);

        dl.push_clip(
            input_x - 2.0 * s,
            bar_y + 1.0 * s,
            input_max_w + 4.0 * s,
            bar_h - 2.0 * s,
        );
        if self.input.is_empty() {
            dl.rect(
                input_x,
                bar_y + caret_pad,
                (1.8 * s).max(1.5),
                (bar_h - caret_pad * 2.0).max(8.0 * s),
                1.0 * s,
                to_u32(pal.acc),
            );
            text.draw_elided(
                dl,
                FontFace::Mono,
                font_px,
                input_x + 4.0 * s,
                baseline,
                input_max_w - 6.0 * s,
                to_u32(with_alpha(pal.mut_fg, 0.72)),
                &self.placeholder,
            );
        } else {
            let cursor_byte = char_to_byte_idx(&self.input, self.cursor);
            let before = &self.input[..cursor_byte];
            let before_w = text.measure(FontFace::Mono, font_px, before);
            let scroll_x = (before_w - (input_max_w - 24.0 * s)).max(0.0);
            let draw_x = input_x - scroll_x;

            let full_w = text.draw_line(
                dl,
                FontFace::Mono,
                font_px,
                draw_x,
                baseline,
                input_max_w + scroll_x,
                to_u32(pal.fg),
                &self.input,
            );

            let caret_x = (draw_x + before_w).clamp(input_x, input_x + input_max_w - 2.0 * s);
            dl.rect(
                caret_x,
                bar_y + caret_pad,
                (1.8 * s).max(1.5),
                (bar_h - caret_pad * 2.0).max(8.0 * s),
                1.0 * s,
                to_u32(pal.acc),
            );

            if !self.ghost.is_empty() {
                let gx = draw_x + full_w + if self.ghost_fillable { 0.0 } else { 4.0 * s };
                let rem_w = (input_x + input_max_w - gx).max(0.0);
                if rem_w > 12.0 * s {
                    let ghost_alpha = if pal.light { 0.76 } else { 0.68 };
                    text.draw_elided(
                        dl,
                        FontFace::Mono,
                        font_px,
                        gx,
                        baseline,
                        rem_w,
                        to_u32(with_alpha(pal.mut_fg, ghost_alpha)),
                        &self.ghost,
                    );
                }
            }
        }
        dl.pop_clip();
    }
}

/// A single right-aligned metadata chip rendered in [`draw_status_dock`].
#[derive(Debug, Clone, Copy)]
pub struct DockChip<'a> {
    pub label: &'a str,
    pub color: Option<[f32; 4]>,
    pub bold: bool,
}

impl<'a> DockChip<'a> {
    pub const fn new(label: &'a str) -> Self {
        Self {
            label,
            color: None,
            bold: false,
        }
    }

    pub const fn colored(label: &'a str, color: [f32; 4], bold: bool) -> Self {
        Self {
            label,
            color: Some(color),
            bold,
        }
    }
}

/// Content descriptor for the unified 26px Vim bottom status dock.
#[derive(Debug, Clone, Copy)]
pub struct DockStatus<'a> {
    /// Left mode badge label (e.g. `"TERM"`, `"NAV"`, `"FILES"`, `"PLAY"`).
    pub mode_label: &'a str,
    /// When `true`, renders the mode badge in solid `pal.acc` + `pal.acc_fg`;
    /// otherwise renders a quiet `zone_tint(pal.sel, bar_alpha)` badge.
    pub mode_accent: bool,
    /// Optional `[TAG]` prefix before `message` (e.g. toast category).
    pub tag: Option<&'a str>,
    /// Primary breadcrumb, echo, or toast message on the left side of the dock.
    pub message: &'a str,
    /// Highlights `tag` and `message` in `pal.err` when `true`.
    pub is_error: bool,
    /// Right-aligned metadata/status chips drawn right-to-left (index 0 is rightmost).
    pub right_chips: &'a [DockChip<'a>],
    /// Zone opacity (`0.0..=1.0`) applied to the dock background fill.
    pub bar_alpha: f32,
}

/// Hit rectangles returned by [`draw_status_dock`] for wiring pointer clicks.
#[derive(Debug, Clone, Default)]
pub struct DockLayout {
    pub bar_rect: [f32; 4],
    pub mode_rect: [f32; 4],
    pub message_rect: [f32; 4],
    /// Rectangles corresponding 1-to-1 with `DockStatus::right_chips`.
    pub chip_rects: Vec<[f32; 4]>,
}

/// Draws the shared 26px bottom bar surface: zone-alpha `pal.sec` fill + 1px top `pal.bdr`.
pub fn draw_bottom_bar_chrome(
    dl: &mut DrawList,
    pal: &Palette,
    bar_rect: [f32; 4],
    scale: f32,
    bar_alpha: f32,
) {
    let [bx, by, bw, bh] = bar_rect;
    let bdr = (1.0 * scale).max(1.0);
    dl.rect(
        bx,
        by,
        bw,
        bh,
        R_NONE,
        to_u32(with_alpha(pal.sec, bar_alpha.clamp(0.0, 1.0))),
    );
    dl.rect(bx, by, bw, bdr, R_NONE, to_u32(pal.bdr));
}

/// Draws the unified 26px Vim bottom status dock (chrome + left mode badge + breadcrumb/toast
/// + right-aligned metadata chips) and returns hit rects for every segment.
pub fn draw_status_dock(
    text: &mut TextEngine,
    dl: &mut DrawList,
    pal: &Palette,
    bar_rect: [f32; 4],
    scale: f32,
    status: &DockStatus<'_>,
) -> DockLayout {
    draw_bottom_bar_chrome(dl, pal, bar_rect, scale, status.bar_alpha);

    let [bx, by, bw, bh] = bar_rect;
    let bdr = (1.0 * scale).max(1.0);
    let micro_px = FONT_MICRO * scale;
    let meta_px = FONT_META * scale;
    let micro_base = baseline_center(by, bh, micro_px);
    let meta_base = baseline_center(by, bh, meta_px);

    // 1. Left mode badge
    let mode_rect = if !status.mode_label.is_empty() {
        let mode_w = (text.measure(FontFace::MonoBold, micro_px, status.mode_label) + 18.0 * scale)
            .max(52.0 * scale);
        let (mode_bg, mode_fg) = if status.mode_accent {
            (to_u32(pal.acc), to_u32(pal.acc_fg))
        } else {
            (
                to_u32(zone_tint(pal.sel, status.bar_alpha)),
                to_u32(pal.fg),
            )
        };
        let rect = [bx, by + bdr, mode_w, (bh - bdr).max(1.0)];
        dl.rect(rect[0], rect[1], rect[2], rect[3], R_NONE, mode_bg);
        text.draw_line(
            dl,
            FontFace::MonoBold,
            micro_px,
            bx + 9.0 * scale,
            micro_base,
            (mode_w - 10.0 * scale).max(8.0 * scale),
            mode_fg,
            status.mode_label,
        );
        rect
    } else {
        [bx, by, 0.0, bh]
    };

    // 2. Right-aligned metadata chips (index 0 is rightmost)
    let mut right_x = bx + bw - 10.0 * scale;
    let mut chip_rects = Vec::with_capacity(status.right_chips.len());
    let min_right_x = mode_rect[0] + mode_rect[2] + 40.0 * scale;
    for chip in status.right_chips {
        if chip.label.is_empty() {
            chip_rects.push([0.0; 4]);
            continue;
        }
        let face = if chip.bold {
            FontFace::MonoBold
        } else {
            FontFace::Mono
        };
        let cw = text.measure(face, micro_px, chip.label);
        let cx = right_x - cw;
        if cx < min_right_x {
            chip_rects.push([0.0; 4]);
            continue;
        }
        let col = chip.color.unwrap_or(pal.mut_fg);
        text.draw_line(
            dl,
            face,
            micro_px,
            cx,
            micro_base,
            cw + 4.0 * scale,
            to_u32(col),
            chip.label,
        );
        chip_rects.push([cx - 4.0 * scale, by + bdr, cw + 8.0 * scale, (bh - bdr).max(1.0)]);
        right_x = cx - 12.0 * scale;
    }

    // 3. Center-left message / toast area
    let mut msg_x = mode_rect[0] + mode_rect[2] + 10.0 * scale;
    let msg_max_x = (right_x - 6.0 * scale).max(msg_x);
    let message_rect = [msg_x, by + bdr, (msg_max_x - msg_x).max(0.0), (bh - bdr).max(1.0)];

    if msg_max_x > msg_x + 12.0 * scale {
        let fg_col = to_u32(if status.is_error { pal.err } else { pal.fg });
        if let Some(tag) = status.tag.filter(|t| !t.is_empty()) {
            let bracket = format!("[{tag}]");
            let tw = text.draw_line(
                dl,
                FontFace::MonoBold,
                micro_px,
                msg_x,
                micro_base,
                (msg_max_x - msg_x).min(120.0 * scale),
                fg_col,
                &bracket,
            );
            msg_x += tw + 8.0 * scale;
        }
        if !status.message.is_empty() && msg_max_x > msg_x + 8.0 * scale {
            text.draw_elided(
                dl,
                FontFace::Mono,
                meta_px,
                msg_x,
                meta_base,
                msg_max_x - msg_x,
                fg_col,
                status.message,
            );
        }
    }

    DockLayout {
        bar_rect,
        mode_rect,
        message_rect,
        chip_rects,
    }
}

/// Subsequence fuzzy matcher returning `(score, matched_char_indices)` on match.
///
/// Prefers exact matches, prefixes, word-boundary starts, consecutive runs, and shorter strings.
pub fn fuzzy_match(query: &str, candidate: &str) -> Option<(i32, Vec<usize>)> {
    let q: Vec<char> = query
        .trim()
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if q.is_empty() {
        return Some((0, Vec::new()));
    }
    let c_orig: Vec<char> = candidate.chars().collect();
    let c_low: Vec<char> = c_orig.iter().map(|c| c.to_ascii_lowercase()).collect();

    let mut indices = Vec::with_capacity(q.len());
    let mut qi = 0usize;
    let mut score: i32 = 0;
    let mut prev_match: Option<usize> = None;

    for (ci, &ch) in c_low.iter().enumerate() {
        if qi < q.len() && ch == q[qi] {
            indices.push(ci);
            score += 10;
            if ci == 0 {
                score += 32;
            } else {
                let prev = c_orig[ci - 1];
                let boundary = matches!(prev, ' ' | '-' | '_' | '/' | ':' | '.')
                    || (prev.is_lowercase() && c_orig[ci].is_uppercase());
                if boundary {
                    score += 22;
                }
            }
            if let Some(pm) = prev_match {
                if ci == pm + 1 {
                    score += 14;
                } else {
                    score -= ((ci - pm - 1) as i32).min(12);
                }
            }
            prev_match = Some(ci);
            qi += 1;
        }
    }

    if qi != q.len() {
        return None;
    }

    // Prefix & exact match boosts
    if indices.first() == Some(&0) && indices.last() == Some(&(q.len() - 1)) {
        score += 40;
        if c_low.len() == q.len() {
            score += 80;
        }
    }
    score -= (c_low.len().saturating_sub(q.len()) as i32).min(30);

    Some((score, indices))
}

#[inline]
fn color_dist_sq(a: [f32; 4], b: [f32; 4]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    dr * dr + dg * dg + db * db
}

#[allow(clippy::too_many_arguments)]
fn draw_highlighted_label(
    text: &mut TextEngine,
    dl: &mut DrawList,
    normal_face: FontFace,
    match_face: FontFace,
    px: f32,
    s: f32,
    x: f32,
    baseline: f32,
    max_w: f32,
    normal_col: u32,
    match_col: u32,
    match_bg: Option<u32>,
    match_underline: Option<u32>,
    label: &str,
    match_indices: &[usize],
) {
    if match_indices.is_empty() {
        text.draw_elided(dl, normal_face, px, x, baseline, max_w, normal_col, label);
        return;
    }
    let mut cx = x;
    let max_x = x + max_w;
    let mut buf = [0u8; 4];
    let mut mi = 0usize;
    for (ci, ch) in label.chars().enumerate() {
        let is_match = if mi < match_indices.len() && match_indices[mi] == ci {
            mi += 1;
            true
        } else {
            false
        };
        let ch_str = ch.encode_utf8(&mut buf);
        let face = if is_match { match_face } else { normal_face };
        let col = if is_match { match_col } else { normal_col };
        let cw = text.measure(face, px, ch_str);
        if cx + cw > max_x - 10.0 * s {
            let _ = text.draw_line(
                dl,
                normal_face,
                px,
                cx,
                baseline,
                12.0 * s,
                normal_col,
                "…",
            );
            break;
        }
        if is_match {
            if let Some(bg) = match_bg {
                dl.rect(
                    cx - 0.5 * s,
                    baseline - px * 0.88,
                    cw + 1.0 * s,
                    px * 1.15,
                    2.0 * s,
                    bg,
                );
            }
            if let Some(ul) = match_underline {
                dl.rect(
                    cx,
                    baseline + (1.5 * s).max(1.0),
                    cw.max(2.0 * s),
                    (1.5 * s).max(1.0),
                    0.5 * s,
                    ul,
                );
            }
        }
        let adv = text.draw_line(dl, face, px, cx, baseline, cw + 4.0 * s, col, ch_str);
        cx += adv;
    }
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    if char_idx == 0 {
        return 0;
    }
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

/// A matched filesystem directory entry for command-bar path completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirCandidate {
    /// Human-readable path with trailing `/` (e.g. `~/mysway/vellum/`, `./crates/`).
    pub display: String,
    /// Command-line safe token (quoted if containing spaces), with trailing `/`.
    pub token: String,
    /// Resolved absolute path on disk.
    pub full_path: PathBuf,
    /// Highlighted character indices within `display`.
    pub match_indices: Vec<usize>,
    /// Fuzzy ranking score (higher is better).
    pub score: i32,
}

/// Completes filesystem directories for a partial path (`~/...`, `./...`, `../...`, `/...`, or relative).
///
/// Follows symlinks to directories, hides dotfiles unless the typed leaf starts with `.`,
/// and ranks results using `fuzzy_match`.
pub fn complete_directories(
    partial: &str,
    base_dir: &Path,
    home_dir: &Path,
    limit: usize,
) -> Vec<DirCandidate> {
    let raw = partial.trim().trim_matches('"').trim_matches('\'');

    if raw == "~" {
        return vec![DirCandidate {
            display: "~/".to_owned(),
            token: "~/".to_owned(),
            full_path: home_dir.to_path_buf(),
            match_indices: vec![0],
            score: 120,
        }];
    }
    if raw == "." {
        let mut out = vec![DirCandidate {
            display: "./".to_owned(),
            token: "./".to_owned(),
            full_path: base_dir.to_path_buf(),
            match_indices: vec![0],
            score: 120,
        }];
        if let Some(p) = base_dir.parent() {
            out.push(DirCandidate {
                display: "../".to_owned(),
                token: "../".to_owned(),
                full_path: p.to_path_buf(),
                match_indices: vec![0],
                score: 110,
            });
        }
        return out;
    }
    if raw == ".." {
        if let Some(p) = base_dir.parent() {
            return vec![DirCandidate {
                display: "../".to_owned(),
                token: "../".to_owned(),
                full_path: p.to_path_buf(),
                match_indices: vec![0, 1],
                score: 120,
            }];
        }
        return Vec::new();
    }

    let (scan_dir, display_prefix, query): (PathBuf, String, &str) =
        if let Some(rest) = raw.strip_prefix("~/") {
            if let Some(slash) = rest.rfind('/') {
                (
                    home_dir.join(&rest[..slash]),
                    format!("~/{}", &rest[..=slash]),
                    &rest[slash + 1..],
                )
            } else {
                (home_dir.to_path_buf(), "~/".to_owned(), rest)
            }
        } else if raw.starts_with('/') {
            let slash = raw.rfind('/').unwrap_or(0);
            let parent = &raw[..=slash];
            (PathBuf::from(parent), parent.to_owned(), &raw[slash + 1..])
        } else if let Some(slash) = raw.rfind('/') {
            let rel_parent = &raw[..slash];
            (
                base_dir.join(rel_parent),
                raw[..=slash].to_owned(),
                &raw[slash + 1..],
            )
        } else if raw.is_empty() {
            (base_dir.to_path_buf(), "./".to_owned(), "")
        } else {
            (base_dir.to_path_buf(), String::new(), raw)
        };

    let show_hidden = query.starts_with('.');
    let prefix_chars = display_prefix.chars().count();
    let mut out = Vec::new();

    for (name, path) in cached_subdirs(&scan_dir) {
        if !show_hidden && name.starts_with('.') {
            continue;
        }
        let Some((score, mut indices)) = fuzzy_match(query, &name) else {
            continue;
        };
        for idx in &mut indices {
            *idx += prefix_chars;
        }
        let display = format!("{display_prefix}{name}/");
        let token = if display.contains(char::is_whitespace) {
            format!("\"{display}\"")
        } else {
            display.clone()
        };
        out.push(DirCandidate {
            display,
            token,
            full_path: path,
            match_indices: indices,
            score,
        });
    }

    out.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.display.cmp(&b.display)));
    out.truncate(limit);
    out
}

/// Splits a command-bar string into whitespace-delimited tokens, respecting `"..."` and `'...'` quotes.
pub fn split_shell_tokens(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut in_token = false;

    for ch in input.chars() {
        match quote {
            Some(q) if ch == q => {
                quote = None;
            }
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
                in_token = true;
            }
            None if ch.is_whitespace() => {
                if in_token {
                    out.push(std::mem::take(&mut cur));
                    in_token = false;
                }
            }
            Some(_) | None => {
                cur.push(ch);
                in_token = true;
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzzy_match_ranks_exact_and_prefix_above_scattered() {
        let exact = fuzzy_match("spawn", "spawn").unwrap();
        let prefix = fuzzy_match("sp", "spawn").unwrap();
        let boundary = fuzzy_match("rf", "rail-freight").unwrap();
        let scattered = fuzzy_match("sp", "session-picker").unwrap();
        assert!(exact.0 > prefix.0);
        assert_eq!(boundary.1, vec![0, 5]);
        assert!(prefix.0 > scattered.0);
        assert!(fuzzy_match("xyz", "spawn").is_none());
    }

    #[test]
    fn command_bar_tab_ghost_history_and_word_delete() {
        let mut bar = CommandBar::new(':', "CMD", "command…");
        bar.push_history("spawn claude --wt");
        assert_eq!(
            bar.handle_key(0, Modifiers::default(), Some('s')),
            CommandBarEvent::Changed
        );
        assert_eq!(
            bar.handle_key(0, Modifiers::default(), Some('p')),
            CommandBarEvent::Changed
        );
        bar.set_suggestions(vec![Suggestion::new("spawn", "spawn ", "Spawn new session")]);
        assert_eq!(bar.ghost, "awn ");
        assert!(bar.ghost_fillable);

        // Right arrow at EOL accepts inline ghost text
        assert_eq!(
            bar.handle_key(KEY_RIGHT, Modifiers::default(), None),
            CommandBarEvent::Changed
        );
        assert_eq!(bar.input, "spawn ");

        // Ctrl+W deletes previous word cleanly
        assert_eq!(
            bar.handle_key(
                KEY_W,
                Modifiers {
                    ctrl: true,
                    ..Default::default()
                },
                None
            ),
            CommandBarEvent::Changed
        );
        assert_eq!(bar.input, "");

        // Up arrow recalls command history when input is empty
        assert_eq!(
            bar.handle_key(KEY_UP, Modifiers::default(), None),
            CommandBarEvent::Changed
        );
        assert_eq!(bar.input, "spawn claude --wt");
    }

    #[test]
    fn completes_relative_and_tilde_directories_and_skips_hidden() {
        let root = std::env::temp_dir().join(format!("vellum-dirtest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("alpha-proj")).unwrap();
        std::fs::create_dir_all(root.join("beta-proj")).unwrap();
        std::fs::create_dir_all(root.join(".hidden-dir")).unwrap();
        std::fs::write(root.join("alpha-file.txt"), b"x").unwrap();

        let rel = complete_directories("./al", &root, &root, 10);
        assert_eq!(rel.len(), 1);
        assert_eq!(rel[0].display, "./alpha-proj/");
        assert_eq!(rel[0].match_indices, vec![2, 3]);

        let tilde = complete_directories("~/be", &root, &root, 10);
        assert_eq!(tilde.len(), 1);
        assert_eq!(tilde[0].display, "~/beta-proj/");

        let hidden = complete_directories("~/.h", &root, &root, 10);
        assert_eq!(hidden.len(), 1);
        assert_eq!(hidden[0].display, "~/.hidden-dir/");

        assert_eq!(
            split_shell_tokens(r#"agy "~/my cool dir" --wt"#),
            vec!["agy", "~/my cool dir", "--wt"]
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tab_cycling_enter_submit_text_and_history_hygiene() {
        let mut bar = CommandBar::new(':', "CMD", "command…");
        let mut s1 = Suggestion::new("Monolith", "theme Monolith", "palette");
        s1.submit_text = Some("theme Monolith".into());
        let mut s2 = Suggestion::new("Atelier", "theme Atelier", "palette");
        s2.submit_text = Some("theme Atelier".into());
        let mut s3 = Suggestion::new("Paper", "theme Paper", "palette");
        s3.submit_text = Some("theme Paper".into());

        bar.input = "theme ".into();
        bar.cursor = 6;
        bar.set_suggestions(vec![s1.clone(), s2.clone(), s3.clone()]);

        // First Tab picks top suggestion and keeps the drawer list intact.
        assert_eq!(
            bar.handle_key(KEY_TAB, Modifiers::default(), None),
            CommandBarEvent::SelectionChanged
        );
        assert_eq!(bar.selected, 0);
        assert_eq!(bar.input, "theme Monolith");

        // Second Tab cycles to Atelier.
        assert_eq!(
            bar.handle_key(KEY_TAB, Modifiers::default(), None),
            CommandBarEvent::SelectionChanged
        );
        assert_eq!(bar.selected, 1);
        assert_eq!(bar.input, "theme Atelier");

        // Shift+Tab cycles back to Monolith.
        assert_eq!(
            bar.handle_key(
                KEY_TAB,
                Modifiers {
                    shift: true,
                    ..Default::default()
                },
                None
            ),
            CommandBarEvent::SelectionChanged
        );
        assert_eq!(bar.selected, 0);
        assert_eq!(bar.input, "theme Monolith");

        // New suggestions always reset selection to 0 even when previously on row 2.
        bar.selected = 2;
        bar.set_suggestions(vec![s1.clone(), s2, s3]);
        assert_eq!(bar.selected, 0);

        // Multi-token input (`theme mo`) with highlighted submit_text executes submit_text on Enter.
        bar.input = "theme mo".into();
        bar.cursor = 8;
        bar.set_suggestions(vec![s1]);
        assert_eq!(
            bar.handle_key(KEY_ENTER, Modifiers::default(), None),
            CommandBarEvent::Submit("theme Monolith".into())
        );

        // Freeform input with no submit_text submits typed input.
        bar.open('>', "SEND", "prompt…", "fix the bug");
        bar.set_suggestions(vec![Suggestion::new("tpl", "some template", "desc")]);
        assert_eq!(
            bar.handle_key(KEY_ENTER, Modifiers::default(), None),
            CommandBarEvent::Submit("fix the bug".into())
        );

        // Internal jump tokens are never pushed to history.
        bar.push_history("__session:abc");
        bar.push_history("__group:xyz");
        assert!(!bar.history().iter().any(|h| h.starts_with("__")));

        // paste normalizes CRLF, LF, and tabs into spaces and strips control chars.
        bar.open(':', "CMD", "command…", "go ");
        assert!(bar.paste("my\r\nsession\tname\x07"));
        assert_eq!(bar.input, "go my session name");
    }

    #[test]
    fn isolated_history_buckets_and_status_dock() {
        let mut bar = CommandBar::new(':', "CMD", "command…");
        bar.set_history_bucket(":");
        bar.push_history("theme Paper");
        bar.set_history_bucket("/");
        bar.push_history("search-term");
        bar.set_history_bucket("g");
        bar.push_history("~/projects");

        assert_eq!(bar.history(), &["~/projects"]);
        assert_eq!(bar.history_for(":"), &["theme Paper"]);
        assert_eq!(bar.history_for("/"), &["search-term"]);

        bar.set_history_bucket(":");
        assert_eq!(bar.history(), &["theme Paper"]);
        bar.set_history_bucket("/");
        assert_eq!(bar.history(), &["search-term"]);

        let mut dl = DrawList::new(1024);
        dl.begin(1280.0, 720.0);
        let mut text = TextEngine::new();
        let pal = crate::theme::ThemeKind::Monolith.palette();
        let chips = [
            DockChip::new("Monolith"),
            DockChip::colored("3 active", pal.ok, true),
        ];
        let layout = draw_status_dock(
            &mut text,
            &mut dl,
            &pal,
            [0.0, 694.0, 1280.0, 26.0],
            1.0,
            &DockStatus {
                mode_label: "NAV",
                mode_accent: false,
                tag: Some("OK"),
                message: "ready",
                is_error: false,
                right_chips: &chips,
                bar_alpha: 0.92,
            },
        );
        assert!(layout.mode_rect[2] >= 52.0);
        assert_eq!(layout.chip_rects.len(), 2);
        assert!(layout.chip_rects[0][2] > 0.0);
        assert!(!dl.prims.is_empty());
    }
}
