//! Single-line UTF-8 char-safe text input state with caret movement,
//! readline chords (`Ctrl+A/E/U/K/W/V`), and clipboard paste integration.

use crate::wayland::{
    KEY_A, KEY_BACKSPACE, KEY_DELETE, KEY_E, KEY_END, KEY_HOME, KEY_K, KEY_LEFT, KEY_RIGHT, KEY_U,
    KEY_V, KEY_W, Modifiers,
};

/// Result of feeding a keyboard event into [`TextInputState::handle_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextInputOutcome {
    Ignored,
    CursorMoved,
    Edited,
}

impl TextInputOutcome {
    /// Returns `true` when the text content itself changed.
    #[inline]
    pub const fn is_edited(self) -> bool {
        matches!(self, Self::Edited)
    }

    /// Returns `true` when either text or cursor position changed.
    #[inline]
    pub const fn changed(self) -> bool {
        !matches!(self, Self::Ignored)
    }
}

/// Converts a UTF-8 character index into a valid byte offset within `s`.
#[inline]
pub fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    if char_idx == 0 {
        return 0;
    }
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

/// Shared single-line UTF-8-safe text input with caret movement and readline shortcuts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextInputState {
    pub text: String,
    /// Character index (not byte index) within `text`.
    pub cursor: usize,
}

impl TextInputState {
    pub fn new(initial: impl Into<String>) -> Self {
        let text = initial.into();
        let cursor = text.chars().count();
        Self { text, cursor }
    }

    pub fn set(&mut self, value: impl Into<String>) {
        self.text = value.into();
        self.cursor = self.text.chars().count();
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    #[inline]
    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    #[inline]
    pub fn cursor_byte(&self) -> usize {
        char_to_byte_idx(&self.text, self.cursor)
    }

    pub fn move_left(&mut self) -> bool {
        if self.cursor > 0 {
            self.cursor -= 1;
            true
        } else {
            false
        }
    }

    pub fn move_right(&mut self) -> bool {
        let len = self.char_len();
        if self.cursor < len {
            self.cursor += 1;
            true
        } else {
            false
        }
    }

    pub fn home(&mut self) -> bool {
        if self.cursor != 0 {
            self.cursor = 0;
            true
        } else {
            false
        }
    }

    /// Alias for [`Self::home`].
    #[inline]
    pub fn move_home(&mut self) -> bool {
        self.home()
    }

    pub fn end(&mut self) -> bool {
        let len = self.char_len();
        if self.cursor != len {
            self.cursor = len;
            true
        } else {
            false
        }
    }

    /// Alias for [`Self::end`].
    #[inline]
    pub fn move_end(&mut self) -> bool {
        self.end()
    }

    pub fn insert_char(&mut self, ch: char) -> bool {
        if ch.is_control() {
            return false;
        }
        let pos = self.cursor_byte();
        self.text.insert(pos, ch);
        self.cursor += 1;
        true
    }

    /// Inserts arbitrary single-line text at the caret, normalizing `\r`/`\n`/`\t` to spaces
    /// and stripping remaining control characters.
    pub fn insert_str(&mut self, s: &str) -> bool {
        let mut clean = String::with_capacity(s.len());
        let mut chars = s.chars().peekable();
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
        let pos = self.cursor_byte();
        self.text.insert_str(pos, &clean);
        self.cursor += clean.chars().count();
        true
    }

    pub fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let end = char_to_byte_idx(&self.text, self.cursor);
        let start = char_to_byte_idx(&self.text, self.cursor - 1);
        self.text.drain(start..end);
        self.cursor -= 1;
        true
    }

    /// Deletes the character immediately after the caret.
    pub fn delete(&mut self) -> bool {
        let len = self.char_len();
        if self.cursor >= len {
            return false;
        }
        let start = char_to_byte_idx(&self.text, self.cursor);
        let end = char_to_byte_idx(&self.text, self.cursor + 1);
        self.text.drain(start..end);
        true
    }

    /// Alias for [`Self::delete`].
    #[inline]
    pub fn delete_forward(&mut self) -> bool {
        self.delete()
    }

    /// Deletes from the beginning of the buffer up to the caret (`Ctrl+U`).
    pub fn kill_to_start(&mut self) -> bool {
        let end = self.cursor_byte();
        if end == 0 {
            return false;
        }
        self.text.drain(0..end);
        self.cursor = 0;
        true
    }

    /// Alias for [`Self::kill_to_start`].
    #[inline]
    pub fn delete_to_start(&mut self) -> bool {
        self.kill_to_start()
    }

    /// Deletes from the caret to the end of the buffer (`Ctrl+K`).
    pub fn kill_to_end(&mut self) -> bool {
        let start = self.cursor_byte();
        if start >= self.text.len() {
            return false;
        }
        self.text.truncate(start);
        true
    }

    /// Deletes the word (or path segment) immediately preceding the caret (`Ctrl+W` / `Ctrl+Backspace`).
    pub fn delete_word_back(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let chars: Vec<char> = self.text.chars().collect();
        let mut i = self.cursor.min(chars.len());
        while i > 0 && (chars[i - 1].is_whitespace() || chars[i - 1] == '/') {
            i -= 1;
        }
        while i > 0 && !chars[i - 1].is_whitespace() && chars[i - 1] != '/' {
            i -= 1;
        }
        let start = char_to_byte_idx(&self.text, i);
        let end = char_to_byte_idx(&self.text, self.cursor);
        self.text.drain(start..end);
        self.cursor = i;
        true
    }

    /// Alias for [`Self::delete_word_back`].
    #[inline]
    pub fn delete_prev_word(&mut self) -> bool {
        self.delete_word_back()
    }

    /// Handles navigation, editing, readline chords (`Ctrl+A/E/U/K/W/Backspace/V`), and text insertion.
    pub fn handle_key(
        &mut self,
        keycode: u32,
        mods: Modifiers,
        text: Option<char>,
        paste: impl FnOnce() -> Option<String>,
    ) -> TextInputOutcome {
        if mods.ctrl && !mods.alt {
            return match keycode {
                KEY_A => {
                    if self.home() {
                        TextInputOutcome::CursorMoved
                    } else {
                        TextInputOutcome::Ignored
                    }
                }
                KEY_E => {
                    if self.end() {
                        TextInputOutcome::CursorMoved
                    } else {
                        TextInputOutcome::Ignored
                    }
                }
                KEY_U => {
                    if self.kill_to_start() {
                        TextInputOutcome::Edited
                    } else {
                        TextInputOutcome::Ignored
                    }
                }
                KEY_K => {
                    if self.kill_to_end() {
                        TextInputOutcome::Edited
                    } else {
                        TextInputOutcome::Ignored
                    }
                }
                KEY_W | KEY_BACKSPACE => {
                    if self.delete_word_back() {
                        TextInputOutcome::Edited
                    } else {
                        TextInputOutcome::Ignored
                    }
                }
                KEY_V => {
                    if let Some(clip) = paste()
                        && self.insert_str(&clip)
                    {
                        TextInputOutcome::Edited
                    } else {
                        TextInputOutcome::Ignored
                    }
                }
                _ => TextInputOutcome::Ignored,
            };
        }
        if mods.alt {
            return TextInputOutcome::Ignored;
        }
        match keycode {
            KEY_LEFT => {
                if self.move_left() {
                    TextInputOutcome::CursorMoved
                } else {
                    TextInputOutcome::Ignored
                }
            }
            KEY_RIGHT => {
                if self.move_right() {
                    TextInputOutcome::CursorMoved
                } else {
                    TextInputOutcome::Ignored
                }
            }
            KEY_HOME => {
                if self.home() {
                    TextInputOutcome::CursorMoved
                } else {
                    TextInputOutcome::Ignored
                }
            }
            KEY_END => {
                if self.end() {
                    TextInputOutcome::CursorMoved
                } else {
                    TextInputOutcome::Ignored
                }
            }
            KEY_BACKSPACE => {
                if self.backspace() {
                    TextInputOutcome::Edited
                } else {
                    TextInputOutcome::Ignored
                }
            }
            KEY_DELETE => {
                if self.delete() {
                    TextInputOutcome::Edited
                } else {
                    TextInputOutcome::Ignored
                }
            }
            _ => {
                if let Some(ch) = text
                    && self.insert_char(ch)
                {
                    TextInputOutcome::Edited
                } else {
                    TextInputOutcome::Ignored
                }
            }
        }
    }

    /// Convenience wrapper around [`Self::handle_key`] backed by [`crate::clipboard::read_wayland_clipboard`].
    pub fn handle_key_with_clipboard(
        &mut self,
        keycode: u32,
        mods: Modifiers,
        text: Option<char>,
    ) -> TextInputOutcome {
        self.handle_key(
            keycode,
            mods,
            text,
            crate::clipboard::read_wayland_clipboard,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctrl() -> Modifiers {
        Modifiers {
            ctrl: true,
            ..Default::default()
        }
    }

    #[test]
    fn utf8_caret_movement_insert_and_delete() {
        let mut inp = TextInputState::new("café🦀");
        assert_eq!(inp.char_len(), 5);
        assert_eq!(inp.cursor, 5);

        assert!(inp.move_left());
        assert_eq!(inp.cursor, 4);
        assert!(inp.insert_char('!'));
        assert_eq!(inp.as_str(), "café!🦀");
        assert_eq!(inp.cursor, 5);

        assert!(inp.delete());
        assert_eq!(inp.as_str(), "café!");

        assert!(inp.backspace());
        assert_eq!(inp.as_str(), "café");

        assert!(inp.home());
        assert_eq!(inp.cursor, 0);
        assert!(!inp.move_left());
        assert!(inp.end());
        assert_eq!(inp.cursor, 4);
        assert!(!inp.move_right());
    }

    #[test]
    fn readline_chords_and_paste_normalization() {
        let mut inp = TextInputState::new("hello/world/path");

        assert_eq!(
            inp.handle_key(KEY_W, ctrl(), None, || None),
            TextInputOutcome::Edited
        );
        assert_eq!(inp.as_str(), "hello/world/");

        assert_eq!(
            inp.handle_key(KEY_V, ctrl(), None, || Some("foo\r\nbar\tbaz\x07".into())),
            TextInputOutcome::Edited
        );
        assert_eq!(inp.as_str(), "hello/world/foo bar baz");

        assert_eq!(
            inp.handle_key(KEY_A, ctrl(), None, || None),
            TextInputOutcome::CursorMoved
        );
        for _ in 0..6 {
            assert_eq!(
                inp.handle_key(KEY_RIGHT, Modifiers::default(), None, || None),
                TextInputOutcome::CursorMoved
            );
        }
        assert_eq!(
            inp.handle_key(KEY_U, ctrl(), None, || None),
            TextInputOutcome::Edited
        );
        assert_eq!(inp.as_str(), "world/foo bar baz");
        assert_eq!(inp.cursor, 0);

        for _ in 0..5 {
            inp.move_right();
        }
        assert_eq!(
            inp.handle_key(KEY_K, ctrl(), None, || None),
            TextInputOutcome::Edited
        );
        assert_eq!(inp.as_str(), "world");
        assert_eq!(
            inp.handle_key(KEY_K, ctrl(), None, || None),
            TextInputOutcome::Ignored
        );
    }
}
