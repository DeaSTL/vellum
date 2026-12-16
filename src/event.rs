//! Platform-neutral window, pointer, and keyboard events + canonical keycodes.
//!
//! Uses Linux evdev keycode values as canonical hardware key IDs across backends
//! (Wayland passes them directly; macOS translates Apple virtual keycodes `kVK_*`).

// Canonical mouse button constants (matching Linux evdev `linux/input-event-codes.h`).
pub const BTN_LEFT: u32 = 272;
pub const BTN_RIGHT: u32 = 273;
pub const BTN_MIDDLE: u32 = 274;
pub const BTN_SIDE: u32 = 275;
pub const BTN_EXTRA: u32 = 276;

// Canonical hardware key constants (matching Linux evdev `linux/input-event-codes.h`).
pub const KEY_ESC: u32 = 1;
pub const KEY_1: u32 = 2;
pub const KEY_2: u32 = 3;
pub const KEY_3: u32 = 4;
pub const KEY_4: u32 = 5;
pub const KEY_5: u32 = 6;
pub const KEY_6: u32 = 7;
pub const KEY_7: u32 = 8;
pub const KEY_8: u32 = 9;
pub const KEY_9: u32 = 10;
pub const KEY_0: u32 = 11;
pub const KEY_MINUS: u32 = 12;
pub const KEY_EQUAL: u32 = 13;
pub const KEY_BACKSPACE: u32 = 14;
pub const KEY_TAB: u32 = 15;
pub const KEY_Q: u32 = 16;
pub const KEY_W: u32 = 17;
pub const KEY_E: u32 = 18;
pub const KEY_R: u32 = 19;
pub const KEY_T: u32 = 20;
pub const KEY_Y: u32 = 21;
pub const KEY_U: u32 = 22;
pub const KEY_I: u32 = 23;
pub const KEY_O: u32 = 24;
pub const KEY_P: u32 = 25;
pub const KEY_LEFTBRACE: u32 = 26;
pub const KEY_RIGHTBRACE: u32 = 27;
pub const KEY_ENTER: u32 = 28;
pub const KEY_LEFTCTRL: u32 = 29;
pub const KEY_A: u32 = 30;
pub const KEY_S: u32 = 31;
pub const KEY_D: u32 = 32;
pub const KEY_F: u32 = 33;
pub const KEY_G: u32 = 34;
pub const KEY_H: u32 = 35;
pub const KEY_J: u32 = 36;
pub const KEY_K: u32 = 37;
pub const KEY_L: u32 = 38;
pub const KEY_SEMICOLON: u32 = 39;
pub const KEY_APOSTROPHE: u32 = 40;
pub const KEY_GRAVE: u32 = 41;
pub const KEY_LEFTSHIFT: u32 = 42;
pub const KEY_BACKSLASH: u32 = 43;
pub const KEY_Z: u32 = 44;
pub const KEY_X: u32 = 45;
pub const KEY_C: u32 = 46;
pub const KEY_V: u32 = 47;
pub const KEY_B: u32 = 48;
pub const KEY_N: u32 = 49;
pub const KEY_M: u32 = 50;
pub const KEY_COMMA: u32 = 51;
pub const KEY_DOT: u32 = 52;
pub const KEY_SLASH: u32 = 53;
pub const KEY_RIGHTSHIFT: u32 = 54;
pub const KEY_LEFTALT: u32 = 56;
pub const KEY_SPACE: u32 = 57;
pub const KEY_F2: u32 = 60;
pub const KEY_F5: u32 = 63;
pub const KEY_KPMINUS: u32 = 74;
pub const KEY_KPPLUS: u32 = 78;
pub const KEY_KPENTER: u32 = 96;
pub const KEY_RIGHTCTRL: u32 = 97;
pub const KEY_RIGHTALT: u32 = 100;
pub const KEY_HOME: u32 = 102;
pub const KEY_UP: u32 = 103;
pub const KEY_PAGEUP: u32 = 104;
pub const KEY_LEFT: u32 = 105;
pub const KEY_RIGHT: u32 = 106;
pub const KEY_END: u32 = 107;
pub const KEY_DOWN: u32 = 108;
pub const KEY_PAGEDOWN: u32 = 109;
pub const KEY_DELETE: u32 = 111;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CursorShape {
    #[default]
    Default,
    Pointer,
    Text,
    Grab,
    Grabbing,
    EwResize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindowEvent {
    Resize {
        width: u32,
        height: u32,
        scale: f32,
    },
    Close,
    Frame,
    PointerMove {
        x: f32,
        y: f32,
    },
    PointerLeave,
    PointerButton {
        button: u32,
        pressed: bool,
        x: f32,
        y: f32,
    },
    PointerScroll {
        dx: f32,
        dy: f32,
    },
    Key {
        keycode: u32,
        pressed: bool,
        modifiers: Modifiers,
        text: Option<char>,
    },
    KeyboardLeave,
}

/// Translates a canonical evdev keycode + Shift state into a printable US-QWERTY ASCII character.
#[allow(clippy::match_same_arms)]
pub fn evdev_to_ascii(keycode: u32, shift: bool) -> Option<char> {
    let ch = match (keycode, shift) {
        (2, false) => '1',
        (2, true) => '!',
        (3, false) => '2',
        (3, true) => '@',
        (4, false) => '3',
        (4, true) => '#',
        (5, false) => '4',
        (5, true) => '$',
        (6, false) => '5',
        (6, true) => '%',
        (7, false) => '6',
        (7, true) => '^',
        (8, false) => '7',
        (8, true) => '&',
        (9, false) => '8',
        (9, true) => '*',
        (10, false) => '9',
        (10, true) => '(',
        (11, false) => '0',
        (11, true) => ')',
        (12, false) => '-',
        (12, true) => '_',
        (13, false) => '=',
        (13, true) => '+',
        (16, false) => 'q',
        (16, true) => 'Q',
        (17, false) => 'w',
        (17, true) => 'W',
        (18, false) => 'e',
        (18, true) => 'E',
        (19, false) => 'r',
        (19, true) => 'R',
        (20, false) => 't',
        (20, true) => 'T',
        (21, false) => 'y',
        (21, true) => 'Y',
        (22, false) => 'u',
        (22, true) => 'U',
        (23, false) => 'i',
        (23, true) => 'I',
        (24, false) => 'o',
        (24, true) => 'O',
        (25, false) => 'p',
        (25, true) => 'P',
        (26, false) => '[',
        (26, true) => '{',
        (27, false) => ']',
        (27, true) => '}',
        (30, false) => 'a',
        (30, true) => 'A',
        (31, false) => 's',
        (31, true) => 'S',
        (32, false) => 'd',
        (32, true) => 'D',
        (33, false) => 'f',
        (33, true) => 'F',
        (34, false) => 'g',
        (34, true) => 'G',
        (35, false) => 'h',
        (35, true) => 'H',
        (36, false) => 'j',
        (36, true) => 'J',
        (37, false) => 'k',
        (37, true) => 'K',
        (38, false) => 'l',
        (38, true) => 'L',
        (39, false) => ';',
        (39, true) => ':',
        (40, false) => '\'',
        (40, true) => '"',
        (41, false) => '`',
        (41, true) => '~',
        (43, false) => '\\',
        (43, true) => '|',
        (44, false) => 'z',
        (44, true) => 'Z',
        (45, false) => 'x',
        (45, true) => 'X',
        (46, false) => 'c',
        (46, true) => 'C',
        (47, false) => 'v',
        (47, true) => 'V',
        (48, false) => 'b',
        (48, true) => 'B',
        (49, false) => 'n',
        (49, true) => 'N',
        (50, false) => 'm',
        (50, true) => 'M',
        (51, false) => ',',
        (51, true) => '<',
        (52, false) => '.',
        (52, true) => '>',
        (53, false) => '/',
        (53, true) => '?',
        (55, _) => '*', // KEY_KPASTERISK
        (57, _) => ' ',
        (71, _) => '7', // KEY_KP7
        (72, _) => '8', // KEY_KP8
        (73, _) => '9', // KEY_KP9
        (74, _) => '-', // KEY_KPMINUS
        (75, _) => '4', // KEY_KP4
        (76, _) => '5', // KEY_KP5
        (77, _) => '6', // KEY_KP6
        (78, _) => '+', // KEY_KPPLUS
        (79, _) => '1', // KEY_KP1
        (80, _) => '2', // KEY_KP2
        (81, _) => '3', // KEY_KP3
        (82, _) => '0', // KEY_KP0
        (83, _) => '.', // KEY_KPDOT
        (98, _) => '/', // KEY_KPSLASH
        _ => return None,
    };
    Some(ch)
}

/// Collapses consecutive `PointerMove` events while preserving relative order
/// with clicks, leaves, keys, scrolls, and resizes.
pub fn coalesce_pointer_moves(events: &mut Vec<WindowEvent>) {
    if events.len() < 2 {
        return;
    }
    let mut write = 0usize;
    for read in 0..events.len() {
        let ev = events[read];
        if matches!(ev, WindowEvent::PointerMove { .. })
            && write > 0
            && matches!(events[write - 1], WindowEvent::PointerMove { .. })
        {
            events[write - 1] = ev;
        } else {
            events[write] = ev;
            write += 1;
        }
    }
    events.truncate(write);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_pointer_moves_collapses_consecutive_motion_only() {
        let mut evs = vec![
            WindowEvent::PointerMove { x: 1.0, y: 1.0 },
            WindowEvent::PointerMove { x: 2.0, y: 2.0 },
            WindowEvent::PointerButton {
                button: BTN_LEFT,
                pressed: true,
                x: 2.0,
                y: 2.0,
            },
            WindowEvent::PointerMove { x: 3.0, y: 3.0 },
            WindowEvent::PointerMove { x: 4.0, y: 4.0 },
        ];
        coalesce_pointer_moves(&mut evs);
        assert_eq!(
            evs,
            vec![
                WindowEvent::PointerMove { x: 2.0, y: 2.0 },
                WindowEvent::PointerButton {
                    button: BTN_LEFT,
                    pressed: true,
                    x: 2.0,
                    y: 2.0,
                },
                WindowEvent::PointerMove { x: 4.0, y: 4.0 },
            ]
        );
    }

    #[test]
    fn evdev_to_ascii_basic_and_shifted() {
        assert_eq!(evdev_to_ascii(KEY_A, false), Some('a'));
        assert_eq!(evdev_to_ascii(KEY_A, true), Some('A'));
        assert_eq!(evdev_to_ascii(KEY_SEMICOLON, true), Some(':'));
        assert_eq!(evdev_to_ascii(KEY_ESC, false), None);
    }
}
