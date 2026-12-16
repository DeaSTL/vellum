//! Direct macOS AppKit (`NSApplication` / `NSWindow` / `CAMetalLayer`) window and input backend.
//!
//! Translates Cocoa mouse, trackpad scroll, keyboard, focus, cursor, and Retina backing-scale
//! events into `vellum::event::WindowEvent` with canonical evdev keycodes so Linux and macOS
//! share 100% of UI event handling logic.

use crate::event::{
    BTN_EXTRA, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_SIDE, CursorShape, KEY_0, KEY_1, KEY_2, KEY_3,
    KEY_4, KEY_5, KEY_6, KEY_7, KEY_8, KEY_9, KEY_A, KEY_APOSTROPHE, KEY_B, KEY_BACKSLASH,
    KEY_BACKSPACE, KEY_C, KEY_COMMA, KEY_D, KEY_DELETE, KEY_DOT, KEY_DOWN, KEY_E, KEY_END,
    KEY_ENTER, KEY_EQUAL, KEY_ESC, KEY_F, KEY_F2, KEY_F5, KEY_G, KEY_GRAVE, KEY_H, KEY_HOME, KEY_I,
    KEY_J, KEY_K, KEY_KPENTER, KEY_KPMINUS, KEY_KPPLUS, KEY_L, KEY_LEFT, KEY_LEFTALT,
    KEY_LEFTBRACE, KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_M, KEY_MINUS, KEY_N, KEY_O, KEY_P,
    KEY_PAGEDOWN, KEY_PAGEUP, KEY_Q, KEY_R, KEY_RIGHT, KEY_RIGHTALT, KEY_RIGHTBRACE, KEY_RIGHTCTRL,
    KEY_RIGHTSHIFT, KEY_S, KEY_SEMICOLON, KEY_SLASH, KEY_SPACE, KEY_T, KEY_TAB, KEY_U, KEY_UP,
    KEY_V, KEY_W, KEY_X, KEY_Y, KEY_Z, Modifiers, WindowEvent, coalesce_pointer_moves,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, Message, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSBackingStoreType, NSColor, NSCursor, NSEvent,
    NSEventMask, NSEventModifierFlags, NSEventType, NSMenu, NSMenuItem, NSPasteboard,
    NSPasteboardTypeString, NSTrackingArea, NSTrackingAreaOptions, NSView, NSWindow,
    NSWindowDelegate, NSWindowStyleMask,
};
use objc2_core_foundation::{CGFloat, CGPoint, CGRect, CGSize};
use objc2_foundation::{
    NSArray, NSDate, NSDefaultRunLoopMode, NSNotification, NSObject, NSObjectProtocol, NSString,
};
use objc2_quartz_core::{CALayer, CAMetalLayer};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

struct SharedState {
    events: Vec<WindowEvent>,
    phys_w: u32,
    phys_h: u32,
    scale: f32,
    focused: bool,
    modifiers: Modifiers,
    pointer_x: f32,
    pointer_y: f32,
    frame_cb_armed: bool,
    frame_cb_deadline: Option<Instant>,
}

impl SharedState {
    fn new(logical_w: u32, logical_h: u32, scale: f32) -> Self {
        let scale = scale.max(1.0);
        Self {
            events: Vec::new(),
            phys_w: ((logical_w as f32 * scale).round() as u32).max(1),
            phys_h: ((logical_h as f32 * scale).round() as u32).max(1),
            scale,
            focused: true,
            modifiers: Modifiers::default(),
            pointer_x: 0.0,
            pointer_y: 0.0,
            frame_cb_armed: false,
            frame_cb_deadline: None,
        }
    }
}

struct ViewIvars {
    state: Rc<RefCell<SharedState>>,
    metal_layer: Retained<CAMetalLayer>,
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ViewIvars]
    struct VellumView;

    impl VellumView {
        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
            true
        }

        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(wantsUpdateLayer))]
        fn wants_update_layer(&self) -> bool {
            true
        }

        #[unsafe(method(makeBackingLayer))]
        fn make_backing_layer(&self) -> *mut CALayer {
            let layer: &CALayer = &self.ivars().metal_layer;
            Retained::autorelease_return(layer.retain())
        }

        #[unsafe(method(keyDown:))]
        fn key_down(&self, event: &NSEvent) {
            self.handle_key_event(event, true);
        }

        #[unsafe(method(keyUp:))]
        fn key_up(&self, event: &NSEvent) {
            self.handle_key_event(event, false);
        }

        #[unsafe(method(flagsChanged:))]
        fn flags_changed(&self, event: &NSEvent) {
            self.handle_flags_changed(event);
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &NSEvent) {
            self.handle_mouse_button(event, BTN_LEFT, true);
        }

        #[unsafe(method(mouseUp:))]
        fn mouse_up(&self, event: &NSEvent) {
            self.handle_mouse_button(event, BTN_LEFT, false);
        }

        #[unsafe(method(rightMouseDown:))]
        fn right_mouse_down(&self, event: &NSEvent) {
            self.handle_mouse_button(event, BTN_RIGHT, true);
        }

        #[unsafe(method(rightMouseUp:))]
        fn right_mouse_up(&self, event: &NSEvent) {
            self.handle_mouse_button(event, BTN_RIGHT, false);
        }

        #[unsafe(method(otherMouseDown:))]
        fn other_mouse_down(&self, event: &NSEvent) {
            let btn = map_other_mouse_button(event.buttonNumber());
            self.handle_mouse_button(event, btn, true);
        }

        #[unsafe(method(otherMouseUp:))]
        fn other_mouse_up(&self, event: &NSEvent) {
            let btn = map_other_mouse_button(event.buttonNumber());
            self.handle_mouse_button(event, btn, false);
        }

        #[unsafe(method(mouseMoved:))]
        fn mouse_moved(&self, event: &NSEvent) {
            self.handle_mouse_move(event);
        }

        #[unsafe(method(mouseDragged:))]
        fn mouse_dragged(&self, event: &NSEvent) {
            self.handle_mouse_move(event);
        }

        #[unsafe(method(rightMouseDragged:))]
        fn right_mouse_dragged(&self, event: &NSEvent) {
            self.handle_mouse_move(event);
        }

        #[unsafe(method(otherMouseDragged:))]
        fn other_mouse_dragged(&self, event: &NSEvent) {
            self.handle_mouse_move(event);
        }

        #[unsafe(method(mouseExited:))]
        fn mouse_exited(&self, _event: &NSEvent) {
            let mut st = self.ivars().state.borrow_mut();
            st.events.push(WindowEvent::PointerLeave);
        }

        #[unsafe(method(scrollWheel:))]
        fn scroll_wheel(&self, event: &NSEvent) {
            let precise = event.hasPreciseScrollingDeltas();
            // Wayland positive dy scrolls down; Cocoa positive scrollingDeltaY scrolls up.
            let (dx, dy) = if precise {
                (
                    -(event.scrollingDeltaX() as f32),
                    -(event.scrollingDeltaY() as f32),
                )
            } else {
                (
                    -(event.scrollingDeltaX() as f32) * 15.0,
                    -(event.scrollingDeltaY() as f32) * 15.0,
                )
            };
            if dx != 0.0 || dy != 0.0 {
                let mut st = self.ivars().state.borrow_mut();
                st.events.push(WindowEvent::PointerScroll { dx, dy });
            }
        }
    }
);

impl VellumView {
    fn new(
        mtm: MainThreadMarker,
        frame: CGRect,
        state: Rc<RefCell<SharedState>>,
        metal_layer: Retained<CAMetalLayer>,
    ) -> Retained<Self> {
        let this = mtm.alloc::<Self>().set_ivars(ViewIvars { state, metal_layer });
        let view: Retained<Self> = unsafe { msg_send![super(this), initWithFrame: frame] };
        view.setWantsLayer(true);
        let opts = NSTrackingAreaOptions::MouseMoved
            | NSTrackingAreaOptions::MouseEnteredAndExited
            | NSTrackingAreaOptions::ActiveAlways
            | NSTrackingAreaOptions::InVisibleRect;
        let area = unsafe {
            NSTrackingArea::initWithRect_options_owner_userInfo(
                mtm.alloc(),
                frame,
                opts,
                Some(&view),
                None,
            )
        };
        view.addTrackingArea(&area);
        view
    }

    fn event_phys_pos(&self, event: &NSEvent) -> (f32, f32) {
        let loc = event.locationInWindow();
        let pt = self.convertPoint_fromView(loc, None);
        let scale = self.ivars().state.borrow().scale;
        ((pt.x as f32) * scale, (pt.y as f32) * scale)
    }

    fn handle_mouse_move(&self, event: &NSEvent) {
        let (x, y) = self.event_phys_pos(event);
        let mut st = self.ivars().state.borrow_mut();
        st.pointer_x = x;
        st.pointer_y = y;
        st.events.push(WindowEvent::PointerMove { x, y });
    }

    fn handle_mouse_button(&self, event: &NSEvent, button: u32, pressed: bool) {
        let (x, y) = self.event_phys_pos(event);
        let mut st = self.ivars().state.borrow_mut();
        st.pointer_x = x;
        st.pointer_y = y;
        st.events.push(WindowEvent::PointerButton {
            button,
            pressed,
            x,
            y,
        });
    }

    fn handle_key_event(&self, event: &NSEvent, pressed: bool) {
        let flags = event.modifierFlags();
        let cmd = flags.contains(NSEventModifierFlags::Command);
        let mac_kc = event.keyCode();

        // Standard macOS Cmd+Q / Cmd+W closes the window cleanly.
        if pressed && cmd && matches!(mac_kc, 12 | 13) {
            self.ivars().state.borrow_mut().events.push(WindowEvent::Close);
            return;
        }

        // Ignore OS key-repeat events if we let apps drive their own repeat, OR emit them cleanly:
        // emitting repeats as Key { pressed: true } matches macOS native repeat rate seamlessly
        // because we report repeat_info = (0, 0) so apps do not double-repeat.
        let Some(keycode) = mac_keycode_to_evdev(mac_kc) else {
            return;
        };

        let mut modifiers = modifiers_from_flags(flags);
        // Support Cmd+C / Cmd+V / Cmd+X / Cmd+A / Cmd+K / Cmd+F ergonomics alongside Ctrl.
        if cmd && !modifiers.ctrl {
            modifiers.ctrl = true;
        }

        let text = if pressed && !modifiers.ctrl && !modifiers.alt && !cmd {
            extract_printable_char(event)
        } else {
            None
        };

        let mut st = self.ivars().state.borrow_mut();
        st.modifiers = modifiers;
        st.events.push(WindowEvent::Key {
            keycode,
            pressed,
            modifiers,
            text,
        });
    }

    fn handle_flags_changed(&self, event: &NSEvent) {
        let flags = event.modifierFlags();
        let new_mods = modifiers_from_flags(flags);
        let mac_kc = event.keyCode();
        let keycode = mac_keycode_to_evdev(mac_kc);

        let mut st = self.ivars().state.borrow_mut();
        let prev = st.modifiers;
        st.modifiers = new_mods;

        if let Some(kc) = keycode {
            let pressed = match kc {
                KEY_LEFTSHIFT | KEY_RIGHTSHIFT => new_mods.shift,
                KEY_LEFTCTRL | KEY_RIGHTCTRL => new_mods.ctrl,
                KEY_LEFTALT | KEY_RIGHTALT => new_mods.alt,
                _ => return,
            };
            if prev != new_mods {
                st.events.push(WindowEvent::Key {
                    keycode: kc,
                    pressed,
                    modifiers: new_mods,
                    text: None,
                });
            }
        }
    }
}

struct DelegateIvars {
    state: Rc<RefCell<SharedState>>,
    metal_layer: Retained<CAMetalLayer>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = DelegateIvars]
    struct VellumWindowDelegate;

    unsafe impl NSObjectProtocol for VellumWindowDelegate {}

    unsafe impl NSWindowDelegate for VellumWindowDelegate {
        #[unsafe(method(windowShouldClose:))]
        fn window_should_close(&self, _sender: &NSWindow) -> bool {
            self.ivars().state.borrow_mut().events.push(WindowEvent::Close);
            false
        }

        #[unsafe(method(windowDidResize:))]
        fn window_did_resize(&self, notification: &NSNotification) {
            self.sync_geometry_from_notification(notification);
        }

        #[unsafe(method(windowDidChangeBackingProperties:))]
        fn window_did_change_backing_properties(&self, notification: &NSNotification) {
            self.sync_geometry_from_notification(notification);
        }

        #[unsafe(method(windowDidBecomeKey:))]
        fn window_did_become_key(&self, _notification: &NSNotification) {
            self.ivars().state.borrow_mut().focused = true;
        }

        #[unsafe(method(windowDidResignKey:))]
        fn window_did_resign_key(&self, _notification: &NSNotification) {
            let mut st = self.ivars().state.borrow_mut();
            st.focused = false;
            st.modifiers = Modifiers::default();
            st.events.push(WindowEvent::KeyboardLeave);
        }
    }
);

impl VellumWindowDelegate {
    fn new(
        mtm: MainThreadMarker,
        state: Rc<RefCell<SharedState>>,
        metal_layer: Retained<CAMetalLayer>,
    ) -> Retained<Self> {
        let this = mtm
            .alloc::<Self>()
            .set_ivars(DelegateIvars { state, metal_layer });
        unsafe { msg_send![super(this), init] }
    }

    fn sync_geometry_from_notification(&self, notification: &NSNotification) {
        let Some(obj) = notification.object() else {
            return;
        };
        let Ok(win) = obj.downcast::<NSWindow>() else {
            return;
        };
        let Some(content) = win.contentView() else {
            return;
        };
        let bounds = content.bounds();
        let scale = (win.backingScaleFactor() as f32).max(1.0);
        let pw = ((bounds.size.width as f32 * scale).round() as u32).max(1);
        let ph = ((bounds.size.height as f32 * scale).round() as u32).max(1);

        self.ivars().metal_layer.setContentsScale(scale as CGFloat);
        self.ivars().metal_layer.setDrawableSize(CGSize {
            width: pw as CGFloat,
            height: ph as CGFloat,
        });

        let mut st = self.ivars().state.borrow_mut();
        if st.phys_w != pw || st.phys_h != ph || (st.scale - scale).abs() > 1e-3 {
            st.phys_w = pw;
            st.phys_h = ph;
            st.scale = scale;
            st.events.push(WindowEvent::Resize {
                width: pw,
                height: ph,
                scale,
            });
        }
    }
}

pub struct CocoaWindow {
    mtm: MainThreadMarker,
    app: Retained<NSApplication>,
    window: Retained<NSWindow>,
    _view: Retained<VellumView>,
    _delegate: Retained<VellumWindowDelegate>,
    metal_layer: Retained<CAMetalLayer>,
    state: Rc<RefCell<SharedState>>,
    desired_cursor: CursorShape,
    applied_cursor: CursorShape,
}

impl CocoaWindow {
    pub fn connect(title: &str, app_id: &str) -> Result<Self, String> {
        Self::connect_sized(title, app_id, 1280, 800)
    }

    pub fn connect_sized(
        title: &str,
        _app_id: &str,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let mtm = MainThreadMarker::new()
            .ok_or_else(|| "CocoaWindow must be created on the main thread".to_owned())?;
        let app = NSApplication::sharedApplication(mtm);
        app.setActivationPolicy(NSApplicationActivationPolicy::Regular);

        install_minimal_menu(mtm, &app, title);

        let rect = CGRect {
            origin: CGPoint { x: 100.0, y: 100.0 },
            size: CGSize {
                width: width.max(1) as CGFloat,
                height: height.max(1) as CGFloat,
            },
        };
        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;

        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                mtm.alloc(),
                rect,
                style,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        unsafe { window.setReleasedWhenClosed(false) };
        window.setTitle(&NSString::from_str(title));
        window.setAcceptsMouseMovedEvents(true);
        window.setOpaque(false);
        window.setBackgroundColor(Some(&NSColor::clearColor()));

        let scale = (window.backingScaleFactor() as f32).max(1.0);
        let state = Rc::new(RefCell::new(SharedState::new(width, height, scale)));

        let metal_layer = CAMetalLayer::new();
        metal_layer.setContentsScale(scale as CGFloat);
        let (pw, ph) = {
            let st = state.borrow();
            (st.phys_w, st.phys_h)
        };
        metal_layer.setDrawableSize(CGSize {
            width: pw as CGFloat,
            height: ph as CGFloat,
        });

        let content_frame = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: rect.size,
        };
        let view = VellumView::new(mtm, content_frame, Rc::clone(&state), metal_layer.clone());
        window.setContentView(Some(&view));
        window.makeFirstResponder(Some(&view));

        let delegate = VellumWindowDelegate::new(mtm, Rc::clone(&state), metal_layer.clone());
        let proto: &ProtocolObject<dyn NSWindowDelegate> = ProtocolObject::from_ref(&*delegate);
        window.setDelegate(Some(proto));

        window.center();
        window.makeKeyAndOrderFront(None);
        #[allow(deprecated)]
        app.activateIgnoringOtherApps(true);
        app.finishLaunching();

        Ok(Self {
            mtm,
            app,
            window,
            _view: view,
            _delegate: delegate,
            metal_layer,
            state,
            desired_cursor: CursorShape::Default,
            applied_cursor: CursorShape::Default,
        })
    }

    pub(crate) fn metal_layer(&self) -> Retained<CAMetalLayer> {
        self.metal_layer.clone()
    }

    pub(crate) fn set_window_opaque(&self, opaque: bool) {
        self.window.setOpaque(opaque);
        if opaque {
            self.window
                .setBackgroundColor(Some(&NSColor::blackColor()));
        } else {
            self.window
                .setBackgroundColor(Some(&NSColor::clearColor()));
        }
    }

    pub fn phys_size(&self) -> (u32, u32) {
        let st = self.state.borrow();
        (st.phys_w, st.phys_h)
    }

    pub fn scale(&self) -> f32 {
        self.state.borrow().scale
    }

    /// On macOS AppKit delivers native OS key-repeat events directly, so we report `(0, 0)`
    /// to tell apps not to start a second synthetic repeat timer.
    pub fn repeat_info(&self) -> (i32, i32) {
        (0, 0)
    }

    pub fn keyboard_focused(&self) -> bool {
        self.state.borrow().focused
    }

    pub fn set_title(&self, title: &str) {
        self.window.setTitle(&NSString::from_str(title));
    }

    pub fn set_cursor_shape(&mut self, shape: CursorShape) {
        self.desired_cursor = shape;
        if self.desired_cursor != self.applied_cursor {
            apply_cursor(shape);
            self.applied_cursor = shape;
        }
    }

    pub fn arm_frame_callback(&mut self) -> bool {
        let mut st = self.state.borrow_mut();
        if !st.frame_cb_armed {
            st.frame_cb_armed = true;
            st.frame_cb_deadline = Some(Instant::now() + Duration::from_millis(16));
        }
        true
    }

    pub fn request_frame(&mut self) {
        let _ = self.arm_frame_callback();
    }

    pub fn flush(&self) {}

    pub(crate) fn has_pending_events(&self) -> bool {
        !self.state.borrow().events.is_empty()
    }

    pub(crate) fn next_frame_deadline(&self) -> Option<Instant> {
        let st = self.state.borrow();
        if st.frame_cb_armed {
            st.frame_cb_deadline
        } else {
            None
        }
    }

    pub(crate) fn check_frame_callback(&mut self) -> bool {
        let mut st = self.state.borrow_mut();
        if st.frame_cb_armed
            && st
                .frame_cb_deadline
                .is_some_and(|dl| Instant::now() >= dl)
        {
            st.frame_cb_armed = false;
            st.frame_cb_deadline = None;
            st.events.push(WindowEvent::Frame);
            return true;
        }
        false
    }

    /// Pumps one blocking wait in AppKit's run loop (sleeping in `CFRunLoop` with 0 CPU)
    /// until either a Cocoa event arrives, the reactor's `CFFileDescriptor` posts a wake event,
    /// or `timeout` elapses.
    pub(crate) fn pump_cocoa_wait(&mut self, timeout: Option<Duration>) {
        let until = match timeout {
            Some(dur) => NSDate::dateWithTimeIntervalSinceNow(dur.as_secs_f64()),
            None => NSDate::distantFuture(),
        };
        let mode = unsafe { NSDefaultRunLoopMode };
        if let Some(ev) = self.app.nextEventMatchingMask_untilDate_inMode_dequeue(
            NSEventMask::Any,
            Some(&until),
            mode,
            true,
        ) && ev.r#type() != NSEventType::ApplicationDefined
        {
            self.app.sendEvent(&ev);
        }
        self.pump_cocoa_nonblocking();
    }

    pub(crate) fn pump_cocoa_nonblocking(&mut self) {
        let mode = unsafe { NSDefaultRunLoopMode };
        let past = NSDate::distantPast();
        while let Some(ev) = self.app.nextEventMatchingMask_untilDate_inMode_dequeue(
            NSEventMask::Any,
            Some(&past),
            mode,
            true,
        ) {
            if ev.r#type() != NSEventType::ApplicationDefined {
                self.app.sendEvent(&ev);
            }
        }
        self.check_frame_callback();
    }

    pub fn dispatch_pending(&mut self) -> Result<Vec<WindowEvent>, String> {
        self.pump_cocoa_nonblocking();
        let mut st = self.state.borrow_mut();
        coalesce_pointer_moves(&mut st.events);
        Ok(std::mem::take(&mut st.events))
    }

    pub fn poll_events(&mut self) -> Result<Vec<WindowEvent>, String> {
        self.dispatch_pending()
    }

    /// Posts a synthetic `ApplicationDefined` event to wake `nextEventMatchingMask` on the main thread.
    pub(crate) fn post_wakeup(mtm: MainThreadMarker) {
        let app = NSApplication::sharedApplication(mtm);
        if let Some(ev) = NSEvent::otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2(
            NSEventType::ApplicationDefined,
            CGPoint { x: 0.0, y: 0.0 },
            NSEventModifierFlags::empty(),
            0.0,
            0,
            None,
            0,
            0,
            0,
        ) {
            app.postEvent_atStart(&ev, true);
        }
    }

    pub(crate) fn main_thread_marker(&self) -> MainThreadMarker {
        self.mtm
    }
}

fn install_minimal_menu(mtm: MainThreadMarker, app: &NSApplication, title: &str) {
    let menubar = NSMenu::new(mtm);
    let app_menu_item = NSMenuItem::new(mtm);
    menubar.addItem(&app_menu_item);

    let app_menu = NSMenu::new(mtm);
    let quit_title = NSString::from_str(&format!("Quit {title}"));
    let quit_key = NSString::from_str("q");
    let quit_item = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            mtm.alloc(),
            &quit_title,
            Some(sel!(terminate:)),
            &quit_key,
        )
    };
    app_menu.addItem(&quit_item);
    app_menu_item.setSubmenu(Some(&app_menu));
    app.setMainMenu(Some(&menubar));
}

fn apply_cursor(shape: CursorShape) {
    let cursor = match shape {
        CursorShape::Default => NSCursor::arrowCursor(),
        CursorShape::Pointer => NSCursor::pointingHandCursor(),
        CursorShape::Text => NSCursor::IBeamCursor(),
        CursorShape::Grab => NSCursor::openHandCursor(),
        CursorShape::Grabbing => NSCursor::closedHandCursor(),
        #[allow(deprecated)]
        CursorShape::EwResize => NSCursor::resizeLeftRightCursor(),
    };
    cursor.set();
}

fn map_other_mouse_button(num: isize) -> u32 {
    match num {
        3 => BTN_SIDE,
        4 => BTN_EXTRA,
        _ => BTN_MIDDLE,
    }
}

fn modifiers_from_flags(flags: NSEventModifierFlags) -> Modifiers {
    Modifiers {
        shift: flags.contains(NSEventModifierFlags::Shift),
        ctrl: flags.contains(NSEventModifierFlags::Control),
        alt: flags.contains(NSEventModifierFlags::Option),
    }
}

fn extract_printable_char(event: &NSEvent) -> Option<char> {
    let chars = event.characters()?;
    let s = chars.to_string();
    let mut it = s.chars();
    let ch = it.next()?;
    if it.next().is_some() {
        return None;
    }
    // Filter out control characters and Apple Private Use Area function keys (U+F700..=U+F8FF).
    if ch.is_control() || ('\u{F700}'..='\u{F8FF}').contains(&ch) {
        return None;
    }
    Some(ch)
}

/// Maps macOS virtual keycodes (`HIToolbox/Events.h` `kVK_*`) to canonical evdev keycodes.
#[allow(clippy::match_same_arms)]
pub(crate) fn mac_keycode_to_evdev(mac_kc: u16) -> Option<u32> {
    let kc = match mac_kc {
        0x00 => KEY_A,
        0x01 => KEY_S,
        0x02 => KEY_D,
        0x03 => KEY_F,
        0x04 => KEY_H,
        0x05 => KEY_G,
        0x06 => KEY_Z,
        0x07 => KEY_X,
        0x08 => KEY_C,
        0x09 => KEY_V,
        0x0B => KEY_B,
        0x0C => KEY_Q,
        0x0D => KEY_W,
        0x0E => KEY_E,
        0x0F => KEY_R,
        0x10 => KEY_Y,
        0x11 => KEY_T,
        0x12 => KEY_1,
        0x13 => KEY_2,
        0x14 => KEY_3,
        0x15 => KEY_4,
        0x16 => KEY_6,
        0x17 => KEY_5,
        0x18 => KEY_EQUAL,
        0x19 => KEY_9,
        0x1A => KEY_7,
        0x1B => KEY_MINUS,
        0x1C => KEY_8,
        0x1D => KEY_0,
        0x1E => KEY_RIGHTBRACE,
        0x1F => KEY_O,
        0x20 => KEY_U,
        0x21 => KEY_LEFTBRACE,
        0x22 => KEY_I,
        0x23 => KEY_P,
        0x24 => KEY_ENTER,
        0x25 => KEY_L,
        0x26 => KEY_J,
        0x27 => KEY_APOSTROPHE,
        0x28 => KEY_K,
        0x29 => KEY_SEMICOLON,
        0x2A => KEY_BACKSLASH,
        0x2B => KEY_COMMA,
        0x2C => KEY_SLASH,
        0x2D => KEY_N,
        0x2E => KEY_M,
        0x2F => KEY_DOT,
        0x30 => KEY_TAB,
        0x31 => KEY_SPACE,
        0x32 => KEY_GRAVE,
        0x33 => KEY_BACKSPACE,
        0x35 => KEY_ESC,
        0x38 => KEY_LEFTSHIFT,
        0x3A => KEY_LEFTALT,
        0x3B => KEY_LEFTCTRL,
        0x3C => KEY_RIGHTSHIFT,
        0x3D => KEY_RIGHTALT,
        0x3E => KEY_RIGHTCTRL,
        0x45 => KEY_KPPLUS,
        0x4E => KEY_KPMINUS,
        0x4C => KEY_KPENTER,
        0x60 => KEY_F5,
        0x73 => KEY_HOME,
        0x74 => KEY_PAGEUP,
        0x75 => KEY_DELETE,
        0x77 => KEY_END,
        0x78 => KEY_F2,
        0x79 => KEY_PAGEDOWN,
        0x7B => KEY_LEFT,
        0x7C => KEY_RIGHT,
        0x7D => KEY_DOWN,
        0x7E => KEY_UP,
        _ => return None,
    };
    Some(kc)
}

/// Reads plain UTF-8 text from the macOS system pasteboard (`NSPasteboard`).
pub(crate) fn read_pasteboard() -> Option<String> {
    let pb = NSPasteboard::generalPasteboard();
    let ty = unsafe { NSPasteboardTypeString };
    let text = pb.stringForType(ty)?;
    Some(text.to_string())
}

/// Writes plain UTF-8 text to the macOS system pasteboard (`NSPasteboard`).
pub(crate) fn write_pasteboard(text: &str) {
    let pb = NSPasteboard::generalPasteboard();
    pb.clearContents();
    let ty = unsafe { NSPasteboardTypeString };
    let ns_text = NSString::from_str(text);
    let objects = NSArray::from_retained_slice(&[ns_text]);
    let _: bool = unsafe { msg_send![&pb, setString: &*objects.objectAtIndex(0), forType: ty] };
}
