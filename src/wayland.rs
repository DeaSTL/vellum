//! Direct Wayland (`wayland-client`) window, xdg-shell lifecycle, and input handling.
//!
//! Emits normalized physical-pixel pointer events, evdev keyboard events with
//! modifier tracking + ASCII translation, resize/scale notifications, cursor shape
//! management, and `wl_callback` frame pacing.

use std::ffi::c_void;
use std::os::fd::{AsFd, AsRawFd, RawFd};
use wayland_client::backend::{ObjectId, ReadEventsGuard};
use wayland_client::protocol::{
    wl_callback, wl_compositor, wl_keyboard, wl_output, wl_pointer, wl_registry, wl_seat,
    wl_surface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum};
use wayland_protocols::wp::cursor_shape::v1::client::{
    wp_cursor_shape_device_v1::{Shape as WpShape, WpCursorShapeDeviceV1},
    wp_cursor_shape_manager_v1::WpCursorShapeManagerV1,
};
use wayland_protocols::wp::fractional_scale::v1::client::{
    wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
    wp_fractional_scale_v1::{Event as FractionalScaleEvent, WpFractionalScaleV1},
};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

pub use crate::event::{
    BTN_EXTRA, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_SIDE, CursorShape, KEY_0, KEY_1, KEY_2, KEY_3,
    KEY_4, KEY_5, KEY_6, KEY_7, KEY_8, KEY_9, KEY_A, KEY_APOSTROPHE, KEY_B, KEY_BACKSLASH,
    KEY_BACKSPACE, KEY_C, KEY_COMMA, KEY_D, KEY_DELETE, KEY_DOT, KEY_DOWN, KEY_E, KEY_END,
    KEY_ENTER, KEY_EQUAL, KEY_ESC, KEY_F, KEY_F2, KEY_F5, KEY_G, KEY_GRAVE, KEY_H, KEY_HOME, KEY_I,
    KEY_J, KEY_K, KEY_KPENTER, KEY_KPMINUS, KEY_KPPLUS, KEY_L, KEY_LEFT, KEY_LEFTALT,
    KEY_LEFTBRACE, KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_M, KEY_MINUS, KEY_N, KEY_O, KEY_P,
    KEY_PAGEDOWN, KEY_PAGEUP, KEY_Q, KEY_R, KEY_RIGHT, KEY_RIGHTALT, KEY_RIGHTBRACE, KEY_RIGHTCTRL,
    KEY_RIGHTSHIFT, KEY_S, KEY_SEMICOLON, KEY_SLASH, KEY_SPACE, KEY_T, KEY_TAB, KEY_U, KEY_UP,
    KEY_V, KEY_W, KEY_X, KEY_Y, KEY_Z, Modifiers, WindowEvent as WaylandEvent,
    coalesce_pointer_moves, evdev_to_ascii,
};

fn to_wp_shape(shape: CursorShape) -> WpShape {
    match shape {
        CursorShape::Default => WpShape::Default,
        CursorShape::Pointer => WpShape::Pointer,
        CursorShape::Text => WpShape::Text,
        CursorShape::Grab => WpShape::Grab,
        CursorShape::Grabbing => WpShape::Grabbing,
        CursorShape::EwResize => WpShape::EwResize,
    }
}

fn compute_effective_scale(
    has_viewport: bool,
    fractional_scale_num: Option<u32>,
    integer_scale: i32,
) -> f32 {
    if has_viewport && let Some(num) = fractional_scale_num {
        (num as f32 / 120.0).max(0.5)
    } else {
        integer_scale.max(1) as f32
    }
}

fn compute_phys_size(
    width: u32,
    height: u32,
    has_viewport: bool,
    fractional_scale_num: Option<u32>,
    integer_scale: i32,
) -> (u32, u32) {
    if has_viewport && let Some(num) = fractional_scale_num {
        (
            ((width as u64 * num as u64 + 60) / 120).max(1) as u32,
            ((height as u64 * num as u64 + 60) / 120).max(1) as u32,
        )
    } else {
        let s = integer_scale.max(1) as u32;
        (
            width.saturating_mul(s).max(1),
            height.saturating_mul(s).max(1),
        )
    }
}

const MOD_LSHIFT: u8 = 1 << 0;
const MOD_RSHIFT: u8 = 1 << 1;
const MOD_LCTRL: u8 = 1 << 2;
const MOD_RCTRL: u8 = 1 << 3;
const MOD_LALT: u8 = 1 << 4;
const MOD_RALT: u8 = 1 << 5;
const MOD_LMETA: u8 = 1 << 6;
const MOD_RMETA: u8 = 1 << 7;

struct WlState {
    compositor: Option<wl_compositor::WlCompositor>,
    wm_base: Option<xdg_wm_base::XdgWmBase>,
    seat: Option<wl_seat::WlSeat>,
    surface: Option<wl_surface::WlSurface>,
    xdg_surface: Option<xdg_surface::XdgSurface>,
    toplevel: Option<xdg_toplevel::XdgToplevel>,
    pointer: Option<wl_pointer::WlPointer>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    cursor_shape_manager: Option<WpCursorShapeManagerV1>,
    cursor_shape_device: Option<WpCursorShapeDeviceV1>,
    viewporter: Option<WpViewporter>,
    viewport: Option<WpViewport>,
    fractional_scale_manager: Option<WpFractionalScaleManagerV1>,
    fractional_scale: Option<WpFractionalScaleV1>,
    outputs: Vec<(u32, wl_output::WlOutput, i32)>,
    entered_outputs: Vec<ObjectId>,
    has_preferred_buffer_scale: bool,
    pointer_enter_serial: Option<u32>,
    desired_cursor: CursorShape,
    applied_cursor: Option<(u32, CursorShape)>,

    width: u32,
    height: u32,
    fractional_scale_num: Option<u32>,
    integer_scale: i32,
    configured: bool,
    frame_cb_pending: bool,

    mouse_x: f32,
    mouse_y: f32,
    modifiers: Modifiers,
    held_mods: u8,
    super_held: bool,
    keyboard_focused: bool,
    repeat_rate: i32,
    repeat_delay: i32,
    xkb: XkbState,
    events: Vec<WaylandEvent>,
}

// ── Zero-crate libxkbcommon FFI for native Wayland keymaps, CapsLock, numpad, & UTF-8 ──
#[repr(C)]
struct XkbContext {
    _private: [u8; 0],
}
#[repr(C)]
struct XkbKeymap {
    _private: [u8; 0],
}
#[repr(C)]
struct XkbStateRaw {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn xkb_context_new(flags: u32) -> *mut XkbContext;
    fn xkb_context_unref(ctx: *mut XkbContext);
    fn xkb_keymap_new_from_string(
        ctx: *mut XkbContext,
        string: *const libc::c_char,
        format: u32,
        flags: u32,
    ) -> *mut XkbKeymap;
    fn xkb_keymap_unref(keymap: *mut XkbKeymap);
    fn xkb_state_new(keymap: *mut XkbKeymap) -> *mut XkbStateRaw;
    fn xkb_state_unref(state: *mut XkbStateRaw);
    fn xkb_state_update_mask(
        state: *mut XkbStateRaw,
        depressed_mods: u32,
        latched_mods: u32,
        locked_mods: u32,
        depressed_layout: u32,
        latched_layout: u32,
        locked_layout: u32,
    ) -> u32;
    fn xkb_state_key_get_utf8(
        state: *mut XkbStateRaw,
        key: u32,
        buffer: *mut libc::c_char,
        size: usize,
    ) -> libc::c_int;
}

struct XkbState {
    ctx: *mut XkbContext,
    keymap: *mut XkbKeymap,
    state: *mut XkbStateRaw,
}

impl XkbState {
    fn new() -> Self {
        let ctx = unsafe { xkb_context_new(0) };
        Self {
            ctx,
            keymap: std::ptr::null_mut(),
            state: std::ptr::null_mut(),
        }
    }

    fn load_keymap_fd(&mut self, fd: RawFd, size: u32) {
        if self.ctx.is_null() || size == 0 {
            return;
        }
        let map_len = size as usize;
        let ptr = unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            );
            if p == libc::MAP_FAILED {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            } else {
                p
            }
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return;
        }
        let new_keymap = unsafe {
            // XKB_KEYMAP_FORMAT_TEXT_V1 = 1
            xkb_keymap_new_from_string(self.ctx, ptr.cast::<libc::c_char>(), 1, 0)
        };
        unsafe {
            libc::munmap(ptr, map_len);
        }
        if new_keymap.is_null() {
            return;
        }
        let new_state = unsafe { xkb_state_new(new_keymap) };
        if new_state.is_null() {
            unsafe { xkb_keymap_unref(new_keymap) };
            return;
        }
        if !self.state.is_null() {
            unsafe { xkb_state_unref(self.state) };
        }
        if !self.keymap.is_null() {
            unsafe { xkb_keymap_unref(self.keymap) };
        }
        self.keymap = new_keymap;
        self.state = new_state;
    }

    fn is_loaded(&self) -> bool {
        !self.state.is_null()
    }

    fn update_mask(&mut self, depressed: u32, latched: u32, locked: u32, group: u32) {
        if !self.state.is_null() {
            unsafe {
                xkb_state_update_mask(self.state, depressed, latched, locked, 0, 0, group);
            }
        }
    }

    fn key_char(&self, evdev_key: u32) -> Option<char> {
        if self.state.is_null() {
            return None;
        }
        let mut buf = [0u8; 16];
        let n = unsafe {
            xkb_state_key_get_utf8(
                self.state,
                evdev_key.saturating_add(8),
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
            )
        };
        if n <= 0 {
            return None;
        }
        let slice = &buf[..(n as usize).min(buf.len() - 1)];
        let s = std::str::from_utf8(slice).ok()?;
        let ch = s.chars().next()?;
        if ch.is_control() { None } else { Some(ch) }
    }
}

impl Drop for XkbState {
    fn drop(&mut self) {
        unsafe {
            if !self.state.is_null() {
                xkb_state_unref(self.state);
            }
            if !self.keymap.is_null() {
                xkb_keymap_unref(self.keymap);
            }
            if !self.ctx.is_null() {
                xkb_context_unref(self.ctx);
            }
        }
    }
}

impl WlState {
    fn new(width: u32, height: u32) -> Self {
        Self {
            compositor: None,
            wm_base: None,
            seat: None,
            surface: None,
            xdg_surface: None,
            toplevel: None,
            pointer: None,
            keyboard: None,
            cursor_shape_manager: None,
            cursor_shape_device: None,
            viewporter: None,
            viewport: None,
            fractional_scale_manager: None,
            fractional_scale: None,
            outputs: Vec::new(),
            entered_outputs: Vec::new(),
            has_preferred_buffer_scale: false,
            pointer_enter_serial: None,
            desired_cursor: CursorShape::Default,
            applied_cursor: None,
            width,
            height,
            fractional_scale_num: None,
            integer_scale: 1,
            configured: false,
            frame_cb_pending: false,
            mouse_x: -1.0,
            mouse_y: -1.0,
            modifiers: Modifiers::default(),
            held_mods: 0,
            super_held: false,
            keyboard_focused: false,
            repeat_rate: 25,
            repeat_delay: 400,
            xkb: XkbState::new(),
            events: Vec::with_capacity(32),
        }
    }

    fn effective_scale(&self) -> f32 {
        compute_effective_scale(
            self.viewport.is_some(),
            self.fractional_scale_num,
            self.integer_scale,
        )
    }

    fn phys_size(&self) -> (u32, u32) {
        compute_phys_size(
            self.width,
            self.height,
            self.viewport.is_some(),
            self.fractional_scale_num,
            self.integer_scale,
        )
    }

    fn sync_surface_scale(&self) {
        let Some(surface) = &self.surface else {
            return;
        };
        if let Some(vp) = &self.viewport
            && self.fractional_scale_num.is_some()
        {
            if surface.version() >= 3 {
                surface.set_buffer_scale(1);
            }
            vp.set_destination(self.width.max(1) as i32, self.height.max(1) as i32);
        } else {
            if surface.version() >= 3 {
                surface.set_buffer_scale(self.integer_scale.max(1));
            }
            if let Some(vp) = &self.viewport {
                vp.set_destination(-1, -1);
            }
        }
    }

    fn push_resize_event(&mut self) {
        self.sync_surface_scale();
        let (pw, ph) = self.phys_size();
        self.events.push(WaylandEvent::Resize {
            width: pw,
            height: ph,
            scale: self.effective_scale(),
        });
    }

    fn ensure_scale_objects(&mut self, qh: &QueueHandle<Self>) {
        let Some(surface) = &self.surface else {
            return;
        };
        let mut created_viewport = false;
        if self.viewport.is_none()
            && let Some(vp_mgr) = &self.viewporter
        {
            self.viewport = Some(vp_mgr.get_viewport(surface, qh, ()));
            created_viewport = true;
        }
        if self.fractional_scale.is_none()
            && let Some(frac_mgr) = &self.fractional_scale_manager
        {
            self.fractional_scale = Some(frac_mgr.get_fractional_scale(surface, qh, ()));
        }
        if created_viewport && self.fractional_scale_num.is_some() {
            self.push_resize_event();
        }
    }

    fn recompute_output_integer_scale(&mut self) {
        if self.has_preferred_buffer_scale || self.entered_outputs.is_empty() {
            return;
        }
        let max_scale = self
            .entered_outputs
            .iter()
            .filter_map(|id| {
                self.outputs
                    .iter()
                    .find(|(_, out, _)| &out.id() == id)
                    .map(|(_, _, scale)| *scale)
            })
            .max()
            .unwrap_or(1)
            .max(1);
        if max_scale != self.integer_scale {
            self.integer_scale = max_scale;
            self.push_resize_event();
        }
    }

    fn ensure_cursor_shape_device(&mut self, qh: &QueueHandle<Self>) {
        if self.cursor_shape_device.is_none()
            && let (Some(mgr), Some(ptr)) = (&self.cursor_shape_manager, &self.pointer)
        {
            self.cursor_shape_device = Some(mgr.get_pointer(ptr, qh, ()));
        }
    }

    fn apply_cursor_shape(&mut self) -> bool {
        let (Some(serial), Some(device)) = (self.pointer_enter_serial, &self.cursor_shape_device)
        else {
            return false;
        };
        let target = (serial, self.desired_cursor);
        if self.applied_cursor == Some(target) {
            return false;
        }
        device.set_shape(serial, to_wp_shape(self.desired_cursor));
        self.applied_cursor = Some(target);
        true
    }

    fn update_held_mod(&mut self, key: u32, pressed: bool) {
        let bit = match key {
            KEY_LEFTSHIFT => MOD_LSHIFT,
            KEY_RIGHTSHIFT => MOD_RSHIFT,
            KEY_LEFTCTRL => MOD_LCTRL,
            KEY_RIGHTCTRL => MOD_RCTRL,
            KEY_LEFTALT => MOD_LALT,
            KEY_RIGHTALT => MOD_RALT,
            125 => MOD_LMETA, // KEY_LEFTMETA
            126 => MOD_RMETA, // KEY_RIGHTMETA
            _ => return,
        };
        if pressed {
            self.held_mods |= bit;
        } else {
            self.held_mods &= !bit;
        }
        self.modifiers.shift = (self.held_mods & (MOD_LSHIFT | MOD_RSHIFT)) != 0;
        self.modifiers.ctrl = (self.held_mods & (MOD_LCTRL | MOD_RCTRL)) != 0;
        self.modifiers.alt = (self.held_mods & (MOD_LALT | MOD_RALT)) != 0;
        self.super_held = (self.held_mods & (MOD_LMETA | MOD_RMETA)) != 0;
    }
}

pub struct WaylandWindow {
    conn: Connection,
    event_queue: EventQueue<WlState>,
    state: WlState,
}

impl WaylandWindow {
    pub fn connect(title: &str, app_id: &str) -> Result<Self, String> {
        Self::connect_sized(title, app_id, 1280, 800)
    }

    pub fn connect_sized(
        title: &str,
        app_id: &str,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let conn = Connection::connect_to_env().map_err(|e| format!("Wayland connect: {e}"))?;
        let mut event_queue = conn.new_event_queue();
        let qh = event_queue.handle();

        let mut state = WlState::new(width, height);
        let display = conn.display();
        let _registry = display.get_registry(&qh, ());
        event_queue
            .roundtrip(&mut state)
            .map_err(|e| format!("Wayland roundtrip: {e}"))?;

        let compositor = state
            .compositor
            .clone()
            .ok_or("compositor missing wl_compositor")?;
        let wm_base = state
            .wm_base
            .clone()
            .ok_or("compositor missing xdg_wm_base")?;

        let surface = compositor.create_surface(&qh, ());
        let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
        let toplevel = xdg_surface.get_toplevel(&qh, ());
        toplevel.set_title(title.to_owned());
        toplevel.set_app_id(app_id.to_owned());

        state.surface = Some(surface);
        state.xdg_surface = Some(xdg_surface);
        state.toplevel = Some(toplevel);
        state.ensure_scale_objects(&qh);
        if let Some(surface) = &state.surface {
            surface.commit();
        }

        while !state.configured {
            event_queue
                .blocking_dispatch(&mut state)
                .map_err(|e| format!("Wayland configure wait: {e}"))?;
            if state.events.iter().any(|e| matches!(e, WaylandEvent::Close)) {
                return Err("window closed before initial configure".to_owned());
            }
        }
        state.events.clear();
        let _ = conn.flush();

        Ok(Self {
            conn,
            event_queue,
            state,
        })
    }

    pub fn fd(&self) -> RawFd {
        self.conn.as_fd().as_raw_fd()
    }

    pub fn display_ptr(&self) -> *mut c_void {
        self.conn.backend().display_ptr().cast::<c_void>()
    }

    pub fn surface_ptr(&self) -> *mut c_void {
        self.state
            .surface
            .as_ref()
            .map_or(std::ptr::null_mut(), |s| s.id().as_ptr().cast::<c_void>())
    }

    pub fn phys_size(&self) -> (u32, u32) {
        self.state.phys_size()
    }

    pub fn scale(&self) -> f32 {
        self.state.effective_scale()
    }

    /// Returns compositor-configured keyboard repeat `(rate_hz, delay_ms)` (defaults `(25, 400)`).
    pub fn repeat_info(&self) -> (i32, i32) {
        (self.state.repeat_rate, self.state.repeat_delay)
    }

    /// Returns `true` while this window holds Wayland keyboard focus (`wl_keyboard.enter`
    /// received and not yet followed by `wl_keyboard.leave`).
    pub fn keyboard_focused(&self) -> bool {
        self.state.keyboard_focused
    }

    pub fn set_title(&self, title: &str) {
        if let Some(toplevel) = &self.state.toplevel {
            toplevel.set_title(title.to_owned());
        }
    }

    pub fn set_cursor_shape(&mut self, shape: CursorShape) {
        self.state.desired_cursor = shape;
        if self.state.apply_cursor_shape() {
            self.flush();
        }
    }

    /// Attaches a `wl_surface.frame` callback to the pending surface state WITHOUT calling
    /// `wl_surface.commit()`. Call right before `VkRenderer::render()` so the callback is
    /// committed atomically by `vkQueuePresentKHR`.
    pub fn arm_frame_callback(&mut self) -> bool {
        if self.state.frame_cb_pending {
            return true;
        }
        if let Some(surface) = &self.state.surface {
            let qh = self.event_queue.handle();
            let _cb = surface.frame(&qh, ());
            self.state.frame_cb_pending = true;
            return true;
        }
        false
    }

    pub fn request_frame(&mut self) {
        if self.state.frame_cb_pending {
            return;
        }
        if let Some(surface) = &self.state.surface {
            let qh = self.event_queue.handle();
            let _cb = surface.frame(&qh, ());
            surface.commit();
            self.state.frame_cb_pending = true;
        }
    }

    pub fn flush(&self) {
        let _ = self.conn.flush();
    }

    pub fn prepare_read(&self) -> Option<ReadEventsGuard> {
        self.event_queue.prepare_read()
    }

    pub fn dispatch_pending(&mut self) -> Result<Vec<WaylandEvent>, String> {
        self.event_queue
            .dispatch_pending(&mut self.state)
            .map_err(|e| format!("Wayland dispatch: {e}"))?;
        coalesce_pointer_moves(&mut self.state.events);
        Ok(std::mem::take(&mut self.state.events))
    }

    pub fn poll_events(&mut self) -> Result<Vec<WaylandEvent>, String> {
        self.flush();
        if let Some(guard) = self.event_queue.prepare_read() {
            let mut pfd = libc::pollfd {
                fd: self.fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 0) };
            if ready > 0 && (pfd.revents & libc::POLLIN) != 0 {
                let _ = guard.read();
            } else {
                drop(guard);
            }
        }
        let events = self.dispatch_pending()?;
        self.flush();
        Ok(events)
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for WlState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind::<wl_compositor::WlCompositor, _, _>(
                        name,
                        version.min(6),
                        qh,
                        (),
                    ));
                }
                "xdg_wm_base" => {
                    state.wm_base = Some(registry.bind::<xdg_wm_base::XdgWmBase, _, _>(
                        name,
                        version.min(6),
                        qh,
                        (),
                    ));
                }
                "wl_seat" => {
                    state.seat = Some(registry.bind::<wl_seat::WlSeat, _, _>(
                        name,
                        version.min(7),
                        qh,
                        (),
                    ));
                }
                "wl_output" => {
                    let output = registry.bind::<wl_output::WlOutput, _, _>(
                        name,
                        version.min(4),
                        qh,
                        (),
                    );
                    state.outputs.push((name, output, 1));
                }
                "wp_viewporter" => {
                    state.viewporter = Some(registry.bind::<WpViewporter, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                    state.ensure_scale_objects(qh);
                }
                "wp_fractional_scale_manager_v1" => {
                    state.fractional_scale_manager =
                        Some(registry.bind::<WpFractionalScaleManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                    state.ensure_scale_objects(qh);
                }
                "wp_cursor_shape_manager_v1" => {
                    state.cursor_shape_manager = Some(registry.bind::<WpCursorShapeManagerV1, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                    state.ensure_cursor_shape_device(qh);
                }
                _ => {}
            },
            wl_registry::Event::GlobalRemove { name } => {
                if let Some(pos) = state.outputs.iter().position(|(n, _, _)| *n == name) {
                    let (_, output, _) = state.outputs.remove(pos);
                    let id = output.id();
                    if output.version() >= 3 {
                        output.release();
                    }
                    state.entered_outputs.retain(|entered| entered != &id);
                    state.recompute_output_integer_scale();
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_compositor::WlCompositor, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &wl_compositor::WlCompositor,
        _: wl_compositor::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_surface::WlSurface,
        event: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_surface::Event::PreferredBufferScale { factor } => {
                state.has_preferred_buffer_scale = true;
                let factor = factor.max(1);
                if factor != state.integer_scale {
                    state.integer_scale = factor;
                    state.push_resize_event();
                }
            }
            wl_surface::Event::Enter { output } => {
                let id = output.id();
                if !state.entered_outputs.contains(&id) {
                    state.entered_outputs.push(id);
                }
                state.recompute_output_integer_scale();
            }
            wl_surface::Event::Leave { output } => {
                let id = output.id();
                state.entered_outputs.retain(|entered| entered != &id);
                state.recompute_output_integer_scale();
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_output::WlOutput, ()> for WlState {
    fn event(
        state: &mut Self,
        output: &wl_output::WlOutput,
        event: wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Scale { factor } = event {
            let id = output.id();
            let factor = factor.max(1);
            if let Some((_, _, scale)) = state.outputs.iter_mut().find(|(_, out, _)| out.id() == id)
            {
                *scale = factor;
            }
            state.recompute_output_integer_scale();
        }
    }
}

impl Dispatch<WpViewporter, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &WpViewporter,
        _: <WpViewporter as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpViewport, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &WpViewport,
        _: <WpViewport as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleManagerV1, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &WpFractionalScaleManagerV1,
        _: <WpFractionalScaleManagerV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleV1, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &WpFractionalScaleV1,
        event: FractionalScaleEvent,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let FractionalScaleEvent::PreferredScale { scale } = event
            && scale > 0
            && state.fractional_scale_num != Some(scale)
        {
            state.fractional_scale_num = Some(scale);
            state.push_resize_event();
        }
    }
}

impl Dispatch<wl_callback::WlCallback, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            state.frame_cb_pending = false;
            state.events.push(WaylandEvent::Frame);
        }
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for WlState {
    fn event(
        _: &mut Self,
        wm: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for WlState {
    fn event(
        state: &mut Self,
        xdg: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg.ack_configure(serial);
            state.configured = true;
            state.push_resize_event();
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure { width, height, .. } => {
                if width > 0 && height > 0 {
                    let (w, h) = (width as u32, height as u32);
                    if w != state.width || h != state.height {
                        state.width = w;
                        state.height = h;
                        state.push_resize_event();
                    }
                }
            }
            xdg_toplevel::Event::Close => state.events.push(WaylandEvent::Close),
            _ => {}
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for WlState {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
                state.ensure_cursor_shape_device(qh);
            }
            if caps.contains(wl_seat::Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let s = state.effective_scale();
        match event {
            wl_pointer::Event::Enter {
                serial,
                surface_x,
                surface_y,
                ..
            } => {
                state.pointer_enter_serial = Some(serial);
                state.applied_cursor = None;
                state.ensure_cursor_shape_device(qh);
                if state.apply_cursor_shape() {
                    let _ = conn.flush();
                }
                state.mouse_x = surface_x as f32 * s;
                state.mouse_y = surface_y as f32 * s;
                state.events.push(WaylandEvent::PointerMove {
                    x: state.mouse_x,
                    y: state.mouse_y,
                });
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state.mouse_x = surface_x as f32 * s;
                state.mouse_y = surface_y as f32 * s;
                state.events.push(WaylandEvent::PointerMove {
                    x: state.mouse_x,
                    y: state.mouse_y,
                });
            }
            wl_pointer::Event::Leave { .. } => {
                state.pointer_enter_serial = None;
                state.applied_cursor = None;
                state.mouse_x = -1.0;
                state.mouse_y = -1.0;
                state.events.push(WaylandEvent::PointerLeave);
            }
            wl_pointer::Event::Button {
                button,
                state: WEnum::Value(btn_state),
                ..
            } => {
                state.events.push(WaylandEvent::PointerButton {
                    button,
                    pressed: btn_state == wl_pointer::ButtonState::Pressed,
                    x: state.mouse_x,
                    y: state.mouse_y,
                });
            }
            wl_pointer::Event::Axis {
                axis: WEnum::Value(axis),
                value,
                ..
            } => match axis {
                wl_pointer::Axis::VerticalScroll => {
                    state.events.push(WaylandEvent::PointerScroll {
                        dx: 0.0,
                        dy: value as f32,
                    });
                }
                wl_pointer::Axis::HorizontalScroll => {
                    state.events.push(WaylandEvent::PointerScroll {
                        dx: value as f32,
                        dy: 0.0,
                    });
                }
                _ => {}
            },
            _ => {}
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd,
                size,
            } => {
                state.xkb.load_keymap_fd(fd.as_raw_fd(), size);
            }
            wl_keyboard::Event::Modifiers {
                mods_depressed,
                mods_latched,
                mods_locked,
                group,
                ..
            } => {
                state
                    .xkb
                    .update_mask(mods_depressed, mods_latched, mods_locked, group);
                state.modifiers.shift = (mods_depressed & (1 << 0)) != 0;
                state.modifiers.ctrl = (mods_depressed & (1 << 2)) != 0;
                state.modifiers.alt = (mods_depressed & (1 << 3)) != 0;
                state.super_held = (mods_depressed & (1 << 6)) != 0;
                if !state.modifiers.shift {
                    state.held_mods &= !(MOD_LSHIFT | MOD_RSHIFT);
                }
                if !state.modifiers.ctrl {
                    state.held_mods &= !(MOD_LCTRL | MOD_RCTRL);
                }
                if !state.modifiers.alt {
                    state.held_mods &= !(MOD_LALT | MOD_RALT);
                }
                if !state.super_held {
                    state.held_mods &= !(MOD_LMETA | MOD_RMETA);
                }
            }
            wl_keyboard::Event::Enter { .. } => {
                state.keyboard_focused = true;
            }
            wl_keyboard::Event::Leave { .. } => {
                state.keyboard_focused = false;
                state.modifiers = Modifiers::default();
                state.held_mods = 0;
                state.super_held = false;
                state.events.push(WaylandEvent::KeyboardLeave);
            }
            wl_keyboard::Event::RepeatInfo { rate, delay } => {
                state.repeat_rate = rate.max(0);
                state.repeat_delay = delay.max(0);
            }
            wl_keyboard::Event::Key {
                key,
                state: WEnum::Value(key_state),
                ..
            } => {
                let pressed = key_state == wl_keyboard::KeyState::Pressed;
                if pressed {
                    state.keyboard_focused = true;
                }
                state.update_held_mod(key, pressed);
                let text = if pressed
                    && !state.modifiers.ctrl
                    && !state.modifiers.alt
                    && !state.super_held
                {
                    if state.xkb.is_loaded() {
                        state.xkb.key_char(key)
                    } else {
                        evdev_to_ascii(key, state.modifiers.shift)
                    }
                } else {
                    None
                };
                state.events.push(WaylandEvent::Key {
                    keycode: key,
                    pressed,
                    modifiers: state.modifiers,
                    text,
                });
            }
            _ => {}
        }
    }
}

impl Dispatch<WpCursorShapeManagerV1, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &WpCursorShapeManagerV1,
        _: <WpCursorShapeManagerV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpCursorShapeDeviceV1, ()> for WlState {
    fn event(
        _: &mut Self,
        _: &WpCursorShapeDeviceV1,
        _: <WpCursorShapeDeviceV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_pointer_moves_collapses_consecutive_motion_only() {
        let mut events = vec![
            WaylandEvent::PointerMove { x: 1.0, y: 2.0 },
            WaylandEvent::PointerMove { x: 3.0, y: 4.0 },
            WaylandEvent::PointerButton {
                button: BTN_SIDE,
                pressed: true,
                x: 3.0,
                y: 4.0,
            },
            WaylandEvent::PointerMove { x: 5.0, y: 6.0 },
            WaylandEvent::PointerMove { x: 7.0, y: 8.0 },
            WaylandEvent::PointerMove { x: 9.0, y: 10.0 },
            WaylandEvent::KeyboardLeave,
        ];
        coalesce_pointer_moves(&mut events);
        assert_eq!(
            events,
            vec![
                WaylandEvent::PointerMove { x: 3.0, y: 4.0 },
                WaylandEvent::PointerButton {
                    button: BTN_SIDE,
                    pressed: true,
                    x: 3.0,
                    y: 4.0,
                },
                WaylandEvent::PointerMove { x: 9.0, y: 10.0 },
                WaylandEvent::KeyboardLeave,
            ]
        );
    }

    #[test]
    fn repeat_info_and_button_constants() {
        assert_eq!(BTN_SIDE, 275);
        assert_eq!(BTN_EXTRA, 276);
        let st = WlState::new(800, 600);
        assert_eq!((st.repeat_rate, st.repeat_delay), (25, 400));
    }

    #[test]
    fn dual_modifier_release_preserves_remaining_side() {
        let mut st = WlState::new(800, 600);
        st.update_held_mod(KEY_LEFTSHIFT, true);
        st.update_held_mod(KEY_RIGHTSHIFT, true);
        assert!(st.modifiers.shift);

        st.update_held_mod(KEY_LEFTSHIFT, false);
        assert!(
            st.modifiers.shift,
            "releasing LeftShift while RightShift is held must keep shift=true"
        );

        st.update_held_mod(KEY_RIGHTSHIFT, false);
        assert!(!st.modifiers.shift);

        st.update_held_mod(KEY_LEFTCTRL, true);
        st.update_held_mod(KEY_RIGHTCTRL, true);
        st.update_held_mod(KEY_RIGHTCTRL, false);
        assert!(st.modifiers.ctrl);
        st.update_held_mod(KEY_LEFTCTRL, false);
        assert!(!st.modifiers.ctrl);
    }
}
