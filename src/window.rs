//! Cross-platform window facade (`WaylandWindow` on Linux, `CocoaWindow` on macOS).

use crate::event::{CursorShape, WindowEvent};

#[cfg(target_os = "linux")]
use crate::wayland::WaylandWindow as BackendWindow;
#[cfg(target_os = "macos")]
use crate::macos_window::CocoaWindow as BackendWindow;

pub struct Window {
    inner: BackendWindow,
}

impl Window {
    pub fn connect(title: &str, app_id: &str) -> Result<Self, String> {
        Ok(Self {
            inner: BackendWindow::connect(title, app_id)?,
        })
    }

    pub fn connect_sized(
        title: &str,
        app_id: &str,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        Ok(Self {
            inner: BackendWindow::connect_sized(title, app_id, width, height)?,
        })
    }

    pub fn phys_size(&self) -> (u32, u32) {
        self.inner.phys_size()
    }

    pub fn scale(&self) -> f32 {
        self.inner.scale()
    }

    pub fn repeat_info(&self) -> (i32, i32) {
        self.inner.repeat_info()
    }

    pub fn keyboard_focused(&self) -> bool {
        self.inner.keyboard_focused()
    }

    pub fn set_title(&self, title: &str) {
        self.inner.set_title(title);
    }

    pub fn set_cursor_shape(&mut self, shape: CursorShape) {
        self.inner.set_cursor_shape(shape);
    }

    pub fn arm_frame_callback(&mut self) -> bool {
        self.inner.arm_frame_callback()
    }

    pub fn request_frame(&mut self) {
        self.inner.request_frame();
    }

    pub fn flush(&self) {
        self.inner.flush();
    }

    pub fn dispatch_pending(&mut self) -> Result<Vec<WindowEvent>, String> {
        self.inner.dispatch_pending()
    }

    pub fn poll_events(&mut self) -> Result<Vec<WindowEvent>, String> {
        self.inner.poll_events()
    }

    #[cfg(target_os = "linux")]
    pub fn fd(&self) -> std::os::fd::RawFd {
        self.inner.fd()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn display_ptr(&self) -> *mut std::ffi::c_void {
        self.inner.display_ptr()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn surface_ptr(&self) -> *mut std::ffi::c_void {
        self.inner.surface_ptr()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn prepare_read(&self) -> Option<wayland_client::backend::ReadEventsGuard> {
        self.inner.prepare_read()
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn inner(&self) -> &BackendWindow {
        &self.inner
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn inner_mut(&mut self) -> &mut BackendWindow {
        &mut self.inner
    }
}
