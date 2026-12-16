//! `vellum` — Bare Vulkan 1.3 (`ash`) / Metal (`objc2-metal`) + direct Wayland / AppKit +
//! raw `epoll` / `kqueue` + bundled-first `swash` text + 1-draw-call SDF UI core
//! with a Vim command dock and selective per-zone transparency.

#[cfg(feature = "media")]
#[allow(clippy::too_many_arguments)]
pub mod atlas;
pub mod clipboard;
#[allow(clippy::too_many_arguments)]
pub mod cmdbar;
#[cfg(target_os = "linux")]
pub mod epoll;
pub mod event;
pub mod gpu;
pub mod icon;
pub mod input;
#[cfg(target_os = "macos")]
mod macos_window;
#[cfg(target_os = "macos")]
mod metal;
pub mod opacity;
#[allow(clippy::too_many_arguments)]
pub mod prim;
pub mod reactor;
#[cfg(feature = "media")]
#[allow(clippy::too_many_arguments)]
pub mod stage;
#[allow(clippy::too_many_arguments)]
pub mod style;
#[allow(clippy::too_many_arguments)]
pub mod text;
pub mod theme;
#[cfg(feature = "media")]
pub mod video;
#[cfg(target_os = "linux")]
pub mod vulkan;
pub mod waker;
#[cfg(target_os = "linux")]
pub mod wayland;
#[allow(clippy::too_many_arguments)]
pub mod widgets;
pub mod window;

/// Disables Linux Transparent Huge Pages for this process so idle RSS stays minimal.
pub fn disable_thp() {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::prctl(libc::PR_SET_THP_DISABLE, 1, 0, 0, 0);
    }
}
