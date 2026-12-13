//! `vellum` — Bare Vulkan 1.3 (`ash`) + direct Wayland (`wayland-client`) +
//! raw Linux `epoll` + bundled-first `swash` text + 1-draw-call SDF UI core
//! with a Vim command dock and selective per-zone transparency.

#[cfg(feature = "media")]
#[allow(clippy::too_many_arguments)]
pub mod atlas;
pub mod clipboard;
#[allow(clippy::too_many_arguments)]
pub mod cmdbar;
pub mod epoll;
pub mod icon;
pub mod input;
pub mod opacity;
#[allow(clippy::too_many_arguments)]
pub mod prim;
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
pub mod vulkan;
pub mod wayland;
#[allow(clippy::too_many_arguments)]
pub mod widgets;

/// Disables Linux Transparent Huge Pages for this process so idle RSS stays minimal.
pub fn disable_thp() {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::prctl(libc::PR_SET_THP_DISABLE, 1, 0, 0, 0);
    }
}
