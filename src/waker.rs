//! Cross-platform non-blocking FD waker for off-thread worker completion signaling.
//!
//! - Linux: single `eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)`
//! - macOS / other Unix: non-blocking `pipe(2)` with `O_NONBLOCK | O_CLOEXEC`
//!
//! Exposes a pollable read FD so both `Reactor` (`epoll`/`kqueue`) and `poll(2)` work
//! identically across platforms.

use std::ffi::c_void;
use std::io;
use std::os::fd::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

struct WakerInner {
    read_fd: RawFd,
    #[cfg(not(target_os = "linux"))]
    write_fd: RawFd,
    closed: AtomicBool,
}

impl Drop for WakerInner {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        unsafe {
            libc::close(self.read_fd);
            #[cfg(not(target_os = "linux"))]
            libc::close(self.write_fd);
        }
    }
}

/// Owns the non-blocking wake descriptor(s) polled by the UI thread.
pub struct Waker {
    inner: Arc<WakerInner>,
}

/// Thread-safe handle used by background workers to wake the UI reactor.
#[derive(Clone)]
pub struct WakerSender {
    inner: Arc<WakerInner>,
}

impl Waker {
    pub fn new() -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                inner: Arc::new(WakerInner {
                    read_fd: fd,
                    closed: AtomicBool::new(false),
                }),
            })
        }

        #[cfg(not(target_os = "linux"))]
        {
            let mut fds = [-1 as libc::c_int; 2];
            if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
                return Err(io::Error::last_os_error());
            }
            for &fd in &fds {
                let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
                if flags < 0
                    || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0
                {
                    let err = io::Error::last_os_error();
                    unsafe {
                        libc::close(fds[0]);
                        libc::close(fds[1]);
                    }
                    return Err(err);
                }
                let fd_flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
                if fd_flags < 0
                    || unsafe { libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC) } < 0
                {
                    let err = io::Error::last_os_error();
                    unsafe {
                        libc::close(fds[0]);
                        libc::close(fds[1]);
                    }
                    return Err(err);
                }
            }
            Ok(Self {
                inner: Arc::new(WakerInner {
                    read_fd: fds[0],
                    write_fd: fds[1],
                    closed: AtomicBool::new(false),
                }),
            })
        }
    }

    pub fn raw_fd(&self) -> RawFd {
        self.inner.read_fd
    }

    pub fn sender(&self) -> WakerSender {
        WakerSender {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Signals readiness directly (equivalent to `self.sender().wake()`).
    pub fn wake(&self) {
        signal_inner(&self.inner);
    }

    /// Drains all pending wake signals so the descriptor returns to non-readable.
    pub fn drain(&self) {
        #[cfg(target_os = "linux")]
        {
            let mut val: u64 = 0;
            unsafe {
                libc::read(
                    self.inner.read_fd,
                    (&mut val as *mut u64).cast::<c_void>(),
                    std::mem::size_of::<u64>(),
                );
            }
        }

        #[cfg(not(target_os = "linux"))]
        {
            let mut buf = [0u8; 64];
            loop {
                let n = unsafe {
                    libc::read(
                        self.inner.read_fd,
                        buf.as_mut_ptr().cast::<c_void>(),
                        buf.len(),
                    )
                };
                if n <= 0 {
                    break;
                }
            }
        }
    }
}

impl WakerSender {
    pub fn wake(&self) {
        signal_inner(&self.inner);
    }
}

fn signal_inner(inner: &WakerInner) {
    if inner.closed.load(Ordering::Acquire) {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        let one: u64 = 1;
        unsafe {
            libc::write(
                inner.read_fd,
                (&one as *const u64).cast::<c_void>(),
                std::mem::size_of::<u64>(),
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let one: u8 = 1;
        unsafe {
            libc::write(inner.write_fd, (&one as *const u8).cast::<c_void>(), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_readable(fd: RawFd, timeout_ms: i32) -> bool {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        rc > 0 && (pfd.revents & libc::POLLIN) != 0
    }

    #[test]
    fn waker_signals_and_drains_cleanly() {
        let waker = Waker::new().unwrap();
        assert!(!is_readable(waker.raw_fd(), 0));

        let tx = waker.sender();
        tx.wake();
        tx.wake();
        assert!(is_readable(waker.raw_fd(), 100));

        waker.drain();
        assert!(!is_readable(waker.raw_fd(), 0));
    }
}
