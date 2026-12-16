//! Cross-platform 0.0-idle-wakeup UI event reactor.
//!
//! - Linux: wraps `epoll` + managed `timerfd` timers, driving `WaylandWindow::prepare_read()`
//!   directly inside `wait_window` with zero extra threads or allocations.
//! - macOS: wraps `kqueue` (sockets, pipes, and `EVFILT_TIMER`) bridged into AppKit's main
//!   `CFRunLoop` via `CFFileDescriptor` so `NSApplication` and background FDs sleep together
//!   at 0.0 idle wakeups/sec.

use crate::window::Window;
use std::collections::HashMap;
use std::io;
use std::os::fd::RawFd;

pub const INTEREST_READ: u32 = 1 << 0;
pub const INTEREST_WRITE: u32 = 1 << 1;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReactorEvent {
    pub token: u64,
    pub readable: bool,
    pub writable: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WaitResult {
    pub window_ready: bool,
    pub count: usize,
}

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use crate::epoll::{EPOLLIN, EPOLLOUT, Epoll, TimerFd};

    const INTERNAL_WINDOW_TOKEN: u64 = u64::MAX;

    pub struct Reactor {
        epoll: Epoll,
        timers: HashMap<u64, TimerFd>,
        window_fd: Option<RawFd>,
    }

    impl Reactor {
        pub fn new() -> io::Result<Self> {
            Ok(Self {
                epoll: Epoll::new()?,
                timers: HashMap::new(),
                window_fd: None,
            })
        }

        fn to_epoll_mask(interest: u32) -> u32 {
            let mut m = 0u32;
            if (interest & INTEREST_READ) != 0 {
                m |= EPOLLIN;
            }
            if (interest & INTEREST_WRITE) != 0 {
                m |= EPOLLOUT;
            }
            m
        }

        pub fn add_fd(&mut self, fd: RawFd, interest: u32, token: u64) {
            debug_assert_ne!(token, INTERNAL_WINDOW_TOKEN);
            self.epoll.add(fd, Self::to_epoll_mask(interest), token);
        }

        pub fn modify_fd(&mut self, fd: RawFd, interest: u32, token: u64) {
            debug_assert_ne!(token, INTERNAL_WINDOW_TOKEN);
            self.epoll.modify(fd, Self::to_epoll_mask(interest), token);
        }

        pub fn remove_fd(&mut self, fd: RawFd) {
            self.epoll.remove(fd);
        }

        fn ensure_timer(&mut self, token: u64) -> Option<&mut TimerFd> {
            debug_assert_ne!(token, INTERNAL_WINDOW_TOKEN);
            if !self.timers.contains_key(&token) {
                let timer = TimerFd::new().ok()?;
                self.epoll.add(timer.raw_fd(), EPOLLIN, token);
                self.timers.insert(token, timer);
            }
            self.timers.get_mut(&token)
        }

        pub fn set_timer_interval_ms(&mut self, token: u64, interval_ms: i64) {
            if interval_ms <= 0 {
                if let Some(t) = self.timers.get_mut(&token) {
                    t.set_interval_ms(0);
                }
            } else if let Some(t) = self.ensure_timer(token) {
                t.set_interval_ms(interval_ms);
            }
        }

        pub fn set_timer_interval_us(&mut self, token: u64, interval_us: u64) {
            if interval_us == 0 {
                if let Some(t) = self.timers.get_mut(&token) {
                    t.set_interval_us(0);
                }
            } else if let Some(t) = self.ensure_timer(token) {
                t.set_interval_us(interval_us);
            }
        }

        pub fn set_timer_oneshot_us(&mut self, token: u64, delay_us: u64) {
            if delay_us == 0 {
                if let Some(t) = self.timers.get_mut(&token) {
                    t.set_oneshot_us(0);
                }
            } else if let Some(t) = self.ensure_timer(token) {
                t.set_oneshot_us(delay_us);
            }
        }

        pub fn drain_timer(&mut self, token: u64) {
            if let Some(t) = self.timers.get(&token) {
                t.drain();
            }
        }

        pub fn wait(&mut self, events: &mut [ReactorEvent], timeout_ms: i32) -> usize {
            let mut raw = [libc::epoll_event { events: 0, u64: 0 }; 32];
            let cap = events.len().min(raw.len());
            let n = self.epoll.wait(&mut raw[..cap], timeout_ms);
            let mut out = 0usize;
            for ev in &raw[..n] {
                let tok = ev.u64;
                if tok == INTERNAL_WINDOW_TOKEN {
                    continue;
                }
                events[out] = ReactorEvent {
                    token: tok,
                    readable: (ev.events & EPOLLIN) != 0,
                    writable: (ev.events & EPOLLOUT) != 0,
                };
                out += 1;
            }
            out
        }

        pub fn wait_window(
            &mut self,
            window: &mut Window,
            events: &mut [ReactorEvent],
            timeout_ms: i32,
        ) -> WaitResult {
            let wfd = window.fd();
            if self.window_fd != Some(wfd) {
                if let Some(old) = self.window_fd {
                    self.epoll.remove(old);
                }
                self.epoll.add(wfd, EPOLLIN, INTERNAL_WINDOW_TOKEN);
                self.window_fd = Some(wfd);
            }

            window.flush();
            let mut raw = [libc::epoll_event { events: 0, u64: 0 }; 32];
            let cap = (events.len() + 1).min(raw.len());

            let (n, guard) = match window.prepare_read() {
                Some(guard) => (self.epoll.wait(&mut raw[..cap], timeout_ms), Some(guard)),
                None => (self.epoll.wait(&mut raw[..cap], 0), None),
            };

            let mut window_ready = guard.is_none();
            let mut out = 0usize;
            for ev in &raw[..n] {
                let tok = ev.u64;
                if tok == INTERNAL_WINDOW_TOKEN {
                    window_ready = true;
                } else if out < events.len() {
                    events[out] = ReactorEvent {
                        token: tok,
                        readable: (ev.events & EPOLLIN) != 0,
                        writable: (ev.events & EPOLLOUT) != 0,
                    };
                    out += 1;
                }
            }

            if let Some(guard) = guard {
                if window_ready {
                    let _ = guard.read();
                } else {
                    drop(guard);
                }
            }

            WaitResult {
                window_ready,
                count: out,
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::*;
    use crate::macos_window::CocoaWindow;
    use objc2::MainThreadMarker;
    use objc2_core_foundation::{
        CFFileDescriptor, CFFileDescriptorContext, CFOptionFlags, CFRetained, CFRunLoop,
        CFRunLoopSource, kCFFileDescriptorReadCallBack, kCFRunLoopCommonModes,
    };
    use std::ffi::c_void;
    use std::time::{Duration, Instant};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum TimerMode {
        Disarmed,
        IntervalUs(u64),
        Oneshot,
    }

    struct FdReg {
        interest: u32,
        token: u64,
    }

    struct CfBridge {
        cf_fd: CFRetained<CFFileDescriptor>,
        source: CFRetained<CFRunLoopSource>,
    }

    impl Drop for CfBridge {
        fn drop(&mut self) {
            if let Some(rl) = CFRunLoop::main() {
                unsafe {
                    rl.remove_source(Some(&self.source), kCFRunLoopCommonModes);
                }
            }
            self.cf_fd.invalidate();
        }
    }

    unsafe extern "C-unwind" fn kq_cf_callback(
        _f: *mut CFFileDescriptor,
        _call_back_types: CFOptionFlags,
        _info: *mut c_void,
    ) {
        if let Some(mtm) = MainThreadMarker::new() {
            CocoaWindow::post_wakeup(mtm);
        }
    }

    pub struct Reactor {
        kq: RawFd,
        fds: HashMap<RawFd, FdReg>,
        timers: HashMap<u64, TimerMode>,
        bridge: Option<CfBridge>,
    }

    impl Reactor {
        pub fn new() -> io::Result<Self> {
            let kq = unsafe { libc::kqueue() };
            if kq < 0 {
                return Err(io::Error::last_os_error());
            }
            unsafe {
                let flags = libc::fcntl(kq, libc::F_GETFD);
                if flags >= 0 {
                    libc::fcntl(kq, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                }
            }
            Ok(Self {
                kq,
                fds: HashMap::new(),
                timers: HashMap::new(),
                bridge: None,
            })
        }

        fn apply_kevent(&self, kev: &libc::kevent) {
            unsafe {
                libc::kevent(
                    self.kq,
                    kev as *const libc::kevent,
                    1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                );
            }
        }

        fn set_fd_filter(&self, fd: RawFd, filter: i16, enable: bool, token: u64) {
            let flags = if enable {
                libc::EV_ADD | libc::EV_ENABLE
            } else {
                libc::EV_DELETE
            };
            let kev = libc::kevent {
                ident: fd as usize,
                filter,
                flags,
                fflags: 0,
                data: 0,
                udata: token as *mut c_void,
            };
            self.apply_kevent(&kev);
        }

        pub fn add_fd(&mut self, fd: RawFd, interest: u32, token: u64) {
            self.modify_fd(fd, interest, token);
        }

        pub fn modify_fd(&mut self, fd: RawFd, interest: u32, token: u64) {
            let prev = self.fds.get(&fd).map(|r| r.interest).unwrap_or(0);
            let want_r = (interest & INTEREST_READ) != 0;
            let want_w = (interest & INTEREST_WRITE) != 0;
            let had_r = (prev & INTEREST_READ) != 0;
            let had_w = (prev & INTEREST_WRITE) != 0;

            if want_r {
                self.set_fd_filter(fd, libc::EVFILT_READ, true, token);
            } else if had_r {
                self.set_fd_filter(fd, libc::EVFILT_READ, false, token);
            }

            if want_w {
                self.set_fd_filter(fd, libc::EVFILT_WRITE, true, token);
            } else if had_w {
                self.set_fd_filter(fd, libc::EVFILT_WRITE, false, token);
            }

            self.fds.insert(fd, FdReg { interest, token });
        }

        pub fn remove_fd(&mut self, fd: RawFd) {
            if let Some(reg) = self.fds.remove(&fd) {
                if (reg.interest & INTEREST_READ) != 0 {
                    self.set_fd_filter(fd, libc::EVFILT_READ, false, reg.token);
                }
                if (reg.interest & INTEREST_WRITE) != 0 {
                    self.set_fd_filter(fd, libc::EVFILT_WRITE, false, reg.token);
                }
            }
        }

        fn disarm_timer(&mut self, token: u64) {
            if self.timers.get(&token).copied() == Some(TimerMode::Disarmed)
                || !self.timers.contains_key(&token)
            {
                return;
            }
            self.timers.insert(token, TimerMode::Disarmed);
            let kev = libc::kevent {
                ident: token as usize,
                filter: libc::EVFILT_TIMER,
                flags: libc::EV_DELETE,
                fflags: 0,
                data: 0,
                udata: token as *mut c_void,
            };
            self.apply_kevent(&kev);
        }

        pub fn set_timer_interval_ms(&mut self, token: u64, interval_ms: i64) {
            if interval_ms <= 0 {
                self.disarm_timer(token);
            } else {
                self.set_timer_interval_us(token, (interval_ms as u64).saturating_mul(1_000));
            }
        }

        pub fn set_timer_interval_us(&mut self, token: u64, interval_us: u64) {
            if interval_us == 0 {
                self.disarm_timer(token);
                return;
            }
            if self.timers.get(&token).copied() == Some(TimerMode::IntervalUs(interval_us)) {
                return;
            }
            self.timers.insert(token, TimerMode::IntervalUs(interval_us));
            let kev = libc::kevent {
                ident: token as usize,
                filter: libc::EVFILT_TIMER,
                flags: libc::EV_ADD | libc::EV_ENABLE,
                fflags: libc::NOTE_USECONDS,
                data: interval_us.min(isize::MAX as u64) as isize,
                udata: token as *mut c_void,
            };
            self.apply_kevent(&kev);
        }

        pub fn set_timer_oneshot_us(&mut self, token: u64, delay_us: u64) {
            if delay_us == 0 {
                self.disarm_timer(token);
                return;
            }
            self.timers.insert(token, TimerMode::Oneshot);
            let kev = libc::kevent {
                ident: token as usize,
                filter: libc::EVFILT_TIMER,
                flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT,
                fflags: libc::NOTE_USECONDS,
                data: delay_us.min(isize::MAX as u64) as isize,
                udata: token as *mut c_void,
            };
            self.apply_kevent(&kev);
        }

        pub fn drain_timer(&mut self, token: u64) {
            if self.timers.get(&token).copied() == Some(TimerMode::Oneshot) {
                self.timers.insert(token, TimerMode::Disarmed);
            }
        }

        pub fn wait(&mut self, events: &mut [ReactorEvent], timeout_ms: i32) -> usize {
            let mut raw = [libc::kevent {
                ident: 0,
                filter: 0,
                flags: 0,
                fflags: 0,
                data: 0,
                udata: std::ptr::null_mut(),
            }; 32];
            let cap = events.len().min(raw.len()) as i32;
            let ts = if timeout_ms >= 0 {
                Some(libc::timespec {
                    tv_sec: (timeout_ms / 1000) as libc::time_t,
                    tv_nsec: ((timeout_ms % 1000) * 1_000_000) as libc::c_long,
                })
            } else {
                None
            };
            let ts_ptr = ts
                .as_ref()
                .map_or(std::ptr::null(), |t| t as *const libc::timespec);
            let n = unsafe {
                libc::kevent(
                    self.kq,
                    std::ptr::null(),
                    0,
                    raw.as_mut_ptr(),
                    cap,
                    ts_ptr,
                )
            };
            if n <= 0 {
                return 0;
            }
            let mut out = 0usize;
            for kev in &raw[..n as usize] {
                let token = kev.udata as u64;
                let readable = kev.filter == libc::EVFILT_READ || kev.filter == libc::EVFILT_TIMER;
                let writable = kev.filter == libc::EVFILT_WRITE;
                if kev.filter == libc::EVFILT_TIMER
                    && self.timers.get(&token).copied() == Some(TimerMode::Oneshot)
                {
                    self.timers.insert(token, TimerMode::Disarmed);
                }
                // Merge read+write events for the same token so callers see a single entry like epoll.
                if let Some(existing) = events[..out].iter_mut().find(|e| e.token == token) {
                    existing.readable |= readable;
                    existing.writable |= writable;
                } else if out < events.len() {
                    events[out] = ReactorEvent {
                        token,
                        readable,
                        writable,
                    };
                    out += 1;
                }
            }
            out
        }

        fn ensure_cf_bridge(&mut self, _window: &Window) {
            if self.bridge.is_some() {
                return;
            }
            let _ = _window.inner().main_thread_marker();
            let ctx = CFFileDescriptorContext {
                version: 0,
                info: std::ptr::null_mut(),
                retain: None,
                release: None,
                copyDescription: None,
            };
            let Some(cf_fd) = (unsafe {
                CFFileDescriptor::new(None, self.kq, false, Some(kq_cf_callback), &ctx)
            }) else {
                return;
            };
            let Some(source) = CFFileDescriptor::new_run_loop_source(None, Some(&cf_fd), 0) else {
                cf_fd.invalidate();
                return;
            };
            if let Some(rl) = CFRunLoop::main() {
                unsafe {
                    rl.add_source(Some(&source), kCFRunLoopCommonModes);
                }
            }
            self.bridge = Some(CfBridge { cf_fd, source });
        }

        pub fn wait_window(
            &mut self,
            window: &mut Window,
            events: &mut [ReactorEvent],
            timeout_ms: i32,
        ) -> WaitResult {
            self.ensure_cf_bridge(window);
            window.inner_mut().pump_cocoa_nonblocking();

            let count = self.wait(events, 0);
            if count > 0 || window.inner().has_pending_events() || timeout_ms == 0 {
                return WaitResult {
                    window_ready: window.inner().has_pending_events(),
                    count,
                };
            }

            if let Some(bridge) = &self.bridge {
                bridge.cf_fd.enable_call_backs(kCFFileDescriptorReadCallBack);
            }

            let base_timeout = (timeout_ms > 0).then(|| Duration::from_millis(timeout_ms as u64));
            let frame_timeout = window
                .inner()
                .next_frame_deadline()
                .map(|dl| dl.saturating_duration_since(Instant::now()));
            let effective_timeout = match (base_timeout, frame_timeout) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };

            window.inner_mut().pump_cocoa_wait(effective_timeout);
            let count = self.wait(events, 0);
            WaitResult {
                window_ready: window.inner().has_pending_events(),
                count,
            }
        }
    }

    impl Drop for Reactor {
        fn drop(&mut self) {
            self.bridge = None;
            unsafe {
                libc::close(self.kq);
            }
        }
    }
}

pub use imp::Reactor;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::waker::Waker;

    #[test]
    fn reactor_waker_and_oneshot_timer() {
        let mut reactor = Reactor::new().unwrap();
        let waker = Waker::new().unwrap();
        reactor.add_fd(waker.raw_fd(), INTEREST_READ, 10);

        waker.wake();
        let mut evs = [ReactorEvent::default(); 4];
        let n = reactor.wait(&mut evs, 100);
        assert_eq!(n, 1);
        assert_eq!(evs[0].token, 10);
        assert!(evs[0].readable);
        waker.drain();

        reactor.set_timer_oneshot_us(20, 1_000);
        let n = reactor.wait(&mut evs, 200);
        assert_eq!(n, 1);
        assert_eq!(evs[0].token, 20);
        reactor.drain_timer(20);

        reactor.set_timer_oneshot_us(20, 0);
        assert_eq!(reactor.wait(&mut evs, 5), 0);
    }
}
