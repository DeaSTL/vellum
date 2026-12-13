//! Thin RAII Linux `epoll` + `timerfd` primitives for 0.0-idle-wakeup UI loops.

use std::ffi::c_void;
use std::io;
use std::os::fd::RawFd;

pub const EPOLLIN: u32 = libc::EPOLLIN as u32;
pub const EPOLLOUT: u32 = libc::EPOLLOUT as u32;

pub struct Epoll {
    fd: RawFd,
}

impl Epoll {
    pub fn new() -> io::Result<Self> {
        let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { fd })
    }

    pub fn raw_fd(&self) -> RawFd {
        self.fd
    }

    pub fn add(&self, fd: RawFd, events: u32, token: u64) {
        let mut ev = libc::epoll_event { events, u64: token };
        unsafe {
            libc::epoll_ctl(self.fd, libc::EPOLL_CTL_ADD, fd, &mut ev);
        }
    }

    pub fn modify(&self, fd: RawFd, events: u32, token: u64) {
        let mut ev = libc::epoll_event { events, u64: token };
        unsafe {
            libc::epoll_ctl(self.fd, libc::EPOLL_CTL_MOD, fd, &mut ev);
        }
    }

    pub fn remove(&self, fd: RawFd) {
        unsafe {
            libc::epoll_ctl(self.fd, libc::EPOLL_CTL_DEL, fd, std::ptr::null_mut());
        }
    }

    pub fn wait(&self, events: &mut [libc::epoll_event], timeout_ms: i32) -> usize {
        let max_events = events.len().min(i32::MAX as usize) as i32;
        let n = unsafe {
            libc::epoll_wait(
                self.fd,
                events.as_mut_ptr(),
                max_events,
                timeout_ms,
            )
        };
        if n > 0 { n as usize } else { 0 }
    }
}

impl Drop for Epoll {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.fd);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TimerMode {
    Disarmed,
    IntervalUs(u64),
    Oneshot,
}

pub struct TimerFd {
    fd: RawFd,
    mode: TimerMode,
}

impl TimerFd {
    pub fn new() -> io::Result<Self> {
        let fd = unsafe {
            libc::timerfd_create(libc::CLOCK_MONOTONIC, libc::TFD_NONBLOCK | libc::TFD_CLOEXEC)
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            fd,
            mode: TimerMode::Disarmed,
        })
    }

    pub fn raw_fd(&self) -> RawFd {
        self.fd
    }

    fn disarm(&mut self) {
        if self.mode == TimerMode::Disarmed {
            return;
        }
        self.mode = TimerMode::Disarmed;
        let spec = libc::itimerspec {
            it_interval: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
            it_value: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
        };
        unsafe {
            libc::timerfd_settime(self.fd, 0, &spec, std::ptr::null_mut());
        }
    }

    /// Sets periodic timer interval in milliseconds (`0` disarms for 0.0 idle wakeups/sec).
    /// No-ops if `interval_ms` is already active.
    pub fn set_interval_ms(&mut self, interval_ms: i64) {
        if interval_ms <= 0 {
            self.disarm();
        } else {
            self.set_interval_us((interval_ms as u64).saturating_mul(1_000));
        }
    }

    /// Sets periodic timer interval in microseconds (`0` disarms for 0.0 idle wakeups/sec).
    /// No-ops if `interval_us` is already active.
    pub fn set_interval_us(&mut self, interval_us: u64) {
        if interval_us == 0 {
            self.disarm();
            return;
        }
        if self.mode == TimerMode::IntervalUs(interval_us) {
            return;
        }
        self.mode = TimerMode::IntervalUs(interval_us);
        let ts = us_to_timespec(interval_us);
        let spec = libc::itimerspec {
            it_interval: ts,
            it_value: ts,
        };
        unsafe {
            libc::timerfd_settime(self.fd, 0, &spec, std::ptr::null_mut());
        }
    }

    /// Arms a one-shot timer in microseconds (`0` disarms for 0.0 idle wakeups/sec).
    /// Always re-arms when `delay_us > 0` so sliding deadlines extend accurately.
    pub fn set_oneshot_us(&mut self, delay_us: u64) {
        if delay_us == 0 {
            self.disarm();
            return;
        }
        self.mode = TimerMode::Oneshot;
        let spec = libc::itimerspec {
            it_interval: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
            it_value: us_to_timespec(delay_us),
        };
        unsafe {
            libc::timerfd_settime(self.fd, 0, &spec, std::ptr::null_mut());
        }
    }

    pub fn drain(&self) {
        let mut expirations: u64 = 0;
        unsafe {
            libc::read(
                self.fd,
                (&mut expirations as *mut u64).cast::<c_void>(),
                std::mem::size_of::<u64>(),
            );
        }
    }
}

fn us_to_timespec(us: u64) -> libc::timespec {
    libc::timespec {
        tv_sec: (us / 1_000_000) as libc::time_t,
        tv_nsec: ((us % 1_000_000) * 1_000) as libc::c_long,
    }
}

impl Drop for TimerFd {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.fd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timerfd_oneshot_us_fires_and_disarms() {
        let epoll = Epoll::new().unwrap();
        let mut timer = TimerFd::new().unwrap();
        epoll.add(timer.raw_fd(), EPOLLIN, 1);

        timer.set_oneshot_us(500);
        let mut evs = [libc::epoll_event { events: 0, u64: 0 }; 4];
        let n = epoll.wait(&mut evs, 200);
        assert_eq!(n, 1);
        let token = evs[0].u64;
        assert_eq!(token, 1);
        timer.drain();

        // One-shot must not re-fire without re-arming, and 0 disarms cleanly.
        timer.set_oneshot_us(0);
        assert_eq!(epoll.wait(&mut evs, 5), 0);
    }

    #[test]
    fn timerfd_interval_us_converts_and_disarms() {
        let ts = us_to_timespec(1_000_500);
        assert_eq!(ts.tv_sec, 1);
        assert_eq!(ts.tv_nsec, 500_000);

        let mut timer = TimerFd::new().unwrap();
        timer.set_interval_us(2_000);
        timer.set_interval_us(2_000); // cached no-op
        timer.set_interval_ms(0);
        assert_eq!(timer.mode, TimerMode::Disarmed);
    }
}
