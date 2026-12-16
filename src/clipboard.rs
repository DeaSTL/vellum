//! Non-blocking Wayland clipboard helpers (`wl-copy` / `wl-paste`) and bounded
//! subprocess execution with hard poll timeouts so stalled clipboard owners
//! never freeze the UI event loop or leave zombie processes.

use std::io::{self, Read};
#[cfg(not(target_os = "macos"))]
use std::io::Write;
use std::os::fd::AsRawFd;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Hard timeout for reading the Wayland clipboard via `wl-paste`.
pub const CLIPBOARD_READ_TIMEOUT: Duration = Duration::from_millis(500);

/// Maximum bytes accepted from a single Wayland clipboard read (4 MiB).
pub const CLIPBOARD_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Runs `cmd` with a hard `timeout` and `max_bytes` stdout cap using Linux `poll(2)`.
///
/// If the child stalls beyond `timeout`, exceeds error conditions, or fails to exit
/// cleanly before the deadline, it is killed and reaped before returning `None`.
pub fn run_command_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let fd = stdout.as_raw_fd();
    let deadline = Instant::now() + timeout;
    let mut out = Vec::new();
    let mut tmp = [0u8; 8192];

    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = rem.as_millis().clamp(1, i32::MAX as u128) as i32;
        let rc = unsafe { libc::poll(&mut pfd, 1, ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        if rc == 0 {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        if (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0 {
            match stdout.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => {
                    let take = n.min(max_bytes.saturating_sub(out.len()));
                    out.extend_from_slice(&tmp[..take]);
                    if out.len() >= max_bytes {
                        break;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    }
    drop(stdout);

    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success().then_some(out),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Reads current system clipboard plain text (`wl-paste` on Linux, `NSPasteboard` on macOS).
pub fn read_clipboard() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        crate::macos_window::read_pasteboard()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let mut cmd = Command::new("wl-paste");
        cmd.args(["--no-newline", "--type", "text/plain"]);
        let bytes = run_command_with_timeout(&mut cmd, CLIPBOARD_READ_TIMEOUT, CLIPBOARD_MAX_BYTES)?;
        String::from_utf8(bytes).ok()
    }
}

/// Writes plain text to the system clipboard (`wl-copy` on Linux, `NSPasteboard` on macOS).
pub fn write_clipboard(text: &str) {
    #[cfg(target_os = "macos")]
    {
        crate::macos_window::write_pasteboard(text);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let owned = text.to_owned();
        let _ = std::thread::Builder::new()
            .name("wl-copy".to_owned())
            .spawn(move || {
                if let Ok(mut child) = Command::new("wl-copy")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    if let Some(mut stdin) = child.stdin.take() {
                        let _ = stdin.write_all(owned.as_bytes());
                    }
                    let _ = child.wait();
                }
            });
    }
}

/// Backwards-compatible alias for [`read_clipboard`].
pub fn read_wayland_clipboard() -> Option<String> {
    read_clipboard()
}

/// Backwards-compatible alias for [`write_clipboard`].
pub fn write_wayland_clipboard(text: &str) {
    write_clipboard(text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_with_timeout_returns_output_respects_cap_and_kills_stalled_child() {
        let mut fast = Command::new("sh");
        fast.args(["-c", "printf 'clip-ok'"]);
        assert_eq!(
            run_command_with_timeout(&mut fast, Duration::from_millis(500), 1024).as_deref(),
            Some(b"clip-ok".as_slice())
        );

        let mut capped = Command::new("sh");
        capped.args(["-c", "printf 'abcdefghij'"]);
        assert_eq!(
            run_command_with_timeout(&mut capped, Duration::from_millis(500), 4).as_deref(),
            Some(b"abcd".as_slice())
        );

        let started = Instant::now();
        let mut slow = Command::new("sh");
        slow.args(["-c", "sleep 5"]);
        assert!(run_command_with_timeout(&mut slow, Duration::from_millis(120), 1024).is_none());
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
