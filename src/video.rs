//! Narrow video detection and poster-frame extraction seam for `vellum`.
//!
//! This module is the single boundary where in-process `rsmpeg`/`libav` FFI
//! decoding drops in once `libav*-dev` development headers are present, without
//! modifying [`crate::atlas`]. Until then, it uses a keyframe-seeking `ffmpeg`
//! subprocess fallback to extract a scaled JPEG poster frame.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

const MAX_POSTER_BYTES: u64 = 512 * 1024;

/// Returns `true` when `path` has a recognized video file extension.
pub fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(is_video_ext)
}

fn is_video_ext(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v" | "flv" | "ts" | "mpg" | "mpeg" | "ogv"
    )
}

/// Extracts an aspect-preserving JPEG poster frame fitting within `max_dim × max_dim`.
///
/// Attempts a fast keyframe seek at `00:00:01` first, falling back to `0` for
/// short clips. This is the single seam intended to be swapped for an in-process
/// `rsmpeg`/`libav` decoder once `libav*-dev` headers are available.
pub fn extract_poster_jpeg(path: &Path, max_dim: u32) -> Option<Vec<u8>> {
    if max_dim == 0 {
        return None;
    }
    extract_video_frame_jpeg(path, "00:00:01", max_dim)
        .or_else(|| extract_video_frame_jpeg(path, "0", max_dim))
}

fn extract_video_frame_jpeg(path: &Path, seek: &str, max_dim: u32) -> Option<Vec<u8>> {
    let scale_filter =
        format!("scale='min({max_dim},iw)':'min({max_dim},ih)':force_original_aspect_ratio=decrease");
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-ss",
            seek,
            "-i",
        ])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &scale_filter,
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "5",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;

    let mut buf = Vec::new();
    let read_ok = if let Some(stdout) = child.stdout.take() {
        stdout
            .take(MAX_POSTER_BYTES + 1)
            .read_to_end(&mut buf)
            .is_ok()
    } else {
        false
    };

    if !read_ok || buf.len() as u64 > MAX_POSTER_BYTES {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }

    let status = match child.wait() {
        Ok(s) => s,
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
    };
    if status.success() && !buf.is_empty() {
        Some(buf)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_video_extensions_case_insensitively() {
        assert!(is_video_path(Path::new("/tmp/clip.mp4")));
        assert!(is_video_path(Path::new("/tmp/movie.MKV")));
        assert!(is_video_path(Path::new("stream.WebM")));
        assert!(!is_video_path(Path::new("/tmp/photo.png")));
        assert!(!is_video_path(Path::new("/tmp/no_ext")));
    }
}
