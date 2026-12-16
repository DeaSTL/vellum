use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-lib=xkbcommon");
        let out_dir = match env::var("OUT_DIR") {
            Ok(dir) => PathBuf::from(dir),
            Err(e) => panic!("OUT_DIR not set: {e}"),
        };
        let glslc = find_glslc();

        for (src, dst) in [
            ("shaders/uber.vert", "uber.vert.spv"),
            ("shaders/uber.frag", "uber.frag.spv"),
        ] {
            println!("cargo:rerun-if-changed={src}");
            let out_path = out_dir.join(dst);
            let status = Command::new(&glslc)
                .args(["-O", src, "-o"])
                .arg(&out_path)
                .status()
                .unwrap_or_else(|e| panic!("failed to run `{glslc}` on {src}: {e}"));
            assert!(status.success(), "glslc failed compiling {src}");
        }
    } else if target_os == "macos" {
        println!("cargo:rerun-if-changed=shaders/uber.metal");
    }
}

fn find_glslc() -> String {
    if let Ok(path) = env::var("GLSLC") {
        return path;
    }
    if let Ok(home) = env::var("HOME") {
        let local = PathBuf::from(home).join(".local/bin/glslc");
        if local.is_file() {
            return local.to_string_lossy().into_owned();
        }
    }
    "glslc".to_owned()
}
