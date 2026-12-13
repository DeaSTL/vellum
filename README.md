# vellum

Bare Vulkan 1.3 (`ash`) + direct Wayland (`wayland-client`) + raw Linux `epoll` + bundled-first `swash` text + single-draw-call SDF UI core with a Vim command dock and selective per-zone transparency.

## Modules

- **`vulkan` / `prim` / `wayland` / `epoll`** — Direct Vulkan 1.3 uber-shader renderer (64-byte SSBO primitives), Wayland xdg-shell + fractional scale + cursor shape windowing, and raw `epoll` event loop.
- **`text` / `icon`** — Bundled-first `swash` glyph shaping/atlas engine and crisp vector/glyph icons.
- **`theme` / `opacity` / `style`** — Editorial palettes (`Monolith`, `Atelier`, `Espresso`, `Paper`), per-zone transparency presets & TOML persistence, and canonical modal/list/button chrome helpers.
- **`cmdbar` / `input` / `widgets` / `clipboard`** — Docked 26px Vim command bar with fuzzy completion, ghost autosuggestions, per-mode history buckets, UTF-8 single-line text inputs, hit-testing/scrollbars/throbbers, and non-blocking Wayland clipboard helpers (`wl-copy` / `wl-paste`).
- **`atlas` / `stage` / `video`** *(optional `media` feature)* — Image thumbnail atlas, high-res preview stage, and video poster-frame helpers.

## Features

- `default = []` — Lean core without image decoding dependencies.
- `media` — Enables `atlas`, `stage`, and `video` (`fast_image_resize` + `image`).
- `serde` — Derives `Serialize`/`Deserialize` on configuration structs (`OpacityConfig`, `ThemeKind`).

## Verification

```bash
cargo test --no-default-features
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --all-targets --no-default-features -- -D warnings
```
