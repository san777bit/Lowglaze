# Lowglaze

Lightweight native texture painter for stylized and low-poly 3D models. Rust + wgpu, Windows first. Early development.

**Works now:** open GLB/glTF, paint on the model across UV seams, undo/redo, layers with masks and 10 blend modes, fill by face, UV island or part, palettes (.hex, .gpl), color picking, 512 to 4096 textures, movable panels, project files, PNG export.

**Planned:** UV editor, height and normal painting, baking, smart masks, OBJ and FBX.

## Build

Needs stable Rust and the Visual Studio C++ Build Tools.

```
cargo run --release -- model.glb
cargo test
cargo test --release --test gpu -- --ignored --nocapture   # painting speed
```

GPU tests need a graphics card.

## Controls

| Input | Action |
|---|---|
| Left mouse | Paint |
| Middle mouse, Alt + left | Orbit |
| Shift + middle | Pan |
| Wheel | Zoom |
| Hold F, `[` `]` | Brush size |
| B, E, G | Brush, eraser, fill |
| S | Pick color |
| Home | Frame model |
| L | Lighting |
| Ctrl+O, Ctrl+E | Open model or project, export PNG |
| Ctrl+S, Ctrl+Shift+S | Save project, save as |
| Ctrl+Z, Ctrl+Shift+Z | Undo, redo |

Keyboard shortcuts can be changed in the Shortcuts window. Mouse controls are fixed.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
