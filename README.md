# Lowglaze

Lightweight native texture painter for stylized and low-poly 3D models. Rust + wgpu, Windows first. Early development.

**Works now:** open GLB/glTF, paint on the model across UV seams, 2D texture view with UV wireframe where you can paint too, undo/redo, layers with masks and 10 blend modes, fill by face, UV island or part, face selection that limits painting (click, box or brush, grow and shrink, shown as an outline over a wireframe), brush presets with round or square tips and grain, palettes (.hex, .gpl), color picking, 512 to 4096 textures, movable panels, project files, PNG export.

**Planned:** UV seams, unwrapping and packing, height and normal painting, baking, smart masks, OBJ and FBX.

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
| Left mouse | Paint. With the select tool: click selects, drag draws a box |
| Middle mouse, Alt + left | Orbit, pan in the 2D view |
| Shift + middle | Pan |
| Wheel | Zoom |
| Hold F, `[` `]` | Brush size |
| B, E, G, W | Brush, eraser, fill, select faces |
| A, Alt+A, Ctrl+I | Select all, clear, invert selection |
| Shift / Ctrl + click or drag (select) | Add to / remove from selection |
| `+`, `-` | Grow, shrink selection |
| Shift+W | Wireframe in the 3D view |
| S | Pick color |
| Home | Frame model and texture |
| L | Lighting |
| Ctrl+O, Ctrl+E | Open model or project, export PNG |
| Ctrl+S, Ctrl+Shift+S | Save project, save as |
| Ctrl+Z, Ctrl+Shift+Z | Undo, redo |

Keyboard shortcuts can be changed in the Shortcuts window. Mouse controls are fixed.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
