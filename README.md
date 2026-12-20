# Lowglaze

Lightweight native texture painter for stylized and low-poly 3D models. Rust + wgpu, Windows first. Early development.

**Works now:** open GLB/glTF, paint on the model across UV seams, undo/redo, color picking, 512 to 4096 textures, movable panels, PNG export.

**Planned:** layers and masks, UV editor, height and normal painting, baking, smart masks, OBJ and FBX.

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
| S | Pick color |
| Home | Frame model |
| L | Lighting |
| Ctrl+O, Ctrl+E | Open, export PNG |
| Ctrl+Z, Ctrl+Shift+Z | Undo, redo |
