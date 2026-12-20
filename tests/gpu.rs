//! Runs the real GPU code without a window.
use glam::{UVec2, Vec2, Vec3};
use lowglaze::{
    camera::Camera,
    edges::Edges,
    gpu::{Canvas, FlatView, Gpu, LineDraw, Lines, Paint, PaintMode, Target, Tip, Viewport, Wire},
    layers::{Blend, LayerImage, LayerInfo},
    mesh::Mesh,
    primitives::{cube, uv_sphere},
    regions::{Region, Regions},
    selection::{Change, Selection},
    stroke::{FlatStroke, Segment, Stroke},
};
use std::time::Instant;

const RED: Paint = Paint::solid([255, 0, 0], 0.9);

fn gpu() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("no GPU");
    eprintln!("{}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    Gpu::new(device, queue)
}

fn dab(p: Vec3, normal: Vec3, radius: f32) -> Segment {
    Segment {
        a: p.to_array(),
        radius_a: radius,
        b: p.to_array(),
        radius_b: radius,
        normal: normal.to_array(),
        _pad: 0.0,
        right: [1.0, 0.0, 0.0],
        _pad2: 0.0,
    }
}

fn is_red(p: &image::Rgba<u8>) -> bool {
    p.0[0] > 240 && p.0[1] < 20
}

/// Paint every surface point close to a UV seam and check both sides of it.
#[test]
fn stroke_crosses_seam_without_gap() {
    let gpu = gpu();
    let mesh = Mesh::from(uv_sphere(1.0, 64, 32));
    let mut canvas = Canvas::new(&gpu, &mesh, 1024, None);
    let seam = mesh.positions[16 * 65]; // equator, u = 0
    assert!(seam.y.abs() < 1e-3);
    assert!(canvas.paint(&gpu, &[dab(seam, seam, 0.2)], &RED) > 0);
    canvas.end_stroke(&gpu);
    let img = canvas.read_image(&gpu).unwrap();
    for x in [0, 1, 4, 20, 1003, 1019, 1022, 1023] {
        assert!(is_red(img.get_pixel(x, 512)), "gap at {x}");
    }
    assert!(!is_red(img.get_pixel(512, 512)), "painted the far side");
}

#[test]
fn paint_bleeds_past_island_border_only_by_padding() {
    let gpu = gpu();
    let mesh = Mesh::from(cube(2.0));
    let mut canvas = Canvas::new(&gpu, &mesh, 1024, None);
    canvas.paint(&gpu, &[dab(Vec3::X, Vec3::X, 5.0)], &RED);
    let img = canvas.read_image(&gpu).unwrap();
    let t = mesh.indices.as_chunks::<3>().0.iter().find(|t| mesh.normals[t[0] as usize].x > 0.9).unwrap();
    let (mut lo, mut hi) = (Vec2::ONE, Vec2::ZERO);
    t.iter().for_each(|&i| {
        lo = lo.min(mesh.uvs[i as usize]);
        hi = hi.max(mesh.uvs[i as usize]);
    });
    let (lo, y) = ((lo.x * 1024.0) as u32, ((lo.y + hi.y) * 512.0) as u32);
    assert!(is_red(img.get_pixel(lo + 2, y)));
    assert!(is_red(img.get_pixel(lo - 5, y)), "no padding");
    assert!(!is_red(img.get_pixel(lo - 14, y)), "padding too wide");
    // The opposite face looks away from the brush.
    let back = mesh.indices.as_chunks::<3>().0.iter().find(|t| mesh.normals[t[0] as usize].x < -0.9).unwrap();
    let uv = back.iter().map(|&i| mesh.uvs[i as usize]).sum::<Vec2>() / 3.0 * 1024.0;
    assert!(!is_red(img.get_pixel(uv.x as u32, uv.y as u32)), "painted through");
}

#[test]
fn undo_redo_restore_exact_pixels() {
    let gpu = gpu();
    let mesh = Mesh::from(uv_sphere(1.0, 32, 16));
    let mut canvas = Canvas::new(&gpu, &mesh, 512, None);
    let mut states = vec![canvas.read_image(&gpu).unwrap()];
    for p in [Vec3::X, Vec3::Z, Vec3::new(0.7, 0.0, 0.7)] {
        // Two batches in one stroke must undo together.
        canvas.paint(&gpu, &[dab(p, p, 0.3)], &RED);
        canvas.paint(&gpu, &[dab(p + Vec3::Y * 0.2, p, 0.3)], &Paint { color: [0, 0, 255], opacity: 0.5, ..RED });
        assert!(canvas.end_stroke(&gpu));
        states.push(canvas.read_image(&gpu).unwrap());
    }
    for s in states.iter().rev().skip(1) {
        canvas.undo(&gpu);
        assert!(canvas.read_image(&gpu).unwrap() == *s);
    }
    assert!(!canvas.can_undo());
    for s in &states[1..] {
        canvas.redo(&gpu);
        assert!(canvas.read_image(&gpu).unwrap() == *s);
    }
    assert!(!canvas.can_redo());
}

/// Half-transparent paint must not build up inside one stroke.
#[test]
fn opacity_is_capped_within_a_stroke() {
    let gpu = gpu();
    let mesh = Mesh::from(uv_sphere(1.0, 32, 16));
    let mut canvas = Canvas::new(&gpu, &mesh, 512, None);
    let brush = Paint { color: [0, 0, 0], opacity: 0.5, ..RED };
    for _ in 0..10 {
        canvas.paint(&gpu, &[dab(Vec3::X, Vec3::X, 0.3)], &brush);
    }
    let h = mesh.raycast(Vec3::X * 3.0, Vec3::NEG_X).unwrap();
    let c = canvas.pick(&gpu, mesh.hit_uv(&h)).unwrap();
    assert!(c.iter().all(|v| v.abs_diff(100) <= 1), "{c:?}");
}

fn layer(color: [u8; 4], mask: Option<u8>, opacity: f32, blend: Blend) -> LayerImage {
    let image = |c| image::RgbaImage::from_pixel(1, 1, image::Rgba(c));
    LayerImage {
        info: LayerInfo { name: String::new(), visible: true, opacity, blend },
        color: image(color),
        mask: mask.map(|m| image([m, m, m, 255])),
    }
}

/// Expected values are worked out by hand from the W3C compositing formulas.
#[test]
fn blend_modes() {
    let gpu = gpu();
    let mesh = Mesh::from(cube(2.0));
    let base = || layer([100, 200, 50, 255], None, 1.0, Blend::Normal);
    let top = [200, 100, 60, 255];
    let cases = [
        (Blend::Normal, 1.0, None, [200, 100, 60]),
        (Blend::Normal, 0.5, None, [150, 150, 55]),
        (Blend::Normal, 1.0, Some(0), [100, 200, 50]),
        (Blend::Normal, 0.5, Some(128), [125, 175, 53]),
        (Blend::Multiply, 1.0, None, [78, 78, 12]),
        (Blend::Screen, 1.0, None, [222, 222, 98]),
        (Blend::Overlay, 1.0, None, [157, 188, 24]),
        (Blend::SoftLight, 1.0, None, [134, 191, 29]),
        (Blend::Add, 1.0, None, [255, 255, 110]),
        (Blend::Subtract, 1.0, None, [0, 100, 0]),
        (Blend::Darken, 1.0, None, [100, 100, 50]),
        (Blend::Lighten, 1.0, None, [200, 200, 60]),
        (Blend::Color, 1.0, None, [228, 128, 88]),
    ];
    for (blend, opacity, mask, want) in cases {
        let c = Canvas::from_layers(&gpu, &mesh, 512, &[base(), layer(top, mask, opacity, blend)], 1);
        let got = c.pick(&gpu, Vec2::splat(0.5)).unwrap();
        assert!(got.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1), "{blend:?}: {got:?}, expected {want:?}");
    }
    // Half transparent over nothing keeps its color.
    let c = Canvas::from_layers(&gpu, &mesh, 512, &[layer([90, 60, 30, 128], None, 1.0, Blend::Multiply)], 0);
    let p = c.read_image(&gpu).unwrap().get_pixel(9, 9).0;
    assert!(p.iter().zip([90, 60, 30, 128]).all(|(a, b)| a.abs_diff(b) <= 1), "{p:?}");
}

/// Every kind of edit, then undo to the start and redo to the end.
#[test]
fn layer_edits_undo_and_redo() {
    let gpu = gpu();
    let mesh = Mesh::from(cube(2.0));
    let regions = Regions::build(&mesh);
    let face = regions.select(Region::Face, 0);
    let mut c = Canvas::new(&gpu, &mesh, 512, None);
    let center = (0..3).map(|j| mesh.uvs[mesh.indices[j] as usize]).sum::<Vec2>() / 3.0;
    let mut states = vec![(c.read_image(&gpu).unwrap(), c.layers().len())];
    type Edit<'a> = Box<dyn Fn(&mut Canvas) + 'a>;
    let edits: Vec<Edit> = vec![
        Box::new(|c| c.add_layer(&gpu)),
        Box::new(|c| assert!(c.fill(&gpu, &mesh, &face, &RED))),
        Box::new(|c| c.add_mask(&gpu, true)),
        Box::new(|c| {
            assert_eq!(c.target(), Target::Mask);
            assert!(c.fill(&gpu, &mesh, &face, &Paint { mode: PaintMode::Erase, opacity: 0.5, ..RED }));
        }),
        Box::new(|c| {
            let (id, old) = (c.layers()[1].id, c.layers()[1].info.clone());
            c.set_info(&gpu, 1, LayerInfo { opacity: 0.5, ..old.clone() });
            c.commit_info(id, old);
        }),
        Box::new(|c| c.duplicate_layer(&gpu)),
        Box::new(|c| c.merge_down(&gpu)),
        Box::new(|c| c.move_layer(&gpu, 1, 0)),
        Box::new(|c| c.delete_layer(&gpu)),
    ];
    for e in &edits {
        e(&mut c);
        states.push((c.read_image(&gpu).unwrap(), c.layers().len()));
    }
    let reds: Vec<u8> =
        states.iter().map(|(i, _)| i.get_pixel((center.x * 512.0) as u32, (center.y * 512.0) as u32).0[1]).collect();
    // Green channel: gray 200, red 0, mask at half 100, opacity 0.5 150, two copies 112.
    let want = [200, 200, 0, 0, 100, 150, 112, 112, 200, 200];
    assert!(reds[..9].iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 2), "{reds:?}");
    for s in states.iter().rev().skip(1) {
        c.undo(&gpu);
        assert!(c.read_image(&gpu).unwrap() == s.0 && c.layers().len() == s.1);
    }
    assert!(!c.can_undo());
    for s in &states[1..] {
        c.redo(&gpu);
        assert!(c.read_image(&gpu).unwrap() == s.0 && c.layers().len() == s.1);
    }
}

#[test]
fn fill_stays_inside_the_face() {
    let gpu = gpu();
    let mesh = Mesh::from(cube(2.0));
    let mut c = Canvas::new(&gpu, &mesh, 1024, None);
    c.fill(&gpu, &mesh, &Regions::build(&mesh).select(Region::Island, 4), &RED);
    let img = c.read_image(&gpu).unwrap();
    for (i, t) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        let uv = t.iter().map(|&i| mesh.uvs[i as usize]).sum::<Vec2>() / 3.0 * 1024.0;
        assert_eq!(is_red(img.get_pixel(uv.x as u32, uv.y as u32)), i / 2 == 2, "triangle {i}");
    }
}

/// The 2D brush paints texels by distance in the texture, also outside islands and across tiles.
#[test]
fn flat_brush_paints_texels() {
    let gpu = gpu();
    let mesh = Mesh::from(cube(2.0));
    let mut c = Canvas::new(&gpu, &mesh, 512, None);
    let before = c.read_image(&gpu).unwrap();
    let mut stroke = FlatStroke::default();
    let segments: Vec<Segment> = [(4.0, 100.0), (60.0, 100.0), (200.0, 100.0)]
        .iter()
        .filter_map(|&(x, y)| stroke.move_to(Vec2::new(x, y), 6.0))
        .collect();
    // Two batches, one stroke.
    assert!(c.paint_flat(&gpu, &segments[..2], &RED) > 0);
    assert_eq!(c.paint_flat(&gpu, &segments[2..], &RED), 2, "one tile row, two tiles");
    assert!(c.end_stroke(&gpu));
    let img = c.read_image(&gpu).unwrap();
    // Texel 2 lies left of the first island: the 2D brush ignores the surface.
    for x in [2, 30, 127, 128, 200] {
        assert!(is_red(img.get_pixel(x, 100)), "gap at {x}");
    }
    for (x, y) in [(150, 93), (150, 107), (207, 100), (300, 100)] {
        assert!(!is_red(img.get_pixel(x, y)), "painted at {x}, {y}");
    }
    c.undo(&gpu);
    assert!(c.read_image(&gpu).unwrap() == before);
}

#[test]
fn flat_view_shows_texture_and_wire() {
    let gpu = gpu();
    let mesh = Mesh::from(cube(2.0));
    let c = Canvas::new(&gpu, &mesh, 512, None);
    let wire = Wire::new(&gpu, &mesh).unwrap();
    let view = FlatView::new(&gpu, UVec2::splat(256));
    // The texture square in the middle half of the view.
    view.render(&gpu, &c, Some(&wire), Vec2::splat(64.0), 128.0, &[]);
    let img = view.read_image(&gpu).unwrap();
    assert_eq!(img.get_pixel(10, 10).0, [33, 36, 41, 255], "background");
    assert_eq!(img.get_pixel(64 + 64, 64 + 1).0, [200, 200, 200, 255], "plain texture between islands");
    // The left border of the first island, at u = 0.02.
    let cyan = |x: u32| {
        let [r, g, b, _] = img.get_pixel(x, 64 + 20).0;
        r < 150 && g > 170 && b > 200
    };
    assert!((64..=68).any(cyan), "no island border");
    assert!(!cyan(64 + 20), "border inside the island");
}

/// With a selection, the 3D and the 2D brush change only the selected triangles and their padding.
#[test]
fn selection_limits_the_brush() {
    let gpu = gpu();
    let mesh = Mesh::from(cube(2.0));
    let regions = Regions::build(&mesh);
    let mut c = Canvas::new(&gpu, &mesh, 512, None);
    let mut sel = Selection::new(mesh.indices.len() / 3);
    sel.apply(Change::Replace, &regions.select(Region::Face, 0)); // +X
    c.set_selection(&gpu, &sel);
    let center = |face: usize| {
        let uv = (0..6).map(|j| mesh.uvs[mesh.indices[face * 6 + j] as usize]).sum::<Vec2>() / 6.0 * 512.0;
        (uv.x as u32, uv.y as u32)
    };
    let red_at = |c: &Canvas, (x, y): (u32, u32)| is_red(c.read_image(&gpu).unwrap().get_pixel(x, y));
    // A dab on the corner reaches +X, +Y and +Z.
    c.paint(&gpu, &[dab(Vec3::ONE, Vec3::ONE.normalize(), 2.5)], &RED);
    c.end_stroke(&gpu);
    assert!(red_at(&c, center(0)), "selected face");
    assert!(!red_at(&c, center(1)) && !red_at(&c, center(2)), "other faces");
    c.undo(&gpu);

    // The 2D brush across the whole texture.
    let mut stroke = FlatStroke::default();
    let s: Vec<Segment> =
        [(0.0, 256.0), (512.0, 256.0)].iter().filter_map(|&(x, y)| stroke.move_to(Vec2::new(x, y), 300.0)).collect();
    c.paint_flat(&gpu, &s, &RED);
    c.end_stroke(&gpu);
    let img = c.read_image(&gpu).unwrap();
    let right = (0..6).map(|j| mesh.uvs[mesh.indices[j] as usize].x * 512.0).fold(0.0, f32::max) as u32;
    assert!(is_red(img.get_pixel(center(0).0, center(0).1)));
    assert!(is_red(img.get_pixel(right + 4, center(0).1)), "padding of the selected island");
    assert!(!is_red(img.get_pixel(right + 14, center(0).1)), "past the padding");
    assert!(!is_red(img.get_pixel(center(4).0, center(4).1)), "other island");

    // The 2D view outlines the selection and leaves its inside alone.
    let view = FlatView::new(&gpu, UVec2::splat(512));
    let edges = Edges::uv(&mesh);
    sel.apply(Change::Replace, &regions.select(Region::Face, 8)); // the face of triangle 8, at cell 4
    let inside = |t: u32| sel.contains(t);
    let outline = Lines::uv(&gpu, &mesh, &edges.ends(&edges.outline(inside)));
    assert_eq!(outline.len(), 4);
    let shot = |overlay: &[LineDraw]| {
        view.render(&gpu, &c, None, Vec2::ZERO, 512.0, overlay);
        view.read_image(&gpu).unwrap()
    };
    let plain = shot(&[]);
    let marked = shot(&[LineDraw { lines: &outline, color: [1.0, 0.6, 0.1, 1.0], width: 3.0 }]);
    let (x, y) = center(4);
    assert_eq!(marked.get_pixel(x, y), plain.get_pixel(x, y), "no tint inside");
    let left = (0..6).map(|j| mesh.uvs[mesh.indices[24 + j] as usize].x * 512.0).fold(512.0, f32::min);
    let orange = |p: &image::Rgba<u8>| p.0[0] > 230 && (130..190).contains(&p.0[1]) && p.0[2] < 60;
    assert!(orange(marked.get_pixel(left.round() as u32, y)), "{:?}", marked.get_pixel(left as u32, y));
    assert!(!orange(plain.get_pixel(left.round() as u32, y)));
}

/// A square tip reaches the corners a round one misses, grain leaves gaps.
#[test]
fn brush_tips_and_grain() {
    let gpu = gpu();
    let mesh = Mesh::from(cube(2.0));
    let mut c = Canvas::new(&gpu, &mesh, 512, None);
    let dot = |c: &mut Canvas, paint: &Paint| {
        let s = FlatStroke::default().move_to(Vec2::new(100.0, 100.0), 20.0).unwrap();
        c.paint_flat(&gpu, &[s], paint);
        c.end_stroke(&gpu);
        let img = c.read_image(&gpu).unwrap();
        c.undo(&gpu);
        img
    };
    let hard = Paint { hardness: 1.0, ..RED };
    let round = dot(&mut c, &hard);
    let square = dot(&mut c, &Paint { tip: Tip::Square, ..hard });
    let corner = (117, 117);
    assert!(is_red(round.get_pixel(100, 100)) && !is_red(round.get_pixel(corner.0, corner.1)));
    assert!(is_red(square.get_pixel(corner.0, corner.1)), "square corner");
    assert!(!is_red(square.get_pixel(122, 100)), "square edge");

    let grainy = dot(&mut c, &Paint { grain: 0.5, grain_scale: 0.2, ..hard });
    let inside = (88..112).flat_map(|y| (88..112).map(move |x| (x, y)));
    let red = inside.clone().filter(|&(x, y)| is_red(grainy.get_pixel(x, y))).count();
    let all = inside.count();
    assert!(red > all / 10 && red < all * 9 / 10, "{red} of {all}");
}

/// Saves a picture for a human and prints frame cost. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn speed_100k_triangles_2k() {
    let gpu = gpu();
    let mesh = Mesh::from(uv_sphere(1.0, 320, 160));
    println!("{} triangles, 10 layers", mesh.indices.len() / 3);
    let t = Instant::now();
    let mut canvas = Canvas::new(&gpu, &mesh, 2048, None);
    for _ in 1..10 {
        canvas.add_layer(&gpu);
    }
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    println!("prepare {:?}", t.elapsed());
    let t = Instant::now();
    let wire = Wire::new(&gpu, &mesh).unwrap();
    println!("UV wire {:?}", t.elapsed());
    let t = Instant::now();
    let regions = Regions::build(&mesh);
    let edges = Edges::surface(&mesh);
    let uv_edges = Edges::uv(&mesh);
    let shape = edges.shape(&mesh);
    println!("regions and edges {:?}", t.elapsed());
    let mut sel = Selection::new(mesh.indices.len() / 3);
    sel.apply(Change::Replace, &regions.select(Region::Part, 0)[..50_000]);
    let t = Instant::now();
    let inside = |t: u32| sel.contains(t);
    let outline = Lines::surface(&gpu, &mesh, &edges.ends(&edges.outline(inside)));
    let inner = Lines::surface(&gpu, &mesh, &edges.ends(&edges.within(&shape, inside)));
    let uv_outline = Lines::uv(&gpu, &mesh, &uv_edges.ends(&uv_edges.outline(inside)));
    println!("selection marks {:?} ({} + {} + {} lines)", t.elapsed(), outline.len(), inner.len(), uv_outline.len());
    let flat = FlatView::new(&gpu, UVec2::new(1000, 1000));
    let mut times = Vec::new();
    for i in 0..60 {
        let t = Instant::now();
        flat.render(&gpu, &canvas, Some(&wire), Vec2::splat(40.0 - i as f32), 920.0 + i as f32 * 8.0, &[]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        times.push(t.elapsed().as_secs_f32() * 1000.0);
    }
    times.sort_by(f32::total_cmp);
    println!("2D view 1000x1000: median {:.2} ms, max {:.2} ms", times[30], times[59]);
    flat.read_image(&gpu).unwrap().save("target/flat_view.png").unwrap();
    let size = UVec2::new(1600, 1000);
    let view = Viewport::new(&gpu, size);
    let mut cam = Camera::default();
    cam.frame(Vec3::ZERO, 1.0);
    for radius in [20.0, 60.0, 250.0] {
        let mut stroke = Stroke::default();
        let mut times = Vec::new();
        for i in 0..240 {
            let a = i as f32 * 0.08;
            let pos = Vec2::new(800.0 + a.cos() * 250.0, 500.0 + (a * 1.3).sin() * 250.0);
            let t = Instant::now();
            let segments = stroke.move_to(&mesh, &cam, pos, size.as_vec2(), radius);
            canvas.paint(&gpu, &segments, &RED);
            view.render(&gpu, &canvas, &cam, true, &[]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            times.push(t.elapsed().as_secs_f32() * 1000.0);
        }
        canvas.end_stroke(&gpu);
        times.sort_by(f32::total_cmp);
        println!("radius {radius}: median {:.2} ms, p99 {:.2} ms", times[120], times[237]);
        if radius < 250.0 {
            view.read_image(&gpu).unwrap().save(format!("target/view_{radius}.png")).unwrap();
        }
    }
}
