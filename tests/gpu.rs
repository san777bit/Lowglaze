//! Runs the real GPU code without a window.
use glam::{UVec2, Vec2, Vec3};
use lowglaze::{
    camera::Camera,
    gpu::{Brush, Canvas, Gpu, Viewport},
    mesh::Mesh,
    primitives::{cube, uv_sphere},
    stroke::{Segment, Stroke},
};
use std::time::Instant;

const RED: Brush = Brush { color: [255, 0, 0], opacity: 1.0, hardness: 0.9 };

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
        canvas.paint(&gpu, &[dab(p + Vec3::Y * 0.2, p, 0.3)], &Brush { color: [0, 0, 255], opacity: 0.5, ..RED });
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
    let brush = Brush { color: [0, 0, 0], opacity: 0.5, hardness: 0.9 };
    for _ in 0..10 {
        canvas.paint(&gpu, &[dab(Vec3::X, Vec3::X, 0.3)], &brush);
    }
    let h = mesh.raycast(Vec3::X * 3.0, Vec3::NEG_X).unwrap();
    let c = canvas.pick(&gpu, mesh.hit_uv(&h)).unwrap();
    assert!(c.iter().all(|v| v.abs_diff(100) <= 1), "{c:?}");
}

/// Saves a picture for a human and prints frame cost. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn speed_100k_triangles_2k() {
    let gpu = gpu();
    let mesh = Mesh::from(uv_sphere(1.0, 320, 160));
    println!("{} triangles", mesh.indices.len() / 3);
    let t = Instant::now();
    let mut canvas = Canvas::new(&gpu, &mesh, 2048, None);
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    println!("prepare {:?}", t.elapsed());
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
            view.render(&gpu, &canvas, &cam, true);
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
