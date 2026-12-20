//! Built-in shapes: the start-up model and test meshes.
use glam::{Vec2, Vec3};

pub struct Primitive {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
}

/// Y up, the UV seam runs from pole to pole.
pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> Primitive {
    let mut p = Primitive { positions: vec![], normals: vec![], uvs: vec![], indices: vec![] };
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let (ring, y) = (v * std::f32::consts::PI).sin_cos();
        for s in 0..=segments {
            // The last column repeats the first position exactly.
            let a = (s % segments) as f32 / segments as f32 * std::f32::consts::TAU;
            let n = Vec3::new(a.sin() * ring, y, a.cos() * ring).normalize();
            p.positions.push(n * radius);
            p.normals.push(n);
            p.uvs.push(Vec2::new(s as f32 / segments as f32, v));
        }
    }
    for r in 0..rings {
        for s in 0..segments {
            let a = r * (segments + 1) + s;
            let b = a + segments + 1;
            if r > 0 {
                p.indices.extend([a, b, a + 1]);
            }
            if r + 1 < rings {
                p.indices.extend([a + 1, b, b + 1]);
            }
        }
    }
    p
}

/// Every face has its own island in a 3x2 grid.
pub fn cube(size: f32) -> Primitive {
    let mut p = Primitive { positions: vec![], normals: vec![], uvs: vec![], indices: vec![] };
    let faces = [
        (Vec3::X, Vec3::NEG_Z, Vec3::Y),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y),
    ];
    for (i, (normal, right, up)) in faces.into_iter().enumerate() {
        let cell = Vec2::new((i % 3) as f32 / 3.0, (i / 3) as f32 / 2.0) + Vec2::splat(0.02);
        let first = p.positions.len() as u32;
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            p.positions.push((normal + right * (x * 2.0 - 1.0) + up * (y * 2.0 - 1.0)) * size * 0.5);
            p.normals.push(normal);
            p.uvs.push(cell + Vec2::new(x, 1.0 - y) * (1.0 / 3.0 - 0.04));
        }
        p.indices.extend([0, 1, 2, 0, 2, 3].map(|k| first + k));
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(p: &Primitive, vertices: usize, triangles: usize) {
        assert_eq!((p.positions.len(), p.indices.len() / 3), (vertices, triangles));
        assert!(p.normals.iter().all(|n| n.is_normalized()));
        assert!(p.uvs.iter().all(|uv| uv.min_element() >= 0.0 && uv.max_element() <= 1.0));
        for t in p.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| p.positions[i as usize]);
            assert!((b - a).cross(c - a).dot(a + b + c) > 0.0, "inward triangle");
            let [a, b, c] = t.map(|i| p.uvs[i as usize]);
            assert!((b - a).perp_dot(c - a).abs() > 1e-7, "empty UV triangle");
        }
    }

    #[test]
    fn shapes_are_valid() {
        check(&uv_sphere(1.5, 24, 12), 25 * 13, 24 * 11 * 2);
        check(&cube(2.0), 24, 12);
    }
}
