//! 3D bounds of every texture tile, so a brush only touches tiles it can reach.
use crate::{bvh::Aabb, mesh::Mesh};
use glam::{Vec2, Vec3};

pub const TILE: u32 = 128;
/// Texels painted past island borders. Must match the number of dilation passes.
pub const PADDING: u32 = 8;

pub struct TileMap {
    pub side: u32,
    pub bounds: Vec<Aabb>,
}

impl TileMap {
    pub fn build(mesh: &Mesh, resolution: u32) -> Self {
        let side = resolution.div_ceil(TILE);
        let mut bounds = vec![Aabb::EMPTY; (side * side) as usize];
        let scale = resolution as f32 / TILE as f32;
        let pad = (PADDING + 1) as f32 / TILE as f32;
        let mut poly = Vec::with_capacity(8);
        let mut next = Vec::with_capacity(8);
        for t in mesh.indices.as_chunks::<3>().0 {
            let v = [0, 1, 2].map(|j| {
                let i = t[j] as usize;
                (mesh.uvs[i] * scale, mesh.positions[i])
            });
            let lo = v[0].0.min(v[1].0).min(v[2].0) - Vec2::splat(pad);
            let hi = v[0].0.max(v[1].0).max(v[2].0) + Vec2::splat(pad);
            if !lo.is_finite() || !hi.is_finite() || hi.min_element() < 0.0 || lo.max_element() >= side as f32 {
                continue;
            }
            let last = side - 1;
            for y in (lo.y.max(0.0) as u32)..=(hi.y as u32).min(last) {
                for x in (lo.x.max(0.0) as u32)..=(hi.x as u32).min(last) {
                    poly.clear();
                    poly.extend_from_slice(&v);
                    let cell = Vec2::new(x as f32, y as f32);
                    for (axis, sign, limit) in [
                        (0, 1.0, cell.x - pad),
                        (0, -1.0, -(cell.x + 1.0 + pad)),
                        (1, 1.0, cell.y - pad),
                        (1, -1.0, -(cell.y + 1.0 + pad)),
                    ] {
                        clip(&poly, &mut next, |uv| uv[axis] * sign - limit);
                        std::mem::swap(&mut poly, &mut next);
                    }
                    let b = &mut bounds[(y * side + x) as usize];
                    poly.iter().for_each(|p| b.grow(p.1));
                }
            }
        }
        Self { side, bounds }
    }
}

/// Tiles that the listed triangles and their padding can touch.
pub fn tiles_of(mesh: &Mesh, triangles: &[u32], resolution: u32) -> Vec<u32> {
    let side = resolution.div_ceil(TILE);
    let scale = resolution as f32 / TILE as f32;
    let pad = Vec2::splat((PADDING + 1) as f32 / TILE as f32);
    let mut used = vec![false; (side * side) as usize];
    for &t in triangles {
        let uv = [0, 1, 2].map(|j| mesh.uvs[mesh.indices[t as usize * 3 + j] as usize] * scale);
        let lo = uv[0].min(uv[1]).min(uv[2]) - pad;
        let hi = uv[0].max(uv[1]).max(uv[2]) + pad;
        if !lo.is_finite() || !hi.is_finite() || hi.min_element() < 0.0 || lo.max_element() >= side as f32 {
            continue;
        }
        for y in (lo.y.max(0.0) as u32)..=(hi.y as u32).min(side - 1) {
            for x in (lo.x.max(0.0) as u32)..=(hi.x as u32).min(side - 1) {
                used[(y * side + x) as usize] = true;
            }
        }
    }
    (0..side * side).filter(|&i| used[i as usize]).collect()
}

fn clip(input: &[(Vec2, Vec3)], out: &mut Vec<(Vec2, Vec3)>, dist: impl Fn(Vec2) -> f32) {
    out.clear();
    for (i, &b) in input.iter().enumerate() {
        let a = input[(i + input.len() - 1) % input.len()];
        let (da, db) = (dist(a.0), dist(b.0));
        if (da >= 0.0) != (db >= 0.0) {
            let t = da / (da - db);
            out.push((a.0.lerp(b.0, t), a.1.lerp(b.1, t)));
        }
        if db >= 0.0 {
            out.push(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{cube, uv_sphere};

    /// Every surface point must lie inside the bounds of the tile its UV falls in.
    #[test]
    fn bounds_cover_surface() {
        for mesh in [Mesh::from(cube(2.0)), Mesh::from(uv_sphere(1.0, 32, 16))] {
            let map = TileMap::build(&mesh, 1024);
            for t in mesh.indices.as_chunks::<3>().0 {
                for (u, v) in [(0.33, 0.33), (0.1, 0.8), (0.8, 0.1), (0.05, 0.05), (0.5, 0.49)] {
                    let w = [1.0 - u - v, u, v];
                    let uv: Vec2 = (0..3).map(|j| mesh.uvs[t[j] as usize] * w[j]).sum();
                    let p: Vec3 = (0..3).map(|j| mesh.positions[t[j] as usize] * w[j]).sum();
                    let c = (uv * map.side as f32).as_uvec2();
                    assert!(map.bounds[(c.y * map.side + c.x) as usize].touches_segment(p, p, 1e-4));
                }
            }
        }
    }

    #[test]
    fn bounds_are_tight() {
        let map = TileMap::build(&Mesh::from(cube(2.0)), 1024);
        let reached = map.bounds.iter().filter(|b| b.touches_segment(Vec3::ONE, Vec3::ONE, 0.1)).count();
        assert!(reached > 0 && reached <= 12, "{reached}");
    }
}
