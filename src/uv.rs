//! UV space: wireframe edges, picking a triangle and the 2D view transform.
use crate::mesh::Mesh;
use glam::Vec2;
use std::collections::HashMap;

/// One edge in UV space. `border` marks island borders: seams and open edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub a: Vec2,
    pub b: Vec2,
    pub border: bool,
}

/// Every edge once. Borders come last, so they are drawn on top.
pub fn edges(mesh: &Mesh) -> Vec<Edge> {
    // Corners with the same point and the same UV are one vertex. Adding zero turns -0.0 into 0.0.
    let mut ids: HashMap<[u32; 5], u32> = HashMap::new();
    let vertex: Vec<u32> = (0..mesh.positions.len())
        .map(|i| {
            let ([x, y, z], [u, v]) = (mesh.positions[i].to_array(), mesh.uvs[i].to_array());
            let next = ids.len() as u32;
            *ids.entry([x, y, z, u, v].map(|c| (c + 0.0).to_bits())).or_insert(next)
        })
        .collect();
    // Welded vertices of an edge, then how often it is used and one pair of its corners.
    let mut uses: HashMap<(u32, u32), (u32, u32, u32)> = HashMap::new();
    for t in mesh.indices.as_chunks::<3>().0 {
        for k in 0..3 {
            let (i, j) = (t[k], t[(k + 1) % 3]);
            let (a, b) = (vertex[i as usize], vertex[j as usize]);
            if a != b {
                uses.entry((a.min(b), a.max(b))).and_modify(|u| u.0 += 1).or_insert((1, i, j));
            }
        }
    }
    let mut out: Vec<Edge> = uses
        .into_values()
        .map(|(n, i, j)| Edge { a: mesh.uvs[i as usize], b: mesh.uvs[j as usize], border: n == 1 })
        .collect();
    out.sort_by_key(|e| e.border);
    out
}

/// The first triangle that covers `uv`.
pub fn triangle_at(mesh: &Mesh, uv: Vec2) -> Option<usize> {
    mesh.indices.as_chunks::<3>().0.iter().position(|t| {
        let [a, b, c] = t.map(|i| mesh.uvs[i as usize]);
        if (b - a).perp_dot(c - a) == 0.0 {
            return false;
        }
        let side = |p: Vec2, q: Vec2| (q - p).perp_dot(uv - p);
        let d = [side(a, b), side(b, c), side(c, a)];
        d.iter().all(|&s| s >= 0.0) || d.iter().all(|&s| s <= 0.0)
    })
}

/// Where the texture square sits in the 2D view. UV (0, 0) is the top left corner of the texture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View2d {
    /// UV point in the middle of the view.
    pub center: Vec2,
    /// Points per UV unit. Zero means the view still has to be framed.
    pub zoom: f32,
}

impl Default for View2d {
    fn default() -> Self {
        Self { center: Vec2::splat(0.5), zoom: 0.0 }
    }
}

impl View2d {
    const ZOOM: std::ops::RangeInclusive<f32> = 16.0..=500_000.0;

    pub fn frame(&mut self, size: Vec2) {
        self.center = Vec2::splat(0.5);
        self.zoom = (size.min_element() * 0.92).clamp(*Self::ZOOM.start(), *Self::ZOOM.end());
    }

    pub fn to_screen(&self, uv: Vec2, size: Vec2) -> Vec2 {
        size * 0.5 + (uv - self.center) * self.zoom
    }

    pub fn to_uv(&self, pos: Vec2, size: Vec2) -> Vec2 {
        self.center + (pos - size * 0.5) / self.zoom
    }

    pub fn pan(&mut self, delta: Vec2) {
        self.center -= delta / self.zoom;
    }

    /// Keeps the UV point under `pos` in place.
    pub fn zoom_at(&mut self, pos: Vec2, size: Vec2, steps: f32) {
        let before = self.to_uv(pos, size);
        self.zoom = (self.zoom * 1.25f32.powf(steps)).clamp(*Self::ZOOM.start(), *Self::ZOOM.end());
        self.center += before - self.to_uv(pos, size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{cube, uv_sphere};

    #[test]
    fn cube_faces_are_islands() {
        let e = edges(&Mesh::from(cube(2.0)));
        // Six quads: four border edges and one diagonal each.
        assert_eq!(e.iter().filter(|e| e.border).count(), 24);
        assert_eq!(e.iter().filter(|e| !e.border).count(), 6);
        assert!(e.last().unwrap().border);
    }

    #[test]
    fn sphere_border_is_the_seam_and_the_frame() {
        let (segments, rings) = (16, 8);
        let e = edges(&Mesh::from(uv_sphere(1.0, segments, rings)));
        // Both sides of the seam are borders, the meridian in the middle is not.
        // The first pole corner (u = 0) has no triangle, so one side starts a ring lower.
        let on = |e: &&Edge, u: f32| e.a.x == u && e.b.x == u;
        assert_eq!(
            e.iter().filter(|e| on(e, 0.0) || on(e, 1.0)).filter(|e| e.border).count(),
            2 * (rings - 1) as usize
        );
        let inner = |e: &&Edge| [e.a.y, e.b.y].iter().all(|&v| v > 0.0 && v < 1.0);
        assert!(e.iter().filter(|e| on(e, 0.5) && inner(e)).all(|e| !e.border));
        // Every pole corner has its own UV, so both pole edges of each fan triangle are borders.
        // At each pole one of them is also on the seam.
        assert_eq!(e.iter().filter(|e| e.border).count(), 4 * segments as usize + 2 * (rings - 2) as usize);
    }

    #[test]
    fn picks_the_triangle_under_the_uv() {
        let mesh = Mesh::from(cube(2.0));
        for (i, t) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            let center = t.iter().map(|&v| mesh.uvs[v as usize]).sum::<Vec2>() / 3.0;
            assert_eq!(triangle_at(&mesh, center), Some(i));
        }
        assert_eq!(triangle_at(&mesh, Vec2::splat(-1.0)), None);
    }

    #[test]
    fn zoom_keeps_the_point_under_the_cursor() {
        let size = Vec2::new(800.0, 600.0);
        let mut v = View2d::default();
        v.frame(size);
        assert_eq!(v.to_screen(Vec2::splat(0.5), size), size * 0.5);
        let cursor = Vec2::new(100.0, 450.0);
        let uv = v.to_uv(cursor, size);
        v.zoom_at(cursor, size, 3.0);
        assert!(v.to_uv(cursor, size).abs_diff_eq(uv, 1e-5));
        v.pan(Vec2::new(10.0, 0.0));
        assert!(v.to_screen(uv, size).abs_diff_eq(cursor + Vec2::new(10.0, 0.0), 1e-3));
    }
}
