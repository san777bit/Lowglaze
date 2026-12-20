//! Mesh edges for the views: the wireframe and the outline of a set of triangles.
use crate::mesh::Mesh;
use std::collections::HashMap;

/// Edges between welded vertices and the triangles on each of them.
pub struct Edges {
    /// One pair of mesh vertices per edge.
    ends: Vec<[u32; 2]>,
    /// Triangles of edge `e` are `faces[start[e]..start[e + 1]]`.
    start: Vec<u32>,
    faces: Vec<u32>,
}

impl Edges {
    /// Corners at the same point are one vertex: edges of the model in 3D.
    pub fn surface(mesh: &Mesh) -> Self {
        Self::build(mesh, |i| {
            let p = mesh.positions[i];
            [p.x, p.y, p.z, 0.0, 0.0]
        })
    }

    /// Corners with the same point and UV are one vertex: edges in the 2D view, seams are open.
    pub fn uv(mesh: &Mesh) -> Self {
        Self::build(mesh, |i| {
            let (p, uv) = (mesh.positions[i], mesh.uvs[i]);
            [p.x, p.y, p.z, uv.x, uv.y]
        })
    }

    fn build(mesh: &Mesh, key: impl Fn(usize) -> [f32; 5]) -> Self {
        // Adding zero turns -0.0 into 0.0, the rest is compared bit by bit.
        let mut ids: HashMap<[u32; 5], u32> = HashMap::new();
        let id: Vec<u32> = (0..mesh.positions.len())
            .map(|i| {
                let next = ids.len() as u32;
                *ids.entry(key(i).map(|c| (c + 0.0).to_bits())).or_insert(next)
            })
            .collect();
        let mut index: HashMap<(u32, u32), u32> = HashMap::new();
        let mut ends = Vec::new();
        let mut uses = Vec::new();
        for (t, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            for k in 0..3 {
                let (i, j) = (tri[k], tri[(k + 1) % 3]);
                let (a, b) = (id[i as usize], id[j as usize]);
                if a == b {
                    continue;
                }
                let e = *index.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    ends.push([i, j]);
                    ends.len() as u32 - 1
                });
                uses.push((e, t as u32));
            }
        }
        uses.sort_unstable();
        let mut start = vec![0u32; ends.len() + 1];
        uses.iter().for_each(|&(e, _)| start[e as usize + 1] += 1);
        (1..start.len()).for_each(|i| start[i] += start[i - 1]);
        Self { ends, start, faces: uses.into_iter().map(|u| u.1).collect() }
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    fn faces(&self, e: usize) -> &[u32] {
        &self.faces[self.start[e] as usize..self.start[e + 1] as usize]
    }

    /// Edges that show the shape: no edges between two triangles in one plane, like the diagonal of a quad.
    pub fn shape(&self, mesh: &Mesh) -> Vec<u32> {
        let normals: Vec<_> = mesh
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
                (b - a).cross(c - a).normalize_or_zero()
            })
            .collect();
        let flat = |a: u32, b: u32| normals[a as usize].dot(normals[b as usize]) > 0.999_999;
        (0..self.len() as u32).filter(|&e| !matches!(self.faces(e as usize), &[a, b] if flat(a, b))).collect()
    }

    /// Border of the triangles for which `inside` is true: edges between an inside and an outside
    /// triangle, and open edges of inside triangles.
    pub fn outline(&self, inside: impl Fn(u32) -> bool) -> Vec<u32> {
        (0..self.len() as u32)
            .filter(|&e| {
                let f = self.faces(e as usize);
                let n = f.iter().filter(|&&t| inside(t)).count();
                n > 0 && (n < f.len() || f.len() == 1)
            })
            .collect()
    }

    /// Of the given edges, those that have only inside triangles.
    pub fn within(&self, edges: &[u32], inside: impl Fn(u32) -> bool) -> Vec<u32> {
        edges.iter().copied().filter(|&e| self.faces(e as usize).iter().all(|&t| inside(t))).collect()
    }

    /// Vertex pairs of the given edges.
    pub fn ends(&self, edges: &[u32]) -> Vec<[u32; 2]> {
        edges.iter().map(|&e| self.ends[e as usize]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        primitives::{cube, uv_sphere},
        regions::{Region, Regions},
    };

    #[test]
    fn cube_edges() {
        let mesh = Mesh::from(cube(2.0));
        let regions = Regions::build(&mesh);
        let surface = Edges::surface(&mesh);
        // 12 cube edges and 6 diagonals.
        assert_eq!(surface.len(), 18);
        assert_eq!(surface.shape(&mesh).len(), 12);

        // One face selected: its four sides in 3D, the diagonal is inside.
        let face = regions.select(Region::Face, 0);
        let inside = |t: u32| face.contains(&t);
        assert_eq!(surface.outline(inside).len(), 4);
        assert_eq!(surface.within(&(0..18).collect::<Vec<_>>(), inside).len(), 1);
        // Everything selected on a closed model: no border.
        assert!(surface.outline(|_| true).is_empty());

        // In UV every cube face is an island, so the whole cube has 24 border edges there.
        let uv = Edges::uv(&mesh);
        assert_eq!(uv.outline(|_| true).len(), 24);
        assert_eq!(uv.outline(inside).len(), 4);
    }

    #[test]
    fn dense_sphere_keeps_its_quads() {
        let (segments, rings) = (320, 160);
        let mesh = Mesh::from(uv_sphere(1.0, segments, rings));
        let edges = Edges::surface(&mesh);
        // Rings and meridians stay, the diagonals go.
        let quads = (segments * (rings - 2)) as usize;
        let shape = edges.shape(&mesh).len();
        assert!(shape >= 2 * quads - 4 * segments as usize, "{shape} of {} for {quads} quads", edges.len());
        assert!(edges.shape(&mesh).len() < edges.len());
    }
}
