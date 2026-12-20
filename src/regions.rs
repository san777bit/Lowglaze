//! Groups of triangles that a fill can cover.
use crate::{mesh::Mesh, selection::Selection};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    /// Connected triangles in one plane, so a quad counts as one face.
    Face,
    /// UV island.
    Island,
    /// Geometry connected by shared points.
    Part,
    All,
}

impl Region {
    pub const ALL: [(Self, &'static str); 4] =
        [(Self::Face, "Face"), (Self::Island, "UV island"), (Self::Part, "Part"), (Self::All, "Everything")];
}

/// One label per triangle for each kind of region.
pub struct Regions {
    face: Vec<u32>,
    island: Vec<u32>,
    part: Vec<u32>,
    /// Welded point of every triangle corner.
    corners: Vec<u32>,
    points: usize,
}

impl Regions {
    pub fn build(mesh: &Mesh) -> Self {
        let count = mesh.indices.len() / 3;
        let (mut face, mut island, mut part) = (Union::new(count), Union::new(count), Union::new(count));
        let mut points: HashMap<[u32; 3], u32> = HashMap::new();
        // Adding zero turns -0.0 into 0.0, the rest is compared bit by bit.
        let point: Vec<u32> = mesh
            .positions
            .iter()
            .map(|p| {
                let next = points.len() as u32;
                *points.entry(p.to_array().map(|v| (v + 0.0).to_bits())).or_insert(next)
            })
            .collect();
        let triangles = mesh.indices.as_chunks::<3>().0;
        let normals: Vec<_> = triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
                (b - a).cross(c - a).normalize_or_zero()
            })
            .collect();

        let mut owner: HashMap<u32, u32> = HashMap::new();
        let mut edges: HashMap<(u32, u32), Vec<EdgeUse>> = HashMap::new();
        for (i, t) in triangles.iter().enumerate() {
            let i = i as u32;
            for k in 0..3 {
                let (v, w) = (t[k], t[(k + 1) % 3]);
                let (a, b) = (point[v as usize], point[w as usize]);
                part.join(i, *owner.entry(a).or_insert(i));
                if a == b {
                    continue;
                }
                // Vertices are stored in the order of the welded points.
                let (key, v, w) = if a < b { ((a, b), v, w) } else { ((b, a), w, v) };
                let others = edges.entry(key).or_default();
                for &(j, ov, ow) in others.iter() {
                    if normals[i as usize].dot(normals[j as usize]) > 0.9998 {
                        face.join(i, j);
                    }
                    let same = |x: u32, y: u32| mesh.uvs[x as usize].abs_diff_eq(mesh.uvs[y as usize], 1e-6);
                    if same(v, ov) && same(w, ow) {
                        island.join(i, j);
                    }
                }
                others.push((i, v, w));
            }
        }
        let corners = mesh.indices.iter().map(|&i| point[i as usize]).collect();
        Self { face: face.labels(), island: island.labels(), part: part.labels(), corners, points: points.len() }
    }

    /// Labels of every triangle. None for `All`, which is one region.
    pub fn labels(&self, region: Region) -> Option<&[u32]> {
        match region {
            Region::Face => Some(&self.face),
            Region::Island => Some(&self.island),
            Region::Part => Some(&self.part),
            Region::All => None,
        }
    }

    /// The given triangles and every triangle in a region with one of them.
    pub fn expand(&self, region: Region, triangles: &[u32]) -> Vec<u32> {
        if triangles.is_empty() {
            return Vec::new();
        }
        let Some(labels) = self.labels(region) else { return (0..self.face.len() as u32).collect() };
        let wanted: HashSet<u32> = triangles.iter().map(|&t| labels[t as usize]).collect();
        (0..labels.len() as u32).filter(|&t| wanted.contains(&labels[t as usize])).collect()
    }

    fn touched_points(&self, selection: &Selection, selected: bool) -> Vec<bool> {
        let mut touched = vec![false; self.points];
        for (t, c) in self.corners.as_chunks::<3>().0.iter().enumerate() {
            if selection.contains(t as u32) == selected {
                c.iter().for_each(|&p| touched[p as usize] = true);
            }
        }
        touched
    }

    /// Triangles that share a point with the selection: the selection grown by one ring.
    pub fn grow(&self, selection: &Selection) -> Vec<u32> {
        let touched = self.touched_points(selection, true);
        let triangles = self.corners.as_chunks::<3>().0.iter().enumerate();
        triangles.filter(|(_, c)| c.iter().any(|&p| touched[p as usize])).map(|(t, _)| t as u32).collect()
    }

    /// Selected triangles that share a point with an unselected one: what shrinking takes away.
    pub fn rim(&self, selection: &Selection) -> Vec<u32> {
        let touched = self.touched_points(selection, false);
        let triangles = self.corners.as_chunks::<3>().0.iter().enumerate();
        triangles
            .filter(|(t, c)| selection.contains(*t as u32) && c.iter().any(|&p| touched[p as usize]))
            .map(|(t, _)| t as u32)
            .collect()
    }

    pub fn select(&self, region: Region, triangle: usize) -> Vec<u32> {
        let labels = match region {
            Region::Face => &self.face,
            Region::Island => &self.island,
            Region::Part => &self.part,
            Region::All => return (0..self.face.len() as u32).collect(),
        };
        (0..labels.len() as u32).filter(|&i| labels[i as usize] == labels[triangle]).collect()
    }
}

/// Triangle and its two vertices on a shared edge.
type EdgeUse = (u32, u32, u32);

struct Union(Vec<u32>);

impl Union {
    fn new(n: usize) -> Self {
        Self((0..n as u32).collect())
    }

    fn root(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            self.0[i as usize] = self.0[self.0[i as usize] as usize];
            i = self.0[i as usize];
        }
        i
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b) as usize] = a.min(b);
    }

    fn labels(mut self) -> Vec<u32> {
        (0..self.0.len() as u32).map(|i| self.root(i)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{cube, uv_sphere};

    #[test]
    fn cube_regions() {
        let r = Regions::build(&Mesh::from(cube(2.0)));
        assert_eq!(r.select(Region::Face, 5), [4, 5]);
        assert_eq!(r.select(Region::Island, 5), [4, 5]);
        assert_eq!(r.select(Region::Part, 5).len(), 12);
        assert_eq!(r.select(Region::All, 5).len(), 12);
        assert_eq!(r.expand(Region::Face, &[5, 0]), [0, 1, 4, 5]);
        assert!(r.expand(Region::Face, &[]).is_empty());
    }

    #[test]
    fn grow_and_shrink() {
        use crate::selection::Change;
        let mesh = Mesh::from(cube(2.0));
        let r = Regions::build(&mesh);
        let mut s = Selection::new(12);
        s.apply(Change::Replace, &r.select(Region::Face, 0));
        // A cube face touches every face but the opposite one.
        assert_eq!(r.grow(&s).len(), 10);
        assert_eq!(r.rim(&s).len(), 2);
        s.select_all();
        assert!(r.rim(&s).is_empty(), "nothing outside");
    }

    #[test]
    fn sphere_is_one_island() {
        let mesh = Mesh::from(uv_sphere(1.0, 16, 8));
        let r = Regions::build(&mesh);
        let all = mesh.indices.len() / 3;
        assert_eq!(r.select(Region::Island, 0).len(), all);
        assert_eq!(r.select(Region::Part, 0).len(), all);
        assert_eq!(r.select(Region::Face, 40).len(), 2, "a quad is one face");
    }
}
