//! Ray casting against the mesh. Flat binary BVH, median split.
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Self = Self { min: Vec3::INFINITY, max: Vec3::NEG_INFINITY };

    pub fn grow(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn union(self, o: Self) -> Self {
        Self { min: self.min.min(o.min), max: self.max.max(o.max) }
    }

    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Conservative test of a box swept along a segment, grown by `radius`.
    pub fn touches_segment(&self, a: Vec3, b: Vec3, radius: f32) -> bool {
        if self.is_empty() {
            return false;
        }
        let (lo, hi) = (self.min - Vec3::splat(radius), self.max + Vec3::splat(radius));
        let d = b - a;
        let (mut t0, mut t1) = (0.0f32, 1.0f32);
        for i in 0..3 {
            if d[i].abs() < 1e-12 {
                if a[i] < lo[i] || a[i] > hi[i] {
                    return false;
                }
            } else {
                let (p, q) = ((lo[i] - a[i]) / d[i], (hi[i] - a[i]) / d[i]);
                t0 = t0.max(p.min(q));
                t1 = t1.min(p.max(q));
            }
        }
        t0 <= t1
    }

    fn ray_entry(&self, origin: Vec3, inv: Vec3, max_t: f32) -> Option<f32> {
        let a = (self.min - origin) * inv;
        let b = (self.max - origin) * inv;
        let near = a.min(b).max_element().max(0.0);
        let far = a.max(b).min_element().min(max_t);
        (near <= far).then_some(near)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    pub triangle: usize,
    /// Barycentric weights of the second and third vertex.
    pub u: f32,
    pub v: f32,
}

struct Node {
    bounds: Aabb,
    /// Leaf: first entry in `order`. Inner node: index of the right child (left is the next node).
    start: u32,
    /// Zero for inner nodes.
    count: u32,
}

pub struct Bvh {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

const LEAF: usize = 4;

impl Bvh {
    pub fn build(positions: &[Vec3], indices: &[u32]) -> Self {
        let bounds: Vec<Aabb> = indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let mut b = Aabb::EMPTY;
                t.iter().for_each(|&i| b.grow(positions[i as usize]));
                b
            })
            .collect();
        let mut order: Vec<u32> = (0..bounds.len() as u32).collect();
        let mut nodes = Vec::with_capacity(bounds.len());
        if !order.is_empty() {
            let n = order.len();
            split(&mut nodes, &mut order, 0, n, &bounds);
        }
        Self { nodes, order }
    }

    pub fn bounds(&self) -> Aabb {
        self.nodes.first().map_or(Aabb::EMPTY, |n| n.bounds)
    }

    pub fn raycast(&self, positions: &[Vec3], indices: &[u32], origin: Vec3, dir: Vec3) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = dir.map(|d| if d.abs() < 1e-12 { 1e12f32.copysign(d) } else { 1.0 / d });
        let mut best: Option<Hit> = None;
        let mut stack = vec![0u32];
        while let Some(i) = stack.pop() {
            let node = &self.nodes[i as usize];
            if node.bounds.ray_entry(origin, inv, best.map_or(f32::INFINITY, |h| h.t)).is_none() {
                continue;
            }
            if node.count == 0 {
                stack.push(node.start);
                stack.push(i + 1);
                continue;
            }
            for &tri in &self.order[node.start as usize..(node.start + node.count) as usize] {
                let k = tri as usize * 3;
                let p = [0, 1, 2].map(|j| positions[indices[k + j] as usize]);
                if let Some((t, u, v)) = ray_triangle(origin, dir, p) {
                    if best.is_none_or(|h| t < h.t) {
                        best = Some(Hit { t, triangle: tri as usize, u, v });
                    }
                }
            }
        }
        best
    }
}

fn split(nodes: &mut Vec<Node>, order: &mut [u32], start: usize, end: usize, boxes: &[Aabb]) {
    let mut bounds = Aabb::EMPTY;
    let mut centers = Aabb::EMPTY;
    for &t in &order[start..end] {
        bounds = bounds.union(boxes[t as usize]);
        centers.grow(boxes[t as usize].center());
    }
    let me = nodes.len();
    nodes.push(Node { bounds, start: start as u32, count: (end - start) as u32 });
    if end - start <= LEAF {
        return;
    }
    let size = centers.max - centers.min;
    let axis = if size.x >= size.y && size.x >= size.z {
        0
    } else if size.y >= size.z {
        1
    } else {
        2
    };
    let mid = (end - start) / 2;
    order[start..end].select_nth_unstable_by(mid, |&a, &b| {
        boxes[a as usize].center()[axis].total_cmp(&boxes[b as usize].center()[axis])
    });
    split(nodes, order, start, start + mid, boxes);
    nodes[me].start = nodes.len() as u32;
    nodes[me].count = 0;
    split(nodes, order, start + mid, end, boxes);
}

fn ray_triangle(origin: Vec3, dir: Vec3, p: [Vec3; 3]) -> Option<(f32, f32, f32)> {
    let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det == 0.0 {
        return None;
    }
    let s = origin - p[0];
    let u = s.dot(h) / det;
    let q = s.cross(e1);
    let v = dir.dot(q) / det;
    let t = e2.dot(q) / det;
    // Tiny tolerance, otherwise a ray exactly on a shared edge can slip through.
    (u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6 && t > 0.0).then_some((t, u, v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::uv_sphere;

    #[test]
    fn matches_brute_force() {
        let m = uv_sphere(1.0, 24, 16);
        let bvh = Bvh::build(&m.positions, &m.indices);
        let mut hits = 0;
        for i in 0..400 {
            let a = i as f32 * 0.37;
            let origin = Vec3::new(a.sin() * 3.0, (a * 1.7).sin() * 2.0, a.cos() * 3.0);
            let target = Vec3::new((a * 2.3).sin(), (a * 3.1).cos(), (a * 0.9).sin()) * 1.2;
            let dir = (target - origin).normalize();
            let brute = m
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|t| ray_triangle(origin, dir, [0, 1, 2].map(|j| m.positions[t[j] as usize])))
                .map(|h| h.0)
                .min_by(f32::total_cmp);
            let fast = bvh.raycast(&m.positions, &m.indices, origin, dir).map(|h| h.t);
            assert_eq!(brute, fast);
            hits += brute.is_some() as u32;
        }
        assert!(hits > 100 && hits < 400);
    }

    #[test]
    fn segment_box() {
        let b = Aabb { min: Vec3::ZERO, max: Vec3::ONE };
        assert!(b.touches_segment(Vec3::new(-1.0, 0.5, 0.5), Vec3::new(2.0, 0.5, 0.5), 0.0));
        assert!(b.touches_segment(Vec3::splat(0.5), Vec3::splat(0.5), 0.1));
        assert!(!b.touches_segment(Vec3::new(2.0, 2.0, 0.0), Vec3::new(3.0, 2.0, 0.0), 0.5));
        assert!(!Aabb::EMPTY.touches_segment(Vec3::ZERO, Vec3::ONE, 10.0));
    }
}
