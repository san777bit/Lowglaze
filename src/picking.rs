//! Which triangles a selection box or a selection brush reaches in a view.
use crate::{camera::Camera, mesh::Mesh};
use glam::{Vec2, Vec3};

/// Centers of the triangles, on the surface and in UV.
pub struct Centers {
    surface: Vec<Vec3>,
    uv: Vec<Vec2>,
}

impl Centers {
    pub fn new(mesh: &Mesh) -> Self {
        let triangles = mesh.indices.as_chunks::<3>().0;
        Self {
            surface: triangles
                .iter()
                .map(|t| t.map(|i| mesh.positions[i as usize]).iter().sum::<Vec3>() / 3.0)
                .collect(),
            uv: triangles.iter().map(|t| t.map(|i| mesh.uvs[i as usize]).iter().sum::<Vec2>() / 3.0).collect(),
        }
    }

    /// Triangles whose center lands on a view point for which `inside` is true. Points are in the
    /// same units as `size`, origin at the top left. Hidden triangles count only when `through` is set.
    pub fn in_view(
        &self,
        mesh: &Mesh,
        cam: &Camera,
        size: Vec2,
        through: bool,
        inside: impl Fn(Vec2) -> bool,
    ) -> Vec<u32> {
        let m = cam.view_proj(size);
        let eye = cam.eye();
        (0..self.surface.len() as u32)
            .filter(|&t| {
                let c = self.surface[t as usize];
                let clip = m * c.extend(1.0);
                if clip.w <= 0.0 {
                    return false;
                }
                let ndc = clip.truncate().truncate() / clip.w;
                let p = Vec2::new((ndc.x + 1.0) * 0.5 * size.x, (1.0 - ndc.y) * 0.5 * size.y);
                inside(p) && (through || visible(mesh, eye, c, t))
            })
            .collect()
    }

    /// Triangles whose UV center is a point for which `inside` is true.
    pub fn in_uv(&self, inside: impl Fn(Vec2) -> bool) -> Vec<u32> {
        (0..self.uv.len() as u32).filter(|&t| inside(self.uv[t as usize])).collect()
    }
}

/// Whether nothing stands between the eye and this point of triangle `t`.
fn visible(mesh: &Mesh, eye: Vec3, point: Vec3, t: u32) -> bool {
    let to = point - eye;
    let distance = to.length();
    match mesh.raycast(eye, to / distance) {
        Some(h) => h.triangle == t as usize || h.t >= distance * 0.999,
        None => true,
    }
}

/// Distance from `p` to the segment from `a` to `b`.
pub fn segment_distance(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::cube;

    #[test]
    fn box_sees_only_the_front() {
        let mesh = Mesh::from(cube(2.0));
        let centers = Centers::new(&mesh);
        let cam = Camera { yaw: 0.0, pitch: 0.0, ..Camera::default() };
        let size = Vec2::new(800.0, 600.0);
        let all = |_| true;
        // Looking down -Z: the +Z face is in front, the four sides are edge on and hidden behind it or not.
        let front = centers.in_view(&mesh, &cam, size, false, all);
        let through = centers.in_view(&mesh, &cam, size, true, all);
        assert!(front.len() < through.len());
        assert_eq!(through.len(), 12);
        let half = |p: Vec2| p.x < 400.0;
        assert!(centers.in_view(&mesh, &cam, size, true, half).len() < 12);
        assert_eq!(centers.in_uv(|_| true).len(), 12);
    }

    #[test]
    fn distance_to_a_segment() {
        let (a, b) = (Vec2::ZERO, Vec2::new(10.0, 0.0));
        assert_eq!(segment_distance(Vec2::new(5.0, 3.0), a, b), 3.0);
        assert_eq!(segment_distance(Vec2::new(-4.0, 3.0), a, b), 5.0);
        assert_eq!(segment_distance(Vec2::new(1.0, 1.0), a, a), 2f32.sqrt());
    }
}
