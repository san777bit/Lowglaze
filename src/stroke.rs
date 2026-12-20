//! Turns cursor movement into brush capsules on the surface.
use crate::{camera::Camera, mesh::Mesh};
use glam::{Vec2, Vec3};

/// Matches `Segment` in paint.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Segment {
    pub a: [f32; 3],
    pub radius_a: f32,
    pub b: [f32; 3],
    pub radius_b: f32,
    pub normal: [f32; 3],
    pub _pad: f32,
}

#[derive(Clone, Copy)]
struct Contact {
    point: Vec3,
    normal: Vec3,
    radius: f32,
}

#[derive(Default)]
pub struct Stroke {
    cursor: Option<Vec2>,
    contact: Option<Contact>,
}

const MAX_STEPS: f32 = 128.0;

impl Stroke {
    /// Advances to `pos` (view pixels). `radius_px` already includes pen pressure.
    pub fn move_to(&mut self, mesh: &Mesh, cam: &Camera, pos: Vec2, size: Vec2, radius_px: f32) -> Vec<Segment> {
        let from = self.cursor.unwrap_or(pos);
        let step = (radius_px * 0.25).max(1.0);
        let steps = ((pos - from).length() / step).ceil().clamp(1.0, MAX_STEPS) as u32;
        let first = self.cursor.is_none();
        self.cursor = Some(pos);
        if !first && pos == from {
            return Vec::new();
        }
        let mut out = Vec::new();
        for i in 1..=steps {
            let p = from.lerp(pos, i as f32 / steps as f32);
            let next = mesh.raycast(cam.eye(), cam.ray(p, size)).map(|h| {
                let point = mesh.hit_position(&h);
                Contact { point, normal: mesh.hit_normal(&h), radius: radius_px * cam.pixel_size_at(point, size.y) }
            });
            if let Some(c) = next {
                // Join samples on one surface, start a new dab after a jump in depth.
                let start = self.contact.filter(|l| l.point.distance(c.point) < c.radius * 1.5).unwrap_or(c);
                out.push(Segment {
                    a: start.point.to_array(),
                    radius_a: start.radius,
                    b: c.point.to_array(),
                    radius_b: c.radius,
                    normal: c.normal.to_array(),
                    _pad: 0.0,
                });
            }
            self.contact = next;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::uv_sphere;

    #[test]
    fn fast_move_stays_connected() {
        let mesh = Mesh::from(uv_sphere(1.0, 64, 32));
        let cam = Camera::default();
        let size = Vec2::new(800.0, 600.0);
        let mut s = Stroke::default();
        let mut all = s.move_to(&mesh, &cam, Vec2::new(330.0, 300.0), size, 20.0);
        all.extend(s.move_to(&mesh, &cam, Vec2::new(470.0, 300.0), size, 20.0));
        assert!(all.len() > 10);
        for w in all.windows(2) {
            assert_eq!(w[0].b, w[1].a);
        }
    }

    #[test]
    fn misses_draw_nothing() {
        let mesh = Mesh::from(uv_sphere(1.0, 16, 8));
        let hits = Stroke::default().move_to(&mesh, &Camera::default(), Vec2::ONE, Vec2::new(800.0, 600.0), 20.0);
        assert!(hits.is_empty());
    }
}
