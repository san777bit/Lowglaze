//! Orbit camera, Y up.
use glam::{Mat4, Quat, Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { target: Vec3::ZERO, yaw: 0.6, pitch: 0.4, distance: 4.0, fov_y: 40f32.to_radians() }
    }
}

impl Camera {
    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.pitch)
    }

    pub fn eye(&self) -> Vec3 {
        self.target + self.rotation() * Vec3::Z * self.distance
    }

    pub fn view_proj(&self, size: Vec2) -> Mat4 {
        let near = self.distance * 0.01;
        let proj =
            glam::camera::rh::proj::directx::perspective(self.fov_y, size.x / size.y, near, self.distance * 100.0);
        proj * Mat4::from_rotation_translation(self.rotation(), self.eye()).inverse()
    }

    /// Normalized direction through a point in the view, origin at its top left.
    pub fn ray(&self, pos: Vec2, size: Vec2) -> Vec3 {
        let half = (self.fov_y * 0.5).tan();
        let ndc = Vec2::new(pos.x / size.y * 2.0 - size.x / size.y, 1.0 - pos.y / size.y * 2.0);
        (self.rotation() * Vec3::new(ndc.x * half, ndc.y * half, -1.0)).normalize()
    }

    /// World units covered by one view pixel at the depth of `point`.
    pub fn pixel_size_at(&self, point: Vec3, view_height: f32) -> f32 {
        let depth = (point - self.eye()).dot(self.rotation() * Vec3::NEG_Z).max(1e-6);
        2.0 * depth * (self.fov_y * 0.5).tan() / view_height
    }

    pub fn orbit(&mut self, delta: Vec2) {
        self.yaw -= delta.x * 0.008;
        self.pitch = (self.pitch + delta.y * 0.008).clamp(-1.55, 1.55);
    }

    pub fn pan(&mut self, delta: Vec2, view_height: f32) {
        let k = self.pixel_size_at(self.target, view_height);
        self.target += self.rotation() * Vec3::new(-delta.x * k, delta.y * k, 0.0);
    }

    pub fn zoom(&mut self, steps: f32, scene_radius: f32) {
        let r = scene_radius.max(1e-6);
        self.distance = (self.distance * 0.88f32.powf(steps)).clamp(r * 0.02, r * 50.0);
    }

    pub fn frame(&mut self, center: Vec3, radius: f32) {
        self.target = center;
        self.distance = radius.max(1e-6) / (self.fov_y * 0.5).sin() * 1.15;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_matches_projection() {
        let cam = Camera { yaw: 1.1, pitch: -0.5, target: Vec3::new(1.0, 2.0, 3.0), ..Default::default() };
        let size = Vec2::new(1280.0, 720.0);
        for pos in [Vec2::new(0.0, 0.0), Vec2::new(640.0, 360.0), Vec2::new(1000.0, 100.0)] {
            let p = cam.eye() + cam.ray(pos, size) * 5.0;
            let ndc = cam.view_proj(size).project_point3(p);
            let back = Vec2::new((ndc.x + 1.0) * 0.5 * size.x, (1.0 - ndc.y) * 0.5 * size.y);
            assert!((back - pos).length() < 0.05, "{back} {pos}");
        }
    }
}
