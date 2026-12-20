use super::{view, Canvas, Gpu, CANVAS_FORMAT, DEPTH_FORMAT, SAMPLES};
use crate::camera::Camera;
use bytemuck::{bytes_of, Pod, Zeroable};
use glam::{UVec2, Vec3};
use image::RgbaImage;
use wgpu::{BufferUsages, TextureUsages as Usage};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewParams {
    view_proj: [f32; 16],
    eye: [f32; 3],
    lit: f32,
    right: [f32; 3],
    pad0: f32,
    up: [f32; 3],
    pad1: f32,
}

/// Offscreen target for the 3D view, shown as an image by the UI.
pub struct Viewport {
    size: UVec2,
    msaa: wgpu::TextureView,
    depth: wgpu::TextureView,
    resolved: wgpu::Texture,
}

impl Viewport {
    pub fn new(gpu: &Gpu, size: UVec2) -> Self {
        let size = size.max(UVec2::ONE);
        let shown = Usage::RENDER_ATTACHMENT | Usage::TEXTURE_BINDING | Usage::COPY_SRC;
        Self {
            size,
            msaa: view(&gpu.texture("msaa", size, CANVAS_FORMAT, Usage::RENDER_ATTACHMENT, SAMPLES)),
            depth: view(&gpu.texture("depth", size, DEPTH_FORMAT, Usage::RENDER_ATTACHMENT, SAMPLES)),
            resolved: gpu.texture("view", size, CANVAS_FORMAT, shown, 1),
        }
    }

    pub fn size(&self) -> UVec2 {
        self.size
    }

    pub fn texture_view(&self) -> wgpu::TextureView {
        view(&self.resolved)
    }

    pub fn read_image(&self, gpu: &Gpu) -> anyhow::Result<RgbaImage> {
        gpu.read(&self.resolved, UVec2::ZERO, self.size)
    }

    pub fn render(&self, gpu: &Gpu, canvas: &Canvas, camera: &Camera, lit: bool) {
        let params = ViewParams {
            view_proj: camera.view_proj(self.size.as_vec2()).to_cols_array(),
            eye: camera.eye().to_array(),
            lit: lit as u32 as f32,
            right: (camera.rotation() * Vec3::X).to_array(),
            pad0: 0.0,
            up: (camera.rotation() * Vec3::Y).to_array(),
            pad1: 0.0,
        };
        let params = gpu.upload(bytes_of(&params), BufferUsages::UNIFORM);
        let group = gpu.bind(
            gpu.view.get_bind_group_layout(0),
            &[
                params.as_entire_binding(),
                wgpu::BindingResource::TextureView(&canvas.texture_view()),
                wgpu::BindingResource::Sampler(&gpu.sampler),
                wgpu::BindingResource::TextureView(&canvas.selection_view()),
            ],
        );
        let resolved = self.texture_view();
        let mut enc = gpu.encoder();
        {
            let background = wgpu::Color { r: 0.13, g: 0.14, b: 0.16, a: 1.0 };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("view"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa,
                    depth_slice: None,
                    resolve_target: Some(&resolved),
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(background), store: wgpu::StoreOp::Discard },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&gpu.view);
            pass.set_bind_group(0, &group, &[]);
            canvas.draw(&mut pass);
        }
        gpu.submit(enc);
    }
}
