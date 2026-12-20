use super::{
    lines::{self, LineDraw, LineParams},
    view, Canvas, Gpu, CANVAS_FORMAT,
};
use crate::{mesh::Mesh, uv};
use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use glam::{UVec2, Vec2};
use image::RgbaImage;
use wgpu::{BufferUsages, TextureUsages as Usage};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlatParams {
    origin: [f32; 2],
    zoom: f32,
    nearest: u32,
    size: [f32; 2],
    resolution: f32,
    pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WireVertex {
    uv: [f32; 2],
    border: f32,
}

/// UV edges of a mesh, ready to draw.
pub struct Wire {
    buffer: wgpu::Buffer,
    count: u32,
}

impl Wire {
    /// None for a mesh without edges.
    pub fn new(gpu: &Gpu, mesh: &Mesh) -> Option<Self> {
        let edges = uv::edges(mesh);
        let data: Vec<WireVertex> = edges
            .iter()
            .flat_map(|e| [e.a, e.b].map(|p| WireVertex { uv: p.to_array(), border: e.border as u32 as f32 }))
            .collect();
        (!data.is_empty())
            .then(|| Self { buffer: gpu.upload(cast_slice(&data), BufferUsages::VERTEX), count: data.len() as u32 })
    }
}

/// Offscreen target for the 2D view, shown as an image by the UI.
pub struct FlatView {
    size: UVec2,
    target: wgpu::Texture,
}

impl FlatView {
    pub fn new(gpu: &Gpu, size: UVec2) -> Self {
        let size = size.max(UVec2::ONE);
        let usage = Usage::RENDER_ATTACHMENT | Usage::TEXTURE_BINDING | Usage::COPY_SRC;
        Self { size, target: gpu.texture("2d view", size, CANVAS_FORMAT, usage, 1) }
    }

    pub fn size(&self) -> UVec2 {
        self.size
    }

    pub fn texture_view(&self) -> wgpu::TextureView {
        view(&self.target)
    }

    pub fn read_image(&self, gpu: &Gpu) -> anyhow::Result<RgbaImage> {
        gpu.read(&self.target, UVec2::ZERO, self.size)
    }

    /// `origin` is where UV (0, 0) lands and `zoom` the pixels per UV unit, both in view pixels.
    /// `overlay` lines are in UV space and go over the wire.
    pub fn render(
        &self,
        gpu: &Gpu,
        canvas: &Canvas,
        wire: Option<&Wire>,
        origin: Vec2,
        zoom: f32,
        overlay: &[LineDraw],
    ) {
        let line_params = LineParams {
            view_proj: [0.0; 16],
            eye: [0.0; 3],
            bias: 0.0,
            origin: origin.to_array(),
            zoom,
            width: 1.0,
            size: self.size.as_vec2().to_array(),
            pad: [0.0; 2],
            color: [0.0; 4],
        };
        let line_groups = lines::prepare(gpu, &gpu.lines_2d, overlay, line_params);
        let params = FlatParams {
            origin: origin.to_array(),
            zoom,
            nearest: (zoom >= canvas.resolution as f32) as u32,
            size: self.size.as_vec2().to_array(),
            resolution: canvas.resolution as f32,
            pad: 0.0,
        };
        let params = gpu.upload(bytes_of(&params), BufferUsages::UNIFORM);
        let image = gpu.bind(
            gpu.flat_image.get_bind_group_layout(0),
            &[
                params.as_entire_binding(),
                wgpu::BindingResource::TextureView(&canvas.texture_view()),
                wgpu::BindingResource::Sampler(&gpu.sampler),
            ],
        );
        let lines = gpu.bind(gpu.flat_wire.get_bind_group_layout(0), &[params.as_entire_binding()]);
        let target = self.texture_view();
        let mut enc = gpu.encoder();
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("2d view"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&gpu.flat_image);
            pass.set_bind_group(0, &image, &[]);
            pass.draw(0..3, 0..1);
            if let Some(w) = wire {
                pass.set_pipeline(&gpu.flat_wire);
                pass.set_bind_group(0, &lines, &[]);
                pass.set_vertex_buffer(0, w.buffer.slice(..));
                pass.draw(0..w.count, 0..1);
            }
            lines::draw(&mut pass, &gpu.lines_2d, overlay, &line_groups);
        }
        gpu.submit(enc);
    }
}

const WIRE_ATTRIBUTES: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32];

/// Pipelines for the image and the wire.
pub(super) fn pipelines(device: &wgpu::Device) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let module = device.create_shader_module(wgpu::include_wgsl!("../shaders/flat.wgsl"));
    let wire_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<WireVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &WIRE_ATTRIBUTES,
    };
    let pipeline = |vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout>], lines: bool| {
        let blend = lines.then_some(wgpu::BlendState::ALPHA_BLENDING);
        let topology = if lines { wgpu::PrimitiveTopology::LineList } else { wgpu::PrimitiveTopology::TriangleList };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(vs),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(vs),
                compilation_options: Default::default(),
                buffers,
            },
            primitive: wgpu::PrimitiveState { topology, ..Default::default() },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fs),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: CANVAS_FORMAT,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    (pipeline("vs_image", "fs_image", &[], false), pipeline("vs_wire", "fs_wire", &[Some(wire_layout)], true))
}
