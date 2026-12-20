//! Lines of any width over the 3D and the 2D view: wireframe and selection outlines.
use super::{Gpu, CANVAS_FORMAT, DEPTH_FORMAT, SAMPLES};
use crate::mesh::Mesh;
use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use glam::Vec3;
use wgpu::BufferUsages;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct LineParams {
    pub view_proj: [f32; 16],
    pub eye: [f32; 3],
    pub bias: f32,
    pub origin: [f32; 2],
    pub zoom: f32,
    pub width: f32,
    pub size: [f32; 2],
    pub pad: [f32; 2],
    pub color: [f32; 4],
}

/// Segments ready to draw: model space for the 3D view, UV for the 2D view.
pub struct Lines {
    buffer: Option<wgpu::Buffer>,
    count: u32,
}

impl Lines {
    pub fn new(gpu: &Gpu, ends: &[[Vec3; 2]]) -> Self {
        let data: Vec<[f32; 6]> = ends.iter().map(|[a, b]| [a.x, a.y, a.z, b.x, b.y, b.z]).collect();
        let buffer = (!data.is_empty()).then(|| gpu.upload(cast_slice(&data), BufferUsages::VERTEX));
        Self { buffer, count: data.len() as u32 }
    }

    /// Edges between mesh vertices, given as pairs of vertex indices, on the surface.
    pub fn surface(gpu: &Gpu, mesh: &Mesh, edges: &[[u32; 2]]) -> Self {
        let ends: Vec<_> = edges.iter().map(|e| e.map(|v| mesh.positions[v as usize])).collect();
        Self::new(gpu, &ends)
    }

    /// The same in UV space.
    pub fn uv(gpu: &Gpu, mesh: &Mesh, edges: &[[u32; 2]]) -> Self {
        let ends: Vec<_> = edges.iter().map(|e| e.map(|v| mesh.uvs[v as usize].extend(0.0))).collect();
        Self::new(gpu, &ends)
    }

    pub fn len(&self) -> usize {
        self.count as usize
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// One set of lines and how it looks.
#[derive(Clone, Copy)]
pub struct LineDraw<'a> {
    pub lines: &'a Lines,
    /// Straight alpha.
    pub color: [f32; 4],
    /// Pixels.
    pub width: f32,
}

/// Bind groups for the draws, made before the render pass.
pub(super) fn prepare(
    gpu: &Gpu,
    pipeline: &wgpu::RenderPipeline,
    draws: &[LineDraw],
    base: LineParams,
) -> Vec<wgpu::BindGroup> {
    draws
        .iter()
        .map(|d| {
            let params = LineParams { color: d.color, width: d.width, ..base };
            let buffer = gpu.upload(bytes_of(&params), BufferUsages::UNIFORM);
            gpu.bind(pipeline.get_bind_group_layout(0), &[buffer.as_entire_binding()])
        })
        .collect()
}

pub(super) fn draw(
    pass: &mut wgpu::RenderPass,
    pipeline: &wgpu::RenderPipeline,
    draws: &[LineDraw],
    groups: &[wgpu::BindGroup],
) {
    pass.set_pipeline(pipeline);
    for (d, group) in draws.iter().zip(groups) {
        let Some(buffer) = &d.lines.buffer else { continue };
        pass.set_bind_group(0, group, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.draw(0..6, 0..d.lines.count);
    }
}

const ATTRIBUTES: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

/// Pipelines for the 3D view (multisampled, depth tested) and the 2D view.
pub(super) fn pipelines(device: &wgpu::Device) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let module = device.create_shader_module(wgpu::include_wgsl!("../shaders/lines.wgsl"));
    let layout = wgpu::VertexBufferLayout {
        array_stride: 24,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRIBUTES,
    };
    let pipeline = |vs: &str, depth: Option<wgpu::DepthStencilState>, samples: u32| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(vs),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(vs),
                compilation_options: Default::default(),
                buffers: &[Some(layout.clone())],
            },
            primitive: Default::default(),
            depth_stencil: depth,
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: CANVAS_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let depth = wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: Default::default(),
        bias: Default::default(),
    };
    (pipeline("vs_3d", Some(depth), SAMPLES), pipeline("vs_2d", None, 1))
}
