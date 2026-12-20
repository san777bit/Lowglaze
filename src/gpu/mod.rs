//! Everything that runs on the GPU: surface maps, brush, undo, 3D and 2D views.
mod canvas;
mod flat_view;
mod lines;
mod viewport;

pub use canvas::{Canvas, Layer, Paint, PaintMode, Target, Tip};
pub use flat_view::{FlatView, Wire};
pub use lines::{LineDraw, Lines};
pub use viewport::Viewport;

use bytemuck::{Pod, Zeroable};
use glam::UVec2;
use image::RgbaImage;
use wgpu::util::DeviceExt;
use wgpu::{BufferUsages, TextureFormat as Format, TextureUsages as Usage};

pub const CANVAS_FORMAT: Format = Format::Rgba8Unorm;
const DEPTH_FORMAT: Format = Format::Depth32Float;
const SAMPLES: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];

/// Device, queue and pipelines, shared by every document.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    bake: wgpu::RenderPipeline,
    dilate: wgpu::ComputePipeline,
    brush: wgpu::ComputePipeline,
    brush_flat: wgpu::ComputePipeline,
    fill: wgpu::ComputePipeline,
    clear: wgpu::ComputePipeline,
    add_layer: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    view: wgpu::RenderPipeline,
    flat_image: wgpu::RenderPipeline,
    flat_wire: wgpu::RenderPipeline,
    lines_3d: wgpu::RenderPipeline,
    lines_2d: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl Gpu {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let bake = device.create_shader_module(wgpu::include_wgsl!("../shaders/bake.wgsl"));
        let paint = device.create_shader_module(wgpu::include_wgsl!("../shaders/paint.wgsl"));
        let composite = device.create_shader_module(wgpu::include_wgsl!("../shaders/composite.wgsl"));
        let view = device.create_shader_module(wgpu::include_wgsl!("../shaders/view.wgsl"));
        let depth = wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let (flat_image, flat_wire) = flat_view::pipelines(&device);
        let (lines_3d, lines_2d) = lines::pipelines(&device);
        Self {
            bake: render_pipeline(&device, &bake, &[Format::Rgba32Float, Format::Rgba16Float], None, 1),
            dilate: compute_pipeline(&device, &bake, "dilate"),
            brush: compute_pipeline(&device, &paint, "brush"),
            brush_flat: compute_pipeline(&device, &paint, "brush_flat"),
            fill: compute_pipeline(&device, &paint, "fill"),
            clear: compute_pipeline(&device, &composite, "clear"),
            add_layer: compute_pipeline(&device, &composite, "add_layer"),
            resolve: compute_pipeline(&device, &composite, "resolve"),
            view: render_pipeline(&device, &view, &[CANVAS_FORMAT], Some(depth), SAMPLES),
            flat_image,
            flat_wire,
            lines_3d,
            lines_2d,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            device,
            queue,
        }
    }

    fn texture(&self, label: &str, size: UVec2, format: Format, usage: Usage, samples: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn surface_map(&self, label: &str, size: UVec2, format: Format) -> wgpu::Texture {
        let usage = Usage::TEXTURE_BINDING | Usage::STORAGE_BINDING | Usage::RENDER_ATTACHMENT;
        self.texture(label, size, format, usage, 1)
    }

    fn upload(&self, data: &[u8], usage: BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: data, usage })
    }

    fn bind(&self, layout: wgpu::BindGroupLayout, items: &[wgpu::BindingResource]) -> wgpu::BindGroup {
        let items: Vec<_> = items.iter().cloned().enumerate().map(|(i, r)| (i as u32, r)).collect();
        self.bind_at(layout, &items)
    }

    /// For pipelines that use only some bindings of a shader.
    fn bind_at(&self, layout: wgpu::BindGroupLayout, items: &[(u32, wgpu::BindingResource)]) -> wgpu::BindGroup {
        let entries: Vec<_> =
            items.iter().map(|(i, r)| wgpu::BindGroupEntry { binding: *i, resource: r.clone() }).collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries })
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }

    fn submit(&self, enc: wgpu::CommandEncoder) {
        self.queue.submit([enc.finish()]);
    }

    /// Copies part of a texture back to the CPU. Blocks until the GPU is done.
    fn read(&self, texture: &wgpu::Texture, origin: UVec2, size: UVec2) -> anyhow::Result<RgbaImage> {
        let row = (size.x * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (row * size.y) as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.encoder();
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d { x: origin.x, y: origin.y, z: 0 },
                ..texture.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
        );
        self.submit(enc);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| drop(tx.send(r)));
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        let mapped = buffer.get_mapped_range(..)?;
        let mut pixels = Vec::with_capacity((size.x * size.y * 4) as usize);
        mapped.chunks_exact(row as usize).for_each(|r| pixels.extend_from_slice(&r[..size.x as usize * 4]));
        Ok(RgbaImage::from_raw(size.x, size.y, pixels).expect("buffer size matches"))
    }
}

fn compute_pipeline(device: &wgpu::Device, module: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn render_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    formats: &[Format],
    depth_stencil: Option<wgpu::DepthStencilState>,
    samples: u32,
) -> wgpu::RenderPipeline {
    let targets: Vec<_> = formats.iter().map(|&f| Some(f.into())).collect();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &VERTEX_ATTRIBUTES,
            })],
        },
        primitive: Default::default(),
        depth_stencil,
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&Default::default())
}
