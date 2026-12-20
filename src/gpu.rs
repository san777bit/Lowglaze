//! Everything that runs on the GPU: surface maps, brush, undo, 3D view.
use crate::{
    camera::Camera,
    mesh::Mesh,
    stroke::Segment,
    tiles::{TileMap, PADDING, TILE},
};
use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use glam::{UVec2, Vec2, Vec3};
use image::RgbaImage;
use std::collections::VecDeque;
use wgpu::util::DeviceExt;
use wgpu::{BufferUsages, TextureFormat as Format, TextureUsages as Usage};

pub const CANVAS_FORMAT: Format = Format::Rgba8Unorm;
const DEPTH_FORMAT: Format = Format::Depth32Float;
const SAMPLES: u32 = 4;
const TILE_BYTES: u64 = (TILE * TILE * 4) as u64;
const TILE_EXTENT: wgpu::Extent3d = wgpu::Extent3d { width: TILE, height: TILE, depth_or_array_layers: 1 };
/// Marks a tile whose mask still belongs to an older stroke.
const FRESH: u32 = 1 << 31;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PaintParams {
    color: [f32; 4],
    hardness: f32,
    segment_count: u32,
    tiles_per_side: u32,
    tile_size: u32,
}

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

#[derive(Clone, Copy, Debug)]
pub struct Brush {
    pub color: [u8; 3],
    pub opacity: f32,
    pub hardness: f32,
}

/// Device, queue and pipelines, shared by every document.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    bake: wgpu::RenderPipeline,
    dilate: wgpu::ComputePipeline,
    paint: wgpu::ComputePipeline,
    view: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

impl Gpu {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let bake = device.create_shader_module(wgpu::include_wgsl!("shaders/bake.wgsl"));
        let paint = device.create_shader_module(wgpu::include_wgsl!("shaders/paint.wgsl"));
        let view = device.create_shader_module(wgpu::include_wgsl!("shaders/view.wgsl"));
        let depth = wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        };
        Self {
            bake: render_pipeline(&device, &bake, &[Format::Rgba32Float, Format::Rgba16Float], None, 1),
            dilate: compute_pipeline(&device, &bake, "dilate"),
            paint: compute_pipeline(&device, &paint, "main"),
            view: render_pipeline(&device, &view, &[CANVAS_FORMAT], Some(depth), SAMPLES),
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
        let entries: Vec<_> = items
            .iter()
            .enumerate()
            .map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() })
            .collect();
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

struct Snapshot {
    tiles: Vec<u32>,
    pixels: wgpu::Buffer,
}

pub struct Canvas {
    pub resolution: u32,
    tiles: TileMap,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    position_map: wgpu::Texture,
    normal_map: wgpu::Texture,
    mask: wgpu::Texture,
    before: wgpu::Texture,
    color: wgpu::Texture,
    /// Tiles reached by the current stroke.
    touched: Vec<bool>,
    undo: VecDeque<Snapshot>,
    redo: Vec<Snapshot>,
    undo_limit: u64,
}

impl Canvas {
    pub fn new(gpu: &Gpu, mesh: &Mesh, resolution: u32, start: Option<&RgbaImage>) -> Self {
        assert!(resolution.is_multiple_of(TILE));
        let data: Vec<Vertex> = (0..mesh.positions.len())
            .map(|i| Vertex {
                position: mesh.positions[i].to_array(),
                normal: mesh.normals[i].to_array(),
                uv: mesh.uvs[i].to_array(),
            })
            .collect();
        let size = UVec2::splat(resolution);
        let usage = Usage::TEXTURE_BINDING | Usage::STORAGE_BINDING | Usage::COPY_SRC | Usage::COPY_DST;
        let tiles = TileMap::build(mesh, resolution);
        let canvas = Self {
            resolution,
            touched: vec![false; tiles.bounds.len()],
            tiles,
            vertices: gpu.upload(cast_slice(&data), BufferUsages::VERTEX),
            indices: gpu.upload(cast_slice(&mesh.indices), BufferUsages::INDEX),
            index_count: mesh.indices.len() as u32,
            position_map: gpu.surface_map("position", size, Format::Rgba32Float),
            normal_map: gpu.surface_map("normal", size, Format::Rgba16Float),
            mask: gpu.texture("mask", size, Format::R32Float, Usage::STORAGE_BINDING, 1),
            before: gpu.texture("before", size, CANVAS_FORMAT, usage, 1),
            color: gpu.texture("color", size, CANVAS_FORMAT, usage, 1),
            undo: VecDeque::new(),
            redo: Vec::new(),
            undo_limit: 512 << 20,
        };
        canvas.bake(gpu);
        let image = match start {
            Some(i) if i.dimensions() == (resolution, resolution) => i.clone(),
            Some(i) => image::imageops::resize(i, resolution, resolution, image::imageops::FilterType::Triangle),
            None => RgbaImage::from_pixel(resolution, resolution, image::Rgba([200, 200, 200, 255])),
        };
        gpu.queue.write_texture(
            canvas.color.as_image_copy(),
            &image,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(resolution * 4), rows_per_image: None },
            canvas.color.size(),
        );
        canvas
    }

    fn bake(&self, gpu: &Gpu) {
        // An even number of passes leaves the result in our own textures.
        const { assert!(PADDING.is_multiple_of(2)) };
        let size = UVec2::splat(self.resolution);
        let spare = (
            gpu.surface_map("spare position", size, Format::Rgba32Float),
            gpu.surface_map("spare normal", size, Format::Rgba16Float),
        );
        let mut from = (view(&self.position_map), view(&self.normal_map));
        let mut to = (view(&spare.0), view(&spare.1));
        let mut enc = gpu.encoder();
        {
            let ops =
                wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bake"),
                color_attachments: &[&from.0, &from.1].map(|view| {
                    Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops })
                }),
                ..Default::default()
            });
            pass.set_pipeline(&gpu.bake);
            self.draw(&mut pass);
        }
        for _ in 0..PADDING {
            let views = [&from.0, &from.1, &to.0, &to.1].map(wgpu::BindingResource::TextureView);
            let group = gpu.bind(gpu.dilate.get_bind_group_layout(0), &views);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&gpu.dilate);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.resolution / 8, self.resolution / 8, 1);
            drop(pass);
            std::mem::swap(&mut from, &mut to);
        }
        gpu.submit(enc);
    }

    fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }

    /// Adds segments to the current stroke. Returns the number of tiles computed.
    pub fn paint(&mut self, gpu: &Gpu, segments: &[Segment], brush: &Brush) -> usize {
        let mut list = Vec::new();
        let mut enc = gpu.encoder();
        for (i, bounds) in self.tiles.bounds.iter().enumerate() {
            let reaches = |s: &Segment| bounds.touches_segment(s.a.into(), s.b.into(), s.radius_a.max(s.radius_b));
            if !segments.iter().any(reaches) {
                continue;
            }
            let tile = i as u32;
            if self.touched[i] {
                list.push(tile);
            } else {
                self.touched[i] = true;
                list.push(tile | FRESH);
                enc.copy_texture_to_texture(self.at(&self.color, tile), self.at(&self.before, tile), TILE_EXTENT);
            }
        }
        if list.is_empty() {
            return 0;
        }
        let [r, g, b] = brush.color.map(|c| c as f32 / 255.0);
        let params = PaintParams {
            color: [r, g, b, brush.opacity],
            hardness: brush.hardness,
            segment_count: segments.len() as u32,
            tiles_per_side: self.tiles.side,
            tile_size: TILE,
        };
        let buffers = [
            gpu.upload(bytes_of(&params), BufferUsages::UNIFORM),
            gpu.upload(cast_slice(segments), BufferUsages::STORAGE),
            gpu.upload(cast_slice(&list), BufferUsages::STORAGE),
        ];
        let views = [&self.position_map, &self.normal_map, &self.before, &self.mask, &self.color].map(view);
        let mut items: Vec<_> = views.iter().map(wgpu::BindingResource::TextureView).collect();
        items.extend(buffers.iter().map(|b| b.as_entire_binding()));
        let group = gpu.bind(gpu.paint.get_bind_group_layout(0), &items);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&gpu.paint);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(TILE / 8, TILE / 8, list.len() as u32);
        }
        gpu.submit(enc);
        list.len()
    }

    /// Closes the stroke and keeps the old pixels for undo. Returns false if nothing was painted.
    pub fn end_stroke(&mut self, gpu: &Gpu) -> bool {
        let tiles: Vec<u32> = (0..self.touched.len() as u32).filter(|&i| self.touched[i as usize]).collect();
        if tiles.is_empty() {
            return false;
        }
        self.touched.fill(false);
        let snapshot = self.snapshot(gpu, &self.before, tiles);
        self.undo.push_back(snapshot);
        self.redo.clear();
        while self.undo.len() > 1 && self.undo.iter().map(|s| s.pixels.size()).sum::<u64>() > self.undo_limit {
            self.undo.pop_front();
        }
        true
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self, gpu: &Gpu) {
        if let Some(s) = self.undo.pop_back() {
            let replaced = self.exchange(gpu, s);
            self.redo.push(replaced);
        }
    }

    pub fn redo(&mut self, gpu: &Gpu) {
        if let Some(s) = self.redo.pop() {
            let replaced = self.exchange(gpu, s);
            self.undo.push_back(replaced);
        }
    }

    /// Puts a snapshot back and returns the pixels it replaced.
    fn exchange(&self, gpu: &Gpu, s: Snapshot) -> Snapshot {
        let current = self.snapshot(gpu, &self.color, s.tiles.clone());
        let mut enc = gpu.encoder();
        for (i, &tile) in s.tiles.iter().enumerate() {
            enc.copy_buffer_to_texture(tile_layout(&s.pixels, i), self.at(&self.color, tile), TILE_EXTENT);
        }
        gpu.submit(enc);
        current
    }

    fn snapshot(&self, gpu: &Gpu, source: &wgpu::Texture, tiles: Vec<u32>) -> Snapshot {
        let pixels = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("undo"),
            size: tiles.len() as u64 * TILE_BYTES,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu.encoder();
        for (i, &tile) in tiles.iter().enumerate() {
            enc.copy_texture_to_buffer(self.at(source, tile), tile_layout(&pixels, i), TILE_EXTENT);
        }
        gpu.submit(enc);
        Snapshot { tiles, pixels }
    }

    fn at<'a>(&self, texture: &'a wgpu::Texture, tile: u32) -> wgpu::TexelCopyTextureInfo<'a> {
        let side = self.tiles.side;
        wgpu::TexelCopyTextureInfo {
            origin: wgpu::Origin3d { x: tile % side * TILE, y: tile / side * TILE, z: 0 },
            ..texture.as_image_copy()
        }
    }

    pub fn texture_view(&self) -> wgpu::TextureView {
        view(&self.color)
    }

    pub fn read_image(&self, gpu: &Gpu) -> anyhow::Result<RgbaImage> {
        gpu.read(&self.color, UVec2::ZERO, UVec2::splat(self.resolution))
    }

    pub fn pick(&self, gpu: &Gpu, uv: Vec2) -> Option<[u8; 3]> {
        if !(0.0..=1.0).contains(&uv.x) || !(0.0..=1.0).contains(&uv.y) {
            return None;
        }
        let texel = (uv * self.resolution as f32).as_uvec2().min(UVec2::splat(self.resolution - 1));
        let [r, g, b, _] = gpu.read(&self.color, texel, UVec2::ONE).ok()?.get_pixel(0, 0).0;
        Some([r, g, b])
    }
}

fn tile_layout(buffer: &wgpu::Buffer, index: usize) -> wgpu::TexelCopyBufferInfo<'_> {
    wgpu::TexelCopyBufferInfo {
        buffer,
        layout: wgpu::TexelCopyBufferLayout {
            offset: index as u64 * TILE_BYTES,
            bytes_per_row: Some(TILE * 4),
            rows_per_image: Some(TILE),
        },
    }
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
                wgpu::BindingResource::TextureView(&view(&canvas.color)),
                wgpu::BindingResource::Sampler(&gpu.sampler),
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
