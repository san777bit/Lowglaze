use super::{view, Gpu, Vertex, CANVAS_FORMAT};
use crate::{
    layers::{LayerImage, LayerInfo},
    mesh::Mesh,
    selection::Selection,
    stroke::Segment,
    tiles::{tiles_of, TileMap, PADDING, TILE},
};
use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use glam::{UVec2, Vec2};
use image::{Rgba, RgbaImage};
use std::collections::VecDeque;
use wgpu::{BindingResource::TextureView as Tex, BufferUsages, TextureFormat as Format, TextureUsages as Usage};

const TILE_BYTES: u64 = (TILE * TILE * 4) as u64;
const TILE_EXTENT: wgpu::Extent3d = wgpu::Extent3d { width: TILE, height: TILE, depth_or_array_layers: 1 };
/// Marks a tile whose coverage still belongs to an older stroke.
const FRESH: u32 = 1 << 31;
const UNDO_BYTES: u64 = 512 << 20;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PaintParams {
    color: [f32; 4],
    hardness: f32,
    segment_count: u32,
    tiles_per_side: u32,
    tile_size: u32,
    mode: u32,
    limit: u32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeParams {
    tiles_per_side: u32,
    tile_size: u32,
    blend: u32,
    opacity: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaintMode {
    Paint,
    Erase,
}

#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub color: [u8; 3],
    pub opacity: f32,
    pub hardness: f32,
    pub mode: PaintMode,
}

/// What the brush changes in the active layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Color,
    /// Painting reveals the layer, erasing hides it.
    Mask,
}

/// Cloning shares the textures, which keeps undo of layer operations cheap.
#[derive(Clone)]
pub struct Layer {
    pub id: u64,
    pub info: LayerInfo,
    color: wgpu::Texture,
    mask: Option<wgpu::Texture>,
}

impl Layer {
    pub fn has_mask(&self) -> bool {
        self.mask.is_some()
    }
}

#[derive(Clone)]
struct Stack {
    layers: Vec<Layer>,
    active: usize,
    target: Target,
}

impl Stack {
    fn insert_above(&mut self, layer: Layer) {
        self.active += 1;
        self.layers.insert(self.active, layer);
        self.target = Target::Color;
    }
}

enum Step {
    Pixels { texture: wgpu::Texture, tiles: Vec<u32>, pixels: wgpu::Buffer },
    Stack(Stack),
}

impl Step {
    fn bytes(&self) -> u64 {
        match self {
            Self::Pixels { pixels, .. } => pixels.size(),
            // The step may be the only owner of a deleted layer.
            Self::Stack(s) => s.layers.first().map_or(0, |l| l.color.width() as u64 * l.color.height() as u64 * 4),
        }
    }
}

/// What a paint operation covers.
#[derive(Clone, Copy)]
enum Shape<'a> {
    /// Capsules on the surface, in model space.
    Surface(&'a [Segment]),
    /// Capsules in texel space.
    Flat(&'a [Segment]),
    /// One bit per triangle.
    Triangles(&'a [u32]),
}

/// GPU side of a tile list.
struct TileList {
    buffer: wgpu::Buffer,
    count: u32,
}

pub struct Canvas {
    pub resolution: u32,
    stack: Stack,
    next_id: u64,
    tiles: TileMap,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    position_map: wgpu::Texture,
    normal_map: wgpu::Texture,
    coverage: wgpu::Texture,
    before: wgpu::Texture,
    work: wgpu::Texture,
    no_mask: wgpu::Texture,
    /// All layers together.
    result: wgpu::Texture,
    /// One bit per selected triangle, at least one word.
    selection: wgpu::Buffer,
    limited: bool,
    /// 1 on texels the selection lets through, for the views.
    selection_map: wgpu::Texture,
    /// Tiles reached by the current stroke.
    touched: Vec<bool>,
    undo: VecDeque<Step>,
    redo: Vec<Step>,
}

impl Canvas {
    /// Starts with one opaque layer: the given image or plain gray.
    pub fn new(gpu: &Gpu, mesh: &Mesh, resolution: u32, base: Option<&RgbaImage>) -> Self {
        let color = base.cloned().unwrap_or_else(|| RgbaImage::from_pixel(1, 1, Rgba([200, 200, 200, 255])));
        let layer = LayerImage { info: LayerInfo::new("Base"), color, mask: None };
        Self::from_layers(gpu, mesh, resolution, &[layer], 0)
    }

    /// Images of another size are resampled.
    pub fn from_layers(gpu: &Gpu, mesh: &Mesh, resolution: u32, images: &[LayerImage], active: usize) -> Self {
        assert!(resolution.is_multiple_of(TILE) && !images.is_empty());
        let data: Vec<Vertex> = (0..mesh.positions.len())
            .map(|i| Vertex {
                position: mesh.positions[i].to_array(),
                normal: mesh.normals[i].to_array(),
                uv: mesh.uvs[i].to_array(),
            })
            .collect();
        let size = UVec2::splat(resolution);
        let layers = images
            .iter()
            .enumerate()
            .map(|(i, l)| Layer {
                id: i as u64,
                info: l.info.clone(),
                color: upload_image(gpu, &l.color, resolution),
                mask: l.mask.as_ref().map(|m| upload_image(gpu, m, resolution)),
            })
            .collect();
        let tiles = TileMap::build(mesh, resolution);
        let canvas = Self {
            resolution,
            stack: Stack { layers, active: active.min(images.len() - 1), target: Target::Color },
            next_id: images.len() as u64,
            touched: vec![false; tiles.bounds.len()],
            tiles,
            vertices: gpu.upload(cast_slice(&data), BufferUsages::VERTEX),
            indices: gpu.upload(cast_slice(&mesh.indices), BufferUsages::INDEX),
            index_count: mesh.indices.len() as u32,
            position_map: gpu.surface_map("position", size, Format::Rgba32Float),
            normal_map: gpu.surface_map("normal", size, Format::Rgba16Float),
            coverage: gpu.texture("coverage", size, Format::R32Float, Usage::STORAGE_BINDING, 1),
            before: layer_texture(gpu, "before", resolution),
            work: gpu.texture("work", size, Format::R32Uint, Usage::STORAGE_BINDING, 1),
            no_mask: gpu.texture("no mask", UVec2::ONE, CANVAS_FORMAT, Usage::TEXTURE_BINDING, 1),
            result: layer_texture(gpu, "result", resolution),
            selection: gpu.upload(&[0; 4], BufferUsages::STORAGE),
            limited: false,
            selection_map: layer_texture(gpu, "selection", resolution),
            undo: VecDeque::new(),
            redo: Vec::new(),
        };
        let corners: Vec<Vertex> = mesh.indices.iter().map(|&i| data[i as usize]).collect();
        canvas.bake(gpu, &corners);
        canvas.refresh(gpu);
        canvas
    }

    fn bake(&self, gpu: &Gpu, corners: &[Vertex]) {
        // An even number of passes leaves the result in our own textures.
        const { assert!(PADDING.is_multiple_of(2)) };
        let size = UVec2::splat(self.resolution);
        let spare = (
            gpu.surface_map("spare position", size, Format::Rgba32Float),
            gpu.surface_map("spare normal", size, Format::Rgba16Float),
        );
        let mut from = (view(&self.position_map), view(&self.normal_map));
        let mut to = (view(&spare.0), view(&spare.1));
        let vertices = gpu.upload(cast_slice(corners), BufferUsages::VERTEX);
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
            pass.set_vertex_buffer(0, vertices.slice(..));
            pass.draw(0..corners.len() as u32, 0..1);
        }
        for _ in 0..PADDING {
            let views = [&from.0, &from.1, &to.0, &to.1].map(Tex);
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

    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }

    // ---- Painting ----

    /// The texture the brush writes to.
    fn target_texture(&self) -> &wgpu::Texture {
        let layer = &self.stack.layers[self.stack.active];
        match (self.stack.target, &layer.mask) {
            (Target::Mask, Some(mask)) => mask,
            _ => &layer.color,
        }
    }

    /// Adds segments to the current stroke. Returns the number of tiles computed.
    pub fn paint(&mut self, gpu: &Gpu, segments: &[Segment], paint: &Paint) -> usize {
        let reached = |i: &u32| {
            let b = &self.tiles.bounds[*i as usize];
            segments.iter().any(|s| b.touches_segment(s.a.into(), s.b.into(), s.radius_a.max(s.radius_b)))
        };
        let list: Vec<u32> = (0..self.tiles.bounds.len() as u32).filter(reached).collect();
        if !list.is_empty() {
            self.apply(gpu, &list, paint, Shape::Surface(segments));
        }
        list.len()
    }

    /// Like `paint`, but the segments are in texel space and ignore the surface.
    pub fn paint_flat(&mut self, gpu: &Gpu, segments: &[Segment], paint: &Paint) -> usize {
        let side = self.tiles.side;
        let mut used = vec![false; (side * side) as usize];
        for s in segments {
            let r = Vec2::splat(s.radius_a.max(s.radius_b));
            let (a, b) = (Vec2::new(s.a[0], s.a[1]), Vec2::new(s.b[0], s.b[1]));
            let (lo, hi) = ((a.min(b) - r) / TILE as f32, (a.max(b) + r) / TILE as f32);
            if !lo.is_finite() || !hi.is_finite() || hi.min_element() < 0.0 || lo.max_element() >= side as f32 {
                continue;
            }
            for y in (lo.y.max(0.0) as u32)..=(hi.y as u32).min(side - 1) {
                for x in (lo.x.max(0.0) as u32)..=(hi.x as u32).min(side - 1) {
                    used[(y * side + x) as usize] = true;
                }
            }
        }
        let list: Vec<u32> = (0..side * side).filter(|&i| used[i as usize]).collect();
        if !list.is_empty() {
            self.apply(gpu, &list, paint, Shape::Flat(segments));
        }
        list.len()
    }

    /// Covers whole triangles. A stroke of its own.
    pub fn fill(&mut self, gpu: &Gpu, mesh: &Mesh, triangles: &[u32], paint: &Paint) -> bool {
        let list = tiles_of(mesh, triangles, self.resolution);
        if list.is_empty() {
            return false;
        }
        let mut bits = vec![0u32; (mesh.indices.len() / 3).div_ceil(32)];
        triangles.iter().for_each(|&t| bits[t as usize / 32] |= 1 << (t % 32));
        self.end_stroke(gpu);
        self.apply(gpu, &list, paint, Shape::Triangles(&bits));
        self.end_stroke(gpu)
    }

    fn apply(&mut self, gpu: &Gpu, tiles: &[u32], paint: &Paint, shape: Shape) {
        let target = self.target_texture().clone();
        let mut enc = gpu.encoder();
        let mut list = tiles.to_vec();
        for tile in &mut list {
            if !std::mem::replace(&mut self.touched[*tile as usize], true) {
                enc.copy_texture_to_texture(self.at(&target, *tile), self.at(&self.before, *tile), TILE_EXTENT);
                *tile |= FRESH;
            }
        }
        let on_mask = self.stack.target == Target::Mask && self.stack.layers[self.stack.active].has_mask();
        let (mode, [r, g, b]) = match (on_mask, paint.mode) {
            (false, PaintMode::Paint) => (0, paint.color.map(|c| c as f32 / 255.0)),
            (false, PaintMode::Erase) => (1, [0.0; 3]),
            (true, PaintMode::Paint) => (2, [1.0; 3]),
            (true, PaintMode::Erase) => (2, [0.0; 3]),
        };
        let (pipeline, data, segment_count) = match shape {
            Shape::Surface(s) => (&gpu.brush, cast_slice(s), s.len()),
            Shape::Flat(s) => (&gpu.brush_flat, cast_slice(s), s.len()),
            Shape::Triangles(bits) => (&gpu.fill, cast_slice(bits), 0),
        };
        let params = PaintParams {
            color: [r, g, b, paint.opacity],
            hardness: paint.hardness,
            segment_count: segment_count as u32,
            tiles_per_side: self.tiles.side,
            tile_size: TILE,
            mode,
            limit: self.limited as u32,
            pad: [0; 2],
        };
        let params = gpu.upload(bytes_of(&params), BufferUsages::UNIFORM);
        let tile_buffer = gpu.upload(cast_slice(&list), BufferUsages::STORAGE);
        let shapes = gpu.upload(data, BufferUsages::STORAGE);
        let views = [&self.position_map, &self.normal_map, &self.before, &self.coverage, &target].map(view);
        // Each entry point uses only some of the bindings.
        let mut items = vec![(2, Tex(&views[2])), (4, Tex(&views[4])), (5, params.as_entire_binding())];
        items.push((7, tile_buffer.as_entire_binding()));
        match shape {
            Shape::Surface(_) => items.extend([
                (0, Tex(&views[0])),
                (1, Tex(&views[1])),
                (3, Tex(&views[3])),
                (6, shapes.as_entire_binding()),
                (8, self.selection.as_entire_binding()),
            ]),
            Shape::Flat(_) => items.extend([
                (0, Tex(&views[0])),
                (3, Tex(&views[3])),
                (6, shapes.as_entire_binding()),
                (8, self.selection.as_entire_binding()),
            ]),
            Shape::Triangles(_) => items.extend([(0, Tex(&views[0])), (8, shapes.as_entire_binding())]),
        }
        let group = gpu.bind_at(pipeline.get_bind_group_layout(0), &items);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(TILE / 8, TILE / 8, list.len() as u32);
        }
        let tiles = self.tile_list(gpu, tiles);
        self.composite(gpu, &mut enc, &self.stack.layers, &self.result, &tiles);
        gpu.submit(enc);
    }

    /// Closes the stroke and keeps the old pixels for undo. Returns false if nothing was painted.
    pub fn end_stroke(&mut self, gpu: &Gpu) -> bool {
        let tiles: Vec<u32> = (0..self.touched.len() as u32).filter(|&i| self.touched[i as usize]).collect();
        if tiles.is_empty() {
            return false;
        }
        self.touched.fill(false);
        let pixels = self.copy_tiles(gpu, &self.before, &tiles);
        self.push(Step::Pixels { texture: self.target_texture().clone(), tiles, pixels });
        true
    }

    // ---- Selection ----

    /// While some triangles are selected, the brush changes only them. Fills are limited by the caller.
    pub fn set_selection(&mut self, gpu: &Gpu, selection: &Selection) {
        self.limited = !selection.is_empty();
        self.selection = gpu.upload(cast_slice(selection.bits()), BufferUsages::STORAGE);
        let all: Vec<u32> = (0..self.tiles.side * self.tiles.side).collect();
        let params = PaintParams {
            color: [0.0; 4],
            hardness: 0.0,
            segment_count: 0,
            tiles_per_side: self.tiles.side,
            tile_size: TILE,
            mode: 0,
            limit: self.limited as u32,
            pad: [0; 2],
        };
        let params = gpu.upload(bytes_of(&params), BufferUsages::UNIFORM);
        let tiles = gpu.upload(cast_slice(&all), BufferUsages::STORAGE);
        let (positions, map) = (view(&self.position_map), view(&self.selection_map));
        let items = [
            (0, Tex(&positions)),
            (4, Tex(&map)),
            (5, params.as_entire_binding()),
            (7, tiles.as_entire_binding()),
            (8, self.selection.as_entire_binding()),
        ];
        let group = gpu.bind_at(gpu.select_map.get_bind_group_layout(0), &items);
        let mut enc = gpu.encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&gpu.select_map);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(TILE / 8, TILE / 8, all.len() as u32);
        }
        gpu.submit(enc);
    }

    pub fn selection_view(&self) -> wgpu::TextureView {
        view(&self.selection_map)
    }

    // ---- Compositing ----

    fn tile_list(&self, gpu: &Gpu, tiles: &[u32]) -> TileList {
        TileList { buffer: gpu.upload(cast_slice(tiles), BufferUsages::STORAGE), count: tiles.len() as u32 }
    }

    fn composite(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        layers: &[Layer],
        output: &wgpu::Texture,
        tiles: &TileList,
    ) {
        let uniform = |blend, opacity| {
            let p = CompositeParams { tiles_per_side: self.tiles.side, tile_size: TILE, blend, opacity };
            gpu.upload(bytes_of(&p), BufferUsages::UNIFORM)
        };
        let work = view(&self.work);
        let plain = uniform(0, 1.0);
        let mut pass = enc.begin_compute_pass(&Default::default());
        let mut run =
            |pipeline: &wgpu::ComputePipeline, params: &wgpu::Buffer, extra: &[(u32, wgpu::BindingResource)]| {
                let mut items =
                    vec![(0, params.as_entire_binding()), (1, tiles.buffer.as_entire_binding()), (2, Tex(&work))];
                items.extend_from_slice(extra);
                let group = gpu.bind_at(pipeline.get_bind_group_layout(0), &items);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(TILE / 8, TILE / 8, tiles.count);
            };
        run(&gpu.clear, &plain, &[]);
        for l in layers.iter().filter(|l| l.info.visible && l.info.opacity > 0.0) {
            let params = uniform(l.info.blend as u32, l.info.opacity);
            let (color, mask) = (view(&l.color), view(l.mask.as_ref().unwrap_or(&self.no_mask)));
            run(&gpu.add_layer, &params, &[(3, Tex(&color)), (4, Tex(&mask))]);
        }
        run(&gpu.resolve, &plain, &[(5, Tex(&view(output)))]);
    }

    /// Recomputes the visible result of every layer.
    fn refresh(&self, gpu: &Gpu) {
        self.composite_all(gpu, &self.stack.layers, &self.result);
    }

    fn composite_all(&self, gpu: &Gpu, layers: &[Layer], output: &wgpu::Texture) {
        let all: Vec<u32> = (0..self.tiles.side * self.tiles.side).collect();
        let tiles = self.tile_list(gpu, &all);
        let mut enc = gpu.encoder();
        self.composite(gpu, &mut enc, layers, output, &tiles);
        gpu.submit(enc);
    }

    // ---- Layers ----

    pub fn layers(&self) -> &[Layer] {
        &self.stack.layers
    }

    pub fn active(&self) -> usize {
        self.stack.active
    }

    pub fn target(&self) -> Target {
        self.stack.target
    }

    /// Selecting is not an undo step.
    pub fn select(&mut self, gpu: &Gpu, index: usize, target: Target) {
        self.end_stroke(gpu);
        if let Some(l) = self.stack.layers.get(index) {
            self.stack.target = if l.has_mask() { target } else { Target::Color };
            self.stack.active = index;
        }
    }

    fn edit(&mut self, gpu: &Gpu, change: impl FnOnce(&mut Stack)) {
        self.end_stroke(gpu);
        let old = self.stack.clone();
        change(&mut self.stack);
        self.push(Step::Stack(old));
        self.refresh(gpu);
    }

    fn new_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id - 1
    }

    /// Adds an empty layer above the active one.
    pub fn add_layer(&mut self, gpu: &Gpu) {
        let id = self.new_id();
        let color = solid(gpu, self.resolution, [0; 4]);
        let layer = Layer { id, info: LayerInfo::new(format!("Layer {id}")), color, mask: None };
        self.edit(gpu, |s| s.insert_above(layer));
    }

    pub fn duplicate_layer(&mut self, gpu: &Gpu) {
        self.end_stroke(gpu);
        let id = self.new_id();
        let source = self.stack.layers[self.stack.active].clone();
        let layer = Layer {
            id,
            color: self.copy_texture(gpu, &source.color),
            mask: source.mask.as_ref().map(|m| self.copy_texture(gpu, m)),
            info: LayerInfo { name: format!("{} copy", source.info.name), ..source.info },
        };
        self.edit(gpu, |s| s.insert_above(layer));
    }

    /// The last layer stays.
    pub fn delete_layer(&mut self, gpu: &Gpu) {
        if self.stack.layers.len() > 1 {
            self.edit(gpu, |s| {
                s.layers.remove(s.active);
                s.active = s.active.saturating_sub(1);
                s.target = Target::Color;
            });
        }
    }

    /// Joins the active layer with the one below. The look may change if that one is not in Normal mode.
    pub fn merge_down(&mut self, gpu: &Gpu) {
        let Some(below) = self.stack.active.checked_sub(1) else { return };
        self.end_stroke(gpu);
        let [mut low, top] = [below, below + 1].map(|i| self.stack.layers[i].clone());
        let info = LayerInfo { opacity: 1.0, visible: true, ..low.info.clone() };
        low.info.blend = Default::default();
        let color = layer_texture(gpu, "layer", self.resolution);
        self.composite_all(gpu, &[low, top], &color);
        let layer = Layer { id: self.new_id(), info, color, mask: None };
        self.edit(gpu, |s| {
            s.layers.splice(below..below + 2, [layer]);
            s.active = below;
            s.target = Target::Color;
        });
    }

    pub fn move_layer(&mut self, gpu: &Gpu, from: usize, to: usize) {
        if from != to && from.max(to) < self.stack.layers.len() {
            self.edit(gpu, |s| {
                let l = s.layers.remove(from);
                s.layers.insert(to, l);
                s.active = to;
            });
        }
    }

    /// A white mask shows the layer, a black one hides it.
    pub fn add_mask(&mut self, gpu: &Gpu, reveal: bool) {
        let mask = solid(gpu, self.resolution, if reveal { [255; 4] } else { [0, 0, 0, 255] });
        self.edit(gpu, |s| {
            s.layers[s.active].mask = Some(mask);
            s.target = Target::Mask;
        });
    }

    pub fn remove_mask(&mut self, gpu: &Gpu) {
        if self.stack.layers[self.stack.active].has_mask() {
            self.edit(gpu, |s| {
                s.layers[s.active].mask = None;
                s.target = Target::Color;
            });
        }
    }

    /// Changes name, opacity and so on without an undo step, for live sliders.
    /// Call `commit_info` with the old value when the change is complete.
    pub fn set_info(&mut self, gpu: &Gpu, index: usize, info: LayerInfo) {
        self.stack.layers[index].info = info;
        self.refresh(gpu);
    }

    pub fn commit_info(&mut self, id: u64, old: LayerInfo) {
        let mut stack = self.stack.clone();
        if let Some(l) = stack.layers.iter_mut().find(|l| l.id == id).filter(|l| l.info != old) {
            l.info = old;
            self.push(Step::Stack(stack));
        }
    }

    // ---- Undo ----

    fn push(&mut self, step: Step) {
        self.undo.push_back(step);
        self.redo.clear();
        while self.undo.len() > 1 && self.undo.iter().map(Step::bytes).sum::<u64>() > UNDO_BYTES {
            self.undo.pop_front();
        }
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

    /// Puts an old state back and returns the one it replaced.
    fn exchange(&mut self, gpu: &Gpu, step: Step) -> Step {
        let replaced = match step {
            Step::Stack(old) => Step::Stack(std::mem::replace(&mut self.stack, old)),
            Step::Pixels { texture, tiles, pixels } => {
                let current = self.copy_tiles(gpu, &texture, &tiles);
                let mut enc = gpu.encoder();
                for (i, &tile) in tiles.iter().enumerate() {
                    enc.copy_buffer_to_texture(tile_layout(&pixels, i), self.at(&texture, tile), TILE_EXTENT);
                }
                gpu.submit(enc);
                Step::Pixels { texture, tiles, pixels: current }
            }
        };
        self.refresh(gpu);
        replaced
    }

    fn copy_tiles(&self, gpu: &Gpu, source: &wgpu::Texture, tiles: &[u32]) -> wgpu::Buffer {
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
        pixels
    }

    fn copy_texture(&self, gpu: &Gpu, source: &wgpu::Texture) -> wgpu::Texture {
        let copy = layer_texture(gpu, "layer", self.resolution);
        let mut enc = gpu.encoder();
        enc.copy_texture_to_texture(source.as_image_copy(), copy.as_image_copy(), copy.size());
        gpu.submit(enc);
        copy
    }

    fn at<'a>(&self, texture: &'a wgpu::Texture, tile: u32) -> wgpu::TexelCopyTextureInfo<'a> {
        let side = self.tiles.side;
        wgpu::TexelCopyTextureInfo {
            origin: wgpu::Origin3d { x: tile % side * TILE, y: tile / side * TILE, z: 0 },
            ..texture.as_image_copy()
        }
    }

    // ---- Reading back ----

    pub fn texture_view(&self) -> wgpu::TextureView {
        view(&self.result)
    }

    /// All visible layers as one image.
    pub fn read_image(&self, gpu: &Gpu) -> anyhow::Result<RgbaImage> {
        gpu.read(&self.result, UVec2::ZERO, UVec2::splat(self.resolution))
    }

    pub fn read_layers(&self, gpu: &Gpu) -> anyhow::Result<Vec<LayerImage>> {
        let read = |t: &wgpu::Texture| gpu.read(t, UVec2::ZERO, UVec2::splat(self.resolution));
        let layer = |l: &Layer| {
            Ok(LayerImage {
                info: l.info.clone(),
                color: read(&l.color)?,
                mask: l.mask.as_ref().map(read).transpose()?,
            })
        };
        self.stack.layers.iter().map(layer).collect()
    }

    pub fn pick(&self, gpu: &Gpu, uv: Vec2) -> Option<[u8; 3]> {
        if !(0.0..=1.0).contains(&uv.x) || !(0.0..=1.0).contains(&uv.y) {
            return None;
        }
        let texel = (uv * self.resolution as f32).as_uvec2().min(UVec2::splat(self.resolution - 1));
        let [r, g, b, a] = gpu.read(&self.result, texel, UVec2::ONE).ok()?.get_pixel(0, 0).0;
        (a > 0).then_some([r, g, b])
    }
}

fn layer_texture(gpu: &Gpu, label: &str, resolution: u32) -> wgpu::Texture {
    let usage = Usage::TEXTURE_BINDING | Usage::STORAGE_BINDING | Usage::COPY_SRC | Usage::COPY_DST;
    gpu.texture(label, UVec2::splat(resolution), CANVAS_FORMAT, usage, 1)
}

fn solid(gpu: &Gpu, resolution: u32, color: [u8; 4]) -> wgpu::Texture {
    upload_image(gpu, &RgbaImage::from_pixel(1, 1, Rgba(color)), resolution)
}

fn upload_image(gpu: &Gpu, image: &RgbaImage, resolution: u32) -> wgpu::Texture {
    let resized = match image.dimensions() {
        (w, h) if (w, h) == (resolution, resolution) => None,
        (1, 1) => Some(RgbaImage::from_pixel(resolution, resolution, *image.get_pixel(0, 0))),
        _ => Some(image::imageops::resize(image, resolution, resolution, image::imageops::FilterType::Triangle)),
    };
    let texture = layer_texture(gpu, "layer", resolution);
    gpu.queue.write_texture(
        texture.as_image_copy(),
        resized.as_ref().unwrap_or(image),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(resolution * 4), rows_per_image: None },
        texture.size(),
    );
    texture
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
