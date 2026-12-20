//! Window, panels and input.
use crate::{
    camera::Camera,
    edges::Edges,
    gpu::{Canvas, FlatView, Gpu, LineDraw, Lines, Paint, PaintMode, Target, Tip, Viewport, Wire},
    keymap::{self, Action, Keymap},
    layers::{Blend, LayerInfo},
    mesh::{self, Mesh},
    palette::{self, Palette},
    picking::{self, Centers},
    primitives, project,
    regions::{Region, Regions},
    selection::{Change, Selection},
    stroke::{FlatStroke, Stroke},
    uv::{self, View2d},
};
use anyhow::{Context as _, Result};
use eframe::{
    egui::{self, Key, PointerButton, RichText},
    egui_wgpu::RenderState,
};
use egui_dock::{DockArea, DockState, NodeIndex};
use glam::{UVec2, Vec2, Vec3};
use std::path::{Path, PathBuf};

const RADIUS: std::ops::RangeInclusive<f32> = 1.0..=500.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
enum Tab {
    View,
    Flat,
    Brush,
    Layers,
}

impl Tab {
    const ALL: [Self; 4] = [Self::View, Self::Flat, Self::Brush, Self::Layers];

    fn title(self) -> &'static str {
        match self {
            Self::View => "3D view",
            Self::Flat => "2D view",
            Self::Brush => "Brush",
            Self::Layers => "Layers",
        }
    }
}

fn default_layout() -> DockState<Tab> {
    let mut dock = DockState::new(vec![Tab::View]);
    let tree = dock.main_surface_mut();
    let [center, _] = tree.split_left(NodeIndex::root(), 0.18, vec![Tab::Brush]);
    let [center, _] = tree.split_right(center, 0.8, vec![Tab::Layers]);
    tree.split_right(center, 0.5, vec![Tab::Flat]);
    dock
}

/// Storage key of the panel layout. Bumped when the default layout changes.
const LAYOUT_KEY: &str = "layout-3";

/// A stroke that is going on, in the view where it started.
enum Painting {
    Surface(Stroke),
    Flat(FlatStroke),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Brush,
    Eraser,
    Fill,
    Select,
}

/// How the select tool takes triangles.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SelectMode {
    /// A click takes the region under the cursor, a drag draws a box.
    Pick,
    /// Painting with a circle.
    Brush,
}

/// When the 3D view shows the mesh edges.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WireMode {
    Off,
    Select,
    Always,
}

impl WireMode {
    const ALL: [(Self, &'static str); 3] =
        [(Self::Off, "Off"), (Self::Select, "While selecting"), (Self::Always, "Always")];
}

/// The view a press happened in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pane {
    Surface,
    Flat,
}

/// A press of the select tool that is going on.
struct SelectDrag {
    pane: Pane,
    start: egui::Pos2,
    last: egui::Pos2,
    change: Change,
    /// Far enough from the start to be a box, not a click.
    moved: bool,
}

/// Brush presets: name, tip, hardness, grain, grain size.
const BRUSHES: [(&str, Tip, f32, f32, f32); 7] = [
    ("Round", Tip::Round, 0.6, 0.0, 0.25),
    ("Hard", Tip::Round, 1.0, 0.0, 0.25),
    ("Soft", Tip::Round, 0.0, 0.0, 0.25),
    ("Square", Tip::Square, 0.8, 0.0, 0.25),
    ("Pixel", Tip::Square, 1.0, 0.0, 0.25),
    ("Chalk", Tip::Round, 0.85, 0.45, 0.22),
    ("Spray", Tip::Round, 0.3, 0.7, 0.05),
];

const SELECTED: [f32; 4] = [1.0, 0.6, 0.1, 1.0];
const SELECTED_EDGES: [f32; 4] = [1.0, 0.6, 0.1, 0.55];
const HOVERED: [f32; 4] = [1.0, 1.0, 1.0, 0.85];
const WIRE: [f32; 4] = [0.04, 0.04, 0.06, 0.55];

/// Lines that show a set of triangles.
struct Marks {
    /// Border on the model.
    outline: Lines,
    /// Shape edges inside the set, on the model.
    inner: Lines,
    /// Border in UV.
    uv_outline: Lines,
}

/// The region under the cursor of the select tool.
struct Hover {
    region: Region,
    triangle: usize,
    marks: Marks,
}

fn default_palette() -> Palette {
    let colors = [
        0x1b1b24, 0x4a4e69, 0x8d99ae, 0xedf2f4, 0x5c3a21, 0x9c6644, 0xd6a36a, 0xf2d6b3, 0x7a1f2b, 0xd65c3a, 0xf2a541,
        0xf7e07a, 0x23472f, 0x4f8a4c, 0xa7c957, 0x1d3f5e, 0x3a86b7, 0x8ecae6, 0x5a3b76, 0xc77dba,
    ];
    let split = |c: u32| [(c >> 16) as u8, (c >> 8) as u8, c as u8];
    Palette { name: "Lowglaze".into(), colors: colors.map(split).to_vec() }
}

struct Document {
    name: String,
    /// Project file, if it was saved or opened from one.
    path: Option<PathBuf>,
    regions: Regions,
    selection: Selection,
    /// UV edges for the 2D view.
    wire: Option<Wire>,
    edges: Edges,
    uv_edges: Edges,
    /// Edges that show the shape, without the diagonals of flat faces.
    shape: Vec<u32>,
    /// The shape edges, for the 3D view.
    wire3d: Lines,
    centers: Centers,
    /// Outline of the selection.
    marks: Marks,
    mesh: Mesh,
    canvas: Canvas,
    center: Vec3,
    radius: f32,
    /// Changed since the last save.
    dirty: bool,
}

impl Document {
    fn new(gpu: &Gpu, name: String, mesh: Mesh, canvas: Canvas) -> Self {
        let b = mesh.bounds();
        let regions = Regions::build(&mesh);
        let edges = Edges::surface(&mesh);
        let shape = edges.shape(&mesh);
        let selection = Selection::new(mesh.indices.len() / 3);
        let uv_edges = Edges::uv(&mesh);
        let marks = Marks::new(gpu, &mesh, &edges, &uv_edges, &shape, &selection);
        Self {
            name,
            path: None,
            wire3d: Lines::surface(gpu, &mesh, &edges.ends(&shape)),
            centers: Centers::new(&mesh),
            marks,
            edges,
            uv_edges,
            shape,
            regions,
            selection,
            wire: Wire::new(gpu, &mesh),
            canvas,
            mesh,
            center: b.center(),
            radius: (b.max - b.min).length() * 0.5,
            dirty: false,
        }
    }
}

impl Marks {
    fn new(gpu: &Gpu, mesh: &Mesh, edges: &Edges, uv_edges: &Edges, shape: &[u32], set: &Selection) -> Self {
        let inside = |t: u32| set.contains(t);
        if set.is_empty() {
            return Self {
                outline: Lines::new(gpu, &[]),
                inner: Lines::new(gpu, &[]),
                uv_outline: Lines::new(gpu, &[]),
            };
        }
        Self {
            outline: Lines::surface(gpu, mesh, &edges.ends(&edges.outline(inside))),
            inner: Lines::surface(gpu, mesh, &edges.ends(&edges.within(shape, inside))),
            uv_outline: Lines::uv(gpu, mesh, &uv_edges.ends(&uv_edges.outline(inside))),
        }
    }

    fn of(gpu: &Gpu, doc: &Document, set: &Selection) -> Self {
        Self::new(gpu, &doc.mesh, &doc.edges, &doc.uv_edges, &doc.shape, set)
    }
}

pub struct App {
    gpu: Gpu,
    render_state: RenderState,
    viewport: Viewport,
    view_id: egui::TextureId,
    flat: FlatView,
    flat_id: egui::TextureId,
    view2d: View2d,
    show_wire: bool,
    doc: Document,
    camera: Camera,
    paint: Paint,
    tool: Tool,
    region: Region,
    select_mode: SelectMode,
    /// Box and brush selection also take faces hidden behind others.
    through: bool,
    wire_mode: WireMode,
    selecting: Option<SelectDrag>,
    hover: Option<Hover>,
    /// A view set the hover this frame.
    hover_seen: bool,
    palette: Palette,
    radius_px: f32,
    lit: bool,
    /// Layer settings before the change that is still going on.
    old_info: Option<(u64, LayerInfo)>,
    title: String,
    stroke: Option<Painting>,
    /// Pen pressure, 1 for a mouse.
    pressure: f32,
    /// Where the brush circle stays while F changes its size.
    resize_anchor: Option<egui::Pos2>,
    keymap: Keymap,
    show_keys: bool,
    /// Action that waits for new keys.
    capture: Option<Action>,
    /// Result of the last change in the shortcuts window.
    keys_note: String,
    /// The pick color key was pressed this frame.
    pick: bool,
    dock: DockState<Tab>,
    status: String,
}

impl App {
    pub fn new(cc: &eframe::CreationContext, file: Option<PathBuf>) -> Result<Self> {
        let rs = cc.wgpu_render_state.clone().context("wgpu is not available")?;
        let gpu = Gpu::new(rs.device.clone(), rs.queue.clone());
        let mesh = Mesh::from(primitives::cube(2.0));
        let canvas = Canvas::new(&gpu, &mesh, 2048, None);
        let doc = Document::new(&gpu, "Cube".into(), mesh, canvas);
        let viewport = Viewport::new(&gpu, UVec2::splat(64));
        let flat = FlatView::new(&gpu, UVec2::splat(64));
        let filter = wgpu::FilterMode::Linear;
        let (view_id, flat_id) = {
            let mut r = rs.renderer.write();
            (
                r.register_native_texture(&gpu.device, &viewport.texture_view(), filter),
                r.register_native_texture(&gpu.device, &flat.texture_view(), filter),
            )
        };
        let dock = cc.storage.and_then(|s| eframe::get_value(s, LAYOUT_KEY)).unwrap_or_else(default_layout);
        let saved = cc.storage.and_then(|s| s.get_string("palette"));
        let palette = saved.and_then(|t| palette::parse_hex("Palette", &t).ok()).unwrap_or_else(default_palette);
        let keys = cc.storage.and_then(|s| eframe::get_value(s, "keys"));
        let mut app = Self {
            status: format!("Open a GLB file or paint the cube. GPU: {}", rs.adapter.get_info().name),
            gpu,
            render_state: rs,
            viewport,
            view_id,
            flat,
            flat_id,
            view2d: View2d::default(),
            show_wire: true,
            doc,
            camera: Camera::default(),
            paint: Paint::solid([214, 92, 58], 0.6),
            tool: Tool::Brush,
            region: Region::Face,
            select_mode: SelectMode::Pick,
            through: false,
            wire_mode: WireMode::Select,
            selecting: None,
            hover: None,
            hover_seen: false,
            palette,
            old_info: None,
            title: String::new(),
            radius_px: 40.0,
            lit: true,
            stroke: None,
            pressure: 1.0,
            resize_anchor: None,
            keymap: keys.map(|k| Keymap::from_settings(&k)).unwrap_or_default(),
            show_keys: false,
            capture: None,
            keys_note: String::new(),
            pick: false,
            dock,
        };
        app.frame_model();
        if let Some(f) = file {
            app.open(&f);
        }
        Ok(app)
    }

    /// Frames the model in 3D and the texture in 2D.
    fn frame_model(&mut self) {
        self.camera.frame(self.doc.center, self.doc.radius);
        self.view2d.zoom = 0.0;
    }

    fn set_document(&mut self, doc: Document) {
        self.stroke = None;
        self.selecting = None;
        self.hover = None;
        self.old_info = None;
        self.doc = doc;
    }

    fn may_discard(&self) -> bool {
        !self.doc.dirty
            || rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Warning)
                .set_title("Lowglaze")
                .set_description("Discard unsaved changes?")
                .set_buttons(rfd::MessageButtons::YesNo)
                .show()
                == rfd::MessageDialogResult::Yes
    }

    fn open(&mut self, path: &Path) {
        let is_project = path.extension().is_some_and(|e| e.eq_ignore_ascii_case(project::EXTENSION));
        let result = if is_project { self.open_project(path) } else { self.open_model(path) };
        self.status = match result {
            Ok(status) => {
                self.frame_model();
                status
            }
            Err(e) => format!("{e:#}"),
        };
    }

    fn open_model(&mut self, path: &Path) -> Result<String> {
        let loaded = mesh::load(path)?;
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let mut status = vec![format!("{name}: {} triangles", loaded.mesh.indices.len() / 3)];
        status.extend(loaded.warnings);
        let canvas = Canvas::new(&self.gpu, &loaded.mesh, self.doc.canvas.resolution, loaded.base_color.as_ref());
        self.set_document(Document::new(&self.gpu, name, loaded.mesh, canvas));
        Ok(status.join(". "))
    }

    fn open_project(&mut self, path: &Path) -> Result<String> {
        let p = project::load(path)?;
        let canvas = Canvas::from_layers(&self.gpu, &p.mesh, p.resolution, &p.layers, p.active);
        let mut doc = Document::new(&self.gpu, p.name, p.mesh, canvas);
        doc.path = Some(path.to_owned());
        self.set_document(doc);
        Ok(format!("Opened {}", path.display()))
    }

    fn open_dialog(&mut self) {
        let types = ["glb", "gltf", project::EXTENSION];
        let file = rfd::FileDialog::new().add_filter("Model or project", &types).pick_file();
        if let Some(f) = file {
            if self.may_discard() {
                self.open(&f);
            }
        }
    }

    fn save_project(&mut self, ask: bool) {
        self.finish_edits();
        let known = self.doc.path.clone().filter(|_| !ask);
        let path = known.or_else(|| {
            rfd::FileDialog::new()
                .add_filter("Lowglaze project", &[project::EXTENSION])
                .set_file_name(format!("{}.{}", self.doc.name, project::EXTENSION))
                .save_file()
        });
        let Some(path) = path else { return };
        let result = self.doc.canvas.read_layers(&self.gpu).and_then(|layers| {
            let content = project::Content {
                name: &self.doc.name,
                resolution: self.doc.canvas.resolution,
                active: self.doc.canvas.active(),
                layers: &layers,
                mesh: &self.doc.mesh,
            };
            project::save(&path, &content)
        });
        self.status = match result {
            Ok(()) => {
                let status = format!("Saved {}", path.display());
                self.doc.path = Some(path);
                self.doc.dirty = false;
                status
            }
            Err(e) => format!("{e:#}"),
        };
    }

    fn export_dialog(&mut self) {
        self.finish_edits();
        let file = rfd::FileDialog::new()
            .add_filter("PNG", &["png"])
            .set_file_name(format!("{}_basecolor.png", self.doc.name))
            .save_file();
        let Some(f) = file else { return };
        let result = self.doc.canvas.read_image(&self.gpu).and_then(|i| {
            i.save_with_format(&f, image::ImageFormat::Png)?;
            Ok(())
        });
        self.status = match result {
            Ok(()) => format!("Exported {}", f.display()),
            Err(e) => format!("Export failed: {e:#}"),
        };
    }

    fn set_resolution(&mut self, resolution: u32) {
        self.finish_edits();
        match self.doc.canvas.read_layers(&self.gpu) {
            Ok(layers) => {
                let active = self.doc.canvas.active();
                self.doc.canvas = Canvas::from_layers(&self.gpu, &self.doc.mesh, resolution, &layers, active);
                self.doc.canvas.set_selection(&self.gpu, &self.doc.selection);
                self.doc.dirty = true;
            }
            Err(e) => self.status = format!("Cannot resize the texture: {e:#}"),
        }
    }

    /// Closes the running stroke and slider change, so that each is its own undo step.
    fn finish_edits(&mut self) {
        self.end_stroke();
        if let Some((id, old)) = self.old_info.take() {
            self.doc.canvas.commit_info(id, old);
        }
    }

    fn undo(&mut self) {
        self.finish_edits();
        self.doc.canvas.undo(&self.gpu);
        self.doc.dirty = true;
    }

    fn redo(&mut self) {
        self.finish_edits();
        self.doc.canvas.redo(&self.gpu);
        self.doc.dirty = true;
    }

    /// A layer operation with its own undo step.
    fn edit_layers(&mut self, change: impl FnOnce(&mut Canvas, &Gpu)) {
        self.finish_edits();
        change(&mut self.doc.canvas, &self.gpu);
        self.doc.dirty = true;
    }

    fn fill(&mut self, triangle: usize) {
        self.finish_edits();
        let triangles = self.doc.selection.limit(self.doc.regions.select(self.region, triangle));
        if triangles.is_empty() {
            self.status = "Outside the selection".into();
            return;
        }
        let paint = Paint { mode: PaintMode::Paint, ..self.paint };
        self.doc.dirty |= self.doc.canvas.fill(&self.gpu, &self.doc.mesh, &triangles, &paint);
    }

    /// Click with the select tool. A click on nothing clears, unless it adds or removes.
    fn select_at(&mut self, triangle: Option<usize>, change: Change) {
        let triangles = triangle.map(|t| self.doc.regions.select(self.region, t)).unwrap_or_default();
        self.select(change, &triangles);
    }

    /// Changes the selection by whole regions around the given triangles.
    fn select(&mut self, change: Change, triangles: &[u32]) {
        if triangles.is_empty() && change != Change::Replace {
            return;
        }
        let triangles = self.doc.regions.expand(self.region, triangles);
        self.edit_selection(|s| s.apply(change, &triangles));
    }

    fn edit_selection(&mut self, change: impl FnOnce(&mut Selection)) {
        self.finish_edits();
        let before = self.doc.selection.clone();
        change(&mut self.doc.selection);
        if self.doc.selection != before {
            self.doc.canvas.set_selection(&self.gpu, &self.doc.selection);
            self.doc.marks = Marks::of(&self.gpu, &self.doc, &self.doc.selection);
        }
    }

    fn grow_selection(&mut self, grow: bool) {
        let s = &self.doc.selection;
        let (change, triangles) =
            if grow { (Change::Add, self.doc.regions.grow(s)) } else { (Change::Remove, self.doc.regions.rim(s)) };
        self.edit_selection(|s| s.apply(change, &triangles));
    }

    /// Shift adds, Ctrl removes.
    fn change_of(modifiers: egui::Modifiers) -> Change {
        if modifiers.shift {
            Change::Add
        } else if modifiers.command {
            Change::Remove
        } else {
            Change::Replace
        }
    }

    /// The triangle under a point of a view.
    fn triangle_at(&self, pane: Pane, rect: egui::Rect, pos: egui::Pos2) -> Option<usize> {
        let size = Vec2::new(rect.width(), rect.height());
        let local = Vec2::new(pos.x - rect.min.x, pos.y - rect.min.y);
        match pane {
            Pane::Surface => self.doc.mesh.raycast(self.camera.eye(), self.camera.ray(local, size)).map(|h| h.triangle),
            Pane::Flat => uv::triangle_at(&self.doc.mesh, self.view2d.to_uv(local, size)),
        }
    }

    /// Triangles whose centers are in the box between two points of a view.
    fn triangles_in_box(&self, pane: Pane, rect: egui::Rect, a: egui::Pos2, b: egui::Pos2) -> Vec<u32> {
        let size = Vec2::new(rect.width(), rect.height());
        let area = egui::Rect::from_two_pos(a, b).translate(-rect.min.to_vec2());
        match pane {
            Pane::Surface => {
                let inside = |p: Vec2| area.contains(egui::pos2(p.x, p.y));
                self.doc.centers.in_view(&self.doc.mesh, &self.camera, size, self.through, inside)
            }
            Pane::Flat => {
                let lo = self.view2d.to_uv(Vec2::new(area.min.x, area.min.y), size);
                let hi = self.view2d.to_uv(Vec2::new(area.max.x, area.max.y), size);
                self.doc.centers.in_uv(|uv| uv.cmpge(lo).all() && uv.cmple(hi).all())
            }
        }
    }

    /// Triangles the selection brush reaches when it moves from `a` to `b`.
    fn triangles_under_brush(&self, pane: Pane, rect: egui::Rect, a: egui::Pos2, b: egui::Pos2) -> Vec<u32> {
        let size = Vec2::new(rect.width(), rect.height());
        let local = |p: egui::Pos2| Vec2::new(p.x - rect.min.x, p.y - rect.min.y);
        let (la, lb, r) = (local(a), local(b), self.radius_px);
        let mut out = match pane {
            Pane::Surface => {
                let inside = |p: Vec2| picking::segment_distance(p, la, lb) <= r;
                self.doc.centers.in_view(&self.doc.mesh, &self.camera, size, self.through, inside)
            }
            Pane::Flat => {
                let (ua, ub) = (self.view2d.to_uv(la, size), self.view2d.to_uv(lb, size));
                let r = r / self.view2d.zoom;
                self.doc.centers.in_uv(|uv| picking::segment_distance(uv, ua, ub) <= r)
            }
        };
        // A face larger than the brush counts too.
        out.extend(self.triangle_at(pane, rect, b).map(|t| t as u32));
        out
    }

    /// Press, move and release of the select tool.
    fn select_input(&mut self, pane: Pane, rect: egui::Rect, event: &egui::Event, may_start: bool) {
        match *event {
            egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers }
                if may_start =>
            {
                let mut change = Self::change_of(modifiers);
                if self.select_mode == SelectMode::Brush {
                    if change == Change::Replace {
                        self.edit_selection(Selection::clear);
                        change = Change::Add;
                    }
                    let reached = self.triangles_under_brush(pane, rect, pos, pos);
                    self.select(change, &reached);
                }
                self.selecting = Some(SelectDrag { pane, start: pos, last: pos, change, moved: false });
            }
            egui::Event::PointerMoved(pos) => {
                let Some(drag) = self.selecting.as_mut().filter(|d| d.pane == pane) else { return };
                let from = std::mem::replace(&mut drag.last, pos);
                drag.moved |= drag.start.distance(pos) > 4.0;
                if self.select_mode == SelectMode::Brush && from != pos {
                    let change = drag.change;
                    let reached = self.triangles_under_brush(pane, rect, from, pos);
                    self.select(change, &reached);
                }
            }
            egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: false, .. } => {
                let Some(drag) = self.selecting.take_if(|d| d.pane == pane) else { return };
                if self.select_mode == SelectMode::Brush {
                    return;
                }
                if drag.moved {
                    let reached = self.triangles_in_box(pane, rect, drag.start, pos);
                    self.select(drag.change, &reached);
                } else {
                    let t = self.triangle_at(pane, rect, drag.start);
                    self.select_at(t, drag.change);
                }
            }
            _ => {}
        }
    }

    /// Outlines the region under the cursor while the select tool waits for a click.
    fn hover_input(&mut self, pane: Pane, rect: egui::Rect, response: &egui::Response) {
        let waiting = self.tool == Tool::Select && self.select_mode == SelectMode::Pick && self.selecting.is_none();
        let Some(pos) = response.hover_pos().filter(|_| waiting) else { return };
        self.hover_seen = true;
        let Some(triangle) = self.triangle_at(pane, rect, pos) else {
            self.hover = None;
            return;
        };
        if self.hover.as_ref().is_some_and(|h| h.region == self.region && h.triangle == triangle) {
            return;
        }
        let mut set = Selection::new(self.doc.mesh.indices.len() / 3);
        set.apply(Change::Replace, &self.doc.regions.select(self.region, triangle));
        let marks = Marks::of(&self.gpu, &self.doc, &set);
        self.hover = Some(Hover { region: self.region, triangle, marks });
    }

    /// Box of the select tool.
    fn select_box(&self, ui: &egui::Ui, pane: Pane, rect: egui::Rect) {
        let Some(drag) = self.selecting.as_ref().filter(|d| d.pane == pane && d.moved) else { return };
        if self.select_mode != SelectMode::Pick {
            return;
        }
        let area = egui::Rect::from_two_pos(drag.start, drag.last);
        let painter = ui.painter_at(rect);
        painter.rect_filled(area, 0.0, egui::Color32::from_white_alpha(18));
        painter.rect_stroke(area, 0.0, (1.0, egui::Color32::from_black_alpha(140)), egui::StrokeKind::Outside);
        painter.rect_stroke(area, 0.0, (1.0, egui::Color32::WHITE), egui::StrokeKind::Inside);
    }

    fn wire_shown(&self) -> bool {
        match self.wire_mode {
            WireMode::Off => false,
            WireMode::Select => self.tool == Tool::Select,
            WireMode::Always => true,
        }
    }

    fn toggle_wire(&mut self) {
        self.wire_mode = if self.wire_shown() {
            WireMode::Off
        } else if self.tool == Tool::Select {
            WireMode::Select
        } else {
            WireMode::Always
        };
    }

    fn end_stroke(&mut self) {
        if self.stroke.take().is_some() && self.doc.canvas.end_stroke(&self.gpu) {
            self.doc.dirty = true;
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        self.pick = false;
        if self.capture.is_some() {
            self.capture_keys(ctx);
            return;
        }
        let typing = ctx.egui_wants_keyboard_input();
        let mut actions = Vec::new();
        ctx.input_mut(|i| {
            i.events.retain(|e| {
                let egui::Event::Key { key, pressed: true, modifiers, .. } = e else { return true };
                // While typing, only Ctrl shortcuts work. Ctrl+Alt is AltGr, which types characters.
                if typing && (!modifiers.command || modifiers.alt) {
                    return true;
                }
                let action = self.keymap.find(&keymap::shortcut(*modifiers, *key));
                actions.extend(action);
                action.is_none()
            })
        });
        for a in actions {
            self.run(a);
        }
    }

    fn run(&mut self, action: Action) {
        match action {
            Action::Open => self.open_dialog(),
            Action::Save => self.save_project(false),
            Action::SaveAs => self.save_project(true),
            Action::Export => self.export_dialog(),
            Action::Undo => self.undo(),
            Action::Redo => self.redo(),
            Action::Brush => self.set_tool(Tool::Brush),
            Action::Eraser => self.set_tool(Tool::Eraser),
            Action::Fill => self.set_tool(Tool::Fill),
            Action::Select => self.set_tool(Tool::Select),
            Action::SelectAll => self.edit_selection(Selection::select_all),
            Action::InvertSelection => self.edit_selection(Selection::invert),
            Action::ClearSelection => self.edit_selection(Selection::clear),
            Action::GrowSelection => self.grow_selection(true),
            Action::ShrinkSelection => self.grow_selection(false),
            Action::Wireframe => self.toggle_wire(),
            Action::SmallerBrush => self.radius_px /= 1.15,
            Action::LargerBrush => self.radius_px *= 1.15,
            Action::FrameModel => self.frame_model(),
            Action::Lighting => self.lit = !self.lit,
            // Both need the cursor, see `view_input`.
            Action::PickColor => self.pick = true,
            Action::ResizeBrush => {}
        }
    }

    fn set_tool(&mut self, tool: Tool) {
        if self.stroke.is_none() && self.selecting.is_none() {
            self.tool = tool;
        }
    }

    /// Gives the next pressed keys to the waiting action. Escape or a click cancels.
    fn capture_keys(&mut self, ctx: &egui::Context) {
        let Some(action) = self.capture else { return };
        if ctx.input(|i| i.pointer.any_pressed()) {
            self.capture = None;
            return;
        }
        let mut keys = None;
        ctx.input_mut(|i| {
            i.events.retain(|e| {
                let new = match e {
                    egui::Event::Key { key, pressed: true, modifiers, .. } if !keymap::is_modifier(*key) => {
                        keymap::shortcut(*modifiers, *key)
                    }
                    egui::Event::Copy | egui::Event::Cut | egui::Event::Paste(_) => {
                        keymap::shortcut(egui::Modifiers::NONE, Key::Copy)
                    }
                    _ => return true,
                };
                keys.get_or_insert(new);
                false
            })
        });
        let Some(keys) = keys else { return };
        if keys.logical_key == Key::Escape {
            self.capture = None;
        } else if let Some(reason) = keymap::reserved(&keys) {
            self.keys_note = reason.into();
        } else {
            self.capture = None;
            self.assign(action, Some(keys));
        }
    }

    fn assign(&mut self, action: Action, keys: Option<egui::KeyboardShortcut>) {
        self.keys_note = match self.keymap.set(action, keys) {
            Some(loser) => format!("{} has no keys now", loser.title()),
            None => String::new(),
        };
    }

    fn keys_text(&self, ctx: &egui::Context, action: Action) -> String {
        self.keymap.get(action).map(|k| ctx.format_shortcut(&k)).unwrap_or_else(|| "None".into())
    }

    fn keys_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_keys;
        egui::Window::new("Shortcuts").open(&mut open).resizable(false).show(ctx, |ui| {
            egui::Grid::new("keys").num_columns(4).striped(true).show(ui, |ui| {
                for action in Action::all() {
                    ui.label(action.title());
                    let waiting = self.capture == Some(action);
                    let text = if waiting { "Press keys".into() } else { self.keys_text(ctx, action) };
                    let button = egui::Button::selectable(waiting, text).frame(true).min_size(egui::vec2(110.0, 0.0));
                    if ui.add(button).clicked() {
                        self.capture = Some(action);
                        self.keys_note.clear();
                    }
                    let keys = self.keymap.get(action);
                    if ui.add_enabled(keys.is_some(), egui::Button::new("Clear")).clicked() {
                        self.assign(action, None);
                    }
                    let default = action.default_keys();
                    if ui.add_enabled(keys != Some(default), egui::Button::new("Reset")).clicked() {
                        self.assign(action, Some(default));
                    }
                    ui.end_row();
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                let changed = self.keymap != Keymap::default();
                if ui.add_enabled(changed, egui::Button::new("Reset all")).clicked() {
                    self.keymap = Keymap::default();
                    self.keys_note.clear();
                }
                let note = if self.capture.is_some() && self.keys_note.is_empty() {
                    "Escape or a click cancels"
                } else {
                    &self.keys_note
                };
                ui.label(note);
            });
        });
        self.show_keys = open;
        if !open {
            self.capture = None;
        }
    }

    fn menu(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let mut clicked = None;
            let mut item = |ui: &mut egui::Ui, on: bool, action: Action| {
                let hint = self.keys_text(ui.ctx(), action);
                if ui.add_enabled(on, egui::Button::new(action.title())).on_hover_text(hint).clicked() {
                    clicked = Some(action);
                }
            };
            item(ui, true, Action::Open);
            item(ui, true, Action::Save);
            item(ui, true, Action::Export);
            ui.separator();
            item(ui, self.doc.canvas.can_undo(), Action::Undo);
            item(ui, self.doc.canvas.can_redo(), Action::Redo);
            if let Some(a) = clicked {
                self.run(a);
            }
            ui.separator();
            ui.menu_button("Panels", |ui| {
                for tab in Tab::ALL {
                    let place = self.dock.find_tab(&tab);
                    let mut open = place.is_some();
                    if ui.checkbox(&mut open, tab.title()).changed() {
                        match place {
                            Some(p) => drop(self.dock.remove_tab(p)),
                            None => self.dock.push_to_focused_leaf(tab),
                        }
                    }
                }
                if ui.button("Reset layout").clicked() {
                    self.dock = default_layout();
                    ui.close();
                }
            });
            ui.separator();
            if ui.button("Shortcuts").clicked() {
                self.show_keys = !self.show_keys;
            }
            ui.separator();
            let hint = self.keys_text(ui.ctx(), Action::Lighting);
            ui.checkbox(&mut self.lit, "Lighting").on_hover_text(hint);
        });
    }

    fn brush_panel(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for (tool, action, name) in [
                (Tool::Brush, Action::Brush, "Brush"),
                (Tool::Eraser, Action::Eraser, "Eraser"),
                (Tool::Fill, Action::Fill, "Fill"),
                (Tool::Select, Action::Select, "Select"),
            ] {
                let hint = format!("{} ({})", action.title(), self.keys_text(ui.ctx(), action));
                ui.selectable_value(&mut self.tool, tool, name).on_hover_text(hint);
            }
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.color_edit_button_srgb(&mut self.paint.color);
            let [r, g, b] = self.paint.color;
            ui.label(RichText::new(format!("#{r:02x}{g:02x}{b:02x}")).monospace());
        });
        ui.add_space(6.0);
        match self.tool {
            Tool::Select => self.select_options(ui),
            Tool::Fill => {
                ui.label("Fill");
                for (region, name) in Region::ALL {
                    ui.radio_value(&mut self.region, region, name);
                }
            }
            Tool::Brush | Tool::Eraser => self.brush_options(ui),
        }
        if self.tool != Tool::Select {
            ui.label("Opacity");
            ui.add(egui::Slider::new(&mut self.paint.opacity, 0.01..=1.0).fixed_decimals(2));
        }
        ui.separator();
        self.selection_section(ui);
        ui.separator();
        self.palette_section(ui);
        ui.separator();
        ui.label("Texture size");
        let current = self.doc.canvas.resolution;
        let mut resolution = current;
        egui::ComboBox::from_id_salt("resolution").selected_text(resolution.to_string()).show_ui(ui, |ui| {
            for r in [512, 1024, 2048, 4096] {
                ui.selectable_value(&mut resolution, r, r.to_string());
            }
        });
        if resolution != current {
            self.set_resolution(resolution);
        }
        ui.add_space(8.0);
        ui.collapsing("Controls", |ui| {
            let mut text =
                String::from("Middle mouse, Alt + left: orbit (pan in 2D)\nShift + middle: pan\nWheel: zoom");
            for a in Action::all() {
                text += &format!("\n{}: {}", self.keys_text(ui.ctx(), a), a.title().to_lowercase());
            }
            ui.label(RichText::new(text).weak())
        });
    }

    fn brush_options(&mut self, ui: &mut egui::Ui) {
        ui.label("Brushes");
        ui.horizontal_wrapped(|ui| {
            for (name, tip, hardness, grain, grain_scale) in BRUSHES {
                let p = &self.paint;
                let on = p.tip == tip && p.hardness == hardness && p.grain == grain && p.grain_scale == grain_scale;
                if ui.selectable_label(on, name).clicked() {
                    self.paint = Paint { tip, hardness, grain, grain_scale, ..self.paint };
                }
            }
        });
        ui.add_space(4.0);
        ui.label("Size");
        ui.add(egui::Slider::new(&mut self.radius_px, RADIUS).logarithmic(true).fixed_decimals(0));
        ui.horizontal(|ui| {
            ui.label("Tip");
            ui.selectable_value(&mut self.paint.tip, Tip::Round, "Round");
            ui.selectable_value(&mut self.paint.tip, Tip::Square, "Square")
                .on_hover_text("Faces the camera in the 3D view");
        });
        ui.label("Hardness");
        ui.add(egui::Slider::new(&mut self.paint.hardness, 0.0..=1.0).fixed_decimals(2));
        ui.label("Grain").on_hover_text("Breaks the dab into grain, like chalk or spray");
        ui.add(egui::Slider::new(&mut self.paint.grain, 0.0..=0.9).fixed_decimals(2));
        if self.paint.grain > 0.0 {
            ui.label("Grain size");
            ui.add(egui::Slider::new(&mut self.paint.grain_scale, 0.02..=1.0).logarithmic(true).fixed_decimals(2));
        }
    }

    fn select_options(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.select_mode, SelectMode::Pick, "Click / box")
                .on_hover_text("A click takes the region under the cursor, a drag draws a box");
            ui.selectable_value(&mut self.select_mode, SelectMode::Brush, "Brush")
                .on_hover_text("Paint the selection with a circle");
        });
        ui.add_space(4.0);
        ui.label("Select by");
        for (region, name) in Region::ALL {
            ui.radio_value(&mut self.region, region, name);
        }
        if self.select_mode == SelectMode::Brush {
            ui.label("Size");
            ui.add(egui::Slider::new(&mut self.radius_px, RADIUS).logarithmic(true).fixed_decimals(0));
        }
        ui.checkbox(&mut self.through, "Through the model")
            .on_hover_text("Box and brush in the 3D view also take faces hidden behind others");
        let mut wire = self.wire_mode != WireMode::Off;
        let hint = self.keys_text(ui.ctx(), Action::Wireframe);
        if ui.checkbox(&mut wire, "Show wireframe").on_hover_text(hint).changed() {
            self.wire_mode = if wire { WireMode::Select } else { WireMode::Off };
        }
        ui.label(RichText::new("Shift adds, Ctrl removes, a click on nothing clears").weak());
    }

    fn selection_section(&mut self, ui: &mut egui::Ui) {
        let (count, total) = (self.doc.selection.count(), self.doc.mesh.indices.len() / 3);
        ui.label(if count == 0 {
            "Selection: none".to_owned()
        } else {
            format!("Selection: {count} of {total} triangles")
        });
        ui.horizontal(|ui| {
            for (label, action) in
                [("All", Action::SelectAll), ("Invert", Action::InvertSelection), ("Clear", Action::ClearSelection)]
            {
                let hint = format!("{} ({})", action.title(), self.keys_text(ui.ctx(), action));
                let on = action != Action::ClearSelection || count > 0;
                if ui.add_enabled(on, egui::Button::new(label)).on_hover_text(hint).clicked() {
                    self.run(action);
                }
            }
        });
        ui.horizontal(|ui| {
            for (label, action) in [("Grow", Action::GrowSelection), ("Shrink", Action::ShrinkSelection)] {
                let hint = format!("{} ({})", action.title(), self.keys_text(ui.ctx(), action));
                if ui.add_enabled(count > 0, egui::Button::new(label)).on_hover_text(hint).clicked() {
                    self.run(action);
                }
            }
        });
        if count > 0 {
            ui.label(RichText::new("Brush, eraser and fill change only the selection").weak());
        }
    }

    fn palette_section(&mut self, ui: &mut egui::Ui) {
        ui.label("Palette");
        let mut remove = None;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::splat(3.0);
            for (i, &c) in self.palette.colors.iter().enumerate() {
                let (rect, r) = ui.allocate_exact_size(egui::Vec2::splat(20.0), egui::Sense::click());
                ui.painter().rect_filled(rect, 3.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
                if c == self.paint.color {
                    let stroke = (2.0, egui::Color32::WHITE);
                    ui.painter().rect_stroke(rect, 3.0, stroke, egui::StrokeKind::Inside);
                }
                if r.clicked() {
                    self.paint.color = c;
                }
                r.context_menu(|ui| {
                    if ui.button("Remove").clicked() {
                        remove = Some(i);
                        ui.close();
                    }
                });
            }
        });
        if let Some(i) = remove {
            self.palette.colors.remove(i);
        }
        ui.horizontal_wrapped(|ui| {
            let known = self.palette.colors.contains(&self.paint.color);
            if ui.add_enabled(!known, egui::Button::new("Add color")).clicked() {
                self.palette.colors.push(self.paint.color);
            }
            if ui.button("Load").clicked() {
                self.load_palette();
            }
            if ui.add_enabled(!self.palette.colors.is_empty(), egui::Button::new("Save")).clicked() {
                let name = format!("{}.hex", self.palette.name);
                if let Some(f) = rfd::FileDialog::new().add_filter("HEX", &["hex"]).set_file_name(name).save_file() {
                    self.status = match std::fs::write(&f, palette::to_hex(&self.palette)) {
                        Ok(()) => format!("Saved {}", f.display()),
                        Err(e) => format!("Cannot save the palette: {e}"),
                    };
                }
            }
        });
    }

    fn load_palette(&mut self) {
        let Some(f) = rfd::FileDialog::new().add_filter("Palette", &["hex", "gpl"]).pick_file() else { return };
        let name = f.file_stem().unwrap_or_default().to_string_lossy();
        let gpl = f.extension().is_some_and(|e| e.eq_ignore_ascii_case("gpl"));
        let parse = if gpl { palette::parse_gpl } else { palette::parse_hex };
        let loaded = std::fs::read(&f)
            .map_err(|e| e.to_string())
            .and_then(|bytes| parse(&name, &String::from_utf8_lossy(&bytes)));
        match loaded {
            Ok(p) => self.palette = p,
            Err(e) => self.status = format!("Cannot load the palette: {e}"),
        }
    }

    fn layers_panel(&mut self, ui: &mut egui::Ui) {
        let active = self.doc.canvas.active();
        let count = self.doc.canvas.layers().len();
        let (id, info, has_mask) = {
            let l = &self.doc.canvas.layers()[active];
            (l.id, l.info.clone(), l.has_mask())
        };

        // Settings of the active layer
        let mut new = info.clone();
        ui.add_space(4.0);
        ui.add(egui::TextEdit::singleline(&mut new.name).desired_width(f32::INFINITY));
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("blend").width(90.0).selected_text(new.blend.name()).show_ui(ui, |ui| {
                for (blend, name) in Blend::ALL {
                    ui.selectable_value(&mut new.blend, blend, name);
                }
            });
            ui.spacing_mut().slider_width = (ui.available_width() - 50.0).max(30.0);
            ui.add(egui::Slider::new(&mut new.opacity, 0.0..=1.0).fixed_decimals(2));
        });
        if new != info {
            self.old_info.get_or_insert((id, info));
            self.doc.canvas.set_info(&self.gpu, active, new);
            self.doc.dirty = true;
        }
        let busy = ui.input(|i| i.pointer.any_down()) || ui.ctx().egui_wants_keyboard_input();
        if self.old_info.is_some() && !busy {
            self.finish_edits();
        }

        // Mask
        ui.horizontal_wrapped(|ui| {
            if has_mask {
                let target = self.doc.canvas.target();
                for (t, name) in [(Target::Color, "Color"), (Target::Mask, "Mask")] {
                    if ui.selectable_label(target == t, name).clicked() {
                        self.finish_edits();
                        self.doc.canvas.select(&self.gpu, active, t);
                    }
                }
                if ui.button("Remove mask").clicked() {
                    self.edit_layers(|c, gpu| c.remove_mask(gpu));
                }
            } else {
                ui.menu_button("Add mask", |ui| {
                    for (reveal, name) in [(true, "Show all"), (false, "Hide all")] {
                        if ui.button(name).clicked() {
                            self.edit_layers(|c, gpu| c.add_mask(gpu, reveal));
                            ui.close();
                        }
                    }
                });
            }
        });

        ui.horizontal_wrapped(|ui| {
            if ui.button("New").clicked() {
                self.edit_layers(|c, gpu| c.add_layer(gpu));
            }
            if ui.button("Copy").on_hover_text("Duplicate the layer").clicked() {
                self.edit_layers(|c, gpu| c.duplicate_layer(gpu));
            }
            if ui.add_enabled(active > 0, egui::Button::new("Merge")).on_hover_text("Merge down").clicked() {
                self.edit_layers(|c, gpu| c.merge_down(gpu));
            }
            if ui.add_enabled(count > 1, egui::Button::new("Delete")).clicked() {
                self.edit_layers(|c, gpu| c.delete_layer(gpu));
            }
        });
        ui.separator();

        // List, top layer first. Rows are dragged to reorder.
        let mut rows = Vec::new();
        let mut select = None;
        let mut toggle = None;
        let mut dragged = None;
        let mut dropped = None;
        for (i, l) in self.doc.canvas.layers().iter().enumerate().rev() {
            ui.push_id(l.id, |ui| {
                ui.horizontal(|ui| {
                    let mut visible = l.info.visible;
                    if ui.checkbox(&mut visible, "").on_hover_text("Visible").changed() {
                        toggle = Some(i);
                    }
                    let text = if l.has_mask() { format!("{}  [mask]", l.info.name) } else { l.info.name.clone() };
                    let button = egui::Button::selectable(i == self.doc.canvas.active(), text)
                        .sense(egui::Sense::click_and_drag())
                        .truncate()
                        .min_size(egui::vec2(ui.available_width(), 24.0));
                    let r = ui.add(button);
                    if r.clicked() {
                        select = Some(i);
                    }
                    if r.dragged() {
                        dragged = Some(i);
                    }
                    if r.drag_stopped() {
                        dropped = Some(i);
                    }
                    rows.push((i, r.rect));
                });
            });
        }
        if let (Some(from), Some(p)) = (dragged.or(dropped), ui.input(|i| i.pointer.latest_pos())) {
            let distance = |r: &egui::Rect| (r.center().y - p.y).abs();
            if let Some(&(to, rect)) = rows.iter().min_by(|a, b| distance(&a.1).total_cmp(&distance(&b.1))) {
                if dropped.is_some() {
                    if from != to {
                        self.edit_layers(|c, gpu| c.move_layer(gpu, from, to));
                    }
                } else if from != to {
                    let edge = if to > from { rect.top() } else { rect.bottom() };
                    ui.painter().hline(rect.x_range(), edge, (2.0, ui.visuals().selection.stroke.color));
                }
            }
        }
        if let Some(i) = toggle {
            self.finish_edits();
            let l = &self.doc.canvas.layers()[i];
            let (id, old) = (l.id, l.info.clone());
            let new = LayerInfo { visible: !old.visible, ..old.clone() };
            self.doc.canvas.set_info(&self.gpu, i, new);
            self.doc.canvas.commit_info(id, old);
            self.doc.dirty = true;
        }
        if let Some(i) = select {
            self.finish_edits();
            let target = self.doc.canvas.target();
            self.doc.canvas.select(&self.gpu, i, target);
        }
    }

    /// Brush circle at the cursor, or where F started to change the size.
    fn brush_cursor(&self, ui: &egui::Ui, rect: egui::Rect, response: &egui::Response) {
        if self.tool == Tool::Fill || (self.tool == Tool::Select && self.select_mode == SelectMode::Pick) {
            return;
        }
        let cursor = self.resize_anchor.or(response.hover_pos());
        if let Some(p) = cursor.filter(|_| response.hovered() || self.stroke.is_some() || self.resize_anchor.is_some())
        {
            let painter = ui.painter_at(rect);
            painter.circle_stroke(p, self.radius_px + 1.0, (1.0, egui::Color32::from_black_alpha(140)));
            painter.circle_stroke(p, self.radius_px, (1.0, egui::Color32::WHITE));
        }
    }

    /// Pen pressure and the brush size key. Both views call it.
    fn common_input(&mut self, ui: &egui::Ui, response: &egui::Response, events: &[egui::Event]) {
        for e in events {
            if let egui::Event::Touch { force, .. } = e {
                self.pressure = force.unwrap_or(1.0).clamp(0.05, 1.0);
            }
        }
        if !ui.input(|i| i.any_touches()) {
            self.pressure = 1.0;
        }
        let resize = self.keymap.get(Action::ResizeBrush).filter(|_| self.capture.is_none());
        let (resizing, motion, pointer) = ui.input(|i| {
            (
                resize.is_some_and(|k| i.key_down(k.logical_key) && keymap::shortcut(i.modifiers, k.logical_key) == k),
                i.pointer.delta(),
                i.pointer.latest_pos(),
            )
        });
        if !resizing || ui.ctx().egui_wants_keyboard_input() || self.stroke.is_some() {
            self.resize_anchor = None;
        } else if response.hovered() {
            self.resize_anchor = self.resize_anchor.or(pointer);
            self.radius_px += motion.x * 0.5;
        }
        self.radius_px = self.radius_px.clamp(*RADIUS.start(), *RADIUS.end());
    }

    /// Shows a GPU target in `rect`. Makes a new one when the panel size changes.
    fn view_pixels(ui: &egui::Ui, rect: egui::Rect) -> UVec2 {
        let ppp = ui.ctx().pixels_per_point();
        UVec2::new((rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32)
    }

    fn view_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let hint = self.keys_text(ui.ctx(), Action::Wireframe);
            ui.label("Wireframe").on_hover_text(hint);
            let name = WireMode::ALL.iter().find(|m| m.0 == self.wire_mode).map_or("", |m| m.1);
            egui::ComboBox::from_id_salt("wire").selected_text(name).show_ui(ui, |ui| {
                for (mode, name) in WireMode::ALL {
                    ui.selectable_value(&mut self.wire_mode, mode, name);
                }
            });
        });
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let pixels = Self::view_pixels(ui, rect);
        if pixels.min_element() == 0 {
            return;
        }
        if self.viewport.size() != pixels {
            self.viewport = Viewport::new(&self.gpu, pixels);
            self.render_state.renderer.write().update_egui_texture_from_wgpu_texture(
                &self.gpu.device,
                &self.viewport.texture_view(),
                wgpu::FilterMode::Linear,
                self.view_id,
            );
        }
        self.view_input(ui, &response, rect);

        let ppp = ui.ctx().pixels_per_point();
        let mut overlay = Vec::new();
        if self.wire_shown() {
            overlay.push(LineDraw { lines: &self.doc.wire3d, color: WIRE, width: ppp });
        }
        overlay.push(LineDraw { lines: &self.doc.marks.inner, color: SELECTED_EDGES, width: 1.5 * ppp });
        overlay.push(LineDraw { lines: &self.doc.marks.outline, color: SELECTED, width: 3.0 * ppp });
        if let Some(h) = &self.hover {
            overlay.push(LineDraw { lines: &h.marks.outline, color: HOVERED, width: 2.0 * ppp });
        }
        self.viewport.render(&self.gpu, &self.doc.canvas, &self.camera, self.lit, &overlay);
        let full = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));
        ui.painter().image(self.view_id, rect, full, egui::Color32::WHITE);
        self.brush_cursor(ui, rect, &response);
        self.select_box(ui, Pane::Surface, rect);
    }

    fn view_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: egui::Rect) {
        let local = |p: egui::Pos2| Vec2::new(p.x - rect.min.x, p.y - rect.min.y);
        let size = Vec2::new(rect.width(), rect.height());
        let (modifiers, scroll, events) = ui.input(|i| (i.modifiers, i.smooth_scroll_delta().y, i.events.clone()));
        self.common_input(ui, response, &events);

        // Navigation
        let drag = Vec2::new(response.drag_delta().x, response.drag_delta().y);
        if response.dragged_by(PointerButton::Middle) {
            if modifiers.shift {
                self.camera.pan(drag, size.y);
            } else {
                self.camera.orbit(drag);
            }
        } else if response.dragged_by(PointerButton::Primary) && self.stroke.is_none() && modifiers.alt {
            self.camera.orbit(drag);
        }
        if response.hovered() && scroll != 0.0 {
            self.camera.zoom(scroll / 50.0, self.doc.radius);
        }
        if let Some(p) = response.hover_pos().filter(|_| self.pick) {
            let hit = self.doc.mesh.raycast(self.camera.eye(), self.camera.ray(local(p), size));
            let color = hit.and_then(|h| self.doc.canvas.pick(&self.gpu, self.doc.mesh.hit_uv(&h)));
            self.paint.color = color.unwrap_or(self.paint.color);
        }
        self.hover_input(Pane::Surface, rect, response);

        // Painting: use every cursor event of the frame, so fast curves stay smooth.
        let mut segments = Vec::new();
        let mut finish = false;
        for e in &events {
            if self.tool == Tool::Select {
                let press = matches!(*e, egui::Event::PointerButton { pressed: true, button: PointerButton::Primary, modifiers, .. }
                    if self.may_start(response, modifiers));
                self.select_input(Pane::Surface, rect, e, press);
                continue;
            }
            let pos = match *e {
                egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers }
                    if self.may_start(response, modifiers) =>
                {
                    if self.tool == Tool::Fill {
                        let hit = self.doc.mesh.raycast(self.camera.eye(), self.camera.ray(local(pos), size));
                        if let Some(h) = hit {
                            self.fill(h.triangle);
                        }
                        continue;
                    }
                    self.finish_edits();
                    self.stroke = Some(Painting::Surface(Stroke::default()));
                    pos
                }
                egui::Event::PointerButton { button: PointerButton::Primary, pressed: false, .. } => {
                    finish = matches!(self.stroke, Some(Painting::Surface(_)));
                    continue;
                }
                egui::Event::PointerMoved(pos) => pos,
                _ => continue,
            };
            if let Some(Painting::Surface(stroke)) = self.stroke.as_mut().filter(|_| !finish) {
                let radius = self.radius_px * self.pressure;
                segments.extend(stroke.move_to(&self.doc.mesh, &self.camera, local(pos), size, radius));
            }
        }
        if !segments.is_empty() {
            self.doc.canvas.paint(&self.gpu, &segments, &Paint { mode: self.paint_mode(), ..self.paint });
        }
        let released = !ui.input(|i| i.pointer.primary_down());
        if matches!(self.stroke, Some(Painting::Surface(_))) && (finish || released) {
            self.end_stroke();
        }
    }

    /// Whether a press in this view starts a stroke or a fill.
    fn may_start(&mut self, response: &egui::Response, modifiers: egui::Modifiers) -> bool {
        if !response.contains_pointer() || modifiers.alt || self.resize_anchor.is_some() {
            return false;
        }
        if self.tool != Tool::Select && !self.doc.canvas.layers()[self.doc.canvas.active()].info.visible {
            self.status = "The active layer is hidden".into();
            return false;
        }
        true
    }

    fn paint_mode(&self) -> PaintMode {
        if self.tool == Tool::Eraser {
            PaintMode::Erase
        } else {
            PaintMode::Paint
        }
    }

    fn flat_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_wire, "UV wireframe");
            if ui.button("Frame").on_hover_text("Fit the texture into the view").clicked() {
                self.view2d.zoom = 0.0;
            }
        });
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let pixels = Self::view_pixels(ui, rect);
        if pixels.min_element() == 0 {
            return;
        }
        if self.flat.size() != pixels {
            self.flat = FlatView::new(&self.gpu, pixels);
            self.render_state.renderer.write().update_egui_texture_from_wgpu_texture(
                &self.gpu.device,
                &self.flat.texture_view(),
                wgpu::FilterMode::Nearest,
                self.flat_id,
            );
        }
        let size = Vec2::new(rect.width(), rect.height());
        if self.view2d.zoom <= 0.0 {
            self.view2d.frame(size);
        }
        self.flat_input(ui, &response, rect);

        let ppp = ui.ctx().pixels_per_point();
        let origin = self.view2d.to_screen(Vec2::ZERO, size) * ppp;
        let wire = self.doc.wire.as_ref().filter(|_| self.show_wire);
        let mut overlay = vec![LineDraw { lines: &self.doc.marks.uv_outline, color: SELECTED, width: 3.0 * ppp }];
        if let Some(h) = &self.hover {
            overlay.push(LineDraw { lines: &h.marks.uv_outline, color: HOVERED, width: 2.0 * ppp });
        }
        self.flat.render(&self.gpu, &self.doc.canvas, wire, origin, self.view2d.zoom * ppp, &overlay);
        let full = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));
        ui.painter().image(self.flat_id, rect, full, egui::Color32::WHITE);
        self.brush_cursor(ui, rect, &response);
        self.select_box(ui, Pane::Flat, rect);
    }

    fn flat_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: egui::Rect) {
        let size = Vec2::new(rect.width(), rect.height());
        let (modifiers, scroll, events) = ui.input(|i| (i.modifiers, i.smooth_scroll_delta().y, i.events.clone()));
        self.common_input(ui, response, &events);
        let to_uv = |view: &View2d, p: egui::Pos2| view.to_uv(Vec2::new(p.x - rect.min.x, p.y - rect.min.y), size);

        // Navigation
        let drag = Vec2::new(response.drag_delta().x, response.drag_delta().y);
        let alt_drag = response.dragged_by(PointerButton::Primary) && self.stroke.is_none() && modifiers.alt;
        if response.dragged_by(PointerButton::Middle) || alt_drag {
            self.view2d.pan(drag);
        }
        if let Some(p) = response.hover_pos().filter(|_| scroll != 0.0) {
            self.view2d.zoom_at(Vec2::new(p.x - rect.min.x, p.y - rect.min.y), size, scroll / 50.0);
        }
        if let Some(p) = response.hover_pos().filter(|_| self.pick) {
            let color = self.doc.canvas.pick(&self.gpu, to_uv(&self.view2d, p));
            self.paint.color = color.unwrap_or(self.paint.color);
        }
        self.hover_input(Pane::Flat, rect, response);

        let resolution = self.doc.canvas.resolution as f32;
        let mut segments = Vec::new();
        let mut finish = false;
        for e in &events {
            if self.tool == Tool::Select {
                let press = matches!(*e, egui::Event::PointerButton { pressed: true, button: PointerButton::Primary, modifiers, .. }
                    if self.may_start(response, modifiers));
                self.select_input(Pane::Flat, rect, e, press);
                continue;
            }
            let pos = match *e {
                egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers }
                    if self.may_start(response, modifiers) =>
                {
                    if self.tool == Tool::Fill {
                        if let Some(t) = uv::triangle_at(&self.doc.mesh, to_uv(&self.view2d, pos)) {
                            self.fill(t);
                        }
                        continue;
                    }
                    self.finish_edits();
                    self.stroke = Some(Painting::Flat(FlatStroke::default()));
                    pos
                }
                egui::Event::PointerButton { button: PointerButton::Primary, pressed: false, .. } => {
                    finish = matches!(self.stroke, Some(Painting::Flat(_)));
                    continue;
                }
                egui::Event::PointerMoved(pos) => pos,
                _ => continue,
            };
            let texel = to_uv(&self.view2d, pos) * resolution;
            // The circle on screen and the painted spot have the same size.
            let radius = (self.radius_px * self.pressure * resolution / self.view2d.zoom).max(0.5);
            if let Some(Painting::Flat(stroke)) = self.stroke.as_mut().filter(|_| !finish) {
                segments.extend(stroke.move_to(texel, radius));
            }
        }
        if !segments.is_empty() {
            self.doc.canvas.paint_flat(&self.gpu, &segments, &Paint { mode: self.paint_mode(), ..self.paint });
        }
        let released = !ui.input(|i| i.pointer.primary_down());
        if matches!(self.stroke, Some(Painting::Flat(_))) && (finish || released) {
            self.end_stroke();
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if ctx.input(|i| i.viewport().close_requested()) && !self.may_discard() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_owned()));
        if let Some(path) = dropped {
            if self.may_discard() {
                self.open(&path);
            }
        }
        self.shortcuts(&ctx);
        let title = format!("{}{} - Lowglaze", self.doc.name, if self.doc.dirty { "*" } else { "" });
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
        self.hover_seen = false;
        egui::Panel::top("menu").show(ui, |ui| self.menu(ui));
        egui::Panel::bottom("status").show(ui, |ui| ui.label(RichText::new(&self.status).small()));
        let mut dock = std::mem::replace(&mut self.dock, DockState::new(Vec::new()));
        let style = egui_dock::Style::from_egui(ui.style());
        DockArea::new(&mut dock).style(style).show_inside(ui, &mut Tabs(self));
        self.dock = dock;
        if !self.hover_seen {
            self.hover = None;
        }
        // A press whose view went away before the release.
        if !ctx.input(|i| i.pointer.primary_down()) && !ctx.input(|i| i.pointer.any_released()) {
            self.selecting = None;
        }
        self.keys_window(&ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, LAYOUT_KEY, &self.dock);
        eframe::set_value(storage, "keys", &self.keymap.to_settings());
        storage.set_string("palette", palette::to_hex(&self.palette));
    }
}

struct Tabs<'a>(&'a mut App);

impl egui_dock::TabViewer for Tabs<'_> {
    type Tab = Tab;

    fn id(&mut self, tab: &mut Tab) -> egui::Id {
        egui::Id::unique(tab.title())
    }

    fn title(&mut self, tab: &mut Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Tab) {
        match tab {
            Tab::View => self.0.view_panel(ui),
            Tab::Brush => self.0.brush_panel(ui),
            Tab::Flat => self.0.flat_panel(ui),
            Tab::Layers => self.0.layers_panel(ui),
        }
    }

    fn scroll_bars(&self, tab: &Tab) -> [bool; 2] {
        [false, matches!(tab, Tab::Brush | Tab::Layers)]
    }
}
