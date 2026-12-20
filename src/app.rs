//! Window, panels and input.
use crate::{
    camera::Camera,
    gpu::{Brush, Canvas, Gpu, Viewport},
    mesh::{self, Mesh},
    primitives,
    stroke::Stroke,
};
use anyhow::{Context as _, Result};
use eframe::{
    egui::{self, Key, KeyboardShortcut, Modifiers, PointerButton, RichText},
    egui_wgpu::RenderState,
};
use egui_dock::{DockArea, DockState, NodeIndex};
use glam::{UVec2, Vec2, Vec3};
use std::path::{Path, PathBuf};

const OPEN: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::O);
const EXPORT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::E);
const UNDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Z);
const REDO: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z);
const RADIUS: std::ops::RangeInclusive<f32> = 1.0..=500.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
enum Tab {
    View,
    Brush,
    Texture,
}

impl Tab {
    const ALL: [Self; 3] = [Self::View, Self::Brush, Self::Texture];

    fn title(self) -> &'static str {
        match self {
            Self::View => "3D view",
            Self::Brush => "Brush",
            Self::Texture => "Texture",
        }
    }
}

fn default_layout() -> DockState<Tab> {
    let mut dock = DockState::new(vec![Tab::View]);
    let tree = dock.main_surface_mut();
    let [center, _] = tree.split_left(NodeIndex::root(), 0.18, vec![Tab::Brush]);
    tree.split_right(center, 0.72, vec![Tab::Texture]);
    dock
}

struct Document {
    name: String,
    mesh: Mesh,
    canvas: Canvas,
    center: Vec3,
    radius: f32,
    /// Painted since the last export.
    dirty: bool,
}

impl Document {
    fn new(gpu: &Gpu, name: String, mesh: Mesh, resolution: u32, image: Option<&image::RgbaImage>) -> Self {
        let b = mesh.bounds();
        Self {
            name,
            canvas: Canvas::new(gpu, &mesh, resolution, image),
            mesh,
            center: b.center(),
            radius: (b.max - b.min).length() * 0.5,
            dirty: false,
        }
    }
}

pub struct App {
    gpu: Gpu,
    render_state: RenderState,
    viewport: Viewport,
    view_id: egui::TextureId,
    canvas_id: egui::TextureId,
    doc: Document,
    camera: Camera,
    brush: Brush,
    radius_px: f32,
    lit: bool,
    resolution: u32,
    stroke: Option<Stroke>,
    /// Pen pressure, 1 for a mouse.
    pressure: f32,
    /// Where the brush circle stays while F changes its size.
    resize_anchor: Option<egui::Pos2>,
    dock: DockState<Tab>,
    status: String,
}

impl App {
    pub fn new(cc: &eframe::CreationContext, file: Option<PathBuf>) -> Result<Self> {
        let rs = cc.wgpu_render_state.clone().context("wgpu is not available")?;
        let gpu = Gpu::new(rs.device.clone(), rs.queue.clone());
        let resolution = 2048;
        let mesh = Mesh::from(primitives::cube(2.0));
        let doc = Document::new(&gpu, "Cube".into(), mesh, resolution, None);
        let viewport = Viewport::new(&gpu, UVec2::splat(64));
        let filter = wgpu::FilterMode::Linear;
        let (view_id, canvas_id) = {
            let mut r = rs.renderer.write();
            (
                r.register_native_texture(&gpu.device, &viewport.texture_view(), filter),
                r.register_native_texture(&gpu.device, &doc.canvas.texture_view(), filter),
            )
        };
        let dock = cc.storage.and_then(|s| eframe::get_value(s, "layout")).unwrap_or_else(default_layout);
        let mut app = Self {
            status: format!("Open a GLB file or paint the cube. GPU: {}", rs.adapter.get_info().name),
            gpu,
            render_state: rs,
            viewport,
            view_id,
            canvas_id,
            doc,
            camera: Camera::default(),
            brush: Brush { color: [214, 92, 58], opacity: 1.0, hardness: 0.6 },
            radius_px: 40.0,
            lit: true,
            resolution,
            stroke: None,
            pressure: 1.0,
            resize_anchor: None,
            dock,
        };
        app.frame_model();
        if let Some(f) = file {
            app.open(&f);
        }
        Ok(app)
    }

    fn frame_model(&mut self) {
        self.camera.frame(self.doc.center, self.doc.radius);
    }

    fn set_document(&mut self, doc: Document) {
        self.stroke = None;
        self.doc = doc;
        self.render_state.renderer.write().update_egui_texture_from_wgpu_texture(
            &self.gpu.device,
            &self.doc.canvas.texture_view(),
            wgpu::FilterMode::Linear,
            self.canvas_id,
        );
    }

    fn may_discard(&self) -> bool {
        !self.doc.dirty
            || rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Warning)
                .set_title("Lowglaze")
                .set_description("The painted texture is not exported. Discard it?")
                .set_buttons(rfd::MessageButtons::YesNo)
                .show()
                == rfd::MessageDialogResult::Yes
    }

    fn open(&mut self, path: &Path) {
        match mesh::load(path) {
            Ok(loaded) => {
                let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                let triangles = loaded.mesh.indices.len() / 3;
                let mut status = vec![format!("{name}: {triangles} triangles")];
                status.extend(loaded.warnings);
                let doc = Document::new(&self.gpu, name, loaded.mesh, self.resolution, loaded.base_color.as_ref());
                self.set_document(doc);
                self.frame_model();
                self.status = status.join(". ");
            }
            Err(e) => self.status = format!("{e:#}"),
        }
    }

    fn open_dialog(&mut self) {
        let file = rfd::FileDialog::new().add_filter("glTF", &["glb", "gltf"]).pick_file();
        if let Some(f) = file {
            if self.may_discard() {
                self.open(&f);
            }
        }
    }

    fn export_dialog(&mut self) {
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
            Ok(()) => {
                self.doc.dirty = false;
                format!("Saved {}", f.display())
            }
            Err(e) => format!("Export failed: {e:#}"),
        };
    }

    fn set_resolution(&mut self, resolution: u32) {
        self.end_stroke();
        match self.doc.canvas.read_image(&self.gpu) {
            Ok(image) => {
                self.resolution = resolution;
                let canvas = Canvas::new(&self.gpu, &self.doc.mesh, resolution, Some(&image));
                let mesh = std::mem::replace(&mut self.doc.mesh, Mesh::new(vec![], vec![], vec![], vec![]));
                let doc = Document { canvas, mesh, name: self.doc.name.clone(), ..self.doc };
                self.set_document(doc);
            }
            Err(e) => self.status = format!("Cannot resize the texture: {e:#}"),
        }
    }

    fn undo(&mut self) {
        self.end_stroke();
        self.doc.canvas.undo(&self.gpu);
    }

    fn redo(&mut self) {
        self.end_stroke();
        self.doc.canvas.redo(&self.gpu);
    }

    fn end_stroke(&mut self) {
        if self.stroke.take().is_some() && self.doc.canvas.end_stroke(&self.gpu) {
            self.doc.dirty = true;
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        // Longer shortcuts first: Ctrl+Z would also accept Ctrl+Shift+Z.
        if ctx.input_mut(|i| i.consume_shortcut(&REDO)) {
            self.redo();
        }
        if ctx.input_mut(|i| i.consume_shortcut(&UNDO)) {
            self.undo();
        }
        if ctx.input_mut(|i| i.consume_shortcut(&OPEN)) {
            self.open_dialog();
        }
        if ctx.input_mut(|i| i.consume_shortcut(&EXPORT)) {
            self.export_dialog();
        }
    }

    fn menu(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let item = |ui: &mut egui::Ui, on: bool, text: &str, key: &KeyboardShortcut| {
                let hint = ui.ctx().format_shortcut(key);
                ui.add_enabled(on, egui::Button::new(text)).on_hover_text(hint).clicked()
            };
            if item(ui, true, "Open", &OPEN) {
                self.open_dialog();
            }
            if item(ui, true, "Export PNG", &EXPORT) {
                self.export_dialog();
            }
            ui.separator();
            if item(ui, self.doc.canvas.can_undo(), "Undo", &UNDO) {
                self.undo();
            }
            if item(ui, self.doc.canvas.can_redo(), "Redo", &REDO) {
                self.redo();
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
            ui.checkbox(&mut self.lit, "Lighting").on_hover_text("L");
        });
    }

    fn brush_panel(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.color_edit_button_srgb(&mut self.brush.color);
            let [r, g, b] = self.brush.color;
            ui.label(RichText::new(format!("#{r:02x}{g:02x}{b:02x}")).monospace());
        });
        ui.add_space(8.0);
        ui.label("Size");
        ui.add(egui::Slider::new(&mut self.radius_px, RADIUS).logarithmic(true).fixed_decimals(0));
        ui.label("Hardness");
        ui.add(egui::Slider::new(&mut self.brush.hardness, 0.0..=1.0).fixed_decimals(2));
        ui.label("Opacity");
        ui.add(egui::Slider::new(&mut self.brush.opacity, 0.01..=1.0).fixed_decimals(2));
        ui.add_space(12.0);
        ui.label("Texture size");
        let mut resolution = self.resolution;
        egui::ComboBox::from_id_salt("resolution").selected_text(resolution.to_string()).show_ui(ui, |ui| {
            for r in [512, 1024, 2048, 4096] {
                ui.selectable_value(&mut resolution, r, r.to_string());
            }
        });
        if resolution != self.resolution {
            self.set_resolution(resolution);
        }
        ui.add_space(12.0);
        ui.separator();
        ui.label(
            RichText::new(
                "Middle mouse: orbit\nShift + middle: pan\nWheel: zoom\nAlt + left: orbit\n\
                 Hold F: brush size\n[ ]: brush size\nS: pick color\nHome: frame model\nL: lighting",
            )
            .weak(),
        );
    }

    fn texture_panel(&mut self, ui: &mut egui::Ui) {
        let side = ui.available_size().min_elem().max(1.0);
        ui.centered_and_justified(|ui| ui.image((self.canvas_id, egui::Vec2::splat(side))));
    }

    fn view_panel(&mut self, ui: &mut egui::Ui) {
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let pixels = UVec2::new((rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32);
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

        self.viewport.render(&self.gpu, &self.doc.canvas, &self.camera, self.lit);
        let full = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));
        ui.painter().image(self.view_id, rect, full, egui::Color32::WHITE);

        let cursor = self.resize_anchor.or(response.hover_pos());
        if let Some(p) = cursor.filter(|_| response.hovered() || self.stroke.is_some() || self.resize_anchor.is_some())
        {
            let painter = ui.painter_at(rect);
            painter.circle_stroke(p, self.radius_px + 1.0, (1.0, egui::Color32::from_black_alpha(140)));
            painter.circle_stroke(p, self.radius_px, (1.0, egui::Color32::WHITE));
        }
    }

    fn view_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: egui::Rect) {
        let local = |p: egui::Pos2| Vec2::new(p.x - rect.min.x, p.y - rect.min.y);
        let size = Vec2::new(rect.width(), rect.height());
        let typing = ui.ctx().egui_wants_keyboard_input();
        let (modifiers, scroll, events, motion, key_f, pointer) = ui.input(|i| {
            (
                i.modifiers,
                i.smooth_scroll_delta().y,
                i.events.clone(),
                i.pointer.delta(),
                i.key_down(Key::F),
                i.pointer.latest_pos(),
            )
        });

        for e in &events {
            if let egui::Event::Touch { force, .. } = e {
                self.pressure = force.unwrap_or(1.0).clamp(0.05, 1.0);
            }
        }
        if !ui.input(|i| i.any_touches()) {
            self.pressure = 1.0;
        }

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

        // Keys
        if key_f && !typing && response.hovered() && self.stroke.is_none() {
            self.resize_anchor = self.resize_anchor.or(pointer);
            self.radius_px += motion.x * 0.5;
        } else {
            self.resize_anchor = None;
        }
        if !typing {
            ui.input(|i| {
                if i.key_pressed(Key::OpenBracket) {
                    self.radius_px /= 1.15;
                }
                if i.key_pressed(Key::CloseBracket) {
                    self.radius_px *= 1.15;
                }
                if i.key_pressed(Key::L) {
                    self.lit = !self.lit;
                }
            });
            if ui.input(|i| i.key_pressed(Key::Home)) {
                self.frame_model();
            }
            if let Some(p) = response.hover_pos().filter(|_| ui.input(|i| i.key_pressed(Key::S))) {
                let hit = self.doc.mesh.raycast(self.camera.eye(), self.camera.ray(local(p), size));
                let color = hit.and_then(|h| self.doc.canvas.pick(&self.gpu, self.doc.mesh.hit_uv(&h)));
                self.brush.color = color.unwrap_or(self.brush.color);
            }
        }
        self.radius_px = self.radius_px.clamp(*RADIUS.start(), *RADIUS.end());

        // Painting: use every cursor event of the frame, so fast curves stay smooth.
        let mut segments = Vec::new();
        let mut finish = false;
        for e in &events {
            let pos = match *e {
                egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers }
                    if response.contains_pointer() && !modifiers.alt && self.resize_anchor.is_none() =>
                {
                    self.stroke = Some(Stroke::default());
                    pos
                }
                egui::Event::PointerButton { button: PointerButton::Primary, pressed: false, .. } => {
                    finish = self.stroke.is_some();
                    continue;
                }
                egui::Event::PointerMoved(pos) => pos,
                _ => continue,
            };
            if let Some(stroke) = self.stroke.as_mut().filter(|_| !finish) {
                let radius = self.radius_px * self.pressure;
                segments.extend(stroke.move_to(&self.doc.mesh, &self.camera, local(pos), size, radius));
            }
        }
        if !segments.is_empty() {
            self.doc.canvas.paint(&self.gpu, &segments, &self.brush);
        }
        if finish || (self.stroke.is_some() && !ui.input(|i| i.pointer.primary_down())) {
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
        egui::Panel::top("menu").show(ui, |ui| self.menu(ui));
        egui::Panel::bottom("status").show(ui, |ui| ui.label(RichText::new(&self.status).small()));
        let mut dock = std::mem::replace(&mut self.dock, DockState::new(Vec::new()));
        let style = egui_dock::Style::from_egui(ui.style());
        DockArea::new(&mut dock).style(style).show_inside(ui, &mut Tabs(self));
        self.dock = dock;
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, "layout", &self.dock);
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
            Tab::Texture => self.0.texture_panel(ui),
        }
    }

    fn scroll_bars(&self, tab: &Tab) -> [bool; 2] {
        [false, *tab == Tab::Brush]
    }
}
