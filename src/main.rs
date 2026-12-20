#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Lowglaze")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([640.0, 400.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    let file = std::env::args_os().nth(1).map(Into::into);
    eframe::run_native("lowglaze", options, Box::new(|cc| Ok(Box::new(lowglaze::app::App::new(cc, file)?))))
}
