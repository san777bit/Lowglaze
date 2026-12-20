//! Drives the real app without a window. Needs a graphics card.
use eframe::egui::{self, Key, Modifiers};
use egui_kittest::{kittest::Queryable, Harness};
use lowglaze::app::App;

/// Two harnesses on the GPU at once crash the process now and then (access violation on Windows).
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn harness() -> Harness<'static, App> {
    let size = eframe::egui::vec2(1280.0, 800.0);
    let builder = Harness::builder().with_size(size).with_accessibility_check(false).wgpu();
    let mut h = builder.build_eframe(|cc| App::new(cc, None).unwrap());
    h.run_steps(3);
    h
}

fn press(h: &mut Harness<App>, m: Modifiers, key: Key) {
    h.key_press_modifiers(m, key);
    h.run_steps(3);
}

fn click(h: &mut Harness<App>, label: &str) {
    h.get_by_label(label).click();
    h.run_steps(3);
}

#[test]
fn reassign_keys_in_the_window() {
    let _gpu = serial();
    let mut h = harness();
    click(&mut h, "Shortcuts");

    // Q is free: the tool key moves to it.
    click(&mut h, "G");
    assert!(h.query_by_label("Press keys").is_some());
    press(&mut h, Modifiers::NONE, Key::Q);
    assert!(h.query_by_label("Press keys").is_none());
    assert!(h.query_by_label("Q").is_some() && h.query_by_label("G").is_none());
    assert!(h.query_by_label("Size").is_some(), "assigning must not run the action");
    press(&mut h, Modifiers::NONE, Key::G);
    assert!(h.query_by_label("Size").is_some(), "the old key must do nothing");
    press(&mut h, Modifiers::NONE, Key::Q);
    assert!(h.query_by_label("Size").is_none(), "the fill tool has no brush size");

    // Keys of another action move over, reserved ones are refused, Escape cancels.
    click(&mut h, "Q");
    press(&mut h, Modifiers::NONE, Key::B);
    assert!(h.query_by_label("Brush has no keys now").is_some());
    click(&mut h, "B");
    press(&mut h, Modifiers::ALT, Key::F4);
    assert!(h.query_by_label("Alt+F4 closes the window").is_some());
    press(&mut h, Modifiers::NONE, Key::Escape);
    assert!(h.query_by_label("Press keys").is_none() && h.query_by_label("B").is_some());

    if let Some(path) = std::env::var_os("LOWGLAZE_SHOT") {
        h.render().unwrap().save(path).unwrap();
    }
    click(&mut h, "Reset all");
    assert!(h.query_by_label("G").is_some() && h.query_by_label("None").is_none());
    press(&mut h, Modifiers::NONE, Key::B);
    assert!(h.query_by_label("Size").is_some());
}

/// A stroke in the 2D view changes the texture, Ctrl+Z takes it back.
#[test]
fn paint_in_the_2d_view() {
    let _gpu = serial();
    let mut h = harness();
    let top = h.get_by_label("UV wireframe").rect();
    let (y, x) = (420.0, top.left() + 60.0);
    let pixel = |h: &mut Harness<App>| h.render().unwrap().get_pixel(x as u32 + 50, y as u32).0;
    let before = pixel(&mut h);
    h.hover_at(egui::pos2(x, y));
    h.run_steps(2);
    h.drag_at(egui::pos2(x, y));
    h.run_steps(2);
    for i in 1..=10 {
        h.hover_at(egui::pos2(x + i as f32 * 10.0, y));
        h.run_steps(1);
    }
    h.drop_at(egui::pos2(x + 100.0, y));
    h.run_steps(3);
    assert_eq!(pixel(&mut h), [214, 92, 58, 255], "brush color");
    if let Some(path) = std::env::var_os("LOWGLAZE_SHOT_2D") {
        h.render().unwrap().save(path).unwrap();
    }
    press(&mut h, Modifiers::COMMAND, Key::Z);
    assert_eq!(pixel(&mut h), before);
}

/// Select one island in the 2D view, then a stroke over two islands changes only the selected one.
#[test]
fn select_limits_painting() {
    let _gpu = serial();
    let mut h = harness();
    let left = h.get_by_label("UV wireframe").rect().left();
    let (y, inside, outside) = (270.0, left + 63.0, left + 183.0);
    let pixel = |h: &mut Harness<App>, x: f32| h.render().unwrap().get_pixel(x as u32, y as u32).0;
    let before = [pixel(&mut h, inside), pixel(&mut h, outside)];

    press(&mut h, Modifiers::NONE, Key::W);
    h.hover_at(egui::pos2(inside, y));
    h.run_steps(2);
    h.drag_at(egui::pos2(inside, y));
    h.drop_at(egui::pos2(inside, y));
    h.run_steps(3);
    assert!(h.query_by_label("Selection: 2 of 12 triangles").is_some());
    assert_eq!([pixel(&mut h, inside), pixel(&mut h, outside)], before, "an outline, no tint");

    press(&mut h, Modifiers::NONE, Key::B);
    h.hover_at(egui::pos2(inside - 20.0, y));
    h.run_steps(2);
    h.drag_at(egui::pos2(inside - 20.0, y));
    h.run_steps(2);
    for i in 1..=12 {
        h.hover_at(egui::pos2(inside - 20.0 + i as f32 * 20.0, y));
        h.run_steps(1);
    }
    h.drop_at(egui::pos2(outside + 20.0, y));
    h.run_steps(3);
    assert!(pixel(&mut h, inside) != before[0], "selected island painted");
    assert_eq!(pixel(&mut h, outside), before[1], "other island untouched");
    if let Some(path) = std::env::var_os("LOWGLAZE_SHOT_SELECT") {
        h.render().unwrap().save(path).unwrap();
    }

    press(&mut h, Modifiers::ALT, Key::A);
    assert!(h.query_by_label("Selection: none").is_some());
}

/// A drag with the select tool draws a box, Grow adds the ring around the selection.
#[test]
fn box_select_and_grow() {
    let _gpu = serial();
    let mut h = harness();
    let left = h.get_by_label("UV wireframe").rect().left();
    press(&mut h, Modifiers::NONE, Key::W);
    // Over the centers of the first two islands.
    let (from, to) = (egui::pos2(left + 30.0, 250.0), egui::pos2(left + 240.0, 340.0));
    h.hover_at(from);
    h.run_steps(2);
    h.drag_at(from);
    h.run_steps(2);
    for i in 1..=8 {
        h.hover_at(from + (to - from) * (i as f32 / 8.0));
        h.run_steps(1);
    }
    h.drop_at(to);
    h.run_steps(3);
    assert!(h.query_by_label("Selection: 4 of 12 triangles").is_some());
    click(&mut h, "Grow");
    assert!(h.query_by_label("Selection: 4 of 12 triangles").is_none(), "grew");
    click(&mut h, "Shrink");
    if let Some(path) = std::env::var_os("LOWGLAZE_SHOT_BOX") {
        h.render().unwrap().save(path).unwrap();
    }
    press(&mut h, Modifiers::ALT, Key::A);
    assert!(h.query_by_label("Selection: none").is_some());
}
