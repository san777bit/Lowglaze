//! Drives the real app without a window. Needs a graphics card.
use eframe::egui::{Key, Modifiers};
use egui_kittest::{kittest::Queryable, Harness};
use lowglaze::app::App;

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
