//! Keyboard shortcuts that the user can change.
use eframe::egui::{Key, KeyboardShortcut as Shortcut, Modifiers};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Open,
    Save,
    SaveAs,
    Export,
    Undo,
    Redo,
    Brush,
    Eraser,
    Fill,
    Select,
    ResizeBrush,
    SmallerBrush,
    LargerBrush,
    PickColor,
    FrameModel,
    Lighting,
    SelectAll,
    InvertSelection,
    ClearSelection,
    GrowSelection,
    ShrinkSelection,
    Wireframe,
}

const CTRL: Modifiers = Modifiers::COMMAND;
const CTRL_SHIFT: Modifiers = CTRL.plus(Modifiers::SHIFT);
const NONE: Modifiers = Modifiers::NONE;

/// Action, name in the settings file, title, default keys. Same order as the enum.
const TABLE: [(Action, &str, &str, Modifiers, Key); 22] = [
    (Action::Open, "open", "Open", CTRL, Key::O),
    (Action::Save, "save", "Save", CTRL, Key::S),
    (Action::SaveAs, "save_as", "Save as", CTRL_SHIFT, Key::S),
    (Action::Export, "export", "Export PNG", CTRL, Key::E),
    (Action::Undo, "undo", "Undo", CTRL, Key::Z),
    (Action::Redo, "redo", "Redo", CTRL_SHIFT, Key::Z),
    (Action::Brush, "brush", "Brush", NONE, Key::B),
    (Action::Eraser, "eraser", "Eraser", NONE, Key::E),
    (Action::Fill, "fill", "Fill", NONE, Key::G),
    (Action::Select, "select", "Select faces", NONE, Key::W),
    (Action::ResizeBrush, "resize_brush", "Brush size (hold)", NONE, Key::F),
    (Action::SmallerBrush, "smaller_brush", "Smaller brush", NONE, Key::OpenBracket),
    (Action::LargerBrush, "larger_brush", "Larger brush", NONE, Key::CloseBracket),
    (Action::PickColor, "pick_color", "Pick color", NONE, Key::S),
    (Action::FrameModel, "frame_model", "Frame model", NONE, Key::Home),
    (Action::Lighting, "lighting", "Lighting", NONE, Key::L),
    (Action::SelectAll, "select_all", "Select all", NONE, Key::A),
    (Action::InvertSelection, "invert_selection", "Invert selection", CTRL, Key::I),
    (Action::ClearSelection, "clear_selection", "Clear selection", Modifiers::ALT, Key::A),
    (Action::GrowSelection, "grow_selection", "Grow selection", NONE, Key::Plus),
    (Action::ShrinkSelection, "shrink_selection", "Shrink selection", NONE, Key::Minus),
    (Action::Wireframe, "wireframe", "Wireframe", Modifiers::SHIFT, Key::W),
];

impl Action {
    pub fn all() -> impl Iterator<Item = Self> {
        TABLE.iter().map(|t| t.0)
    }

    pub fn title(self) -> &'static str {
        TABLE[self as usize].2
    }

    pub fn default_keys(self) -> Shortcut {
        let (.., modifiers, key) = TABLE[self as usize];
        Shortcut::new(modifiers, key)
    }
}

/// Keeps only Ctrl (Cmd on a Mac), Shift and Alt, so that shortcuts can be compared.
pub fn shortcut(m: Modifiers, key: Key) -> Shortcut {
    Shortcut::new(Modifiers { alt: m.alt, shift: m.shift, command: m.command, ..NONE }, key)
}

/// Why these keys cannot be assigned.
pub fn reserved(s: &Shortcut) -> Option<&'static str> {
    let m = s.modifiers;
    match s.logical_key {
        Key::Escape | Key::Tab => Some("Escape and Tab are used by the interface"),
        Key::Copy | Key::Cut | Key::Paste => Some("Clipboard keys cannot be assigned"),
        Key::C | Key::X | Key::V if m == CTRL => Some("Clipboard keys cannot be assigned"),
        Key::Plus | Key::Equals | Key::Minus | Key::Num0 if m.command => Some("These keys scale the interface"),
        Key::F4 if m.alt => Some("Alt+F4 closes the window"),
        _ => None,
    }
}

pub fn is_modifier(key: Key) -> bool {
    ["Shift", "Control", "Alt"].iter().any(|n| key.name().starts_with(n))
}

fn to_text(s: &Shortcut) -> String {
    let m = s.modifiers;
    let mut text = String::new();
    for (on, name) in [(m.command, "Ctrl+"), (m.shift, "Shift+"), (m.alt, "Alt+")] {
        if on {
            text += name;
        }
    }
    text + s.logical_key.name()
}

fn from_text(text: &str) -> Option<Shortcut> {
    let mut parts = text.split('+').rev();
    let key = Key::from_name(parts.next()?)?;
    let mut m = NONE;
    for p in parts {
        match p {
            "Ctrl" => m.command = true,
            "Shift" => m.shift = true,
            "Alt" => m.alt = true,
            _ => return None,
        }
    }
    let s = Shortcut::new(m, key);
    (reserved(&s).is_none() && !is_modifier(key)).then_some(s)
}

/// Keys of every action. Two actions never share the same keys.
#[derive(Clone, PartialEq, Debug)]
pub struct Keymap([Option<Shortcut>; TABLE.len()]);

impl Default for Keymap {
    fn default() -> Self {
        Self(TABLE.map(|t| Some(t.0.default_keys())))
    }
}

impl Keymap {
    pub fn get(&self, action: Action) -> Option<Shortcut> {
        self.0[action as usize]
    }

    pub fn find(&self, keys: &Shortcut) -> Option<Action> {
        Action::all().find(|&a| self.get(a).as_ref() == Some(keys))
    }

    /// Returns the action that lost these keys.
    pub fn set(&mut self, action: Action, keys: Option<Shortcut>) -> Option<Action> {
        let loser = keys.and_then(|k| self.find(&k)).filter(|&a| a != action);
        if let Some(a) = loser {
            self.0[a as usize] = None;
        }
        self.0[action as usize] = keys;
        loser
    }

    /// Only the changes, so that new defaults reach old settings. Empty text means no keys.
    pub fn to_settings(&self) -> BTreeMap<String, String> {
        TABLE
            .iter()
            .filter(|t| self.get(t.0) != Some(t.0.default_keys()))
            .map(|t| (t.1.to_owned(), self.get(t.0).as_ref().map(to_text).unwrap_or_default()))
            .collect()
    }

    /// Entries that cannot be read keep their default. The user's keys win over a default.
    pub fn from_settings(settings: &BTreeMap<String, String>) -> Self {
        let mut map = Self::default();
        let changes: Vec<_> = TABLE
            .iter()
            .filter_map(|t| {
                let text = settings.get(t.1)?;
                let keys = if text.is_empty() { None } else { Some(from_text(text)?) };
                Some((t.0, keys))
            })
            .collect();
        // Free the old keys first: a swap must not look like a conflict.
        for (action, _) in &changes {
            map.set(*action, None);
        }
        for (action, keys) in changes {
            map.set(action, keys);
        }
        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_matches_enum_and_defaults_are_valid() {
        for (i, t) in TABLE.iter().enumerate() {
            assert_eq!(t.0 as usize, i);
            let keys = t.0.default_keys();
            assert_eq!(reserved(&keys), None);
            assert_eq!(Keymap::default().find(&keys), Some(t.0));
        }
    }

    #[test]
    fn every_key_survives_text() {
        for &key in Key::ALL {
            for m in [NONE, CTRL_SHIFT, Modifiers::ALT] {
                let s = shortcut(m, key);
                if reserved(&s).is_none() && !is_modifier(key) {
                    assert_eq!(from_text(&to_text(&s)), Some(s));
                }
            }
        }
    }

    #[test]
    fn modifiers_are_exact() {
        let map = Keymap::default();
        let pressed = Modifiers { ctrl: true, command: true, shift: true, ..NONE };
        assert_eq!(map.find(&shortcut(pressed, Key::Z)), Some(Action::Redo));
        assert_eq!(map.find(&shortcut(Modifiers::CTRL | CTRL, Key::Z)), Some(Action::Undo));
        assert_eq!(map.find(&shortcut(Modifiers::ALT, Key::Z)), None);
    }

    #[test]
    fn taken_keys_move_to_the_new_action() {
        let mut map = Keymap::default();
        assert_eq!(map.set(Action::Fill, map.get(Action::Brush)), Some(Action::Brush));
        assert_eq!(map.get(Action::Brush), None);
        assert_eq!(map.set(Action::Fill, map.get(Action::Fill)), None);
        assert_eq!(Keymap::from_settings(&map.to_settings()), map);
    }

    #[test]
    fn swapped_keys_survive_settings() {
        let mut map = Keymap::default();
        map.set(Action::Brush, None);
        map.set(Action::Eraser, Some(Action::Brush.default_keys()));
        map.set(Action::Brush, Some(Action::Eraser.default_keys()));
        assert_eq!(Keymap::from_settings(&map.to_settings()), map);
    }

    #[test]
    fn broken_settings_keep_defaults() {
        let entry = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        let s =
            BTreeMap::from([entry("brush", "Hyper+B"), entry("fill", "Tab"), entry("gone", "Q"), entry("undo", "")]);
        let mut expected = Keymap::default();
        expected.set(Action::Undo, None);
        assert_eq!(Keymap::from_settings(&s), expected);
    }
}
