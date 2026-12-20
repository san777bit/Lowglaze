//! Layer descriptions shared by the GPU canvas, the project file and the UI.
use image::RgbaImage;
use serde::{Deserialize, Serialize};

/// Numbers match `blend` in composite.wgsl.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Blend {
    #[default]
    Normal = 0,
    Multiply = 1,
    Screen = 2,
    Overlay = 3,
    SoftLight = 4,
    Add = 5,
    Subtract = 6,
    Darken = 7,
    Lighten = 8,
    Color = 9,
}

impl Blend {
    pub const ALL: [(Self, &'static str); 10] = [
        (Self::Normal, "Normal"),
        (Self::Multiply, "Multiply"),
        (Self::Screen, "Screen"),
        (Self::Overlay, "Overlay"),
        (Self::SoftLight, "Soft light"),
        (Self::Add, "Add"),
        (Self::Subtract, "Subtract"),
        (Self::Darken, "Darken"),
        (Self::Lighten, "Lighten"),
        (Self::Color, "Color"),
    ];

    pub fn name(self) -> &'static str {
        Self::ALL[self as usize].1
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerInfo {
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend: Blend,
}

impl LayerInfo {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), visible: true, opacity: 1.0, blend: Blend::Normal }
    }
}

/// A layer with its pixels on the CPU.
pub struct LayerImage {
    pub info: LayerInfo,
    pub color: RgbaImage,
    pub mask: Option<RgbaImage>,
}
