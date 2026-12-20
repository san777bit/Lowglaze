//! Project file: a zip with `project.ron`, the mesh and one PNG per layer texture.
use crate::{
    layers::{LayerImage, LayerInfo},
    mesh::Mesh,
};
use anyhow::{bail, ensure, Context, Result};
use glam::{Vec2, Vec3};
use image::{ImageFormat, RgbaImage};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufWriter, Cursor, Read, Write},
    path::Path,
};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipArchive, ZipWriter};

pub const EXTENSION: &str = "lowglaze";
const VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
struct Header {
    version: u32,
    name: String,
    resolution: u32,
    active: usize,
    vertices: usize,
    indices: usize,
    layers: Vec<LayerEntry>,
}

#[derive(Serialize, Deserialize)]
struct LayerEntry {
    info: LayerInfo,
    mask: bool,
}

pub struct Project {
    pub name: String,
    pub resolution: u32,
    pub active: usize,
    pub layers: Vec<LayerImage>,
    pub mesh: Mesh,
}

/// Borrowed content of a project to save.
pub struct Content<'a> {
    pub name: &'a str,
    pub resolution: u32,
    pub active: usize,
    pub layers: &'a [LayerImage],
    pub mesh: &'a Mesh,
}

/// Writes next to the target first, so a failed save never damages the old file.
pub fn save(path: &Path, content: &Content) -> Result<()> {
    let temp = path.with_extension("lowglaze.tmp");
    let result = write(&temp, content).and_then(|()| Ok(std::fs::rename(&temp, path)?));
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result.with_context(|| format!("Cannot save {}", path.display()))
}

fn write(path: &Path, c: &Content) -> Result<()> {
    let header = Header {
        version: VERSION,
        name: c.name.into(),
        resolution: c.resolution,
        active: c.active,
        vertices: c.mesh.positions.len(),
        indices: c.mesh.indices.len(),
        layers: c.layers.iter().map(|l| LayerEntry { info: l.info.clone(), mask: l.mask.is_some() }).collect(),
    };
    let mut zip = ZipWriter::new(BufWriter::new(File::create(path)?));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    zip.start_file("project.ron", options)?;
    zip.write_all(ron::ser::to_string_pretty(&header, Default::default())?.as_bytes())?;
    zip.start_file("mesh.bin", options)?;
    zip.write_all(bytemuck::cast_slice(&c.mesh.positions))?;
    zip.write_all(bytemuck::cast_slice(&c.mesh.normals))?;
    zip.write_all(bytemuck::cast_slice(&c.mesh.uvs))?;
    zip.write_all(bytemuck::cast_slice(&c.mesh.indices))?;
    for (i, l) in c.layers.iter().enumerate() {
        for (kind, image) in [("color", Some(&l.color)), ("mask", l.mask.as_ref())] {
            let Some(image) = image else { continue };
            let mut png = Cursor::new(Vec::new());
            image.write_to(&mut png, ImageFormat::Png)?;
            zip.start_file(format!("layers/{i}_{kind}.png"), options)?;
            zip.write_all(png.get_ref())?;
        }
    }
    zip.finish()?.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    Ok(())
}

pub fn load(path: &Path) -> Result<Project> {
    read(path).with_context(|| format!("Cannot open {}", path.display()))
}

fn read(path: &Path) -> Result<Project> {
    let mut zip = ZipArchive::new(File::open(path)?).context("Not a Lowglaze project")?;
    let mut entry = |name: &str| -> Result<Vec<u8>> {
        let mut data = Vec::new();
        zip.by_name(name).with_context(|| format!("{name} is missing"))?.read_to_end(&mut data)?;
        Ok(data)
    };
    let header: Header = ron::de::from_bytes(&entry("project.ron")?)?;
    if header.version > VERSION {
        bail!("The project was saved by a newer version of Lowglaze");
    }
    ensure!([512, 1024, 2048, 4096].contains(&header.resolution), "Bad texture size");
    ensure!(!header.layers.is_empty(), "The project has no layers");

    let data = entry("mesh.bin")?;
    let vertex = (size_of::<Vec3>() * 2 + size_of::<Vec2>()) as u64;
    let expected = (header.vertices as u64).checked_mul(vertex).zip((header.indices as u64).checked_mul(4));
    ensure!(expected.and_then(|(v, i)| v.checked_add(i)) == Some(data.len() as u64), "The mesh is damaged");
    let (positions, rest) = data.split_at(header.vertices * size_of::<Vec3>());
    let (normals, rest) = rest.split_at(header.vertices * size_of::<Vec3>());
    let (uvs, indices) = rest.split_at(header.vertices * size_of::<Vec2>());
    let indices: Vec<u32> = bytemuck::pod_collect_to_vec(indices);
    let valid = indices.len().is_multiple_of(3) && indices.iter().all(|&i| (i as usize) < header.vertices);
    ensure!(valid, "The mesh is damaged");
    let mesh = Mesh::new(
        bytemuck::pod_collect_to_vec(positions),
        bytemuck::pod_collect_to_vec(normals),
        bytemuck::pod_collect_to_vec(uvs),
        indices,
    );

    let mut layers = Vec::new();
    for (i, l) in header.layers.into_iter().enumerate() {
        let mut image = |kind: &str| -> Result<RgbaImage> {
            let png = entry(&format!("layers/{i}_{kind}.png"))?;
            Ok(image::load_from_memory_with_format(&png, ImageFormat::Png)?.into_rgba8())
        };
        let color = image("color")?;
        let mask = if l.mask { Some(image("mask")?) } else { None };
        layers.push(LayerImage { color, mask, info: l.info });
    }
    Ok(Project { name: header.name, resolution: header.resolution, active: header.active, layers, mesh })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{layers::Blend, primitives::cube};
    use image::Rgba;

    #[test]
    fn round_trip_and_damage() {
        let dir = std::env::temp_dir().join(format!("lowglaze-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.lowglaze");
        let mesh = Mesh::from(cube(2.0));
        let image = |c| RgbaImage::from_pixel(512, 512, Rgba(c));
        let info = LayerInfo { name: "Тень".into(), visible: false, opacity: 0.4, blend: Blend::Multiply };
        let layers = [
            LayerImage { info: LayerInfo::new("Base"), color: image([1, 2, 3, 255]), mask: None },
            LayerImage { info: info.clone(), color: image([9, 8, 7, 60]), mask: Some(image([50, 50, 50, 255])) },
        ];
        let content = Content { name: "cube", resolution: 512, active: 1, layers: &layers, mesh: &mesh };
        save(&path, &content).unwrap();
        save(&path, &content).unwrap(); // replaces the first file
        let p = load(&path).unwrap();
        assert_eq!((p.name.as_str(), p.active, p.resolution, p.layers.len()), ("cube", 1, 512, 2));
        assert_eq!(p.layers[1].info, info);
        assert!(p.layers[1].color == layers[1].color && p.layers[1].mask == layers[1].mask);
        assert_eq!((p.mesh.positions, p.mesh.uvs, p.mesh.indices), (mesh.positions, mesh.uvs, mesh.indices));

        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(load(&path).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "temporary file left behind");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
