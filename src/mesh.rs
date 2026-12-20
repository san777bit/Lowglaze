//! Mesh data and GLB/glTF loading.
use crate::{
    bvh::{Aabb, Bvh, Hit},
    primitives::Primitive,
};
use anyhow::{bail, Context, Result};
use glam::{Mat3, Mat4, Vec2, Vec3};
use image::{DynamicImage, RgbaImage};
use std::path::Path;

pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
    bvh: Bvh,
}

impl From<Primitive> for Mesh {
    fn from(p: Primitive) -> Self {
        Self::new(p.positions, p.normals, p.uvs, p.indices)
    }
}

impl Mesh {
    pub fn new(positions: Vec<Vec3>, normals: Vec<Vec3>, uvs: Vec<Vec2>, indices: Vec<u32>) -> Self {
        let bvh = Bvh::build(&positions, &indices);
        Self { positions, normals, uvs, indices, bvh }
    }

    pub fn bounds(&self) -> Aabb {
        self.bvh.bounds()
    }

    pub fn raycast(&self, origin: Vec3, dir: Vec3) -> Option<Hit> {
        self.bvh.raycast(&self.positions, &self.indices, origin, dir)
    }

    fn corners<T: Copy>(&self, data: &[T], h: &Hit) -> [T; 3] {
        [0, 1, 2].map(|j| data[self.indices[h.triangle * 3 + j] as usize])
    }

    pub fn hit_position(&self, h: &Hit) -> Vec3 {
        let [a, b, c] = self.corners(&self.positions, h);
        a * (1.0 - h.u - h.v) + b * h.u + c * h.v
    }

    pub fn hit_normal(&self, h: &Hit) -> Vec3 {
        let [a, b, c] = self.corners(&self.normals, h);
        (a * (1.0 - h.u - h.v) + b * h.u + c * h.v).normalize_or_zero()
    }

    pub fn hit_uv(&self, h: &Hit) -> Vec2 {
        let [a, b, c] = self.corners(&self.uvs, h);
        a * (1.0 - h.u - h.v) + b * h.u + c * h.v
    }
}

pub struct Loaded {
    pub mesh: Mesh,
    /// Base color of the first material, if it has a texture.
    pub base_color: Option<RgbaImage>,
    pub warnings: Vec<String>,
}

#[derive(Default)]
struct Builder {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
    materials: Vec<Option<usize>>,
    skipped: usize,
}

pub fn load(path: &Path) -> Result<Loaded> {
    let (doc, buffers, images) = gltf::import(path).with_context(|| format!("Cannot read {}", path.display()))?;
    let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("The file has no scene")?;
    let mut b = Builder::default();
    for node in scene.nodes() {
        add_node(&mut b, &node, Mat4::IDENTITY, &buffers)?;
    }
    if b.indices.is_empty() {
        bail!("The file has no triangles");
    }

    let mut warnings = Vec::new();
    if b.materials.len() > 1 {
        warnings.push(format!("{} materials share one texture for now", b.materials.len()));
    }
    if b.skipped > 0 {
        warnings.push(format!("Skipped {} line or point parts", b.skipped));
    }
    if b.uvs.iter().any(|uv| uv.min_element() < -1e-3 || uv.max_element() > 1.001) {
        warnings.push("Some UVs are outside 0..1 and cannot be painted".into());
    }

    let base_color = b
        .materials
        .first()
        .copied()
        .flatten()
        .and_then(|i| doc.materials().nth(i))
        .and_then(|m| m.pbr_metallic_roughness().base_color_texture())
        .and_then(|t| to_rgba(&images[t.texture().source().index()]));
    Ok(Loaded { mesh: Mesh::new(b.positions, b.normals, b.uvs, b.indices), base_color, warnings })
}

fn add_node(b: &mut Builder, node: &gltf::Node, parent: Mat4, buffers: &[gltf::buffer::Data]) -> Result<()> {
    let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            add_primitive(b, &prim, world, buffers, mesh.name().unwrap_or("mesh"))?;
        }
    }
    for child in node.children() {
        add_node(b, &child, world, buffers)?;
    }
    Ok(())
}

fn add_primitive(
    b: &mut Builder,
    prim: &gltf::Primitive,
    world: Mat4,
    buffers: &[gltf::buffer::Data],
    name: &str,
) -> Result<()> {
    use gltf::mesh::Mode;
    let reader = prim.reader(|buf| buffers.get(buf.index()).map(|d| d.0.as_slice()));
    let positions: Vec<Vec3> =
        reader.read_positions().context("Part without positions")?.map(|p| world.transform_point3(p.into())).collect();
    let raw: Vec<u32> = match reader.read_indices() {
        Some(i) => i.into_u32().collect(),
        None => (0..positions.len() as u32).collect(),
    };
    let mut indices: Vec<u32> = match prim.mode() {
        Mode::Triangles => raw[..raw.len() / 3 * 3].to_vec(),
        Mode::TriangleStrip => raw
            .windows(3)
            .enumerate()
            .flat_map(|(i, t)| if i % 2 == 0 { [t[0], t[1], t[2]] } else { [t[1], t[0], t[2]] })
            .collect(),
        Mode::TriangleFan => raw[1..].windows(2).flat_map(|t| [raw[0], t[0], t[1]]).collect(),
        _ => {
            b.skipped += 1;
            return Ok(());
        }
    };
    if indices.iter().any(|&i| i as usize >= positions.len()) {
        bail!("\"{name}\" has broken indices");
    }
    let uvs: Vec<Vec2> = match reader.read_tex_coords(0) {
        Some(t) => t.into_f32().map(Vec2::from).collect(),
        None => bail!("\"{name}\" has no UVs. Unwrap it in Blender first, the built-in unwrap comes later"),
    };
    let mirrored = world.determinant() < 0.0;
    if mirrored {
        indices.as_chunks_mut::<3>().0.iter_mut().for_each(|t| t.swap(1, 2));
    }
    let start = b.positions.len() as u32;
    if let Some(n) = reader.read_normals() {
        let m = Mat3::from_mat4(world).inverse().transpose();
        b.normals.extend(n.map(|n| (m * Vec3::from(n)).normalize_or_zero()));
        b.positions.extend(positions);
        b.uvs.extend(uvs);
        b.indices.extend(indices.iter().map(|i| i + start));
    } else {
        // The glTF spec asks for flat shading when normals are missing.
        for t in indices.as_chunks::<3>().0 {
            let p = [0, 1, 2].map(|j| positions[t[j] as usize]);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            for j in 0..3 {
                b.indices.push(b.positions.len() as u32);
                b.positions.push(p[j]);
                b.normals.push(n);
                b.uvs.push(uvs[t[j] as usize]);
            }
        }
    }
    let material = prim.material().index();
    if !b.materials.contains(&material) {
        b.materials.push(material);
    }
    Ok(())
}

fn to_rgba(d: &gltf::image::Data) -> Option<RgbaImage> {
    use gltf::image::Format::*;
    let (w, h, px) = (d.width, d.height, d.pixels.clone());
    Some(match d.format {
        R8 => DynamicImage::from(image::GrayImage::from_raw(w, h, px)?).into_rgba8(),
        R8G8 => DynamicImage::from(image::GrayAlphaImage::from_raw(w, h, px)?).into_rgba8(),
        R8G8B8 => DynamicImage::from(image::RgbImage::from_raw(w, h, px)?).into_rgba8(),
        R8G8B8A8 => RgbaImage::from_raw(w, h, px)?,
        _ => return None,
    })
}
