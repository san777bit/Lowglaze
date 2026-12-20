// Brush: per texel distance to the stroke in 3D, limited to the listed tiles.
struct Params {
    color: vec4f,       // sRGB encoded, alpha = opacity
    hardness: f32,
    segment_count: u32,
    tiles_per_side: u32,
    tile_size: u32,
}
struct Segment {
    a: vec3f, radius_a: f32,
    b: vec3f, radius_b: f32,
    normal: vec3f, pad: f32,
}
const FRESH: u32 = 0x80000000u;

@group(0) @binding(0) var position_map: texture_2d<f32>;
@group(0) @binding(1) var normal_map: texture_2d<f32>;
@group(0) @binding(2) var before: texture_2d<f32>;
@group(0) @binding(3) var mask: texture_storage_2d<r32float, read_write>;
@group(0) @binding(4) var canvas: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read> segments: array<Segment>;
@group(0) @binding(7) var<storage, read> tiles: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let entry = tiles[id.z];
    let tile = entry & ~FRESH;
    let origin = vec2u(tile % params.tiles_per_side, tile / params.tiles_per_side) * params.tile_size;
    let texel = vec2i(origin + id.xy);

    // The mask keeps values of the previous stroke until a tile is touched again.
    var cover = 0.0;
    if (entry & FRESH) == 0u {
        cover = textureLoad(mask, texel).r;
    }
    let p = textureLoad(position_map, texel, 0);
    if p.w > 0.0 {
        let n = textureLoad(normal_map, texel, 0).xyz;
        for (var i = 0u; i < params.segment_count; i++) {
            let s = segments[i];
            let ab = s.b - s.a;
            let t = clamp(dot(p.xyz - s.a, ab) / max(dot(ab, ab), 1e-20), 0.0, 1.0);
            let r = mix(s.radius_a, s.radius_b, t);
            let d = distance(p.xyz, s.a + ab * t);
            if d < r {
                let edge = 1.0 - smoothstep(r * min(params.hardness, 0.98), r, d);
                // Paint wraps around a 90 degree edge but not to the back of a thin wall.
                let facing = smoothstep(-0.5, -0.1, dot(n, s.normal));
                cover = max(cover, edge * facing);
            }
        }
    }
    textureStore(mask, texel, vec4f(cover, 0.0, 0.0, 0.0));
    let old = textureLoad(before, texel, 0);
    textureStore(canvas, texel, vec4f(mix(old.rgb, params.color.rgb, cover * params.color.a), old.a));
}
