// Stacks layers from bottom to top. Straight alpha, sRGB encoded values, W3C blend formulas.
struct Params {
    tiles_per_side: u32,
    tile_size: u32,
    blend: u32,
    opacity: f32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> tiles: array<u32>;
@group(0) @binding(2) var stack: texture_storage_2d<r32uint, read_write>;
@group(0) @binding(3) var layer: texture_2d<f32>;
@group(0) @binding(4) var mask: texture_2d<f32>;    // 1x1 when the layer has none
@group(0) @binding(5) var result: texture_storage_2d<rgba8unorm, write>;

fn texel_of(id: vec3u) -> vec2i {
    let tile = tiles[id.z];
    return vec2i(vec2u(tile % params.tiles_per_side, tile / params.tiles_per_side) * params.tile_size + id.xy);
}

fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.3, 0.59, 0.11));
}

/// Hue and saturation of `c` with luminance `l`.
fn with_luminance(c: vec3f, l: f32) -> vec3f {
    let d = c + (l - luminance(c));
    let lo = min(d.r, min(d.g, d.b));
    let hi = max(d.r, max(d.g, d.b));
    var out = d;
    if lo < 0.0 { out = l + (out - l) * l / (l - lo); }
    if hi > 1.0 { out = l + (out - l) * (1.0 - l) / (hi - l); }
    return out;
}

/// `b` is below, `s` is the layer. Numbers match `Blend` in layers.rs.
fn blend(mode: u32, b: vec3f, s: vec3f) -> vec3f {
    switch mode {
        case 1u: { return b * s; }
        case 2u: { return b + s - b * s; }
        case 3u: { return select(1.0 - 2.0 * (1.0 - b) * (1.0 - s), 2.0 * b * s, b <= vec3f(0.5)); }
        case 4u: {
            let d = select(sqrt(b), ((16.0 * b - 12.0) * b + 4.0) * b, b <= vec3f(0.25));
            return select(b + (2.0 * s - 1.0) * (d - b), b - (1.0 - 2.0 * s) * b * (1.0 - b), s <= vec3f(0.5));
        }
        case 5u: { return min(b + s, vec3f(1.0)); }
        case 6u: { return max(b - s, vec3f(0.0)); }
        case 7u: { return min(b, s); }
        case 8u: { return max(b, s); }
        case 9u: { return with_luminance(s, luminance(b)); }
        default: { return s; }
    }
}

@compute @workgroup_size(8, 8)
fn clear(@builtin(global_invocation_id) id: vec3u) {
    textureStore(stack, texel_of(id), vec4u(0u));
}

@compute @workgroup_size(8, 8)
fn add_layer(@builtin(global_invocation_id) id: vec3u) {
    let texel = texel_of(id);
    let below = unpack4x8unorm(textureLoad(stack, texel).r);
    let top = textureLoad(layer, texel, 0);
    var visible = 1.0;
    if textureDimensions(mask).x > 1u {
        visible = textureLoad(mask, texel, 0).r;
    }
    let a = top.a * params.opacity * visible;
    if a <= 0.0 { return; }
    let mixed = mix(top.rgb, blend(params.blend, below.rgb, top.rgb), below.a);
    let alpha = a + below.a * (1.0 - a);
    let rgb = (mixed * a + below.rgb * below.a * (1.0 - a)) / alpha;
    textureStore(stack, texel, vec4u(pack4x8unorm(vec4f(rgb, alpha))));
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
    let texel = texel_of(id);
    textureStore(result, texel, unpack4x8unorm(textureLoad(stack, texel).r));
}
