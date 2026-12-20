// Brush and fill. Both compute a coverage per texel and apply it to one texture.
struct Params {
    color: vec4f,       // sRGB encoded, alpha = opacity
    hardness: f32,
    segment_count: u32,
    tiles_per_side: u32,
    tile_size: u32,
    mode: u32,
    limit: u32,         // 1: only selected triangles change
    tip: u32,           // 0 round, 1 square
    grain: f32,
    grain_scale: f32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}
struct Segment {
    a: vec3f, radius_a: f32,
    b: vec3f, radius_b: f32,
    normal: vec3f, pad: f32,
    right: vec3f, pad2: f32,    // camera right, turns a square tip to face the camera
}
const FRESH: u32 = 0x80000000u;
const ERASE: u32 = 1u;
const MASK: u32 = 2u;

@group(0) @binding(0) var position_map: texture_2d<f32>;    // w = triangle index + 1
@group(0) @binding(1) var normal_map: texture_2d<f32>;
@group(0) @binding(2) var before: texture_2d<f32>;
@group(0) @binding(3) var coverage: texture_storage_2d<r32float, read_write>;
@group(0) @binding(4) var layer: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read> segments: array<Segment>;
@group(0) @binding(7) var<storage, read> tiles: array<u32>;
@group(0) @binding(8) var<storage, read> selected: array<u32>;   // one bit per triangle

fn texel_of(id: vec3u) -> vec2i {
    let tile = tiles[id.z] & ~FRESH;
    let origin = vec2u(tile % params.tiles_per_side, tile / params.tiles_per_side) * params.tile_size;
    return vec2i(origin + id.xy);
}

fn is_selected(w: f32) -> bool {
    if w <= 0.0 {
        return false;
    }
    let triangle = u32(w) - 1u;
    return ((selected[triangle / 32u] >> (triangle % 32u)) & 1u) == 1u;
}

// Whether the selection lets this texel change. `w` comes from the position map.
fn allowed(w: f32) -> f32 {
    return select(1.0, f32(is_selected(w)), params.limit != 0u);
}

fn hash(p: vec3f) -> f32 {
    var q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

// Value noise, 0..1.
fn noise(p: vec3f) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let x00 = mix(hash(i), hash(i + vec3f(1.0, 0.0, 0.0)), u.x);
    let x10 = mix(hash(i + vec3f(0.0, 1.0, 0.0)), hash(i + vec3f(1.0, 1.0, 0.0)), u.x);
    let x01 = mix(hash(i + vec3f(0.0, 0.0, 1.0)), hash(i + vec3f(1.0, 0.0, 1.0)), u.x);
    let x11 = mix(hash(i + vec3f(0.0, 1.0, 1.0)), hash(i + vec3f(1.0, 1.0, 1.0)), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// Coverage of one dab at distance `d` from its center line, `r` its radius, `p` the texel on the surface or in
// texel space. The grain stays put on the surface, so going over the same spot keeps the same pattern.
fn dab(d: f32, r: f32, p: vec3f) -> f32 {
    if d >= r {
        return 0.0;
    }
    var edge = 1.0;
    if params.hardness < 0.999 {
        edge = 1.0 - smoothstep(r * params.hardness, r, d);
    }
    if params.grain > 0.0 {
        let g = noise(p / max(r * params.grain_scale, 1e-6));
        edge *= smoothstep(params.grain - 0.12, params.grain + 0.12, g);
    }
    return edge;
}

fn apply(texel: vec2i, cover: f32) {
    let old = textureLoad(before, texel, 0);
    let a = cover * params.color.a;
    var out = old;
    if params.mode == MASK {
        out = vec4f(vec3f(mix(old.r, params.color.r, a)), 1.0);
    } else if params.mode == ERASE {
        out.a = old.a * (1.0 - a);
    } else if a > 0.0 {
        let alpha = a + old.a * (1.0 - a);
        out = vec4f((params.color.rgb * a + old.rgb * old.a * (1.0 - a)) / alpha, alpha);
    }
    textureStore(layer, texel, out);
}

@compute @workgroup_size(8, 8)
fn brush(@builtin(global_invocation_id) id: vec3u) {
    let texel = texel_of(id);
    // Coverage keeps values of the previous stroke until a tile is touched again.
    var cover = 0.0;
    if (tiles[id.z] & FRESH) == 0u {
        cover = textureLoad(coverage, texel).r;
    }
    let p = textureLoad(position_map, texel, 0);
    if p.w > 0.0 && allowed(p.w) > 0.0 {
        let n = textureLoad(normal_map, texel, 0).xyz;
        for (var i = 0u; i < params.segment_count; i++) {
            let s = segments[i];
            let ab = s.b - s.a;
            let t = clamp(dot(p.xyz - s.a, ab) / max(dot(ab, ab), 1e-20), 0.0, 1.0);
            let r = mix(s.radius_a, s.radius_b, t);
            // Square tip: axes in the plane of the stroke normal, one of them along the camera right.
            let u = normalize(s.right - s.normal * dot(s.right, s.normal) + vec3f(1e-9));
            let v = cross(s.normal, u);
            let offset = p.xyz - (s.a + ab * t);
            let square = max(max(abs(dot(offset, u)), abs(dot(offset, v))), abs(dot(offset, s.normal)));
            let d = select(length(offset), square, params.tip == 1u);
            let edge = dab(d, r, p.xyz);
            if edge > 0.0 {
                // Paint wraps around a 90 degree edge but not to the back of a thin wall.
                let facing = smoothstep(-0.5, -0.1, dot(n, s.normal));
                cover = max(cover, edge * facing);
            }
        }
    }
    textureStore(coverage, texel, vec4f(cover, 0.0, 0.0, 0.0));
    apply(texel, cover);
}

// Capsules in texel space, for the 2D view. Segment ends are texel coordinates, z is unused.
@compute @workgroup_size(8, 8)
fn brush_flat(@builtin(global_invocation_id) id: vec3u) {
    let texel = texel_of(id);
    var cover = 0.0;
    if (tiles[id.z] & FRESH) == 0u {
        cover = textureLoad(coverage, texel).r;
    }
    let p = vec2f(texel) + 0.5;
    let open = allowed(textureLoad(position_map, texel, 0).w);
    for (var i = 0u; i < params.segment_count; i++) {
        let s = segments[i];
        let ab = s.b.xy - s.a.xy;
        let t = clamp(dot(p - s.a.xy, ab) / max(dot(ab, ab), 1e-20), 0.0, 1.0);
        let r = mix(s.radius_a, s.radius_b, t);
        let offset = p - (s.a.xy + ab * t);
        let d = select(length(offset), max(abs(offset.x), abs(offset.y)), params.tip == 1u);
        cover = max(cover, open * dab(d, r, vec3f(p, 0.0)));
    }
    textureStore(coverage, texel, vec4f(cover, 0.0, 0.0, 0.0));
    apply(texel, cover);
}

@compute @workgroup_size(8, 8)
fn fill(@builtin(global_invocation_id) id: vec3u) {
    let texel = texel_of(id);
    let w = textureLoad(position_map, texel, 0).w;
    apply(texel, f32(is_selected(w)));
}
