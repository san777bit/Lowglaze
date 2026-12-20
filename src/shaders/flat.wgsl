// 2D view: the texture over a checker board, then UV edges as lines.
struct Params {
    origin: vec2f,      // view pixels of UV (0, 0)
    zoom: f32,          // view pixels per UV unit
    nearest: u32,       // show texels as squares
    size: vec2f,        // view pixels
    resolution: f32,
    pad: f32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var canvas: texture_2d<f32>;
@group(0) @binding(2) var canvas_sampler: sampler;
@group(0) @binding(3) var selection: texture_2d<f32>;

const BACKGROUND = vec3f(0.13, 0.14, 0.16);
const SELECTED = vec3f(1.0, 0.55, 0.15);

// One triangle that covers the whole view.
@vertex
fn vs_image(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_image(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let uv = (frag.xy - params.origin) / params.zoom;
    if any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0)) {
        return vec4f(BACKGROUND, 1.0);
    }
    let texel = vec2i(uv * params.resolution);
    let nearest = params.nearest != 0u;
    let c = select(textureSampleLevel(canvas, canvas_sampler, uv, 0.0), textureLoad(canvas, texel, 0), nearest);
    let picked = select(textureSampleLevel(selection, canvas_sampler, uv, 0.0), textureLoad(selection, texel, 0), nearest).r;
    let cell = vec2i(floor(frag.xy / 8.0));
    let checker = select(0.3, 0.38, ((cell.x + cell.y) & 1) == 0);
    return vec4f(mix(mix(vec3f(checker), c.rgb, c.a), SELECTED, picked * 0.4), 1.0);
}

struct WireOut {
    @builtin(position) clip: vec4f,
    @location(0) border: f32,
}

@vertex
fn vs_wire(@location(0) uv: vec2f, @location(1) border: f32) -> WireOut {
    let p = (params.origin + uv * params.zoom) / params.size;
    return WireOut(vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), border);
}

@fragment
fn fs_wire(in: WireOut) -> @location(0) vec4f {
    return mix(vec4f(1.0, 1.0, 1.0, 0.3), vec4f(1.0, 0.62, 0.2, 0.95), in.border);
}
