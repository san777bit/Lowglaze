struct View {
    view_proj: mat4x4f,
    eye: vec3f,
    lit: f32,
    right: vec3f,
    pad0: f32,
    up: vec3f,
    pad1: f32,
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var canvas: texture_2d<f32>;
@group(0) @binding(2) var canvas_sampler: sampler;
@group(0) @binding(3) var selection: texture_2d<f32>;

const SELECTED = vec3f(1.0, 0.55, 0.15);

struct Out {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
}

@vertex
fn vs(@location(0) position: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f) -> Out {
    return Out(view.view_proj * vec4f(position, 1.0), position, normal, uv);
}

fn to_linear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

fn to_srgb(c: vec3f) -> vec3f {
    return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}

@fragment
fn fs(in: Out) -> @location(0) vec4f {
    let painted = textureSample(canvas, canvas_sampler, in.uv);
    let picked = textureSample(selection, canvas_sampler, in.uv).r;
    let srgb = mix(mix(vec3f(0.5), painted.rgb, painted.a), SELECTED, picked * 0.4);
    let to_eye = normalize(view.eye - in.position);
    var n = normalize(in.normal);
    if dot(n, to_eye) < 0.0 { n = -n; }
    // Key light follows the camera, so the painted side is never black.
    let key = normalize(to_eye + view.up * 0.6 - view.right * 0.5);
    let light = 0.38 + 0.17 * n.y + 0.62 * max(dot(n, key), 0.0);
    let lit = to_srgb(clamp(to_linear(srgb) * light, vec3f(0.0), vec3f(1.0)));
    return vec4f(mix(srgb, lit, view.lit), 1.0);
}
