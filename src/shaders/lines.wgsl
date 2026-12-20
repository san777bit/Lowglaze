// Lines of any width: each instance is one segment, drawn as a quad that faces the screen.
struct Params {
    view_proj: mat4x4f,
    eye: vec3f,
    bias: f32,          // 3D: share of the way to the eye, so lines on the surface win the depth test
    origin: vec2f,      // 2D: view pixels of UV (0, 0)
    zoom: f32,          // 2D: view pixels per UV unit
    width: f32,         // pixels
    size: vec2f,        // view pixels
    pad: vec2f,
    color: vec4f,
}
@group(0) @binding(0) var<uniform> params: Params;

struct Out {
    @builtin(position) clip: vec4f,
    // -1..1 across the quad, which is half a pixel wider on each side for smooth edges.
    @location(0) across: f32,
}

// Corners of the quad, two triangles.
fn corner(i: u32) -> vec2f {
    var corners = array<vec2f, 6>(
        vec2f(0.0, -1.0), vec2f(0.0, 1.0), vec2f(1.0, -1.0),
        vec2f(1.0, -1.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0),
    );
    return corners[i];
}

fn quad(a: vec4f, b: vec4f, i: u32) -> Out {
    let half = params.size * 0.5;
    let sa = a.xy / a.w * half;
    let sb = b.xy / b.w * half;
    var dir = sb - sa;
    dir = select(vec2f(1.0, 0.0), normalize(dir), length(dir) > 1e-4);
    let c = corner(i);
    let reach = params.width * 0.5 + 0.5;
    let end = select(a, b, c.x > 0.5);
    // Ends reach past the points, so the joints of a polyline have no gaps.
    let offset = (vec2f(-dir.y, dir.x) * c.y + dir * (c.x * 2.0 - 1.0)) * reach;
    return Out(vec4f(end.xy + offset / half * end.w, end.zw), c.y);
}

@vertex
fn vs_3d(@builtin(vertex_index) i: u32, @location(0) a: vec3f, @location(1) b: vec3f) -> Out {
    var ca = params.view_proj * vec4f(mix(a, params.eye, params.bias), 1.0);
    var cb = params.view_proj * vec4f(mix(b, params.eye, params.bias), 1.0);
    // Cut the part behind the camera.
    let near = 1e-4;
    if ca.w < near && cb.w < near {
        return Out(vec4f(2.0, 2.0, 2.0, 1.0), 0.0);
    }
    if ca.w < near {
        ca = mix(ca, cb, (near - ca.w) / (cb.w - ca.w));
    } else if cb.w < near {
        cb = mix(cb, ca, (near - cb.w) / (ca.w - cb.w));
    }
    return quad(ca, cb, i);
}

@vertex
fn vs_2d(@builtin(vertex_index) i: u32, @location(0) a: vec3f, @location(1) b: vec3f) -> Out {
    return quad(flat_clip(a.xy), flat_clip(b.xy), i);
}

fn flat_clip(uv: vec2f) -> vec4f {
    let p = (params.origin + uv * params.zoom) / params.size;
    return vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}

@fragment
fn fs(in: Out) -> @location(0) vec4f {
    let reach = params.width * 0.5 + 0.5;
    let cover = clamp(params.width * 0.5 + 0.5 - abs(in.across) * reach, 0.0, 1.0);
    return vec4f(params.color.rgb, params.color.a * cover);
}
