// Draws the mesh in UV space, then grows islands by one texel per pass.
struct Out {
    @builtin(position) clip: vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) @interpolate(flat) triangle: u32,
}

@vertex
fn vs(
    @builtin(vertex_index) index: u32,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
) -> Out {
    // Drawn without an index buffer, so every three vertices are one triangle.
    return Out(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), position, normal, index / 3u);
}

struct Maps {
    @location(0) position: vec4f,
    @location(1) normal: vec4f,
}

@fragment
fn fs(in: Out) -> Maps {
    return Maps(vec4f(in.position, f32(in.triangle) + 1.0), vec4f(normalize(in.normal), 0.0));
}

@group(0) @binding(0) var src_position: texture_2d<f32>;
@group(0) @binding(1) var src_normal: texture_2d<f32>;
@group(0) @binding(2) var dst_position: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var dst_normal: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn dilate(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2i(textureDimensions(src_position));
    let c = vec2i(id.xy);
    var source = c;
    if textureLoad(src_position, c, 0).w == 0.0 {
        // Straight neighbours first, diagonals last.
        var offsets = array<vec2i, 8>(
            vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1),
            vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1), vec2i(-1, -1),
        );
        for (var i = 0; i < 8; i++) {
            let q = c + offsets[i];
            if all(q >= vec2i(0)) && all(q < size) && textureLoad(src_position, q, 0).w > 0.0 {
                source = q;
                break;
            }
        }
    }
    textureStore(dst_position, c, textureLoad(src_position, source, 0));
    textureStore(dst_normal, c, textureLoad(src_normal, source, 0));
}
