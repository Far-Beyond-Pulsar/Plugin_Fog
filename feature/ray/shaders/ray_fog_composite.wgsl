//!use helio_prelude

// ── Ray fog: composite ───────────────────────────────────────────────────────
//
// Adds the march's scattered light to the scene colour: `out = color + S`. No
// extinction, so what is behind the fog is not dimmed. The march's grid is
// coarser than the picture, so each pixel takes the four nearest grid samples
// weighted by bilinear distance and by how well their surface depth matches the
// pixel's (a bilateral upsample): fog does not bleed across a silhouette. The
// colour, the alpha and everything the fog does not reach pass through.

struct CompositeParams {
    low_size: vec2<u32>,
    // 0 the image, else a debug view (see `DEBUG_*`).
    debug_view: u32,
    // A debug view's gain.
    gain: f32,
}

// The debug views, as ids relative to the first.
const DEBUG_SCATTER: u32 = 1u;
const DEBUG_PROVIDER: u32 = 2u;
const DEBUG_TAPS: u32 = 3u;
const DEBUG_CAP: u32 = 4u;
const DEBUG_VOLUMES: u32 = 5u;

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> params: CompositeParams;
@group(0) @binding(2) var scene_color: texture_2d<f32>;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
@group(0) @binding(4) var scatter: texture_2d<f32>;
@group(0) @binding(5) var info: texture_2d<f32>;
@group(0) @binding(6) var march_depth: texture_2d<f32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> VOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

struct Upsampled {
    scatter: vec3<f32>,
    info: vec4<f32>,
}

fn upsample(pixel: vec2<i32>, view_depth: f32) -> Upsampled {
    let full = vec2<f32>(textureDimensions(scene_color));
    let uv = (vec2<f32>(pixel) + 0.5) / full;
    let t = uv * vec2<f32>(params.low_size) - 0.5;
    let base = floor(t);
    let f = t - base;
    let top = vec2<i32>(params.low_size) - 1;
    var sum = vec3<f32>(0.0);
    var info_sum = vec4<f32>(0.0);
    var total = 0.0;
    var nearest_depth = 1e30;
    var nearest = vec2<i32>(0);
    // The march's info is read for the debug views only: the image takes the scatter.
    let debug_views = params.debug_view != 0u;
    for (var i = 0u; i < 4u; i++) {
        let o = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let q = clamp(vec2<i32>(base) + o, vec2<i32>(0), top);
        let z = textureLoad(march_depth, q, 0).r;
        let bilinear = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        // Depths that differ by a tenth of the pixel's own (and a decimetre) weigh nothing.
        let match_z = clamp(1.0 - abs(z - view_depth) / (0.1 * view_depth + 0.1), 0.0, 1.0);
        let w = bilinear * match_z;
        sum += textureLoad(scatter, q, 0).rgb * w;
        if debug_views { info_sum += textureLoad(info, q, 0) * w; }
        total += w;
        let d = abs(z - view_depth);
        if d < nearest_depth {
            nearest_depth = d;
            nearest = q;
        }
    }
    var result: Upsampled;
    result.info = vec4<f32>(0.0);
    if total > 1e-4 {
        result.scatter = sum / total;
        result.info = info_sum / total;
    } else {
        // No sample lies on this pixel's surface: the one that comes nearest.
        result.scatter = textureLoad(scatter, nearest, 0).rgb;
        if debug_views { result.info = textureLoad(info, nearest, 0); }
    }
    return result;
}

@fragment
fn fs_composite(in: VOut) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.pos.xy);
    let source = textureLoad(scene_color, pixel, 0);
    let depth = textureLoad(scene_depth, pixel, 0);
    let view_depth = select(1e30, helio_view_depth(cameras[0].proj, depth), !helio_is_sky(depth));
    let up = upsample(pixel, view_depth);
    let s = up.scatter;
    // By the exponent bits: a compiler may assume there is no NaN and fold `s == s`.
    let finite = (bitcast<vec3<u32>>(s) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u);
    let added = select(vec3<f32>(0.0), s, finite);
    switch params.debug_view {
        case DEBUG_SCATTER: { return vec4<f32>(added * params.gain, 1.0); }
        // Green: the sun's maps exist; red: nothing lights the fog from the maps.
        case DEBUG_PROVIDER: { return vec4<f32>(select(1.0, 0.0, up.info.w > 0.5), select(0.0, 1.0, up.info.w > 0.5), 0.0, 1.0); }
        case DEBUG_TAPS: { return vec4<f32>(up.info.x, 1.0 - up.info.x, 0.0, 1.0); }
        case DEBUG_CAP: { return vec4<f32>(clamp(up.info.y, 0.0, 1.0), 0.0, 0.0, 1.0); }
        case DEBUG_VOLUMES: { return vec4<f32>(up.info.z, up.info.z * 0.5, 0.0, 1.0); }
        default: {}
    }
    return vec4<f32>(source.rgb + added, source.a);
}
