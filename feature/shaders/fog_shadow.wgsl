//!use helio_prelude
//!use sun_transmittance
//!use sun_transmittance_writer
//
// The shadow of the media given at points: each drawn into the low part of the
// frame's sun transmittance, as what covers its box seen from the sun, and for
// each texel where it begins and ends along the light and its optical depth.
// Read after fog_medium.wgsl.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> fog_globals: FogGlobals;
@group(0) @binding(2) var<storage, read> local_media: array<LocalMedium>;
@group(0) @binding(3) var<uniform> medium_grids: array<MediumGrid, MOST_GRIDS>;
@group(0) @binding(4) var medium_tiles: texture_3d<u32>;
@group(0) @binding(5) var medium_points: texture_3d<f32>;
@group(0) @binding(6) var linear_samp: sampler;
@group(0) @binding(7) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
// A grid's row, from 1; 0: it has none.
@group(0) @binding(8) var<storage, read> row_of: array<u32, MOST_GRIDS>;
@group(0) @binding(9) var<storage, read_write> listed: array<u32, MOST_GRIDS>;
// Declared for the shared lookup, which this module never calls.
@group(0) @binding(10) var sun_transmittance_map: texture_2d<f32>;

// Media rows are indexed by entity, mostly holes: one group finds each grid's.
@compute @workgroup_size(256)
fn list_rows(@builtin(local_invocation_index) lid: u32) {
    for (var i = lid; i < arrayLength(&local_media); i += 256u) {
        let v = local_media[i];
        if v.grid == 0u || v.grid > MOST_GRIDS || !local_medium_active(v) { continue; }
        listed[v.grid - 1u] = i + 1u;
    }
}

// 0 the near cascade, 1 the far one.
override CASCADE: u32 = 0u;
// A step along the light is two points of the grid long, and there are at most
// this many: across all of a grid it is four.
const MOST_STEPS: f32 = 64.0;

struct Cast {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) row: u32,
}

fn cascade_of() -> vec4<f32> {
    if CASCADE == 0u { return sun_transmittance_frame.low.near; }
    return sun_transmittance_frame.low.far;
}

@vertex
fn vs_cast(@builtin(vertex_index) vertex: u32, @builtin(instance_index) grid: u32) -> Cast {
    var out = Cast(vec4<f32>(2.0, 2.0, 0.0, 1.0), vec2<f32>(0.0), 0u);
    let maps = sun_transmittance_frame.low;
    let row = row_of[grid];
    if maps.right.w < 0.5 || row == 0u { return out; }
    let v = local_media[row - 1u];
    let cascade = cascade_of();
    let middle = 0.5 * (v.bounds_min.xyz + v.bounds_max.xyz) - cameras[0].position_near.xyz;
    let half = 0.5 * (v.bounds_max.xyz - v.bounds_min.xyz);
    let reach = vec2<f32>(dot(half, abs(maps.right.xyz)), dot(half, abs(maps.up.xyz))) * (0.001 / cascade.w);
    let corner = vec2<f32>(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
    // A texel more, so the reader's filter fades to nothing at the edge.
    out.at = sun_low_position(maps, cascade, middle).xy + corner * (reach + 2.0 / maps.forward.w);
    out.clip = vec4<f32>(out.at, 0.5, 1.0);
    out.row = row - 1u;
    return out;
}

@fragment
fn fs_cast(in: Cast) -> @location(0) vec4<f32> {
    let maps = sun_transmittance_frame.low;
    let v = local_media[in.row];
    let grid = v.grid - 1u;
    let light = maps.forward.xyz;
    // Far enough up the light to be before the box, which `ray_box` starts from.
    let middle = 0.5 * (v.bounds_min.xyz + v.bounds_max.xyz);
    let radius = 0.5 * distance(v.bounds_min.xyz, v.bounds_max.xyz);
    let on_plane = cameras[0].position_near.xyz + sun_low_point(maps, cascade_of(), in.at);
    let first = dot(middle - on_plane, light) - radius;
    let origin = on_plane + light * first;
    let bounds = ray_box(origin, light, v.bounds_min.xyz, v.bounds_max.xyz, 2.0 * radius);
    let blocks = grid_span(grid, origin, light, 2.0 * radius);
    let span = vec2<f32>(max(bounds.x, blocks.x), min(bounds.y, blocks.y));
    if span.x >= span.y { discard; }
    let points = (span.y - span.x) * length(grid_way(grid, light)) * BLOCK_POINTS;
    let steps = clamp(ceil(points * 0.5), 1.0, MOST_STEPS);
    let dt = (span.y - span.x) / steps;
    var depth = 0.0;
    var begin = span.y;
    var end = span.x;
    for (var i = 0.0; i < steps; i += 1.0) {
        let t = span.x + (i + 0.5) * dt;
        let taken = local_density(origin + light * t, v) * dt;
        if taken <= 1e-5 { continue; }
        begin = min(begin, t - 0.5 * dt);
        end = t + 0.5 * dt;
        depth += taken;
    }
    if depth <= 0.0 { discard; }
    return sun_low_texel(first + begin, first + end, depth);
}
