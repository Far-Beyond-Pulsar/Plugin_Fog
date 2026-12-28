// ── Media given at points, along each pixel's ray ────────────────────────────
//
// Read after volumetric_fog.wgsl. Smoke and flames other plugins simulate are
// finer than a froxel, which is metres deep a few metres away. So the froxels
// only say what light there is in them (`live_light_out`), which is smooth, and
// the media themselves are stepped through here, at half the picture's size, as
// a layer of the frame's media (`helio_frame_api::media::LAYER`).

/// The light at the media given at points, for each unit they scatter:
/// rgb, and in a whether this froxel looked for it. The previous frame's, this
/// frame's as the injection writes it, and as the march reads it.
@group(0) @binding(35) var live_light_history: texture_3d<f32>;
@group(0) @binding(36) var live_light_out:     texture_storage_3d<rgba16float, write>;
@group(0) @binding(37) var live_light:         texture_3d<f32>;
/// What is finer in the media than their points (`wisps.rs`): a way to look
/// aside in xyz, and in w how much more there is than in the mean.
@group(0) @binding(33) var medium_wisps:       texture_3d<f32>;
@group(0) @binding(34) var wisp_samp:          sampler;
@group(0) @binding(38) var scene_depth:        texture_depth_2d;
/// `MediaLayer`'s colour and info.
@group(0) @binding(39) var march_colour:       texture_storage_2d<rgba16float, write>;
@group(0) @binding(40) var march_info:         texture_storage_2d<rgba16float, write>;

// ── Their light, in the froxels ──────────────────────────────────────────────

/// Metres between the places looked at along a froxel: the media's points are
/// half a metre apart.
const LIVE_LOOK: f32 = 0.75;

/// The media given at points anywhere in a froxel: what they scatter and how,
/// to look for the light they get. Its first and last places are its neighbours'
/// too, so where a ray meets a medium some froxel around it has light.
fn live_in_froxel(gid: vec3<u32>, dims: vec3<u32>, rays: array<vec4<f32>, 4>, p: vec3<f32>) -> FogMedium {
    var across = rays;
    var m: FogMedium;
    let near = media_view_depth_from_slice(f32(gid.z) / f32(dims.z), fog.fog_max_distance);
    let far = media_view_depth_from_slice(f32(gid.z + 1u) / f32(dims.z), fog.fog_max_distance);
    let radius = 0.5 * (sample_t1 - sample_t0) + 2.0 * sample_lateral;
    let places = clamp(u32(ceil((far - near) / LIVE_LOOK)), 1u, 8u) + 1u;
    for (var i = 0u; i < local_count(); i++) {
        let v = local_media[local_index(i)];
        if v.grid == 0u || !local_medium_active(v) { continue; }
        if any(p < v.bounds_min.xyz - radius) || any(p > v.bounds_max.xyz + radius) { continue; }
        let albedo = clamp(v.medium.albedo, vec3<f32>(0), vec3<f32>(1));
        let g = finite_clamp(v.medium.anisotropy, -0.95, 0.95);
        let share = finite_clamp(v.medium.extinction, 0.0, 10000.0) / f32(2u * places);
        for (var k = 0u; k < 2u * places; k++) {
            // Two of the four, on one diagonal and the other in turn.
            let ray = across[select((k & 1u) * 3u, 1u + (k & 1u), (k & 2u) != 0u)];
            let q = froxel_ray_at(ray, mix(near, far, f32(k / 2u) / f32(places - 1u)));
            let shape = local_shape(q, v);
            if shape <= 0.0 { continue; }
            let at = grid_place(v.grid - 1u, q);
            let held = tile_at(grid_tiles(v.grid - 1u, at).x, at) * (shape * share);
            let scattering = albedo * held.rgb;
            let weight = dot(scattering, vec3<f32>(1.0 / 3.0));
            m.extinction += held.a;
            m.albedo += scattering;
            m.anisotropy += g * weight;
            m.scattering_weight += weight;
        }
    }
    if m.extinction > 0.0 { m.albedo /= m.extinction; }
    if m.scattering_weight > 0.0 { m.anisotropy /= m.scattering_weight; }
    return m;
}

/// Whether there is a medium given at points this frame.
fn has_live() -> bool { return textureDimensions(live_light_out).x > 1u; }

// ── The march ────────────────────────────────────────────────────────────────

// Metres after which the pattern of the wisps begins anew, and points of it
// that far (`wisps.rs`).
const WISP_PERIOD: f32 = 6.4;
const WISP_POINTS: f32 = 64.0;
// About how large the larger wisps are, in metres.
const WISP_SIZE: f32 = 0.5;
// Seconds the medium carries a pattern along.
const WISP_TIME: f32 = 1.6;
// Metres a wisp is off where its medium is.
const WISP_BEND: f32 = 0.22;

fn wisp_level(apart: f32) -> f32 { return log2(max(apart * WISP_POINTS / WISP_PERIOD, 1.0)); }

/// What the wisps are at a place in a grid whose medium goes `flow` metres a
/// second along the grid's axes, none finer than `apart` metres. Two of the
/// same pattern go with it, each from 0.8 s behind its place to 0.8 s ahead,
/// and one begins anew where only the other is seen (the flow maps of Vlachos,
/// SIGGRAPH 2010). Where they went different ways their mean is flatter than
/// either: it is made as rough again. In a medium that lies still they are one,
/// and it does not change.
fn wisps_at(grid: u32, at: vec3<f32>, flow: vec3<f32>, apart: f32) -> vec4<f32> {
    let begins = medium_grids[grid].wisps;
    let place = (at + begins.xyz) * begins.w;
    let phase = fract(vec2<f32>(0.0, 0.5) + fog_globals.time / WISP_TIME);
    let share = 1.0 - abs(2.0 * phase - 1.0);
    let carried = (phase - 0.5) * WISP_TIME;
    let lod = wisp_level(apart);
    let one = textureSampleLevel(medium_wisps, wisp_samp, (place - flow * carried.x) / WISP_PERIOD, lod);
    let other = textureSampleLevel(medium_wisps, wisp_samp, (place - flow * carried.y) / WISP_PERIOD, lod);
    let ways = length(flow) * 0.5 * WISP_TIME / WISP_SIZE;
    let alike = exp(-ways * ways);
    let rough = sqrt(dot(share, share) + 2.0 * share.x * share.y * alike);
    return (one * share.x + other * share.y) / rough;
}

// The mean of the square of how much there is, in each level of the pattern
// (`wisps.rs`).
const WISP_SQUARES: array<f32, 7> = array<f32, 7>(2.03, 1.96, 1.79, 1.48, 1.19, 1.02, 1.0);

/// That mean where the wisps are read no finer than `apart` metres.
fn wisp_square(apart: f32) -> f32 {
    var squares = WISP_SQUARES;
    let lod = min(wisp_level(apart), 5.99);
    return mix(squares[u32(lod)], squares[u32(lod) + 1u], fract(lod));
}

// Metres of a step near the eye, and of each metre of distance past where that
// is more. The media's points are half a metre apart and the wisps are read no
// finer than the steps, so steps at the same places every frame show no layers
// and nothing has to be blended over frames.
const MARCH_STEP: f32 = 0.14;
const MARCH_STEP_FAR: f32 = 0.0125;
const MOST_STEPS: u32 = 192u;
// Media a ray goes through: the nearest ones.
const MOST_SPANS: u32 = 12u;
// What is let through where nothing behind is seen.
const MARCH_DARK: f32 = 0.004;

// The media a tile's rays may meet.
const TILE_MEDIA: u32 = 64u;
var<workgroup> wg_tile_count: atomic<u32>;
var<workgroup> wg_tile_media: array<u32, TILE_MEDIA>;

// Of a block: how wide the edge of a cube of them is. Two that meet have half
// each there, so that a ray along the plane between them meets the medium once,
// whichever side rounding puts it.
const CUBE_EDGE: f32 = 1e-3;

struct Live {
    extinction: f32,
    scattering: vec3<f32>,
    glow: vec3<f32>,
    /// Metres along the ray where something may be again; 0: here is something.
    skip: f32,
}

/// Metres along `way` (blocks a metre) to the end of the block of `at`.
fn block_left(at: vec3<f32>, way: vec3<f32>) -> f32 {
    var left = 1e9;
    for (var axis = 0u; axis < 3u; axis++) {
        if abs(way[axis]) < 1e-6 { continue; }
        let in_block = fract(at[axis]);
        left = min(left, select(in_block, 1.0 - in_block, way[axis] > 0.0) / abs(way[axis]));
    }
    return left;
}

/// A medium given at points at frame point `p` of a ray along `dir`: its row's
/// values scale those.
fn live_at(v: LocalMedium, p: vec3<f32>, dir: vec3<f32>, apart: f32) -> Live {
    let grid = v.grid - 1u;
    let low = medium_grids[grid].low.xyz;
    let high = medium_grids[grid].high.xyz;
    let place = grid_place(grid, p);
    let at = clamp(place, low, high - 1e-5);
    let tiles = grid_tiles(grid, at);
    if tiles.x == NO_TILE { return Live(0.0, vec3<f32>(0.0), vec3<f32>(0.0), block_left(at, grid_way(grid, dir))); }
    let part = clamp(min(place - low, high - place) / CUBE_EDGE + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
    var shape = part.x * part.y * part.z;
    if v.edge_fade > 0.0 { shape *= local_shape(p, v); }
    var much = shape;
    var burns = shape;
    var within = fract(at);
    if tiles.z != NO_TILE {
        let flow = tile_at(tiles.z, at);
        let wisps = wisps_at(grid, at, flow.xyz, apart) * flow.w;
        let more = max(1.0 + wisps.w, 0.0);
        much *= more;
        burns *= mix(more, more * more / wisp_square(apart), flow.w);
        within += wisps.xyz * (WISP_BEND / medium_grids[grid].wisps.w);
    }
    let held = tile_within(tiles.x, within) * (much * finite_clamp(v.medium.extinction, 0.0, 10000.0));
    return Live(held.a, clamp(v.medium.albedo, vec3<f32>(0), vec3<f32>(1)) * held.rgb,
        tile_within(tiles.y, within).rgb * burns, 0.0);
}

/// The light at a place on the unjittered screen, `view_depth` deep.
fn live_light_at(uv: vec2<f32>, view_depth: f32) -> vec3<f32> {
    let slice = clamp(media_slice_from_view_depth(view_depth, fog.fog_max_distance), 0.0, 1.0);
    let light = textureSampleLevel(live_light, linear_samp,
        scatter_coordinates(vec3<f32>(uv, slice), textureDimensions(live_light)), 0.0);
    return light.rgb / max(light.a, 1e-3);
}

fn march_ray(uv: vec2<f32>) -> vec3<f32> { return froxel_ray(uv).xyz; }

@compute @workgroup_size(8, 8)
fn cs_march(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let size = vec2<f32>(textureDimensions(march_colour));
    let eye = cameras[0].position_near.xyz;

    // The balls around the media against the cone around the tile.
    let axis = march_ray((vec2<f32>(tile.xy) * 8.0 + 4.0) / size);
    var narrow = 1.0;
    for (var k = 0u; k < 4u; k++) {
        let corner = vec2<f32>(tile.xy + vec2<u32>(k & 1u, k >> 1u)) * 8.0;
        narrow = min(narrow, dot(axis, march_ray(corner / size)));
    }
    let wide = sqrt(max(1.0 - narrow * narrow, 0.0));
    let media = select(0u, local_count(), media_list.has_medium != 0u);
    for (var i = lid; i < media; i += 64u) {
        let row = local_index(i);
        let v = local_media[row];
        if v.grid == 0u || !local_medium_active(v) { continue; }
        let middle = 0.5 * (v.bounds_min.xyz + v.bounds_max.xyz) - eye;
        let radius = 0.5 * distance(v.bounds_min.xyz, v.bounds_max.xyz);
        let along = dot(middle, axis);
        let aside = sqrt(max(dot(middle, middle) - along * along, 0.0));
        if along < -radius || aside * narrow - along * wide > radius { continue; }
        let slot = atomicAdd(&wg_tile_count, 1u);
        if slot < TILE_MEDIA { wg_tile_media[slot] = row; }
    }
    workgroupBarrier();
    if any(vec2<f32>(gid.xy) >= size) { return; }

    let uv = (vec2<f32>(gid.xy) + 0.5) / size;
    let dir = march_ray(uv);
    let depth_size = vec2<f32>(textureDimensions(scene_depth));
    let pixel = vec2<i32>(min(uv * depth_size, depth_size - 1.0));
    let raw = textureLoad(scene_depth, pixel, 0);
    let deep = max(dot(dir, normalize(cameras[0].forward_far.xyz)), 1e-4);
    var surface = 1e30;
    if !helio_is_sky(raw) { surface = helio_view_depth(cameras[0].proj, raw) / deep; }

    // Where the ray is in each of them, by where it begins.
    var rows: array<u32, MOST_SPANS>;
    var spans: array<vec2<f32>, MOST_SPANS>;
    var count = 0u;
    var end = 0.0;
    let near_by = min(atomicLoad(&wg_tile_count), TILE_MEDIA);
    for (var i = 0u; i < near_by; i++) {
        let row = wg_tile_media[i];
        let v = local_media[row];
        let grid = v.grid - 1u;
        let bounds = ray_box(eye, dir, v.bounds_min.xyz - 0.01, v.bounds_max.xyz + 0.01, surface);
        let blocks = ray_box(grid_place(grid, eye), grid_way(grid, dir), medium_grids[grid].low.xyz - 0.5 * CUBE_EDGE,
            medium_grids[grid].high.xyz + 0.5 * CUBE_EDGE, surface);
        let span = vec2<f32>(max(bounds.x, blocks.x), min(bounds.y, blocks.y));
        if span.x >= span.y { continue; }
        var at = count;
        for (; at > 0u; at--) { if spans[at - 1u].x <= span.x { break; } }
        if at == MOST_SPANS { continue; }
        count = min(count + 1u, MOST_SPANS);
        for (var k = count - 1u; k > at; k--) {
            spans[k] = spans[k - 1u];
            rows[k] = rows[k - 1u];
        }
        spans[at] = span;
        rows[at] = row;
        end = max(end, span.y);
    }

    // How wide one of these pixels is, a metre away.
    let pixel_width = 2.0 / (abs(cameras[0].proj[1][1]) * size.y);
    var light = vec3<f32>(0.0);
    var through = 1.0;
    var mean = vec2<f32>(0.0);
    var t = select(0.0, spans[0].x, count > 0u);
    for (var i = 0u; i < MOST_STEPS && count > 0u; i++) {
        if t >= end || through < MARCH_DARK { break; }
        let step = min(max(MARCH_STEP, MARCH_STEP_FAR * t), end - t);
        let middle = t + 0.5 * step;
        let p = eye + dir * middle;
        let apart = sqrt(pixel_width * middle * step);
        var here = Live(0.0, vec3<f32>(0.0), vec3<f32>(0.0), 1e9);
        for (var k = 0u; k < count; k++) {
            if middle >= spans[k].y { continue; }
            // They begin one after the other.
            if middle < spans[k].x {
                here.skip = min(here.skip, spans[k].x - middle);
                break;
            }
            let one = live_at(local_media[rows[k]], p, dir, apart);
            here.extinction += one.extinction;
            here.scattering += one.scattering;
            here.glow += one.glow;
            here.skip = min(here.skip, one.skip);
        }
        // Past what is empty: at least half a step on, so it always gets on.
        if here.skip > 0.0 {
            t = middle + here.skip;
            continue;
        }
        t += step;
        if here.extinction <= 0.0 && all(here.glow <= vec3<f32>(0.0)) { continue; }
        var source = here.glow;
        if any(here.scattering > vec3<f32>(0.0)) { source += here.scattering * live_light_at(uv, middle * deep); }
        let add = through * source * segment_integral(here.extinction, step);
        let kept = exp(-here.extinction * step);
        // It stands where its light comes from, or else where it hides the most.
        let seen = dot(add, vec3<f32>(1.0 / 3.0)) + 1e-3 * through * (1.0 - kept);
        mean += vec2<f32>(middle, 1.0) * seen;
        light += add;
        through *= kept;
    }
    let stands = select(min(surface, MEDIA_LAYER_FAR), mean.x / max(mean.y, 1e-20), mean.y > 0.0);
    textureStore(march_colour, vec2<i32>(gid.xy), vec4<f32>(min(light, vec3<f32>(65504.0)), 1.0 - through));
    textureStore(march_info, vec2<i32>(gid.xy), vec4<f32>(stands, min(surface, MEDIA_LAYER_FAR), 0.0, 0.0));
}
