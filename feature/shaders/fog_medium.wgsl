// The fog's medium: what the rows say of a point, the same for the froxel grid
// (volumetric_fog.wgsl) and for the rays that meet it (fog_rays.wgsl). A
// shader that reads it declares `fog_globals: FogGlobals`, a linear clamping
// `linear_samp`, and the media that are given at points (`grids.rs`):
// `medium_grids: array<MediumGrid, MOST_GRIDS>`, `medium_tiles:
// texture_3d<u32>` and `medium_points: texture_3d<f32>`.

// ── Fog config ──────────────────────────────────────────────────────────────
// A medium's evaluation parameters (`world_config` converts a world medium),
// and the pass's resolved state: `cs_resolve` writes the view range into one
// (`resolved_fog`), which the later kernels read as `fog`. It carries no medium
// of its own: every medium is a global or local media row.

struct FogUniforms {
    fog_enabled:               u32,
    fog_mode:                  u32,
    fog_density:               f32,
    fog_height_falloff:        f32,
    fog_start_distance:        f32,
    fog_max_distance:          f32,
    fog_height:                f32,
    fog_scattering_anisotropy: f32,
    fog_color:                 vec3<f32>,
    _pad_fog_color:            f32,
    fog_emissive:              vec3<f32>,
    _pad_fog_emissive:         f32,
}

const FOG_MODE_UNIFORM: u32 = 0u;
const FOG_MODE_HEIGHT: u32  = 1u;

struct FogGlobals {
    _reserved: u32,
    frame:       u32,
    /// 0 on the first frame or after a camera cut: ignore history.
    history_valid: u32,
    /// Weight of the current frame in the temporal blend. Lower = steadier, but
    /// slower to react to lights and shadows moving.
    temporal_blend: f32,
    time: f32,
    /// Last frame's camera jitter (NDC), to reproject into its unjittered grid.
    prev_jitter_x: f32,
    prev_jitter_y: f32,
    /// Seconds since the previous frame (smoke history advection).
    delta_time: f32,
    grid: vec3<u32>,
    enabled: u32,
    // Samples, volume bounds and the camera are in the frame's space:
    // relative to the frame's world origin, an f32 pair (hi + lo). Planet
    // centres are world anchors, rebased by it, and heights along world Y
    // add it back.
    origin_hi: vec4<f32>,
    origin_lo: vec4<f32>,
    // The world origin modulo SMOKE_PERIOD (m): smoke noise is anchored to
    // the world.
    noise_phase: vec4<f32>,
    // The wind (m/s) and how far it has taken the air (m): the frame's
    // (helio_frame_api::wind), zero in still air.
    wind: vec4<f32>,
    blown: vec4<f32>,
}

struct WorldMedium {
    enabled: u32, mode: u32, extinction: f32, height_falloff: f32,
    height: f32, anisotropy: f32,
    // Metres from the camera beyond which the sky alone lights it; 0: never.
    sky_lit_from: f32,
    // Not 0: which medium it is, whose values change by themselves.
    drifts: u32,
    albedo: vec3<f32>,
    // Not 0: it is as thick as the weather says at each point, 1 more than
    // which of its amounts it is (`fog_weather.wgsl`).
    map: u32,
    emission: vec3<f32>,
    // The coordinate-space slot it is in (0: the world).
    space: u32,
    // Heights above a planet: centre (world m), radius (m); radius 0: along Y.
    planet: vec4<f32>,
}
struct LocalMedium {
    bounds_min: vec4<f32>, bounds_max: vec4<f32>, medium: WorldMedium,
    edge_fade: f32,
    // Which of `medium_grids` says what it is at each point, from 1; the
    // medium's own values then scale that. 0: none does.
    grid: u32,
    _pad1: f32, _pad2: f32,
}

fn finite_clamp(v: f32, lo: f32, hi: f32) -> f32 {
    return select(lo, min(v, hi), v >= lo);
}

// Whether a medium in the space `slot` is there for a view, or a ray, of
// `space`: 0 one of every space, else a slot plus one (`Camera.view_info.w`,
// `scene_ray_space`).
fn medium_space_seen(space: u32, slot: u32) -> bool { return space == 0u || space == slot + 1u; }

fn world_medium_active(m: WorldMedium, space: u32) -> bool {
    return m.enabled != 0u && medium_space_seen(space, m.space) && (m.extinction > 0.0 || any(m.emission > vec3<f32>(0.0)));
}
fn local_medium_active(v: LocalMedium, space: u32) -> bool {
    return world_medium_active(v.medium, space) && all(v.bounds_max.xyz > v.bounds_min.xyz);
}

// ── Density ─────────────────────────────────────────────────────────────────

// No planet: heights along world Y (the post-process media).
const FLAT: vec4<f32> = vec4<f32>(0.0);

// A world position in the frame's space; the large terms cancel first.
fn in_frame(world: vec3<f32>) -> vec3<f32> {
    return (world - fog_globals.origin_hi.xyz) - fog_globals.origin_lo.xyz;
}

// Height of frame point `p`: its altitude over `planet` (world centre,
// radius), or its world Y without one.
fn medium_height(p: vec3<f32>, planet: vec4<f32>) -> f32 {
    if planet.w > 0.0 { return length(p - in_frame(planet.xyz)) - planet.w; }
    return (p.y + fog_globals.origin_hi.y) + fog_globals.origin_lo.y;
}

// Up at frame point `p`: away from `planet`'s centre, or +Y without one.
fn medium_up(p: vec3<f32>, planet: vec4<f32>) -> vec3<f32> {
    if planet.w > 0.0 { return normalize(p - in_frame(planet.xyz)); }
    return vec3<f32>(0.0, 1.0, 0.0);
}

fn density_at(p: vec3<f32>, config: FogUniforms, planet: vec4<f32>) -> f32 {
    var density = max(config.fog_density, 0.0);
    if config.fog_mode != FOG_MODE_UNIFORM {
        // Full density at or below fog_height, decaying exponentially above it.
        // max(h, 0) rather than h: without the clamp a point far below the base
        // gets exp(+large) and the grid fills with an opaque wall.
        let h = medium_height(p, planet) - config.fog_height;
        density *= exp(-max(h, 0.0) * max(config.fog_height_falloff, 0.0));
    }
    if config.fog_mode == 2u {
        let advected = (p + fog_globals.noise_phase.xyz - fog_globals.blown.xyz) * SMOKE_SCALE
            - SMOKE_RISE * (SMOKE_SCALE * fog_globals.time);
        let coarse = smoke_noise(advected);
        let detail = smoke_noise(advected * 2.07 + vec3<f32>(coarse * 1.7));
        let billow = smoothstep(0.25, 0.72, coarse * 0.7 + detail * 0.3);
        density *= billow * billow * 2.8;
    }
    return density;
}

fn smoke_hash(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
}

fn smoke_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(smoke_hash(i), smoke_hash(i + vec3<f32>(1,0,0)), u.x),
            mix(smoke_hash(i + vec3<f32>(0,1,0)), smoke_hash(i + vec3<f32>(1,1,0)), u.x), u.y),
        mix(mix(smoke_hash(i + vec3<f32>(0,0,1)), smoke_hash(i + vec3<f32>(1,0,1)), u.x),
            mix(smoke_hash(i + vec3<f32>(0,1,1)), smoke_hash(i + vec3<f32>(1,1,1)), u.x), u.y), u.z);
}

/// Billows of smoke a metre.
const SMOKE_SCALE: f32 = 0.24;
/// How fast it rises, m/s. The wind takes it along besides.
const SMOKE_RISE: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);
/// The velocity of the smoke's billows, for whoever looks up where they were.
fn smoke_velocity() -> vec3<f32> { return SMOKE_RISE + fog_globals.wind.xyz; }

// Stable (1-exp(-tau))/sigma_t, including the exact vacuum limit. The series
// avoids cancellation for thin media without suppressing their scattering.
fn segment_integral(sigma_t: f32, length: f32) -> f32 {
    let tau = sigma_t * length;
    if tau < 0.01 { return length * (1.0 - tau * 0.5 + tau * tau / 6.0 - tau * tau * tau / 24.0); }
    return (1.0 - exp(-tau)) / sigma_t;
}

// The optical depth of a global medium from `p` along `dir`: `steps` samples
// where it has no closed form.
fn global_optical_depth(config: FogUniforms, planet: vec4<f32>, p: vec3<f32>, dir: vec3<f32>, distance: f32, steps: u32) -> f32 {
    if config.fog_mode == 0u { return max(config.fog_density, 0.0) * distance; }
    var count = steps;
    var ahead = dir;
    if config.fog_mode != 2u {
        // Integrate the exponential height profile analytically. Order the
        // endpoints by height so the exponent never grows or overflows. Over
        // a planet, in the plane tangent at `p` (light segments are far
        // shorter than the planet's radius).
        let rise = dot(dir, medium_up(p, planet));
        let slope = abs(rise);
        if slope >= 1e-8 {
            let height = medium_height(p, planet);
            let low = min(height, height + rise * distance);
            let below = clamp((config.fog_height - low) / slope, 0.0, distance);
            let falloff = max(config.fog_height_falloff, 0.0);
            let start = exp(-max(low + below * slope - config.fog_height, 0.0) * falloff);
            return max(config.fog_density, 0.0) * (below + start * segment_integral(falloff * slope, distance - below));
        }
        // A level way: the density at `p` all along it.
        count = 1u;
        ahead = vec3<f32>(0.0);
    }
    let step = distance / f32(count);
    var tau = 0.0;
    for (var i = 0u; i < count; i++) {
        tau += density_at(p + ahead * ((f32(i) + 0.5) * step), config, planet) * step;
    }
    return tau;
}

// ── Media given at points ───────────────────────────────────────────────────

// `GpuGrid` (grids.rs): from the frame's space to blocks of the grid, and the
// box of the blocks it has. `high.w`: the most it stops a metre anywhere.
// `wisps`: where it begins in the pattern of its wisps, in blocks, and how many
// metres long a block is.
struct MediumGrid {
    rows: array<vec4<f32>, 3>,
    low: vec4<f32>,
    high: vec4<f32>,
    wisps: vec4<f32>,
}
const MOST_GRIDS: u32 = 128u;
// Blocks a side of a grid, a block's own points, those with its border, and
// the tiles of `medium_points` along x and y.
const GRID_SIDE: u32 = 8u;
const BLOCK_POINTS: f32 = 16.0;
const TILE_POINTS: f32 = 18.0;
const TILES_ACROSS: u32 = 8u;
const NO_TILE: u32 = 0xffffu;

// Frame point `p` in blocks of the grid.
fn grid_place(grid: u32, p: vec3<f32>) -> vec3<f32> {
    let at = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(medium_grids[grid].rows[0], at), dot(medium_grids[grid].rows[1], at),
        dot(medium_grids[grid].rows[2], at));
}

// Blocks a metre along `dir`.
fn grid_way(grid: u32, dir: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(medium_grids[grid].rows[0].xyz, dir), dot(medium_grids[grid].rows[1].xyz, dir),
        dot(medium_grids[grid].rows[2].xyz, dir));
}

// The tiles of the block at a place in the grid: what the medium is there, what
// it glows and how it moves (`NO_TILE`: nothing, not at all).
fn grid_tiles(grid: u32, at: vec3<f32>) -> vec3<u32> {
    if any(at < vec3<f32>(0.0)) || any(at >= vec3<f32>(f32(GRID_SIDE))) { return vec3<u32>(NO_TILE); }
    return textureLoad(medium_tiles, vec3<u32>(at) + vec3<u32>(0u, 0u, GRID_SIDE * grid), 0).xyz;
}

fn tile_at(tile: u32, at: vec3<f32>) -> vec4<f32> { return tile_within(tile, fract(at)); }

// A block's points at a place in it, 0 to 1: a point past its sides there is
// its border.
fn tile_within(tile: u32, within: vec3<f32>) -> vec4<f32> {
    if tile == NO_TILE { return vec4<f32>(0.0); }
    let corner = vec3<u32>(tile % TILES_ACROSS, tile / TILES_ACROSS % TILES_ACROSS, tile / (TILES_ACROSS * TILES_ACROSS));
    let point = vec3<f32>(corner) * TILE_POINTS + clamp(1.0 + within * BLOCK_POINTS, vec3<f32>(0.5), vec3<f32>(TILE_POINTS - 0.5));
    return textureSampleLevel(medium_points, linear_samp, point / vec3<f32>(textureDimensions(medium_points)), 0.0);
}

// Of a block: how wide the edge of a cube of them is. Two that meet have half
// each there, so that a ray along the plane between them meets the medium once,
// whichever side rounding puts it.
const CUBE_EDGE: f32 = 1e-3;
// Metres that the bounds of a grid's row are wider for it: more than that edge.
const GRID_SLACK: f32 = 0.01;

// How much of a medium is at a place in its grid: all of it but at its edge.
fn grid_part(grid: u32, place: vec3<f32>) -> f32 {
    let inside = min(place - medium_grids[grid].low.xyz, medium_grids[grid].high.xyz - place);
    let part = clamp(inside / CUBE_EDGE + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
    return part.x * part.y * part.z;
}

// The place in one of its blocks nearest a place in a grid.
fn grid_block(grid: u32, place: vec3<f32>) -> vec3<f32> {
    return clamp(place, medium_grids[grid].low.xyz, medium_grids[grid].high.xyz - 1e-5);
}

// What a medium given at points stops a metre at frame point `p`, before its
// row scales it.
fn grid_density(grid: u32, p: vec3<f32>) -> f32 {
    let place = grid_place(grid, p);
    let at = grid_block(grid, place);
    return tile_at(grid_tiles(grid, at).x, at).a * grid_part(grid, place);
}

// Where along `dir` from `p` the blocks are that a grid has.
fn grid_span(grid: u32, p: vec3<f32>, dir: vec3<f32>, distance: f32) -> vec2<f32> {
    return ray_box(grid_place(grid, p), grid_way(grid, dir), medium_grids[grid].low.xyz - 0.5 * CUBE_EDGE,
        medium_grids[grid].high.xyz + 0.5 * CUBE_EDGE, distance);
}

// Where along `dir` from `p` a local medium may be.
fn local_span(v: LocalMedium, p: vec3<f32>, dir: vec3<f32>, distance: f32) -> vec2<f32> {
    if v.grid == 0u { return ray_box(p, dir, v.bounds_min.xyz, v.bounds_max.xyz, distance); }
    let bounds = ray_box(p, dir, v.bounds_min.xyz - GRID_SLACK, v.bounds_max.xyz + GRID_SLACK, distance);
    if bounds.x >= bounds.y { return bounds; }
    let blocks = grid_span(v.grid - 1u, p, dir, distance);
    return vec2<f32>(max(bounds.x, blocks.x), min(bounds.y, blocks.y));
}

fn world_config(m: WorldMedium) -> FogUniforms {
    var f: FogUniforms;
    f.fog_enabled = m.enabled;
    f.fog_mode = m.mode;
    f.fog_density = finite_clamp(m.extinction, 0.0, 10000.0);
    f.fog_height_falloff = finite_clamp(m.height_falloff, 0.0, 10000.0);
    f.fog_height = m.height;
    return f;
}

fn local_shape(p: vec3<f32>, v: LocalMedium) -> f32 {
    let slack = select(0.0, GRID_SLACK, v.grid != 0u);
    if any(p < v.bounds_min.xyz - slack) || any(p > v.bounds_max.xyz + slack) { return 0.0; }
    if v.edge_fade <= 0.0 { return 1.0; }
    let edge = min(p - v.bounds_min.xyz, v.bounds_max.xyz - p);
    return smoothstep(0.0, v.edge_fade, min(edge.x, min(edge.y, edge.z)));
}

// The density of a local medium at `p`, whatever gives it.
fn local_density(p: vec3<f32>, v: LocalMedium) -> f32 {
    let config = world_config(v.medium);
    if v.grid != 0u { return config.fog_density * grid_density(v.grid - 1u, p) * local_shape(p, v); }
    return density_at(p, config, v.medium.planet) * local_shape(p, v);
}

// Clip the light segment to each local volume before quadrature; a small dense
// cloud must not disappear between samples of a much longer light ray.
fn ray_box(p: vec3<f32>, dir: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, distance: f32) -> vec2<f32> {
    var interval = vec2<f32>(0.0, distance);
    for (var axis = 0u; axis < 3u; axis++) {
        if abs(dir[axis]) < 1e-8 {
            if p[axis] < lo[axis] || p[axis] > hi[axis] { return vec2<f32>(0); }
        } else {
            let a = (lo[axis] - p[axis]) / dir[axis];
            let b = (hi[axis] - p[axis]) / dir[axis];
            interval.x = max(interval.x, min(a, b));
            interval.y = min(interval.y, max(a, b));
        }
    }
    return vec2<f32>(interval.x, max(interval.x, interval.y));
}
