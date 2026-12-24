// The fog's medium: what the rows say of a point, the same for the froxel grid
// (volumetric_fog.wgsl) and for the rays that meet it (fog_rays.wgsl). A
// shader that reads it declares `fog_globals: FogGlobals`.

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
}

struct WorldMedium {
    enabled: u32, mode: u32, extinction: f32, height_falloff: f32,
    height: f32, anisotropy: f32,
    // Metres from the camera beyond which the sky alone lights it; 0: never.
    sky_lit_from: f32, _pad: f32,
    albedo: vec3<f32>, _pad_albedo: f32,
    emission: vec3<f32>, _pad_emission: f32,
    // Heights above a planet: centre (world m), radius (m); radius 0: along Y.
    planet: vec4<f32>,
}
struct LocalMedium {
    bounds_min: vec4<f32>, bounds_max: vec4<f32>, medium: WorldMedium,
    edge_fade: f32, _pad0: f32, _pad1: f32, _pad2: f32,
}

fn finite_clamp(v: f32, lo: f32, hi: f32) -> f32 {
    return select(lo, min(v, hi), v >= lo);
}

fn world_medium_active(m: WorldMedium) -> bool {
    return m.enabled != 0u && (m.extinction > 0.0 || any(m.emission > vec3<f32>(0.0)));
}
fn local_medium_active(v: LocalMedium) -> bool {
    return world_medium_active(v.medium) && all(v.bounds_max.xyz > v.bounds_min.xyz);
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
        let advected = (p + fog_globals.noise_phase.xyz) * SMOKE_SCALE - SMOKE_DRIFT * fog_globals.time;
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

/// World-space velocity of the smoke pattern: density_at samples noise at
/// p * SMOKE_SCALE - SMOKE_DRIFT * time, so features travel at DRIFT / SCALE.
const SMOKE_SCALE: f32 = 0.24;
const SMOKE_DRIFT: vec3<f32> = vec3<f32>(0.10, 0.24, 0.055);
fn smoke_velocity() -> vec3<f32> { return SMOKE_DRIFT / SMOKE_SCALE; }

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
    if any(p < v.bounds_min.xyz) || any(p > v.bounds_max.xyz) { return 0.0; }
    if v.edge_fade <= 0.0 { return 1.0; }
    let edge = min(p - v.bounds_min.xyz, v.bounds_max.xyz - p);
    return smoothstep(0.0, v.edge_fade, min(edge.x, min(edge.y, edge.z)));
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
