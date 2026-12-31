//!use helio_prelude
//!use frame_media
//!use light_list
//!use frame_sky
//!use shadow_atlas
//!use shadow_lookup
//!use shadow_visibility
//!use coarse_sun_frame_row
//!use coarse_sun_visibility
//!use ray_fog_map_reach
//!use ray_fog_light_reach
//!use sun_occlusion
//!use sun_transmittance
//!use ray_fog_sun_terrain
//!use ray_fog_sun_clouds
//!use frame_wind

// ── Ray fog: resolve and march ───────────────────────────────────────────────
//
// A medium that is only seen where light crosses it. It adds in-scattered light
// and nothing else: no extinction, no ambient, no sky term. For each pixel of a
// reduced-resolution grid the march integrates, along the view ray,
//
//     S = sum over steps of  sigma(x) * phase(cos) * L_light * V_light(x) * dt
//
// from the eye to the nearest of the surface, the medium's range and the
// volume's exit, then bounds it with a soft knee relative to the lights
// themselves (`soft_cap`): the sun's scattering and the local lights' each
// have their own, so a lamp never raises the sun's. Every loop here has a constant bound (the constants below, which
// `helio_pass_ray_fog` tests against its own): a step count, a light count or a
// volume count the data decides would let one shader run long enough for the
// driver to reset the device.
//
//   cs_resolve  one group: which global row this view takes, which lights are
//               suns (flagged to take part), and for each volume the local
//               lights that reach it.
//   cs_march    one thread per grid pixel.
//
// What reaches a sample past its casters is `light_reach`, one of two
// (`//!use ray_fog_light_reach`): the shadow maps' (`ray_fog_mapped.wgsl` over
// `ray_fog_maps.wgsl`, one comparison a step against the dynamic and the static
// casters), or a ray a step against the frame's meshes (`ray_fog_rays.wgsl`).
//
// A sun is also dimmed by what neither holds, as the volumetric fog's shafts
// are: the terrain's sun occlusion (`//!use ray_fog_sun_terrain`) and the media
// above and in the scene, clouds first (`//!use ray_fog_sun_clouds`). Each is 1
// where the setting is off.

const MAX_GLOBAL_ROWS: u32 = 8u;
const MAX_VOLUMES: u32 = 64u;
const MAX_SCENE_VOLUMES: u32 = 1024u;
const MAX_PIXEL_VOLUMES: u32 = 8u;
const MAX_VOLUME_LIGHTS: u32 = 8u;
const MAX_SUNS: u32 = 2u;
const MAX_LIGHT_SCAN: u32 = 256u;
const MAX_STEPS: u32 = 32u;
const TAP_BUDGET: u32 = 64u;
const NONE: u32 = 0xffffffffu;
const NEAR_METRES: f32 = 0.05;
// A light's lateral softening when the ray passes through it (metres).
const MIN_LIGHT_DISTANCE: f32 = 0.05;
// A volume's lights: all, the sun only, the local lights only.
const LIGHTS_ALL: u32 = 0u;
const LIGHTS_SUN_ONLY: u32 = 1u;
const LIGHTS_LOCAL_ONLY: u32 = 2u;
const MODE_WISPY: u32 = 1u;
const SHAPE_BOX: u32 = 0u;
// Debug views the composite paints from `info`.
const DEFAULT_SHAFT_CAP: f32 = 0.25;
// The largest value a half-float texel holds: a brighter result is stored as it.
const HALF_MAX: f32 = 65504.0;

struct RayFogGlobals {
    // The frame's world origin (hi + lo): heights are world heights.
    origin_hi: vec4<f32>,
    origin_lo: vec4<f32>,
    // The statistics' counters in the frame's stats buffer: pixels, taps, taps cut, cap hits.
    stat_slots: vec4<u32>,
    low_size: vec2<u32>,
    full_size: vec2<u32>,
    view_id: u32,
    frame: u32,
    steps: u32,
    local_lights: u32,
    flutter: f32,
    time: f32,
    // The stats counter of the ray tier's rays stopped at their candidate bounds.
    rays_cut_slot: u32,
    // The setting's farthest march, m: what the sun's cascades were asked to cover.
    max_distance: f32,
    // The setting's ceiling over every brightness cap (0: none).
    shaft_cap: f32,
    // The stats counters: volumes marched, volumes dropped, and whether the
    // volume rows are full (more may exist than were considered).
    volumes_slot: u32,
    dropped_slot: u32,
    full_slot: u32,
    // The stats counter of pixels whose result was not a number.
    nonfinite_slot: u32,
    // 0, or what to draw in place of the fog (`debug_colour`).
    debug_view: u32,
    // The stats counters of the sun's four cascades: a texel's side in mm and the
    // tile's side in texels (`report_sun_cascades`, where the maps are read).
    cascade_texel_slots: vec4<u32>,
    cascade_tile_slots: vec4<u32>,
}

struct GlobalRow {
    is_active: u32,
    view_id: u32,
    enabled: u32,
    steps: u32,
    density: f32,
    anisotropy: f32,
    intensity: f32,
    max_distance: f32,
    // rgb tint, w the shaft cap.
    tint: vec4<f32>,
    height_falloff: f32,
    height: f32,
    // The coordinate-space slot it is in (0: the world).
    space: u32,
    _p1: f32,
}

struct VolumeRow {
    inv0: vec4<f32>,
    inv1: vec4<f32>,
    inv2: vec4<f32>,
    enabled: u32,
    shape: u32,
    mode: u32,
    lights: u32,
    density: f32,
    anisotropy: f32,
    intensity: f32,
    max_distance: f32,
    // rgb tint, w the edge falloff.
    tint: vec4<f32>,
    // scale, speed, contrast, warp.
    wisp: vec4<f32>,
    // xyz drift (m/s, in the volume's axes), w how much the level's wind carries it.
    drift: vec4<f32>,
    // half extents in metres, w the detail.
    extent: vec4<f32>,
    // Multiplies its steps (0 is 1).
    quality_bias: f32,
    // The coordinate-space slot it is in (0: the world).
    space: u32,
    _p0: f32,
    _p1: f32,
}

struct Resolved {
    global_row: u32,
    sun_count: u32,
    sun_a: u32,
    sun_b: u32,
    // The volumes this view marches (`volumes` lists their rows).
    volume_count: u32,
    lights_dropped: u32,
    volumes_dropped: u32,
    _p1: u32,
    vol_light_count: array<u32, 64>,
    vol_lights: array<u32, 512>,
    volumes: array<u32, 64>,
    // What the atmosphere leaves of each marched sun (rgb) at the eye: the march
    // ends within its reach, over which the air's effect hardly changes.
    sun_air: array<vec4<f32>, 2>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> g: RayFogGlobals;
@group(0) @binding(2) var<storage, read> lights: array<GpuLight>;
// 3 to 5 and 18 to 21 are `light_reach`'s.
@group(0) @binding(7) var scene_depth: texture_depth_2d;
@group(0) @binding(8) var<storage, read> global_rows: array<GlobalRow>;
@group(0) @binding(9) var<storage, read> volume_rows: array<VolumeRow>;
@group(0) @binding(10) var<storage, read_write> resolved: Resolved;
@group(0) @binding(11) var noise: texture_3d<f32>;
@group(0) @binding(12) var noise_samp: sampler;
@group(0) @binding(13) var out_scatter: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var out_info: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var<storage, read_write> stats: array<atomic<u32>>;
// The frame's wind (zero without one).
@group(0) @binding(17) var<uniform> frame_wind: FrameWind;
// The frame's sky (zeroed without an atmosphere): the air the suns' light crosses.
@group(0) @binding(22) var<uniform> sky_frame: SkyFrame;

// ── Resolve ──────────────────────────────────────────────────────────────────

fn cross_inverse_columns(a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>) -> mat3x3<f32> {
    // The inverse of the matrix with rows a0, a1, a2: its columns are the rows'
    // cross products over the determinant.
    let c0 = cross(a1, a2);
    let c1 = cross(a2, a0);
    let c2 = cross(a0, a1);
    let det = dot(a0, c0);
    let s = select(0.0, 1.0 / det, abs(det) > 1e-20);
    return mat3x3<f32>(c0 * s, c1 * s, c2 * s);
}

// What the atmosphere leaves of the sun in `slot` at the eye, as surfaces take it
// (the lights' `light_air`): 1 for a sun of another space and without an
// atmosphere.
fn sun_air_at_eye(slot: u32) -> vec4<f32> {
    if slot == NONE { return vec4<f32>(1.0); }
    let light = lights[slot];
    if light_space(light) != 0u { return vec4<f32>(1.0); }
    let toward = light_arrival(light, cameras[0].position_near.xyz).L;
    return vec4<f32>(sky_transmittance_towards(sky_frame, vec3<f32>(0.0), toward), 1.0);
}

@compute @workgroup_size(64)
fn cs_resolve(@builtin(local_invocation_index) lid: u32) {
    let scan = min(arrayLength(&lights), MAX_LIGHT_SCAN);
    if lid == 0u {
        // The view's row: an exact view id beats the all-view fallback; the lowest row wins ties.
        var exact = NONE;
        var fallback = NONE;
        let rows = min(arrayLength(&global_rows), MAX_GLOBAL_ROWS);
        for (var i = 0u; i < MAX_GLOBAL_ROWS; i++) {
            if i >= rows { break; }
            let r = global_rows[i];
            if r.is_active == 0u || !helio_camera_sees_space(cameras[0], r.space) { continue; }
            if r.view_id == g.view_id && exact == NONE { exact = i; }
            if r.view_id == 0xffffffffu && fallback == NONE { fallback = i; }
        }
        let pick = select(fallback, exact, exact != NONE);
        if pick != NONE && global_rows[pick].enabled == 0u {
            resolved.global_row = NONE;
        } else {
            resolved.global_row = pick;
        }
    }
    if lid == 1u {
        var suns = 0u;
        var dropped = 0u;
        var a = NONE;
        var b = NONE;
        for (var i = 0u; i < MAX_LIGHT_SCAN; i++) {
            if i >= scan { break; }
            let l = lights[i];
            if light_is_sun(l) && l.god_rays_enabled != 0u && helio_camera_sees_space(cameras[0], light_space(l)) {
                if suns == 0u { a = i; } else if suns == 1u { b = i; } else { dropped++; }
                suns++;
            }
        }
        resolved.sun_count = min(suns, MAX_SUNS);
        resolved.sun_a = a;
        resolved.sun_b = b;
        resolved.lights_dropped = dropped;
        resolved.sun_air[0] = sun_air_at_eye(a);
        resolved.sun_air[1] = sun_air_at_eye(b);
    }
    if lid == 2u {
        pick_volumes();
    }
    storageBarrier();
    // One thread per marched volume: the local lights that reach it.
    let v = lid;
    var count = 0u;
    if v < resolved.volume_count {
        let row = volume_rows[resolved.volumes[v]];
        if row.lights != LIGHTS_SUN_ONLY {
            let sphere = volume_sphere(row);
            for (var i = 0u; i < MAX_LIGHT_SCAN; i++) {
                if i >= scan { break; }
                let l = lights[i];
                let local = l.light_type == LIGHT_POINT || l.light_type == LIGHT_SPOT;
                if local && helio_camera_sees_space(cameras[0], light_space(l)) && l.god_rays_enabled != 0u && l.color_intensity.w > 0.0
                    && distance(l.position_range.xyz, sphere.xyz) <= l.position_range.w + sphere.w {
                    if count < MAX_VOLUME_LIGHTS {
                        resolved.vol_lights[v * MAX_VOLUME_LIGHTS + count] = i;
                        count++;
                    }
                }
            }
        }
    }
    resolved.vol_light_count[v] = count;
}

// A sphere around a volume (xyz centre, w radius), in the frame's space.
fn volume_sphere(row: VolumeRow) -> vec4<f32> {
    let m = cross_inverse_columns(row.inv0.xyz, row.inv1.xyz, row.inv2.xyz);
    let centre = m * (-vec3<f32>(row.inv0.w, row.inv1.w, row.inv2.w));
    return vec4<f32>(centre, sqrt(dot(m[0], m[0]) + dot(m[1], m[1]) + dot(m[2], m[2])));
}

// Whether any ray of the view can cross the sphere: outside none of the four
// side planes (all through the eye, so what is behind the camera is outside).
// The radius is widened a little: the rays are jittered within their pixel.
fn sphere_in_view(sphere: vec4<f32>) -> bool {
    let m = cameras[0].view_proj;
    let x = vec4<f32>(m[0].x, m[1].x, m[2].x, m[3].x);
    let y = vec4<f32>(m[0].y, m[1].y, m[2].y, m[3].y);
    let w = vec4<f32>(m[0].w, m[1].w, m[2].w, m[3].w);
    let radius = sphere.w * 1.02 + 0.1;
    var planes = array<vec4<f32>, 4>(w + x, w - x, w + y, w - y);
    for (var i = 0u; i < 4u; i++) {
        let plane = planes[i];
        if dot(plane.xyz, sphere.xyz) + plane.w < -radius * length(plane.xyz) { return false; }
    }
    return true;
}

// The volumes this view marches: those its rays can cross, and of more than
// MAX_VOLUMES the nearest to the camera (from inside one the distance is 0),
// the denser first at the same distance. Listed in row order, so with no more
// than MAX_VOLUMES the march visits them as the rows lie.
fn pick_volumes() {
    var distances: array<f32, 64>;
    var densities: array<f32, 64>;
    var picked: array<u32, 64>;
    var count = 0u;
    var in_view = 0u;
    let eye = cameras[0].position_near.xyz;
    let rows = min(arrayLength(&volume_rows), MAX_SCENE_VOLUMES);
    for (var r = 0u; r < MAX_SCENE_VOLUMES; r++) {
        if r >= rows { break; }
        if volume_rows[r].enabled == 0u || !helio_camera_sees_space(cameras[0], volume_rows[r].space) { continue; }
        let row = volume_rows[r];
        let sphere = volume_sphere(row);
        if !sphere_in_view(sphere) { continue; }
        in_view++;
        let d = max(distance(sphere.xyz, eye) - sphere.w, 0.0);
        // Its place among the picked, best first.
        var place = count;
        for (var i = 0u; i < MAX_VOLUMES; i++) {
            if i >= count { break; }
            if d < distances[i] || (d == distances[i] && row.density > densities[i]) {
                place = i;
                break;
            }
        }
        if place >= MAX_VOLUMES { continue; }
        // The rest moves down; the last falls off a full list.
        var end = min(count, MAX_VOLUMES - 1u);
        for (var i = 0u; i < MAX_VOLUMES; i++) {
            if end <= place { break; }
            distances[end] = distances[end - 1u];
            densities[end] = densities[end - 1u];
            picked[end] = picked[end - 1u];
            end--;
        }
        distances[place] = d;
        densities[place] = row.density;
        picked[place] = r;
        count = min(count + 1u, MAX_VOLUMES);
    }
    // Back into row order.
    for (var i = 1u; i < MAX_VOLUMES; i++) {
        if i >= count { break; }
        let row = picked[i];
        var place = i;
        for (var k = 0u; k < MAX_VOLUMES; k++) {
            if place == 0u { break; }
            if picked[place - 1u] <= row { break; }
            picked[place] = picked[place - 1u];
            place--;
        }
        picked[place] = row;
    }
    for (var i = 0u; i < MAX_VOLUMES; i++) {
        if i >= count { break; }
        resolved.volumes[i] = picked[i];
    }
    resolved.volume_count = count;
    resolved.volumes_dropped = in_view - count;
    atomicAdd(&stats[g.volumes_slot], count);
    atomicAdd(&stats[g.dropped_slot], in_view - count);
    if rows == MAX_SCENE_VOLUMES && volume_rows[MAX_SCENE_VOLUMES - 1u].enabled != 0u {
        atomicAdd(&stats[g.full_slot], 1u);
    }
}

// ── March helpers ────────────────────────────────────────────────────────────

var<private> taps_used: u32;
var<private> taps_cut: u32;
var<private> rays_cut: u32;
var<private> acc_sun: vec3<f32>;
var<private> acc_local: vec3<f32>;
var<private> acc_sun_cap: vec3<f32>;
var<private> acc_local_cap: vec3<f32>;
var<private> acc_weighted_t: f32;
var<private> acc_weight: f32;
var<private> pixel_jitter: f32;
var<private> pixel_origin: vec3<f32>;
var<private> pixel_dir: vec3<f32>;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// A frame's jitter for this pixel: interleaved gradient noise advanced by the
// golden ratio, so a pixel's samples cover the step cell over the frames.
fn pixel_noise(px: vec2<u32>) -> f32 {
    let ign = fract(52.9829189 * fract(dot(vec2<f32>(px), vec2<f32>(0.06711056, 0.00583715))));
    return fract(ign + 0.61803398875 * f32(g.frame % 64u));
}

fn sun_slot(i: u32) -> u32 {
    return select(resolved.sun_b, resolved.sun_a, i == 0u);
}

// What of the light reaches `p` (1 lit, by colour past glass), or -1 when the
// pixel's tap budget is spent (the sample is dropped and counted).
fn light_visibility(light: GpuLight, p: vec3<f32>) -> vec3<f32> {
    if taps_used >= TAP_BUDGET {
        taps_cut++;
        return vec3<f32>(-1.0);
    }
    taps_used++;
    return light_reach(light, p);
}

// The tileable noise a wispy volume and the sun's flutter read.
fn noise_at(q: vec3<f32>) -> vec2<f32> {
    return textureSampleLevel(noise, noise_samp, q, 0.0).rg;
}

// A volume's local coordinates of frame point `p`: its unit shape is [-1, 1]^3
// (a box) or the unit ball (a sphere or ellipsoid).
fn volume_local(v: VolumeRow, p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(v.inv0.xyz, p) + v.inv0.w,
        dot(v.inv1.xyz, p) + v.inv1.w,
        dot(v.inv2.xyz, p) + v.inv2.w,
    );
}

// 0 outside .. 1 inside, fading over the edge falloff (a fraction of the half extent).
fn volume_shape(v: VolumeRow, u: vec3<f32>) -> f32 {
    var d = length(u);
    if v.shape == SHAPE_BOX { d = max(abs(u.x), max(abs(u.y), abs(u.z))); }
    if d >= 1.0 { return 0.0; }
    let edge = v.tint.w;
    if edge <= 0.0 { return 1.0; }
    return smoothstep(0.0, edge, 1.0 - d);
}

// How far the wisps have travelled, in wisps: the authored drift at the wisps'
// own speed, and how far the wind has taken the air (m along the volume's axes)
// at the share of it they follow (`helio_pass_ray_fog::reference::wisp_offset`).
fn wisp_offset(v: VolumeRow, blown: vec3<f32>, scale: f32, time: f32) -> vec3<f32> {
    return (v.drift.xyz * v.wisp.y * time + blown * v.drift.w) / scale;
}

// The wisp multiplier at metres `m` from the volume's centre, along its axes
//
fn wisp_density(v: VolumeRow, m: vec3<f32>, blown: vec3<f32>) -> f32 {
    let scale = max(v.wisp.x, 0.01);
    let offset = wisp_offset(v, blown, scale, g.time);
    // The tile spans four features (the base octave), so `scale` is about one wisp's size.
    let q = (m / scale - offset) * 0.25;
    let warp = noise_at(q * 0.5 + vec3<f32>(0.37, 0.11, 0.73)).g - 0.5;
    let n = noise_at(q + warp * v.wisp.w * 0.25).r;
    let k = clamp((n - 0.5) * v.wisp.z + 0.5, 0.0, 1.0);
    // The detail: a second, finer octave's share.
    let fine = noise_at(q * 2.1 + warp * v.wisp.w * 0.125 + vec3<f32>(0.5, 0.2, 0.9)).r;
    let shaped = mix(k, clamp((fine - 0.5) * v.wisp.z + 0.5, 0.0, 1.0), clamp(v.extent.w, 0.0, 1.0));
    return shaped * shaped * (3.0 - 2.0 * shaped);
}

// The ray's interval inside a volume's shape, clipped to [t_min, t_max]; x > y: none.
fn volume_interval(v: VolumeRow, o: vec3<f32>, d: vec3<f32>, t_min: f32, t_max: f32) -> vec2<f32> {
    let a = vec3<f32>(dot(v.inv0.xyz, d), dot(v.inv1.xyz, d), dot(v.inv2.xyz, d));
    let b = volume_local(v, o);
    var lo = t_min;
    var hi = t_max;
    if v.shape == SHAPE_BOX {
        for (var i = 0u; i < 3u; i++) {
            if abs(a[i]) < 1e-9 {
                if abs(b[i]) >= 1.0 { return vec2<f32>(1.0, 0.0); }
            } else {
                let t1 = (-1.0 - b[i]) / a[i];
                let t2 = (1.0 - b[i]) / a[i];
                lo = max(lo, min(t1, t2));
                hi = min(hi, max(t1, t2));
            }
        }
    } else {
        let qa = dot(a, a);
        let qb = dot(a, b);
        let qc = dot(b, b) - 1.0;
        let disc = qb * qb - qa * qc;
        if disc < 0.0 || qa < 1e-18 { return vec2<f32>(1.0, 0.0); }
        let s = sqrt(disc);
        lo = max(lo, (-qb - s) / qa);
        hi = min(hi, (-qb + s) / qa);
    }
    return vec2<f32>(lo, hi);
}

// The part of [t0, t1] of the ray that a point or spot light reaches: inside
// its range and, for a spot under a half turn, its outer cone. Both are convex,
// so it is one interval; x >= y: none
// (`helio_pass_ray_fog::reference::lit_interval`).
fn lit_interval(light: GpuLight, o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32) -> vec2<f32> {
    let m = o - light.position_range.xyz;
    let md = dot(m, d);
    let range = light.position_range.w;
    let disc = md * md - (dot(m, m) - range * range);
    if disc <= 0.0 { return vec2<f32>(1.0, 0.0); }
    var lo = max(t0, -md - sqrt(disc));
    var hi = min(t1, -md + sqrt(disc));
    let c = light.direction_outer.w;
    if light.light_type != LIGHT_SPOT || c <= 0.0 { return vec2<f32>(lo, hi); }
    let axis = light.direction_outer.xyz;
    let da = dot(d, axis);
    let ma = dot(m, axis);
    // Inside the double cone where qa t^2 + 2 qb t + qc >= 0; its forward half
    // is where ma + t da >= 0.
    let qa = da * da - c * c;
    let qb = da * ma - c * c * md;
    let qc = ma * ma - c * c * dot(m, m);
    let q = qb * qb - qa * qc;
    if abs(qa) < 1e-7 {
        // The ray runs parallel to the cone's side: one crossing.
        if abs(qb) < 1e-9 { return vec2<f32>(1.0, 0.0); }
        let t = -qc / (2.0 * qb);
        if qb > 0.0 { lo = max(lo, t); } else { hi = min(hi, t); }
        if ma + 0.5 * (lo + hi) * da < 0.0 { return vec2<f32>(1.0, 0.0); }
        return vec2<f32>(lo, hi);
    }
    // A ray along the cone (qa > 0) always meets it: q only rounds below zero.
    if qa < 0.0 && q <= 0.0 { return vec2<f32>(1.0, 0.0); }
    let root = sqrt(max(q, 0.0));
    let r_near = min((-qb - root) / qa, (-qb + root) / qa);
    let r_far = max((-qb - root) / qa, (-qb + root) / qa);
    if qa < 0.0 {
        lo = max(lo, r_near);
        hi = min(hi, r_far);
        if ma + 0.5 * (r_near + r_far) * da < 0.0 { return vec2<f32>(1.0, 0.0); }
    } else if da > 0.0 {
        lo = max(lo, r_far);
    } else {
        hi = min(hi, r_near);
    }
    return vec2<f32>(lo, hi);
}

// What a white surface takes from a local light, per unit of `cap_scale`, as the
// knee's reference for a ray that sees [t0, t1] of a medium: its intensity over
// the mean squared distance of the part it lights. An intensity is per solid
// angle (candela), so without the distance it is what a surface a metre away
// takes, whatever the light's size in the picture. The mean is of the distance
// squared, not of the inverse square, so a ray through the lamp itself does not
// raise it without bound (`helio_pass_ray_fog::reference::local_reference`).
fn local_reference(light: GpuLight, o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32) -> vec3<f32> {
    let span = lit_interval(light, o, d, t0, t1);
    if span.x >= span.y { return vec3<f32>(0.0); }
    let to_light = light.position_range.xyz - o;
    let tc = dot(to_light, d);
    let away = to_light - d * tc;
    let a = span.x - tc;
    let b = span.y - tc;
    let mean_d2 = dot(away, away) + (a * a + a * b + b * b) / 3.0;
    return light.color_intensity.xyz * (light.color_intensity.w / max(mean_d2, MIN_LIGHT_DISTANCE * MIN_LIGHT_DISTANCE));
}

// One light's scattering at sample `p`: `weight` is sigma times the step's length.
fn add_light(light: GpuLight, p: vec3<f32>, weight: f32, aniso: f32, gain: vec3<f32>, is_sun: bool) {
    let arrival = light_arrival(light, p);
    if max(arrival.radiance.x, max(arrival.radiance.y, arrival.radiance.z)) <= 0.0 { return; }
    var visibility = light_visibility(light, p);
    if visibility.x < 0.0 { return; }
    if is_sun && any(visibility > vec3<f32>(0.0)) {
        let from_eye = p - cameras[0].position_near.xyz;
        visibility *= sun_terrain(from_eye) * sun_clouds(arrival.L, from_eye);
    }
    if is_sun && g.flutter > 0.0 {
        // Leaves move: a slow noise dims the light by up to `flutter`.
        let f = noise_at(p * 0.043 + vec3<f32>(g.time * 0.021, 0.0, g.time * 0.017)).r;
        visibility *= 1.0 - g.flutter * f;
    }
    let phase = helio_hg_phase(dot(pixel_dir, arrival.L), aniso);
    let contribution = arrival.radiance * visibility * (gain * (weight * phase));
    if is_sun { acc_sun += contribution; } else { acc_local += contribution; }
    let lum = luminance(contribution);
    acc_weight += lum;
    acc_weighted_t += lum * dot(p - pixel_origin, pixel_dir);
}

struct RayFogMedium {
    // 0 the view's global row, 1 a volume.
    kind: u32,
    // The medium's row.
    index: u32,
    // A volume's place in the resolved list, where its lights are.
    slot: u32,
    density: f32,
    anisotropy: f32,
    gain: vec3<f32>,
    use_sun: bool,
    use_local: bool,
    shaft_cap: f32,
    /// How far the wind has taken the air, m.
    blown: vec3<f32>,
}

// The knee's share `asked` for, under the setting's ceiling.
fn limited_cap(asked: f32) -> f32 {
    if g.shaft_cap > 0.0 { return min(asked, g.shaft_cap); }
    return asked;
}

// A volume's steps: the view's volume steps times its quality bias
// (`helio_pass_ray_fog::reference::volume_steps`).
fn volume_steps(steps: u32, bias: f32) -> u32 {
    let scale = select(1.0, clamp(bias, 0.5, 2.0), bias > 0.0);
    return clamp(u32(f32(steps) * scale + 0.5), 1u, MAX_STEPS);
}

// Integrates the medium over [t0, t1] with `n` steps (at most MAX_STEPS).
fn integrate(med: RayFogMedium, t0: f32, t1: f32, n_steps: u32, offset: f32) {
    let len = t1 - t0;
    if len <= 0.0 { return; }
    let n = clamp(n_steps, 1u, MAX_STEPS);
    let cap_scale = med.shaft_cap / HELIO_PI;
    var vol: VolumeRow;
    var is_vol = med.kind == 1u;
    var lights_n = 0u;
    var eq_light = NONE;
    var eq_h = 1.0;
    var eq_tc = 0.0;
    var eq_a = 0.0;
    var eq_b = 0.0;
    if is_vol {
        vol = volume_rows[med.index];
        if med.use_local {
            lights_n = min(resolved.vol_light_count[med.slot], MAX_VOLUME_LIGHTS);
        }
    }
    // The same along the volume's axes.
    var blown = vec3<f32>(0.0);
    if is_vol {
        blown = vec3<f32>(dot(vol.inv0.xyz, med.blown), dot(vol.inv1.xyz, med.blown), dot(vol.inv2.xyz, med.blown)) * vol.extent.xyz;
    }
    // The cap's reference: what a white diffuse surface receives from each light.
    var sun_cap = vec3<f32>(0.0);
    var local_cap = vec3<f32>(0.0);
    if med.use_sun {
        for (var s = 0u; s < MAX_SUNS; s++) {
            if s >= resolved.sun_count { break; }
            let l = lights[sun_slot(s)];
            // A directional light's intensity is already what a surface takes (lux).
            sun_cap += l.color_intensity.xyz * resolved.sun_air[s].rgb * (l.color_intensity.w * cap_scale);
        }
    }
    var best_h = 1e30;
    for (var k = 0u; k < MAX_VOLUME_LIGHTS; k++) {
        if k >= lights_n { break; }
        let li = resolved.vol_lights[med.slot * MAX_VOLUME_LIGHTS + k];
        let l = lights[li];
        local_cap += local_reference(l, pixel_origin, pixel_dir, t0, t1) * cap_scale;
        // Equiangular sampling around the light the ray passes nearest.
        let to_light = l.position_range.xyz - pixel_origin;
        let tc = dot(to_light, pixel_dir);
        let h = max(length(to_light - pixel_dir * tc), MIN_LIGHT_DISTANCE);
        if h < best_h {
            best_h = h;
            eq_light = li;
            eq_h = h;
            eq_tc = tc;
        }
    }
    // Media take the largest reference, never the sum: two volumes do not double the knee.
    acc_sun_cap = max(acc_sun_cap, sun_cap);
    acc_local_cap = max(acc_local_cap, local_cap);
    // No step can add anything (nothing scatters, or nothing lights it): none is walked.
    let lit_by_sun = med.use_sun && resolved.sun_count > 0u;
    if med.density <= 0.0 || all(med.gain == vec3<f32>(0.0)) || (!lit_by_sun && lights_n == 0u) {
        return;
    }
    var floor_height = 0.0;
    var falloff = 0.0;
    if !is_vol {
        floor_height = global_rows[med.index].height;
        falloff = global_rows[med.index].height_falloff;
    }
    if eq_light != NONE {
        eq_a = atan((t0 - eq_tc) / eq_h);
        eq_b = atan((t1 - eq_tc) / eq_h);
        if eq_b - eq_a < 1e-5 { eq_light = NONE; }
    }
    for (var i = 0u; i < MAX_STEPS; i++) {
        if i >= n { break; }
        let u = (f32(i) + offset) / f32(n);
        var t = t0 + u * len;
        var w = len / f32(n);
        if eq_light != NONE {
            let theta = mix(eq_a, eq_b, u);
            t = clamp(eq_tc + eq_h * tan(theta), t0, t1);
            let dx = t - eq_tc;
            w = (eq_b - eq_a) * (eq_h * eq_h + dx * dx) / (eq_h * f32(n));
        }
        let p = pixel_origin + pixel_dir * t;
        var sigma = med.density;
        if is_vol {
            let u_local = volume_local(vol, p);
            sigma *= volume_shape(vol, u_local);
            if sigma > 0.0 && vol.mode == MODE_WISPY {
                sigma *= wisp_density(vol, u_local * vol.extent.xyz, blown);
            }
        } else {
            let height = p.y + (g.origin_hi.y + g.origin_lo.y);
            sigma *= exp(-max(height - floor_height, 0.0) * falloff);
        }
        if sigma <= 0.0 { continue; }
        let weight = sigma * w;
        if med.use_sun {
            for (var s = 0u; s < MAX_SUNS; s++) {
                if s >= resolved.sun_count { break; }
                add_light(lights[sun_slot(s)], p, weight, med.anisotropy, med.gain * resolved.sun_air[s].rgb, true);
            }
        }
        for (var k = 0u; k < MAX_VOLUME_LIGHTS; k++) {
            if k >= lights_n { break; }
            add_light(lights[resolved.vol_lights[med.slot * MAX_VOLUME_LIGHTS + k]], p, weight, med.anisotropy, med.gain, false);
        }
    }
}

// The soft knee: S_out = cap * (1 - exp(-S / cap)) per channel, so the sum of
// what the light supplies cannot burn the picture however dense the medium.
fn soft_cap(s: vec3<f32>, cap: vec3<f32>) -> vec3<f32> {
    let c = max(cap, vec3<f32>(1e-6));
    return c * (vec3<f32>(1.0) - exp(-max(s, vec3<f32>(0.0)) / c));
}

// How far into its knee a sum is, the worst channel (1 at the cap).
fn knee_share(s: vec3<f32>, cap: vec3<f32>) -> f32 {
    let r = s / max(cap, vec3<f32>(1e-6));
    return max(r.x, max(r.y, r.z));
}

// Neither an infinity nor a NaN, told by the exponent bits: a compiler may
// assume there is no NaN and fold `v == v` away.
fn all_finite(v: vec3<f32>) -> bool {
    return all((bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u));
}

var<workgroup> wg_pixels: atomic<u32>;
var<workgroup> wg_taps: atomic<u32>;
var<workgroup> wg_cut: atomic<u32>;
var<workgroup> wg_cap_hits: atomic<u32>;
var<workgroup> wg_rays_cut: atomic<u32>;
var<workgroup> wg_nonfinite: atomic<u32>;

@compute @workgroup_size(8, 8)
fn cs_march(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        atomicStore(&wg_pixels, 0u);
        atomicStore(&wg_taps, 0u);
        atomicStore(&wg_cut, 0u);
        atomicStore(&wg_cap_hits, 0u);
        atomicStore(&wg_rays_cut, 0u);
        atomicStore(&wg_nonfinite, 0u);
    }
    // Once a view: the cascades the shafts are read from, as solved this frame.
    if all(gid.xy == vec2<u32>(0u)) { report_sun_cascades(); }
    workgroupBarrier();
    let inside = all(gid.xy < g.low_size);
    if inside {
        taps_used = 0u;
        taps_cut = 0u;
        rays_cut = 0u;
        acc_sun = vec3<f32>(0.0);
        acc_local = vec3<f32>(0.0);
        acc_sun_cap = vec3<f32>(0.0);
        acc_local_cap = vec3<f32>(0.0);
        acc_weighted_t = 0.0;
        acc_weight = 0.0;
        march_pixel(gid.xy);
    }
    workgroupBarrier();
    if lid == 0u {
        atomicAdd(&stats[g.stat_slots.x], atomicLoad(&wg_pixels));
        atomicAdd(&stats[g.stat_slots.y], atomicLoad(&wg_taps));
        atomicAdd(&stats[g.stat_slots.z], atomicLoad(&wg_cut));
        atomicAdd(&stats[g.stat_slots.w], atomicLoad(&wg_cap_hits));
        atomicAdd(&stats[g.rays_cut_slot], atomicLoad(&wg_rays_cut));
        atomicAdd(&stats[g.nonfinite_slot], atomicLoad(&wg_nonfinite));
    }
}

// The debug views (`DEBUG_VIEWS`, in order).
fn debug_colour(knee: f32, volumes: f32) -> vec3<f32> {
    let taps = f32(taps_used) / f32(TAP_BUDGET);
    let provided = light_reach_provided() > 0.5;
    switch g.debug_view {
        case 1u: { return select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), provided); }
        case 2u: { return vec3<f32>(taps, 1.0 - taps, 0.0); }
        case 3u: { return vec3<f32>(clamp(knee, 0.0, 1.0), 0.0, 0.0); }
        default: { return vec3<f32>(volumes, volumes * 0.5, 0.0); }
    }
}

fn march_pixel(px: vec2<u32>) {
    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(g.low_size);
    let full = vec2<u32>(min(uv * vec2<f32>(g.full_size), vec2<f32>(g.full_size) - 1.0));
    let raw_depth = textureLoad(scene_depth, vec2<i32>(full), 0);
    let sky = helio_is_sky(raw_depth);
    let eye = cameras[0].position_near.xyz;
    // The grid is unjittered: the ray goes through the pixel centre, as the froxel fog's.
    let ndc = helio_uv_to_ndc(uv) + cameras[0].jitter_frame.xy;
    let far_point = cameras[0].view_proj_inv * vec4<f32>(ndc, 0.0, 1.0);
    let dir = normalize(far_point.xyz - far_point.w * eye);
    pixel_origin = eye;
    pixel_dir = dir;
    var t_surface = 1e30;
    if !sky {
        let world = helio_world_from_depth(cameras[0].view_proj_inv, (vec2<f32>(full) + 0.5) / vec2<f32>(g.full_size), raw_depth);
        t_surface = length(world - eye);
    }
    let jitter = pixel_noise(px);

    var global_row = resolved.global_row;
    var shaft_cap = limited_cap(DEFAULT_SHAFT_CAP);
    var base_steps = clamp(g.steps, 4u, MAX_STEPS);
    var volumes_here = 0u;

    if global_row != NONE && arrayLength(&global_rows) > global_row {
        let row = global_rows[global_row];
        shaft_cap = limited_cap(row.tint.w);
        base_steps = clamp(select(g.steps, row.steps, row.steps != 0u), 4u, MAX_STEPS);
        var med: RayFogMedium;
        med.kind = 0u;
        med.index = global_row;
        med.density = row.density;
        med.anisotropy = clamp(row.anisotropy, -0.95, 0.95);
        med.gain = row.tint.xyz * row.intensity;
        med.use_sun = true;
        med.use_local = false;
        med.shaft_cap = shaft_cap;
        med.blown = frame_wind.blown;
        let t1 = min(t_surface, min(row.max_distance, g.max_distance));
        integrate(med, NEAR_METRES, t1, base_steps, jitter);
    }

    // Volumes the ray crosses, at most MAX_PIXEL_VOLUMES of the view's (the first in row order).
    var listed = 0u;
    var slots: array<u32, 8>;
    var lo: array<f32, 8>;
    var hi: array<f32, 8>;
    let marched = min(resolved.volume_count, MAX_VOLUMES);
    for (var v = 0u; v < MAX_VOLUMES; v++) {
        if v >= marched { break; }
        let row = volume_rows[resolved.volumes[v]];
        let asked = select(row.max_distance, 1e30, row.max_distance <= 0.0);
        let reach = min(t_surface, min(asked, g.max_distance));
        let span = volume_interval(row, eye, dir, NEAR_METRES, reach);
        if span.x < span.y {
            if listed < MAX_PIXEL_VOLUMES {
                slots[listed] = v;
                lo[listed] = span.x;
                hi[listed] = span.y;
                listed++;
            }
        }
    }
    let vol_steps = clamp(base_steps / 2u, 6u, 16u);
    for (var j = 0u; j < MAX_PIXEL_VOLUMES; j++) {
        if j >= listed { break; }
        let index = resolved.volumes[slots[j]];
        let row = volume_rows[index];
        var med: RayFogMedium;
        med.kind = 1u;
        med.index = index;
        med.slot = slots[j];
        med.density = row.density;
        med.anisotropy = clamp(row.anisotropy, -0.95, 0.95);
        med.gain = row.tint.xyz * row.intensity;
        med.use_sun = row.lights != LIGHTS_LOCAL_ONLY;
        med.use_local = row.lights != LIGHTS_SUN_ONLY && g.local_lights != 0u;
        med.shaft_cap = shaft_cap;
        med.blown = frame_wind.blown;
        integrate(med, lo[j], hi[j], volume_steps(vol_steps, row.quality_bias), fract(jitter + 0.37 * f32(j + 1u)));
        volumes_here++;
    }

    // The soft knees, each relative to the lights that took part in it.
    let capped = soft_cap(acc_sun, acc_sun_cap) + soft_cap(acc_local, acc_local_cap);
    // A sum, a cap or a result that is not a number comes from a broken light or
    // row. The pixel adds nothing and is counted: nothing non-finite may reach
    // the history, and the knee must not turn an infinite sum into a plausible one.
    let good = all_finite(acc_sun) && all_finite(acc_local) && all_finite(acc_sun_cap)
        && all_finite(acc_local_cap) && all_finite(capped);
    var knee = 0.0;
    var scatter = vec3<f32>(0.0);
    if good {
        knee = max(knee_share(acc_sun, acc_sun_cap), knee_share(acc_local, acc_local_cap));
        scatter = min(capped, vec3<f32>(HALF_MAX));
    } else {
        atomicAdd(&wg_nonfinite, 1u);
    }
    var mean_t = min(t_surface, 1e4);
    if acc_weight > 1e-12 { mean_t = acc_weighted_t / acc_weight; }
    if !all_finite(vec3<f32>(mean_t)) { mean_t = 0.0; }
    // A layer of the frame's media that adds light and hides nothing.
    var picture = vec4<f32>(scatter, 0.0);
    if g.debug_view != 0u {
        // In front of everything, and nothing shows through.
        picture = vec4<f32>(debug_colour(knee, f32(volumes_here) / f32(MAX_PIXEL_VOLUMES)), 1.0);
        mean_t = 0.0;
    }
    textureStore(out_scatter, vec2<i32>(px), picture);
    textureStore(out_info, vec2<i32>(px), vec4<f32>(mean_t, min(t_surface, MEDIA_LAYER_FAR), 0.0, 0.0));
    atomicAdd(&wg_pixels, 1u);
    atomicAdd(&wg_taps, taps_used);
    atomicAdd(&wg_cut, taps_cut);
    atomicAdd(&wg_rays_cut, rays_cut);
    if knee >= 1.0 { atomicAdd(&wg_cap_hits, 1u); }
}
