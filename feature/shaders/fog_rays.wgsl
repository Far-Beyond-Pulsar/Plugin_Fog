//!use frame_hash
//!use frame_ray_stream
//!use frame_surface
//!use frame_ray_surface
//!use frame_ray_medium
//
// The fog on the frame's ray streams: where a ray meets a fog medium. Read
// after fog_medium.wgsl. Every medium draws for itself and the nearest is
// taken, which is a draw from their sum (`frame_ray_medium`). A medium that
// only glows (no extinction) is never met.

struct ActiveRows {
    globals: atomic<u32>,
    locals: atomic<u32>,
    _pad: vec2<u32>,
    // LISTED global rows, then LISTED local rows.
    rows: array<u32>,
}
const LISTED: u32 = 64u;

@group(0) @binding(0) var<storage, read> header: RayStreamHeader;
@group(0) @binding(1) var<storage, read> rays: array<SceneRay>;
@group(0) @binding(2) var<storage, read_write> hits: array<SceneHit>;
@group(0) @binding(3) var<storage, read_write> surfaces: array<SceneSurface>;
@group(0) @binding(4) var<uniform> fog_globals: FogGlobals;
@group(0) @binding(5) var<storage, read> global_media: array<WorldMedium>;
@group(0) @binding(6) var<storage, read> local_media: array<LocalMedium>;
@group(0) @binding(7) var<storage, read_write> listed: ActiveRows;
// x: this tracer's id.
@group(0) @binding(8) var<uniform> tracer: vec4<u32>;
// The media given at points (fog_medium.wgsl).
@group(0) @binding(10) var<uniform> medium_grids: array<MediumGrid, MOST_GRIDS>;
@group(0) @binding(11) var medium_tiles: texture_3d<u32>;
@group(0) @binding(12) var medium_points: texture_3d<f32>;
@group(0) @binding(13) var linear_samp: sampler;
// The weather round the eye (fog_weather.wgsl).
@group(0) @binding(14) var<uniform> weather_frame: WeatherFrame;
@group(0) @binding(15) var weather_points: texture_3d<f32>;

// Media rows are indexed by entity, mostly holes: one group lists the live
// ones ahead of the rays, whichever space they are in.
@compute @workgroup_size(256)
fn list_rows(@builtin(local_invocation_index) lid: u32) {
    for (var i = lid; i < arrayLength(&global_media); i += 256u) {
        if !world_medium_active(global_media[i], SCENE_SPACE_ANY) { continue; }
        let slot = atomicAdd(&listed.globals, 1u);
        if slot < LISTED { listed.rows[slot] = i; }
    }
    for (var i = lid; i < arrayLength(&local_media); i += 256u) {
        if !local_medium_active(local_media[i], SCENE_SPACE_ANY) { continue; }
        let slot = atomicAdd(&listed.locals, 1u);
        if slot < LISTED { listed.rows[LISTED + slot] = i; }
    }
}

// The most steps of a walk through one medium (`medium_track`'s bound).
const FOG_WALK_STEPS: u32 = 4096u;
// Height exponents past this hold nothing to meet (e^-40).
const FOG_THIN: f32 = 40.0;
// The densest animated smoke is over its extinction (`density_at`).
const SMOKE_PEAK: f32 = 2.8;

// How far down, along the falling unit `dir` from `p`, the height over
// `planet` is `drop` less; where the ray never gets that low, how far to its
// lowest point.
fn fall(p: vec3<f32>, dir: vec3<f32>, planet: vec4<f32>, drop: f32) -> f32 {
    let down = -dot(medium_up(p, planet), dir);
    if planet.w <= 0.0 { return drop / down; }
    let r = length(p - in_frame(planet.xyz));
    let b = r * down;
    let c = drop * (2.0 * r - drop);
    let d = b * b - c;
    return select(b, c / (b + sqrt(max(d, 0.0))), d > 0.0);
}

// How far along `ray` it meets medium `m` between `from_t` and `to_t` (below
// 0: it does not). Delta tracking whose bound is the density at the ray's
// height, let down as it climbs out of the fog and raised a fall of one
// scale height at a time: a walk may take a new bound wherever it stands.
fn fog_walk(ray: SceneRay, m: WorldMedium, from_t: f32, to_t: f32, seed: u32, box: LocalMedium, boxed: bool) -> f32 {
    var config = world_config(m);
    var peak = config.fog_density * select(1.0, SMOKE_PEAK, m.mode == 2u);
    let in_grid = boxed && box.grid != 0u;
    if in_grid { peak = config.fog_density * medium_grids[box.grid - 1u].high.w; }
    if peak <= 0.0 { return -1.0; }
    let falloff = select(config.fog_height_falloff, 0.0, m.mode == FOG_MODE_UNIFORM || in_grid);
    var t = from_t;
    for (var i = 0u; i < FOG_WALK_STEPS && t < to_t; i++) {
        var most = peak;
        var bound_to = to_t;
        if falloff > 0.0 {
            let p = ray.origin + ray.dir * t;
            let over = max(medium_height(p, m.planet) - m.height, 0.0) * falloff;
            let falling = dot(medium_up(p, m.planet), ray.dir) < -1e-6;
            if !falling {
                if over > FOG_THIN { return -1.0; }
                most = peak * exp(-over);
            } else if over > FOG_THIN + 1.0 {
                t += fall(p, ray.dir, m.planet, (over - FOG_THIN) / falloff);
                continue;
            } else if over > 0.0 {
                // A fall of one scale height, and a hair for its rounding.
                bound_to = min(to_t, t + fall(p, ray.dir, m.planet, 1.0 / falloff));
                most = peak * exp(-max(over - 1.01, 0.0));
            }
        }
        let next = t - log(1.0 - medium_unit(seed, 2u * i)) / most;
        if next >= bound_to {
            t = bound_to;
            continue;
        }
        t = next;
        let q = ray.origin + ray.dir * t;
        var density: f32;
        if boxed {
            density = local_density(q, box);
        } else if m.map == 0u {
            density = density_at(q, config, m.planet);
        } else {
            // Its row has the most that it is anywhere, and the highest that it
            // begins: what bounds the walk.
            density = density_at(q, world_config(medium_here(m, weather_here(q))), m.planet);
        }
        if medium_unit(seed, 2u * i + 1u) * most < density { return t; }
    }
    return -1.0;
}

struct FogMeeting {
    t: f32,
    medium: SceneMedium,
}

// The nearest fog `ray` meets before `end` (t below 0: none).
fn fog_met(ray: SceneRay, end: f32, any_will_do: bool) -> FogMeeting {
    var met = FogMeeting(-1.0, SceneMedium(vec3<f32>(0.0), 0.0, vec3<f32>(0.0)));
    var reach = end;
    let seed = medium_seed(ray, tracer.x);
    // Past the list's capacity every row is walked: none is lost.
    let globals = atomicLoad(&listed.globals);
    let locals = atomicLoad(&listed.locals);
    let global_rows = select(globals, arrayLength(&global_media), globals > LISTED);
    let local_rows = select(locals, arrayLength(&local_media), locals > LISTED);
    var no_box: LocalMedium;
    for (var i = 0u; i < global_rows + local_rows; i++) {
        let boxed = i >= global_rows;
        var row = i;
        if boxed { row = i - global_rows; }
        if boxed && locals <= LISTED { row = listed.rows[LISTED + row]; }
        if !boxed && globals <= LISTED { row = listed.rows[row]; }
        var m: WorldMedium;
        var box = no_box;
        var part = vec2<f32>(0.0, reach);
        if boxed {
            box = local_media[row];
            m = box.medium;
            if !local_medium_active(box, scene_ray_space(ray)) { continue; }
            part = local_span(box, ray.origin, ray.dir, reach);
        } else {
            m = global_media[row];
            if !world_medium_active(m, scene_ray_space(ray)) { continue; }
        }
        let t = fog_walk(ray, m, part.x, part.y, frame_hash(seed ^ (2u * row + select(0u, 1u, boxed))), box, boxed);
        if t < 0.0 { continue; }
        reach = t;
        let extinction = finite_clamp(m.extinction, 0.0, 10000.0);
        var albedo = clamp(m.albedo, vec3<f32>(0.0), vec3<f32>(1.0));
        var glow = max(m.emission, vec3<f32>(0.0)) / extinction;
        if boxed && box.grid != 0u {
            let at = grid_block(box.grid - 1u, grid_place(box.grid - 1u, ray.origin + ray.dir * t));
            let tiles = grid_tiles(box.grid - 1u, at);
            let held = tile_at(tiles.x, at);
            let stops = max(held.a, 1e-6);
            albedo *= clamp(held.rgb / stops, vec3<f32>(0.0), vec3<f32>(1.0));
            glow = tile_at(tiles.y, at).rgb / (stops * extinction);
        }
        met = FogMeeting(t, SceneMedium(albedo, finite_clamp(m.anisotropy, -0.95, 0.95), glow));
        if any_will_do { break; }
    }
    return met;
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace_nearest(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    if ray.t_max <= 0.0 { return; }
    let met = fog_met(ray, scene_hit_reach(ray, hits[row]), false);
    if met.t < 0.0 { return; }
    hits[row] = scene_nearest(tracer.x, met.t, false, 0u, 0u, 0u);
    surfaces[row] = scene_medium_pack(met.medium);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn trace_occlusion(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = ray_stream_row(id);
    if row >= header.count { return; }
    let ray = rays[row];
    // Stopped already.
    if ray.t_max <= 0.0 || hits[row].t > 0.0 { return; }
    let met = fog_met(ray, ray.t_max, true);
    if met.t >= 0.0 { hits[row] = scene_occlusion_at(hits[row], vec3<f32>(0.0), met.t); }
}
