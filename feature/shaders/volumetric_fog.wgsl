//!use helio_prelude
//!use sun_occlusion
//!use sun_transmittance
//!use frame_sky
//!use sky_table
//!use light_list
//!use frame_shelter
// Read after fog_medium.wgsl (the medium itself, and `FogGlobals`).
//
// Volumetric fog — froxel grid (Hillaire, "Physically Based and Unified Volumetric
// Rendering in Frostbite", SIGGRAPH 2015).
//
// Two compute passes over a view-space 3D grid, rather than a raymarch per pixel:
//
//   cs_inject     — one thread per froxel: density, shadow taps per light,
//                   temporally blended against the reprojected previous frame.
//   cs_integrate  — one thread per (x,y) column: marches z once, turning the
//                   per-froxel scattering/extinction into accumulated
//                   in-scattering + transmittance.
//
// The composite in postprocess.wgsl is then a single trilinear 3D fetch at the
// pixel's depth:
//
//     color = color * fog.a + fog.rgb
//
// Why this shape:
//   - Cost is decoupled from screen resolution. 192x108x128 = ~2.65M froxels lit
//     once each, against 1280x720x64 = ~59M samples for the per-pixel march.
//   - The trilinear fetch filters in x, y *and* depth, so there is no blocky
//     upsample and no bilateral filter to write.
//   - Temporal reprojection carries samples across frames, which is what makes
//     one shadow tap per froxel enough. Without it this would need many more.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform>       fog:             FogUniforms;
@group(0) @binding(2) var<uniform>       fog_globals:     FogGlobals;
@group(0) @binding(3) var<storage, read> lights:          array<GpuLight>;
// The sun's occlusion by terrain outside the shadow maps (voxel terrain:
// `sun_occlusion`), its levels 0 when none is published.
@group(0) @binding(22) var               sun_occlusion_maps: texture_2d<f32>;
@group(0) @binding(23) var<uniform>      sun_occlusion_frame: SunOcclusionFrame;
@group(0) @binding(26) var<storage, read> sun_occlusion_pages: array<u32>;
// The sun's transmittance through the media above (the frame's
// `sun_transmittance`: the shadow of clouds and smoke), its
// frame zero when no clouds are published.
@group(0) @binding(24) var               sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(25) var<uniform>      sun_transmittance_frame: SunTransmittanceFrame;
// The frame's sky, for the air the sun's light crosses on its way to the
// medium (`sun_air`); zeroed when the frame has no atmosphere.
@group(0) @binding(29) var<uniform>      sky_frame: SkyFrame;
/// The sky's irradiance anywhere in the air (`sky_table_eval`).
@group(0) @binding(28) var<uniform>      sky_table: array<vec4<f32>, SKY_TABLE_VEC4S>;
// The light the air holds from all sides (the frame's `air_light`: the sky
// and what the scene bounces), one dark cell when none is published.
@group(0) @binding(27) var               air_light: texture_3d<f32>;
/// Previous frame's scattering grid, for temporal reprojection.
@group(0) @binding(7) var                scatter_history: texture_3d<f32>;
@group(0) @binding(8) var                linear_samp:     sampler;
/// The media given at points (fog_medium.wgsl).
@group(0) @binding(30) var<uniform>      medium_grids:    array<MediumGrid, MOST_GRIDS>;
@group(0) @binding(31) var               medium_tiles:    texture_3d<u32>;
@group(0) @binding(32) var               medium_points:   texture_3d<f32>;
/// The weather round the eye (fog_weather.wgsl).
@group(0) @binding(37) var<uniform>      weather_frame:   WeatherFrame;
@group(0) @binding(38) var               weather_points:  texture_3d<f32>;
// What lies under a roof, by the frame.
@group(0) @binding(41) var<uniform>      shelter_frame:   FrameShelter;
@group(0) @binding(42) var               shelter_map:     texture_2d<f32>;
/// rgb = in-scattered radiance * density, a = extinction.
@group(0) @binding(9) var                scatter_out:     texture_storage_3d<rgba16float, write>;

struct RenderSettings {
    occupied: u32, view_id: u32, quality: u32, enabled: u32,
    max_distance: f32, light_max_distance: f32, temporal_blend: f32, history_rejection: f32,
    light_samples: u32, history_epoch: u32, ambient_off: u32, single_scattering: u32,
}
struct ActiveMedia {
    // The space the view is in: 0 every one, else its slot plus one
    // (`Camera.view_info.w`). Media and lights of others are not in its fog.
    view_space: u32,
    light_count: u32,
    previous_range: f32,
    history_compatible: u32,
    global_count: u32,
    local_count: u32,
    has_medium: u32,
    previous_quality: u32,
    grid: vec3<u32>,
    render_enabled: u32,
    light_max_distance: f32,
    temporal_blend: f32,
    history_rejection: f32,
    light_samples: u32,
    previous_epoch: u32,
    epoch: u32,
    previous_light_hash: u32,
    last_active: u32,
    ambient_off: u32,
    single_scattering: u32,
    _reserved: array<u32, 10>,
    globals: array<u32, 64>,
    locals: array<u32, 64>,
    // Every active light row, in row order; the buffer holds one slot per
    // SceneDB light row, so the list never overflows (Pulsar-Native#838).
    lights: array<u32>,
}
@group(0) @binding(12) var<storage, read_write> media_list: ActiveMedia;
// Distinct layout for classification: this buffer is never bound while used
// as an indirect-dispatch argument (STORAGE_WRITE and INDIRECT conflict).
// [0..3] inject, [3..6] cull, [6..9] integrate (columns of the allocated grid),
// [9] the range published to compositing (f32 bits; see cs_classify).
@group(0) @binding(13) var<storage, read_write> dispatch: array<u32, 10>;
@group(0) @binding(14) var<storage, read> global_media: array<WorldMedium>;
@group(0) @binding(15) var<storage, read> local_media: array<LocalMedium>;
@group(0) @binding(16) var<storage, read> render_settings: array<RenderSettings>;
@group(0) @binding(18) var<storage, read_write> resolved_fog: FogUniforms;
struct Cluster { count: u32, lights: array<u32, 64> }
@group(0) @binding(19) var<storage, read_write> clusters: array<Cluster>;

// SceneDB rows are indexed by entity, so every scanned array spans the whole
// entity range and is mostly holes. Scans use one 256-thread workgroup and
// read only row headers; lowest-row selection keeps results deterministic.
const SCAN_THREADS: u32 = 256u;
const NONE_ROW: u32 = 0xffffffffu;
var<workgroup> wg_exact_row: atomic<u32>;
var<workgroup> wg_fallback_row: atomic<u32>;
/// Farthest distance (f32 bits; positive floats order as u32) from the camera to
/// any active bounded medium.
var<workgroup> wg_media_far: atomic<u32>;

/// Largest camera distance to the box: the farthest corner.
fn farthest_corner_distance(camera: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    return length(max(abs(camera - lo), abs(camera - hi)));
}

@compute @workgroup_size(256)
fn cs_resolve(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        atomicStore(&wg_exact_row, NONE_ROW);
        atomicStore(&wg_fallback_row, NONE_ROW);
        atomicStore(&wg_media_far, 0u);
    }
    workgroupBarrier();
    let view_id = bitcast<u32>(cameras[0].jitter_frame.w);
    // Bounded media must never be cut by the grid's far plane: moving away from
    // a volume would otherwise shear it off slice by slice until nothing is
    // left. The grid range grows to hold every active volume.
    let camera = cameras[0].position_near.xyz;
    for (var i = lid; i < arrayLength(&local_media); i += SCAN_THREADS) {
        if local_medium_active(local_media[i], cameras[0].view_info.w) {
            atomicMax(&wg_media_far, bitcast<u32>(farthest_corner_distance(camera, local_media[i].bounds_min.xyz, local_media[i].bounds_max.xyz)));
        }
    }
    for (var i = lid; i < arrayLength(&render_settings); i += SCAN_THREADS) {
        if render_settings[i].occupied == 0u { continue; }
        let row_view = render_settings[i].view_id;
        if row_view == view_id { atomicMin(&wg_exact_row, i); }
        else if row_view == 0xffffffffu { atomicMin(&wg_fallback_row, i); }
    }
    workgroupBarrier();
    if lid != 0u { return; }

    // No medium of its own: only the range is resolved here.
    var config = FogUniforms(0u, 0u, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), 0.0);
    // Exact view matches beat the all-view fallback; lowest row wins ties.
    var selected = atomicLoad(&wg_exact_row);
    if selected == NONE_ROW { selected = atomicLoad(&wg_fallback_row); }
    var quality = 0u;
    var epoch = 0u;
    // The volumetric settings' range when a row selects one, else 1 km.
    var range = 1000.0;
    media_list.view_space = cameras[0].view_info.w;
    media_list.render_enabled = fog_globals.enabled;
    media_list.temporal_blend = finite_clamp(fog_globals.temporal_blend, 0.01, 1.0);
    media_list.history_rejection = 0.8;
    media_list.light_max_distance = range;
    media_list.light_samples = 16u;
    media_list.ambient_off = 0u;
    media_list.single_scattering = 0u;
    if selected != 0xffffffffu {
        let s = render_settings[selected];
        quality = min(s.quality, 1u);
        epoch = s.history_epoch;
        range = s.max_distance;
        media_list.render_enabled &= s.enabled;
        media_list.temporal_blend = finite_clamp(s.temporal_blend, 0.01, 1.0);
        media_list.history_rejection = finite_clamp(s.history_rejection, 0.01, 1.0);
        media_list.light_max_distance = finite_clamp(s.light_max_distance, 0.1, 100000.0);
        media_list.light_samples = select(clamp(s.light_samples, 8u, 32u), select(16u, 24u, quality == 1u), s.light_samples == 0u);
        media_list.ambient_off = s.ambient_off;
        media_list.single_scattering = s.single_scattering;
    }
    // Grow (never shrink) the range to the farthest bounded medium, in coarse
    // geometric steps so it does not change every frame as the camera moves:
    // a changed range invalidates the whole history.
    let media_far = bitcast<f32>(atomicLoad(&wg_media_far));
    if media_far > range {
        range = min(exp2(ceil(log2(media_far * 1.05) * 2.0) * 0.5), 20000.0);
    }
    // The weather is seen as far as it is known: a storm hides the mountains
    // behind it, and has an edge.
    range = max(range, weather_frame.reach);
    range = finite_clamp(range, MEDIA_NEAR + 0.01, 100000.0);
    media_list.history_compatible = select(0u, 1u,
        abs(media_list.previous_range - range) < 0.001 && media_list.previous_epoch == epoch && media_list.previous_quality == quality);
    media_list.previous_range = range;
    media_list.previous_epoch = epoch;
    media_list.previous_quality = quality;
    media_list.epoch = epoch;
    media_list.grid = max(fog_globals.grid / select(2u, 1u, quality == 1u), vec3<u32>(1));
    config.fog_max_distance = range;
    if media_list.render_enabled == 0u { config.fog_enabled = 0u; }
    resolved_fog = config;

}

fn light_active(l: GpuLight) -> bool {
    return l.god_rays_enabled != 0u && l.color_intensity.w > 0.0
        && l.god_rays_weight > 0.0 && l.god_rays_density > 0.0 && l.god_rays_exposure > 0.0;
}
fn hash_word(h: u32, word: u32) -> u32 { return (h ^ word) * 16777619u; }
fn hash_vector(h: u32, v: vec4<f32>) -> u32 {
    return hash_word(hash_word(hash_word(hash_word(h, bitcast<u32>(v.x)), bitcast<u32>(v.y)), bitcast<u32>(v.z)), bitcast<u32>(v.w));
}

var<workgroup> wg_global_rows: array<u32, 64>;
var<workgroup> wg_local_rows: array<u32, 64>;
var<workgroup> wg_light_offsets: array<u32, 256>;
var<workgroup> wg_global_count: atomic<u32>;
var<workgroup> wg_local_count: atomic<u32>;
var<workgroup> wg_light_count: atomic<u32>;
var<workgroup> wg_light_hash: atomic<u32>;

// Structural identity only: which rows participate, their type and shadow slot.
// Continuous changes (flicker, colour, gains, a moving or rotating light) must
// not discard history: every froxel would then show its raw jittered sample,
// i.e. per-frame noise. The exponential blend follows them within a few
// frames, as it does for drifting smoke.
fn light_hash_of(i: u32, light: GpuLight) -> u32 {
    var h = hash_word(2166136261u, i);
    h = hash_word(h, light.shadow_index);
    return hash_word(h, light.light_type);
}

// Authored media, by value: an edit (density, colour, emission, bounds) is a
// discrete change that must show this frame, not fade in over the blend.
// Animated smoke is time-driven and leaves the rows, so this hash, unchanged.
// A medium that the weather changes is the one that it says it is: the blend
// follows it, as it does a light.
fn medium_hash_of(seed: u32, m: WorldMedium) -> u32 {
    if m.drifts != 0u { return hash_word(hash_word(seed, m.enabled), m.drifts); }
    var h = hash_word(hash_word(seed, m.enabled), m.mode);
    h = hash_vector(h, vec4<f32>(m.extinction, m.height_falloff, m.height, m.anisotropy));
    h = hash_vector(h, vec4<f32>(m.albedo, m.sky_lit_from));
    h = hash_vector(h, m.planet);
    return hash_vector(h, vec4<f32>(m.emission, 0.0));
}

// A light of the view's own space: the world's for a view of every space.
fn primary_scattering_light(light: GpuLight) -> bool {
    return light_space(light) == max(media_list.view_space, 1u) - 1u && light.god_rays_enabled != 0u && light_active(light);
}

// Parallel compaction of live rows, then a rank sort so the compact lists are
// in row order regardless of atomic ordering. Media counts past a list's
// capacity are still counted; consumers then scan every row instead of losing
// any. The light list is sized to every row and never overflows.
@compute @workgroup_size(256)
fn cs_classify(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u {
        atomicStore(&wg_global_count, 0u);
        atomicStore(&wg_local_count, 0u);
        atomicStore(&wg_light_count, 0u);
        atomicStore(&wg_light_hash, 0u);
    }
    workgroupBarrier();
    for (var i = lid; i < arrayLength(&global_media); i += SCAN_THREADS) {
        if global_media[i].enabled != 0u && world_medium_active(global_media[i], media_list.view_space) {
            atomicAdd(&wg_light_hash, medium_hash_of(hash_word(0x9e3779b9u, i), global_media[i]));
            let slot = atomicAdd(&wg_global_count, 1u);
            if slot < 64u { wg_global_rows[slot] = i; }
        }
    }
    for (var i = lid; i < arrayLength(&local_media); i += SCAN_THREADS) {
        if local_media[i].medium.enabled != 0u && local_medium_active(local_media[i], media_list.view_space) {
            let bounds = hash_vector(hash_vector(hash_word(0x85ebca6bu, i), local_media[i].bounds_min),
                local_media[i].bounds_max);
            let shape = hash_word(hash_word(bounds, bitcast<u32>(local_media[i].edge_fade)), local_media[i].grid);
            atomicAdd(&wg_light_hash, medium_hash_of(shape, local_media[i].medium));
            let slot = atomicAdd(&wg_local_count, 1u);
            if slot < 64u { wg_local_rows[slot] = i; }
        }
    }
    // Lights: each thread scans one contiguous chunk of rows, so a prefix sum
    // of the chunk counts places every active row in row order. The list is
    // complete however many lights are active, and later stages loop over it
    // instead of every allocated row (Pulsar-Native#838).
    let light_rows = min(arrayLength(&lights), arrayLength(&media_list.lights));
    let light_chunk = (light_rows + SCAN_THREADS - 1u) / SCAN_THREADS;
    let light_begin = min(lid * light_chunk, light_rows);
    let light_end = min(light_begin + light_chunk, light_rows);
    var chunk_lights = 0u;
    for (var i = light_begin; i < light_end; i++) {
        if primary_scattering_light(lights[i]) {
            // Commutative combination: independent of scan order.
            atomicAdd(&wg_light_hash, light_hash_of(i, lights[i]));
            chunk_lights++;
        }
    }
    wg_light_offsets[lid] = chunk_lights;
    workgroupBarrier();
    if lid == 0u {
        var total = 0u;
        for (var j = 0u; j < SCAN_THREADS; j++) {
            let c = wg_light_offsets[j];
            wg_light_offsets[j] = total;
            total += c;
        }
        atomicStore(&wg_light_count, total);
    }
    workgroupBarrier();
    var light_slot = wg_light_offsets[lid];
    for (var i = light_begin; i < light_end; i++) {
        if primary_scattering_light(lights[i]) {
            media_list.lights[light_slot] = i;
            light_slot++;
        }
    }
    workgroupBarrier();
    let global_total = atomicLoad(&wg_global_count);
    let local_total = atomicLoad(&wg_local_count);
    let light_total = atomicLoad(&wg_light_count);
    // Rows are unique, so each element's rank is the count of smaller rows.
    if lid < min(global_total, 64u) {
        let row = wg_global_rows[lid];
        var rank = 0u;
        for (var j = 0u; j < min(global_total, 64u); j++) { rank += select(0u, 1u, wg_global_rows[j] < row); }
        media_list.globals[rank] = row;
    }
    if lid < min(local_total, 64u) {
        let row = wg_local_rows[lid];
        var rank = 0u;
        for (var j = 0u; j < min(local_total, 64u); j++) { rank += select(0u, 1u, wg_local_rows[j] < row); }
        media_list.locals[rank] = row;
    }
    if lid != 0u { return; }

    media_list.global_count = global_total;
    media_list.local_count = local_total;
    media_list.light_count = light_total;
    // Lights (structural) and media (by value) share one commutative hash.
    let light_hash = atomicLoad(&wg_light_hash) ^ light_total;
    if media_list.previous_light_hash != light_hash { media_list.history_compatible = 0u; }
    media_list.previous_light_hash = light_hash;
    media_list.has_medium = select(0u, 1u, media_list.render_enabled != 0u &&
        media_list.global_count + media_list.local_count > 0u);
    let was_active = media_list.last_active;
    if media_list.has_medium != media_list.last_active { media_list.history_compatible = 0u; }
    media_list.last_active = media_list.has_medium;
    let tiles = (media_list.grid.xy + vec2<u32>(7)) / 8u;
    dispatch[0] = tiles.x * media_list.has_medium;
    dispatch[1] = tiles.y;
    dispatch[2] = media_list.grid.z;
    let cull = (cluster_counts() + vec3<u32>(CULL_GROUP - 1u)) / CULL_GROUP;
    dispatch[3] = cull.x * media_list.has_medium;
    dispatch[4] = cull.y;
    dispatch[5] = cull.z;
    // Integration rewrites the whole grid. With no medium this frame or last,
    // the grid already holds the neutral (0,0,0,1) and needs no work at all.
    let integrate = select(0u, 1u, media_list.has_medium != 0u || was_active != 0u);
    dispatch[6] = ((fog_globals.grid.x + 7u) / 8u) * integrate;
    dispatch[7] = (fog_globals.grid.y + 7u) / 8u;
    dispatch[8] = 1u;
    // Published as fog_parameters.max_distance. A grid that needs no
    // integration is uniformly neutral (0,0,0,1), so compositing it is the
    // identity: a zero range tells consumers to pass the image through
    // instead of sampling the grid for every pixel.
    dispatch[9] = bitcast<u32>(select(0.0, fog.fog_max_distance, integrate != 0u));
}

// An overflow scans all rows instead of silently losing light or extinction.
fn global_count() -> u32 { return select(media_list.global_count, arrayLength(&global_media), media_list.global_count > 64u); }
fn local_count() -> u32 { return select(media_list.local_count, arrayLength(&local_media), media_list.local_count > 64u); }
fn light_count() -> u32 { return media_list.light_count; }
fn global_index(i: u32) -> u32 { if media_list.global_count > 64u { return i; } return media_list.globals[i]; }
fn local_index(i: u32) -> u32 { if media_list.local_count > 64u { return i; } return media_list.locals[i]; }
fn light_index(i: u32) -> u32 { return media_list.lights[i]; }

// The most lights a froxel walks when its cluster overflows
// (`helio_pass_volumetric_fog::FOG_MAX_FROXEL_LIGHTS`, which the pass reports
// when the frame's list is longer): a walk with no bound can run past the
// driver's watchdog.
const FOG_MAX_FROXEL_LIGHTS: u32 = 4096u;

// The clusters the grid is cut into, 8x8x4 froxels each.
fn cluster_counts() -> vec3<u32> {
    return (media_list.grid + vec3<u32>(7u, 7u, 3u)) / vec3<u32>(8u, 8u, 4u);
}

fn cluster_index(tile: vec3<u32>) -> u32 {
    let tiles = cluster_counts();
    return (tile.z * tiles.y + tile.y) * tiles.x + tile.x;
}

// Clusters a workgroup of `cs_cull` takes along each axis: 64 neighbours, a
// whole wave of any GPU. One a group leaves the rest of its wave idle.
const CULL_GROUP: u32 = 4u;

@compute @workgroup_size(CULL_GROUP, CULL_GROUP, CULL_GROUP)
fn cs_cull(@builtin(global_invocation_id) tile: vec3<u32>) {
    if any(tile >= cluster_counts()) { return; }
    let cell_min = tile * vec3<u32>(8, 8, 4);
    let cell_max = min(cell_min + vec3<u32>(8, 8, 4), media_list.grid);
    var lo = vec3<f32>(1e30);
    var hi = vec3<f32>(-1e30);
    // The frustum cell's eight corners conservatively bound every jittered sample.
    for (var corner = 0u; corner < 8u; corner++) {
        let c = vec3<u32>(select(cell_min.x, cell_max.x, (corner & 1u) != 0u),
            select(cell_min.y, cell_max.y, (corner & 2u) != 0u),
            select(cell_min.z, cell_max.z, (corner & 4u) != 0u));
        let uvw = vec3<f32>(c) / vec3<f32>(media_list.grid);
        let p = froxel_world_pos(uvw.xy, uvw.z);
        lo = min(lo, p); hi = max(hi, p);
    }
    let id = cluster_index(tile);
    var count = 0u;
    for (var i = 0u; i < light_count(); i++) {
        let index = light_index(i);
        let l = lights[index];
        if !light_active(l) { continue; }
        let delta = l.position_range.xyz - clamp(l.position_range.xyz, lo, hi);
        if l.light_type != LIGHT_DIRECTIONAL && dot(delta, delta) > l.position_range.w * l.position_range.w { continue; }
        if count < 64u { clusters[id].lights[count] = index; }
        count++;
    }
    clusters[id].count = count;
}

// Integration reads the scattering grid written above and writes the accumulated
// result. Separate group so the two dispatches can swap only what differs.
@group(1) @binding(0) var scatter_in:     texture_3d<f32>;
/// rgb = accumulated in-scattering, a = transmittance.
@group(1) @binding(1) var integrated_out: texture_storage_3d<rgba16float, write>;

struct FogMedium {
    extinction: f32,
    albedo: vec3<f32>,
    emissive: vec3<f32>,
    anisotropy: f32,
    scattering_weight: f32,
    /// Extinction-weighted share (0..1) of this sample that is animated smoke.
    smoke: f32,
    /// The part of the scattering coefficient (albedo * extinction) the sky
    /// alone lights (`WorldMedium::sky_lit_from`).
    sky_lit: vec3<f32>,
}

/// The share of the froxel's ray segment farther than `metres` from the
/// camera (0 for `metres` 0): the change from one light to the other is as
/// wide as the froxel it falls in, with no step between cells.
fn share_beyond(metres: f32) -> f32 {
    if metres <= 0.0 || sample_t1 <= sample_t0 { return 0.0; }
    return clamp((sample_t1 - metres) / (sample_t1 - sample_t0), 0.0, 1.0);
}

fn add_world_medium(accum: FogMedium, m: WorldMedium, p: vec3<f32>, shape: f32) -> FogMedium {
    var result = accum;
    var config = world_config(m);
    config.fog_density = 1.0;
    let profile = density_at(p, config, m.planet) * shape;
    let d = finite_clamp(m.extinction, 0.0, 10000.0) * profile;
    let scattering = clamp(m.albedo, vec3<f32>(0), vec3<f32>(1)) * d;
    result.extinction += d;
    if m.mode == 2u { result.smoke += d; }
    result.albedo += scattering;
    result.sky_lit += scattering * share_beyond(m.sky_lit_from);
    result.emissive += max(m.emission, vec3<f32>(0)) * profile;
    // Scattering-weighted phase, not absorption-weighted phase.
    let weight = dot(scattering, vec3<f32>(1.0 / 3.0));
    result.anisotropy += finite_clamp(m.anisotropy, -0.95, 0.95) * weight;
    result.scattering_weight += weight;
    return result;
}

// Metres under the first thing over a place that rain still reaches: what a
// froxel at the ground holds is partly below it.
const SHELTER_SLACK: f32 = 0.5;

// The weather at `p`, without what falls where something is over it.
fn weather_reaching(p: vec3<f32>) -> WeatherHere {
    var here = weather_here(p);
    if here.takes[WEATHER_FALLS] > 0.0 {
        here.takes[WEATHER_FALLS] *= shelter_open(shelter_frame, shelter_map, p, SHELTER_SLACK);
    }
    return here;
}

fn fog_medium_at(p: vec3<f32>, view_depth: f32) -> FogMedium {
    var m: FogMedium;
    let here = weather_reaching(p);
    for (var i = 0u; i < global_count(); i++) {
        let config = medium_here(global_media[global_index(i)], here);
        if world_medium_active(config, media_list.view_space) { m = add_world_medium(m, config, p, 1.0); }
    }
    for (var i = 0u; i < local_count(); i++) {
        let v = local_media[local_index(i)];
        // Those given at points have their own march (live_march.wgsl).
        if v.grid != 0u || !local_medium_active(v, media_list.view_space) { continue; }
        let shape = local_shape(p, v);
        m = add_world_medium(m, v.medium, p, shape);
    }
    if m.extinction > 0.0 { m.albedo /= m.extinction; m.smoke = clamp(m.smoke / m.extinction, 0.0, 1.0); }
    if m.scattering_weight > 0.0 { m.anisotropy /= m.scattering_weight; }
    return m;
}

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

/// Metres along the last way `local_media_depth` looked where it leaves the
/// media given at points for good; 0: it meets none.
var<private> live_left: f32;

/// The local media's optical depth from `p` along `dir`, `steps` samples of
/// each where it has no closed form; with none, only `live_left`.
fn local_media_depth(p: vec3<f32>, dir: vec3<f32>, distance: f32, steps: u32) -> f32 {
    var tau = 0.0;
    live_left = 0.0;
    for (var i = 0u; i < local_count(); i++) {
        let v = local_media[local_index(i)];
        if !local_medium_active(v, media_list.view_space) { continue; }
        let segment = local_span(v, p, dir, distance);
        let length = segment.y - segment.x;
        if length <= 0.0 { continue; }
        if v.grid != 0u { live_left = max(live_left, segment.y); }
        if v.edge_fade <= 0.0 && v.grid == 0u {
            tau += global_optical_depth(world_config(v.medium), v.medium.planet, p + dir * segment.x, dir, length, steps);
        } else {
            let step = length / f32(steps);
            for (var j = 0u; j < steps; j++) {
                let q = p + dir * (segment.x + (f32(j) + 0.5) * step);
                tau += local_density(q, v) * step;
            }
        }
    }
    return tau;
}

/// What the weather's media take from `p` along `dir`: part by part, each three
/// times as long as all before it, and as thick as the weather is in its middle.
/// The first is as thick as at `p`, where mist fills one valley and not the next.
const WEATHER_PARTS: u32 = 4u;
fn weather_depth(p: vec3<f32>, dir: vec3<f32>, distance: f32) -> f32 {
    if weather_frame.reach <= 0.0 { return 0.0; }
    var tau = 0.0;
    var begins = 0.0;
    var ends = distance / 27.0;
    for (var part = 0u; part < WEATHER_PARTS; part++) {
        let from_here = p + dir * begins;
        let here = weather_here(select(p + dir * (0.5 * (begins + ends)), p, part == 0u));
        for (var i = 0u; i < global_count(); i++) {
            let m = global_media[global_index(i)];
            if m.map == 0u || !world_medium_active(m, media_list.view_space) { continue; }
            tau += global_optical_depth(world_config(medium_here(m, here)), m.planet, from_here, dir, ends - begins, 1u);
        }
        begins = ends;
        ends *= 3.0;
    }
    return tau;
}

/// Every medium's optical depth from `p` along `dir`, the way of a light, in
/// `steps` samples; with none, only `live_left`. `from_sun`: it comes through
/// all of the weather, however near the light of other media is looked for.
fn medium_depth(p: vec3<f32>, dir: vec3<f32>, distance: f32, steps: u32, from_sun: bool) -> f32 {
    var tau = local_media_depth(p, dir, distance, steps);
    if steps == 0u { return 0.0; }
    for (var i = 0u; i < global_count(); i++) {
        let m = global_media[global_index(i)];
        if m.map == 0u && world_medium_active(m, media_list.view_space) { tau += global_optical_depth(world_config(m), m.planet, p, dir, distance, steps); }
    }
    tau += weather_depth(p, dir, select(distance, max(distance, weather_frame.reach), from_sun));
    return min(tau, 80.0);
}

// ── Froxel <-> world ────────────────────────────────────────────────────────

/// World-space ray through an NDC point: the unprojected point at infinity
/// (reversed depth 0) minus the eye, in homogeneous form. Dividing by its
/// w == 0 would give NaN; this stays exact and cannot disagree with the depth
/// reconstruction the rest of the engine does.
fn pixel_ray(ndc: vec2<f32>) -> vec3<f32> {
    let p_far = cameras[0].view_proj_inv * vec4<f32>(ndc, 0.0, 1.0);
    return normalize(p_far.xyz - p_far.w * cameras[0].position_near.xyz);
}

/// The view ray through grid coordinates `uv` (`xyz`), and the cosine of its
/// angle to the camera's forward (`w`): what every point of the column shares.
fn froxel_ray(uv: vec2<f32>) -> vec4<f32> {
    // The grid is anchored to the UNJITTERED frustum. With TSR the camera
    // matrices carry a sub-pixel jitter that changes every frame; a grid that
    // moves with it is resampled at the jitter delta each frame, and steep
    // gradients (a lamp's glow, shaft edges) then oscillate: shimmer that grows
    // with resolution. Adding the jitter back unprojects through the jittered
    // inverse to the unjittered ray.
    let ndc = helio_uv_to_ndc(uv) + cameras[0].jitter_frame.xy;

    let dir = pixel_ray(ndc);

    // Slices are planes of constant *view depth*, not spheres of constant radius,
    // so the radial distance along this ray is view_depth / cos(angle to forward).
    // Skipping this bows the grid toward the camera at the screen edges.
    let fwd = normalize(cameras[0].forward_far.xyz);
    return vec4<f32>(dir, max(dot(dir, fwd), 1e-4));
}

/// World position on a column's ray (`froxel_ray`) at a view depth.
fn froxel_ray_at(ray: vec4<f32>, view_depth: f32) -> vec3<f32> {
    return cameras[0].position_near.xyz + ray.xyz * (view_depth / ray.w);
}

/// World position at normalized grid coords.
///
/// `slice_norm` maps through the frame's media mapping, so this is
/// the exact inverse of what the composite does to find a slice from a depth.
fn froxel_world_pos(uv: vec2<f32>, slice_norm: f32) -> vec3<f32> {
    return froxel_ray_at(froxel_ray(uv), media_view_depth_from_slice(slice_norm, fog.fog_max_distance));
}

// ── Shadowing ───────────────────────────────────────────────────────────────


/// Fraction of `light_idx` reaching `p`. 1.0 = fully lit: its casters
/// (`shaft_caster_visibility`: the shadow maps' in `shaft_maps.wgsl`, or a ray's
/// in `shaft_rays.wgsl`), and for the sun the terrain's occlusion (shafts through canopies and past
/// ridges of terrain the shadow maps do not hold) and the clouds' shadow.
/// The smoke's is apart (`smoke_in_front`).
fn shaft_visibility(light_idx: u32, p0: vec3<f32>) -> vec3<f32> {
    var lit = shaft_caster_visibility(light_idx, p0);
    if lights[light_idx].light_type == LIGHT_DIRECTIONAL {
        let from_camera = p0 - cameras[0].position_near.xyz;
        let toward = normalize(-lights[light_idx].direction_outer.xyz);
        // A froxel's footprint: a tenth of its distance (fog's shafts are
        // soft; coarse levels are resident around the eye).
        lit *= sun_occlusion_point(from_camera, 0.1 * length(from_camera));
        if sun_transmittance_is_of(sun_transmittance_frame.high, toward) { lit *= sun_transmittance_high(from_camera); }
    }
    return lit;
}

/// What the media in the scene take from the sun on its way to `p`, but for
/// those given at points around it: this pass marches them toward the light, so
/// the frame's map is read where the light leaves them (`live_left`).
fn smoke_in_front(p: vec3<f32>, to_sun: vec3<f32>) -> f32 {
    if !sun_transmittance_is_of(sun_transmittance_frame.low, to_sun) { return 1.0; }
    return sun_transmittance_low(p + to_sun * live_left - cameras[0].position_near.xyz);
}

/// What the atmosphere leaves of a directional light on its way to `p`, by
/// channel: what surfaces take (`light_air` in the lights' `light_incidence`),
/// so a medium and the ground under it are lit by one sun. 1 for the other
/// lights, for a sun of another space (`light_space`) and without an atmosphere.
fn sun_air(light: GpuLight, p: vec3<f32>, to_light: vec3<f32>) -> vec3<f32> {
    if light.light_type != LIGHT_DIRECTIONAL || light_space(light) != 0u { return vec3<f32>(1.0); }
    return sky_transmittance_towards(sky_frame, (p - cameras[0].position_near.xyz) * 0.001, to_light);
}

/// Where the light toward `light` is looked up for a sample at `p0`: slid
/// toward it by about one froxel. Fog has no surface normal to offset along, so
/// a sample lying in or near a caster (the floor under a local volume, a mesh
/// inside it) meets that caster itself: against a map it flips lit/shadowed by
/// quantisation, against a ray it is under the floor its cell straddles. The
/// slide keeps a cell from shadowing itself without visibly detaching shafts
/// from casters; it never passes a local light.
fn shaft_query_point(light: GpuLight, p0: vec3<f32>) -> vec3<f32> {
    let arrival = light_arrival(light, p0);
    let slide = clamp(max(sample_lateral, 0.03) * 1.25, 0.03, 2.5);
    return p0 + arrival.L * min(slide, 0.5 * arrival.distance);
}

// ── Light evaluation ────────────────────────────────────────────────────────

/// In-scattered radiance from one light at `p`, for a view ray `ray_dir`.
///
/// `god_rays_weight` / `god_rays_exposure` / `god_rays_density` come from the
/// radial-blur god-ray technique and have no physical meaning here; they are kept
/// as artistic multipliers so existing light setups author the same way.
/// `god_rays_decay` is the migrated volumetric geometric-shadow strength.
/// Editor-native lights use weight as their single artistic gain, density and
/// exposure equal to one, and enabled as their participation flag.
/// The froxel one injected sample stands for: its view ray segment [t0, t1]
/// (radial distances from the camera) and lateral half-width. Unset (t1 <= t0)
/// outside cs_inject, e.g. for point probes, which then evaluate at `p`.
var<private> sample_t0: f32 = 0.0;
var<private> sample_t1: f32 = 0.0;
var<private> sample_lateral: f32 = 0.0;
/// The froxel's centre ray (unjittered), along which local lights are evaluated.
var<private> sample_center_dir: vec3<f32> = vec3<f32>(0.0);

/// Mean of 1/r^2 from a point light over the froxel's ray segment, in closed
/// form: with h the light's distance from the ray and tc its projection,
/// int dt / (h^2 + (t - tc)^2) = atan((t - tc) / h) / h. Point-sampling the
/// jittered depth instead gave samples near a lamp wildly different radiance
/// (a froxel column is metres deep), which history cannot average out in
/// time: visible shimmer around every lamp in the medium. The lateral extent
/// softens h (mean of 1/r^2 over a disc), so the lamp centre stays finite.
fn segment_inverse_square(light_pos: vec3<f32>) -> f32 {
    let ray_dir = sample_center_dir;
    let origin = cameras[0].position_near.xyz;
    let to_light = light_pos - origin;
    let tc = dot(to_light, ray_dir);
    let h2 = max(dot(to_light, to_light) - tc * tc, 0.0) + sample_lateral * sample_lateral / 3.0;
    let h = sqrt(max(h2, 1e-8));
    let span = max(sample_t1 - sample_t0, 1e-6);
    return (atan((sample_t1 - tc) / h) - atan((sample_t0 - tc) / h)) / (h * span);
}

/// The froxel's stratified shadow taps (set by cs_inject): `sample_tap_count`
/// of the four, from `sample_tap_first`. Unused outside it.
const SHAFT_TAPS: u32 = 4u;
var<private> sample_taps: array<vec3<f32>, SHAFT_TAPS>;
var<private> sample_tap_first: u32 = 0u;
var<private> sample_tap_count: u32 = SHAFT_TAPS;
/// The froxel's history holds light, and a light stopped on every tap taken
/// this frame reaches one of the others: the history stands.
var<private> sample_was_lit: bool = false;
var<private> sample_still_lit: bool = false;

fn shaft_visibility_averaged(light_idx: u32, p: vec3<f32>) -> vec3<f32> {
    let point = sample_t1 <= sample_t0;
    let own_taps = select(sample_tap_count, 1u, point);
    var sum = vec3<f32>(0.0);
    // One loop: the compiler writes out every call of `shaft_visibility`.
    for (var k = 0u; k < SHAFT_TAPS; k++) {
        let own = k < own_taps;
        // All stopped where light was: either the taps not taken are lit, or the
        // light is gone and its history must go with it this frame. Look, until one
        // answers; the sum stays the turn's own, so it is right on average.
        if !own && (!sample_was_lit || sample_still_lit || any(sum > vec3<f32>(0.0))) { break; }
        var tap = p;
        if !point { tap = sample_taps[(sample_tap_first + k) % SHAFT_TAPS]; }
        let lit = shaft_visibility(light_idx, tap);
        if own { sum += lit; } else { sample_still_lit = any(lit > vec3<f32>(0.0)); }
    }
    return sum / f32(own_taps);
}

// ── Light that scatters more than once ──────────────────────────────────────
//
// Light scattered at a point either leaves the medium or meets it again, and
// what it meets scatters the share `albedo` of it: with `again` the share that
// does both, all orders after the first sum to again / (1 - again). Those
// orders meet the medium as `media_turned` has it. Against path traced boxes
// and layers in the sun, and balls around a lamp, it is typically a fifth off
// (`tests/scattered_light.rs`).

const AROUND_WAYS: u32 = 4u;
const AROUND_STEPS: u32 = 4u;

/// What the medium around a froxel makes of the light in it.
struct Around {
    /// The medium's optical depth each `around_way` out of it.
    depths: array<f32, AROUND_WAYS>,
    /// The medium as the later orders meet it.
    turned: MediaTurned,
    /// `later_orders` of the whole medium.
    more: vec3<f32>,
    /// What the froxel scatters toward the eye of an even light around the
    /// medium (`media_lit_evenly`).
    outside: vec3<f32>,
}
var<private> around: Around;

/// A tetrahedron's directions.
fn around_way(k: u32) -> vec3<f32> {
    return vec3<f32>(select(1.0, -1.0, k >= 2u), select(1.0, -1.0, k == 1u || k == 2u),
        select(1.0, -1.0, k == 1u || k == 3u)) * 0.57735027;
}

/// The mean of `exp(-t)` over `t` from 0 to `2 depth`: the light left on
/// average around a point `depth` in.
fn mean_let_through(depth: vec3<f32>) -> vec3<f32> {
    let twice = max(2.0 * depth, vec3<f32>(1e-3));
    return (1.0 - exp(-twice)) / twice;
}

/// The light of every order after the first, of the light that scatters once,
/// where that light reaches `within` (an optical depth, as later orders see
/// it) around the froxel.
fn later_orders(within: vec3<f32>) -> vec3<f32> {
    var leaves = vec3<f32>(0.0);
    for (var k = 0u; k < AROUND_WAYS; k++) {
        leaves += mean_let_through(min(around.depths[k] * around.turned.extinction, within)) / f32(AROUND_WAYS);
    }
    return around.turned.scatters * (1.0 - leaves) / (around.turned.absorbs + around.turned.scatters * leaves);
}

/// `depths`: the medium's optical depth each `around_way` out of it;
/// `entered`: of these, what an even light outside comes in through.
/// `ray_dir`: from the eye.
fn set_around(depths: array<f32, AROUND_WAYS>, entered: array<f32, AROUND_WAYS>, albedo: vec3<f32>, g: f32, ray_dir: vec3<f32>) {
    around.depths = depths;
    around.turned = media_turned(albedo, g);
    around.more = later_orders(vec3<f32>(1e6));
    // Above 0, so its share is finite where nothing absorbs.
    var reached = vec3<f32>(0.0);
    var seen = vec4<f32>(0.0);
    for (var k = 0u; k < AROUND_WAYS; k++) {
        let let_in = exp(-min(entered[k] * around.turned.extinction, vec3<f32>(80.0)));
        reached += let_in / f32(AROUND_WAYS);
        seen += helio_hg_phase(dot(around_way(k), ray_dir), g) * vec4<f32>(let_in, 1.0);
    }
    around.outside = media_lit_evenly(around.turned, reached, seen.rgb / seen.w);
}

/// Measures the media around `p` for the light the froxel scatters.
fn look_around(p: vec3<f32>, albedo: vec3<f32>, g: f32, ray_dir: vec3<f32>) {
    var depths: array<f32, AROUND_WAYS>;
    var entered: array<f32, AROUND_WAYS>;
    for (var k = 0u; k < AROUND_WAYS; k++) {
        let way = around_way(k);
        let bounded = local_media_depth(p, way, media_list.light_max_distance, AROUND_STEPS);
        depths[k] = bounded;
        entered[k] = bounded;
    }
    let here = weather_reaching(p);
    for (var i = 0u; i < global_count(); i++) {
        let m = medium_here(global_media[global_index(i)], here);
        if !world_medium_active(m, media_list.view_space) { continue; }
        let config = world_config(m);
        // A medium with no top has no outside: the even light is what it holds.
        let has_top = config.fog_mode != FOG_MODE_UNIFORM && config.fog_height_falloff > 0.0;
        let up = medium_up(p, m.planet);
        for (var k = 0u; k < AROUND_WAYS; k++) {
            // Upwards, whichever way it points: what of the medium lies below
            // ends at a ground not known here.
            let way = around_way(k);
            let upwards = way - 2.0 * min(dot(way, up), 0.0) * up;
            let distance = select(media_list.light_max_distance, max(media_list.light_max_distance, weather_frame.reach), m.map != 0u);
            let depth = global_optical_depth(config, m.planet, p, upwards, distance, AROUND_STEPS);
            depths[k] += depth;
            if has_top { entered[k] += depth; }
        }
    }
    set_around(depths, entered, albedo, g, ray_dir);
}

/// What a medium scatters toward the eye of a light `depth` into it, for each
/// unit of the light and of what the medium scatters. `lamp`: a light in or
/// near the medium, not one that shines on all of it.
fn scattered(depth: f32, cos_theta: f32, g: f32, lamp: bool) -> vec3<f32> {
    let straight = exp(-depth);
    let turned = depth * around.turned.extinction;
    var more: vec3<f32>;
    if lamp {
        // Its light keeps to a ball about it, and thins as it wanders there.
        more = later_orders(2.0 * turned) * exp(-0.5 * sqrt(3.0 * around.turned.absorbs) * turned);
    } else {
        more = around.more * mean_let_through(turned);
    }
    // Once; a little turned on the way in; from all sides.
    return straight * helio_hg_phase(cos_theta, g)
        + max(exp(-turned) - straight, vec3<f32>(0.0)) * helio_hg_phase(cos_theta, g * g)
        + more / (4.0 * HELIO_PI);
}

fn inscatter_from_light(light_idx: u32, p: vec3<f32>, ray_dir: vec3<f32>, anisotropy: f32) -> vec3<f32> {
    let light = lights[light_idx];

    // Opt-in per light: each one costs a shadow tap per froxel.
    if !light_active(light) { return vec3<f32>(0.0); }

    var to_light: vec3<f32>;
    var atten = 1.0;
    var shadow_distance = media_list.light_max_distance;
    var view_dir = ray_dir;
    // Where the medium's transmittance toward the light is evaluated.
    var eval_pos = p;

    if light.light_type == LIGHT_DIRECTIONAL {
        if dot(light.direction_outer.xyz, light.direction_outer.xyz) < 1e-12 { return vec3<f32>(0); }
        to_light = normalize(-light.direction_outer.xyz);
    } else {
        // Local lights are evaluated deterministically on the froxel's centre
        // ray: 1/r^2 is integrated over the segment in closed form, and the
        // direction (phase, cone, range window) is taken at the segment point
        // nearest the light, which dominates that integral. Near a lamp the
        // direction to it swings through large angles inside one froxel, so a
        // jittered point made the forward-peaked phase differ tenfold between
        // frames: shimmer in every lamp's glow. Shadow visibility still uses
        // the jittered p, which antialiases shadow edges over time.
        var q = p;
        if sample_t1 > sample_t0 {
            let origin = cameras[0].position_near.xyz;
            let t = clamp(dot(light.position_range.xyz - origin, sample_center_dir), sample_t0, sample_t1);
            q = origin + sample_center_dir * t;
            view_dir = sample_center_dir;
        }
        let delta = light.position_range.xyz - q;
        let dist = length(delta);
        // Transmittance toward the lamp is taken from the same deterministic
        // point: from the jittered p, exp(-sigma * distance) alone varied by a
        // few percent per frame in dense haze.
        eval_pos = q;
        shadow_distance = dist;
        let range = max(light.position_range.w, 1e-4);
        if dist > range { return vec3<f32>(0.0); }
        to_light = delta / max(dist, 1e-6);

        // Inverse-square with a windowed cutoff, so the contribution reaches zero
        // exactly at the range boundary instead of popping. Inside cs_inject the
        // froxel stores the segment mean of 1/r^2 (see segment_inverse_square).
        let window = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
        var inverse_square = 1.0 / max(dist * dist, 1e-4);
        if sample_t1 > sample_t0 {
            inverse_square = segment_inverse_square(light.position_range.xyz);
        }
        atten = window * window * inverse_square;

        if light.light_type == LIGHT_SPOT {
            if dot(light.direction_outer.xyz, light.direction_outer.xyz) < 1e-12 { return vec3<f32>(0); }
            let cd = dot(-to_light, normalize(light.direction_outer.xyz));
            let outer = light.direction_outer.w;
            let inner = light.inner_angle;
            let spot = clamp((cd - outer) / max(inner - outer, 1e-4), 0.0, 1.0);
            atten *= spot * spot;
        }
    }

    // cos = 1 looking straight at the light, so g > 0 peaks into the sun.
    let cos_theta = dot(view_dir, to_light);
    let g = clamp(anisotropy, -0.95, 0.95);
    let single = media_list.single_scattering != 0u;
    // ABI adapter: decay was unused; it now controls geometric fog-shadow
    // strength. FogMedium absorption remains physical even with geometry opt-out.
    let shadow_strength = finite_clamp(light.god_rays_decay, 0.0, 1.0);
    var vis = vec3<f32>(1.0);
    if shadow_strength > 0.0 && atten > 0.0 { vis = mix(vec3<f32>(1.0), shaft_visibility_averaged(light_idx, p), shadow_strength); }
    if all(vis <= vec3<f32>(0.0)) || atten <= 0.0 { return vec3<f32>(0); }
    // Single scattering: the plain phase, and no shadow of the medium on itself.
    let from_sun = light.light_type == LIGHT_DIRECTIONAL;
    var depth = 0.0;
    if !single || from_sun {
        depth = medium_depth(eval_pos, to_light, shadow_distance,
            select(max(media_list.light_samples, 1u), 0u, single), from_sun);
    }
    var scatter = vec3<f32>(helio_hg_phase(cos_theta, g));
    if !single { scatter = scattered(depth, cos_theta, g, !from_sun); }
    if from_sun { vis *= mix(1.0, smoke_in_front(eval_pos, to_light), shadow_strength); }

    let radiance = light.color_intensity.rgb * light.color_intensity.w * sun_air(light, p, to_light);
    return radiance * atten * scatter * vis
        * light.god_rays_weight * light.god_rays_exposure * light.god_rays_density;
}

// ── Temporal reprojection ───────────────────────────────────────────────────

/// Previous frame's scattering at world position `p`, or `none` if it reprojects
/// off-grid.
///
/// Returns w < 0 to signal "no history" — a froxel that was off-screen or behind
/// the camera last frame has nothing to blend with, and reusing a clamped edge
/// sample there smears fog across the screen edges as the camera turns.
fn sample_history(grid: texture_3d<f32>, p: vec3<f32>) -> vec4<f32> {
    let prev_clip = cameras[0].prev_view_proj * vec4<f32>(p, 1.0);
    // For the engine's perspective matrix, clip.w is the positive view depth.
    if prev_clip.w <= MEDIA_NEAR { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }

    // prev_view_proj is last frame's jittered matrix: remove its jitter to land
    // in last frame's (unjittered) grid.
    let prev_ndc = prev_clip.xyz / prev_clip.w;
    let prev_uv = helio_ndc_to_uv(prev_ndc.xy - vec2<f32>(fog_globals.prev_jitter_x, fog_globals.prev_jitter_y));
    if any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0)) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    let prev_slice = media_slice_from_view_depth(prev_clip.w, fog.fog_max_distance);
    if prev_slice < 0.0 || prev_slice > 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    return textureSampleLevel(grid, linear_samp,
        scatter_coordinates(vec3<f32>(prev_uv, prev_slice), textureDimensions(grid)), 0.0);
}

fn scatter_coordinates(uvw: vec3<f32>, physical: vec3<u32>) -> vec3<f32> {
    let logical = vec3<f32>(media_list.grid);
    return clamp(uvw * logical, vec3<f32>(0.5), logical - 0.5) / vec3<f32>(physical);
}

fn temporal_result(current: vec4<f32>, history: vec4<f32>, blend: f32, rejection: f32) -> vec4<f32> {
    // Never resurrect removed media, vanished lights, or residual emission.
    if all(current == vec4<f32>(0)) || all(current.rgb == vec3<f32>(0)) { return current; }
    return temporal_blend(current, history, blend, rejection);
}

fn temporal_blend(current: vec4<f32>, history: vec4<f32>, blend: f32, rejection: f32) -> vec4<f32> {
    // Only a medium appearing or vanishing rejects history. Lighting is never
    // compared: each sample is jittered inside its froxel, so across a shaft
    // edge successive samples legitimately differ by 100%, and rejecting on
    // that is exactly what left the raw per-frame noise on screen.
    let density_change = abs(history.a - current.a) / max(max(history.a, current.a), 1e-8);
    let weight = max(blend, smoothstep(rejection, min(rejection + 0.15, 1.0), density_change));
    return mix(history, current, clamp(weight, 0.0, 1.0));
}

// ── Injection ───────────────────────────────────────────────────────────────

/// The medium averaged over the froxel's volume: 2x2x2 fixed sub-positions.
/// A hard-edged box sampled once per cell is a binary function, so its outline
/// becomes a staircase as wide as a froxel; averaging gives partial coverage at
/// the boundary (a ramp) while staying fully deterministic frame to frame.
/// Sums are of extensive quantities (scattering, emission, weighted phase), so
/// the result is the true volume average, not an average of ratios. `rays`:
/// the froxel's quarter points across the screen (`froxel_ray`).
fn medium_averaged(gid: vec3<u32>, dims: vec3<u32>, rays: array<vec4<f32>, 4>, view_depth: f32) -> FogMedium {
    var quarter_rays = rays;
    let near_depth = media_view_depth_from_slice((f32(gid.z) + 0.25) / f32(dims.z), fog.fog_max_distance);
    let far_depth = media_view_depth_from_slice((f32(gid.z) + 0.75) / f32(dims.z), fog.fog_max_distance);
    var extinction = 0.0;
    var scattering = vec3<f32>(0.0);
    var emissive = vec3<f32>(0.0);
    var phase_weight = 0.0;
    var anisotropy = 0.0;
    var smoke = 0.0;
    var sky_lit = vec3<f32>(0.0);
    for (var k = 0u; k < 8u; k++) {
        let q = froxel_ray_at(quarter_rays[k & 3u], select(near_depth, far_depth, (k & 4u) != 0u));
        let m = fog_medium_at(q, view_depth);
        extinction += m.extinction;
        scattering += m.albedo * m.extinction;
        emissive += m.emissive;
        anisotropy += m.anisotropy * m.scattering_weight;
        phase_weight += m.scattering_weight;
        smoke += m.smoke * m.extinction;
        sky_lit += m.sky_lit;
    }
    var result: FogMedium;
    result.extinction = extinction * 0.125;
    if extinction > 0.0 {
        result.albedo = scattering / extinction;
        result.smoke = clamp(smoke / extinction, 0.0, 1.0);
    }
    result.emissive = emissive * 0.125;
    result.sky_lit = sky_lit * 0.125;
    result.scattering_weight = phase_weight * 0.125;
    if phase_weight > 0.0 { result.anisotropy = anisotropy / phase_weight; }
    return result;
}

/// The sky's light a medium of phase `g` scatters toward the camera at `p`
/// along `ray_dir`, per unit of scattering: the sky table's L2 sky under the
/// Henyey-Greenstein lobe, whose band l is g^l. The table holds irradiance / pi
/// (bands times 1, 2/3 and 1/4): its mean over three axes is band 0, half its
/// difference along the ray band 1, what is left of its mean there band 2. The
/// sky is the open one: neither what stands round `p` nor the medium itself
/// darkens it.
fn sky_inscatter(p: vec3<f32>, ray_dir: vec3<f32>, g: f32) -> vec3<f32> {
    let from_camera = (p - cameras[0].position_near.xyz) * 0.001;
    let side = normalize(cross(ray_dir, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(ray_dir.y) > 0.9)));
    let above = cross(side, ray_dir);
    let ahead = sky_table_eval(from_camera, ray_dir);
    let behind = sky_table_eval(from_camera, -ray_dir);
    let along = 0.5 * (ahead + behind);
    let mean = (2.0 * along
        + sky_table_eval(from_camera, side) + sky_table_eval(from_camera, -side)
        + sky_table_eval(from_camera, above) + sky_table_eval(from_camera, -above)) / 6.0;
    return max(mean + 0.75 * g * (ahead - behind) + 4.0 * g * g * (along - mean), vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = media_list.grid;
    if any(gid >= dims) { return; }

    let coord = vec3<i32>(gid);

    if media_list.has_medium == 0u {
        textureStore(scatter_out, coord, vec4<f32>(0.0));
        if has_live() { textureStore(live_light_out, coord, vec4<f32>(0.0)); }
        return;
    }

    // Deterministic sampling: no randomness, so nothing can flicker. FogMedium
    // and phase are evaluated at the froxel centre; shadow visibility averages
    // four fixed taps spread over the cell (2x2 across the screen, four depth
    // strata), which replaces the old jitter without its noise. Far froxels
    // span metres, so a single tap would alias hard. Where a tap is a ray, a
    // froxel with history takes them in turn over the frames (below).
    // Moving media (smoke) are handled by advecting the history lookup along
    // the wind (see smoke_velocity), not by randomising the samples.
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims.xy);
    let slice_norm = (f32(gid.z) + 0.5) / f32(dims.z);

    let view_depth = media_view_depth_from_slice(slice_norm, fog.fog_max_distance);
    let p = froxel_ray_at(froxel_ray(uv), view_depth);
    let ray_dir = normalize(p - cameras[0].position_near.xyz);

    // The quarter points across the screen: the shadow taps' rays and the medium's.
    var rays: array<vec4<f32>, 4>;
    for (var k = 0u; k < SHAFT_TAPS; k++) {
        let sub = vec2<f32>(select(0.25, 0.75, (k & 1u) != 0u), select(0.25, 0.75, (k & 2u) != 0u));
        rays[k] = froxel_ray((vec2<f32>(gid.xy) + sub) / vec2<f32>(dims.xy));
        let dz = 0.125 + 0.25 * f32(k);
        sample_taps[k] = froxel_ray_at(rays[k],
            media_view_depth_from_slice((f32(gid.z) + dz) / f32(dims.z), fog.fog_max_distance));
    }

    // This froxel's ray segment (radial = view depth / cos) and half-width.
    let radial_scale = distance(p, cameras[0].position_near.xyz) / max(view_depth, 1e-6);
    sample_t0 = media_view_depth_from_slice(f32(gid.z) / f32(dims.z), fog.fog_max_distance) * radial_scale;
    sample_t1 = media_view_depth_from_slice(f32(gid.z + 1u) / f32(dims.z), fog.fog_max_distance) * radial_scale;
    sample_lateral = 0.5 * distance(froxel_ray_at(froxel_ray(uv + vec2<f32>(1.0 / f32(dims.x), 0.0)), view_depth), p);
    sample_center_dir = ray_dir;
    // After the segment: a medium lit by the sky from some distance reads it.
    let medium = medium_averaged(gid, dims, rays, view_depth);
    let density = medium.extinction;
    // What is drawn on its own and only gets its light here.
    var live: FogMedium;
    if has_live() { live = live_in_froxel(gid, dims, rays, p); }
    let live_scatters = live.scattering_weight > 0.0;
    // Nothing here scatters, absorbs or glows: no light to look for, and no
    // history stands without a medium (`temporal_result`).
    if density <= 0.0 && all(medium.emissive <= vec3<f32>(0.0)) && !live_scatters {
        textureStore(scatter_out, coord, vec4<f32>(0.0));
        if has_live() { textureStore(live_light_out, coord, vec4<f32>(0.0)); }
        return;
    }

    var history = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    var live_history = vec4<f32>(0.0);
    if fog_globals.history_valid != 0u && media_list.history_compatible != 0u {
        // History stores the cell average: read it at the cell centre. Reading
        // it at this frame's jittered position resampled the history at a
        // random sub-froxel offset every frame, which blurred it and kept it
        // changing even in a static scene.
        // Smoke is the only moving medium. Its pattern at (p, t) equals the
        // pattern at (p - v*dt, t - dt), so reading history from there is the
        // fog equivalent of a TSR velocity buffer: the history lines up with the
        // smoke instead of lagging behind it (ghosting) or being rejected
        // (noise). Static media have smoke == 0 and read history in place.
        history = sample_history(scatter_history, p - smoke_velocity() * (fog_globals.delta_time * medium.smoke));
        // Weighed by where it was looked for; the light stays where it is.
        if live_scatters { live_history = max(sample_history(live_light_history, p), vec4<f32>(0.0)); }
    }
    // The taps this froxel takes this frame: all without history, else as many
    // as its visibility asks for (`shaft_taps_a_frame`), in turn. Neighbours
    // start on different taps, so what remains of the turn is cell-scale and
    // `scatter_denoised` averages it.
    if (density <= 0.0 || history.w >= 0.0) && (!live_scatters || live_history.w > 0.0) {
        sample_tap_count = shaft_taps_a_frame(media_list.temporal_blend);
        sample_was_lit = any(history.rgb + live_history.rgb > vec3<f32>(0.0));
        sample_tap_first = (gid.x + 2u * gid.y + 3u * gid.z + fog_globals.frame * sample_tap_count) % SHAFT_TAPS;
    }
    // Integrate the complete medium. The full-resolution composite stops at
    // each pixel's surface depth; coarse depth rejection leaks at silhouettes.

    var scattering = vec3<f32>(0.0);
    // What the sky alone lights; without an atmosphere there is none to do so.
    let sky_lit = select(vec3<f32>(0.0), medium.sky_lit, sky_frame.planet.w >= 0.5);
    let scatters = medium.albedo * density;
    // Rounding leaves a trace of `scatters` where the sky lights all of it.
    let by_lights = max(scatters - sky_lit, vec3<f32>(0.0));
    var radiance = vec3<f32>(0.0);
    if live_scatters || any(by_lights > scatters * 1e-4) {
        let single = media_list.single_scattering != 0u;
        // One light for all that scatters here, as their mean would.
        let part = live.extinction / max(live.extinction + density, 1e-20);
        let turns = live.scattering_weight / max(live.scattering_weight + medium.scattering_weight, 1e-20);
        let albedo = mix(medium.albedo, live.albedo, part);
        let anisotropy = mix(medium.anisotropy, live.anisotropy, turns);
        if !single { look_around(p, albedo, clamp(anisotropy, -0.95, 0.95), ray_dir); }
        let cluster = cluster_index(gid / vec3<u32>(8, 8, 4));
        let count = clusters[cluster].count;
        let overflow = count > 64u;
        let iterations = select(count, min(light_count(), FOG_MAX_FROXEL_LIGHTS), overflow);
        for (var li = 0u; li < iterations; li++) {
            var index: u32;
            if overflow { index = light_index(li); } else { index = clusters[cluster].lights[li]; }
            radiance += inscatter_from_light(index, p, ray_dir, anisotropy);
        }
        // What arrives from all sides, whatever the phase function.
        if media_list.ambient_off == 0u {
            radiance += air_light_at(air_light, linear_samp, uv, view_depth)
                * select(around.outside, vec3<f32>(1.0), single);
        }
        scattering = radiance * by_lights;
    }
    if any(sky_lit > vec3<f32>(0.0)) {
        scattering += sky_inscatter(p, ray_dir, clamp(medium.anisotropy, -0.95, 0.95)) * sky_lit;
    }
    scattering += medium.emissive;
    if has_live() {
        var light = vec4<f32>(0.0);
        if live_scatters {
            let before = live_history.rgb / max(live_history.w, 1e-3);
            let blend = select(media_list.temporal_blend, 1.0, live_history.w <= 0.0
                || (all(radiance <= vec3<f32>(0.0)) && !sample_still_lit));
            light = vec4<f32>(mix(before, radiance, blend), 1.0);
        }
        textureStore(live_light_out, coord, clamp(light, vec4<f32>(0), vec4<f32>(65504)));
    }

    var result = vec4<f32>(scattering, density);

    if history.w >= 0.0 {
        // Reject history at moving smoke edges and after density changes.
        // Stable interiors retain the low-noise lighting history.
        // Dark on this frame's taps alone darkens the history by its share, it
        // does not end it.
        if sample_still_lit {
            result = temporal_blend(result, history, media_list.temporal_blend, media_list.history_rejection);
        } else {
            result = temporal_result(result, history, media_list.temporal_blend, media_list.history_rejection);
        }
    }

    textureStore(scatter_out, coord, clamp(result, vec4<f32>(0), vec4<f32>(65504)));
}

// Stable (1-exp(-tau))/sigma_t, including the exact vacuum limit. The series
// avoids cancellation for thin media without suppressing their scattering.
fn segment_integral(sigma_t: f32, length: f32) -> f32 {
    let tau = sigma_t * length;
    if tau < 0.01 { return length * (1.0 - tau * 0.5 + tau * tau / 6.0 - tau * tau * tau / 24.0); }
    return (1.0 - exp(-tau)) / sigma_t;
}

// ── Integration ─────────────────────────────────────────────────────────────

/// 3x3 tent filter over the screen axes of the scattering grid, as four
/// bilinear taps at the corners of the centre texel (weights 1-2-1 x 1-2-1).
/// Any froxel whose history was rejected, or whose single shadow tap is still
/// converging, carries per-cell noise; this removes the residual cell-scale
/// static before it is integrated along depth. Depth is not filtered, so fog
/// never leaks across a surface.
fn scatter_denoised(uvw: vec3<f32>) -> vec4<f32> {
    let physical = textureDimensions(scatter_in);
    let o = 0.5 / vec2<f32>(media_list.grid.xy);
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let d = vec2<f32>(select(-o.x, o.x, (i & 1u) != 0u), select(-o.y, o.y, (i & 2u) != 0u));
        sum += textureSampleLevel(scatter_in, linear_samp,
            scatter_coordinates(vec3<f32>(uvw.xy + d, uvw.z), physical), 0.0);
    }
    return sum * 0.25;
}

@compute @workgroup_size(8, 8, 1)
fn cs_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(integrated_out);
    if gid.x >= dims.x || gid.y >= dims.y { return; }
    if media_list.has_medium == 0u {
        for (var z = 0u; z < dims.z; z++) {
            textureStore(integrated_out, vec3<i32>(vec2<i32>(gid.xy), i32(z)), vec4<f32>(0, 0, 0, 1));
        }
        return;
    }

    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims.xy);

    // Slice planes are constant view depth, so a ray at the screen edge travels
    // further between two slices than one down the centre. Without this the fog
    // thins toward the corners.
    let ndc = helio_uv_to_ndc(uv) + cameras[0].jitter_frame.xy;
    let dir = pixel_ray(ndc);
    let cos_a = max(dot(dir, normalize(cameras[0].forward_far.xyz)), 1e-4);

    var accum = vec3<f32>(0.0);
    var transmittance = 1.0;
    var prev_depth = MEDIA_NEAR;

    for (var z = 0u; z < dims.z; z++) {
        let slice_norm = (f32(z) + 1.0) / f32(dims.z);
        let depth = media_view_depth_from_slice(slice_norm, fog.fog_max_distance);
        let step_len = max(depth - prev_depth, 0.0) / cos_a;
        prev_depth = depth;

        let uvw = vec3<f32>(uv, (f32(z) + 0.5) / f32(dims.z));
        let s = scatter_denoised(uvw);
        let scattering = s.rgb;
        let sigma_t = max(s.a, 0.0);

        let step_transmittance = exp(-sigma_t * step_len);

        // Hillaire's analytic slice integral: the exact integral of scattering
        // over a segment of constant density, rather than a point sample scaled
        // by step length. Point-sampling over-brightens as density rises, because
        // it has no saturation term.
        let s_int = scattering * segment_integral(sigma_t, step_len);

        accum += transmittance * s_int;
        transmittance *= step_transmittance;

        textureStore(
            integrated_out,
            vec3<i32>(i32(gid.x), i32(gid.y), i32(z)),
            vec4<f32>(min(accum, vec3<f32>(65504)), transmittance),
        );
    }
}
