//!use helio_prelude
//!use frame_sky
//!use sun_transmittance
//!use sun_transmittance_writer
//
// What the global media leave of the sky's sun for the surfaces under them, by
// height: the haze of the frame's sun transmittance (`haze.rs`). Read after
// fog_medium.wgsl and fog_weather.wgsl.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> fog_globals: FogGlobals;
@group(0) @binding(2) var<storage, read> global_media: array<WorldMedium>;
@group(0) @binding(3) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(4) var<uniform> weather_frame: WeatherFrame;
@group(0) @binding(5) var weather_points: texture_3d<f32>;
@group(0) @binding(6) var linear_samp: sampler;
@group(0) @binding(7) var<storage, read_write> sun_transmittance_frame: SunTransmittanceFrame;
// Declared for the shared code, which this module never calls.
@group(0) @binding(8) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(9) var<uniform> medium_grids: array<MediumGrid, MOST_GRIDS>;
@group(0) @binding(10) var medium_tiles: texture_3d<u32>;
@group(0) @binding(11) var medium_points: texture_3d<f32>;

// Metres of the way to the sun that the froxels look for media on
// (`light_max_distance`): what the ground takes is what the air over it does.
override LIGHT_DISTANCE: f32 = 1000.0;

// The optical depth, straight up, to which haze is thin: a level's sun is as
// bright on the ground as it is authored. From there to the second the haze's
// own share takes over, with no step and none in how fast it changes.
const THIN: f32 = 0.5;
const THICK: f32 = 2.0;

@group(0) @binding(12) var<storage, read_write> probe: array<vec4<f32>, 8>;

// Media rows are indexed by entity, mostly holes: one group finds the live ones.
const SCAN_THREADS: u32 = 256u;
const MOST_LAYERS: u32 = 64u;
var<workgroup> wg_rows: array<u32, MOST_LAYERS>;
var<workgroup> wg_count: atomic<u32>;
/// How much higher than the camera the middle height is, m.
var<workgroup> wg_middle: f32;
/// The cosine of the sun's angle from straight up.
var<workgroup> wg_cos_zenith: f32;

/// Whether a medium lies in layers over the ground. One without a top is as
/// thick wherever the light comes from, and says nothing of a sun over it.
fn is_layered(m: WorldMedium) -> bool {
    return m.extinction > 0.0 && m.mode != FOG_MODE_UNIFORM && m.height_falloff > 0.0
        && world_medium_active(m, cameras[0].view_info.w);
}

/// The optical depth of `m` straight up from `rise` metres over the camera, as
/// far as the froxels look toward the sun. `base`: how much higher than the
/// camera it begins. (Smoke is about as thick on average as its envelope.)
fn layer_depth(m: WorldMedium, base: f32, rise: f32) -> f32 {
    let config = world_config(m);
    let looked = select(LIGHT_DISTANCE, max(LIGHT_DISTANCE, weather_frame.reach), m.map != 0u) * wg_cos_zenith;
    // What begins at the ground of each place is whole in a valley lower than
    // this one, not thicker by the way down to it.
    var bottom = rise - base;
    if m.map >= 3u { bottom = max(bottom, 0.0); }
    let top = bottom + looked;
    let full = max(min(top, 0.0) - min(bottom, 0.0), 0.0);
    let thins = (exp(-max(bottom, 0.0) * config.fog_height_falloff) - exp(-max(top, 0.0) * config.fog_height_falloff))
        / config.fog_height_falloff;
    return config.fog_density * (full + max(thins, 0.0));
}

@compute @workgroup_size(256)
fn cs_haze(@builtin(local_invocation_index) lid: u32) {
    if lid == 0u { atomicStore(&wg_count, 0u); }
    workgroupBarrier();
    let eye = cameras[0].position_near.xyz;
    let here = weather_here(eye);
    for (var i = lid; i < arrayLength(&global_media); i += SCAN_THREADS) {
        if global_media[i].enabled == 0u || !is_layered(medium_here(global_media[i], here)) { continue; }
        let slot = atomicAdd(&wg_count, 1u);
        if slot < MOST_LAYERS { wg_rows[slot] = i; }
    }
    workgroupBarrier();
    let count = min(atomicLoad(&wg_count), MOST_LAYERS);
    let has_sun = sky_frame.planet.w > 0.5 && sky_frame.directional_light_count.y != 0u;
    let is_there = count > 0u && has_sun && fog_globals.enabled != 0u;
    if lid == 0u {
        probe[0] = vec4<f32>(f32(count), f32(has_sun), f32(is_there), f32(arrayLength(&global_media)));
        probe[1] = vec4<f32>(sky_frame.planet.w, f32(sky_frame.directional_light_count.y), dot(sky_frame.sun.xyz, normalize(eye)), f32(fog_globals.enabled));
        probe[2] = vec4<f32>(weather_frame.reach, here.takes.x, here.takes.y, here.takes.z);
        var rows = 0u;
        for (var i = 0u; i < arrayLength(&global_media); i++) { if global_media[i].enabled != 0u { rows += 1u; } }
        probe[3] = vec4<f32>(f32(rows), here.takes.w, here.ground.x, here.ground.y);
        if is_there {
            // Heights are closest around where the layer begins that thins the
            // fastest, and over its planet.
            var first = global_media[wg_rows[0]];
            for (var k = 1u; k < count; k++) {
                let other = global_media[wg_rows[k]];
                if other.height_falloff > first.height_falloff { first = other; }
            }
            let up = medium_up(eye, first.planet);
            var curve = 0.0;
            if first.planet.w > 0.0 { curve = 1.0 / length(eye - in_frame(first.planet.xyz)); }
            wg_middle = medium_here(first, here).height - medium_height(eye, first.planet);
            wg_cos_zenith = clamp(dot(sky_frame.sun.xyz, up), 0.05, 1.0);
            sun_transmittance_frame.haze.toward = vec4<f32>(normalize(sky_frame.sun.xyz), 1.0);
            sun_transmittance_frame.haze.up = vec4<f32>(up, curve);
            sun_transmittance_frame.haze.middle = vec4<f32>(wg_middle, 0.0, 0.0, 0.0);
        } else {
            sun_transmittance_frame.haze.toward = vec4<f32>(0.0);
        }
    }
    workgroupBarrier();
    if !is_there || lid >= SUN_HAZE_HEIGHTS { return; }

    // The layers over this height as one of their mean albedo and phase.
    let rise = wg_middle + sun_haze_height(lid);
    var depth = 0.0;
    var scattered = vec3<f32>(0.0);
    var turned = 0.0;
    for (var k = 0u; k < count; k++) {
        let m = medium_here(global_media[wg_rows[k]], here);
        let part = layer_depth(m, m.height - medium_height(eye, m.planet), rise);
        let scatters = clamp(m.albedo, vec3<f32>(0.0), vec3<f32>(1.0)) * part;
        depth += part;
        scattered += scatters;
        turned += finite_clamp(m.anisotropy, 0.0, 0.95) * dot(scatters, vec3<f32>(1.0 / 3.0));
    }
    let albedo = scattered / max(depth, 1e-20);
    let g = turned / max(dot(scattered, vec3<f32>(1.0 / 3.0)), 1e-20);
    var share = vec3<f32>(1.0);
    let thick = smoothstep(THIN, THICK, depth);
    if thick > 0.0 {
        for (var c = 0u; c < 3u; c++) {
            share[c] = mix(1.0, sun_haze_share(depth, albedo[c], g, wg_cos_zenith), thick);
        }
    }
    sun_transmittance_frame.haze.shares[lid] = vec4<f32>(share, 0.0);
    if lid == SUN_HAZE_HEIGHTS / 2u {
        probe[4] = vec4<f32>(depth, share);
        probe[5] = vec4<f32>(albedo, g);
        probe[6] = vec4<f32>(rise, wg_middle, wg_cos_zenith, 0.0);
    }
}
