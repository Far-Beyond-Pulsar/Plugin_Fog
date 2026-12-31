//!use helio_prelude
//!use frame_media
//!use frame_sky
//!use light_list
//!use light_main_sun
//!use sun_transmittance
//!use sun_transmittance_writer
//
// What the weather's dust, rain, snow and mist leave of the sun for what it
// lights: the wide part of the frame's sun transmittance (`sunlight.rs`). The
// froxels take the same media from the sun themselves, and never read this.
// Read after fog_medium.wgsl, fog_weather.wgsl and fog_weather_depth.wgsl.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> fog_globals: FogGlobals;
@group(0) @binding(2) var<storage, read> global_media: array<WorldMedium>;
@group(0) @binding(3) var<uniform> weather_frame: WeatherFrame;
@group(0) @binding(4) var weather_points: texture_3d<f32>;
@group(0) @binding(5) var linear_samp: sampler;
@group(0) @binding(6) var<storage, read> directional: DirectionalLights;
@group(0) @binding(7) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(8) var<storage, read_write> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(9) var wide_out: texture_storage_2d<rgba16float, write>;
// The row of the medium of each of the weather's amounts, from 1; 0: none.
@group(0) @binding(10) var<storage, read_write> listed: array<u32, 4>;
// Declared for what is shared, which this module never calls.
@group(0) @binding(11) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(12) var<uniform> medium_grids: array<MediumGrid, MOST_GRIDS>;
@group(0) @binding(13) var medium_tiles: texture_3d<u32>;
@group(0) @binding(14) var medium_points: texture_3d<f32>;

fn weather_medium_count() -> u32 { return 4u; }
fn weather_medium(i: u32) -> WorldMedium {
    var m: WorldMedium;
    let row = listed[i];
    if row != 0u { m = global_media[row - 1u]; }
    return m;
}

// Media rows are indexed by entity, mostly holes: one group finds the weather's.
@compute @workgroup_size(256)
fn list_weather(@builtin(local_invocation_index) lid: u32) {
    for (var i = lid; i < arrayLength(&global_media); i += 256u) {
        let m = global_media[i];
        if m.map == 0u || !world_medium_active(m, cameras[0].view_info.w) { continue; }
        listed[min(m.map - 1u, 3u)] = i + 1u;
    }
}

// The places are the points of the weather's own map of its amounts, and heights
// are those that its media measure. All of them are over the same ground.
@compute @workgroup_size(1)
fn place() {
    let toward = light_main_sun();
    var first = 0u;
    while first < 4u && listed[first] == 0u { first++; }
    if first == 4u || dot(toward, toward) <= 0.0 {
        sun_transmittance_frame.wide.toward = vec4<f32>(0.0);
        return;
    }
    let eye = cameras[0].position_near.xyz;
    let planet = weather_medium(first).planet;
    var ball = vec4<f32>(0.0, in_frame(vec3<f32>(0.0, weather_frame.over, 0.0)).y - eye.y, 0.0, 0.0);
    if planet.w > 0.0 { ball = vec4<f32>(in_frame(planet.xyz) - eye, planet.w + weather_frame.over); }
    let rows = weather_frame.amounts;
    sun_transmittance_frame.wide = SunWide(
        vec4<f32>(rows[0].xyz, dot(rows[0], vec4<f32>(eye, 1.0))),
        vec4<f32>(rows[1].xyz, dot(rows[1], vec4<f32>(eye, 1.0))),
        ball,
        vec4<f32>(toward, 1.0),
    );
}

fn wide_up(p: vec3<f32>) -> vec3<f32> {
    let ball = sun_transmittance_frame.wide.ball;
    if ball.w > 0.0 { return normalize(p - ball.xyz); }
    return vec3<f32>(0.0, 1.0, 0.0);
}

// The point `height` high on the line along `axis` through `p`.
fn at_height(p: vec3<f32>, axis: vec3<f32>, height: f32) -> vec3<f32> {
    var at = p;
    for (var i = 0u; i < 3u; i++) {
        at += axis * ((height - sun_wide_height(at)) / max(dot(wide_up(at), axis), 0.2));
    }
    return at;
}

// The share of an even light on a layer that comes out below, by two streams:
// the layer is `depth` deep and scatters evenly, all but the share `absorbs`.
fn layer_lets_through(depth: vec3<f32>, absorbs: vec3<f32>) -> vec3<f32> {
    let root = sqrt(max(absorbs, vec3<f32>(1e-4)));
    let back = (1.0 - root) / (1.0 + root);
    let left = exp(-sqrt(3.0) * root * depth);
    return (1.0 - back * back) * left / (1.0 - back * back * left * left);
}

// The share of the sun's light that comes down through a haze whose optical
// depth toward the sun is `depth`, the sun at the cosine `facing` from straight
// up. What is not turned aside comes straight. Of the rest, what scatters goes on
// through a layer that scatters evenly (`media_turned`), and more of it down from
// a high sun than from a low one (Eddington's approximation). Against path traced
// layers of dust and of mist it is 0.04 off in the mean, and at most 0.16, for
// mist under a low sun.
fn comes_down(depth: f32, facing: f32, turned: MediaTurned) -> vec3<f32> {
    let slant = depth * turned.extinction;
    let straight = exp(-slant);
    let below = layer_lets_through(slant * facing, turned.absorbs);
    return straight + (1.0 - straight) * turned.scatters * (0.5 + 0.75 * facing) * below;
}

@compute @workgroup_size(8, 8, 1)
fn light(@builtin(global_invocation_id) id: vec3<u32>) {
    let wide = sun_transmittance_frame.wide;
    if wide.toward.w <= 0.0 { return; }
    let eye = cameras[0].position_near.xyz;
    // Back from the place in the tile to a point there, on the plane of the
    // map's two ways through the eye.
    let n = cross(wide.across.xyz, wide.along.xyz);
    let uv = (vec2<f32>(id.xy) + 0.5) / f32(SUN_WIDE_SIDE) - vec2<f32>(wide.across.w, wide.along.w);
    let there = (cross(wide.along.xyz, n) * uv.x + cross(n, wide.across.xyz) * uv.y) / dot(n, n);
    let axis = normalize(n) * select(-1.0, 1.0, dot(n, wide_up(vec3<f32>(0.0))) >= 0.0);
    let ground = at_height(there, axis, 0.0);
    // The lower of the ground and the low land around: what a surface there is over.
    let lies = weather_here(eye + ground).ground - weather_frame.over;
    let land = min(lies.x, lies.y);
    let p = at_height(ground, axis, land + sun_wide_level(id.z));

    let depths = weather_depths(eye + p, wide.toward.xyz, weather_frame.reach);
    var scattered = vec3<f32>(0.0);
    var weight = 0.0;
    var g = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let m = weather_medium(i);
        let scatters = clamp(m.albedo, vec3<f32>(0.0), vec3<f32>(1.0)) * depths[i];
        let mean = dot(scatters, vec3<f32>(1.0 / 3.0));
        scattered += scatters;
        weight += mean;
        g += finite_clamp(m.anisotropy, -0.95, 0.95) * mean;
    }
    let depth = dot(depths, vec4<f32>(1.0));
    var share = vec3<f32>(1.0);
    if depth > 1e-5 {
        let facing = clamp(dot(wide_up(p), wide.toward.xyz), 0.02, 1.0);
        share = comes_down(min(depth, 80.0), facing, media_turned(scattered / depth, g / max(weight, 1e-9)));
    }
    textureStore(wide_out, sun_wide_tile(i32(id.z)) + vec2<i32>(id.xy), vec4<f32>(share, land));
}
