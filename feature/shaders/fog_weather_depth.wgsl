// What the weather's media take from a light on its way, the same for the air it
// lights (volumetric_fog.wgsl) and for the ground (fog_sunlight.wgsl). Read after
// fog_medium.wgsl and fog_weather.wgsl; a shader that reads it says which media
// there are: `weather_medium_count()`, and `weather_medium(i)`, whose `map` is 0
// where it is none of the weather's.

// What they take from `p` along `dir`: part by part, each three times as long as
// all before it, and as thick as the weather is in its middle. The first is as
// thick as at `p`, where mist fills one valley and not the next.
const WEATHER_PARTS: u32 = 4u;

// The optical depth of each of the weather's amounts from `p` along `dir`.
fn weather_depths(p: vec3<f32>, dir: vec3<f32>, distance: f32) -> vec4<f32> {
    var taus = vec4<f32>(0.0);
    if weather_frame.reach <= 0.0 { return taus; }
    var begins = 0.0;
    var ends = distance / 27.0;
    for (var part = 0u; part < WEATHER_PARTS; part++) {
        let from_here = p + dir * begins;
        let here = weather_here(select(p + dir * (0.5 * (begins + ends)), p, part == 0u));
        for (var i = 0u; i < weather_medium_count(); i++) {
            let m = weather_medium(i);
            if m.map == 0u { continue; }
            let tau = global_optical_depth(world_config(medium_here(m, here)), m.planet, from_here, dir, ends - begins, 1u);
            taus += select(vec4<f32>(0.0), vec4<f32>(tau), vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(min(m.map - 1u, 3u)));
        }
        begins = ends;
        ends *= 3.0;
    }
    return taus;
}
