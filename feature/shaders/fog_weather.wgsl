// What the weather holds up in the air at a point (`weather.rs`). Read after
// fog_medium.wgsl; a shader that reads it also declares `weather_frame:
// WeatherFrame` and `weather_points: texture_3d<f32>`.

struct WeatherFrame {
    // From the frame's space to the two maps.
    amounts: array<vec4<f32>, 2>,
    ground: array<vec4<f32>, 2>,
    // What one of each amount takes of the light in a metre.
    takes: vec4<f32>,
    // The height that those of the ground are over, and the ground and the low
    // land where their map ends.
    over: f32,
    beyond_ground: f32,
    beyond_low: f32,
    // From the first time to the second.
    later: f32,
    // Metres from the eye that it is known. 0: there is none.
    reach: f32,
    _pad0: f32, _pad1: f32, _pad2: f32,
}

struct WeatherHere {
    takes: vec4<f32>,
    // Where the ground and the low land are, as the medium measures heights.
    ground: vec2<f32>,
}

// The share of the ground's map, at its edge, in which it goes over to what is
// beyond.
const GROUND_EDGE: f32 = 0.06;
// Slices of `weather_points`: the amounts at two times, then the ground.
const WEATHER_SLICES: f32 = 3.0;
// The amount that comes down from the sky (`FALLS` in Rust).
const WEATHER_FALLS: u32 = 1u;

fn weather_here(p: vec3<f32>) -> WeatherHere {
    var here: WeatherHere;
    if weather_frame.reach <= 0.0 { return here; }
    let at = vec4<f32>(p, 1.0);
    let amounts = vec2<f32>(dot(weather_frame.amounts[0], at), dot(weather_frame.amounts[1], at));
    let time = (0.5 + weather_frame.later) / WEATHER_SLICES;
    here.takes = weather_frame.takes * textureSampleLevel(weather_points, linear_samp, vec3<f32>(amounts, time), 0.0);
    let ground = vec2<f32>(dot(weather_frame.ground[0], at), dot(weather_frame.ground[1], at));
    let edge = min(ground, 1.0 - ground);
    let inside = smoothstep(0.0, GROUND_EDGE, min(edge.x, edge.y));
    var heights = vec2<f32>(weather_frame.beyond_ground, weather_frame.beyond_low);
    if inside > 0.0 {
        let told = textureSampleLevel(weather_points, linear_samp, vec3<f32>(ground, 2.5 / WEATHER_SLICES), 0.0).xy;
        heights = mix(heights, told, inside);
    }
    here.ground = weather_frame.over + heights;
    return here;
}

// A global medium as it is where the weather is `here`: one of the weather's
// takes what there is of its amount, and no more than its row says. The last
// two amounts begin at the ground and at the low land.
fn medium_here(m: WorldMedium, here: WeatherHere) -> WorldMedium {
    var placed = m;
    if m.map == 0u { return placed; }
    let amount = min(m.map - 1u, 3u);
    placed.extinction = min(here.takes[amount], m.extinction);
    if amount >= 2u { placed.height = min(here.ground[amount - 2u], m.height); }
    return placed;
}
