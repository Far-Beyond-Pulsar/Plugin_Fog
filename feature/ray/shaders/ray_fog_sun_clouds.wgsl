// The frame's sun transmittance for ray fog (`//!use ray_fog_sun_clouds`, with
// `//!use sun_transmittance`): the shadow of the clouds and of the other media
// the light crosses, by channel: ray fog is in the global haze as a surface is.
@group(0) @binding(25) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(26) var sun_transmittance_map: texture_2d<f32>;

// The share of the directional light from `toward` (unit) that reaches
// camera-relative `p` (metres), by channel: 1 for any light but the sun, and without media.
fn sun_clouds(toward: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    return sun_transmittance_towards(toward, p);
}
