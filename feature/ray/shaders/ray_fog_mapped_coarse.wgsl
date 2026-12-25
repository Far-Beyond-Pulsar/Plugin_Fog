// Ray fog's light past the shadow maps' casters and past the casters traced
// instead of drawn into them (`//!use ray_fog_light_reach`, over `//!use
// ray_fog_map_reach` and `//!use coarse_sun_visibility`): the sun's maps,
// then the coarse sun map, which only the sun it is of reads.

@group(0) @binding(23) var<storage, read> coarse_sun_frame: CoarseSunFrame;
@group(0) @binding(24) var<storage, read> coarse_sun_map: array<vec2<f32>>;

// Whether the frame has casters to look up (the provider debug view).
fn light_reach_provided() -> f32 {
    return select(0.0, 1.0, textureDimensions(shadow_atlas).x > 1u);
}

fn light_reach(light: GpuLight, p: vec3<f32>) -> vec3<f32> {
    let mapped = map_reach(light, p);
    if !light_is_sun(light) {
        return mapped;
    }
    return mapped * coarse_sun_visibility(light.shadow_index, p, cameras[0].position_near.xyz);
}
