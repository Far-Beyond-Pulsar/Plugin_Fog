// Ray fog's light past the shadow maps' casters alone (`//!use
// ray_fog_light_reach`, over `//!use ray_fog_map_reach`).

// Whether the frame has casters to look up (the provider debug view).
fn light_reach_provided() -> f32 {
    return select(0.0, 1.0, textureDimensions(shadow_atlas).x > 1u);
}

fn light_reach(light: GpuLight, p: vec3<f32>) -> vec3<f32> {
    return map_reach(light, p);
}
