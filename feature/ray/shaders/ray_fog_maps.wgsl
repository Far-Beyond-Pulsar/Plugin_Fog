// Ray fog's lookup in the shadow maps (`//!use ray_fog_map_reach`, with `//!use
// shadow_atlas`, `//!use shadow_lookup` and `//!use shadow_visibility`): the
// whole of a light's reach without ray queries, and beside them the sun's past
// casters no acceleration structure holds.
@group(0) @binding(18) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(19) var shadow_atlas: texture_depth_2d_array;
@group(0) @binding(20) var static_shadow_atlas: texture_depth_2d_array;
@group(0) @binding(21) var shadow_samp: sampler_comparison;

// One comparison against the maps.
fn map_reach(light: GpuLight, p: vec3<f32>) -> vec3<f32> {
    if textureDimensions(shadow_atlas).x <= 1u { return vec3<f32>(1.0); }
    let eye = cameras[0].position_near.xyz;
    let face = shadow_map_face(light, p, eye);
    if face >= arrayLength(&shadow_matrices) { return vec3<f32>(1.0); }
    let q = shadow_map_query_point(light, face, p, 1.5, 0.02);
    let proj = shadow_project(shadow_matrices[face].mat, q);
    if !proj.valid { return vec3<f32>(1.0); }
    return vec3<f32>(shadow_map_lit(shadow_atlas, static_shadow_atlas, shadow_samp, proj.uv, face, proj.depth));
}
