// The fog's lights past the frame's meshes, by a ray a tap (after
// `volumetric_fog.wgsl`, with `helio_mesh_api::RayOccluders` at group 2,
// `//!use light_rays` and `//!use mesh_ray_occlusion`):
// `shaft_caster_visibility` of a graph that draws no shadow maps.

/// Rays a froxel with history takes a frame, a light (and the rest only where
/// these end in shadow what was lit): the fewest that give each
/// of the four taps four turns within the history's length (`1 / blend`
/// frames), so the average holds them all and a turn moves it by little
/// (`0.036` of a froxel's light at the default blend of 0.05, before
/// `scatter_denoised`). A shorter history takes more.
fn shaft_taps_a_frame(blend: f32) -> u32 {
    return u32(clamp(ceil(4.0 * f32(SHAFT_TAPS) * blend), 1.0, f32(SHAFT_TAPS)));
}

/// Fraction of `light_idx` reaching `p0` past the meshes, tinted by the glass
/// crossed. The ray is as wide as the froxel, so a canopy's leaves stop their
/// share of it (`cut_out_shadow`), drawn anew every frame.
fn shaft_caster_visibility(light_idx: u32, p0: vec3<f32>) -> vec3<f32> {
    let light = lights[light_idx];
    if !light_traces_shadows(light) { return vec3<f32>(1.0); }
    let p = shaft_query_point(light, p0);
    let ray = light_shadow_ray(light, light_arrival(light, p), p, 2.0 * sample_lateral, scene_surface_offset(p, 0.0));
    let cull = mesh_ray_cull(ray);
    if ray.t_max <= 0.0 || cull.x == 0u { return vec3<f32>(1.0); }
    let seed = helio_pcg(bitcast<u32>(p.x) ^ helio_pcg(bitcast<u32>(p.y) ^ helio_pcg(bitcast<u32>(p.z) ^ helio_pcg(fog_globals.frame))));
    return mesh_ray_through(ray, seed, cull).through;
}
