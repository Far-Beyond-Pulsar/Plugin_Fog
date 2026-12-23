// Ray fog's light past the frame's meshes, by one ray (`//!use
// ray_fog_light_reach`, with `helio_mesh_api::RayOccluders` at group 1, `//!use
// light_rays`, `//!use mesh_ray_occlusion` and `//!use sun_occlusion`), and for
// the sun past what `//!use ray_fog_map_reach` holds: nothing, unless the
// project asks for the maps (`RayFogSettings::sun_maps`).
@group(0) @binding(3) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(0) @binding(4) var sun_occlusion_maps: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> sun_occlusion_pages: array<u32>;

fn light_reach_provided() -> f32 { return 1.0; }

// Past the meshes (cut-outs by their alpha at a pixel's width, glass by its
// tint), and for a sun past the terrain its occlusion map holds.
fn light_reach(light: GpuLight, p: vec3<f32>) -> vec3<f32> {
    if !light_traces_shadows(light) { return vec3<f32>(1.0); }
    let from_eye = p - cameras[0].position_near.xyz;
    // A grid pixel's width at `p`.
    let width = length(from_eye) * 2.0 / (cameras[0].proj[1][1] * f32(g.low_size.y));
    let ray = light_shadow_ray(light, light_arrival(light, p), p, width, MIN_LIGHT_DISTANCE);
    var through = vec3<f32>(1.0);
    let cull = mesh_ray_cull(ray);
    if ray.t_max > 0.0 && cull.x != 0u {
        let past = mesh_ray_through(ray, helio_pcg(bitcast<u32>(p.x) ^ helio_pcg(bitcast<u32>(p.z) ^ g.frame)), cull);
        through = past.through;
        rays_cut += u32(past.cut);
    }
    if light_is_sun(light) && any(through > vec3<f32>(0.0)) {
        if sun_occlusion_frame.info.x > 0.0 {
            through *= sun_occlusion_point(from_eye, max(length(from_eye) * 0.02, 0.25));
        }
        through *= map_reach(light, p);
    }
    return through;
}
