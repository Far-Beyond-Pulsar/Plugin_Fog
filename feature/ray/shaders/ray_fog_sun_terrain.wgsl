// The terrain's sun occlusion for ray fog (`//!use ray_fog_sun_terrain`, with
// `//!use sun_occlusion`): ridges, and anything else its pages hold that the
// shadow maps and the rays do not, as the volumetric fog's shafts take it.
@group(0) @binding(3) var<uniform> sun_occlusion_frame: SunOcclusionFrame;
@group(0) @binding(4) var sun_occlusion_maps: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> sun_occlusion_pages: array<u32>;

// The sun's share at camera-relative `p` (metres): 1 where no page holds it or
// none is published.
fn sun_terrain(p: vec3<f32>) -> f32 {
    return sun_occlusion_point(p, max(length(p) * 0.02, 0.25));
}
