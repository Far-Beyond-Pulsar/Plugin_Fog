// The fog's lights past their shadow maps' casters (after
// `volumetric_fog.wgsl`, with `//!use shadow_atlas` and `//!use
// shadow_lookup`): `shaft_caster_visibility` of a graph that draws shadow maps.

@group(0) @binding(4) var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(5) var                shadow_atlas:    texture_depth_2d_array;
@group(0) @binding(6) var                shadow_samp:     sampler_comparison;
@group(0) @binding(20) var               static_shadow_atlas: texture_depth_2d_array;
/// Translucent casters (stained glass): rgb = 1 - T, a = 1 - nearest pane depth.
@group(0) @binding(21) var               shadow_transmittance: texture_2d_array<f32>;

/// Every tap, every frame: a tap is one comparison.
fn shaft_taps_a_frame(blend: f32) -> u32 { return SHAFT_TAPS; }

/// Fraction of `light_idx` reaching `p0` past its shadow maps' casters.
///
/// One comparison tap, not the PCF/PCSS kernel deferred lighting uses. That is
/// affordable because it runs once per froxel rather than once per pixel per
/// step, and the temporal blend averages the result across frames.
fn shaft_caster_visibility(light_idx: u32, p0: vec3<f32>) -> vec3<f32> {
    if textureDimensions(shadow_atlas).x <= 1u { return vec3<f32>(1.0); }
    let light = lights[light_idx];
    if light.shadow_index == LIGHT_NO_SHADOW { return vec3<f32>(1.0); }
    let p = shaft_query_point(light, p0);

    var layer = light.shadow_index;

    if light.light_type == LIGHT_DIRECTIONAL {
        let dist = length(p - cameras[0].position_near.xyz);
        let sel = shadow_csm_select(dist, shadow_csm_splits(light.shadow_index));
        layer = light.shadow_index + sel.cascade_a;
    } else if light_shadow_is_cube(light) {
        layer = light.shadow_index + point_light_face(p - light.position_range.xyz);
    }

    if layer >= arrayLength(&shadow_matrices) { return vec3<f32>(1.0); }
    let proj = shadow_project(shadow_matrices[layer].mat, p);
    // Outside the map or behind the light: lit, not shadowed. Returning 0.0 would
    // ring the fog with a black shell wherever the cascade ends.
    if !proj.valid { return vec3<f32>(1.0); }

    // Dynamic (movable) and cached static casters, as deferred lighting does.
    let lit = min(budget_compare(shadow_atlas, shadow_samp, proj.uv, u32(layer), proj.depth, 32u),
                  budget_compare(static_shadow_atlas, shadow_samp, proj.uv, u32(layer), proj.depth, 16u));
    if lit <= 0.0 || budget_layer(layer) >= textureNumLayers(shadow_transmittance) { return vec3<f32>(lit); }
    // Light that crossed stained glass arrives coloured: the shafts take the
    // panes' tint, not just their outline.
    return lit * budget_glass_tint(shadow_transmittance, proj.uv, i32(layer), 1.0 - proj.depth);
}
