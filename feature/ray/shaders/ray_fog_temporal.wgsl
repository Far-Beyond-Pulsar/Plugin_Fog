//!use helio_prelude

// ── Ray fog: temporal accumulation ───────────────────────────────────────────
//
// A fog has no surface to reproject by, so the march's info holds the in-scatter
// weighted mean distance along the pixel's ray, and the history is read where
// that point was last frame (rotation is exact; translation is exact at that
// distance). The history is clipped to the current neighbourhood's mean and
// spread (a variance clip), so what changed (a light moved, a caster passed) is
// not ghosted, and rejected whole when the camera cut.

struct TemporalParams {
    // The weight of the current frame.
    blend: f32,
    // 0: no usable history (the first frame, a cut, a resize, a moved origin).
    valid: u32,
    low_size: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> params: TemporalParams;
@group(0) @binding(2) var current: texture_2d<f32>;
@group(0) @binding(3) var history: texture_2d<f32>;
@group(0) @binding(4) var linear_samp: sampler;
@group(0) @binding(5) var out_history: texture_storage_2d<rgba16float, write>;
// x: the mean distance of the current light, metres.
@group(0) @binding(6) var info: texture_2d<f32>;

// How many spreads of the neighbourhood the history may lie from its mean.
const CLIP_SPREADS: f32 = 1.25;

// Every channel neither an infinity nor a NaN (by the exponent bits). A texel
// that fails is never blended: one would stay in the history for good, and the
// bilinear tap would carry it to its neighbours.
fn all_finite(v: vec4<f32>) -> bool {
    return all((bitcast<vec4<u32>>(v) & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u));
}

fn current_at(px: vec2<i32>) -> vec4<f32> {
    let v = textureLoad(current, px, 0);
    return select(vec4<f32>(0.0), v, all_finite(v));
}

@compute @workgroup_size(8, 8)
fn cs_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= params.low_size) { return; }
    let px = vec2<i32>(gid.xy);
    let c = current_at(px);
    var result = c;
    if params.valid != 0u {
        var m1 = vec3<f32>(0.0);
        var m2 = vec3<f32>(0.0);
        let top = vec2<i32>(params.low_size) - 1;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let n = current_at(clamp(px + vec2<i32>(dx, dy), vec2<i32>(0), top)).rgb;
                m1 += n;
                m2 += n * n;
            }
        }
        let mean = m1 / 9.0;
        let spread = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
        let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(params.low_size);
        let eye = cameras[0].position_near.xyz;
        let ndc = helio_uv_to_ndc(uv) + cameras[0].jitter_frame.xy;
        let far_point = cameras[0].view_proj_inv * vec4<f32>(ndc, 0.0, 1.0);
        let dir = normalize(far_point.xyz - far_point.w * eye);
        let world = eye + dir * textureLoad(info, px, 0).x;
        let prev = cameras[0].prev_view_proj * vec4<f32>(world, 1.0);
        if prev.w > 0.0 {
            let prev_uv = helio_ndc_to_uv(prev.xy / prev.w);
            if all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
                let h = textureSampleLevel(history, linear_samp, prev_uv, 0.0);
                if all_finite(h) {
                    let clipped = clamp(h.rgb, mean - spread * CLIP_SPREADS, mean + spread * CLIP_SPREADS);
                    result = vec4<f32>(mix(clipped, c.rgb, params.blend), c.a);
                }
            }
        }
    }
    textureStore(out_history, px, result);
}
