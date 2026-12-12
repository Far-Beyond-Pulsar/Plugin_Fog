//!use helio_prelude

// ── Ray fog: the wisps' tiling noise ─────────────────────────────────────────
//
// A 64^3 volume of tileable value noise, made once when the pass is built: two
// channels of three octaves (4, 8 and 16 lattice cells a tile), so it repeats
// seamlessly under a repeating sampler. Deterministic (an integer hash), so no
// asset ships. `helio_pass_ray_fog::reference::tile_noise` is the same function.

@group(0) @binding(0) var out_noise: texture_storage_3d<rgba8unorm, write>;

const TILE: u32 = 64u;

fn lattice(cell: vec3<i32>, period: i32, seed: u32) -> f32 {
    let w = vec3<u32>(((cell % vec3<i32>(period)) + vec3<i32>(period)) % vec3<i32>(period));
    let h = helio_pcg(w.x + helio_pcg(w.y + helio_pcg(w.z + seed)));
    return f32(h) * (1.0 / 4294967295.0);
}

fn value_noise(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let c = vec3<i32>(i);
    let x00 = mix(lattice(c, period, seed), lattice(c + vec3<i32>(1, 0, 0), period, seed), u.x);
    let x10 = mix(lattice(c + vec3<i32>(0, 1, 0), period, seed), lattice(c + vec3<i32>(1, 1, 0), period, seed), u.x);
    let x01 = mix(lattice(c + vec3<i32>(0, 0, 1), period, seed), lattice(c + vec3<i32>(1, 0, 1), period, seed), u.x);
    let x11 = mix(lattice(c + vec3<i32>(0, 1, 1), period, seed), lattice(c + vec3<i32>(1, 1, 1), period, seed), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn fbm(unit: vec3<f32>, seed: u32) -> f32 {
    return 0.55 * value_noise(unit * 4.0, 4, seed)
        + 0.30 * value_noise(unit * 8.0, 8, seed + 101u)
        + 0.15 * value_noise(unit * 16.0, 16, seed + 202u);
}

@compute @workgroup_size(4, 4, 4)
fn cs_noise(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid >= vec3<u32>(TILE)) { return; }
    let unit = vec3<f32>(gid) / f32(TILE);
    textureStore(out_noise, vec3<i32>(gid), vec4<f32>(fbm(unit, 11u), fbm(unit, 977u), 0.0, 1.0));
}
