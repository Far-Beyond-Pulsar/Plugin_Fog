//! The shaders' math on the CPU. Each function is the same arithmetic as its
//! WGSL twin in `shaders/` (the tests check the properties the picture rests on:
//! the phase function integrates to one, the equiangular estimate is unbiased,
//! the soft cap bounds the sum, the noise tiles), so a change to one without
//! the other shows in a test before it shows on a GPU.

use glam::{Vec2, Vec3};

use crate::{shape, RayFogVolumeRow};

/// A volume's steps (`volume_steps`): the view's volume steps times its quality
/// bias (0 is 1, clamped to half and twice), at most [`crate::MAX_STEPS`].
pub fn volume_steps(steps: u32, bias: f32) -> u32 {
    let scale = if bias > 0.0 {
        bias.clamp(0.5, 2.0)
    } else {
        1.0
    };
    ((steps as f32 * scale + 0.5) as u32).clamp(1, crate::MAX_STEPS)
}

/// Henyey-Greenstein phase function (`helio_hg_phase`): `cos_theta` is the
/// cosine between the ray and the direction toward the light.
pub fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_theta;
    (1.0 - g2) / (4.0 * std::f32::consts::PI * denom.max(1e-4).powf(1.5))
}

/// The soft knee: `cap * (1 - exp(-s / cap))`, so the scattered light stays
/// below `cap` however dense the medium.
pub fn soft_cap(s: Vec3, cap: Vec3) -> Vec3 {
    let c = cap.max(Vec3::splat(1e-6));
    c * (Vec3::ONE - (-s.max(Vec3::ZERO) / c).exp())
}

/// A volume's local coordinates of `p`: its shape is the `[-1, 1]` box or the unit ball.
pub fn volume_local(v: &RayFogVolumeRow, p: Vec3) -> Vec3 {
    Vec3::new(
        Vec3::from_slice(&v.inv[0]).dot(p) + v.inv[0][3],
        Vec3::from_slice(&v.inv[1]).dot(p) + v.inv[1][3],
        Vec3::from_slice(&v.inv[2]).dot(p) + v.inv[2][3],
    )
}

/// 0 outside to 1 inside, fading over the edge falloff (a fraction of the half extent).
pub fn volume_shape(v: &RayFogVolumeRow, u: Vec3) -> f32 {
    let d = if v.shape == shape::BOX {
        u.abs().max_element()
    } else {
        u.length()
    };
    if d >= 1.0 {
        return 0.0;
    }
    let edge = v.tint[3];
    if edge <= 0.0 {
        return 1.0;
    }
    let x = ((1.0 - d) / edge).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The ray's interval inside a volume's shape clipped to `[t_min, t_max]`;
/// `None` when it misses.
pub fn volume_interval(
    v: &RayFogVolumeRow,
    o: Vec3,
    d: Vec3,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32)> {
    let a = Vec3::new(
        Vec3::from_slice(&v.inv[0]).dot(d),
        Vec3::from_slice(&v.inv[1]).dot(d),
        Vec3::from_slice(&v.inv[2]).dot(d),
    );
    let b = volume_local(v, o);
    let (mut lo, mut hi) = (t_min, t_max);
    if v.shape == shape::BOX {
        for i in 0..3 {
            if a[i].abs() < 1e-9 {
                if b[i].abs() >= 1.0 {
                    return None;
                }
            } else {
                let t1 = (-1.0 - b[i]) / a[i];
                let t2 = (1.0 - b[i]) / a[i];
                lo = lo.max(t1.min(t2));
                hi = hi.min(t1.max(t2));
            }
        }
    } else {
        let (qa, qb, qc) = (a.dot(a), a.dot(b), b.dot(b) - 1.0);
        let disc = qb * qb - qa * qc;
        if disc < 0.0 || qa < 1e-18 {
            return None;
        }
        let s = disc.sqrt();
        lo = lo.max((-qb - s) / qa);
        hi = hi.min((-qb + s) / qa);
    }
    (lo < hi).then_some((lo, hi))
}

/// One equiangular sample of the segment `[t0, t1]` around a light whose
/// closest approach to the ray is `h` at `tc`: the distance `t` for `u` in
/// `[0, 1)` and the sample's weight (the integrand's `dt`), already divided by
/// the sample count `n`.
pub fn equiangular(t0: f32, t1: f32, tc: f32, h: f32, u: f32, n: u32) -> (f32, f32) {
    let a = ((t0 - tc) / h).atan();
    let b = ((t1 - tc) / h).atan();
    let t = (tc + h * (a + (b - a) * u).tan()).clamp(t0, t1);
    let dx = t - tc;
    (t, (b - a) * (h * h + dx * dx) / (h * n as f32))
}

/// The part of `[t0, t1]` of the ray that a point or spot light reaches
/// (`lit_interval`): inside its range and, when `outer_cos` is positive (a spot),
/// the cone about unit `axis`. `None` when it reaches none of it.
#[expect(clippy::too_many_arguments)]
pub fn lit_interval(
    position: Vec3,
    range: f32,
    axis: Vec3,
    outer_cos: Option<f32>,
    o: Vec3,
    d: Vec3,
    t0: f32,
    t1: f32,
) -> Option<(f32, f32)> {
    let m = o - position;
    let md = m.dot(d);
    let disc = md * md - (m.dot(m) - range * range);
    if disc <= 0.0 {
        return None;
    }
    let mut lo = t0.max(-md - disc.sqrt());
    let mut hi = t1.min(-md + disc.sqrt());
    if let Some(c) = outer_cos.filter(|c| *c > 0.0) {
        let (da, ma) = (d.dot(axis), m.dot(axis));
        let qa = da * da - c * c;
        let qb = da * ma - c * c * md;
        let qc = ma * ma - c * c * m.dot(m);
        let q = qb * qb - qa * qc;
        if qa.abs() < 1e-7 {
            if qb.abs() < 1e-9 {
                return None;
            }
            let t = -qc / (2.0 * qb);
            if qb > 0.0 {
                lo = lo.max(t);
            } else {
                hi = hi.min(t);
            }
            if ma + 0.5 * (lo + hi) * da < 0.0 {
                return None;
            }
        } else {
            if qa < 0.0 && q <= 0.0 {
                return None;
            }
            let root = q.max(0.0).sqrt();
            let (r0, r1) = ((-qb - root) / qa, (-qb + root) / qa);
            let (near, far) = (r0.min(r1), r0.max(r1));
            if qa < 0.0 {
                lo = lo.max(near);
                hi = hi.min(far);
                if ma + 0.5 * (near + far) * da < 0.0 {
                    return None;
                }
            } else if da > 0.0 {
                lo = lo.max(far);
            } else {
                hi = hi.min(near);
            }
        }
    }
    (lo < hi).then_some((lo, hi))
}

/// What a white surface takes from a local light of `intensity` (candela) at
/// `position` as the knee's reference for the lit part `span` of a ray
/// (`local_reference`): intensity over the mean squared distance.
pub fn local_reference(intensity: f32, position: Vec3, o: Vec3, d: Vec3, span: (f32, f32)) -> f32 {
    let to_light = position - o;
    let tc = to_light.dot(d);
    let off = to_light - d * tc;
    let (a, b) = (span.0 - tc, span.1 - tc);
    let mean_d2 = off.dot(off) + (a * a + a * b + b * b) / 3.0;
    intensity / mean_d2.max(0.05 * 0.05)
}

/// How far the wisps have travelled, in wisps (`wisp_offset`): the pattern at
/// `m / scale - offset`, so it moves the way drift and wind blow. `blown` is
/// how far the wind has taken the air, m along the volume's axes.
pub fn wisp_offset(row: &RayFogVolumeRow, blown: Vec3, time: f32) -> Vec3 {
    let drift = Vec3::from_slice(&row.drift) * row.wisp[1] * time;
    (drift + blown * row.drift[3]) / row.wisp[0].max(0.01)
}

// ── The wisps' noise ─────────────────────────────────────────────────────────

/// Delegates to the frame's canonical hash (`helio_frame_api::sampling::hash`).
pub fn pcg(v: u32) -> u32 {
    helio_frame_api::sampling::hash(v)
}

fn lattice(c: [i32; 3], period: i32, seed: u32) -> f32 {
    let w = c.map(|x| x.rem_euclid(period) as u32);
    pcg(w[0].wrapping_add(pcg(w[1].wrapping_add(pcg(w[2].wrapping_add(seed)))))) as f32
        * (1.0 / 4_294_967_295.0)
}

fn value_noise(p: Vec3, period: i32, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - Vec3::splat(15.0)) + Vec3::splat(10.0));
    let c = [i.x as i32, i.y as i32, i.z as i32];
    let at = |dx: i32, dy: i32, dz: i32| lattice([c[0] + dx, c[1] + dy, c[2] + dz], period, seed);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = mix(at(0, 0, 0), at(1, 0, 0), u.x);
    let x10 = mix(at(0, 1, 0), at(1, 1, 0), u.x);
    let x01 = mix(at(0, 0, 1), at(1, 0, 1), u.x);
    let x11 = mix(at(0, 1, 1), at(1, 1, 1), u.x);
    mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z)
}

fn fbm(unit: Vec3, seed: u32) -> f32 {
    0.55 * value_noise(unit * 4.0, 4, seed)
        + 0.30 * value_noise(unit * 8.0, 8, seed + 101)
        + 0.15 * value_noise(unit * 16.0, 16, seed + 202)
}

/// The tiling noise's two channels at texel `texel` of its 64-texel tile
/// (`ray_fog_noise.wgsl`), wrapping like the repeating sampler.
pub fn tile_noise(texel: [i32; 3]) -> Vec2 {
    let unit = Vec3::new(
        texel[0].rem_euclid(64) as f32,
        texel[1].rem_euclid(64) as f32,
        texel[2].rem_euclid(64) as f32,
    ) / 64.0;
    Vec2::new(fbm(unit, 11), fbm(unit, 977))
}

/// A wisp's shaping of noise `n` (0..1): contrast about the middle, then the smoothstep
/// (`wisp_density` in the march).
pub fn wisp_shape(n: f32, contrast: f32) -> f32 {
    let k = ((n - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
    k * k * (3.0 - 2.0 * k)
}

/// The march's grid size for a frame of `size` at `divisor`.
pub fn grid_size(size: [u32; 2], divisor: u32) -> [u32; 2] {
    size.map(|s| s.div_ceil(divisor.max(1)).max(1))
}
