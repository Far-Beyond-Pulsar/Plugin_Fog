//! What is finer in a medium given at points than its points
//! (`medium_wisps`, `live_march.wgsl`): a pattern of [`PERIOD`] metres that
//! goes on into itself on every side, the same in every level. It is made once,
//! as a job, when there is first a medium with wisps ([`make`]).
//!
//! Its mean is nothing, in every level of detail: how much there is of a medium
//! stays what whoever simulates it says, and far away it is even again.

use std::sync::{Once, OnceLock};

use glam::Vec3;
use helio_fog_api::{LiveMedium, MediumPoint};

/// Metres after which it begins anew (`WISP_PERIOD`, live_march.wgsl).
const PERIOD: f32 = 6.4;
/// Points that far (`WISP_POINTS`).
const SIDE: usize = 64;
/// How large its wisps are, in points from one bump to the next, and how much
/// there is of them.
const SIZES: [(usize, f32); 3] = [(8, 1.0), (4, 0.6), (2, 0.36)];
/// How much more there is of the medium where there is much than where there is
/// little of it: the power of e that a bump is.
const TORN: f32 = 0.9;

/// To look aside in the first three, and how much more there is than in the
/// mean, from -1.
type Wisp = [f32; 4];

/// The same for every renderer.
static LEVELS: OnceLock<Vec<Vec<MediumPoint>>> = OnceLock::new();

/// Makes the pattern now, or waits for who does: for a picture that must have
/// it in its first frame.
pub fn make() {
    LEVELS.get_or_init(|| levels_of(pattern()));
}

/// Whether a renderer has the pattern.
#[derive(Default)]
pub(crate) struct Wisps {
    is_sent: bool,
}

impl Wisps {
    /// Its texture, the first time it is asked for after it is made.
    pub fn ready(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<wgpu::TextureView> {
        if self.is_sent {
            return None;
        }
        let Some(levels) = LEVELS.get() else {
            static ASKED: Once = Once::new();
            let job = || helio_tasks::JobSpec::new("Make the wisps of smoke").owner("fog");
            ASKED.call_once(|| helio_tasks::submit(job(), |_| make()));
            return None;
        };
        self.is_sent = true;
        let bytes: Vec<u8> = levels
            .iter()
            .flat_map(|level| bytemuck::cast_slice(level))
            .copied()
            .collect();
        let side = SIDE as u32;
        let texture = wgpu::util::DeviceExt::create_texture_with_data(
            device,
            queue,
            &wgpu::TextureDescriptor {
                label: Some("Fog Wisps"),
                size: wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: side,
                },
                mip_level_count: levels.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &bytes,
        );
        Some(texture.create_view(&Default::default()))
    }
}

/// Where a medium's grid begins in the pattern, in blocks, and how many metres
/// long a block is. A place in the pattern is the same some whole periods on:
/// the numbers stay small.
pub(crate) fn place(medium: &LiveMedium) -> [f32; 4] {
    let length = medium
        .edges
        .iter()
        .map(|edge| Vec3::from(*edge).length())
        .sum::<f32>()
        / 3.0;
    let [x, y, z] = medium
        .offset
        .map(|blocks| (blocks as f32 * length).rem_euclid(PERIOD) / length);
    [x, y, z, length]
}

/// The 64 points along each axis, x fastest.
fn pattern() -> Vec<Wisp> {
    let mut wisps = vec![[0.0f32; 4]; SIDE.pow(3)];
    for (index, (apart, much)) in SIZES.into_iter().enumerate() {
        for (sum, own) in wisps.iter_mut().zip(bumps(apart, index as u64)) {
            for (sum, own) in sum.iter_mut().zip(own) {
                *sum += own * much;
            }
        }
    }
    let count = wisps.len() as f32;
    for part in 0..4 {
        let mean = wisps.iter().map(|wisp| wisp[part]).sum::<f32>() / count;
        let square = wisps
            .iter()
            .map(|wisp| (wisp[part] - mean).powi(2))
            .sum::<f32>()
            / count;
        for wisp in &mut wisps {
            wisp[part] = (wisp[part] - mean) / square.sqrt();
        }
    }
    let much = |wisp: &Wisp| (TORN * wisp[3]).exp();
    let mean = wisps.iter().map(much).sum::<f32>() / count;
    for wisp in &mut wisps {
        wisp[3] = much(wisp) / mean - 1.0;
    }
    wisps
}

/// Numbers from -1 to 1 at every `apart`th point, and smooth between them
/// (cubic B-splines, an axis at a time).
fn bumps(apart: usize, seed: u64) -> Vec<Wisp> {
    let coarse = SIDE / apart;
    let mut values: Vec<Wisp> = (0..coarse.pow(3))
        .map(|index| [0, 1, 2, 3].map(|part| random(seed << 32 | (index as u64) << 2 | part)))
        .collect();
    let mut size = [coarse; 3];
    for axis in 0..3 {
        let step: usize = size[..axis].iter().product();
        let mut finer = size;
        finer[axis] = SIDE;
        let mut next = Vec::with_capacity(finer.iter().product());
        for index in 0..finer.iter().product::<usize>() {
            let at = index / step % SIDE;
            let (before, after) = (index % step, index / (step * SIDE));
            let shares = spline((at % apart) as f32 / apart as f32);
            let mut sum = [0.0; 4];
            for (k, share) in shares.into_iter().enumerate() {
                let along = (at / apart + coarse + k - 1) % coarse;
                let value = values[before + step * (along + coarse * after)];
                for (sum, value) in sum.iter_mut().zip(value) {
                    *sum += share * value;
                }
            }
            next.push(sum);
        }
        (values, size) = (next, finer);
    }
    values
}

fn spline(t: f32) -> [f32; 4] {
    let u = 1.0 - t;
    [
        u * u * u,
        3.0 * t * t * t - 6.0 * t * t + 4.0,
        3.0 * u * u * u - 6.0 * u * u + 4.0,
        t * t * t,
    ]
    .map(|share| share / 6.0)
}

/// SplitMix64, as a number from -1 to 1.
fn random(seed: u64) -> f32 {
    let mut z = seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z >> 40) as f32 / (1u32 << 23) as f32 - 1.0
}

/// It and what is left of it seen from farther away.
fn levels_of(pattern: Vec<Wisp>) -> Vec<Vec<MediumPoint>> {
    let mut levels = Vec::new();
    let (mut level, mut side) = (pattern, SIDE);
    loop {
        let point = |[x, y, z, much]: &Wisp| MediumPoint::new([*x, *y, *z], *much);
        levels.push(level.iter().map(point).collect());
        if side == 1 {
            return levels;
        }
        let half = side / 2;
        let mean = |index: usize| {
            let [x, y, z] =
                [index % half, index / half % half, index / half / half].map(|along| 2 * along);
            let mut sum = [0.0; 4];
            for corner in 0..8 {
                let at = [x + (corner & 1), y + (corner >> 1 & 1), z + (corner >> 2)];
                let wisp = level[at[0] + side * (at[1] + side * at[2])];
                for (sum, own) in sum.iter_mut().zip(wisp) {
                    *sum += own / 8.0;
                }
            }
            sum
        };
        level = (0..half.pow(3)).map(mean).collect();
        side = half;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn wisps_take_nothing_from_a_medium_and_go_on_into_themselves() {
        let pattern = pattern();
        assert!(pattern.iter().all(|wisp| wisp[3] >= -1.0));
        let beside = |index: usize, step: usize| {
            let along = index / step % SIDE;
            index - step * along + step * ((along + 1) % SIDE)
        };
        for step in [1, SIDE, SIDE * SIDE] {
            let mut jumps = [0.0f32; SIDE];
            for index in 0..pattern.len() {
                jumps[index / step % SIDE] +=
                    (pattern[beside(index, step)][3] - pattern[index][3]).abs();
            }
            let within = jumps[..SIDE - 1].iter().copied().fold(0.0, f32::max);
            assert!(jumps[SIDE - 1] <= within, "a jump at the edge: {jumps:?}");
        }
        let levels = levels_of(pattern);
        assert_eq!(levels.len(), 7);
        let shader = include_str!("../shaders/live_march.wgsl");
        let (_, squares) = shader.split_once("= array<f32, 7>(").expect("the squares");
        let squares: Vec<f32> = squares[..squares.find(')').expect("their end")]
            .split(", ")
            .map(|square| square.parse().expect("a number"))
            .collect();
        for (index, level) in levels.iter().enumerate() {
            let much = level.iter().map(|wisp| (1.0 + wisp.0[3].to_f32()).powi(2));
            let square = much.sum::<f32>() / level.len() as f32;
            assert!(
                (square - squares[index]).abs() < 0.01,
                "level {index}: {square}"
            );
            for part in 0..4 {
                let sum: f32 = level.iter().map(|wisp| wisp.0[part].to_f32()).sum();
                assert!((sum / level.len() as f32).abs() < 1.0e-3);
            }
        }
    }

    /// A cube's wisps begin where those of the cube before it end.
    #[test]
    fn wisps_go_on_from_one_cube_to_the_next() {
        let cube = |offset: [i32; 3]| {
            place(&LiveMedium {
                edges: [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
                side: 8,
                offset,
                blocks: Arc::new([]),
            })
        };
        let (first, next) = (cube([-8, 0, 1_000_000]), cube([0, 0, 1_000_000]));
        let apart = (next[0] - first[0] - 8.0) * 8.0 / PERIOD;
        assert!(
            (apart - apart.round()).abs() < 1.0e-4,
            "{first:?}, {next:?}"
        );
        assert!(next[..3].iter().all(|at| (0.0..=PERIOD / 8.0).contains(at)));
    }
}
