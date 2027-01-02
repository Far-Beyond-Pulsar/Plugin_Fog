//! What thick haze leaves of the sun for the ground: as much as a path tracer
//! of the same layer says, all of it under thin haze, more the higher a place
//! is, and by the weather where the haze is the weather's. The fog itself is lit
//! as it was. Without a GPU adapter the tests return at once.

use glam::{DVec3, Vec3, Vec4};
use helio_frame_api::lighting::sky::SKY_TABLE_BYTES;
use helio_light_api::{GpuLight, LightType};
use helio_pass_volumetric_fog::weather::{MapPlace, Points, WeatherRound, SIDE};
use helio_pass_volumetric_fog::GlobalFogRow;

#[path = "support/air.rs"]
#[allow(dead_code)] // The colour that air leaves of a sun is another test's.
mod air;
#[path = "support/column.rs"]
mod column;
use column::{drawn, gpu, Haze, Seen};

/// Metres up in which the haze gets three times as thin.
const DEEP: f32 = 50.0;
/// Dust as a dry planet has it.
const DUST: [f32; 3] = [0.95, 0.78, 0.6];
const G: f32 = 0.7;

fn to_sun(cos_zenith: f32) -> Vec3 {
    Vec3::new(-(1.0 - cos_zenith * cos_zenith).sqrt(), cos_zenith, 0.0)
}

/// Haze that takes `depth` (an optical depth) of what comes from straight above
/// to the camera, where it begins.
fn haze(depth: f32) -> GlobalFogRow {
    GlobalFogRow {
        enabled: 1,
        mode: 1,
        extinction: depth / DEEP,
        height_falloff: 1.0 / DEEP,
        albedo: DUST,
        anisotropy: G,
        ..Default::default()
    }
}

fn seen(medium: GlobalFogRow, cos_zenith: f32) -> Seen {
    let mut frame = air::frame();
    let sun = to_sun(cos_zenith);
    // `SkyFrame::sun`, and which light it is.
    frame[4..7].copy_from_slice(&sun.to_array());
    frame[465] = f32::from_bits(1);
    Seen {
        sun: GpuLight {
            light_type: LightType::Directional as u32,
            direction_outer: (-sun).extend(0.0).to_array(),
            color_intensity: [1.0, 1.0, 1.0, 1e3],
            shadow_index: u32::MAX,
            god_rays_enabled: 1,
            god_rays_density: 1.0,
            god_rays_weight: 1.0,
            god_rays_exposure: 1.0,
            god_rays_decay: 1.0,
            ..Default::default()
        },
        medium,
        sky: Some((frame, vec![0.0; SKY_TABLE_BYTES as usize / 4])),
        weather: None,
        shelter: None,
        depth: 100.0,
    }
}

type Gpu = (std::sync::Arc<wgpu::Device>, std::sync::Arc<wgpu::Queue>);

/// The share of the sun at `points`, metres from the camera.
fn shares(gpu: &Gpu, seen: Seen, others: &[GlobalFogRow], points: &[Vec3]) -> Vec<Vec3> {
    let to_sun = Vec3::from_slice(&seen.sky.as_ref().unwrap().0[4..7]);
    let haze = Haze {
        to_sun,
        points,
        others,
    };
    drawn(gpu, seen, Some(haze), false).1
}

/// The share of a sun that gets down through a layer, scattered or not.
fn traced(depth: f32, albedo: f32, g: f32, cos_zenith: f32) -> f32 {
    const PATHS: u32 = 60_000;
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut draw = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut through = 0.0;
    for _ in 0..PATHS {
        let (mut at, mut down, mut light) = (0.0_f32, cos_zenith, 1.0_f32);
        loop {
            at -= down * (1.0 - draw()).ln();
            if at >= depth {
                through += light;
                break;
            }
            light *= albedo;
            if at < 0.0 || light < 1e-3 {
                break;
            }
            let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * draw());
            let cosine = (1.0 + g * g - s * s) / (2.0 * g);
            let sines = ((1.0 - down * down) * (1.0 - cosine * cosine))
                .max(0.0)
                .sqrt();
            down = down * cosine + sines * (draw() * std::f32::consts::TAU).cos();
        }
    }
    through / PATHS as f32
}

#[test]
fn the_ground_under_thick_haze_gets_what_a_path_tracer_says() {
    let Some(gpu) = gpu() else {
        return;
    };
    for cos_zenith in [0.2, 0.5, 0.9] {
        for depth in [2.0, 4.0, 8.0] {
            let share = shares(&gpu, seen(haze(depth), cos_zenith), &[], &[Vec3::ZERO])[0];
            let expected = Vec3::from_array(DUST.map(|c| traced(depth, c, G, cos_zenith)));
            eprintln!("sun {cos_zenith}, depth {depth}: {share}, traced {expected}");
            assert!((share - expected).abs().max_element() < 0.05);
        }
    }
    // White mist, which takes nothing, leaves the ground dim and not dark.
    let mist = GlobalFogRow {
        albedo: [1.0; 3],
        ..haze(8.0)
    };
    let share = shares(&gpu, seen(mist, 0.5), &[], &[Vec3::ZERO])[0];
    let expected = traced(8.0, 1.0, G, 0.5);
    eprintln!("mist: {share}, traced {expected}");
    assert!((share - expected).abs().max_element() < 0.05);
}

#[test]
fn thin_haze_leaves_the_ground_as_it_was_and_no_step_comes_after_it() {
    let Some(gpu) = gpu() else {
        return;
    };
    // Media are thin together, not each.
    for depth in [0.05, 0.25] {
        let share = shares(&gpu, seen(haze(depth), 0.3), &[haze(0.24)], &[Vec3::ZERO])[0];
        assert_eq!(share, Vec3::ONE, "{depth}");
    }
    let mut last = Vec3::ONE;
    let mut fell = 0.0_f32;
    for i in 0..=36 {
        let depth = 0.4 + 0.05 * i as f32;
        let share = shares(&gpu, seen(haze(depth), 0.5), &[], &[Vec3::ZERO])[0];
        assert!(share.cmple(last).all(), "{depth}: {share} after {last}");
        let falls = (last - share).max_element();
        assert!((falls - fell).abs() < 0.02, "{depth}: {falls} after {fell}");
        (last, fell) = (share, falls);
    }
    assert!(last.max_element() < 0.6, "{last}");
    // Without a top there is no haze over a place, whatever its density.
    let uniform = GlobalFogRow {
        mode: 0,
        ..haze(20.0)
    };
    assert_eq!(
        shares(&gpu, seen(uniform, 0.5), &[], &[Vec3::ZERO])[0],
        Vec3::ONE
    );
}

/// What a layer leaves at a height is what one that thin leaves at its foot,
/// over a plane as over a planet, and beside a much deeper one.
#[test]
fn a_height_has_the_haze_that_is_over_it() {
    let Some(gpu) = gpu() else {
        return;
    };
    const DEPTH: f32 = 6.0;
    let heights = [-30.0, -7.0, 0.0, 4.0, 13.0, 35.0, 60.0, 90.0, 400.0];
    let points = heights.map(|h| Vec3::new(20.0, h, -10.0));
    let flat = shares(&gpu, seen(haze(DEPTH), 0.5), &[], &points);
    for (height, share) in heights.iter().zip(&flat) {
        let over = if *height < 0.0 {
            DEPTH * (1.0 - height / DEEP)
        } else {
            DEPTH * (-height / DEEP).exp()
        };
        let expected = shares(&gpu, seen(haze(over), 0.5), &[], &[Vec3::ZERO])[0];
        eprintln!("{height} m: {share}, {expected} under {over}");
        assert!((*share - expected).abs().max_element() < 0.02);
    }
    assert_eq!(*flat.last().unwrap(), Vec3::ONE);

    // A planet's ground falls away from the plane: 80 m in 32 km of the Earth.
    const RADIUS: f32 = 6.4e6;
    let planet = haze(DEPTH).around_planet([0.0, -RADIUS, 0.0], f64::from(RADIUS));
    let away = 32_000.0_f32;
    let fallen = f64::from(RADIUS) - (f64::from(RADIUS).powi(2) - f64::from(away).powi(2)).sqrt();
    let curved = points.map(|p| Vec3::new(away, p.y - fallen as f32, 0.0));
    for (flat, curved) in flat
        .iter()
        .zip(shares(&gpu, seen(planet, 0.5), &[], &curved))
    {
        assert!((*flat - curved).abs().max_element() < 0.01, "{curved}");
    }

    // Mist some metres deep under dust that goes up for kilometres.
    let dust = GlobalFogRow {
        extinction: 1.0e-3,
        height_falloff: 1.0e-3,
        ..haze(1.0)
    };
    let both = shares(&gpu, seen(dust, 1.0), &[haze(3.0)], &points);
    for (height, share) in heights.iter().zip(&both).skip(2) {
        // The froxels look 1 km toward the sun.
        let dust = (-height / 1000.0).exp() * (1.0 - (-1.0_f32).exp());
        let over = dust + 3.0 * (-height / DEEP).exp();
        let expected = shares(&gpu, seen(haze(over), 1.0), &[], &[Vec3::ZERO])[0];
        eprintln!("{height} m: {share}, {expected} under both, {over}");
        assert!((*share - expected).abs().max_element() < 0.02);
    }
}

#[test]
fn the_weather_s_dust_dims_the_ground_where_there_is_any() {
    let Some(gpu) = gpu() else {
        return;
    };
    let all = |value: Vec4| -> Points { (0..SIDE * SIDE).map(|_| value).collect() };
    let round = MapPlace {
        anchor: DVec3::ZERO,
        at: [SIDE as f64 / 2.0 - 0.5; 2],
        ways: [DVec3::X / 1000.0, DVec3::Z / 1000.0],
    };
    let under = |amount: f32| {
        let dust = GlobalFogRow {
            map: 1,
            ..haze(100.0)
        };
        let mut seen = seen(dust, 0.5);
        let amounts = all(Vec4::new(amount, 0.0, 0.0, 0.0));
        seen.weather = Some(WeatherRound {
            amounts_at: round,
            amounts: [amounts.clone(), amounts],
            later: 0.0,
            takes: Vec4::splat(1.0 / DEEP),
            ground_at: round,
            ground: all(Vec4::ZERO),
            over: 0.0,
            beyond: [0.0; 2],
            reach: 32_000.0,
        });
        shares(&gpu, seen, &[], &[Vec3::ZERO])[0]
    };
    assert_eq!(under(0.0), Vec3::ONE);
    let expected = shares(&gpu, seen(haze(4.0), 0.5), &[], &[Vec3::ZERO])[0];
    let storm = under(4.0);
    assert!(
        (storm - expected).abs().max_element() < 0.01,
        "{storm}, {expected}"
    );
}

#[test]
fn the_haze_does_not_dim_the_fog_twice() {
    let Some(gpu) = gpu() else {
        return;
    };
    let alone = drawn(&gpu, seen(haze(4.0), 0.5), None, true).0;
    let to_sun = to_sun(0.5);
    let haze_too = Haze {
        to_sun,
        points: &[Vec3::ZERO],
        others: &[],
    };
    let (columns, shares) = drawn(&gpu, seen(haze(4.0), 0.5), Some(haze_too), true);
    assert!(shares[0].max_element() < 0.5, "{shares:?}");
    assert!(alone[1].x > 0.0, "{alone:?}");
    for (alone, column) in alone.iter().zip(columns) {
        assert!(
            (*alone - column).abs().max_element() <= 1e-3 * alone.max_element(),
            "{column}, alone {alone}"
        );
    }
}
