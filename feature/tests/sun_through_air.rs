//! The fog's sun crosses the frame's atmosphere: a column of grey fog under a
//! white sun takes the colour the air leaves of it, as the ground does; without
//! an atmosphere it keeps the sun's own. And from a distance the medium names
//! (`GlobalFogRow::sky_lit_from`) the sky alone lights it.
//! Without a GPU adapter the tests return at once.

use std::sync::Arc;

use glam::Vec3;
use helio_frame_api::lighting::sky::SKY_TABLE_BYTES;
use helio_light_api::{GpuLight, LightType};
use helio_pass_volumetric_fog::GlobalFogRow;

#[path = "support/air.rs"]
mod air;
#[path = "support/column.rs"]
mod column;
use column::{gpu, Seen};

/// The sun's height: its cosine from straight up.
const COS_ZENITH: f32 = 0.5857;

/// The fog's extinction (1/m) and how far it is marched (m).
const EXTINCTION: f32 = 0.05;
const DEPTH: f32 = 40.0;

/// The light a column of grey fog under `sun` sends the camera, on the ground
/// of the Earth's air or without any.
fn column(gpu: &(Arc<wgpu::Device>, Arc<wgpu::Queue>), sun: GpuLight, atmosphere: bool) -> Vec3 {
    let sky = atmosphere.then(|| (air::frame(), vec![0.0; SKY_TABLE_BYTES as usize / 4]));
    column_of(gpu, sun, grey(), sky)
}

/// Fog that scatters all it stops.
fn grey() -> GlobalFogRow {
    GlobalFogRow {
        enabled: 1,
        extinction: EXTINCTION,
        albedo: [1.0; 3],
        ..Default::default()
    }
}

/// The light a column of `medium` under `sun` and `sky` (the frame's words and
/// its table's), if any, sends the camera.
fn column_of(
    gpu: &(Arc<wgpu::Device>, Arc<wgpu::Queue>),
    sun: GpuLight,
    medium: GlobalFogRow,
    sky: Option<(Vec<f32>, Vec<f32>)>,
) -> Vec3 {
    let seen = Seen {
        sun,
        medium,
        sky,
        weather: None,
        shelter: None,
        depth: DEPTH,
    };
    column::columns(gpu, seen)[1].truncate()
}

/// A white sun at [`COS_ZENITH`], whose shafts the fog shows; bright, as the
/// froxels are half floats.
fn sun() -> GpuLight {
    let across = (1.0 - COS_ZENITH * COS_ZENITH).sqrt();
    GpuLight {
        light_type: LightType::Directional as u32,
        direction_outer: [across, -COS_ZENITH, 0.0, 0.0],
        color_intensity: [1.0, 1.0, 1.0, 1e3],
        shadow_index: u32::MAX,
        god_rays_enabled: 1,
        god_rays_density: 1.0,
        god_rays_weight: 1.0,
        god_rays_exposure: 1.0,
        god_rays_decay: 1.0,
        ..Default::default()
    }
}

#[test]
fn fog_takes_the_colour_the_air_leaves_of_the_sun() {
    let Some(gpu) = gpu() else {
        return;
    };

    let bare = column(&gpu, sun(), false);
    assert!(bare.min_element() > 0.0, "{bare}");
    assert!(
        (bare / bare.x - Vec3::ONE).abs().max_element() < 2e-3,
        "without an atmosphere the fog keeps the sun's own white: {bare}"
    );

    let left = Vec3::from_array(air::transmittance(f64::from(COS_ZENITH)));
    assert!(
        left.x / left.z > 1.3,
        "the sun this tests is a warm one: {left}"
    );
    let share = column(&gpu, sun(), true) / bare;
    assert!(
        (share / left - Vec3::ONE).abs().max_element() < 0.01,
        "the fog took {share} of the sun, the air leaves {left}"
    );
}

/// The sky's coefficients in every entry of the test's table (irradiance / pi,
/// `sky_table_eval`'s basis): even light, more from the sun's side.
const EVEN: f32 = 800.0;
const SUNWARD: f32 = 200.0;
const SIDES: f32 = 60.0;

/// The air's frame with one directional light ahead of the camera (-Z), and a
/// table of [`EVEN`], [`SUNWARD`] and [`SIDES`].
fn lit_sky() -> (Vec<f32>, Vec<f32>) {
    let mut frame = air::frame();
    // `SkyFrame::directional_lights`, then their count.
    let across = (1.0 - COS_ZENITH * COS_ZENITH).sqrt();
    frame[80..84].copy_from_slice(&[0.0, COS_ZENITH, -across, 0.0]);
    frame[84..87].copy_from_slice(&[1.0; 3]);
    frame[464] = f32::from_bits(1);
    let mut entry = [0.0; 24];
    for (coefficient, value) in [(0, EVEN), (2, SUNWARD), (5, SIDES)] {
        entry[coefficient * 4..coefficient * 4 + 3].fill(value);
    }
    let table = entry.repeat(SKY_TABLE_BYTES as usize / 4 / entry.len());
    (frame, table)
}

#[test]
fn beyond_its_distance_the_sky_alone_lights_the_fog() {
    let Some(gpu) = gpu() else {
        return;
    };
    let fog = |sky_lit_from, anisotropy| GlobalFogRow {
        sky_lit_from,
        anisotropy,
        ..grey()
    };
    let dark_sky = || Some((air::frame(), vec![0.0; SKY_TABLE_BYTES as usize / 4]));

    // Off, the sky's own light is no light of the fog's.
    let sunlit = column(&gpu, sun(), true);
    assert_eq!(
        column_of(&gpu, sun(), fog(0.0, 0.0), Some(lit_sky())),
        sunlit
    );
    // Without an atmosphere there is no sky to light it.
    assert_eq!(
        column_of(&gpu, sun(), fog(1e-3, 0.0), None),
        column(&gpu, sun(), false)
    );
    // No sun past the distance, all of it before.
    assert_eq!(
        column_of(&gpu, sun(), fog(1e-3, 0.0), dark_sky()),
        Vec3::ZERO
    );
    let half = column_of(&gpu, sun(), fog(0.5 * DEPTH, 0.0), dark_sky()) / sunlit;
    let near = (1.0 - (-0.5 * EXTINCTION * DEPTH).exp()) / (1.0 - (-EXTINCTION * DEPTH).exp());
    assert!(
        (half / near - Vec3::ONE).abs().max_element() < 0.02,
        "the nearer half gives {half} of it, its share is {near}"
    );
    assert_eq!(
        column_of(&gpu, sun(), fog(10.0 * DEPTH, 0.0), dark_sky()),
        sunlit
    );

    // The sky's radiance ahead under the phase, over what the column scatters.
    let scattered = 1.0 - (-EXTINCTION * DEPTH).exp();
    for g in [0.0, 0.5] {
        let sky = 0.282095 * EVEN + 1.5 * g * 0.488603 * SUNWARD + 4.0 * g * g * (0.546274 * SIDES);
        let got = column_of(&gpu, sun(), fog(1e-3, g), Some(lit_sky()));
        assert!(
            (got / (sky * scattered) - Vec3::ONE).abs().max_element() < 0.02,
            "phase {g}: {got}, the sky gives {}",
            sky * scattered
        );
    }
}
