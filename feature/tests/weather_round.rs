//! The weather's media are drawn where its maps have them: a storm at one side of
//! the view leaves the other clear, a map may go on past what the fog is set to
//! march, and mist lies on the low land of each place.
//! Without a GPU adapter the tests return at once.

use glam::{DVec3, Vec3, Vec4};
use helio_light_api::GpuLight;
use helio_pass_volumetric_fog::weather::{MapPlace, Points, WeatherRound, SIDE};
use helio_pass_volumetric_fog::GlobalFogRow;

#[path = "support/column.rs"]
mod column;
use column::{columns, gpu, Seen};

/// What the weather's medium takes of the light in a metre, at most.
const TAKES: f32 = 0.004;
/// How far the maps say, m, and the fog without them.
const REACH: f32 = 400.0;
const DEPTH: f32 = 100.0;

/// The points of a map round the frame's origin, `metres` apart: `right` where X
/// is over 0, else `left`.
fn halves(left: Vec4, right: Vec4) -> Points {
    let at = |i: usize| if i % SIDE < SIDE / 2 { left } else { right };
    (0..SIDE * SIDE).map(at).collect()
}

fn round(metres: f64) -> MapPlace {
    MapPlace {
        anchor: DVec3::ZERO,
        at: [SIDE as f64 / 2.0 - 0.5; 2],
        ways: [DVec3::X / metres, DVec3::Z / metres],
    }
}

fn weather(amounts: [Points; 2], later: f32, ground: Points) -> WeatherRound {
    WeatherRound {
        amounts_at: round(20.0),
        amounts,
        later,
        takes: Vec4::splat(TAKES),
        ground_at: round(20.0),
        ground,
        over: 0.0,
        beyond: [0.0; 2],
        reach: REACH,
    }
}

/// The share of what is behind that is seen through at the left edge, in the
/// middle and at the right, of the amount `map`.
fn through(map: u32, falloff: f32, weather: Option<WeatherRound>) -> Option<[f32; 3]> {
    let seen = Seen {
        sun: GpuLight::default(),
        medium: GlobalFogRow {
            enabled: 1,
            mode: 1,
            extinction: TAKES,
            height_falloff: falloff,
            height: 1.0e6,
            albedo: [1.0; 3],
            map,
            ..Default::default()
        },
        sky: None,
        weather,
        depth: DEPTH,
    };
    Some(columns(&gpu()?, seen).map(|column| column.w))
}

/// Metres of the column at the view's edge out to `REACH`.
fn edge() -> f32 {
    let half = (0.5f32).tan();
    REACH * Vec3::new(half * 16.0 / 9.0, 0.0, 1.0).length()
}

#[test]
fn a_storm_is_at_its_own_side() {
    let none = halves(Vec4::ZERO, Vec4::ZERO);
    let storm = halves(Vec4::ZERO, Vec4::X);
    let flat = || halves(Vec4::ZERO, Vec4::ZERO);
    let Some(now) = through(
        1,
        0.0,
        Some(weather([storm.clone(), none.clone()], 0.0, flat())),
    ) else {
        return;
    };
    let depth = now.map(|left| -left.ln() / TAKES);
    // Between the two points by the eye it is half as much at the eye and gone
    // 10 m to the left, which that column is after 14 m.
    let near = 0.25 * 14.0;
    assert!((depth[0] - near).abs() < 1.0, "{depth:?} m of storm");
    // As much less the other way.
    let all = edge() - near;
    assert!((depth[2] / all - 1.0).abs() < 0.02, "{depth:?} m of {all}");
    // Half way to a time without it there is half as much.
    let half = through(1, 0.0, Some(weather([storm, none], 0.5, flat()))).unwrap();
    assert!((half[2].ln() / now[2].ln() - 0.5).abs() < 0.02, "{half:?}");
    // And none at all where nobody says what the weather is.
    let nobody = through(1, 0.0, None).unwrap();
    assert!(nobody.iter().all(|left| *left == 1.0), "{nobody:?}");
}

#[test]
fn mist_lies_on_the_low_land_of_its_place() {
    let all = || halves(Vec4::ONE, Vec4::ONE);
    // The low land is far over the eye at the left and far under it at the right.
    let ground = halves(
        Vec4::new(0.0, 100.0, 0.0, 0.0),
        Vec4::new(0.0, -100.0, 0.0, 0.0),
    );
    let Some(seen) = through(4, 0.1, Some(weather([all(), all()], 0.0, ground))) else {
        return;
    };
    assert!(seen[0] < 0.3 && seen[2] > 0.95, "{seen:?}");
}
