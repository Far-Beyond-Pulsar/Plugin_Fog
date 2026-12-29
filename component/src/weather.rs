//! A global fog follows the weather (`pulsar_air::weather`) where the game is
//! seen from: damp air thickens it, and what the weather holds up in the air
//! there (dust, rain, snow) is two media of its own beside it.
//!
//! The fog turns amounts into what they do to light, by what has been measured
//! of each. The authored values stay as they are, and nothing here is saved.
//!
//! One place's weather is that of the air all round. Seen from far above it says
//! nothing of the rest of the planet, so it is gone up there ([`FROM_ABOVE`]);
//! the clouds show the weather then.

use engine_backend::scene::level_streaming::sources::streaming_sources;
use glam::DVec3;
use pulsar_air::weather::Weather;
use pulsar_scene_model::attachments;
use pulsar_scene_model::{SceneWorldExt as _, Transform, Transient, Visibility};
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SystemContext;

use crate::{FogMode, GlobalFogComponent, MediumProps, OfWeather};

/// Seconds between two looks at the weather.
const ASKED_EVERY: f64 = 0.5;
/// Metres over the ground up to which it is the weather of what is seen, and
/// from which it is not at all.
const FROM_ABOVE: [f64; 2] = [6.0e3, 25.0e3];
/// As much of a change shows.
const SHOWS: f32 = 0.01;

/// The dampness of the day that a haze is authored for.
const USUAL_DAMP: f32 = 0.7;
/// No air is damper without a cloud in it.
const DAMPEST: f32 = 0.98;
/// Haze takes water from the air and grows: with `1 - damp` to the power of
/// this it scatters more (0.39 to 0.44 a year round over Oklahoma, Jefferson
/// 2017).
const GROWS: f32 = -0.42;

/// Rain of 1 mm an hour takes so much of the light in a metre, and more rain
/// more, to this power: one sees 11.6 km (Atlas 1953).
const RAIN: (f32, f32) = (0.25e-3, 0.63);
/// Snow, as 1 mm of water an hour: 11 dB in a km (Warner and Gunn 1969).
const SNOW: f32 = 2.5e-3;
/// Metres up in which rain and snow get three times as thin: they come from
/// low clouds.
const FALLS_FROM: f32 = 2000.0;

/// Dust that is being lifted is thickest at the ground: there is as much of it
/// as the wind takes up in the time it needs to mix it. The part of the wind's
/// speed that mixes (von Karman's 0.4 by a roughness of 1 cm: 0.058).
const MIXES: f32 = 0.4 * 0.058;
/// Up to here, m, and so many times as thick at the eye as in the mean of that:
/// it gets thinner with the logarithm of the height.
const MIXED_TO: f32 = 1000.0;
const AT_THE_EYE: f32 = 6.2;

/// Dust and what falls, up to where the clouds are, and the dust that the wind
/// lifts just now, along the ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    Aloft,
    Low,
}

/// A medium that is made of the weather, on its component's instance.
#[derive(Clone, Copy, Debug)]
struct WeatherMedium(Layer);

/// Since the weather was asked for, on the instance of the fog that follows it.
#[derive(Clone, Copy, Debug)]
struct Asked(f64);

/// How much thicker haze is in air this damp than on the day it is authored for.
fn grown(damp: f32) -> f32 {
    ((1.0 - damp.clamp(0.0, DAMPEST)) / (1.0 - USUAL_DAMP)).powf(GROWS)
}

/// A part of a medium: how much of the light it takes in a metre at the ground,
/// in how many metres up a third of that is left, and the share that it scatters.
#[derive(Clone, Copy, Debug)]
struct Part {
    takes: f32,
    height: f32,
    albedo: [f32; 3],
}

/// One medium that does to light what `parts` do at the ground, and all the way
/// up. None if that is nothing.
fn mixed(parts: &[Part]) -> Option<Part> {
    let takes: f32 = parts.iter().map(|part| part.takes).sum();
    let mean = |of: &dyn Fn(&Part) -> f32| {
        parts.iter().map(|part| part.takes * of(part)).sum::<f32>() / takes
    };
    // Less than any eye sees in 1000 km.
    (takes > 1.0e-7).then(|| Part {
        takes,
        height: mean(&|part| part.height),
        albedo: [0, 1, 2].map(|c| mean(&|part| part.albedo[c])),
    })
}

/// The media that `weather` is, seen through at the ground, with dust of
/// `dust_color`.
fn media(weather: &Weather, dust_color: [f32; 3]) -> [(Layer, Option<Part>); 2] {
    let an_hour = |metres: f32| metres.max(0.0) * 1000.0 * 3600.0;
    let falls = Part {
        takes: RAIN.0 * an_hour(weather.rain).powf(RAIN.1) + SNOW * an_hour(weather.snow),
        height: FALLS_FROM,
        albedo: [1.0; 3],
    };
    let albedo = dust_color.map(|c| c.clamp(0.0, 1.0));
    // What a kg of it over a square metre takes.
    let each_kg = weather.dims / weather.dust.max(1.0e-12);
    let mixes = MIXES * weather.wind.length().max(1.0);
    // Of all that is in the air, what is on its way up. It is no more than half.
    let low = (each_kg * weather.lifts * MIXED_TO / mixes).min(0.5 * weather.dims);
    let low_part = Part {
        takes: low * AT_THE_EYE / MIXED_TO,
        height: MIXED_TO / AT_THE_EYE,
        albedo,
    };
    let reaches = weather.dust_reaches.max(MIXED_TO);
    let dust = Part {
        takes: (weather.dims - low) / reaches,
        height: reaches,
        albedo,
    };
    [
        (Layer::Aloft, mixed(&[dust, falls])),
        (Layer::Low, mixed(&[low_part])),
    ]
}

/// The fog of `part` over the same planet as `of`, from `ground` up.
fn fog_of(part: &Part, of: &GlobalFogComponent, ground: f32) -> GlobalFogComponent {
    GlobalFogComponent {
        enabled: true,
        of_weather: Some(OfWeather::Made),
        medium: MediumProps {
            mode: FogMode::HeightBased,
            extinction: part.takes,
            albedo: part.albedo,
            emission: [0.0; 3],
            // Grains and drops are larger than light's waves.
            anisotropy: 0.7,
            height_falloff: 1.0 / part.height,
            height: ground,
            ..of.medium.clone()
        },
        ..of.clone()
    }
}

/// How high `place` is over the ground that `fog` lies on, as it measures
/// heights, and which way is up.
fn height_in(fog: &GlobalFogComponent, place: DVec3) -> (f64, DVec3) {
    let medium = &fog.medium;
    if medium.planet_radius > 0.0 {
        let from = place - glam::Vec3::from_array(medium.planet_center).as_dvec3();
        let height = from.length() - f64::from(medium.planet_radius);
        return (height, from.normalize_or(DVec3::Y));
    }
    (place.y, DVec3::Y)
}

/// Metres from `place` down to what is solid there. None where nothing is, or
/// where it is not known yet.
fn down_to_ground(world: &World, place: DVec3, up: DVec3) -> Option<f64> {
    let line = pulsar_solids::Ray {
        from: place,
        way: -up,
        reach: FROM_ABOVE[1],
    };
    let sources = pulsar_solids::sources(world);
    let met = sources.iter().filter_map(|(_, placed)| {
        let frame = placed.source.frame();
        let line = frame.map_or(line, |frame| line.seen_from(&frame));
        Some(placed.source.raycast(&line)?.distance)
    });
    met.min_by(f64::total_cmp)
}

/// How much of the weather at this height over the ground is that of what one
/// sees from there.
fn seen_from(height: f64) -> f32 {
    let [all, none] = FROM_ABOVE;
    (1.0 - (height - all) / (none - all)).clamp(0.0, 1.0) as f32
}

/// The fog that follows the weather seen from `eye`: of several, the one whose
/// ground is the nearest.
fn follower(world: &World, eye: DVec3) -> Option<Entity> {
    let follows = world
        .query::<&GlobalFogComponent>()
        .filter(|(instance, fog)| {
            fog.enabled
                && fog.follows_weather
                && fog.of_weather != Some(OfWeather::Made)
                && attachments::is_enabled(world, *instance)
        });
    let away =
        |(instance, fog): (Entity, &GlobalFogComponent)| (height_in(fog, eye).0.abs(), instance);
    let nearest = follows
        .map(away)
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.0.cmp(&b.1.0)));
    nearest.map(|(_, instance)| instance)
}

/// Whether nobody would see that `now` is not `was`.
fn is_same(was: &GlobalFogComponent, now: &GlobalFogComponent) -> bool {
    let near = |a: f32, b: f32, by: f32| (a - b).abs() <= by;
    let (a, b) = (&was.medium, &now.medium);
    let ratio = |a: f32, b: f32| near(a, b, SHOWS * a.abs().max(b.abs()));
    ratio(a.extinction, b.extinction)
        && ratio(a.height_falloff, b.height_falloff)
        && near(a.height, b.height, SHOWS / b.height_falloff)
        && (0..3).all(|c| near(a.albedo[c], b.albedo[c], SHOWS))
        && was.sky_lit_from == now.sky_lit_from
        && (a.planet_center, a.planet_radius) == (b.planet_center, b.planet_radius)
}

/// Makes `layer` what `fog` is: there is one, or none.
fn show(world: &mut World, layer: Layer, fog: Option<GlobalFogComponent>) {
    let instance = world
        .query::<&WeatherMedium>()
        .find(|(_, medium)| medium.0 == layer)
        .map(|(instance, _)| instance);
    match (instance, fog) {
        (Some(instance), Some(fog)) => {
            let was = world.get::<GlobalFogComponent>(instance);
            if was.is_some_and(|was| !is_same(was, &fog))
                && let Some(mut shown) = world.get_mut::<GlobalFogComponent>(instance)
            {
                *shown = fog;
            }
        }
        (Some(instance), None) => {
            if let Some(object) = attachments::owner_of(world, instance) {
                world.despawn_tree(object);
            }
        }
        (None, Some(fog)) => {
            // No id or name, so nothing lists or saves it.
            let bundle = (Transform::default(), Visibility::default(), Transient);
            let object = world.spawn_bundle(bundle);
            match pulsar_world_registry::attach_value(world, object, fog) {
                Ok(instance) => {
                    world.insert(instance, WeatherMedium(layer));
                }
                Err(error) => {
                    world.despawn_tree(object);
                    tracing::warn!("the weather is not in the fog: {error:?}");
                }
            }
        }
        (None, None) => {}
    }
}

/// Makes the haze of `instance` as much thicker as `by` says.
fn grow(world: &mut World, instance: Entity, by: Option<f32>) {
    let was = world
        .get::<GlobalFogComponent>(instance)
        .and_then(|fog| match fog.of_weather {
            Some(OfWeather::Grown(by)) => Some(by),
            _ => None,
        });
    let same = match (was, by) {
        (Some(was), Some(by)) => (was - by).abs() < SHOWS * by,
        (was, by) => was == by,
    };
    if !same && let Some(mut fog) = world.get_mut::<GlobalFogComponent>(instance) {
        fog.of_weather = by.map(OfWeather::Grown);
    }
}

/// Follows the weather, in the editor too: there it stands still, and is the one
/// that a game begins with.
pub fn follow_weather(ctx: &mut SystemContext<'_>) {
    let seconds = f64::from(ctx.delta_seconds);
    let world = &mut *ctx.world;
    let eye = streaming_sources(world)
        .first()
        .map(|eye| DVec3::from_array(eye.position));
    let follows = eye.and_then(|eye| Some((eye, follower(world, eye)?)));
    let others: Vec<Entity> = world
        .query::<&Asked>()
        .map(|(instance, _)| instance)
        .filter(|other| follows.is_none_or(|(_, instance)| instance != *other))
        .collect();
    for other in others {
        world.remove::<Asked>(other);
        grow(world, other, None);
    }
    let Some((eye, instance)) = follows else {
        for layer in [Layer::Aloft, Layer::Low] {
            show(world, layer, None);
        }
        return;
    };
    let since = world.get::<Asked>(instance).map(|asked| asked.0 + seconds);
    if let Some(since) = since.filter(|since| *since < ASKED_EVERY) {
        world.insert(instance, Asked(since));
        return;
    }
    profiling::profile_scope!("Fog::Weather");
    world.insert(instance, Asked(0.0));
    let Some(fog) = world.get::<GlobalFogComponent>(instance).cloned() else {
        return;
    };
    let (height, up) = height_in(&fog, eye);
    let weather = pulsar_air::weather::at(world, eye);
    let ground = weather.and_then(|_| down_to_ground(world, eye, up));
    // Where nobody knows the ground, the fog's own is.
    let ground = ground.map_or(f64::from(fog.medium.height), |down| height - down);
    let seen = seen_from(height - ground) * fog.weather_haze.max(0.0);
    let weather = weather.filter(|_| seen > 0.0);
    grow(
        world,
        instance,
        weather.map(|weather| 1.0 + (grown(weather.damp) - 1.0) * seen.min(1.0)),
    );
    let none = [(Layer::Aloft, None), (Layer::Low, None)];
    for (layer, part) in weather.map_or(none, |weather| media(&weather, fog.dust_color)) {
        let part = part.map(|part| Part {
            takes: part.takes * seen,
            ..part
        });
        show(
            world,
            layer,
            part.map(|part| fog_of(&part, &fog, ground as f32)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DUST: [f32; 3] = [0.9, 0.7, 0.5];

    /// Metres one sees in them at the ground: to where 2% of the light is left.
    fn sees(weather: &Weather) -> f32 {
        let takes = media(weather, DUST).map(|(_, part)| part.map_or(0.0, |part| part.takes));
        3.912 / takes.iter().sum::<f32>()
    }

    #[test]
    fn clear_air_is_no_medium() {
        let clear = Weather::default();
        assert!(media(&clear, DUST).iter().all(|(_, part)| part.is_none()));
    }

    /// What the weather services see: 1 to 2 km in 1 mm of snow an hour (as
    /// water), some km in a downpour, and under 1 km in a dust storm.
    #[test]
    fn one_sees_as_far_as_one_does() {
        let an_hour = 0.001 / 3600.0;
        let snows = Weather {
            snow: an_hour,
            ..Weather::default()
        };
        assert!((1000.0..2000.0).contains(&sees(&snows)), "{}", sees(&snows));
        let rains = Weather {
            rain: 25.0 * an_hour,
            ..Weather::default()
        };
        assert!((1500.0..3000.0).contains(&sees(&rains)), "{}", sees(&rains));
        // The middle of a storm on a dry planet, as the weather has it.
        let storm = Weather {
            dust: 0.028,
            dims: 7.0,
            dust_reaches: 2200.0,
            lifts: 6.0e-7,
            wind: glam::Vec3::X * 20.0,
            ..Weather::default()
        };
        assert!((500.0..1000.0).contains(&sees(&storm)), "{}", sees(&storm));
    }

    /// All the dust there is over a place is in the two media, however much of
    /// it the wind lifts just now.
    #[test]
    fn no_dust_is_there_twice() {
        for lifts in [0.0, 1.0e-8, 1.0e-6, 1.0e-3] {
            let storm = Weather {
                dust: 0.008,
                dims: 2.0,
                dust_reaches: 2000.0,
                lifts,
                wind: glam::Vec3::X * 15.0,
                ..Weather::default()
            };
            let parts = media(&storm, DUST).map(|(_, part)| part);
            let all: f32 = parts.iter().flatten().map(|p| p.takes * p.height).sum();
            assert!((all - 2.0).abs() < 1.0e-3, "{all} with {lifts}");
            for part in parts.iter().flatten() {
                assert_eq!(part.albedo.map(|c| (c * 10.0).round() / 10.0), DUST);
            }
        }
    }

    #[test]
    fn damp_air_is_hazier() {
        assert!((grown(USUAL_DAMP) - 1.0).abs() < 1.0e-6);
        assert!(grown(0.2) < 0.8);
        assert!((1.3..2.0).contains(&grown(0.9)), "{}", grown(0.9));
        assert_eq!(grown(1.0), grown(DAMPEST));
        assert!(grown(1.0) < 4.0);
    }

    #[test]
    fn heights_are_over_the_fogs_ground() {
        let mut fog = GlobalFogComponent::default();
        let place = DVec3::new(0.0, 250.0, 1.0e4);
        assert_eq!(height_in(&fog, place), (250.0, DVec3::Y));
        fog.medium.planet_center = [0.0, -1.0e6, 0.0];
        fog.medium.planet_radius = 1.0e6;
        let (height, up) = height_in(&fog, DVec3::X * 1.0e6 - DVec3::Y * 1.0e6);
        assert!(height.abs() < 0.1 && up.distance(DVec3::X) < 1.0e-9);
        assert_eq!([0.0, 1.0e5].map(seen_from), [1.0, 0.0]);
    }
}
