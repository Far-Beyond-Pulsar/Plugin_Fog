//! A global fog follows the weather (`pulsar_air::weather`) round the eye: damp
//! air thickens it, and what the weather holds up in the air (dust, rain and
//! snow, mist) is up to four media of its own beside it.
//!
//! The fog turns amounts into what they do to light, by what has been measured
//! of each. The authored values stay as they are, and nothing here is saved.
//!
//! The weather differs from place to place, so each of its media is as thick at
//! each point as two maps say ([`crate::maps`],
//! `helio_pass_volumetric_fog::weather`): a storm has an edge, and mist lies in
//! one valley and not in the next. A frame computes a small part of the next
//! map, and the fog goes from one to the other.
//!
//! Seen from far above that says nothing of the rest of the planet, so it is
//! gone up there ([`FROM_ABOVE`]); the clouds show the weather then.

use std::any::Any;
use std::sync::Arc;

use engine_backend::scene::level_streaming::sources::streaming_sources;
use glam::{DVec3, Vec4};
use helio_pass_volumetric_fog::weather::{Points, SIDE, WeatherRound};
use pulsar_air::weather::Weather;
use pulsar_scene_model::attachments;
use pulsar_scene_model::{SceneWorldExt as _, Transform, Transient, Visibility};
use pulsar_scenedb::{Entity, World};
use pulsar_solids::map::{Grid, Land};
use pulsar_world_registry::SystemContext;

use crate::maps::{ALL, GroundMap, land_under, map_place};
use crate::{FogMode, GlobalFogComponent, MediumProps, OfWeather};

/// Seconds that a map of the weather takes, and in which the next one is made.
const MAP_LASTS: f64 = 1.0;
/// Places along a side that the first map has: all of them are more than one
/// frame's work. A part of the map's points are these.
const FEW: usize = 8;
const _: () = assert!((SIDE - 1).is_multiple_of(FEW - 1));
/// Metres from one point of it to the next.
const WEATHER_CELL: f64 = 1000.0;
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

/// A kg of mist in a cubic metre takes so much of the light in a metre: drops of
/// 8 µm (191 where there is 0.1 g, Kunkel 1984).
const MIST: f32 = 187.0;
/// Metres up in which it gets three times as thin.
const MIST_DEEP: f32 = 40.0;
/// Of how much the height that dust reaches is off, what each map puts right.
const FOLLOWS: f32 = 0.3;

/// What the weather holds up, and which amount of the maps it is: dust up to
/// where the clouds are, what falls, the dust that the wind lifts just now, along
/// the ground, and mist in the low land.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    Aloft,
    Falls,
    Low,
    Mist,
}

const LAYERS: [Layer; 4] = [Layer::Aloft, Layer::Falls, Layer::Low, Layer::Mist];

/// Metres up in which there is a third left of each. That of the dust aloft is
/// the weather's.
const LOW_DEEP: f32 = MIXED_TO / AT_THE_EYE;

/// A medium that is made of the weather, on its component's instance.
#[derive(Clone, Copy, Debug)]
struct WeatherMedium(Layer);

/// How much thicker haze is in air this damp than on the day it is authored for.
fn grown(damp: f32) -> f32 {
    ((1.0 - damp.clamp(0.0, DAMPEST)) / (1.0 - USUAL_DAMP)).powf(GROWS)
}

/// What `weather` holds up over one place, by [`Layer`]. Of the dust aloft that
/// is how much of the light from straight above it takes, and of the others how
/// much each takes in a metre where it is thickest.
fn amounts(weather: &Weather) -> Vec4 {
    let an_hour = |metres: f32| metres.max(0.0) * 1000.0 * 3600.0;
    let falls = RAIN.0 * an_hour(weather.rain).powf(RAIN.1) + SNOW * an_hour(weather.snow);
    // What a kg of dust over a square metre takes.
    let each_kg = weather.dims / weather.dust.max(1.0e-12);
    let mixes = MIXES * weather.wind.length().max(1.0);
    // Of all that is in the air, what is on its way up. It is no more than half.
    let low = (each_kg * weather.lifts * MIXED_TO / mixes).min(0.5 * weather.dims);
    Vec4::new(
        weather.dims - low,
        falls,
        low / LOW_DEEP,
        MIST * weather.mist,
    )
}

/// The weather's fog of `layer`, over the same planet as `of`: it takes no more
/// than `most` of the light in a metre and begins no higher than `begins`.
fn fog_of(
    layer: Layer,
    of: &GlobalFogComponent,
    (most, deep, begins): (f32, f32, f32),
) -> GlobalFogComponent {
    let dust = of.dust_color.map(|c| c.clamp(0.0, 1.0));
    GlobalFogComponent {
        enabled: true,
        of_weather: Some(OfWeather::Made(layer as u32)),
        medium: MediumProps {
            mode: FogMode::HeightBased,
            extinction: most,
            albedo: match layer {
                Layer::Aloft | Layer::Low => dust,
                Layer::Falls | Layer::Mist => [1.0; 3],
            },
            emission: [0.0; 3],
            // Grains and drops are larger than light's waves.
            anisotropy: 0.7,
            height_falloff: 1.0 / deep,
            height: begins,
            ..of.medium.clone()
        },
        ..of.clone()
    }
}

/// The weather of the land round the eye, on the instance of the fog that
/// follows it.
#[derive(Clone, Debug, Default)]
struct Around {
    /// None until it is asked for the first time.
    amounts: Option<AmountsMap>,
    ground: GroundMap,
    /// The weather at the eye.
    here: Weather,
    /// What the fog is told.
    told: Option<Arc<WeatherRound>>,
}

/// [`amounts`] of the land round the eye, at two times, and those of the next
/// time as they are made.
#[derive(Clone, Debug)]
struct AmountsMap {
    land: Land,
    grid: Grid,
    points: [Points; 2],
    /// Of all of them, the most of each.
    most: Vec4,
    /// Metres that the dust reaches up.
    reaches: f32,
    /// Whether anybody sees that they are not the same.
    changes: bool,
    /// Seconds since it goes from the first to the second.
    since: f64,
    next: Next,
    /// The weather at the eye as the second began to be made, and the next.
    asked: [Weather; 2],
}

#[derive(Clone, Debug)]
struct Next {
    grid: Grid,
    points: Vec<Vec4>,
    /// Of the dust, how much there is, and that times how high it reaches.
    dust: [f32; 2],
}

impl Next {
    fn new(grid: Grid) -> Self {
        Self {
            grid,
            points: Vec::with_capacity(ALL),
            dust: [0.0; 2],
        }
    }

    /// Asks for more of it, until it has so `many` points.
    fn fill(&mut self, world: &World, land: &Land, many: usize) {
        let begins = self.points.len();
        if begins < many.min(ALL) {
            self.ask(world, land, begins..many.min(ALL));
        }
    }

    /// Adds the weather of these points of the map.
    fn ask(&mut self, world: &World, land: &Land, points: impl Iterator<Item = usize>) {
        let places: Vec<DVec3> = points.map(|index| land.place(&self.grid, index)).collect();
        let mut answers = Vec::with_capacity(places.len());
        pulsar_air::weather::at_all(world, &places, &mut answers);
        for weather in answers {
            let weather = weather.unwrap_or_default();
            self.dust[0] += weather.dims;
            self.dust[1] += weather.dims * weather.dust_reaches.max(MIXED_TO);
            self.points.push(amounts(&weather));
        }
    }

    /// Metres that the dust in it reaches up, if it has any.
    fn reaches(&self) -> Option<f32> {
        let [all, up] = self.dust;
        (all > 1.0e-6).then(|| up / all)
    }
}

fn most(points: &[Vec4]) -> Vec4 {
    points
        .iter()
        .fold(Vec4::ZERO, |most, point| most.max(*point))
}

impl AmountsMap {
    /// The one round `eye`, from few of its places: the next has them all.
    fn begin(world: &World, land: Land, eye: DVec3, here: Weather) -> Self {
        let grid = land.round(eye, WEATHER_CELL, SIDE as u32, None);
        let mut few = Next::new(grid);
        let each = |k: usize| k * (SIDE - 1) / (FEW - 1);
        let places = (0..FEW * FEW).map(|i| each(i / FEW) * SIDE + each(i % FEW));
        few.ask(world, &land, places);
        let between = |k: usize| {
            let at = (k * (FEW - 1)) as f32 / (SIDE - 1) as f32;
            let first = (at as usize).min(FEW - 2);
            (first, at - first as f32)
        };
        let point = |index: usize| {
            let ((x, along), (y, up)) = (between(index % SIDE), between(index / SIDE));
            let row = |y: usize| few.points[y * FEW + x].lerp(few.points[y * FEW + x + 1], along);
            row(y).lerp(row(y + 1), up)
        };
        let points: Points = (0..ALL).map(point).collect();
        Self {
            land,
            grid,
            most: most(&points),
            points: [points.clone(), points],
            reaches: few.reaches().unwrap_or(MIXED_TO),
            // Until all of them are asked.
            changes: true,
            since: 0.0,
            next: Next::new(grid),
            asked: [here; 2],
        }
    }

    /// `seconds` later, seen from `eye`.
    fn go_on(&mut self, world: &World, land: Land, (eye, here): (DVec3, Weather), seconds: f64) {
        self.land = land;
        self.since += seconds;
        let share = self.since / MAP_LASTS;
        self.next.fill(world, &land, (share * ALL as f64) as usize);
        if share < 1.0 {
            return;
        }
        let grid = land.round(eye, WEATHER_CELL, SIDE as u32, Some(self.next.grid));
        let done = std::mem::replace(&mut self.next, Next::new(grid));
        if let Some(reaches) = done.reaches() {
            self.reaches += FOLLOWS * (reaches - self.reaches);
        }
        let later: Points = done.points.into();
        let earlier = done.grid.moved(&self.points[1], &self.grid);
        self.points = [earlier.unwrap_or_else(|| later.clone()), later];
        let [was, is] = &self.points;
        self.most = most(was).max(most(is));
        let seen = SHOWS * self.most;
        let pairs = was.iter().zip(is.iter());
        self.changes = pairs
            .into_iter()
            .any(|(a, b)| (*a - *b).abs().cmpgt(seen).any());
        self.asked = [self.asked[1], here];
        (self.grid, self.since) = (done.grid, 0.0);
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
                && !matches!(fog.of_weather, Some(OfWeather::Made(_)))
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

/// The medium that is `layer`, if there is one.
fn shown(world: &World, layer: Layer) -> Option<Entity> {
    world
        .query::<&WeatherMedium>()
        .find(|(_, medium)| medium.0 == layer)
        .map(|(instance, _)| instance)
}

/// Makes `layer` what `fog` is: there is one, or none.
fn show(world: &mut World, layer: Layer, fog: Option<GlobalFogComponent>) {
    match (shown(world, layer), fog) {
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
        .query::<&Around>()
        .map(|(instance, _)| instance)
        .filter(|other| follows.is_none_or(|(_, instance)| instance != *other))
        .collect();
    for other in others {
        world.remove::<Around>(other);
        grow(world, other, None);
    }
    let fog = follows.and_then(|(eye, instance)| {
        let fog = world.get::<GlobalFogComponent>(instance)?.clone();
        Some((eye, instance, fog))
    });
    let Some((eye, instance, fog)) = fog else {
        for layer in LAYERS {
            show(world, layer, None);
        }
        return;
    };
    profiling::profile_scope!("Fog::Weather");
    let was = world.get_mut::<Around>(instance);
    let mut around = was
        .map(|mut was| std::mem::take(&mut *was))
        .unwrap_or_default();
    let shown = around.go_on(world, &fog, eye, seconds);
    grow(
        world,
        instance,
        shown.map(|shown| 1.0 + (grown(around.here.damp) - 1.0) * shown.min(1.0)),
    );
    let parts = around.told.as_deref().zip(around.amounts.as_ref());
    for layer in LAYERS {
        let part = parts.and_then(|(told, map)| {
            let index = layer as usize;
            let most = told.takes[index] * map.most[index];
            let deep = match layer {
                Layer::Aloft => map.reaches,
                Layer::Falls => FALLS_FROM,
                Layer::Low => LOW_DEEP,
                Layer::Mist => MIST_DEEP,
            };
            // A change that nobody would see is not told: no point takes more.
            let bounds = (most * (1.0 + SHOWS), deep, around.begins(told.over, layer));
            // Less than any eye sees in 1000 km.
            (most > 1.0e-7).then(|| fog_of(layer, &fog, bounds))
        });
        show(world, layer, part);
    }
    world.insert(instance, around);
}

impl Around {
    /// The highest that a layer begins anywhere, over a ground that is `over`.
    fn begins(&self, over: f32, layer: Layer) -> f32 {
        let Some(ground) = &self.ground.ground else {
            return over;
        };
        // Nor does one begin higher that is not told, by less than anybody sees.
        over + match layer {
            Layer::Aloft | Layer::Falls => ground.mean[0],
            Layer::Low => ground.highest[0] + 1.0,
            Layer::Mist => ground.highest[1] + 1.0,
        }
    }

    /// Whether the fog is not yet what the weather is now.
    fn is_settling(&self) -> bool {
        let amounts = self.amounts.as_ref();
        self.ground.is_coming()
            || amounts.is_some_and(|map| map.changes || map.asked[0] != self.here)
    }

    /// `seconds` later, for `fog` seen from `eye`. Answers how much of the
    /// weather is in the fog there. None without weather, or where it says
    /// nothing of what is seen.
    fn go_on(
        &mut self,
        world: &World,
        fog: &GlobalFogComponent,
        eye: DVec3,
        seconds: f64,
    ) -> Option<f32> {
        let haze = fog.weather_haze.max(0.0);
        let (height, _) = height_in(fog, eye);
        let here = pulsar_air::weather::at(world, eye).filter(|_| haze > 0.0);
        let far = height - f64::from(fog.medium.height) > 2.0 * FROM_ABOVE[1];
        let Some(here) = here.filter(|_| !far) else {
            *self = Self::default();
            return None;
        };
        self.here = here;
        let (land, sources) = land_under(&fog.medium).ground(world);
        self.ground.go_on(&land, sources, eye, seconds);
        // Where nobody knows the ground, the fog's own is.
        let own = f64::from(fog.medium.height);
        let ground = self.ground.ground.as_ref();
        let under = ground
            .and_then(|ground| ground.at(&land, eye))
            .unwrap_or(own);
        let seen = seen_from(height - under) * haze;
        if seen <= 0.0 {
            (self.amounts, self.told) = (None, None);
            return None;
        }
        let map = self
            .amounts
            .take()
            .filter(|map| land.is_same(&map.land) && land.is_over(&map.grid, eye, WEATHER_CELL));
        let map = match map {
            Some(mut map) => {
                map.go_on(world, land, (eye, here), seconds);
                map
            }
            None => AmountsMap::begin(world, land, eye, here),
        };
        let nowhere = || Points::from(vec![Vec4::ZERO; ALL]);
        let amounts_at = map_place(&land, &map.grid);
        let told = WeatherRound {
            amounts_at,
            amounts: map.points.clone(),
            later: (map.since / MAP_LASTS) as f32,
            takes: seen * Vec4::new(1.0 / map.reaches, 1.0, 1.0, 1.0),
            ground_at: ground.map_or(amounts_at, |ground| map_place(&land, &ground.grid)),
            ground: ground.map_or_else(nowhere, |ground| ground.points.clone()),
            over: ground.map_or(own, |ground| ground.over) as f32,
            beyond: ground.map_or([0.0; 2], |ground| ground.mean),
            reach: (0.5 * SIDE as f64 / amounts_at.ways[0].length()) as f32,
        };
        self.amounts = Some(map);
        self.told = Some(Arc::new(told));
        Some(seen)
    }
}

/// Whether the fog is still on its way to what the weather is: a host that
/// draws only what changes goes on until it is not.
pub fn is_settling(world: &World) -> bool {
    let mut all = world.query::<&Around>();
    all.any(|(_, around)| around.is_settling())
}

/// The weather round the eye, for the passes that show it.
pub fn publish_weather(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<Arc<dyn Any + Send + Sync>> {
    let mut all = world.query::<&Around>();
    let told = all.find_map(|(_, around)| around.told.clone())?;
    Some(told as _)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Metres one sees in them at the ground: to where 2% of the light is left.
    fn sees(weather: &Weather) -> f32 {
        let aloft = 1.0 / weather.dust_reaches.max(MIXED_TO);
        3.912 / amounts(weather).dot(Vec4::new(aloft, 1.0, 1.0, 1.0))
    }

    #[test]
    fn clear_air_is_no_medium() {
        let clear = Weather::default();
        assert_eq!(amounts(&clear), Vec4::ZERO);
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
        let dawn = Weather {
            mist: 1.0e-4,
            ..Weather::default()
        };
        assert!((150.0..300.0).contains(&sees(&dawn)), "{}", sees(&dawn));
    }

    /// All the dust there is over a place is in its two media, however much of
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
            let there = amounts(&storm);
            let all = there.x + there.z * LOW_DEEP;
            assert!((all - 2.0).abs() < 1.0e-3, "{all} with {lifts}");
            assert!(there.x >= there.z * LOW_DEEP);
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
