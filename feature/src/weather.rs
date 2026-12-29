//! What the weather holds up in the air round the eye, by place, on the GPU: a
//! global medium whose row names an amount ([`GlobalFogRow::map`](crate::GlobalFogRow))
//! is as thick at each point as two maps say (`shaders/fog_weather.wgsl`).
//!
//! One map has the amounts, tens of kilometres wide, at two times that the fog
//! goes between. The other has the ground, some kilometres wide and finer: how
//! high it is, and how high the low land around is. Both are squares of
//! [`SIDE`] points along the ground, and are sent when one is new. One
//! [`WeatherMaps`] serves the graph (`BuildEnv::shared`).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bytemuck::Zeroable;
use glam::{DVec3, Vec4};
use half::f16;

/// The weather in the air round the eye, published by the host.
pub const WEATHER_ROUND: helio_core::PayloadContract<WeatherRound> =
    helio_core::PayloadContract::new("helio.fog.weather_round");

/// Points along each side of a map.
pub const SIDE: usize = 64;
/// The amount that comes down from the sky, which nothing has under a roof
/// (`WEATHER_FALLS` in `shaders/fog_weather.wgsl`).
const FALLS: usize = 1;
/// Slices of the texture: the amounts at two times, and the ground.
const SLICES: usize = 3;

/// Where the points of a map are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapPlace {
    /// A place in the world, and where in the map it is, in points from the
    /// middle of the first.
    pub anchor: DVec3,
    pub at: [f64; 2],
    /// How many points further one is for each metre of the world.
    pub ways: [DVec3; 2],
}

impl MapPlace {
    /// Where `place` is, in points.
    pub fn of(&self, place: DVec3) -> [f64; 2] {
        [0, 1].map(|k| self.at[k] + self.ways[k].dot(place - self.anchor))
    }

    /// From the frame's space to the map's texture.
    fn rows(&self, origin: DVec3) -> [[f32; 4]; 2] {
        let begins = self.of(origin);
        [0, 1].map(|k| {
            let way = self.ways[k] / SIDE as f64;
            let begin = (begins[k] + 0.5) / SIDE as f64;
            way.as_vec3().extend(begin as f32).to_array()
        })
    }
}

/// A map: [`SIDE`] x [`SIDE`] points, those of a row along the first way.
pub type Points = Arc<[Vec4]>;

/// What the maps say. A row's [`map`](crate::GlobalFogRow::map) is 1 more than
/// the amount that it has.
#[derive(Clone, Debug, PartialEq)]
pub struct WeatherRound {
    pub amounts_at: MapPlace,
    /// At two times, and how far now is from the first to the second.
    pub amounts: [Points; 2],
    pub later: f32,
    /// What one of each amount takes of the light in a metre.
    pub takes: Vec4,
    pub ground_at: MapPlace,
    /// Metres over [`Self::over`], as the fog measures heights: the ground, and
    /// the low land around, which are where the third amount and the fourth
    /// begin.
    pub ground: Points,
    pub over: f32,
    /// The same two where the map ends.
    pub beyond: [f32; 2],
    /// How far from the eye the amounts are known, m.
    pub reach: f32,
}

impl WeatherRound {
    /// What of the light each amount takes in a metre at `place`, where it is
    /// thickest: what the shaders read there.
    pub fn takes_at(&self, place: DVec3) -> Vec4 {
        let [x, y] = self.amounts_at.of(place).map(|at| {
            let at = at.clamp(0.0, (SIDE - 1) as f64);
            let first = (at as usize).min(SIDE - 2);
            (first, (at - first as f64) as f32)
        });
        let between = |points: &Points| {
            let row = |b: usize| {
                let first = points[(y.0 + b) * SIDE + x.0];
                first.lerp(points[(y.0 + b) * SIDE + x.0 + 1], x.1)
            };
            row(0).lerp(row(1), y.1)
        };
        let [earlier, later] = &self.amounts;
        self.takes * between(earlier).lerp(between(later), self.later)
    }

    /// Whether anything falls at `place`.
    pub fn falls_at(&self, place: DVec3) -> bool {
        self.takes_at(place)[FALLS] > 0.0
    }
}

/// `WeatherFrame` (fog_weather.wgsl).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuFrame {
    amounts: [[f32; 4]; 2],
    ground: [[f32; 4]; 2],
    takes: [f32; 4],
    over: f32,
    beyond: [f32; 2],
    later: f32,
    reach: f32,
    _pad: [f32; 3],
}

/// What the shaders bind (`weather_frame`, `weather_points`).
#[derive(Clone)]
pub(crate) struct WeatherViews {
    pub frame: wgpu::Buffer,
    pub points: wgpu::TextureView,
}

struct State {
    points: wgpu::Texture,
    views: WeatherViews,
    /// What is in each slice.
    held: [Option<Points>; SLICES],
    is_told: bool,
    /// The frame it was last made ready for.
    frame: Option<u64>,
}

/// The graph's maps. A clone is the same ones.
#[derive(Clone, Default)]
pub struct WeatherMaps(Arc<Mutex<Option<State>>>);

impl State {
    fn new(device: &wgpu::Device) -> Self {
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fog Weather Frame"),
            size: size_of::<GpuFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let side = SIDE as u32;
        let (points, view) = crate::grids::texture(
            device,
            "Fog Weather Points",
            [side, side, SLICES as u32],
            wgpu::TextureFormat::Rgba16Float,
        );
        Self {
            points,
            views: WeatherViews {
                frame,
                points: view,
            },
            held: [None, None, None],
            is_told: false,
            frame: None,
        }
    }

    fn prepare(&mut self, queue: &wgpu::Queue, origin: DVec3, weather: Option<&WeatherRound>) {
        let weather = weather.filter(|weather| {
            let maps = weather.amounts.iter().chain([&weather.ground]);
            maps.into_iter().all(|points| points.len() == SIDE * SIDE)
        });
        let Some(weather) = weather else {
            // All zero, there is none.
            if std::mem::take(&mut self.is_told) {
                queue.write_buffer(
                    &self.views.frame,
                    0,
                    bytemuck::bytes_of(&GpuFrame::zeroed()),
                );
            }
            return;
        };
        self.is_told = true;
        let [earlier, later] = &weather.amounts;
        for (slice, points) in [earlier, later, &weather.ground].into_iter().enumerate() {
            let held = &mut self.held[slice];
            if held.as_ref().is_some_and(|held| Arc::ptr_eq(held, points)) {
                continue;
            }
            let texels: Vec<[f16; 4]> = points
                .iter()
                .map(|point| point.to_array().map(f16::from_f32))
                .collect();
            let side = SIDE as u32;
            crate::grids::write(
                queue,
                &self.points,
                [0, 0, slice as u32],
                [side, side, 1],
                bytemuck::cast_slice(&texels),
            );
            *held = Some(points.clone());
        }
        let frame = GpuFrame {
            amounts: weather.amounts_at.rows(origin),
            ground: weather.ground_at.rows(origin),
            takes: weather.takes.to_array(),
            over: weather.over,
            beyond: weather.beyond,
            later: weather.later.clamp(0.0, 1.0),
            reach: weather.reach,
            _pad: [0.0; 3],
        };
        queue.write_buffer(&self.views.frame, 0, bytemuck::bytes_of(&frame));
    }
}

impl WeatherMaps {
    fn state(&self) -> MutexGuard<'_, Option<State>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sends what of `weather` is not there yet, once a frame whoever asks.
    pub(crate) fn prepare(
        &self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        (frame, origin): (u64, DVec3),
        weather: Option<&WeatherRound>,
    ) {
        let mut state = self.state();
        let state = state.get_or_insert_with(|| State::new(device));
        if state.frame.replace(frame) != Some(frame) {
            state.prepare(queue, origin, weather);
        }
    }

    pub(crate) fn views(&self, device: &wgpu::Device) -> WeatherViews {
        let mut state = self.state();
        state
            .get_or_insert_with(|| State::new(device))
            .views
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texture's coordinates of a point's middle are that of its texel's,
    /// wherever the frame begins.
    #[test]
    fn a_point_is_where_its_texel_is() {
        let place = MapPlace {
            anchor: DVec3::new(6.0e6, 0.0, 100.0),
            at: [31.5, 10.0],
            ways: [DVec3::Z / 500.0, DVec3::Y / 500.0],
        };
        let origin = DVec3::new(6.0e6 + 40.0, 700.0, -900.0);
        let there = place.anchor + DVec3::new(0.0, 1000.0, -750.0);
        assert_eq!(place.of(there), [30.0, 12.0]);
        let points = |sign: f32| -> Points {
            let at = |i: usize| Vec4::new((i % SIDE) as f32, (i / SIDE) as f32, sign, 0.0);
            (0..SIDE * SIDE).map(at).collect()
        };
        let weather = WeatherRound {
            amounts_at: place,
            amounts: [points(1.0), points(-1.0)],
            later: 0.75,
            takes: Vec4::new(1.0, 1.0, 2.0, 1.0),
            ground_at: place,
            ground: points(0.0),
            over: 0.0,
            beyond: [0.0; 2],
            reach: 1.0,
        };
        let between = there + DVec3::Z * 125.0 - DVec3::Y * 250.0;
        assert_eq!(weather.takes_at(between), Vec4::new(30.25, 11.5, -1.0, 0.0));
        let rows = place.rows(origin);
        for (row, at) in rows.into_iter().zip([30.5, 12.5]) {
            let told = Vec4::from(row).dot((there - origin).as_vec3().extend(1.0));
            assert!((told - at / SIDE as f32).abs() < 1.0e-6, "{told} {at}");
        }
    }
}
