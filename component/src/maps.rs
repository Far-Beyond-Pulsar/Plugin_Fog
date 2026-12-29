//! Maps of the land round the eye, for what differs from place to place in the
//! air over it ([`crate::weather`]): [`SIDE`] points along each side, which stay
//! where they are in the world while the map moves on with the eye.

use std::sync::{Arc, OnceLock};

use glam::{DQuat, DVec3, Vec4};
use helio_pass_volumetric_fog::weather::{MapPlace, Points, SIDE};
use pulsar_scenedb::World;
use pulsar_solids::round::{OnFace, RoundArea};
use pulsar_solids::{ColumnArea, PlacedSource, SolidColumns};

use crate::MediumProps;

/// Points of a map.
pub const ALL: usize = SIDE * SIDE;
/// Points that the eye goes from the middle of a map until another one is made.
const STRAYS: i64 = 8;
/// A map is no wider than so much of its planet's radius: it is flat, and the
/// planet is not.
const FLAT: f64 = 0.2;

/// The land that a fog lies on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Land {
    /// Heights are along the world's Y.
    Flat,
    /// They are over a ball of this radius (m) round `middle`.
    Ball {
        middle: DVec3,
        turned: DQuat,
        radius: f64,
    },
}

/// Which points of the land a map has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    /// Of a ball ([`pulsar_solids::round`]).
    face: u8,
    /// The first of them, in points from the world's middle or the face's.
    first: [i64; 2],
    /// Metres from one to the next, or the angle.
    cell: f64,
}

impl Land {
    pub fn under(medium: &MediumProps) -> Self {
        if medium.planet_radius <= 0.0 {
            return Self::Flat;
        }
        Self::Ball {
            middle: glam::Vec3::from_array(medium.planet_center).as_dvec3(),
            turned: DQuat::IDENTITY,
            radius: f64::from(medium.planet_radius),
        }
    }

    /// Whether it is the same land, however it is turned.
    pub fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Flat, Self::Flat) => true,
            (
                Self::Ball { middle, radius, .. },
                Self::Ball {
                    middle: other_middle,
                    radius: other_radius,
                    ..
                },
            ) => (middle, radius) == (other_middle, other_radius),
            _ => false,
        }
    }

    /// `place`, `metres` apart, from the world's middle or the face's.
    fn at(&self, place: DVec3, metres: f64) -> (u8, [f64; 2], f64) {
        match self {
            Self::Flat => (0, [place.x, place.z], metres),
            Self::Ball {
                middle,
                turned,
                radius,
            } => {
                let on = OnFace::toward(turned.inverse() * (place - *middle));
                let cell = metres.min(radius * FLAT / SIDE as f64) / radius;
                (on.face, on.angles, cell)
            }
        }
    }

    /// The points round `eye`, some `metres` apart: those of `was` while it is
    /// near their middle.
    pub fn round(&self, eye: DVec3, metres: f64, was: Option<Grid>) -> Grid {
        let (face, at, cell) = self.at(eye, metres);
        let half = SIDE as i64 / 2;
        let first = at.map(|at| (at / cell).round() as i64 - half);
        let grid = Grid { face, first, cell };
        was.filter(|was| {
            let off = [0, 1].map(|k| (was.first[k] - first[k]).abs());
            was.face == face && was.cell == cell && off.into_iter().max() <= Some(STRAYS)
        })
        .unwrap_or(grid)
    }

    /// Whether `eye` is over the map of `grid`.
    pub fn is_over(&self, grid: &Grid, eye: DVec3, metres: f64) -> bool {
        let now = self.round(eye, metres, None);
        let off = [0, 1].map(|k| (now.first[k] - grid.first[k]).abs());
        (now.face, now.cell) == (grid.face, grid.cell)
            && off.into_iter().max() <= Some(SIDE as i64 / 2)
    }

    /// Point `index` of `grid`, on the land without its hills.
    pub fn place(&self, grid: &Grid, index: usize) -> DVec3 {
        let at = grid.at([(index % SIDE) as f64, (index / SIDE) as f64]);
        match self {
            Self::Flat => DVec3::new(at[0], 0.0, at[1]),
            Self::Ball {
                middle,
                turned,
                radius,
            } => {
                let up = OnFace {
                    face: grid.face,
                    angles: at,
                }
                .up();
                *middle + *turned * up * *radius
            }
        }
    }

    /// Where the points of `grid` are, for the graphics card.
    pub fn map_place(&self, grid: &Grid) -> MapPlace {
        let half = [(SIDE / 2) as f64; 2];
        match self {
            Self::Flat => MapPlace {
                anchor: DVec3::ZERO,
                at: grid.first.map(|first| -(first as f64) - 0.5),
                ways: [DVec3::X, DVec3::Z].map(|way| way / grid.cell),
            },
            Self::Ball {
                middle,
                turned,
                radius,
            } => {
                let face = grid.face;
                let up = OnFace {
                    face,
                    angles: grid.at(half),
                }
                .up();
                let [out, a, b] = pulsar_solids::round::FACES[usize::from(face)];
                // How fast each angle grows from there.
                let grows = |side: DVec3| {
                    let (along, outward) = (side.dot(up), out.dot(up));
                    (side * outward - out * along) / (along * along + outward * outward)
                };
                MapPlace {
                    anchor: *middle + *turned * up * *radius,
                    at: half,
                    ways: [a, b].map(|side| *turned * grows(side) / (radius * grid.cell)),
                }
            }
        }
    }
}

impl Grid {
    /// So many points from the first, in metres or as angles.
    fn at(&self, points: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|k| (self.first[k] as f64 + points[k] + 0.5) * self.cell)
    }

    /// The `points` of another map in the places of this one, where that map has
    /// them. Past its edge there are those at it. None if they have no point in
    /// common.
    pub fn moved(&self, points: &Points, of: &Self) -> Option<Points> {
        if self == of {
            return Some(points.clone());
        }
        let by = [0, 1].map(|k| self.first[k] - of.first[k]);
        let last = SIDE as i64 - 1;
        if self.face != of.face || self.cell != of.cell || by.iter().any(|by| by.abs() > last) {
            return None;
        }
        let from = |index: usize| {
            let at = [index % SIDE, index / SIDE];
            let [x, y] = [0, 1].map(|k| (at[k] as i64 + by[k]).clamp(0, last) as usize);
            points[y * SIDE + x]
        };
        Some((0..ALL).map(from).collect())
    }
}

/// How high the ground is, and the low land around each place: the height that a
/// quarter of the places [`AROUND`] metres off are under.
#[derive(Clone, Debug)]
pub struct Ground {
    pub grid: Grid,
    /// Metres over [`Self::over`].
    pub points: Points,
    pub over: f64,
    /// The mean of each, and the highest.
    pub mean: [f32; 2],
    pub highest: [f32; 2],
}

/// Metres off that the low land is looked for.
const AROUND: f64 = 800.0;
/// Metres from one point of the ground's map to the next.
const GROUND_CELL: f64 = 250.0;
/// Metres of ground that each of its points is told the height of: a terrain's
/// ground of a whole cell has lost its valleys.
const GROUND_WIDTH: f64 = 16.0;
/// Seconds after which it is asked again, where a source is still loading, and
/// where people may have changed it.
const AGAIN: f64 = 4.0;

/// The map of the ground, and the next one as it is made.
#[derive(Clone, Debug, Default)]
pub struct GroundMap {
    pub ground: Option<Ground>,
    next: Option<Coming>,
    /// Seconds since the last one was there, or was given up.
    rests: Option<f64>,
}

/// A map that is made beside the frames: a terrain may first have to make what it
/// is asked for. It is given up when nobody waits for it.
#[derive(Clone, Debug)]
struct Coming {
    land: Land,
    grid: Grid,
    /// None in it while a source does not know its ground yet, and then none
    /// where there is no ground at all.
    answer: Arc<OnceLock<Option<Option<Ground>>>>,
}

impl Coming {
    fn begin(land: Land, grid: Grid, sources: Vec<PlacedSource>) -> Self {
        let answer = Arc::new(OnceLock::new());
        let waits = Arc::downgrade(&answer);
        let job = helio_tasks::JobSpec::new("Ground under the weather").owner("fog");
        helio_tasks::submit(job, move |_| {
            profiling::profile_scope!("Fog::Ground");
            let wanted = || waits.strong_count() > 0;
            let heights = heights(&land, &grid, &sources, &wanted);
            if let Some(answer) = waits.upgrade() {
                let ground = heights.map(|heights| Ground::of(&land, grid, &heights));
                // Nobody else gives it one.
                let _ = answer.set(ground);
            }
        });
        Self { land, grid, answer }
    }
}

impl GroundMap {
    /// Whether another one is on its way.
    pub fn is_coming(&self) -> bool {
        self.next.is_some()
    }

    /// Goes on with it: the ground of `sources` on `land` round `eye`.
    pub fn go_on(&mut self, land: &Land, sources: Vec<PlacedSource>, eye: DVec3, seconds: f64) {
        self.rests = self.rests.map(|rests| rests + seconds);
        if let Some(coming) = &self.next {
            let Some(answer) = coming.answer.get() else {
                let grid = coming.grid;
                if !coming.land.is_same(land) || land.round(eye, GROUND_CELL, Some(grid)) != grid {
                    self.next = None;
                }
                return;
            };
            if let Some(ground) = answer {
                self.ground.clone_from(ground);
            }
            (self.next, self.rests) = (None, Some(0.0));
        }
        let was = self.ground.as_ref().map(|ground| ground.grid);
        let wanted = land.round(eye, GROUND_CELL, was);
        // A ball's map leaves out what people change.
        let stays = was == Some(wanted) && matches!(land, Land::Ball { .. });
        let waits = self.rests.is_some_and(|rests| rests < AGAIN);
        if stays || (waits && was.is_none_or(|was| was == wanted)) {
            return;
        }
        self.next = Some(Coming::begin(*land, wanted, sources));
    }
}

/// Rows of a map that are asked for at once.
const ROWS: usize = 8;

/// How high the ground is at each point of `grid`, NaN where there is none. None
/// while a source does not know, or when it is not `wanted` any more.
fn heights(
    land: &Land,
    grid: &Grid,
    sources: &[PlacedSource],
    wanted: &dyn Fn() -> bool,
) -> Option<Vec<f64>> {
    let mut heights = Vec::with_capacity(ALL);
    let mut tops = Vec::new();
    for row in (0..SIDE).step_by(ROWS) {
        if !wanted() {
            return None;
        }
        match land {
            Land::Flat => {
                let area = ColumnArea {
                    min: grid.at([-0.5, row as f64 - 0.5]),
                    cell: grid.cell,
                    size: [SIDE as u32, ROWS as u32],
                };
                let mut columns = SolidColumns::default();
                let known = |placed: &PlacedSource| placed.source.columns(&area, &mut columns);
                if !sources.iter().all(known) {
                    return None;
                }
                columns.solid(area.len(), |solids| {
                    heights.push(solids.last().map_or(f64::NAN, |solid| solid.top));
                });
            }
            Land::Ball { radius, .. } => {
                let cell = GROUND_WIDTH.min(grid.cell * radius) / radius;
                for index in row * SIDE..(row + ROWS) * SIDE {
                    let at = grid.at([(index % SIDE) as f64, (index / SIDE) as f64]);
                    let area = RoundArea {
                        face: grid.face,
                        min: at.map(|at| at - 0.5 * cell),
                        cell,
                        size: [1; 2],
                    };
                    let mut height = f64::NAN;
                    for placed in sources {
                        if !placed.source.round_map(&area, &mut tops) {
                            return None;
                        }
                        if let Some(Some(top)) = tops.first() {
                            height = height.max(top.height - radius);
                        }
                    }
                    heights.push(height);
                }
            }
        }
    }
    Some(heights)
}

impl Ground {
    /// None where there is none at all.
    fn of(land: &Land, grid: Grid, heights: &[f64]) -> Option<Self> {
        let there = heights.iter().filter(|height| !height.is_nan());
        let (sum, count) = there.fold((0.0, 0), |(sum, count), v| (sum + v, count + 1));
        if count == 0 {
            return None;
        }
        let over = sum / f64::from(count);
        let height = |[x, y]: [i64; 2]| {
            let [x, y] = [x, y].map(|v| v.clamp(0, SIDE as i64 - 1) as usize);
            let height = heights[y * SIDE + x];
            if height.is_nan() { over } else { height }
        };
        let metres = match land {
            Land::Flat => grid.cell,
            Land::Ball { radius, .. } => grid.cell * radius,
        };
        let ring = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| {
            let (sine, cosine) = (f64::from(i) * std::f64::consts::FRAC_PI_4).sin_cos();
            [cosine, sine].map(|v| (v * AROUND / metres).round() as i64)
        });
        let at = |index: usize| [(index % SIDE) as i64, (index / SIDE) as i64];
        let low: Vec<f64> = (0..ALL)
            .map(|index| {
                let [x, y] = at(index);
                let mut around = ring.map(|[a, b]| height([x + a, y + b]));
                around.sort_by(f64::total_cmp);
                around[2]
            })
            .collect();
        // Mist has no steps.
        let smooth = |index: usize| {
            let [x, y] = at(index);
            let near = (-1..=1).flat_map(|b| (-1..=1).map(move |a| [x + a, y + b]));
            let near = near.map(|at| {
                let [x, y] = at.map(|v| v.clamp(0, SIDE as i64 - 1) as usize);
                low[y * SIDE + x]
            });
            near.sum::<f64>() / 9.0
        };
        let points: Points = (0..ALL)
            .map(|index| {
                let ground = height(at(index)) - over;
                Vec4::new(ground as f32, (smooth(index) - over) as f32, 0.0, 0.0)
            })
            .collect();
        let sum: Vec4 = points.iter().sum();
        let highest = points
            .iter()
            .fold(points[0], |most, point| most.max(*point));
        Some(Self {
            grid,
            over,
            mean: [sum.x, sum.y].map(|sum| sum / ALL as f32),
            highest: [highest.x, highest.y],
            points,
        })
    }

    /// How high the ground is at `place`, over what heights are measured from.
    /// None past the map's edge.
    pub fn at(&self, land: &Land, place: DVec3) -> Option<f64> {
        let at = land.map_place(&self.grid).of(place);
        if at.iter().any(|at| !(0.0..=(SIDE - 1) as f64).contains(at)) {
            return None;
        }
        let first = at.map(|at| (at as usize).min(SIDE - 2));
        let part = [0, 1].map(|k| at[k] - first[k] as f64);
        let height =
            |a: usize, b: usize| f64::from(self.points[(first[1] + b) * SIDE + first[0] + a].x);
        let row = |b| height(0, b) + (height(1, b) - height(0, b)) * part[0];
        Some(self.over + row(0) + (row(1) - row(0)) * part[1])
    }
}

/// What is ground of `land`, and `land` as it is turned now: the ball round the
/// same middle, if there is one.
pub fn ground_of(world: &World, land: Land) -> (Land, Vec<PlacedSource>) {
    let sources = pulsar_solids::sources(world)
        .into_iter()
        .map(|(_, placed)| placed);
    let Land::Ball { middle, radius, .. } = land else {
        return (
            land,
            sources
                .filter(|placed| placed.source.ball().is_none())
                .collect(),
        );
    };
    let mut turned = DQuat::IDENTITY;
    let round = sources.filter(|placed| {
        let frame = placed.source.frame().unwrap_or_default();
        // A planet's middle is an f32 of the fog's.
        let same = frame.position.distance(middle) < 1.0e-3 * radius;
        let is_it = same && placed.source.ball().is_some();
        if is_it {
            turned = frame.rotation;
        }
        is_it
    });
    let round = round.collect();
    (
        Land::Ball {
            middle,
            turned,
            radius,
        },
        round,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_solids::round::{Ball, Top};
    use pulsar_solids::{Placement, Region, SolidSource};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const EARTH: f64 = 6.371e6;

    fn ball(radius: f64) -> Land {
        Land::Ball {
            middle: DVec3::new(1.0e5, -radius, 3.0e4),
            turned: DQuat::from_rotation_z(0.4) * DQuat::from_rotation_y(2.0),
            radius,
        }
    }

    fn places() -> [(Land, DVec3); 3] {
        let up = DVec3::new(0.3, 0.8, -0.5).normalize();
        [
            (Land::Flat, DVec3::new(-3.0e5, 40.0, 7.0e4)),
            (
                ball(EARTH),
                DVec3::new(1.0e5, -EARTH, 3.0e4) + up * (EARTH + 900.0),
            ),
            (ball(6.0e4), DVec3::new(1.0e5, -6.0e4, 3.0e4) + up * 6.0e4),
        ]
    }

    /// The graphics card finds each point where it was asked for.
    #[test]
    fn the_maps_points_are_where_they_are_drawn() {
        for (land, eye) in places() {
            for metres in [250.0, 1000.0] {
                let grid = land.round(eye, metres, None);
                let place = land.map_place(&grid);
                let middle = place.of(eye);
                assert!(
                    middle.iter().all(|at| (at - 31.5).abs() <= 1.1),
                    "{middle:?}"
                );
                for index in [0, 63, 32 * 64 + 32, 64 * 64 - 1, 20 * 64 + 50] {
                    let at = place.of(land.place(&grid, index));
                    let off = [at[0] - (index % SIDE) as f64, at[1] - (index / SIDE) as f64];
                    // A map is flat and a ball is not. A face's angle is that of a
                    // direction in a plane, which is at least sqrt(2/3) long there,
                    // so past its slope it bends by up to 3/4 of the way squared;
                    // a tenth more for what comes after that.
                    let bend = match land {
                        Land::Flat => 0.0,
                        Land::Ball { radius, .. } => {
                            let way = land.place(&grid, index).distance(place.anchor) / radius;
                            1.1 * 0.75 * way * way / grid.cell
                        }
                    };
                    let far = off.iter().any(|off| off.abs() > bend + 1.0e-3);
                    assert!(!far, "{land:?} {index} is {off:?} off");
                }
            }
        }
    }

    /// As the eye goes on the map does not until it has to, and then every place
    /// that is in both has what it had.
    #[test]
    fn places_keep_what_they_have() {
        for (land, eye) in places() {
            let was = land.round(eye, 1000.0, None);
            let points: Points = (0..ALL).map(|i| Vec4::splat(i as f32)).collect();
            let place = land.map_place(&was);
            let step = place.ways[0].normalize() / place.ways[0].length();
            assert_eq!(land.round(eye + 6.0 * step, 1000.0, Some(was)), was);
            let there = eye + 12.0 * step;
            let is = land.round(there, 1000.0, Some(was));
            assert_ne!(is, was);
            assert!(land.is_over(&was, there, 1000.0));
            assert!(!land.is_over(&was, eye + 50.0 * step, 1000.0));
            let moved = is.moved(&points, &was).expect("they meet");
            let mut same = 0;
            for index in 0..ALL {
                let old = moved[index].x as usize;
                let off = land.place(&is, index).distance(land.place(&was, old));
                same += usize::from(off < 1.0e-3);
            }
            assert!(same >= 50 * SIDE, "{same}");
        }
    }

    /// Two valleys, one 300 m over the other, have their own low land each, and a
    /// pit in one does not change it.
    #[test]
    fn each_valley_has_its_low_land() {
        let land = Land::Flat;
        let grid = land.round(DVec3::ZERO, GROUND_CELL, None);
        let high = |place: DVec3| match place.x {
            x if (-6000.0..-3000.0).contains(&x) => 100.0,
            x if (2000.0..5000.0).contains(&x) => 400.0,
            _ => 900.0,
        };
        let mut heights: Vec<f64> = (0..ALL).map(|i| high(land.place(&grid, i))).collect();
        let map = land.map_place(&grid);
        let index = |x: f64| {
            let at = map
                .of(DVec3::new(x, 0.0, 0.0))
                .map(|at| at.round() as usize);
            at[1] * SIDE + at[0]
        };
        heights[index(3500.0)] = -200.0;
        // Nobody knows one place.
        heights[index(-4500.0)] = f64::NAN;
        let ground = Ground::of(&land, grid, &heights).unwrap();
        let low = |x: f64| ground.over + f64::from(ground.points[index(x)].y);
        assert!((low(-4000.0) - 100.0).abs() < 1.0, "{}", low(-4000.0));
        assert!((low(3700.0) - 400.0).abs() < 1.0, "{}", low(3700.0));
        // From the hill between them no mist is seen on it.
        assert!((low(-500.0) - 900.0).abs() < 1.0, "{}", low(-500.0));
        let at = |x: f64| ground.at(&land, DVec3::new(x, 0.0, 0.0));
        assert!((at(-3800.0).unwrap() - 100.0).abs() < 1.0);
        assert_eq!(at(9000.0), None);
        assert!(Ground::of(&land, grid, &[f64::NAN; ALL]).is_none());
    }

    /// A ball with a hill all the way round, that says so once it is loaded.
    struct Planet {
        asked: AtomicUsize,
        loads: usize,
    }

    impl SolidSource for Planet {
        fn columns(&self, _: &ColumnArea, _: &mut SolidColumns) -> bool {
            unreachable!("a planet's columns stand round it");
        }
        fn ball(&self) -> Option<Ball> {
            Some(Ball { radius: EARTH })
        }
        fn changes(&self, _: u64, _: &mut Vec<Region>) -> u64 {
            1
        }
        fn frame(&self) -> Option<Placement> {
            Some(Placement::default())
        }
        fn round_map(&self, area: &RoundArea, tops: &mut Vec<Option<Top>>) -> bool {
            tops.clear();
            tops.resize(
                area.len(),
                Some(Top {
                    height: EARTH + 700.0,
                    surface: "stone",
                }),
            );
            self.asked.fetch_add(1, Ordering::Relaxed) >= self.loads
        }
    }

    #[test]
    fn the_ground_is_asked_again_until_it_is_there() {
        let planet = Arc::new(Planet {
            asked: AtomicUsize::new(0),
            loads: 1,
        });
        let sources = [PlacedSource {
            id: 0,
            of: None,
            source: planet.clone(),
        }];
        let land = Land::Ball {
            middle: DVec3::ZERO,
            turned: DQuat::IDENTITY,
            radius: EARTH,
        };
        let asked = || planet.asked.load(Ordering::Relaxed);
        let mut map = GroundMap::default();
        let eye = DVec3::Y * EARTH;
        // Until there is an answer, or it is not asked.
        let mut go_on = |eye, seconds| {
            map.go_on(&land, sources.to_vec(), eye, seconds);
            while map.is_coming() {
                std::thread::yield_now();
                map.go_on(&land, sources.to_vec(), eye, 0.0);
            }
            map.ground.clone()
        };
        // It is loading, so it is not asked in every frame.
        for _ in 0..50 {
            assert!(go_on(eye, 0.02).is_none());
        }
        assert_eq!(asked(), 1);
        let ground = go_on(eye, AGAIN).expect("it is there");
        assert_eq!(ground.at(&land, eye).map(f64::round), Some(700.0));
        let all = 1 + ALL;
        assert_eq!(asked(), all);
        // The land of a planet stays as it is, and there is more of it further on.
        go_on(eye + DVec3::X * 500.0, 10.0);
        assert_eq!(asked(), all);
        go_on(eye + DVec3::X * 4000.0, 10.0);
        assert_eq!(asked(), all + ALL);
    }
}
