//! Maps of the land round the eye, for what differs from place to place in the
//! air over it ([`crate::weather`]): [`SIDE`] points along each side
//! ([`pulsar_solids::map`]).

use std::sync::{Arc, OnceLock, Weak};

use glam::{DQuat, DVec3, Vec4};
use helio_pass_volumetric_fog::weather::{MapPlace, Points, SIDE};
use pulsar_solids::map::{Grid, Land};
use pulsar_solids::{PlacedSource, SolidColumns};

use crate::MediumProps;

/// Points of a map.
pub const ALL: usize = SIDE * SIDE;

/// The land that the fog of `medium` lies on.
pub fn land_under(medium: &MediumProps) -> Land {
    if medium.planet_radius <= 0.0 {
        return Land::Flat;
    }
    Land::Ball {
        middle: glam::Vec3::from_array(medium.planet_center).as_dvec3(),
        turned: DQuat::IDENTITY,
        radius: f64::from(medium.planet_radius),
    }
}

/// Where the points of `grid` are, as the fog's pass takes it.
pub fn map_place(land: &Land, grid: &Grid) -> MapPlace {
    let place = land.map_place(grid);
    MapPlace {
        anchor: place.anchor,
        at: place.at,
        ways: place.ways,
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
    /// The grid whose job ended without an answer: not asked for again.
    lost: Option<Grid>,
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
    /// Gone when the job has ended.
    job: Weak<()>,
}

impl Coming {
    fn begin(land: Land, grid: Grid, sources: Vec<PlacedSource>) -> Self {
        let answer = Arc::new(OnceLock::new());
        let waits = Arc::downgrade(&answer);
        let alive = Arc::new(());
        let running = Arc::downgrade(&alive);
        let job = helio_tasks::JobSpec::new("Ground under the weather").owner("fog");
        helio_tasks::submit(job, move |_| {
            let _alive = alive;
            profiling::profile_scope!("Fog::Ground");
            let wanted = || waits.strong_count() > 0;
            let heights = heights(&land, &grid, &sources, &wanted);
            if let Some(answer) = waits.upgrade() {
                let ground = heights.map(|heights| Ground::of(&land, grid, &heights));
                // Nobody else gives it one.
                let _ = answer.set(ground);
            }
        });
        Self {
            land,
            grid,
            answer,
            job: running,
        }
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
            // Asked first: a job that ends in between has set its answer by then.
            let has_ended = coming.job.strong_count() == 0;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            let answer = coming.answer.get();
            if answer.is_none() && has_ended {
                tracing::warn!("fog: the ground under the weather was not made");
                self.lost = Some(coming.grid);
                (self.next, self.rests) = (None, Some(0.0));
                return;
            }
            let Some(answer) = answer else {
                let grid = coming.grid;
                if !coming.land.is_same(land)
                    || land.round(eye, GROUND_CELL, SIDE as u32, Some(grid)) != grid
                {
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
        let wanted = land.round(eye, GROUND_CELL, SIDE as u32, was);
        // A ball's map leaves out what people change.
        let stays = was == Some(wanted) && matches!(land, Land::Ball { .. });
        let waits = self.rests.is_some_and(|rests| rests < AGAIN);
        if stays || self.lost == Some(wanted) || (waits && was.is_none_or(|was| was == wanted)) {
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
                let area = grid.columns([0..SIDE, row..row + ROWS]);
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
                let cell = GROUND_WIDTH.min(land.metres(grid)) / radius;
                for index in row * SIDE..(row + ROWS) * SIDE {
                    let area = grid.round_column(index, cell);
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
        let metres = land.metres(&grid);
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

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_solids::round::{Ball, RoundArea, Top};
    use pulsar_solids::{ColumnArea, Placement, Region, SolidSource};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const EARTH: f64 = 6.371e6;

    #[test]
    fn a_map_whose_job_died_is_not_waited_for_nor_asked_again() {
        let eye = DVec3::ZERO;
        let grid = Land::Flat.round(eye, GROUND_CELL, SIDE as u32, None);
        let mut map = GroundMap {
            next: Some(Coming {
                land: Land::Flat,
                grid,
                answer: Arc::default(),
                job: Weak::new(),
            }),
            ..GroundMap::default()
        };
        for _ in 0..3 {
            map.go_on(&Land::Flat, Vec::new(), eye, AGAIN);
            assert!(!map.is_coming() && map.ground.is_none());
        }
    }

    /// Two valleys, one 300 m over the other, have their own low land each, and a
    /// pit in one does not change it.
    #[test]
    fn each_valley_has_its_low_land() {
        let land = Land::Flat;
        let grid = land.round(DVec3::ZERO, GROUND_CELL, SIDE as u32, None);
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
