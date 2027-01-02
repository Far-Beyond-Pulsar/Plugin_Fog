//! The fog on the frame's ray streams (`helio_frame_api::rays::stream`): the
//! global and local media rows as one medium's tracer, for a consumer whose
//! rays cross media (the reference path tracer). It reads the rows and the
//! density the froxel grid reads (`fog_medium.wgsl`), without the grid's
//! cells, distance or history: what the grid's image is checked against.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Value};
use helio_core::shader::DeferredCompute;
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream::{self, RayClass, Stream, StreamPorts, Tracer, TracerId};
use helio_frame_api::wind;

use crate::grids::{GridViews, Grids, PlacedMedium, LIVE_MEDIA};
use crate::weather::{WeatherMaps, WeatherRound, WeatherViews, WEATHER_ROUND};
use crate::{FogGlobals, GLOBAL_FOG_MEDIA, LOCAL_FOG_MEDIA};

/// Seconds of animation of the fog drawn (`VolumetricFogPass`), for the
/// tracer to show the same smoke. One a graph (`BuildEnv::shared`).
#[derive(Clone, Debug, Default)]
pub struct FogClock(Arc<AtomicU32>);

impl FogClock {
    pub(crate) fn set(&self, seconds: f32) {
        self.0.store(seconds.to_bits(), Ordering::Relaxed);
    }

    fn seconds(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

/// `ActiveRows` (fog_rays.wgsl): four words and two lists of 64 rows.
const LISTED_BYTES: u64 = (4 + 2 * 64) * 4;

/// The fog's tracer, for `RegisterRayTracer::medium_tracer`.
pub fn tracer() -> Tracer {
    Tracer {
        name: "fog",
        supported: Arc::new(|_| true),
        trace: Arc::new(|build, stream, id| {
            wind::request(build)?;
            let clock = build.env.shared(FogClock::default).clone();
            let grids = build.env.shared(Grids::default).clone();
            let weather = build.env.shared(WeatherMaps::default).clone();
            let media = (grids, weather);
            let pass = FogRaysPass::new(build.env.device, stream, id, clock, media);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        // The trace writes a meeting's row as it takes the ray.
        surface: Arc::new(|_, _, _| Ok(())),
        // A medium is met, not passed.
        way: stream::no_way(),
    }
}

/// The tracer's shader: the medium's functions ahead of the walk.
fn shader_source() -> String {
    format!(
        "{}\n{}\n{}",
        include_str!("../shaders/fog_medium.wgsl"),
        include_str!("../shaders/fog_weather.wgsl"),
        include_str!("../shaders/fog_rays.wgsl"),
    )
}

/// One stream's rays through the fog.
struct FogRaysPass {
    decls: Vec<PortDecl>,
    stream: StreamPorts,
    /// The global rows and the local ones.
    media: [Port<Buffer>; 2],
    /// What of the local media is given at points.
    live_media: Opt<Value<Vec<PlacedMedium>>>,
    grids: Grids,
    weather_round: Opt<Value<WeatherRound>>,
    weather: WeatherMaps,
    /// What smoke goes with.
    wind: Opt<Buffer>,
    sampler: wgpu::Sampler,
    list: DeferredCompute,
    trace: DeferredCompute,
    globals: wgpu::Buffer,
    listed: wgpu::Buffer,
    tracer: wgpu::Buffer,
    clock: FogClock,
    /// Fog is not drawn in a parallel projection.
    seen: bool,
    cache: GpuCache,
}

impl FogRaysPass {
    fn new(
        device: &wgpu::Device,
        stream: &Stream,
        id: TracerId,
        clock: FogClock,
        (grids, weather): (Grids, WeatherMaps),
    ) -> Self {
        use wgpu::util::DeviceExt;
        let module = helio_core::shader::module_with(
            device,
            "Fog rays",
            &shader_source(),
            &[
                helio_frame_api::sampling::HASH_SNIPPET,
                stream::SNIPPET,
                helio_frame_api::gbuffer::SURFACE_SNIPPET,
                stream::SURFACE_SNIPPET,
                stream::MEDIUM_SNIPPET,
            ],
        );
        let pipeline = |entry: &str| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Fog rays"),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mut io = Io::default();
        Self {
            stream: stream.declare_tracer(&mut io),
            media: [io.scene(GLOBAL_FOG_MEDIA), io.scene(LOCAL_FOG_MEDIA)],
            live_media: io.payload(LIVE_MEDIA),
            grids,
            weather_round: io.payload(WEATHER_ROUND),
            weather,
            wind: io.maybe(wind::FRAME.name, wind::FRAME),
            sampler: device.create_sampler(&point_sampler()),
            decls: io.into_ports(),
            list: pipeline("list_rows"),
            trace: pipeline(match stream.class {
                RayClass::Nearest => "trace_nearest",
                RayClass::Occlusion => "trace_occlusion",
            }),
            globals: buffer(
                "Fog rays globals",
                crate::FOG_GLOBALS_BYTES as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            listed: buffer("Fog rays rows", LISTED_BYTES, wgpu::BufferUsages::STORAGE),
            tracer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fog rays tracer"),
                contents: bytemuck::bytes_of(&[id.0, 0, 0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            clock,
            seen: true,
            cache: GpuCache::new(),
        }
    }
}

/// Reads the media given at points.
pub(crate) fn point_sampler() -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor {
        label: Some("Fog rays points"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    }
}

/// The media given at points and the weather, as the shader binds them.
fn point_entries<'a>(
    grids: &'a GridViews,
    weather: &'a WeatherViews,
    sampler: &'a wgpu::Sampler,
) -> [wgpu::BindGroupEntry<'a>; 6] {
    [
        (10, grids.grids.as_entire_binding()),
        (11, wgpu::BindingResource::TextureView(&grids.tiles)),
        (12, wgpu::BindingResource::TextureView(&grids.points)),
        (13, wgpu::BindingResource::Sampler(sampler)),
        (14, weather.frame.as_entire_binding()),
        (15, wgpu::BindingResource::TextureView(&weather.points)),
    ]
    .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
}

impl RenderPass for FogRaysPass {
    fn name(&self) -> &'static str {
        "FogRays"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.seen = !crate::orthographic(ctx.camera_data);
        let live = ctx.try_value(self.live_media);
        self.grids.prepare(
            (ctx.device, ctx.queue),
            (ctx.frame_num, ctx.world_origin),
            live.as_deref().map_or(&[], |live| &live[..]),
        );
        self.weather.prepare(
            (ctx.device, ctx.queue),
            (ctx.frame_num, ctx.world_origin),
            ctx.try_value(self.weather_round).as_deref(),
        );
        let globals = FogGlobals::of_medium(ctx.world_origin, self.clock.seconds());
        ctx.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        ctx.write_buffer(&self.listed, 0, &[0; 16]);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        if !self.seen || self.media.iter().all(|&rows| ctx.rows(rows).is_none()) {
            return Ok(());
        }
        FogGlobals::take_wind(ctx, self.wind, &self.globals);
        let [global, local] = self.media.map(|rows| ctx.buffer(rows));
        let [header, rays, hits] =
            [self.stream.header, self.stream.rays, self.stream.hits].map(|rows| ctx.buffer(rows));
        // An occlusion stream has none.
        let surfaces = self.stream.surfaces.map(|rows| ctx.buffer(rows));
        let grids = self.grids.views(ctx.device);
        let weather = self.weather.views(ctx.device);
        let entry = |binding, buffer: &'_ wgpu::Buffer| (binding, buffer.clone());
        let media = [entry(5, &global), entry(6, &local), entry(7, &self.listed)];
        let mut traced = vec![
            entry(0, &header),
            entry(1, &rays),
            entry(2, &hits),
            entry(4, &self.globals),
            entry(8, &self.tracer),
        ];
        traced.extend(surfaces.as_ref().map(|surfaces| entry(3, surfaces)));
        traced.extend(media.iter().cloned());
        let points = point_entries(&grids, &weather, &self.sampler);
        let group = |pipeline: &wgpu::ComputePipeline,
                     buffers: &[(u32, wgpu::Buffer)],
                     points: &[wgpu::BindGroupEntry<'_>]| {
            let mut entries: Vec<_> = buffers
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            entries.extend_from_slice(points);
            self.cache.bind_group(
                ctx.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Fog rays"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                },
            )
        };
        let list = group(&self.list, &media, &[]);
        let trace = group(&self.trace, &traced, &points);
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("FogRays"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.list);
        pass.set_bind_group(0, Some(&list), &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.trace);
        pass.set_bind_group(0, Some(&trace), &[]);
        pass.dispatch_workgroups_indirect(&header, 0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fog_mode, GlobalFogRow, LocalFogVolumeRow};
    use helio_frame_api::rays::stream::{SceneHit, SceneRay, SceneSurface, StreamHeader};
    use wgpu::util::DeviceExt;

    const RAYS: u32 = 1 << 16;

    /// The fog's own density along ray 0, by quadrature.
    const QUADRATURE: &str = r#"
@group(0) @binding(9) var<storage, read_write> depth: array<f32>;
fn density_sum(p: vec3<f32>) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < arrayLength(&global_media); i++) {
        let m = global_media[i];
        if !world_medium_active(m, scene_ray_space(rays[0])) { continue; }
        sum += density_at(p, world_config(medium_here(m, weather_here(p))), m.planet);
    }
    for (var i = 0u; i < arrayLength(&local_media); i++) {
        let v = local_media[i];
        if local_medium_active(v, scene_ray_space(rays[0])) { sum += local_density(p, v); }
    }
    return sum;
}
@compute @workgroup_size(64)
fn quadrature(@builtin(global_invocation_id) id: vec3<u32>) {
    let ray = rays[0];
    let parts = 64.0 * 64.0;
    var sum = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let t = (f32(id.x) + (f32(i) + 0.5) / 16.0) / parts * ray.t_max;
        sum += density_sum(ray.origin + ray.dir * t) / 16.0;
    }
    depth[id.x] = sum * ray.t_max / parts;
}
"#;

    struct Met {
        /// The share of the rays that met nothing.
        through: f32,
        /// What the density says that share is.
        expected: f32,
        hits: Vec<SceneHit>,
        rows: Vec<SceneSurface>,
    }

    /// The tracer over `RAYS` rays along `dir` from `origin`, each a hair
    /// off, on the production shader.
    fn trace(
        globals: &[GlobalFogRow],
        locals: &[LocalFogVolumeRow],
        live: &[crate::PlacedMedium],
        origin: [f32; 3],
        dir: [f32; 3],
        reach: f32,
        nearest: bool,
    ) -> Met {
        trace_in(
            (None, stream::SPACE_ANY),
            globals,
            locals,
            live,
            origin,
            dir,
            reach,
            nearest,
        )
    }

    /// [`trace`], in this weather and by rays of this space.
    #[expect(clippy::too_many_arguments)] // A test's scene, a row of them.
    fn trace_in(
        (weather, space): (Option<&WeatherRound>, u32),
        globals: &[GlobalFogRow],
        locals: &[LocalFogVolumeRow],
        live: &[crate::PlacedMedium],
        origin: [f32; 3],
        dir: [f32; 3],
        reach: f32,
        nearest: bool,
    ) -> Met {
        let (device, queue) = pollster::block_on(async {
            let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
            let adapter = instance
                .request_adapter(&Default::default())
                .await
                .expect("an adapter");
            adapter
                .request_device(&wgpu::DeviceDescriptor {
                    required_limits: adapter.limits(),
                    ..Default::default()
                })
                .await
                .unwrap()
        });
        let source = format!("{}\n{QUADRATURE}", shader_source());
        let module = helio_core::shader::module_with(
            &device,
            "fog rays test",
            &source,
            &[
                helio_frame_api::sampling::HASH_SNIPPET,
                stream::SNIPPET,
                helio_frame_api::gbuffer::SURFACE_SNIPPET,
                stream::SURFACE_SNIPPET,
                stream::MEDIUM_SNIPPET,
            ],
        );
        let dir = glam::Vec3::from(dir).normalize();
        let (across, up) = dir.any_orthonormal_pair();
        let rays: Vec<SceneRay> = (0..RAYS)
            .map(|i| {
                // Every ray its own bits: they are what seeds its draws.
                let off = (across * (i % 256) as f32 + up * (i / 256) as f32) * 1e-6;
                let dir = if i == 0 { dir } else { (dir + off).normalize() };
                SceneRay::new(origin, reach, dir.to_array(), 0).in_space(space)
            })
            .collect();
        let storage = |bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_SRC,
            })
        };
        let none = [0u8; std::mem::size_of::<LocalFogVolumeRow>()];
        let or_none = |bytes: &[u8]| storage(if bytes.is_empty() { &none } else { bytes });
        let buffers = [
            storage(bytemuck::bytes_of(&StreamHeader::of(RAYS))),
            storage(bytemuck::cast_slice(&rays)),
            storage(&vec![0; RAYS as usize * SceneHit::BYTES as usize]),
            storage(&vec![0; RAYS as usize * SceneSurface::BYTES as usize]),
            storage(bytemuck::bytes_of(&FogGlobals::of_medium(
                glam::DVec3::ZERO,
                3.0,
            ))),
            or_none(bytemuck::cast_slice(globals)),
            or_none(bytemuck::cast_slice(locals)),
            storage(&[0; LISTED_BYTES as usize]),
            storage(bytemuck::bytes_of(&[5u32, 0, 0, 0])),
            storage(&[0; 64 * 64 * 4]),
        ];
        let grids = Grids::default();
        grids.prepare((&device, &queue), (0, glam::DVec3::ZERO), live);
        let views = grids.views(&device);
        let maps = WeatherMaps::default();
        maps.prepare((&device, &queue), (0, glam::DVec3::ZERO), weather);
        let maps = maps.views(&device);
        let sampler = device.create_sampler(&point_sampler());
        let mut encoder = device.create_command_encoder(&Default::default());
        let trace: (&str, &[u32]) = if nearest {
            ("trace_nearest", &[0, 1, 2, 3, 4, 5, 6, 7, 8])
        } else {
            ("trace_occlusion", &[0, 1, 2, 4, 5, 6, 7, 8])
        };
        let groups = RAYS.div_ceil(64);
        for (entry, bindings, groups) in [
            ("list_rows", &[5, 6, 7][..], 1),
            (trace.0, trace.1, groups),
            ("quadrature", &[1, 4, 5, 6, 9], 64),
        ] {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let mut entries: Vec<_> = bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding,
                    resource: buffers[binding as usize].as_entire_binding(),
                })
                .collect();
            if entry != "list_rows" {
                entries.extend(point_entries(&views, &maps, &sampler));
            }
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        let read: Vec<wgpu::Buffer> = [2, 3, 9]
            .iter()
            .map(|&i: &usize| {
                let copy = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: buffers[i].size(),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(&buffers[i], 0, &copy, 0, copy.size());
                copy
            })
            .collect();
        queue.submit([encoder.finish()]);
        for copy in &read {
            copy.slice(..)
                .map_async(wgpu::MapMode::Read, |done| done.unwrap());
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = |i: usize| read[i].slice(..).get_mapped_range().unwrap().to_vec();
        let hits: Vec<SceneHit> = bytemuck::pod_collect_to_vec(&bytes(0));
        let depth: Vec<f32> = bytemuck::pod_collect_to_vec(&bytes(2));
        Met {
            through: hits.iter().filter(|hit| hit.t <= 0.0).count() as f32 / RAYS as f32,
            expected: (-depth.iter().map(|d| f64::from(*d)).sum::<f64>()).exp() as f32,
            hits,
            rows: bytemuck::pod_collect_to_vec(&bytes(1)),
        }
    }

    fn fog(mode: u32, extinction: f32, height_falloff: f32) -> GlobalFogRow {
        GlobalFogRow {
            mode,
            extinction,
            height_falloff,
            ..Default::default()
        }
    }

    /// A ray meets the media of its own space, and one of any space all.
    #[test]
    fn a_ray_meets_the_media_of_its_space() {
        let medium = |space, extinction| GlobalFogRow {
            space,
            ..fog(fog_mode::UNIFORM, extinction, 0.0)
        };
        let globals = [medium(0, 0.1), medium(3, 0.2)];
        let boxed = LocalFogVolumeRow::new([-50.0; 3], [50.0; 3], medium(3, 0.3));
        for (space, extinction) in [
            (stream::SPACE_ANY, 0.6),
            (stream::space_of_slot(0), 0.1),
            (stream::space_of_slot(3), 0.5),
            (stream::space_of_slot(5), 0.0),
        ] {
            for nearest in [true, false] {
                let scene = (&globals, [boxed]);
                let met = trace_in(
                    (None, space),
                    scene.0,
                    &scene.1,
                    &[],
                    [0.0; 3],
                    [0.0, 0.0, -1.0],
                    5.0,
                    nearest,
                );
                let through = (-5.0f32 * extinction).exp();
                assert!(
                    (met.through - through).abs() < 0.01,
                    "{space}: {} {through}",
                    met.through
                );
            }
        }
    }

    /// A storm that begins 1 km ahead and is all there 1 km further on, and mist
    /// in a valley that is 60 m under the hills.
    #[test]
    fn rays_get_through_the_weather_as_light_does() {
        use crate::weather::{MapPlace, SIDE};
        use glam::{DVec3, Vec4};
        let place = |metres: f64| MapPlace {
            anchor: DVec3::ZERO,
            at: [31.5; 2],
            ways: [DVec3::X / metres, DVec3::Z / metres],
        };
        let points = |of: &dyn Fn(f32) -> Vec4, metres: f32| -> crate::weather::Points {
            let row = (0..SIDE).map(|i| of((i as f32 - 31.5) * metres));
            let row: Vec<Vec4> = row.collect();
            (0..SIDE * SIDE).map(|i| row[i % SIDE]).collect()
        };
        let storm = |x: f32| Vec4::new(((x - 1000.0) / 1000.0).clamp(0.0, 1.0), 0.0, 0.0, 1.0);
        let valley = |x: f32| Vec4::new(0.0, if x > 500.0 { -60.0 } else { 0.0 }, 0.0, 0.0);
        let weather = WeatherRound {
            amounts_at: place(1000.0 / 2.0),
            // Half of it is gone at the second time, and that is half way off.
            amounts: [points(&storm, 500.0), points(&|x| 0.5 * storm(x), 500.0)],
            later: 0.5,
            takes: Vec4::new(2.0e-3, 0.0, 0.0, 1.0e-2),
            ground_at: place(125.0),
            ground: points(&valley, 125.0),
            over: 0.0,
            beyond: [0.0; 2],
            reach: 16_000.0,
        };
        let row = |map, height_falloff| GlobalFogRow {
            map,
            // The most of it that there is.
            extinction: 1.0e-2,
            ..fog(fog_mode::HEIGHT, 0.0, height_falloff)
        };
        let ahead = [1.0, 0.0, 0.0];
        let see = |rows: &[GlobalFogRow], from: [f32; 3], reach| {
            let met = trace_in(
                (Some(&weather), stream::SPACE_ANY),
                rows,
                &[],
                &[],
                from,
                ahead,
                reach,
                true,
            );
            let off = (met.through - met.expected).abs();
            assert!(off < 0.01, "{} {}", met.through, met.expected);
            met.expected
        };
        // Clear until it begins, then 1.5 in a km and half of that in the first.
        assert!(see(&[row(1, 0.0)], [0.0; 3], 700.0) > 0.999);
        let through = see(&[row(1, 0.0)], [0.0; 3], 2500.0);
        assert!((through - (-1.5f32).exp()).abs() < 0.01, "{through}");
        // 0.75 of 10 in a km over the hills, and thinner over the valley.
        let over_hills = see(&[row(4, 0.025)], [-400.0, 0.0, 0.0], 300.0);
        assert!((over_hills - (-2.25f32).exp()).abs() < 0.01);
        let over_valley = see(&[row(4, 0.025)], [700.0, 0.0, 0.0], 300.0);
        let thin = (-2.25 * (-1.5f32).exp()).exp();
        assert!((over_valley - thin).abs() < 0.01, "{over_valley} {thin}");
        // Without weather there is none of it.
        let none = trace(&[row(1, 0.0)], &[], &[], [0.0; 3], ahead, 2500.0, true);
        assert_eq!(none.through, 1.0);
    }

    /// Rays through every kind of fog get through as often as its density
    /// says light does.
    #[test]
    fn rays_get_through_fog_as_light_does() {
        use fog_mode::{HEIGHT, SMOKE, UNIFORM};
        let planet = |row: GlobalFogRow| row.around_planet([0.0, -6000.0, 0.0], 6000.0);
        let cube = |row, edge_fade| LocalFogVolumeRow {
            edge_fade,
            ..LocalFogVolumeRow::new([5.0, -4.0, -4.0], [13.0, 4.0, 4.0], row)
        };
        let ahead = [1.0, 0.0, 0.0];
        let cases: &[(
            &str,
            &[GlobalFogRow],
            &[LocalFogVolumeRow],
            [f32; 3],
            [f32; 3],
            f32,
        )] = &[
            (
                "even",
                &[fog(UNIFORM, 0.05, 0.0)],
                &[],
                [0.0; 3],
                ahead,
                20.0,
            ),
            (
                "climbing",
                &[fog(HEIGHT, 0.4, 0.5)],
                &[],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                1e4,
            ),
            (
                "falling",
                &[fog(HEIGHT, 0.02, 0.05)],
                &[],
                [0.0, 900.0, 0.0],
                [0.3, -1.0, 0.0],
                990.0,
            ),
            (
                "level",
                &[fog(HEIGHT, 0.2, 0.5)],
                &[],
                [0.0, 2.0, 0.0],
                ahead,
                15.0,
            ),
            // Down past the lowest point of its path and up again.
            (
                "a planet's edge",
                &[planet(fog(HEIGHT, 0.3, 0.1))],
                &[],
                [-800.0, 57.0, 0.0],
                ahead,
                1600.0,
            ),
            (
                "smoke",
                &[fog(SMOKE, 0.12, 0.1)],
                &[],
                [0.0, 3.0, 0.0],
                [1.0, 0.2, 0.4],
                30.0,
            ),
            (
                "a box",
                &[],
                &[cube(fog(UNIFORM, 0.1, 0.0), 0.0)],
                [0.0; 3],
                ahead,
                50.0,
            ),
            (
                "a soft box",
                &[],
                &[cube(fog(UNIFORM, 0.2, 0.0), 2.0)],
                [0.0; 3],
                ahead,
                50.0,
            ),
            (
                "all together",
                &[fog(UNIFORM, 0.01, 0.0), fog(HEIGHT, 0.05, 0.5)],
                &[
                    cube(fog(SMOKE, 0.1, 0.2), 1.0),
                    cube(fog(UNIFORM, 0.03, 0.0), 0.0),
                ],
                [0.0; 3],
                ahead,
                20.0,
            ),
        ];
        for (name, globals, locals, origin, dir, reach) in cases {
            for nearest in [false, true] {
                let met = trace(globals, locals, &[], *origin, *dir, *reach, nearest);
                println!("{name}: {} of {}", met.through, met.expected);
                assert!((0.05..0.95).contains(&met.expected), "{name} tests nothing");
                // 65,536 draws: a deviation of at most 0.002.
                assert!(
                    (met.through - met.expected).abs() < 0.008,
                    "{name}, nearest {nearest}: {} for {}",
                    met.through,
                    met.expected
                );
            }
        }
    }

    /// Where two fogs overlap, each is met by its share of the density, and
    /// what is met is that fog's.
    #[test]
    fn overlapping_fogs_are_met_by_their_density() {
        let row = |extinction, albedo| GlobalFogRow {
            extinction,
            albedo: [albedo; 3],
            emission: [0.5; 3],
            ..Default::default()
        };
        let met = trace(
            &[row(0.3, 1.0), row(0.1, 0.0)],
            &[],
            &[],
            [0.0; 3],
            [0.0, 0.0, -1.0],
            100.0,
            true,
        );
        let (mut first, mut distance) = (0, 0.0);
        for (hit, row) in met.hits.iter().zip(&met.rows) {
            assert!(hit.t > 0.0);
            // The albedo's first channel, 16 bits.
            first += u32::from(row.normal & 0xffff == 0xffff);
            distance += hit.t / RAYS as f32;
        }
        let share = first as f32 / RAYS as f32;
        println!("the denser's share {share}, mean distance {distance}");
        assert!((share - 0.75).abs() < 0.008, "{share}");
        assert!((distance - 2.5).abs() < 0.05, "{distance}");
    }

    /// Rays get through smoke given at points as its points say, and what they
    /// meet has the colour and glow of the point.
    #[test]
    fn smoke_given_at_points_is_met_as_its_points_say() {
        use helio_fog_api::{LiveMedium, MediumBlock, MediumPoint};
        let across = MediumBlock::ACROSS;
        // Denser along x, by half to the middle of each block's last point.
        let points: Vec<MediumPoint> = (0..MediumBlock::POINTS)
            .map(|i| {
                let extinction = 0.02 * (i % across) as f32;
                MediumPoint::new([0.5 * extinction; 3], extinction)
            })
            .collect();
        let glow: Vec<_> = points
            .iter()
            .map(|point| MediumPoint::new([0.25 * point.0[3].to_f32(); 3], 0.0))
            .collect();
        let medium = LiveMedium {
            edges: [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
            side: 1,
            offset: [0; 3],
            blocks: [MediumBlock {
                at: [0; 3],
                points: points.into(),
                glow: Some(glow.into()),
                flow: None,
            }]
            .into(),
        };
        let placed = crate::PlacedMedium {
            grid: 2,
            position: glam::DVec3::new(9.0, 0.0, 0.0),
            rotation: glam::DQuat::IDENTITY,
            medium,
        };
        let mut row = LocalFogVolumeRow::new([5.0, -4.0, -4.0], [13.0, 4.0, 4.0], fog(0, 1.0, 0.0));
        row.grid = 2;
        for nearest in [false, true] {
            let met = trace(
                &[],
                &[row],
                std::slice::from_ref(&placed),
                [0.0, 0.3, 0.1],
                [1.0, 0.0, 0.0],
                50.0,
                nearest,
            );
            println!("{} of {}", met.through, met.expected);
            // 0.01 to 0.33 a metre over 8 m.
            assert!(
                (met.expected - (-8.0f32 * 0.17).exp()).abs() < 2e-3,
                "{}",
                met.expected
            );
            assert!(
                (met.through - met.expected).abs() < 0.008,
                "{}",
                met.through
            );
            for (hit, row) in met
                .hits
                .iter()
                .zip(&met.rows)
                .filter(|(hit, _)| hit.t > 0.0)
            {
                // The edge of a cube is a thousandth of a block wide (`CUBE_EDGE`),
                // half of it outside.
                assert!((4.996..13.004).contains(&hit.t), "{}", hit.t);
                let albedo = (row.normal & 0xffff) as f32 / 65535.0;
                assert!(!nearest || (albedo - 0.5).abs() < 0.01, "{albedo}");
            }
        }
    }
}
