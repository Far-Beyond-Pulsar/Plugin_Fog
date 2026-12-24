//! The fog on the frame's ray streams (`helio_frame_api::rays::stream`): the
//! global and local media rows as one medium's tracer, for a consumer whose
//! rays cross media (the reference path tracer). It reads the rows and the
//! density the froxel grid reads (`fog_medium.wgsl`), without the grid's
//! cells, distance or history: what the grid's image is checked against.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use helio_core::gpu_cache::GpuCache;
use helio_core::shader::DeferredCompute;
use helio_core::{BufferKey, PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream::{self, RayClass, Stream, Tracer, TracerId};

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
            let clock = build.env.shared(FogClock::default).clone();
            let pass = FogRaysPass::new(build.env.device, stream, id, clock);
            build.graph.add_pass(Box::new(pass));
            Ok(())
        }),
        // The trace writes a meeting's row as it takes the ray.
        surface: Arc::new(|_, _, _| Ok(())),
    }
}

/// The tracer's shader: the medium's functions ahead of the walk.
fn shader_source() -> String {
    format!(
        "{}\n{}",
        include_str!("../shaders/fog_medium.wgsl"),
        include_str!("../shaders/fog_rays.wgsl"),
    )
}

/// One stream's rays through the fog.
struct FogRaysPass {
    stream: Stream,
    list: DeferredCompute,
    trace: DeferredCompute,
    globals: wgpu::Buffer,
    listed: wgpu::Buffer,
    tracer: wgpu::Buffer,
    /// Read where the scene has no buffer of a kind of row: one row of
    /// nothing.
    no_rows: wgpu::Buffer,
    clock: FogClock,
    /// Fog is not drawn in a parallel projection.
    seen: bool,
    cache: GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl FogRaysPass {
    fn new(device: &wgpu::Device, stream: &Stream, id: TracerId, clock: FogClock) -> Self {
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
        let mut writes = vec![stream.hits];
        writes.extend(stream.surfaces);
        let mut reads = vec![stream.header, stream.rays];
        reads.extend(&writes);
        Self {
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
            no_rows: buffer(
                "Fog rays no rows",
                std::mem::size_of::<crate::LocalFogVolumeRow>() as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            clock,
            seen: true,
            cache: GpuCache::new(),
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&writes),
            stream: stream.clone(),
        }
    }
}

impl RenderPass for FogRaysPass {
    fn name(&self) -> &'static str {
        "FogRays"
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[GLOBAL_FOG_MEDIA.name(), LOCAL_FOG_MEDIA.name()];
        LIST
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.seen = !crate::orthographic(ctx.camera_data);
        let globals = FogGlobals::of_medium(ctx.world_origin, self.clock.seconds());
        ctx.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        ctx.write_buffer(&self.listed, 0, &[0; 16]);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        let rows = |name| {
            ctx.scene_buffers
                .get(BufferKey::of(name))
                .map(|handle| handle.buffer.clone())
        };
        let (global, local) = (rows(GLOBAL_FOG_MEDIA.name()), rows(LOCAL_FOG_MEDIA.name()));
        if !self.seen || (global.is_none() && local.is_none()) {
            return Ok(());
        }
        let global = global.unwrap_or_else(|| self.no_rows.clone());
        let local = local.unwrap_or_else(|| self.no_rows.clone());
        let named = |name| ctx.registry.buffer_binding(name).cloned();
        let (Some(header), Some(rays), Some(hits)) = (
            named(self.stream.header),
            named(self.stream.rays),
            named(self.stream.hits),
        ) else {
            return Ok(());
        };
        let surfaces = match self.stream.surfaces.map(named) {
            Some(None) => return Ok(()),
            Some(surfaces) => surfaces,
            None => None,
        };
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
        let group = |pipeline: &wgpu::ComputePipeline, buffers: &[(u32, wgpu::Buffer)]| {
            let entries: Vec<_> = buffers
                .iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            self.cache.bind_group(
                ctx.device,
                &wgpu::BindGroupDescriptor {
                    label: Some("Fog rays"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                },
            )
        };
        let list = group(&self.list, &media);
        let trace = group(&self.trace, &traced);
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
    use helio_frame_api::rays::stream::{SceneHit, SceneRay, StreamHeader};
    use wgpu::util::DeviceExt;

    const RAYS: u32 = 1 << 16;

    /// The fog's own density along ray 0, by quadrature.
    const QUADRATURE: &str = r#"
@group(0) @binding(9) var<storage, read_write> depth: array<f32>;
fn density_sum(p: vec3<f32>) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < arrayLength(&global_media); i++) {
        let m = global_media[i];
        if world_medium_active(m) { sum += density_at(p, world_config(m), m.planet); }
    }
    for (var i = 0u; i < arrayLength(&local_media); i++) {
        let v = local_media[i];
        if local_medium_active(v) { sum += density_at(p, world_config(v.medium), v.medium.planet) * local_shape(p, v); }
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
        /// The surface rows' words.
        rows: Vec<[u32; 8]>,
    }

    /// The tracer over `RAYS` rays along `dir` from `origin`, each a hair
    /// off, on the production shader.
    fn trace(
        globals: &[GlobalFogRow],
        locals: &[LocalFogVolumeRow],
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
                SceneRay::new(origin, reach, dir.to_array(), 0)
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
            storage(&vec![0; RAYS as usize * 32]),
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
            let entries: Vec<_> = bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding,
                    resource: buffers[binding as usize].as_entire_binding(),
                })
                .collect();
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
                let met = trace(globals, locals, *origin, *dir, *reach, nearest);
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
            [0.0; 3],
            [0.0, 0.0, -1.0],
            100.0,
            true,
        );
        let (mut first, mut distance) = (0, 0.0);
        for (hit, row) in met.hits.iter().zip(&met.rows) {
            assert!(hit.t > 0.0);
            // The albedo's first channel, 16 bits.
            first += u32::from(row[0] & 0xffff == 0xffff);
            distance += hit.t / RAYS as f32;
        }
        let share = first as f32 / RAYS as f32;
        println!("the denser's share {share}, mean distance {distance}");
        assert!((share - 0.75).abs() < 0.008, "{share}");
        assert!((distance - 2.5).abs() < 0.05, "{distance}");
    }
}
