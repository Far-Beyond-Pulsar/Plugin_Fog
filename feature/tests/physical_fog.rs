//! Execute production WGSL and the real pass, not a CPU copy of its equations.
#[path = "support/read_fog.rs"]
mod read_fog;
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture};
use helio_core::{CommandRecorder, GpuCameraUniforms, SceneBufferProjection, SceneInput};
use helio_fog_api::{LiveMedium, MediumBlock, MediumPoint};
use helio_frame_api::shelter;
use helio_pass_volumetric_fog::host_rows::{
    GlobalFogComponent, LocalFogVolumeComponent, VolumetricFogSettingsComponent,
};
use helio_pass_volumetric_fog::{PlacedMedium, VolumetricFogPass, LIVE_MEDIA, MOST_GRIDS};
use read_fog::ReadFog;
use std::sync::Arc;
use wgpu::util::DeviceExt;

fn gpu() -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .expect("GPU adapter required for fog regressions");
        // The fog's inject stage binds nine storage buffers: the adapter's
        // limits, not the defaults (eight).
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .unwrap();
        (Arc::new(device), Arc::new(queue))
    })
}
/// Drivers write a function out wherever it is called, so a second call of a
/// large one makes the first start of an editor longer by its size.
#[test]
fn the_injection_calls_its_large_functions_once_a_use() {
    let source = helio_pass_volumetric_fog::shader_source();
    let calls = |name: &str| {
        source.matches(&format!("{name}(")).count() - source.matches(&format!("fn{name}(")).count()
    };
    assert_eq!(calls(" shaft_visibility"), 1);
    // Toward a light, and around the froxel.
    assert_eq!(calls(" local_media_depth"), 2);
}

fn buffer(device: &wgpu::Device, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fog test"),
        contents: bytes,
        usage,
    })
}
fn read(device: &wgpu::Device, queue: &wgpu::Queue, source: &wgpu::Buffer) -> Vec<u8> {
    let result = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: source.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &result, 0, source.size());
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    result
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = result.slice(..).get_mapped_range().unwrap().to_vec();
    result.unmap();
    bytes
}
fn pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}
fn group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    entries: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    group_with(device, pipeline, entries, &[])
}
fn group_with(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    buffers: &[(u32, &wgpu::Buffer)],
    others: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &buffers
            .iter()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: b.as_entire_binding(),
            })
            .chain(others.iter().cloned())
            .collect::<Vec<_>>(),
    })
}
fn run(cmds: &mut CommandRecorder<'_>, pipeline: &wgpu::ComputePipeline, bg: &wgpu::BindGroup) {
    let mut pass = cmds.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(1, 1, 1);
}
/// The bindings of the media given at points, of the weather and of what lies
/// under a roof, with none there.
struct NoGrids {
    grids: wgpu::Buffer,
    tiles: wgpu::TextureView,
    points: wgpu::TextureView,
    sampler: wgpu::Sampler,
    weather: wgpu::Buffer,
    shelter: wgpu::Buffer,
    shelter_map: wgpu::TextureView,
}
impl NoGrids {
    fn new(device: &wgpu::Device) -> Self {
        let texture = |dimension, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d::default(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        let volume = |format| texture(wgpu::TextureDimension::D3, format);
        Self {
            grids: buffer(device, &[0; 96 * MOST_GRIDS], wgpu::BufferUsages::UNIFORM),
            tiles: volume(wgpu::TextureFormat::Rgba16Uint),
            points: volume(wgpu::TextureFormat::Rgba16Float),
            sampler: device.create_sampler(&Default::default()),
            // `WeatherFrame`.
            weather: buffer(device, &[0; 112], wgpu::BufferUsages::UNIFORM),
            shelter: buffer(
                device,
                &[0; std::mem::size_of::<shelter::ShelterFrame>()],
                wgpu::BufferUsages::UNIFORM,
            ),
            shelter_map: texture(wgpu::TextureDimension::D2, shelter::FORMAT),
        }
    }
    fn entries(&self) -> [wgpu::BindGroupEntry<'_>; 8] {
        [
            (8, wgpu::BindingResource::Sampler(&self.sampler)),
            (30, self.grids.as_entire_binding()),
            (31, wgpu::BindingResource::TextureView(&self.tiles)),
            (32, wgpu::BindingResource::TextureView(&self.points)),
            (37, self.weather.as_entire_binding()),
            (38, wgpu::BindingResource::TextureView(&self.points)),
            (41, self.shelter.as_entire_binding()),
            (42, wgpu::BindingResource::TextureView(&self.shelter_map)),
        ]
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
    }
}
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytemuck::cast_slice(bytes).to_vec()
}
fn near(a: f32, b: f32, tolerance: f32) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} != {b} (tolerance {tolerance})"
    );
}

#[test]
fn gpu_numerics_thin_limit_dense_limit_history_and_cube_faces() {
    let (device, queue) = gpu();
    let source = format!(
        "{}\n{}",
        helio_pass_volumetric_fog::shader_source(),
        r#"
@group(0) @binding(20) var<storage, read_write> result: array<vec4<f32>, 32>;
@compute @workgroup_size(1) fn probe_numerics() {
    for (var i = 0u; i < 12u; i++) {
        let sigma = select(pow(10.0, f32(i) - 8.0), 0.0, i == 0u);
        result[i] = vec4<f32>(sigma, segment_integral(sigma, 7.0), exp(-sigma * 7.0), helio_hg_phase(0.0, 0.0));
    }
    result[12] = temporal_result(vec4<f32>(0), vec4<f32>(10,20,30,1), 0.05, 0.25);
    result[13] = temporal_result(vec4<f32>(0,0,0,1), vec4<f32>(10,20,30,1), 0.05, 0.25);
    result[14] = temporal_result(vec4<f32>(2,2,2,1), vec4<f32>(1,1,1,1), 0.05, 0.25);
    result[15] = temporal_result(vec4<f32>(1.01,1.01,1.01,1), vec4<f32>(1,1,1,1), 0.05, 0.25);
    let directions = array<vec3<f32>, 8>(vec3<f32>(1,0,0),vec3<f32>(-1,0,0),vec3<f32>(0,1,0),vec3<f32>(0,-1,0),
        vec3<f32>(0,0,1),vec3<f32>(0,0,-1),vec3<f32>(1,1,1),vec3<f32>(0,-1,-1));
    for (var i = 0u; i < 8u; i++) { result[16u+i] = vec4<f32>(f32(point_light_face(directions[i]))); }
    result[24] = vec4<f32>(ray_box(vec3<f32>(0),vec3<f32>(0,0,-1),vec3<f32>(-1,-1,-12),vec3<f32>(1,1,-8),100.0),0,0);
    result[25] = vec4<f32>(ray_box(vec3<f32>(3,0,0),vec3<f32>(0,0,-1),vec3<f32>(-1,-1,-12),vec3<f32>(1,1,-8),100.0),0,0);
    var height: FogUniforms;
    height.fog_density = 0.1; height.fog_mode = 1u; height.fog_height_falloff = 0.5;
    result[26] = vec4<f32>(global_optical_depth(height,FLAT,vec3<f32>(0,-10,0),vec3<f32>(0,1,0),20.0,1u),
        global_optical_depth(height,FLAT,vec3<f32>(0,10,0),vec3<f32>(0,-1,0),20.0,1u),
        global_optical_depth(height,FLAT,vec3<f32>(0,2,0),vec3<f32>(1,0,0),20.0,1u),0.0);
    // The same profile over a planet, on its side: heights along +X there.
    let planet = vec4<f32>(0.0, -1000.0, 0.0, 1000.0);
    result[28] = vec4<f32>(global_optical_depth(height,planet,vec3<f32>(990,-1000,0),vec3<f32>(1,0,0),20.0,1u),
        global_optical_depth(height,planet,vec3<f32>(1010,-1000,0),vec3<f32>(-1,0,0),20.0,1u),
        global_optical_depth(height,planet,vec3<f32>(1002,-1000,0),vec3<f32>(0,0,1),20.0,1u),
        density_at(vec3<f32>(1002,-1000,0),height,planet));
    height.fog_height_falloff = 0.0;
    result[27] = vec4<f32>(global_optical_depth(height,FLAT,vec3<f32>(0,-10,0),vec3<f32>(0,1,0),20.0,1u));
}
"#
    );
    let shader = helio_core::shader::module(&device, "fog numerical regressions", &source);
    let pipeline = pipeline(&device, &shader, "probe_numerics");
    let output = buffer(
        &device,
        &[0; 512],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let globals = buffer(
        &device,
        &[0; helio_pass_volumetric_fog::FOG_GLOBALS_BYTES],
        wgpu::BufferUsages::UNIFORM,
    );
    let bg = group(&device, &pipeline, &[(2, &globals), (20, &output)]);
    let mut encoder = device.create_command_encoder(&Default::default());
    run(
        &mut CommandRecorder::from_encoder(&mut encoder),
        &pipeline,
        &bg,
    );
    queue.submit([encoder.finish()]);
    let values = floats(&read(&device, &queue, &output));
    for v in values[..48].as_chunks::<4>().0 {
        let sigma = v[0] as f64;
        let expected = if sigma == 0.0 {
            7.0
        } else {
            -(-sigma * 7.0).exp_m1() / sigma
        };
        near(
            v[1],
            expected as f32,
            (expected.abs() as f32 * 2e-5).max(1e-7),
        );
        near(v[3], 1.0 / (4.0 * std::f32::consts::PI), 1e-6);
        assert!(v.iter().all(|x| x.is_finite()));
    }
    assert_eq!(&values[48..52], &[0.0; 4], "vacuum must reject all history");
    assert_eq!(
        &values[52..56],
        &[0.0, 0.0, 0.0, 1.0],
        "lights off must remain black"
    );
    // Lighting changes blend rather than reject: jittered samples differ by
    // design (across shaft edges by 100%), and rejecting them showed raw noise.
    for (value, expected) in values[56..60].iter().zip([1.05, 1.05, 1.05, 1.0]) {
        near(*value, expected, 1e-6);
    }
    near(values[60], 1.0005, 1e-6);
    for (i, face) in [0., 1., 2., 3., 4., 5., 0., 3.].iter().enumerate() {
        assert_eq!(values[64 + i * 4], *face);
    }
    assert_eq!(&values[96..98], &[8.0, 12.0]);
    assert_eq!(&values[100..102], &[0.0, 0.0]);
    near(
        values[104],
        0.1 * (10.0 + 2.0 * (1.0 - (-5f32).exp())),
        1e-6,
    );
    near(values[105], values[104], 1e-6);
    near(values[106], 2.0 * (-1f32).exp(), 1e-6);
    near(values[108], 2.0, 1e-6);
    // Over a planet: altitude above its surface, up away from its centre.
    for i in 0..3 {
        near(values[112 + i], values[104 + i], 1e-5);
    }
    near(values[115], 0.1 * (-1f32).exp(), 1e-6);
}

/// A froxel's points lie where the grid has them: a point on a column's ray at
/// a view depth projects back to the column's place in the unjittered screen
/// and to that depth, at the centre and at the corners, with a jittered camera.
#[test]
fn a_point_on_a_columns_ray_projects_to_the_column_at_its_depth() {
    let (device, queue) = gpu();
    let source = format!(
        "{}\n{}",
        helio_pass_volumetric_fog::shader_source(),
        r#"
@group(0) @binding(20) var<storage, read_write> result: array<vec4<f32>, 32>;
@compute @workgroup_size(1) fn probe_columns() {
    for (var i = 0u; i < 32u; i++) {
        let uv = vec2<f32>(f32(i & 3u), f32((i >> 2u) & 3u)) / 3.0;
        result[i] = vec4<f32>(froxel_ray_at(froxel_ray(uv), select(3.0, 200.0, i >= 16u)), 1.0);
    }
}
"#
    );
    let shader = helio_core::shader::module(&device, "fog columns", &source);
    let pipeline = pipeline(&device, &shader, "probe_columns");
    let output = buffer(
        &device,
        &[0; 512],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let position = glam::Vec3::new(12.0, 3.0, -7.0);
    let view = glam::camera::rh::view::look_at_mat4(
        position,
        position + glam::Vec3::new(0.4, -0.2, -1.0),
        glam::Vec3::Y,
    );
    let proj = helio_core::depth::perspective(1.0, 16.0 / 9.0, 0.1);
    let jitter = glam::Vec2::new(0.01, -0.02);
    let jittered = glam::Mat4::from_translation(jitter.extend(0.0)) * proj;
    let camera = GpuCameraUniforms::new(
        view,
        jittered,
        position,
        0.1,
        1000.0,
        0,
        jitter.to_array(),
        jittered * view,
    );
    let cameras = buffer(
        &device,
        bytemuck::cast_slice(&[camera, camera]),
        wgpu::BufferUsages::STORAGE,
    );
    let bg = group(&device, &pipeline, &[(0, &cameras), (20, &output)]);
    let mut encoder = device.create_command_encoder(&Default::default());
    run(
        &mut CommandRecorder::from_encoder(&mut encoder),
        &pipeline,
        &bg,
    );
    queue.submit([encoder.finish()]);
    let points = floats(&read(&device, &queue, &output));
    for (i, point) in points.as_chunks::<4>().0.iter().enumerate() {
        let clip = proj * view * glam::Vec4::from_array(*point);
        let depth = if i >= 16 { 200.0 } else { 3.0 };
        near(clip.w, depth, depth * 1e-4);
        near(clip.x / clip.w * 0.5 + 0.5, (i & 3) as f32 / 3.0, 1e-4);
        near(
            0.5 - clip.y / clip.w * 0.5,
            ((i >> 2) & 3) as f32 / 3.0,
            1e-4,
        );
    }
}

struct Scene {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    frame: u64,
}
impl SceneInput for Scene {
    fn world_origin(&self) -> glam::DVec3 {
        glam::DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }
    fn camera(&self) -> &wgpu::Buffer {
        &self.camera
    }
    fn camera_data(&self) -> &GpuCameraUniforms {
        &self.data
    }
    fn camera_generation(&self) -> u64 {
        0
    }
    fn frame_count(&self) -> u64 {
        self.frame
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.projection
    }
}
fn scene(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Scene {
    let projection = helio_core::depth::perspective(1.0, 16.0 / 9.0, 0.1);
    let mut data = GpuCameraUniforms::new(
        glam::Mat4::IDENTITY,
        projection,
        glam::Vec3::ZERO,
        0.1,
        100.0,
        0,
        [0.0; 2],
        projection,
    );
    data.jitter_frame[3] = f32::from_bits(42);
    let camera = buffer(
        &device,
        bytemuck::cast_slice(&[data; 2]),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    Scene {
        device,
        queue,
        camera,
        data,
        projection: SceneBufferProjection::empty(),
        frame: 0,
    }
}
fn world(scene: &Scene) -> (pulsar_scenedb::World, pulsar_scenedb::gpu::GpuMirrorHandle) {
    let ctx = pulsar_scenedb::gpu::EngineGpuContext::new(scene.device.clone(), scene.queue.clone());
    let store = pulsar_scenedb::gpu::SceneGpuStore::new(
        &ctx,
        pulsar_scenedb::gpu::SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    let mirror = pulsar_scenedb::gpu::GpuMirrorHandle::new(Arc::new(store), scene.queue.clone());
    let mut world = pulsar_scenedb::World::new();
    world.attach_gpu_mirror(mirror.clone());
    (world, mirror)
}

#[test]
fn native_media_world_space_overlap_transmittance_quality_edits_and_tombstones() {
    let (device, queue) = gpu();
    let scene = scene(device.clone(), queue.clone());
    let (mut world, mirror) = world(&scene);
    for _ in 0..140 {
        world.spawn();
    }
    let global = world.spawn();
    let local = world.spawn();
    let settings = world.spawn();
    let global_value = GlobalFogComponent {
        extinction: 0.1,
        ..Default::default()
    };
    let local_value =
        LocalFogVolumeComponent::from(helio_pass_volumetric_fog::LocalFogVolumeRow::new(
            [-2., -2., -12.],
            [2., 2., -8.],
            helio_pass_volumetric_fog::GlobalFogRow {
                extinction: 0.8,
                albedo: [0.25; 3],
                emission: [0.1, 0.2, 0.3],
                ..Default::default()
            },
        ));
    let mut settings_value = VolumetricFogSettingsComponent {
        view_id: 42,
        max_distance: 40.,
        ..Default::default()
    };
    world.insert(global, global_value);
    world.insert(local, local_value);
    world.insert(settings, settings_value);
    let shader = helio_core::shader::module(
        &device,
        "native medium probes",
        &format!(
            "{}\n{}",
            helio_pass_volumetric_fog::shader_source(),
            r#"
@group(0) @binding(20) var<storage, read_write> probes: array<vec4<f32>, 4>;
@compute @workgroup_size(1) fn probe_native() {
    let a = fog_medium_at(vec3<f32>(0,0,-10), 1000000.0);
    let b = fog_medium_at(vec3<f32>(4,0,-10), -1000000.0);
    probes[0] = vec4<f32>(a.albedo, a.extinction);
    probes[1] = vec4<f32>(a.emissive, b.extinction);
    probes[2] = vec4<f32>(exp(-medium_depth(vec3<f32>(0), vec3<f32>(0,0,-1), 20.0, media_list.light_samples, false)), vec3<f32>(media_list.grid));
    probes[3] = vec4<f32>(fog.fog_max_distance, f32(media_list.history_compatible), f32(media_list.has_medium), f32(media_list.light_samples));
}
"#
        ),
    );
    let resolve = pipeline(&device, &shader, "cs_resolve");
    let classify = pipeline(&device, &shader, "cs_classify");
    let probe = pipeline(&device, &shader, "probe_native");
    let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let fog = buffer(&device, &[0; 64], uniform);
    // FogGlobals: the world origin (hi, lo) and noise phase zero.
    let mut global_bytes = [0u32; helio_pass_volumetric_fog::FOG_GLOBALS_BYTES / 4];
    global_bytes[3] = 0.1f32.to_bits();
    global_bytes[8..12].copy_from_slice(&[192, 108, 128, 1]);
    let globals = buffer(&device, bytemuck::cast_slice(&global_bytes), uniform);
    // One light of the world and one of the space 3.
    let mut room_light = point_light(1.0);
    room_light[15] = 3 << 23;
    let lights = buffer(
        &device,
        bytemuck::cast_slice(&[point_light(1.0), room_light]),
        storage,
    );
    let indices = buffer(&device, &[0; 1920], storage);
    let indirect = buffer(&device, &[0; 40], storage);
    let resolved = buffer(&device, &[0; 64], storage);
    let output = buffer(&device, &[0; 64], storage);
    let no_grids = NoGrids::new(&device);
    let sample = |world: &pulsar_scenedb::World| {
        world.flush_gpu_mirror(&queue);
        let handle = |name| {
            mirror
                .store()
                .resolve_buffer_handle(helio_core::BufferKey::of(name))
                .unwrap()
        };
        let g = handle("global_fog_media");
        let l = handle("local_fog_media");
        let s = handle("volumetric_fog_settings");
        let resolve_bg = group(
            &device,
            &resolve,
            &[
                (0, &scene.camera),
                (2, &globals),
                (12, &indices),
                (15, &l.buffer),
                (16, &s.buffer),
                (18, &resolved),
                (37, &no_grids.weather),
            ],
        );
        let classify_bg = group(
            &device,
            &classify,
            &[
                (1, &fog),
                (2, &globals),
                (3, &lights),
                (12, &indices),
                (13, &indirect),
                (14, &g.buffer),
                (15, &l.buffer),
            ],
        );
        let probe_bg = group_with(
            &device,
            &probe,
            &[
                (1, &fog),
                (2, &globals),
                (12, &indices),
                (14, &g.buffer),
                (15, &l.buffer),
                (20, &output),
            ],
            &no_grids.entries(),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&fog, 0, None);
        run(
            &mut CommandRecorder::from_encoder(&mut encoder),
            &resolve,
            &resolve_bg,
        );
        encoder.copy_buffer_to_buffer(&resolved, 0, &fog, 0, 64);
        run(
            &mut CommandRecorder::from_encoder(&mut encoder),
            &classify,
            &classify_bg,
        );
        run(
            &mut CommandRecorder::from_encoder(&mut encoder),
            &probe,
            &probe_bg,
        );
        queue.submit([encoder.finish()]);
        (
            floats(&read(&device, &queue, &output)),
            read(&device, &queue, &indirect),
        )
    };
    let (v, dispatch) = sample(&world);
    near(v[3], 0.9, 1e-6);
    near(v[0], 1.0 / 3.0, 1e-6);
    near(v[7], 0.1, 1e-6);
    assert_eq!(&v[4..7], &[0.1, 0.2, 0.3]);
    near(v[8], (-5.2f32).exp(), 1e-6);
    assert_eq!(&v[9..12], &[96., 54., 64.]);
    assert_eq!(
        bytemuck::cast_slice::<u8, u32>(&dispatch),
        // inject, cull (12x7x16 clusters, 4x4x4 a group), then integrate over
        // the allocated 192x108 columns, then the resolved range (40 m)
        // published for compositing.
        &[12, 7, 64, 3, 2, 4, 24, 14, 1, 40f32.to_bits()]
    );
    assert_eq!(sample(&world).0[13], 1.0, "unchanged history is reusable");
    settings_value.quality = 1;
    settings_value.history_epoch = 5;
    world.insert(settings, settings_value);
    let v = sample(&world).0;
    assert_eq!(&v[9..12], &[192., 108., 128.]);
    assert_eq!(v[13], 0.0);
    assert_eq!(v[15], 24.0);
    world.remove::<LocalFogVolumeComponent>(local);
    let v = sample(&world).0;
    near(v[3], 0.1, 1e-6);
    near(v[8], (-2f32).exp(), 1e-6);
    world.insert(local, local_value);
    near(sample(&world).0[3], 0.9, 1e-6);
    world.despawn(local);
    world.despawn(global);
    let (v, dispatch) = sample(&world);
    assert_eq!(v[3], 0.0);
    assert_eq!(v[8], 1.0);
    assert_eq!(v[14], 0.0);
    assert_eq!(
        bytemuck::cast_slice::<u8, u32>(&dispatch)[0],
        0,
        "empty scenes skip injection"
    );
    // The medium was live on the previous sample, so that one still integrated
    // back to neutral. Now the grid is neutral: nothing integrates and the
    // range published to compositing is zero, so consumers pass through.
    let dispatch = sample(&world).1;
    let dispatch = bytemuck::cast_slice::<u8, u32>(&dispatch);
    assert_eq!(dispatch[6], 0, "a neutral grid needs no integration");
    assert_eq!(
        f32::from_bits(dispatch[9]),
        0.0,
        "a neutral grid publishes no range"
    );
    world.remove::<VolumetricFogSettingsComponent>(settings);
    assert_eq!(
        sample(&world).0[9],
        96.0,
        "removed settings restore the default tier"
    );

    // A view takes the media and the lights of its own space, and one of every
    // space (0) all media, lit by the world's lights.
    let medium = |space, extinction| helio_pass_volumetric_fog::GlobalFogRow {
        extinction,
        space,
        ..Default::default()
    };
    let spaced = [world.spawn(), world.spawn(), world.spawn()];
    world.insert(spaced[0], GlobalFogComponent::from(medium(0, 0.1)));
    world.insert(spaced[1], GlobalFogComponent::from(medium(3, 0.4)));
    let boxed = helio_pass_volumetric_fog::LocalFogVolumeRow::new(
        [-2., -2., -12.],
        [2., 2., -8.],
        medium(3, 0.8),
    );
    world.insert(spaced[2], LocalFogVolumeComponent::from(boxed));
    for (space, extinction, light) in [
        (None, 1.3, Some(0)),
        (Some(0), 0.1, Some(0)),
        (Some(3), 1.2, Some(1)),
        (Some(5), 0.0, None),
    ] {
        let camera = scene.data.with_coordinate_space(space);
        queue.write_buffer(&scene.camera, 0, bytemuck::cast_slice(&[camera; 2]));
        let v = sample(&world).0;
        near(v[3], extinction, 1e-6);
        assert_eq!(v[14] != 0.0, extinction > 0.0, "{space:?}");
        // `ActiveMedia::light_count` and the first of its lights.
        let list = read(&device, &queue, &indices);
        let list: &[u32] = bytemuck::cast_slice(&list);
        let lit_by = (list[1] == 1).then_some(list[32 + 128]);
        assert_eq!(lit_by, light, "{space:?}");
    }
    queue.write_buffer(&scene.camera, 0, bytemuck::cast_slice(&[scene.data; 2]));
    for entity in spaced {
        world.despawn(entity);
    }
    for _ in 0..66 {
        let entity = world.spawn();
        world.insert(
            entity,
            GlobalFogComponent {
                extinction: 0.001,
                ..Default::default()
            },
        );
    }
    let v = sample(&world).0;
    near(v[3], 0.066, 1e-6);
    near(v[8], (-1.32f32).exp(), 1e-6);
}

fn point_light(shadow_strength: f32) -> [u32; helio_light_api::GPU_LIGHT_BYTES / 4] {
    let mut words = [0u32; helio_light_api::GPU_LIGHT_BYTES / 4];
    words[3] = 20f32.to_bits();
    for value in &mut words[8..12] {
        *value = 1f32.to_bits();
    }
    words[13] = 1;
    words[16] = 1;
    words[17] = 1f32.to_bits();
    words[18] = 1f32.to_bits();
    words[19] = shadow_strength.to_bits();
    words[20] = 1f32.to_bits();
    words
}

/// The groups `cs_classify` asks for reach every cluster of the grid, the
/// ones past the last whole group too, and write none outside it. A light that
/// reaches the whole grid is in each, one that reaches nothing in none.
#[test]
fn every_cluster_of_the_grid_gets_its_lights() {
    let (device, queue) = gpu();
    let scene = scene(device.clone(), queue.clone());
    let shader = helio_core::shader::module(
        &device,
        "cluster coverage",
        &helio_pass_volumetric_fog::shader_source(),
    );
    let classify = pipeline(&device, &shader, "cs_classify");
    let cull = pipeline(&device, &shader, "cs_cull");
    let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let mut fog_words = [0f32; 16];
    fog_words[5] = 40.0; // fog_max_distance
    let fog = buffer(&device, bytemuck::cast_slice(&fog_words), uniform);
    let mut global_words = [0u32; helio_pass_volumetric_fog::FOG_GLOBALS_BYTES / 4];
    global_words[8..12].copy_from_slice(&[192, 108, 128, 1]);
    let globals = buffer(&device, bytemuck::cast_slice(&global_words), uniform);
    let mut everywhere = point_light(0.0);
    everywhere[3] = 1000f32.to_bits();
    let mut nowhere = point_light(0.0);
    nowhere[..4].copy_from_slice(&[1e5f32.to_bits(), 0, 0, 1f32.to_bits()]);
    let lights = buffer(
        &device,
        bytemuck::cast_slice(&[nowhere, everywhere]),
        storage,
    );
    let media = buffer(
        &device,
        bytemuck::bytes_of(&helio_pass_volumetric_fog::GlobalFogRow {
            extinction: 0.1,
            ..Default::default()
        }),
        storage,
    );
    let local = buffer(
        &device,
        &[0; std::mem::size_of::<helio_pass_volumetric_fog::LocalFogVolumeRow>()],
        storage,
    );
    const CLUSTER_WORDS: usize = 65;
    const UNTOUCHED: u32 = 0xdead_beef;
    // Standard, high, and grids that fill no group evenly.
    for grid in [[96u32, 54, 64], [160, 90, 96], [192, 108, 128], [72, 8, 20]] {
        let [x, y, z] = [
            grid[0].div_ceil(8),
            grid[1].div_ceil(8),
            grid[2].div_ceil(4),
        ];
        let count = (x * y * z) as usize;
        let mut list = [0u32; 480];
        list[8..11].copy_from_slice(&grid); // ActiveMedia::grid
        list[11] = 1; // render_enabled
        let list = buffer(&device, bytemuck::cast_slice(&list), storage);
        let clusters = buffer(
            &device,
            bytemuck::cast_slice(&vec![UNTOUCHED; (count + 64) * CLUSTER_WORDS]),
            storage,
        );
        let indirect = buffer(&device, &[0; 40], storage | wgpu::BufferUsages::INDIRECT);
        let classify_bg = group(
            &device,
            &classify,
            &[
                (1, &fog),
                (2, &globals),
                (3, &lights),
                (12, &list),
                (13, &indirect),
                (14, &media),
                (15, &local),
            ],
        );
        let cull_bg = group(
            &device,
            &cull,
            &[
                (0, &scene.camera),
                (1, &fog),
                (3, &lights),
                (12, &list),
                (19, &clusters),
            ],
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        run(
            &mut CommandRecorder::from_encoder(&mut encoder),
            &classify,
            &classify_bg,
        );
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&cull);
            pass.set_bind_group(0, &cull_bg, &[]);
            pass.dispatch_workgroups_indirect(&indirect, 12);
        }
        queue.submit([encoder.finish()]);
        let bytes = read(&device, &queue, &clusters);
        let words = bytemuck::cast_slice::<u8, u32>(&bytes);
        for (i, cluster) in words.chunks_exact(CLUSTER_WORDS).enumerate() {
            let want = if i < count {
                [1, 1] // one light, row 1
            } else {
                [UNTOUCHED; 2]
            };
            assert_eq!(cluster[..2], want, "grid {grid:?}, cluster {i} of {count}");
        }
    }
}

#[test]
fn point_shadow_cube_matches_real_matrix_producer_and_shadow_strength_adapter() {
    let (device, queue) = gpu();
    let scene = scene(device.clone(), queue.clone());
    let storage = wgpu::BufferUsages::STORAGE;
    let lights = buffer(
        &device,
        bytemuck::cast_slice(&[point_light(1.), point_light(0.), point_light(0.5)]),
        storage,
    );
    let matrices = buffer(&device, &[0; 576], storage);
    // Use the real shadow producer's math, including its handedness and face order.
    let producer = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("real point shadow matrices"),
        source: wgpu::ShaderSource::Wgsl(helio_core::shader::resolve_with(&format!("{}\n{}",include_str!("../../../lights/feature/shadows/shaders/shadow_matrices.wgsl"),
            "@compute @workgroup_size(1) fn test_point_matrices() { compute_point_light_matrices(0u, vec3f(0), 20.0); }"), &[helio_light_api::LIGHT_LIST_SNIPPET, helio_light_api::SHADOW_ATLAS_SNIPPET]).into_owned().into()) });
    let producer = pipeline(&device, &producer, "test_point_matrices");
    let producer_bg = group(&device, &producer, &[(0, &lights), (1, &matrices)]);
    let shader = helio_core::shader::module(
        &device,
        "point cube visibility test",
        &format!(
            "{}\n{}",
            helio_pass_volumetric_fog::shader_source(),
            r#"
@group(0) @binding(40) var<storage, read_write> probes: array<vec4<f32>, 6>;
@compute @workgroup_size(1) fn probe_point_shadow() {
    let points = array<vec3<f32>,6>(vec3<f32>(2,0,0),vec3<f32>(-2,0,0),vec3<f32>(0,2,0),vec3<f32>(0,-2,0),vec3<f32>(0,0,2),vec3<f32>(0,0,-2));
    for (var i = 0u; i < 6u; i++) {
        let p = points[i];
        look_around(p, vec3<f32>(1.0), 0.0, normalize(p));
        probes[i] = vec4<f32>(shaft_visibility(0u,p).x,inscatter_from_light(0u,p,normalize(p),0.0).x,
            inscatter_from_light(1u,p,normalize(p),0.0).x,inscatter_from_light(2u,p,normalize(p),0.0).x);
    }
}
"#
        ),
    );
    let probe = pipeline(&device, &shader, "probe_point_shadow");
    let atlas = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = atlas.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });

    let globals = buffer(
        &device,
        &[0; helio_pass_volumetric_fog::FOG_GLOBALS_BYTES],
        wgpu::BufferUsages::UNIFORM,
    );
    let indices = buffer(&device, &[0; 1920], storage);
    let global = buffer(
        &device,
        &[0; std::mem::size_of::<GlobalFogComponent>()],
        storage,
    );
    let local = buffer(
        &device,
        &[0; std::mem::size_of::<LocalFogVolumeComponent>()],
        storage,
    );
    let output = buffer(&device, &[0; 96], storage | wgpu::BufferUsages::COPY_SRC);
    let mut entries: Vec<_> = [
        (0, &scene.camera),
        (2, &globals),
        (3, &lights),
        (4, &matrices),
        (12, &indices),
        (14, &global),
        (15, &local),
        (40, &output),
    ]
    .iter()
    .map(|(binding, b)| wgpu::BindGroupEntry {
        binding: *binding,
        resource: b.as_entire_binding(),
    })
    .collect();
    entries.push(wgpu::BindGroupEntry {
        binding: 5,
        resource: wgpu::BindingResource::TextureView(&view),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 6,
        resource: wgpu::BindingResource::Sampler(&sampler),
    });
    // The same atlas stands in for the static casters (min of equal maps), and a
    // zeroed transmittance layer means no glass.
    let glass = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let glass_view = glass.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    // The glass lookup loads texels, so the probe binds no sampler for it.
    entries.push(wgpu::BindGroupEntry {
        binding: 20,
        resource: wgpu::BindingResource::TextureView(&view),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 21,
        resource: wgpu::BindingResource::TextureView(&glass_view),
    });
    let no_grids = NoGrids::new(&device);
    entries.extend(no_grids.entries());
    // No terrain's sun occlusion: an empty atlas, a frame of none, no pages.
    let no_occlusion = device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: helio_light_api::SUN_OCCLUSION_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let no_frame = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: helio_light_api::SUN_OCCLUSION_FRAME_BYTES,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let no_pages = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 22,
        resource: wgpu::BindingResource::TextureView(&no_occlusion),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 23,
        resource: no_frame.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 26,
        resource: no_pages.as_entire_binding(),
    });
    // No sun transmittance (no clouds).
    let no_clouds = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("No sun transmittance"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: helio_frame_api::lighting::sun_transmittance::FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let no_cloud_frame = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("No sun transmittance frame"),
        size: helio_frame_api::lighting::sun_transmittance::FRAME_BYTES,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 24,
        resource: wgpu::BindingResource::TextureView(&no_clouds),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 25,
        resource: no_cloud_frame.as_entire_binding(),
    });
    // No atmosphere: a zeroed sky frame.
    let no_sky = buffer(
        &device,
        &[0; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize],
        wgpu::BufferUsages::UNIFORM,
    );
    entries.push(wgpu::BindGroupEntry {
        binding: 29,
        resource: no_sky.as_entire_binding(),
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    run(
        &mut CommandRecorder::from_encoder(&mut encoder),
        &producer,
        &producer_bg,
    );
    for face in 0..6 {
        let face_view = atlas.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: face,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &face_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear((face % 2) as f32),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    run(
        &mut CommandRecorder::from_encoder(&mut encoder),
        &probe,
        &bg,
    );
    queue.submit([encoder.finish()]);
    let values = floats(&read(&device, &queue, &output));
    for (face, v) in values.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(
            v[0],
            (face % 2) as f32,
            "cube face {face} must use its own layer"
        );
        assert!(v[2] > 0.0, "shadow opt-out retains illumination");
        near(v[1], v[2] * v[0], 1e-6);
        near(v[3], v[2] * (0.5 + 0.5 * v[0]), 1e-6);
    }
}

#[derive(Clone, Copy)]
struct ShadowProducerPorts {
    atlas: Port<Texture>,
    matrices: Port<Buffer>,
}

impl Ports for ShadowProducerPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            atlas: io.publish("shadow_atlas", helio_light_api::SHADOW_ATLAS),
            matrices: io.publish("shadow_matrices", helio_light_api::SHADOW_MATRICES),
        }
    }
}

// Raster clears stand in for a blocker covering each cube face. Changing them
// every frame exercises the graphics-producer -> fog-consumer graph dependency.
struct ShadowProducer {
    decls: Vec<PortDecl>,
    io: ShadowProducerPorts,
    atlas: wgpu::Texture,
    view: wgpu::TextureView,
    matrices: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    /// The depth every face is cleared to, as bits; the test moves the
    /// blocker through it.
    clear_depth: Arc<std::sync::atomic::AtomicU32>,
}
impl ShadowProducer {
    /// Of the first of `lights`, which is at `at` and reaches `range`.
    fn new(device: &wgpu::Device, lights: &wgpu::Buffer, at: glam::Vec3, range: f32) -> Self {
        let [x, y, z] = at.to_array();
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fog test current shadows"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = atlas.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let matrices = buffer(device, &[0; 576], wgpu::BufferUsages::STORAGE);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None, source: wgpu::ShaderSource::Wgsl(helio_core::shader::resolve_with(&format!("{}
@compute @workgroup_size(1) fn test_matrices() {{ compute_point_light_matrices(0u, vec3f({x}, {y}, {z}), f32({range})); }}",
                include_str!("../../../lights/feature/shadows/shaders/shadow_matrices.wgsl")), &[helio_light_api::LIGHT_LIST_SNIPPET, helio_light_api::SHADOW_ATLAS_SNIPPET]).into_owned().into()),
        });
        let pipeline = pipeline(device, &shader, "test_matrices");
        let bg = group(device, &pipeline, &[(0, lights), (1, &matrices)]);
        let (decls, io) = ShadowProducerPorts::declared(Vec::new());
        Self {
            decls,
            io,
            atlas,
            view,
            matrices,
            pipeline,
            bg,
            clear_depth: Default::default(),
        }
    }
}
impl helio_core::RenderPass for ShadowProducer {
    fn name(&self) -> &'static str {
        "FogTestShadowProducer"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut helio_core::PassIo<'_>) {
        ports.publish_view(self.io.atlas, &self.view);
        ports.publish_buffer(self.io.matrices, &self.matrices);
    }
    fn execute(&mut self, ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        let mut cmds = ctx.graphics_cmds();
        run(&mut cmds, &self.pipeline, &self.bg);
        for layer in 0..6 {
            let view = self.atlas.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let _pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(f32::from_bits(
                            self.clear_depth.load(std::sync::atomic::Ordering::Relaxed),
                        )),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        Ok(())
    }
}

#[test]
fn production_graph_native_fog_black_without_lights_emission_and_disable_clear_history() {
    let (device, queue) = gpu();
    let mut scene = scene(device.clone(), queue.clone());
    let (mut world, mirror) = world(&scene);
    let entity = world.spawn();
    let settings = world.spawn();
    let mut medium = GlobalFogComponent {
        extinction: 0.1,
        ..Default::default()
    };
    world.insert(entity, medium);
    world.insert(
        settings,
        VolumetricFogSettingsComponent {
            max_distance: 20.,
            ..Default::default()
        },
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var fog: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>, 2>;
@compute @workgroup_size(1) fn main() {
    let size = textureDimensions(fog);
    result[0] = textureLoad(fog, vec3<i32>(vec2<i32>(size.xy / 2u), i32(size.z - 1u)), 0);
    result[1] = textureLoad(fog, vec3<i32>(0), 0);
}
"#
            .into(),
        ),
    });
    let output = buffer(
        &device,
        &[0; 32],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );
    let lights = buffer(
        &device,
        &[0; helio_light_api::GPU_LIGHT_BYTES * 270],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let mut graph = helio_core::RenderGraph::new_with_external_device(&device, &queue);
    let producer = ShadowProducer::new(&device, &lights, glam::Vec3::ZERO, 20.0);
    let blocker = producer.clear_depth.clone();
    graph.add_pass(Box::new(producer));
    graph.add_pass(Box::new(VolumetricFogPass::new(&device)));
    graph.add_pass(Box::new(ReadFog::new(
        pipeline(&device, &shader, "main"),
        output.clone(),
    )));
    graph.lock(160, 90);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 160,
            height: 90,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target = target.create_view(&Default::default());
    let sample = |world: &pulsar_scenedb::World,
                  scene: &mut Scene,
                  graph: &mut helio_core::RenderGraph| {
        world.flush_gpu_mirror(&queue);
        let handles = mirror
            .store()
            .buffer_registry()
            .keys()
            .into_iter()
            .filter_map(|key| {
                mirror
                    .store()
                    .resolve_buffer_handle(key)
                    .map(|handle| (key, handle))
            });
        scene.projection = SceneBufferProjection::from_handles(handles.chain(std::iter::once((
            helio_core::BufferKey::of(helio_light_api::LIGHT_LIST),
            helio_core::BufferHandle {
                buffer: lights.clone(),
                epoch: 0,
                row_bytes: helio_light_api::GPU_LIGHT_BYTES as u64,
                content_generation: scene.frame,
            },
        ))));
        scene.frame += 1;
        graph.execute(scene, &target, &target).unwrap();
        floats(&read(&device, &queue, &output))
    };
    let v = sample(&world, &mut scene, &mut graph);
    assert_eq!(&v[..3], &[0.0; 3], "no arbitrary ambient radiance");
    near(v[3], (-0.1f32 * (20.0 - 0.5)).exp(), 0.001);
    medium.emission = [1., 0.5, 0.25];
    world.insert(entity, medium);
    let v = sample(&world, &mut scene, &mut graph);
    near(v[0], (1.0 - (-0.1f32 * 19.5).exp()) / 0.1, 0.04);
    near(v[1], v[0] * 0.5, 0.01);
    medium.extinction = 0.0;
    world.insert(entity, medium);
    near(sample(&world, &mut scene, &mut graph)[0], 19.5, 0.04);
    // What the weather changes fades in; another medium shows at once.
    medium.drifts = 7;
    world.insert(entity, medium);
    near(sample(&world, &mut scene, &mut graph)[0], 19.5, 0.04);
    medium.emission[0] = 0.5;
    world.insert(entity, medium);
    let v = sample(&world, &mut scene, &mut graph)[0];
    assert!((17.0..19.4).contains(&v), "{v} is no step of a blend");
    medium.drifts = 8;
    world.insert(entity, medium);
    near(sample(&world, &mut scene, &mut graph)[0], 9.75, 0.04);
    world.despawn(entity);
    let v = sample(&world, &mut scene, &mut graph);
    assert_eq!(
        &v[..4],
        &[0., 0., 0., 1.],
        "removal must clear even previously luminous fog"
    );
    assert_eq!(&v[4..8], &[0., 0., 0., 1.]);
    let entity = world.spawn();
    medium.emission = [0.; 3];
    medium.extinction = 0.1;
    world.insert(entity, medium);
    let one = point_light(0.);
    queue.write_buffer(&lights, 0, bytemuck::cast_slice(&one));
    scene.frame = 0; // Hold the stochastic sample fixed for the linearity check.
    let one_light = sample(&world, &mut scene, &mut graph)[0];
    assert!(one_light > 0.0);
    // 66 overlapping lights overflow a cluster; 270 also overflow the global
    // compact list. Neither is allowed to truncate contributions.
    for count in [66usize, 270] {
        queue.write_buffer(&lights, 0, bytemuck::cast_slice(&vec![one; count]));
        scene.frame = 0;
        let lit = sample(&world, &mut scene, &mut graph)[0];
        near(
            lit,
            one_light * count as f32,
            one_light * count as f32 * 0.015,
        );
    }
    queue.write_buffer(&lights, 0, &[0; helio_light_api::GPU_LIGHT_BYTES * 270]);
    assert_eq!(
        sample(&world, &mut scene, &mut graph)[0],
        0.0,
        "light removal clears radiance history immediately"
    );
    queue.write_buffer(&lights, 0, bytemuck::cast_slice(&point_light(1.0)));
    assert_eq!(
        sample(&world, &mut scene, &mut graph)[0],
        0.0,
        "current blocker must shadow the fog"
    );
    blocker.store(1.0f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
    let unblocked = sample(&world, &mut scene, &mut graph);
    assert!(
        unblocked[0] > 0.0,
        "removing a blocker must light fog this frame: {unblocked:?}"
    );
    blocker.store(0.0f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        sample(&world, &mut scene, &mut graph)[0],
        0.0,
        "new blocker must reject old lit history this frame"
    );
    world.insert(
        settings,
        VolumetricFogSettingsComponent {
            enabled: 0,
            ..Default::default()
        },
    );
    assert_eq!(
        &sample(&world, &mut scene, &mut graph)[..4],
        &[0., 0., 0., 1.],
        "disabled quality settings produce vacuum"
    );
}

/// Uniform fog lit by one off-axis point light is a smooth field: the radiance
/// each depth slice adds along a column must vary smoothly with depth. A dark
/// stripe per slice (quadrature, history or resampling error) shows up as a
/// dip in this series, so the test measures its relative roughness.
#[test]
fn uniform_fog_scattering_is_smooth_across_depth_slices() {
    smooth_case(false);
}

#[test]
fn local_fog_volume_scattering_is_smooth_across_depth_slices() {
    smooth_case(true);
}

fn smooth_case(local: bool) {
    let (device, queue) = gpu();
    let mut scene = scene(device.clone(), queue.clone());
    let (mut world, mirror) = world(&scene);
    let entity = world.spawn();
    let settings = world.spawn();
    if local {
        world.insert(
            entity,
            LocalFogVolumeComponent::from(helio_pass_volumetric_fog::LocalFogVolumeRow::new(
                [-9., -9., -40.],
                [9., 9., -6.],
                helio_pass_volumetric_fog::GlobalFogRow {
                    extinction: 0.15,
                    ..Default::default()
                },
            )),
        );
    } else {
        world.insert(
            entity,
            GlobalFogComponent {
                extinction: 0.02,
                ..Default::default()
            },
        );
    }
    world.insert(
        settings,
        VolumetricFogSettingsComponent {
            max_distance: 100.,
            ..Default::default()
        },
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var fog: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>, 1024>;
@compute @workgroup_size(1) fn main() {
    let size = textureDimensions(fog);
    for (var c = 0u; c < 4u; c++) {
        let xy = vec2<u32>(size.x * (c + 1u) / 8u, size.y * (c + 2u) / 8u);
        for (var z = 0u; z < min(size.z, 256u); z++) {
            result[c * 256u + z] = textureLoad(fog, vec3<i32>(vec2<i32>(xy), i32(z)), 0);
        }
    }
}
"#
            .into(),
        ),
    });
    let output = buffer(
        &device,
        &[0; 16 * 1024],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let mut light = point_light(0.);
    for (word, value) in light[..3].iter_mut().zip([6.0f32, 3.0, -12.0]) {
        *word = value.to_bits();
    }
    light[3] = 80f32.to_bits();
    light[11] = 2000f32.to_bits();
    let lights = buffer(
        &device,
        bytemuck::cast_slice(&light),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let mut graph = helio_core::RenderGraph::new_with_external_device(&device, &queue);
    graph.add_pass(Box::new(VolumetricFogPass::new(&device)));
    graph.add_pass(Box::new(ReadFog::new(
        pipeline(&device, &shader, "main"),
        output.clone(),
    )));
    graph.lock(1280, 720);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1280,
            height: 720,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target = target.create_view(&Default::default());
    let mut columns = Vec::new();
    for _ in 0..6 {
        world.flush_gpu_mirror(&queue);
        let handles = mirror
            .store()
            .buffer_registry()
            .keys()
            .into_iter()
            .filter_map(|key| {
                mirror
                    .store()
                    .resolve_buffer_handle(key)
                    .map(|handle| (key, handle))
            });
        scene.projection = SceneBufferProjection::from_handles(handles.chain(std::iter::once((
            helio_core::BufferKey::of(helio_light_api::LIGHT_LIST),
            helio_core::BufferHandle {
                buffer: lights.clone(),
                epoch: 0,
                row_bytes: helio_light_api::GPU_LIGHT_BYTES as u64,
                content_generation: scene.frame,
            },
        ))));
        scene.frame += 1;
        graph.execute(&scene, &target, &target).unwrap();
        columns = floats(&read(&device, &queue, &output));
    }
    let mut worst = 0.0f32;
    for c in 0..4 {
        let col = &columns[c * 256 * 4..(c + 1) * 256 * 4];
        let depth_slices = col.chunks(4).take_while(|t| t[3] > 0.0).count();
        let delta: Vec<f32> = (1..depth_slices)
            .map(|z| col[z * 4] - col[(z - 1) * 4])
            .collect();
        let series: Vec<String> = delta.iter().map(|d| format!("{d:.4}")).collect();
        eprintln!(
            "column {c}: slices {depth_slices}\n  d = [{}]",
            series.join(", ")
        );
        for z in 1..delta.len().saturating_sub(1) {
            let mean = 0.5 * (delta[z - 1] + delta[z + 1]);
            // Each increment is off by up to one step of the half-float running
            // sum: below ten of those its roughness is the format's.
            let steps = 10.0 * (col[(z + 1) * 4].log2().floor() - 10.0).exp2();
            let judged = steps.max(4e-3);
            // The volume has hard faces; only judge slices wholly inside it.
            if delta[z - 1] > judged && delta[z] > judged && delta[z + 1] > judged {
                let rough = (delta[z] - mean).abs() / delta[z];
                if rough > worst {
                    worst = rough;
                }
            }
        }
    }
    eprintln!("worst relative roughness {worst}");
    assert!(
        columns[127 * 4] > 1e-3,
        "fog must be lit for the measurement to mean anything"
    );
    assert!(
        worst < 0.2,
        "per-slice scattering is not smooth: worst relative roughness {worst}"
    );
}

/// Renders `poses` (camera positions looking down -Z, previous-frame matrices
/// supplied correctly) and returns the four sampled columns of the last frame.
fn render_columns(poses: &[glam::Vec3], jitter: bool, half: f32) -> Vec<f32> {
    let row = helio_pass_volumetric_fog::LocalFogVolumeRow::new(
        [-half, -half, -60.],
        [half, half, -6.],
        helio_pass_volumetric_fog::GlobalFogRow {
            extinction: 0.15,
            ..Default::default()
        },
    );
    render_volume(poses, jitter, &[row], Vec::new(), None, None)
}

/// Where the lamp of `render_volume` is, and how far it reaches.
const LAMP: glam::Vec3 = glam::Vec3::new(6.0, 3.0, -20.0);
const LAMP_RANGE: f32 = 80.0;

/// The columns of the frame's medium, or, of a medium given at points (`live`),
/// 32 by 32 pixels of its layer. `apart`: seconds from each frame to the next,
/// and each is drawn without what was before it. `walls`: how far from the lamp
/// the walls of the room it stands in are, on all six sides.
fn render_volume(
    poses: &[glam::Vec3],
    jitter: bool,
    rows: &[helio_pass_volumetric_fog::LocalFogVolumeRow],
    live: Vec<PlacedMedium>,
    apart: Option<f32>,
    walls: Option<f32>,
) -> Vec<f32> {
    let live = (!live.is_empty()).then(|| Arc::new(live));
    let (device, queue) = gpu();
    let mut scene = scene(device.clone(), queue.clone());
    let (mut world, mirror) = world(&scene);
    let settings = world.spawn();
    for row in rows {
        let entity = world.spawn();
        world.insert(entity, LocalFogVolumeComponent::from(*row));
    }
    world.insert(
        settings,
        VolumetricFogSettingsComponent {
            max_distance: 100.,
            temporal_blend: match apart {
                Some(_) => 1.0,
                None => VolumetricFogSettingsComponent::default().temporal_blend,
            },
            ..Default::default()
        },
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            if live.is_some() {
                r#"
@group(0) @binding(0) var layer: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>, 1024>;
@compute @workgroup_size(1) fn main() {
    let size = textureDimensions(layer);
    for (var i = 0u; i < 1024u; i++) {
        // The first are where the four columns are.
        var uv = vec2<f32>(vec2<u32>(i % 32u, i / 32u)) / 32.0;
        if i < 4u { uv = (vec2<f32>(24.0, 13.5) * vec2<f32>(vec2<u32>(i + 1u, i + 2u)) + 0.5) / vec2<f32>(192.0, 108.0); }
        let seen = textureLoad(layer, vec2<u32>(uv * vec2<f32>(size)), 0);
        result[i] = vec4<f32>(seen.rgb, 1.0 - seen.a);
    }
}
"#
            } else {
                r#"
@group(0) @binding(0) var fog: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>, 1024>;
@compute @workgroup_size(1) fn main() {
    let size = textureDimensions(fog);
    for (var c = 0u; c < 4u; c++) {
        let xy = vec2<u32>(size.x * (c + 1u) / 8u, size.y * (c + 2u) / 8u);
        for (var z = 0u; z < min(size.z, 256u); z++) {
            result[c * 256u + z] = textureLoad(fog, vec3<i32>(vec2<i32>(xy), i32(z)), 0);
        }
    }
}
"#
            }
            .into(),
        ),
    });
    let output = buffer(
        &device,
        &[0; 16 * 1024],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let mut light = point_light(if walls.is_some() { 1.0 } else { 0.0 });
    for (word, value) in light[..3].iter_mut().zip(LAMP.to_array()) {
        *word = value.to_bits();
    }
    light[3] = LAMP_RANGE.to_bits();
    light[11] = 2000f32.to_bits();
    let lights = buffer(
        &device,
        bytemuck::cast_slice(&light),
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let mut graph = helio_core::RenderGraph::new_with_external_device(&device, &queue);
    if let Some(walls) = walls {
        let shadows = ShadowProducer::new(&device, &lights, LAMP, LAMP_RANGE);
        // As `compute_point_light_matrices` has the depth of what is `walls` away.
        let (near, far) = (0.05, LAMP_RANGE * 2.5);
        let depth: f32 = far * (walls - near) / (walls * (far - near));
        shadows
            .clear_depth
            .store(depth.to_bits(), std::sync::atomic::Ordering::Relaxed);
        graph.add_pass(Box::new(shadows));
    }
    graph.add_pass(Box::new(VolumetricFogPass::new(&device)));
    let read_fog = ReadFog::new(pipeline(&device, &shader, "main"), output.clone());
    graph.add_pass(Box::new(match live {
        Some(_) => read_fog.layer(),
        None => read_fog,
    }));
    graph.lock(1278, 720);
    graph.set_delta_time(apart.unwrap_or(0.0));
    let target = |format| {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1278,
                height: 720,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        texture.create_view(&Default::default())
    };
    // Nothing stands behind the medium: a new texture's depth is the farthest.
    let (target, depth) = (
        target(wgpu::TextureFormat::Rgba16Float),
        target(wgpu::TextureFormat::Depth32Float),
    );
    let base_proj = helio_core::depth::perspective(1.0, 16.0 / 9.0, 0.1);
    let jitter_of = |frame: usize| -> [f32; 2] {
        if !jitter {
            return [0.0; 2];
        }
        let j = helio_core::temporal::r1_r2_jitter(frame as u64);
        [j[0] * 2.0 / 1278.0, j[1] * 2.0 / 720.0]
    };
    let jittered = |frame: usize| {
        let j = jitter_of(frame);
        glam::Mat4::from_translation(glam::Vec3::new(j[0], j[1], 0.0)) * base_proj
    };
    let mut previous = jittered(0) * glam::Mat4::from_translation(-poses[0]);
    let mut columns = Vec::new();
    for (frame, pos) in poses.iter().enumerate() {
        let view = glam::Mat4::from_translation(-*pos);
        let proj = jittered(frame + 1);
        scene.data = GpuCameraUniforms::new(
            view,
            proj,
            *pos,
            0.1,
            100.0,
            frame as u32,
            jitter_of(frame + 1),
            previous,
        );
        scene.data.jitter_frame[3] = f32::from_bits(42);
        queue.write_buffer(&scene.camera, 0, bytemuck::cast_slice(&[scene.data; 2]));
        previous = proj * view;
        world.flush_gpu_mirror(&queue);
        let handles = mirror
            .store()
            .buffer_registry()
            .keys()
            .into_iter()
            .filter_map(|key| {
                mirror
                    .store()
                    .resolve_buffer_handle(key)
                    .map(|handle| (key, handle))
            });
        scene.projection = SceneBufferProjection::from_handles(handles.chain(std::iter::once((
            helio_core::BufferKey::of(helio_light_api::LIGHT_LIST),
            helio_core::BufferHandle {
                buffer: lights.clone(),
                epoch: 0,
                row_bytes: helio_light_api::GPU_LIGHT_BYTES as u64,
                content_generation: scene.frame,
            },
        ))));
        if let Some(live) = &live {
            let mut payloads = helio_core::ScenePayloads::default();
            payloads.insert(&LIVE_MEDIA, live.clone());
            scene.projection.set_payloads(payloads);
        }
        scene.frame += 1;
        graph.execute(&scene, &target, &depth).unwrap();
        columns = floats(&read(&device, &queue, &output));
    }
    columns
}

/// A lamp in the next room: its light lights the fog between its own walls and
/// none of the fog behind them, whatever the fog's density is.
#[test]
fn light_of_the_next_room_does_not_come_through_the_wall_into_the_fog() {
    const WALLS: f32 = 8.0;
    for extinction in [0.02, 0.15] {
        let row = helio_pass_volumetric_fog::LocalFogVolumeRow::new(
            [-40., -40., -60.],
            [40., 40., -1.],
            helio_pass_volumetric_fog::GlobalFogRow {
                extinction,
                ..Default::default()
            },
        );
        let poses = [glam::Vec3::ZERO; 8];
        let [open, closed] = [None, Some(WALLS)]
            .map(|walls| render_volume(&poses, false, &[row], Vec::new(), None, walls));
        // The light gathered by where a column is `depth` metres from the eye.
        let slice = |depth: f32| (128.0 * (depth / 0.5).ln() / 200.0f32.ln()) as usize;
        let gathered =
            |of: &[f32], column: usize, depth: f32| of[(column * 256 + slice(depth)) * 4];
        for column in 0..3 {
            assert!(gathered(&open, column, 90.0) > 0.1, "nothing to keep out");
            let through = gathered(&closed, column, 90.0);
            assert_eq!(
                through, 0.0,
                "column {column} passes beside the lamp's room"
            );
        }
        // The last column goes through the room, whose walls it meets 12 and 28
        // metres from the eye.
        assert!(gathered(&open, 3, 11.0) > 0.03);
        assert_eq!(gathered(&closed, 3, 11.0), 0.0, "before the wall");
        let between = |of| gathered(of, 3, 25.0) - gathered(of, 3, 14.0);
        eprintln!(
            "between the walls {} of {}",
            between(&closed),
            between(&open)
        );
        assert!((between(&closed) / between(&open) - 1.0).abs() < 0.02);
        let behind = gathered(&closed, 3, 90.0) - gathered(&closed, 3, 32.0);
        assert_eq!(behind, 0.0, "past the far wall");
    }
}

/// A block whose points are all the same.
fn even_block(at: [u32; 3], scattering: f32, extinction: f32, glow: [f32; 3]) -> MediumBlock {
    let points =
        |colour, fourth| vec![MediumPoint::new(colour, fourth); MediumBlock::POINTS].into();
    MediumBlock {
        at,
        points: points([scattering; 3], extinction),
        glow: Some(points(glow, 0.0)),
        flow: None,
    }
}

/// Smoke given at points looks as the same smoke in a box does, and there is
/// none where it has no blocks: here only the nearer half of the grid, turned
/// upside down.
#[test]
fn smoke_given_at_points_looks_like_a_box_of_it() {
    use helio_pass_volumetric_fog::{GlobalFogRow, LocalFogVolumeRow};
    let glow = [0.02, 0.01, 0.0];
    let medium = |extinction, albedo, emission| GlobalFogRow {
        extinction,
        albedo: [albedo; 3],
        emission,
        ..Default::default()
    };
    let poses = [glam::Vec3::ZERO; 8];
    let boxed = LocalFogVolumeRow::new([-9., -9., -33.], [9., 9., -6.], medium(0.15, 0.6, glow));
    let boxed = render_volume(&poses, false, &[boxed], Vec::new(), None, None);
    let blocks =
        [[0, 0], [1, 0], [0, 1], [1, 1]].map(|[x, y]| even_block([x, y, 0], 0.09, 0.15, glow));
    let placed = PlacedMedium {
        grid: 7,
        position: glam::DVec3::new(0., 0., -33.),
        rotation: glam::DQuat::from_rotation_x(std::f64::consts::PI),
        medium: LiveMedium {
            edges: [[9., 0., 0.], [0., 9., 0.], [0., 0., 27.]],
            side: 2,
            offset: [0; 3],
            blocks: blocks.into(),
        },
    };
    let mut row =
        LocalFogVolumeRow::new([-9., -9., -60.], [9., 9., -6.], medium(1.0, 1.0, [0.0; 3]));
    row.grid = 7;
    let given = render_volume(&poses, false, &[row], vec![placed], None, None);
    // The columns' last slices, and the pixels they are at.
    let column = |c: usize| &boxed[(c * 256 + 127) * 4..][..4];
    let pixel = |c: usize| &given[c * 4..][..4];
    let (mut worst, mut most, mut lit) = (0.0f32, 0.0f32, 0.0f32);
    for c in 0..4 {
        eprintln!("a box {:?}, at points {:?}", column(c), pixel(c));
        for (given, boxed) in pixel(c).iter().zip(column(c)) {
            worst = worst.max((given - boxed).abs() / boxed.max(0.05));
        }
        // Blue is the lamp's light alone, red has the glow too.
        (most, lit) = (most.max(column(c)[0]), lit.max(column(c)[2]));
        assert!(column(c)[3] < 0.5, "the smoke is seen");
    }
    assert!(lit > 0.01 && most > 1.1 * lit, "the smoke is seen");
    assert!(worst < 0.05, "{worst}");
}

/// A camera dollying through fog must converge to what a static camera at the
/// same pose renders. History is only 5% new per frame, so any reprojection
/// error is locked in as a pattern that slides through the medium.
#[test]
fn moving_camera_fog_matches_static_reference() {
    moving_case(false);
}

#[test]
fn moving_camera_fog_with_tsr_jitter_matches_static_reference() {
    moving_case(true);
}

fn moving_case(jitter: bool) {
    let end = glam::Vec3::new(0.0, 0.0, -14.0);
    let moving: Vec<glam::Vec3> = (0..60)
        .map(|i| glam::Vec3::new(0.0, 0.0, -14.0 * i as f32 / 59.0))
        .collect();
    let a = render_columns(&moving, jitter, 9.0);
    let b = render_columns(&[end; 8], false, 9.0);
    let mut worst = (0.0f32, 0usize, 0usize);
    for c in 0..4 {
        let mut line = Vec::new();
        for z in 0..128 {
            let i = (c * 256 + z) * 4;
            let (x, y) = (a[i], b[i]);
            if y > 0.02 {
                let rel = (x - y) / y;
                line.push(format!("{rel:+.2}"));
                if rel.abs() > worst.0 {
                    worst = (rel.abs(), c, z);
                }
            }
        }
        eprintln!("column {c} relative error per slice: [{}]", line.join(", "));
    }
    eprintln!("worst moving-vs-static error {:?}", worst);
    assert!(
        worst.0 < 0.1,
        "moving fog differs from the static reference: {worst:?}"
    );
}

/// A bounded volume farther from the camera than the configured fog range must
/// still render: the grid range grows to hold it instead of cutting it off.
#[test]
fn bounded_volume_beyond_configured_range_is_not_clipped() {
    // Camera 100 m behind the volume's near face: it spans 106..160 m away,
    // entirely past the 100 m range the settings request.
    let columns = render_columns(&[glam::Vec3::new(0.0, 0.0, 100.0); 8], false, 400.0);
    let last = 3 * 256 + 127;
    let (radiance, transmittance) = (columns[last * 4], columns[last * 4 + 3]);
    eprintln!("far volume: radiance {radiance}, transmittance {transmittance}");
    assert!(
        radiance > 1e-3 && transmittance < 0.9,
        "distant volume was clipped by the fog far plane"
    );
}

/// Publishes the light the air holds, the same everywhere.
struct EvenAirLight {
    decls: Vec<PortDecl>,
    port: Port<Texture>,
    view: wgpu::TextureView,
}

#[derive(Clone, Copy)]
struct EvenAirLightPorts(Port<Texture>);

impl Ports for EvenAirLightPorts {
    fn declare(io: &mut Io) -> Self {
        Self(io.publish("air_light", helio_frame_api::air_light::VOLUME))
    }
}

const AIR_LIGHT: [f32; 3] = [0.25, 0.5, 1.0];

impl EvenAirLight {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        use wgpu::util::DeviceExt;
        let halves = AIR_LIGHT.map(|c| ((c.log2() as i32 + 15) as u16) << 10);
        let texel = [halves[0], halves[1], halves[2], 0x3c00];
        let texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("even air light"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: helio_frame_api::air_light::FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&texel),
        );
        let (decls, ports) = EvenAirLightPorts::declared(Vec::new());
        Self {
            decls,
            port: ports.0,
            view: texture.create_view(&Default::default()),
        }
    }
}

impl helio_core::RenderPass for EvenAirLight {
    fn name(&self) -> &'static str {
        "Even air light"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut helio_core::PassIo<'_>) {
        ports.publish_view(self.port, &self.view);
    }
    fn execute(&mut self, _: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// The integrated fog (`rgb` in-scattered, `a` transmittance) of an even
/// medium at the far end of a column, with no light but an even one from all
/// sides ([`AIR_LIGHT`]).
fn fog_under_an_even_light(extinction: f32, albedo: f32, anisotropy: f32) -> [f32; 4] {
    let (device, queue) = gpu();
    let mut scene = scene(device.clone(), queue.clone());
    let (mut world, mirror) = world(&scene);
    let entity = world.spawn();
    world.insert(
        entity,
        GlobalFogComponent {
            extinction,
            albedo: [albedo; 3],
            anisotropy,
            ..Default::default()
        },
    );
    let settings = world.spawn();
    world.insert(
        settings,
        VolumetricFogSettingsComponent {
            max_distance: 100.,
            ..Default::default()
        },
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var fog: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>, 1>;
@compute @workgroup_size(1) fn main() {
    result[0] = textureLoad(fog, vec3<i32>(textureDimensions(fog) / vec3<u32>(2u, 2u, 1u)) - vec3<i32>(0, 0, 1), 0);
}
"#
            .into(),
        ),
    });
    let output = buffer(
        &device,
        &[0; 16],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );
    let mut graph = helio_core::RenderGraph::new_with_external_device(&device, &queue);
    graph.add_pass(Box::new(EvenAirLight::new(&device, &queue)));
    graph.add_pass(Box::new(VolumetricFogPass::new(&device)));
    graph.add_pass(Box::new(ReadFog::new(
        pipeline(&device, &shader, "main"),
        output.clone(),
    )));
    graph.lock(320, 180);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 320,
            height: 180,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target = target.create_view(&Default::default());
    for _ in 0..3 {
        world.flush_gpu_mirror(&queue);
        let handles = mirror
            .store()
            .buffer_registry()
            .keys()
            .into_iter()
            .filter_map(|key| {
                mirror
                    .store()
                    .resolve_buffer_handle(key)
                    .map(|handle| (key, handle))
            });
        scene.projection = SceneBufferProjection::from_handles(handles);
        scene.frame += 1;
        graph.execute(&scene, &target, &target).unwrap();
    }
    floats(&read(&device, &queue, &output)).try_into().unwrap()
}

/// The white furnace: a medium that absorbs nothing, under the same light from
/// all sides, looks like that light wherever it hides what is behind it,
/// whatever its phase function; one of albedo 1/2 like half of it, a thin one
/// as far as it is opaque.
#[test]
fn fog_under_an_even_light_looks_like_that_light() {
    for (extinction, albedo, anisotropy) in [
        (0.2, 1.0, 0.0),
        (0.2, 1.0, 0.8),
        (0.2, 0.5, 0.0),
        (0.005, 1.0, 0.0),
    ] {
        let [r, g, b, transmittance] = fog_under_an_even_light(extinction, albedo, anisotropy);
        for (seen, light) in [r, g, b].into_iter().zip(AIR_LIGHT) {
            let want = light * albedo * (1.0 - transmittance);
            // The grid's halves and its slices' closed-form steps: 1%.
            assert!(
                (seen - want).abs() < 0.01 * light,
                "extinction {extinction}, albedo {albedo}, g {anisotropy}: {seen}, want {want} \
                 (transmittance {transmittance})"
            );
        }
        let depth = 100.0 * extinction;
        assert!(
            transmittance <= (-depth * 0.9f32).exp() + 1e-3,
            "{transmittance} over 100 m of {extinction}"
        );
    }
}

/// Wisps tear a medium given at points apart and leave as much of it. In one
/// that lies still they stay as they are; one that moves carries them along.
#[test]
fn wisps_tear_smoke_apart_and_leave_as_much_of_it() {
    use helio_pass_volumetric_fog::{GlobalFogRow, LocalFogVolumeRow};
    helio_pass_volumetric_fog::wisps::make();
    // `cubes`: where each begins, how many blocks from the middle, and the
    // first of its blocks across that there is and how many there are.
    let smoke_in = |cubes: &[(i32, u32, u32)], frames: usize, speed: f32, torn: f32| {
        let block = |at: [u32; 3]| {
            let flow = MediumPoint::new([0.0, speed, 0.0], torn);
            MediumBlock {
                flow: Some(vec![flow; MediumBlock::POINTS].into()),
                ..even_block(at, 0.09, 0.15, [0.0; 3])
            }
        };
        let medium = GlobalFogRow {
            extinction: 1.0,
            albedo: [1.0; 3],
            ..Default::default()
        };
        let (mut rows, mut live) = (Vec::new(), Vec::new());
        for &(begins, first, count) in cubes {
            let left = 8.0 * begins as f32;
            let mut row = LocalFogVolumeRow::new([left, -8., -24.], [left + 16., 8., -8.], medium);
            row.grid = live.len() as u32 + 1;
            let blocks = (first..first + count).flat_map(|x| [block([x, 0, 1]), block([x, 1, 1])]);
            live.push(PlacedMedium {
                grid: row.grid,
                position: glam::DVec3::new(f64::from(left) + 8., 0., -16.),
                rotation: glam::DQuat::IDENTITY,
                medium: LiveMedium {
                    edges: [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
                    side: 2,
                    offset: [4 + begins, 0, -1],
                    blocks: blocks.collect(),
                },
            });
            rows.push(row);
        }
        let poses = vec![glam::Vec3::ZERO; frames];
        render_volume(&poses, false, &rows, live, Some(0.4), None)
    };
    let smoke = |frames, speed, torn| smoke_in(&[(-1, 0, 2)], frames, speed, torn);
    // What each pixel's ray meets of it.
    let depths = |seen: &[f32]| -> Vec<f32> {
        let through = seen.iter().skip(3).step_by(4);
        through.map(|through| -through.max(1.0e-6).ln()).collect()
    };
    let apart = |a: &[f32], b: &[f32]| -> f32 {
        let off: f32 = a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum();
        off / b.iter().sum::<f32>()
    };
    let even = depths(&smoke(3, 0.0, 0.0));
    let still = depths(&smoke(3, 0.0, 1.0));
    let later = depths(&smoke(4, 0.0, 1.0));
    let moved = depths(&smoke(3, 2.0, 1.0));
    let apart_in_two = depths(&smoke_in(&[(-2, 1, 1), (0, 0, 1)], 3, 0.0, 1.0));
    let all = |depths: &[f32]| depths.iter().sum::<f32>();
    eprintln!(
        "even {}, torn {}, moved {}; torn {} off even, {} off later, moved {}",
        all(&even),
        all(&still),
        all(&moved),
        apart(&still, &even),
        apart(&later, &still),
        apart(&moved, &still),
    );
    assert!(apart(&still, &even) > 0.15, "the wisps are seen");
    // Four lines of 8 m meet some forty wisps, each as much more or less as
    // there is of it.
    assert!(
        (all(&still) / all(&even) - 1.0).abs() < 0.35,
        "as much smoke"
    );
    assert!(apart(&later, &still) < 0.01, "still smoke stays as it is");
    assert!(apart(&moved, &still) > 0.1, "moving smoke takes them along");
    let seam = still
        .iter()
        .zip(&apart_in_two)
        .map(|(one, two)| (one - two).abs());
    let seam = seam.fold(0.0, f32::max);
    assert!(seam < 0.01, "two cubes show where they meet: {seam}");
}
