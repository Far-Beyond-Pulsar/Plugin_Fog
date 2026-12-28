//! The shadow of media given at points: in the frame's map of what the media
//! let through of the sun it is as deep as the smoke on the light's way, and
//! the smoke itself is lit as it would be without that map, as its own froxels
//! count what it takes. A stand-in places the map as the lights do. Without a
//! GPU adapter the tests return at once.

use std::sync::Arc;

use glam::{DQuat, DVec3, Mat4, Quat, Vec3};
#[path = "support/read_fog.rs"]
mod read_fog;
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Texture};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, PassContext, PassIo, RenderPass,
    SceneBufferProjection, SceneInput,
};
use helio_fog_api::{LiveMedium, MediumBlock, MediumPoint};
use helio_frame_api::lighting::sun_transmittance::{self, Maps};
use helio_light_api::{GpuLight, LightType, LIGHT_LIST};
use helio_pass_volumetric_fog::grids::Grids;
use helio_pass_volumetric_fog::shadow::FogShadowPass;
use helio_pass_volumetric_fog::{
    GlobalFogRow, LocalFogVolumeRow, PlacedMedium, VolumetricFogPass, LIVE_MEDIA, LOCAL_FOG_MEDIA,
};
use read_fog::ReadFog;
use wgpu::util::DeviceExt;

type Gpu = (Arc<wgpu::Device>, Arc<wgpu::Queue>);

/// The way to the sun.
const TO_SUN: Vec3 = Vec3::new(0.6, 0.8, 0.0);
/// The smoke: a cube, its middle, its sides (m) and what it stops a metre.
const MIDDLE: Vec3 = Vec3::new(1.0, 2.0, -20.0);
const SIDE: f32 = 8.0;
const EXTINCTION: f32 = 0.2;

struct Frame {
    gpu: Gpu,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    count: u64,
}

impl SceneInput for Frame {
    fn world_origin(&self) -> DVec3 {
        DVec3::ZERO
    }
    fn device(&self) -> &Arc<wgpu::Device> {
        &self.gpu.0
    }
    fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.gpu.1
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
        self.count
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.projection
    }
}

/// Stands for the lights: places the low part of the map round the eye along
/// the sun and empties it.
struct Sun {
    decls: Vec<PortDecl>,
    map: Port<Texture>,
    frame: Port<Buffer>,
    maps: Maps,
    to_sun: Vec3,
    empty: wgpu::RenderPipeline,
}

const EMPTY: &str = "
//!use sun_transmittance
//!use sun_transmittance_writer
// Declared for the shared lookup, which this module never calls.
@group(0) @binding(0) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(1) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> { return sun_low_nothing(); }
";

impl Sun {
    fn new(device: &wgpu::Device, maps: Maps, to_sun: Vec3) -> Self {
        let snippets = [
            sun_transmittance::SNIPPET,
            sun_transmittance::WRITER_SNIPPET,
        ];
        let module = helio_core::shader::module_with(device, "empty", EMPTY, &snippets);
        let empty = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("empty"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(sun_transmittance::FORMAT.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let mut io = Io::default();
        let map = io.publish("map", sun_transmittance::MAP);
        let frame = io.publish("frame", sun_transmittance::FRAME);
        Self {
            decls: io.into_ports(),
            map,
            frame,
            maps,
            to_sun,
            empty,
        }
    }
}

impl RenderPass for Sun {
    fn name(&self) -> &'static str {
        "TestSun"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_view(self.map, &self.maps.map);
        ports.publish_buffer(self.frame, &self.maps.frame);
    }
    fn execute(&mut self, ctx: &mut PassContext) -> helio_core::Result<()> {
        let forward = -self.to_sun;
        let right = forward.any_orthonormal_vector();
        let [near, far] = sun_transmittance::LOW_HALF_METRES.map(|m| m / 1000.0);
        let low = [
            right.extend(1.0),
            forward
                .cross(right)
                .extend(sun_transmittance::HIGH_SIDE as f32),
            forward.extend(sun_transmittance::LOW_SIDE as f32),
            Vec3::ZERO.extend(near),
            Vec3::ZERO.extend(far),
        ];
        ctx.queue.write_buffer(
            &self.maps.frame,
            sun_transmittance::MAPS_BYTES,
            bytemuck::cast_slice(&low),
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = self.maps.draw_low(&mut cmds, "empty");
        pass.set_pipeline(&self.empty);
        for cascade in 0..2 {
            Maps::low_viewport(&mut pass, cascade);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }
}

/// What the media let through to 16 points, by both cascades and by the far one.
const PROBE: &str = "
//!use sun_transmittance
@group(0) @binding(0) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(1) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(2) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> let_through: array<vec4<f32>>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&points) { return; }
    let p = points[id.x].xyz;
    let maps = sun_transmittance_frame.low;
    let far = sun_transmittance_cascade(maps, p * 0.001, maps.far, vec2<i32>(i32(maps.forward.w), i32(maps.up.w)), true);
    let_through[id.x] = vec4<f32>(sun_transmittance_low(p), far.x, 0.0, 0.0);
}
";

/// The colour of the media's layer in a row across its middle.
const LAYER: &str = "
@group(0) @binding(0) var layer: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> seen: array<vec4<f32>, 16>;
@compute @workgroup_size(1) fn main() {
    let size = vec2<f32>(textureDimensions(layer));
    for (var i = 0u; i < 16u; i++) {
        let at = vec2<f32>(0.4625 + 0.005 * f32(i), 0.42);
        seen[i] = textureLoad(layer, vec2<u32>(at * size), 0);
    }
}
";

/// A cube of smoke as a fluid world gives it, turned by `turned`.
fn smoke(grid: u32, middle: Vec3, turned: Quat) -> PlacedMedium {
    let points = vec![MediumPoint::new([0.9 * EXTINCTION; 3], EXTINCTION); MediumBlock::POINTS];
    PlacedMedium {
        grid,
        position: middle.as_dvec3(),
        rotation: DQuat::from_array(turned.to_array().map(f64::from)),
        medium: LiveMedium {
            edges: [[SIDE, 0., 0.], [0., SIDE, 0.], [0., 0., SIDE]],
            side: 1,
            offset: [0; 3],
            blocks: vec![MediumBlock {
                at: [0; 3],
                points: points.into(),
                glow: None,
                flow: None,
            }]
            .into(),
        },
    }
}

struct Seen {
    /// What reaches each point, by both cascades and by the far one alone.
    let_through: Vec<[f32; 2]>,
    /// The smoke's light in the middle of the screen.
    layer: Vec<f32>,
}

/// Cubes of smoke, turned, in a frame whose map their shadow is in, or is not.
fn drawn(
    gpu: &Gpu,
    middles: &[Vec3],
    turned: Quat,
    to_sun: Vec3,
    casts: bool,
    points: &[Vec3],
) -> Seen {
    let (device, queue) = gpu;
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("smoke's shadow"),
            contents,
            usage,
        })
    };
    let rows =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    let sun = GpuLight {
        light_type: LightType::Directional as u32,
        direction_outer: (-to_sun).extend(0.0).to_array(),
        color_intensity: [1.0, 1.0, 1.0, 10.0],
        shadow_index: u32::MAX,
        god_rays_enabled: 1,
        god_rays_density: 1.0,
        god_rays_weight: 1.0,
        god_rays_exposure: 1.0,
        god_rays_decay: 1.0,
        ..Default::default()
    };
    let half = Vec3::from_array(std::array::from_fn(|axis| {
        [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|side| (turned * side)[axis].abs() * SIDE * 0.5)
            .iter()
            .sum()
    }));
    // The first row is a hole.
    let mut local = vec![bytemuck::Zeroable::zeroed()];
    let mut live = Vec::new();
    for (grid, middle) in (3..).zip(middles) {
        let mut row = LocalFogVolumeRow::new(
            (middle - half).to_array(),
            (middle + half).to_array(),
            GlobalFogRow {
                enabled: 1,
                extinction: 1.0,
                albedo: [1.0; 3],
                ..Default::default()
            },
        );
        row.grid = grid;
        local.push(row);
        live.push(smoke(grid, *middle, turned));
    }
    let handles = [
        (
            LIGHT_LIST,
            size_of::<GpuLight>(),
            init(bytemuck::bytes_of(&sun), rows),
        ),
        (
            LOCAL_FOG_MEDIA.name(),
            size_of::<LocalFogVolumeRow>(),
            init(bytemuck::cast_slice(&local), rows),
        ),
    ]
    .map(|(name, row_bytes, buffer)| {
        let handle = BufferHandle {
            buffer,
            epoch: 0,
            row_bytes: row_bytes as u64,
            content_generation: 0,
        };
        (BufferKey::of(name), handle)
    });

    let pipeline = |source, snippets: &[_]| {
        let module = helio_core::shader::module_with(device, "read", source, snippets);
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let layer = init(&[0; 256], rows);
    let maps = Maps::new(device, vec![LOCAL_FOG_MEDIA.name()]);
    let grids = Grids::default();
    let mut graph = helio_core::RenderGraph::new_with_external_device(device, queue);
    graph.add_pass(Box::new(Sun::new(device, maps.clone(), to_sun)));
    if casts {
        let shadow = FogShadowPass::new(device, maps.clone(), grids.clone());
        graph.add_pass(Box::new(shadow));
    }
    graph.add_pass(Box::new(VolumetricFogPass::new(device).with_grids(grids)));
    graph.add_pass(Box::new(
        ReadFog::new(pipeline(LAYER, &[]), layer.clone()).layer(),
    ));
    // The froxels are an odd number across: a column is in the middle.
    const SIZE: [u32; 2] = [429, 242];
    graph.lock(SIZE[0], SIZE[1]);
    let target = |format| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: SIZE[0],
                    height: SIZE[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
    };
    let (colour, depth) = (
        target(wgpu::TextureFormat::Rgba16Float),
        target(wgpu::TextureFormat::Depth32Float),
    );
    // As a frame that is drawn finer over time.
    let jitter = [0.0014, 0.0038];
    let projection = Mat4::from_translation(Vec3::new(jitter[0], jitter[1], 0.0))
        * helio_core::depth::perspective(1.0, 16.0 / 9.0, 0.1);
    let data = GpuCameraUniforms::new(
        Mat4::IDENTITY,
        projection,
        Vec3::ZERO,
        0.1,
        100.0,
        0,
        jitter,
        projection,
    );
    let mut frame = Frame {
        gpu: gpu.clone(),
        camera: init(bytemuck::cast_slice(&[data; 2]), rows),
        data,
        projection: SceneBufferProjection::from_handles(handles),
        count: 0,
    };
    let mut payloads = helio_core::ScenePayloads::default();
    payloads.insert(&LIVE_MEDIA, Arc::new(live));
    frame.projection.set_payloads(payloads);
    // Enough for the graph to have read which rows are live.
    for _ in 0..4 {
        frame.count += 1;
        graph.execute(&frame, &colour, &depth).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    let asked: Vec<[f32; 4]> = points.iter().map(|p| p.extend(0.0).to_array()).collect();
    let asked = init(bytemuck::cast_slice(&asked), rows);
    let answered = init(&vec![0; 16 * points.len()], rows);
    let probe = pipeline(PROBE, &[sun_transmittance::SNIPPET]);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[
            (0, wgpu::BindingResource::TextureView(&maps.map)),
            (1, maps.frame.as_entire_binding()),
            (2, asked.as_entire_binding()),
            (3, answered.as_entire_binding()),
        ]
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }),
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&probe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let let_through = read(gpu, &answered);
    Seen {
        let_through: let_through.chunks(4).map(|v| [v[0], v[1]]).collect(),
        layer: read(gpu, &layer),
    }
}

fn read((device, queue): &Gpu, source: &wgpu::Buffer) -> Vec<f32> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: source.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
    bytemuck::cast_slice(&bytes).to_vec()
}

fn gpu() -> Option<Gpu> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no GPU adapter; skipping");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("a device with the adapter's own limits");
    Some((Arc::new(device), Arc::new(queue)))
}

#[test]
fn smoke_takes_from_the_sun_what_is_on_its_way() {
    let Some(gpu) = gpu() else {
        return;
    };
    // How far the light through the middle goes inside: across the cube as it
    // stands, and along its side once it is turned to face the sun.
    let facing = Quat::from_rotation_arc(Vec3::Y, TO_SUN);
    for (turned, inside) in [(Quat::IDENTITY, SIDE / 0.8), (facing, SIDE)] {
        let points = [
            MIDDLE - TO_SUN * 30.0,
            MIDDLE,
            MIDDLE + TO_SUN * 0.25 * inside,
            MIDDLE + TO_SUN * 30.0,
            MIDDLE - TO_SUN * 30.0 + Vec3::Z * (SIDE * 0.5 + 2.5),
        ];
        let way = [inside, 0.5 * inside, 0.25 * inside, 0.0, 0.0];
        let seen = drawn(&gpu, &[MIDDLE], turned, TO_SUN, true, &points);
        for ((point, way), let_through) in points.iter().zip(way).zip(&seen.let_through) {
            let expected = (-EXTINCTION * way).exp();
            eprintln!("{point}: {let_through:?}, expected {expected}");
            for part in let_through {
                assert!(
                    (part - expected).abs() < 0.02,
                    "{point}: {part}, not {expected}"
                );
            }
        }
    }
}

#[test]
fn smoke_does_not_shade_itself_twice() {
    let Some(gpu) = gpu() else {
        return;
    };
    let turned = Quat::from_rotation_y(0.4);
    let [alone, casting] =
        [false, true].map(|casts| drawn(&gpu, &[MIDDLE], turned, TO_SUN, casts, &[MIDDLE]));
    assert_eq!(alone.let_through[0], [1.0; 2]);
    assert!(casting.let_through[0][0] < 0.5);
    let mut lit = 0;
    for (alone, casting) in alone.layer.chunks(4).zip(casting.layer.chunks(4)) {
        eprintln!("{alone:?}, casting {casting:?}");
        lit += usize::from(alone[0] > 0.02);
        assert!((alone[0] - casting[0]).abs() < 0.02 * alone[0].max(0.01));
    }
    assert!(lit > 8, "the smoke is seen");
}

/// The eye and the sun are in the plane where two cubes meet, and so is the
/// middle column of the froxels, as near as rounding has it.
#[test]
fn smoke_in_two_cubes_is_as_dark_where_they_meet() {
    let Some(gpu) = gpu() else {
        return;
    };
    let to_sun = Vec3::new(0.0, 0.8, 0.6);
    let cubes = [-0.5, 0.5].map(|side| Vec3::new(side * SIDE, 2.0, -20.0));
    let below = Vec3::new(0.0, 2.0, -20.0) - to_sun * 30.0;
    let points = [-1.0, 0.0, 1.0].map(|x| below + Vec3::X * x);
    let seen = drawn(&gpu, &cubes, Quat::IDENTITY, to_sun, true, &points);
    let expected = (-EXTINCTION * SIDE / 0.8).exp();
    eprintln!("{:?}, expected {expected}", seen.let_through);
    for let_through in seen.let_through.as_flattened() {
        assert!((let_through - expected).abs() < 0.02, "{let_through}");
    }
    let lit: Vec<f32> = seen.layer.chunks(4).map(|colour| colour[0]).collect();
    eprintln!("{lit:?}");
    for lit in lit.windows(2) {
        assert!((lit[0] / lit[1] - 1.0).abs() < 0.03, "{lit:?}");
    }
}
