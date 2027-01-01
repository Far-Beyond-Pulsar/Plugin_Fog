//! What the fog's pass makes of one frame: the production pass in a graph of its
//! own, seen from the frame's origin along -Z ([`columns`]).

use std::sync::Arc;

use glam::{Mat4, Vec3, Vec4};
use helio_core::graph::ports::{Buffer, Io, Port, PortDecl, Ports, Texture};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, RenderPass, SceneBufferProjection, SceneInput,
    ScenePayloads,
};
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_TABLE};
use helio_frame_api::lighting::sun_transmittance::{self, Maps, MapsPass};
use helio_frame_api::shelter::{self, ShelterFrame};
use helio_light_api::{GpuLight, LIGHT_LIST};
use helio_pass_volumetric_fog::haze::FogHazePass;
use helio_pass_volumetric_fog::weather::{WeatherMaps, WeatherRound, WEATHER_ROUND};
use helio_pass_volumetric_fog::{
    FogSettings, GlobalFogRow, VolumetricFogPass, VolumetricFogSettingsRow, GLOBAL_FOG_MEDIA,
    VOLUMETRIC_FOG_SETTINGS,
};
use wgpu::util::DeviceExt;

#[path = "read_fog.rs"]
mod read_fog;
use read_fog::ReadFog;

struct Frame {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    count: u64,
}

impl SceneInput for Frame {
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
        self.count
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.projection
    }
}

#[derive(Clone, Copy)]
struct SkyPorts {
    frame: Port<Buffer>,
    table: Port<Buffer>,
}

impl Ports for SkyPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            frame: io.publish("sky_frame", SKY_FRAME),
            table: io.publish("sky_table", SKY_TABLE),
        }
    }
}

/// Publishes the frame's sky and its table, as the atmosphere does.
struct Sky {
    decls: Vec<PortDecl>,
    io: SkyPorts,
    buffers: [wgpu::Buffer; 2],
}

impl Sky {
    fn new(buffers: [wgpu::Buffer; 2]) -> Self {
        let (decls, io) = SkyPorts::declared(Vec::new());
        Self { decls, io, buffers }
    }
}

impl RenderPass for Sky {
    fn name(&self) -> &'static str {
        "Sky"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut helio_core::PassIo<'_>) {
        ports.publish_buffer(self.io.frame, &self.buffers[0]);
        ports.publish_buffer(self.io.table, &self.buffers[1]);
    }
    fn execute(&mut self, _ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ShelterPorts {
    frame: Port<Buffer>,
    map: Port<Texture>,
}

impl Ports for ShelterPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            frame: io.publish(shelter::FRAME.name, shelter::FRAME),
            map: io.publish(shelter::MAP.name, shelter::MAP),
        }
    }
}

/// Publishes where the roofs are.
struct Shelter {
    decls: Vec<PortDecl>,
    io: ShelterPorts,
    frame: wgpu::Buffer,
    map: wgpu::TextureView,
}

impl RenderPass for Shelter {
    fn name(&self) -> &'static str {
        "Shelter"
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn publish(&self, ports: &mut helio_core::PassIo<'_>) {
        ports.publish_buffer(self.io.frame, &self.frame);
        ports.publish_view(self.io.map, &self.map);
    }
    fn execute(&mut self, _ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// The last slice's columns at the left edge, in the middle and at the right.
const READ: &str = "
@group(0) @binding(0) var fog: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>, 3>;
@compute @workgroup_size(1) fn main() {
    let last = vec3<i32>(textureDimensions(fog)) - 1;
    for (var i = 0; i < 3; i++) {
        result[i] = textureLoad(fog, vec3<i32>(i * last.x / 2, last.y / 2, last.z), 0);
    }
}
";
const READ_BYTES: u64 = 48;

/// A frame of one medium.
pub struct Seen {
    pub sun: GpuLight,
    pub medium: GlobalFogRow,
    /// The frame's words and its table's.
    pub sky: Option<(Vec<f32>, Vec<f32>)>,
    pub weather: Option<WeatherRound>,
    /// Where the roofs are, and how high in each column.
    pub shelter: Option<(ShelterFrame, Vec<f32>)>,
    /// How far the fog is marched, m.
    pub depth: f32,
}

/// The light that the columns at the left edge, in the middle and at the right
/// edge send the camera, and the share of what is behind that they let through.
#[allow(dead_code)] // Not every test that includes this file sees the fog alone.
pub fn columns(gpu: &(Arc<wgpu::Device>, Arc<wgpu::Queue>), seen: Seen) -> [Vec4; 3] {
    drawn(gpu, seen, None, true).0
}

/// What the haze over the scene leaves of the sun at some points.
#[allow(dead_code)] // Not every test that includes this file asks for it.
#[derive(Clone, Copy)]
pub struct Haze<'a> {
    pub to_sun: Vec3,
    pub points: &'a [Vec3],
    /// Media beside the frame's own.
    pub others: &'a [GlobalFogRow],
}

const SHARE: &str = "
//!use sun_transmittance
@group(0) @binding(0) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(1) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(2) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> shares: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // The first is the way to the sun.
    let p = points[id.x + 1u].xyz;
    let share = sun_transmittance_towards(points[0].xyz, p);
    // A surface that knows its sun takes the same, and another sun nothing.
    let same = all(share == sun_transmittance_at(p)) && all(sun_transmittance_towards(-points[0].xyz, p) == vec3<f32>(1.0));
    shares[id.x] = vec4<f32>(share, select(0.0, 1.0, same));
}
";

/// [`columns`] where the haze may be worked out too, and the share of the sun it
/// leaves at each of its points. Without `froxels` no fog is drawn (all zero).
pub fn drawn(
    (device, queue): &(Arc<wgpu::Device>, Arc<wgpu::Queue>),
    seen: Seen,
    haze: Option<Haze<'_>>,
    froxels: bool,
) -> ([Vec4; 3], Vec<Vec3>) {
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fog column"),
            contents,
            usage,
        })
    };
    // COPY_SRC: the graph reads back which rows are live.
    let rows =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    let projection = helio_core::depth::perspective(1.0, 16.0 / 9.0, 0.1);
    let data = GpuCameraUniforms::new(
        Mat4::IDENTITY,
        projection,
        Vec3::ZERO,
        0.1,
        100.0,
        0,
        [0.0; 2],
        projection,
    );
    let settings = VolumetricFogSettingsRow {
        max_distance: seen.depth,
        ..Default::default()
    };
    let mut media = vec![seen.medium];
    media.extend(haze.iter().flat_map(|haze| haze.others));
    let handles = [
        (
            LIGHT_LIST,
            size_of::<GpuLight>(),
            init(bytemuck::bytes_of(&seen.sun), rows),
        ),
        (
            GLOBAL_FOG_MEDIA.name(),
            size_of::<GlobalFogRow>(),
            init(bytemuck::cast_slice(&media), rows),
        ),
        (
            VOLUMETRIC_FOG_SETTINGS.name(),
            size_of::<VolumetricFogSettingsRow>(),
            init(bytemuck::bytes_of(&settings), rows),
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
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: READ_BYTES,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut graph = helio_core::RenderGraph::new_with_external_device(device, queue);
    if let Some((frame, table)) = seen.sky {
        let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE;
        graph.add_pass(Box::new(Sky::new([
            init(bytemuck::cast_slice(&frame), usage),
            init(bytemuck::cast_slice(&table), usage),
        ])));
    }
    if let Some((frame, heights)) = seen.shelter {
        let map = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("fog column shelter"),
                size: wgpu::Extent3d {
                    width: shelter::SIDE,
                    height: shelter::SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: shelter::FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&heights),
        );
        let (decls, io) = ShelterPorts::declared(Vec::new());
        graph.add_pass(Box::new(Shelter {
            decls,
            io,
            frame: init(bytemuck::bytes_of(&frame), wgpu::BufferUsages::UNIFORM),
            map: map.create_view(&Default::default()),
        }));
    }
    let maps = Maps::new(device, Vec::new());
    let weather = WeatherMaps::default();
    if haze.is_some() {
        graph.add_pass(Box::new(MapsPass::new(maps.clone())));
        graph.add_pass(Box::new(FogHazePass::new(
            device,
            maps.clone(),
            &FogSettings::default(),
            weather.clone(),
        )));
    }
    if froxels {
        let pass = VolumetricFogPass::new(device).with_weather(weather);
        graph.add_pass(Box::new(pass));
    }
    let module = helio_core::shader::module(device, "read fog", READ);
    graph.add_pass(Box::new(ReadFog::new(
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }),
        output.clone(),
    )));
    graph.lock(160, 90);
    let target = device
        .create_texture(&wgpu::TextureDescriptor {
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
        })
        .create_view(&Default::default());
    let mut projection = SceneBufferProjection::from_handles(handles);
    if let Some(weather) = seen.weather {
        let mut payloads = ScenePayloads::default();
        payloads.insert(&WEATHER_ROUND, Arc::new(weather));
        projection.set_payloads(payloads);
    }
    let mut frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
        camera: init(bytemuck::cast_slice(&[data; 2]), rows),
        data,
        projection,
        count: 0,
    };
    // The haze's pass joins once the graph has read which rows are live.
    for _ in 0..if haze.is_some() { 4 } else { 1 } {
        frame.count += 1;
        graph.execute(&frame, &target, &target).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }
    let shares = haze.map_or_else(Vec::new, |haze| {
        let points: Vec<[f32; 4]> = [haze.to_sun]
            .iter()
            .chain(haze.points)
            .map(|p| p.extend(0.0).to_array())
            .collect();
        let asked = init(bytemuck::cast_slice(&points), rows);
        let answered = init(&vec![0; 16 * haze.points.len()], rows);
        let module = helio_core::shader::module_with(
            device,
            "haze's share",
            SHARE,
            &[sun_transmittance::SNIPPET],
        );
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(haze.points.len() as u32, 1, 1);
        }
        queue.submit([encoder.finish()]);
        let shares = read(device, queue, &answered);
        assert!(shares.iter().all(|share| share.w == 1.0), "{shares:?}");
        shares.iter().map(|share| share.truncate()).collect()
    });
    let columns = read(device, queue, &output);
    (std::array::from_fn(|i| columns[i]), shares)
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, source: &wgpu::Buffer) -> Vec<Vec4> {
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: source.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, 0, &read, 0, source.size());
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
    let v: &[f32] = bytemuck::cast_slice(&bytes);
    v.chunks(4).map(Vec4::from_slice).collect()
}

pub fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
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
