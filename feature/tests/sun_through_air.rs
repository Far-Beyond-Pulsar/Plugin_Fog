//! The fog's sun crosses the frame's atmosphere: a column of grey fog under a
//! white sun takes the colour the air leaves of it, as the ground does; without
//! an atmosphere it keeps the sun's own. And from a distance the medium names
//! (`GlobalFogRow::sky_lit_from`) the sky alone lights it.
//! The production pass in a graph of its own; without a GPU adapter the test
//! returns at once.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, RenderPass, ResourceKey, SceneBufferProjection,
    SceneInput,
};
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_TABLE, SKY_TABLE_BYTES};
use helio_light_api::{GpuLight, LightType, LIGHT_LIST};
use helio_pass_volumetric_fog::{
    GlobalFogRow, VolumetricFogPass, FOG_ACCUM, GLOBAL_FOG_MEDIA, VOLUMETRIC_FOG_SETTINGS,
};
use wgpu::util::DeviceExt;

#[path = "support/air.rs"]
mod air;

/// The sun's height: its cosine from straight up.
const COS_ZENITH: f32 = 0.5857;

struct Frame {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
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
        1
    }
    fn scene_buffers(&self) -> &SceneBufferProjection {
        &self.projection
    }
}

/// Publishes the frame's sky and its table, as the atmosphere does.
struct Sky([wgpu::Buffer; 2]);

impl RenderPass for Sky {
    fn name(&self) -> &'static str {
        "Sky"
    }
    fn writes(&self) -> &'static [&'static str] {
        &[SKY_FRAME, SKY_TABLE]
    }
    fn publish<'a>(&self, registry: &mut helio_core::ResourceRegistry<'a>) {
        // The pass outlives the frame it publishes to.
        let [frame, table]: &'a [wgpu::Buffer; 2] = unsafe { std::mem::transmute(&self.0) };
        registry.write_buffer(ResourceKey::new(SKY_FRAME), frame, "Sky");
        registry.write_buffer(ResourceKey::new(SKY_TABLE), table, "Sky");
    }
    fn execute(&mut self, _ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// Copies what the middle column of the grid sends the camera: the integrated
/// scattering at its last slice.
struct ReadFog {
    pipeline: wgpu::ComputePipeline,
    output: wgpu::Buffer,
}

impl RenderPass for ReadFog {
    fn name(&self) -> &'static str {
        "ReadFog"
    }
    fn reads(&self) -> &'static [&'static str] {
        &[FOG_ACCUM]
    }
    fn execute(&mut self, ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        let view = ctx.registry.get(ResourceKey::new(FOG_ACCUM)).unwrap();
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.output.as_entire_binding(),
                },
            ],
        });
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }
}

const READ: &str = "
@group(0) @binding(0) var fog: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> result: vec4<f32>;
@compute @workgroup_size(1) fn main() {
    let size = textureDimensions(fog);
    result = textureLoad(fog, vec3<i32>(vec2<i32>(size.xy / 2u), i32(size.z) - 1), 0);
}
";

/// The fog's extinction (1/m) and how far it is marched (m).
const EXTINCTION: f32 = 0.05;
const DEPTH: f32 = 40.0;

/// The light a column of grey fog under `sun` sends the camera, on the ground
/// of the Earth's air or without any.
fn column(gpu: &(Arc<wgpu::Device>, Arc<wgpu::Queue>), sun: GpuLight, atmosphere: bool) -> Vec3 {
    let sky = atmosphere.then(|| (air::frame(), vec![0.0; SKY_TABLE_BYTES as usize / 4]));
    column_of(gpu, sun, grey(), sky)
}

/// Fog that scatters all it stops.
fn grey() -> GlobalFogRow {
    GlobalFogRow {
        enabled: 1,
        extinction: EXTINCTION,
        albedo: [1.0; 3],
        ..Default::default()
    }
}

/// The light a column of `medium` under `sun` and `sky` (the frame's words and
/// its table's), if any, sends the camera.
fn column_of(
    (device, queue): &(Arc<wgpu::Device>, Arc<wgpu::Queue>),
    sun: GpuLight,
    medium: GlobalFogRow,
    sky: Option<(Vec<f32>, Vec<f32>)>,
) -> Vec3 {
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
    let settings = helio_pass_volumetric_fog::VolumetricFogSettingsRow {
        max_distance: DEPTH,
        ..Default::default()
    };
    let handles = [
        (LIGHT_LIST, init(bytemuck::bytes_of(&sun), rows)),
        (
            GLOBAL_FOG_MEDIA.name(),
            init(bytemuck::bytes_of(&medium), rows),
        ),
        (
            VOLUMETRIC_FOG_SETTINGS.name(),
            init(bytemuck::bytes_of(&settings), rows),
        ),
    ]
    .map(|(name, buffer)| {
        let handle = BufferHandle {
            buffer,
            epoch: 0,
            row_bytes: 16,
            content_generation: 0,
        };
        (BufferKey::of(name), handle)
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut graph = helio_core::RenderGraph::new_with_external_device(device, queue);
    if let Some((frame, table)) = sky {
        let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE;
        graph.add_pass(Box::new(Sky([
            init(bytemuck::cast_slice(&frame), usage),
            init(bytemuck::cast_slice(&table), usage),
        ])));
    }
    graph.add_pass(Box::new(VolumetricFogPass::new(device)));
    let module = helio_core::shader::module(device, "read fog", READ);
    graph.add_pass(Box::new(ReadFog {
        pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }),
        output: output.clone(),
    }));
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
    let frame = Frame {
        device: device.clone(),
        queue: queue.clone(),
        camera: init(bytemuck::cast_slice(&[data; 2]), rows),
        data,
        projection: SceneBufferProjection::from_handles(handles),
    };
    graph.execute(&frame, &target, &target).unwrap();

    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&output, 0, &read, 0, 16);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
    let v: &[f32] = bytemuck::cast_slice(&bytes);
    Vec3::new(v[0], v[1], v[2])
}

/// A white sun at [`COS_ZENITH`], whose shafts the fog shows; bright, as the
/// froxels are half floats.
fn sun() -> GpuLight {
    let across = (1.0 - COS_ZENITH * COS_ZENITH).sqrt();
    GpuLight {
        light_type: LightType::Directional as u32,
        direction_outer: [across, -COS_ZENITH, 0.0, 0.0],
        color_intensity: [1.0, 1.0, 1.0, 1e3],
        shadow_index: u32::MAX,
        god_rays_enabled: 1,
        god_rays_density: 1.0,
        god_rays_weight: 1.0,
        god_rays_exposure: 1.0,
        god_rays_decay: 1.0,
        ..Default::default()
    }
}

fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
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
fn fog_takes_the_colour_the_air_leaves_of_the_sun() {
    let Some(gpu) = gpu() else {
        return;
    };

    let bare = column(&gpu, sun(), false);
    assert!(bare.min_element() > 0.0, "{bare}");
    assert!(
        (bare / bare.x - Vec3::ONE).abs().max_element() < 2e-3,
        "without an atmosphere the fog keeps the sun's own white: {bare}"
    );

    let left = Vec3::from_array(air::transmittance(f64::from(COS_ZENITH)));
    assert!(
        left.x / left.z > 1.3,
        "the sun this tests is a warm one: {left}"
    );
    let share = column(&gpu, sun(), true) / bare;
    assert!(
        (share / left - Vec3::ONE).abs().max_element() < 0.01,
        "the fog took {share} of the sun, the air leaves {left}"
    );
}

/// The sky's coefficients in every entry of the test's table (irradiance / pi,
/// `sky_table_eval`'s basis): even light, more from the sun's side.
const EVEN: f32 = 800.0;
const SUNWARD: f32 = 200.0;
const SIDES: f32 = 60.0;

/// The air's frame with one directional light ahead of the camera (-Z), and a
/// table of [`EVEN`], [`SUNWARD`] and [`SIDES`].
fn lit_sky() -> (Vec<f32>, Vec<f32>) {
    let mut frame = air::frame();
    // `SkyFrame::directional_lights`, then their count.
    let across = (1.0 - COS_ZENITH * COS_ZENITH).sqrt();
    frame[80..84].copy_from_slice(&[0.0, COS_ZENITH, -across, 0.0]);
    frame[84..87].copy_from_slice(&[1.0; 3]);
    frame[464] = f32::from_bits(1);
    let mut entry = [0.0; 24];
    for (coefficient, value) in [(0, EVEN), (2, SUNWARD), (5, SIDES)] {
        entry[coefficient * 4..coefficient * 4 + 3].fill(value);
    }
    let table = entry.repeat(SKY_TABLE_BYTES as usize / 4 / entry.len());
    (frame, table)
}

#[test]
fn beyond_its_distance_the_sky_alone_lights_the_fog() {
    let Some(gpu) = gpu() else {
        return;
    };
    let fog = |sky_lit_from, anisotropy| GlobalFogRow {
        sky_lit_from,
        anisotropy,
        ..grey()
    };
    let dark_sky = || Some((air::frame(), vec![0.0; SKY_TABLE_BYTES as usize / 4]));

    // Off, the sky's own light is no light of the fog's.
    let sunlit = column(&gpu, sun(), true);
    assert_eq!(
        column_of(&gpu, sun(), fog(0.0, 0.0), Some(lit_sky())),
        sunlit
    );
    // Without an atmosphere there is no sky to light it.
    assert_eq!(
        column_of(&gpu, sun(), fog(1e-3, 0.0), None),
        column(&gpu, sun(), false)
    );
    // No sun past the distance, all of it before.
    assert_eq!(
        column_of(&gpu, sun(), fog(1e-3, 0.0), dark_sky()),
        Vec3::ZERO
    );
    let half = column_of(&gpu, sun(), fog(0.5 * DEPTH, 0.0), dark_sky()) / sunlit;
    let near = (1.0 - (-0.5 * EXTINCTION * DEPTH).exp()) / (1.0 - (-EXTINCTION * DEPTH).exp());
    assert!(
        (half / near - Vec3::ONE).abs().max_element() < 0.02,
        "the nearer half gives {half} of it, its share is {near}"
    );
    assert_eq!(
        column_of(&gpu, sun(), fog(10.0 * DEPTH, 0.0), dark_sky()),
        sunlit
    );

    // The sky's radiance ahead under the phase, over what the column scatters.
    let scattered = 1.0 - (-EXTINCTION * DEPTH).exp();
    for g in [0.0, 0.5] {
        let sky = 0.282095 * EVEN + 1.5 * g * 0.488603 * SUNWARD + 4.0 * g * g * (0.546274 * SIDES);
        let got = column_of(&gpu, sun(), fog(1e-3, g), Some(lit_sky()));
        assert!(
            (got / (sky * scattered) - Vec3::ONE).abs().max_element() < 0.02,
            "phase {g}: {got}, the sky gives {}",
            sky * scattered
        );
    }
}
