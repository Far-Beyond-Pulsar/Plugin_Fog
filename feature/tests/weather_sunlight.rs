//! What the weather's dust and mist leave of the sun for what it lights: near what
//! path traced layers let come down, by channel, less with more haze and more with
//! height; authored fog and the froxels are as they were without it.
//! Without a GPU adapter the tests return at once.

use std::sync::Arc;

use glam::{DVec3, Mat4, Vec3, Vec4};
use helio_core::{
    BufferHandle, BufferKey, GpuCameraUniforms, SceneBufferProjection, SceneInput, ScenePayloads,
};
use helio_frame_api::lighting::sun_transmittance::{self, Maps, MapsPass};
use helio_light_api::{
    DirectionalLight, DirectionalLights, GpuLight, LightType, DIRECTIONAL_LIGHTS, LIGHT_LIST,
};
use helio_pass_volumetric_fog::grids::Grids;
use helio_pass_volumetric_fog::shadow::FogShadowPass;
use helio_pass_volumetric_fog::weather::{
    MapPlace, Points, WeatherMaps, WeatherRound, SIDE, WEATHER_ROUND,
};
use helio_pass_volumetric_fog::{
    GlobalFogRow, LocalFogVolumeRow, VolumetricFogPass, GLOBAL_FOG_MEDIA, LOCAL_FOG_MEDIA,
};
use wgpu::util::DeviceExt;

#[path = "support/read_fog.rs"]
mod read_fog;
use read_fog::ReadFog;

type Gpu = (Arc<wgpu::Device>, Arc<wgpu::Queue>);

/// Metres up in which there is a third left of the dust.
const DEEP: f32 = 2000.0;
/// Where the land is, as the fog measures heights, and the eye over it.
const LAND: f32 = 300.0;
const EYE: f32 = 10.0;
const DUST: [f32; 3] = [0.95, 0.78, 0.6];
const ANISOTROPY: f32 = 0.7;

struct Frame {
    gpu: Gpu,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    count: u64,
}

impl SceneInput for Frame {
    /// Far from the world's middle.
    fn world_origin(&self) -> DVec3 {
        DVec3::new(4.0e5, f64::from(LAND + EYE), -3.0e5)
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

/// The share of the light from `sun` that comes down to each point, that of
/// another light, and whether the part is on.
const PROBE: &str = "
//!use sun_transmittance
@group(0) @binding(0) var sun_transmittance_map: texture_2d<f32>;
@group(0) @binding(1) var<uniform> sun_transmittance_frame: SunTransmittanceFrame;
@group(0) @binding(2) var<storage, read> asked: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> comes: array<vec4<f32>>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x + 1u >= arrayLength(&asked) { return; }
    let p = asked[id.x + 1u].xyz;
    let sun = asked[0].xyz;
    let other = sun_transmittance_towards(-sun, p);
    comes[id.x] = vec4<f32>(sun_transmittance_towards(sun, p), other.x * other.y * other.z);
}
";

/// A row of the fog's grid at its far end.
const COLUMNS: &str = "
@group(0) @binding(0) var fog: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> seen: array<vec4<f32>, 16>;
@compute @workgroup_size(1) fn main() {
    let size = textureDimensions(fog);
    for (var i = 0u; i < 16u; i++) {
        seen[i] = textureLoad(fog, vec3<u32>(size.x * i / 16u, size.y / 3u, size.z - 1u), 0);
    }
}
";

/// Dust `depth` deep from straight above, all round.
fn weather(depth: f32) -> WeatherRound {
    let place = MapPlace {
        anchor: DVec3::new(4.0e5, 0.0, -3.0e5),
        at: [SIDE as f64 / 2.0 - 0.5; 2],
        ways: [DVec3::X / 1000.0, DVec3::Z / 1000.0],
    };
    let all = |value: Vec4| -> Points { vec![value; SIDE * SIDE].into() };
    WeatherRound {
        amounts_at: place,
        amounts: [all(Vec4::X * depth), all(Vec4::X * depth)],
        later: 0.0,
        takes: Vec4::splat(1.0 / DEEP),
        ground_at: place,
        ground: all(Vec4::ZERO),
        over: LAND,
        beyond: [0.0; 2],
        reach: 32.0e3,
    }
}

fn medium(map: u32, depth: f32) -> GlobalFogRow {
    GlobalFogRow {
        enabled: 1,
        mode: 1,
        extinction: depth / DEEP,
        height_falloff: 1.0 / DEEP,
        height: LAND,
        albedo: DUST,
        anisotropy: ANISOTROPY,
        map,
        ..Default::default()
    }
}

/// What is drawn: dust in the frame, whether the pass dims the sun by it, and
/// for how many frames the weather is told of the ones that are drawn.
struct Case {
    to_sun: Vec3,
    media: GlobalFogRow,
    weather: Option<WeatherRound>,
    casts: bool,
    told: u64,
}

/// What comes down at `points` (relative to the eye), and the fog's own picture.
fn drawn(gpu: &Gpu, case: Case, points: &[Vec3]) -> (Vec<Vec4>, Vec<Vec4>) {
    let (device, queue) = gpu;
    let init = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("weather's sunlight"),
            contents,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let sun = GpuLight {
        light_type: LightType::Directional as u32,
        direction_outer: (-case.to_sun).extend(0.0).to_array(),
        color_intensity: [1.0, 1.0, 1.0, 10.0],
        shadow_index: u32::MAX,
        god_rays_enabled: 1,
        god_rays_density: 1.0,
        god_rays_weight: 1.0,
        god_rays_exposure: 1.0,
        god_rays_decay: 1.0,
        ..Default::default()
    };
    let mut directional: DirectionalLights = bytemuck::Zeroable::zeroed();
    directional.lights[0] = DirectionalLight {
        toward: case.to_sun.extend(1.0).to_array(),
        radiance: [10.0, 10.0, 10.0, 0.0],
        ..bytemuck::Zeroable::zeroed()
    };
    directional.count[0] = 1;
    // The first rows are holes.
    let global: [GlobalFogRow; 3] = [Default::default(), Default::default(), case.media];
    let local: LocalFogVolumeRow = bytemuck::Zeroable::zeroed();
    let handles = [
        (
            LIGHT_LIST,
            size_of::<GpuLight>(),
            init(bytemuck::bytes_of(&sun)),
        ),
        (
            DIRECTIONAL_LIGHTS,
            size_of::<DirectionalLights>(),
            init(bytemuck::bytes_of(&directional)),
        ),
        (
            GLOBAL_FOG_MEDIA.name(),
            size_of::<GlobalFogRow>(),
            init(bytemuck::cast_slice(&global)),
        ),
        (
            LOCAL_FOG_MEDIA.name(),
            size_of::<LocalFogVolumeRow>(),
            init(bytemuck::bytes_of(&local)),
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

    let seen = init(&[0; 256]);
    let maps = Maps::new(device, vec![LOCAL_FOG_MEDIA.name()]);
    let round = WeatherMaps::default();
    let mut graph = helio_core::RenderGraph::new_with_external_device(device, queue);
    graph.add_pass(Box::new(MapsPass::new(maps.clone())));
    if case.casts {
        let shadow = FogShadowPass::new(device, maps.clone(), Grids::default());
        graph.add_pass(Box::new(shadow.with_weather(round.clone())));
    }
    graph.add_pass(Box::new(VolumetricFogPass::new(device).with_weather(round)));
    graph.add_pass(Box::new(ReadFog::new(pipeline(COLUMNS, &[]), seen.clone())));
    const SIZE: [u32; 2] = [320, 180];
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
    let colour = target(wgpu::TextureFormat::Rgba16Float);
    let depth = target(wgpu::TextureFormat::Depth32Float);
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
    let mut frame = Frame {
        gpu: gpu.clone(),
        camera: init(bytemuck::cast_slice(&[data; 2])),
        data,
        projection: SceneBufferProjection::from_handles(handles),
        count: 0,
    };
    let told = case.weather.map(Arc::new);
    // Enough for the graph to have read which rows are live.
    for count in 1..=4 {
        frame.count = count;
        let mut payloads = ScenePayloads::default();
        if let Some(told) = told.as_ref().filter(|_| count <= case.told) {
            payloads.insert(&WEATHER_ROUND, told.clone());
        }
        frame.projection.set_payloads(payloads);
        graph.execute(&frame, &colour, &depth).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }

    let asked: Vec<Vec4> = [&case.to_sun]
        .into_iter()
        .chain(points)
        .map(|p| p.extend(0.0))
        .collect();
    let asked = init(bytemuck::cast_slice(&asked));
    let comes = init(&vec![0; 16 * points.len()]);
    let probe = pipeline(PROBE, &[sun_transmittance::SNIPPET]);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &probe.get_bind_group_layout(0),
        entries: &[
            (0, wgpu::BindingResource::TextureView(&maps.map)),
            (1, maps.frame.as_entire_binding()),
            (2, asked.as_entire_binding()),
            (3, comes.as_entire_binding()),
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
    (read(gpu, &comes), read(gpu, &seen))
}

fn read((device, queue): &Gpu, source: &wgpu::Buffer) -> Vec<Vec4> {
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

/// The share of the light that a sun at the cosine `facing` sends into a layer
/// `depth` deep that comes out below it, path traced.
fn traced(depth: f32, albedo: f32, facing: f32) -> f32 {
    const PATHS: u32 = 20_000;
    let mut state = 0x9e37_79b9_u32;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1u32 << 24) as f32
    };
    let g = ANISOTROPY;
    let mut comes = 0.0;
    for _ in 0..PATHS {
        let (mut at, mut down, mut weight) = (0.0, facing, 1.0);
        while weight > 1.0e-3 {
            at -= down * (1.0 - random()).ln();
            if at >= depth {
                comes += weight;
            }
            if at >= depth || at <= 0.0 {
                break;
            }
            weight *= albedo;
            let share = (1.0 - g * g) / (1.0 - g + 2.0 * g * random());
            let turn = (1.0 + g * g - share * share) / (2.0 * g);
            let round = (std::f32::consts::TAU * random()).cos();
            let across = ((1.0 - down * down) * (1.0 - turn * turn)).max(0.0).sqrt();
            down = (down * turn + across * round).clamp(-1.0, 1.0);
        }
    }
    comes / PATHS as f32
}

fn toward(facing: f32) -> Vec3 {
    Vec3::new((1.0 - facing * facing).sqrt(), facing, 0.0)
}

#[test]
fn dust_dims_the_ground_as_a_layer_of_it_does() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut off = Vec::new();
    for facing in [0.95, 0.5] {
        let ground = [Vec3::Y * -EYE, Vec3::new(9000.0, -EYE, 4000.0)];
        // As much dust as in a storm, and that with a haze of 3.
        let [thin, thick] = [2.0, 6.0].map(|depth| {
            let case = Case {
                to_sun: toward(facing),
                media: medium(1, depth * 1.01),
                weather: Some(weather(depth)),
                casts: true,
                told: 4,
            };
            let (comes, _) = drawn(&gpu, case, &ground);
            assert!(comes[0].abs_diff_eq(comes[1], 0.01), "{comes:?}");
            assert_eq!(comes[0].w, 1.0, "of the sun alone");
            for (channel, albedo) in DUST.into_iter().enumerate() {
                let expected = traced(depth, albedo, facing);
                let is = comes[0][channel];
                eprintln!("{depth} deep, sun at {facing}, {albedo}: {is}, traced {expected}");
                off.push((is - expected).abs());
            }
            comes[0]
        });
        assert!(thick.truncate().cmplt(thin.truncate() * 0.75).all());
        // Red light gets through best, and the storm is no night.
        assert!(thick.x > 2.0 * thick.z && thick.x > 0.1);
        assert!(thick.x > 3.0 * (-6.0 / facing).exp());
    }
    let mean = off.iter().sum::<f32>() / off.len() as f32;
    assert!(mean < 0.05, "{mean} off in the mean");
    assert!(off.iter().all(|off| *off < 0.13), "{off:?}");
}

/// On a flat land and round a planet of Earth's size.
#[test]
fn there_is_more_sun_over_the_dust() {
    let Some(gpu) = gpu() else {
        return;
    };
    const RADIUS: f32 = 6.371e6;
    let heights = [0.0, 100.0, 1000.0, 3000.0, 20000.0];
    for radius in [0.0, RADIUS] {
        let mut points = heights.map(|height| Vec3::Y * (height - EYE)).to_vec();
        // The ground far off, which falls away under the eye's horizon.
        let far = Vec3::new(18.0e3, 0.0, 14.0e3);
        let falls = far.length_squared() * 0.5 / RADIUS;
        points.push(far - Vec3::Y * (EYE + if radius > 0.0 { falls } else { 0.0 }));
        let mut media = medium(1, 4.04);
        if radius > 0.0 {
            media.planet = [4.0e5, -radius, -3.0e5, radius];
        }
        let case = Case {
            to_sun: toward(0.95),
            media,
            weather: Some(weather(4.0)),
            casts: true,
            told: 4,
        };
        let (comes, _) = drawn(&gpu, case, &points);
        eprintln!("{comes:?}");
        assert!(comes[..5].windows(2).all(|pair| pair[0].y < pair[1].y));
        assert!(comes[4].y > 0.99);
        // 1000 m up there is so much of the dust left overhead.
        let left = traced(4.0 * (-1000.0 / DEEP).exp(), DUST[1], 0.95);
        assert!((comes[2].y - left).abs() < 0.13, "{} {left}", comes[2].y);
        assert!((comes[5] - comes[0]).abs().max_element() < 0.02);
    }
}

/// Neither authored fog nor weather that has gone takes anything.
#[test]
fn only_the_weather_that_is_there_dims_surfaces() {
    let Some(gpu) = gpu() else {
        return;
    };
    for (map, told) in [(0, 4), (1, 2)] {
        let case = Case {
            to_sun: toward(0.95),
            media: medium(map, 6.0),
            weather: Some(weather(6.0)),
            casts: true,
            told,
        };
        let (comes, _) = drawn(&gpu, case, &[Vec3::Y * -EYE]);
        assert_eq!(comes[0], Vec4::ONE, "map {map}, told {told}");
    }
}

/// The froxels take the dust from the sun themselves: once.
#[test]
fn the_fog_does_not_count_its_dust_twice() {
    let Some(gpu) = gpu() else {
        return;
    };
    let [alone, casting] = [false, true].map(|casts| {
        let case = Case {
            to_sun: toward(0.95),
            media: medium(1, 2.02),
            weather: Some(weather(2.0)),
            casts,
            told: 4,
        };
        drawn(&gpu, case, &[Vec3::Y * -EYE])
    });
    assert_eq!(alone.0[0], Vec4::ONE);
    assert!(casting.0[0].x < 0.9);
    assert!(alone.1.iter().all(|seen| seen.x > 0.01), "{:?}", alone.1);
    assert_eq!(alone.1, casting.1);
}
