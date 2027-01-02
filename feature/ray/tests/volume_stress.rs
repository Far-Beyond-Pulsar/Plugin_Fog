//! The resolve step's choice of volumes, run on a GPU: more volumes than a view
//! marches degrade to the nearest in its frustum, the rest are counted, and the
//! step stays bounded however many rows there are. Needs a GPU adapter (lavapipe
//! works); skips without one.

use glam::{Quat, Vec3};
use helio_light_api::{GpuLight, LightType};
use helio_pass_ray_fog::{RayFogPass, RayFogRow, RayFogVolumeRow, MAX_SCENE_VOLUMES, MAX_VOLUMES};
use wgpu::util::DeviceExt;

const MARCH: &str = include_str!("../shaders/ray_fog_march.wgsl");
/// Words of the shader's `Resolved` before the volume list.
const LIST_AT: usize = 8 + 64 + 512;
const RESOLVED_WORDS: usize = LIST_AT + 64 + 8;

struct Resolve {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}

struct Answer {
    /// The global row, the first sun's and the first marched volume's lamp
    /// (`u32::MAX`: none).
    global: u32,
    sun: u32,
    lamp: u32,
    marched: Vec<u32>,
    dropped: u32,
    rows_full_counted: u32,
}

impl Resolve {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        let module = helio_core::shader::module_with(
            &device,
            "Ray Fog Resolve test",
            MARCH,
            &RayFogPass::march_snippets(),
        );
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Ray Fog Resolve test"),
            layout: None,
            module: &module,
            entry_point: Some("cs_resolve"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            device,
            queue,
            pipeline,
        })
    }

    fn buffer(&self, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage,
            })
    }

    /// The resolve of `rows` seen from the origin looking along -Z.
    fn run(&self, rows: &[RayFogVolumeRow]) -> Answer {
        let no_global = RayFogRow {
            active: 0,
            ..Default::default()
        };
        self.run_in(rows, &[no_global], &[GpuLight::default()], None)
    }

    /// [`run`](Self::run) with those global rows and lights, seen by a camera
    /// that is in `space` (`None`: in all of them).
    fn run_in(
        &self,
        rows: &[RayFogVolumeRow],
        globals_in: &[RayFogRow],
        lights: &[GpuLight],
        space: Option<u32>,
    ) -> Answer {
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        // The eye (position_near) stays at 0.
        let mut camera: helio_core::GpuCameraUniforms = bytemuck::Zeroable::zeroed();
        let view_proj = glam::camera::rh::proj::directx::perspective(1.2, 16.0 / 9.0, 0.1, 1000.0);
        camera.view_proj = view_proj.to_cols_array();
        let camera = [camera.with_coordinate_space(space); 2];
        // `RayFogGlobals`: the stats counters are slots 0 to 2.
        let mut globals = [0_u32; 40];
        globals[25..28].copy_from_slice(&[0, 1, 2]);

        let camera = self.buffer(bytemuck::cast_slice(&camera), storage);
        let globals = self.buffer(bytemuck::cast_slice(&globals), wgpu::BufferUsages::UNIFORM);
        let lights = self.buffer(bytemuck::cast_slice(lights), storage);
        let global_rows = self.buffer(bytemuck::cast_slice(globals_in), storage);
        let volume_rows = self.buffer(bytemuck::cast_slice(rows), storage);
        let resolved = self.buffer(&vec![0; RESOLVED_WORDS * 4], storage);
        let stats = self.buffer(&[0; 16], storage);
        let sky = self.buffer(
            &[0; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize],
            wgpu::BufferUsages::UNIFORM,
        );
        let bound: [(u32, &wgpu::Buffer); 8] = [
            (0, &camera),
            (1, &globals),
            (2, &lights),
            (8, &global_rows),
            (9, &volume_rows),
            (10, &resolved),
            (16, &stats),
            (22, &sky),
        ];
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &bound.map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }),
        });
        let size = (RESOLVED_WORDS * 4 + 16) as u64;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&resolved, 0, &readback, 0, (RESOLVED_WORDS * 4) as u64);
        encoder.copy_buffer_to_buffer(&stats, 0, &readback, (RESOLVED_WORDS * 4) as u64, 16);
        self.queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let words: &[u32] = bytemuck::cast_slice(&data);
        let count = words[4] as usize;
        assert_eq!(
            words[RESOLVED_WORDS], words[4],
            "the marched count is the stat's"
        );
        assert_eq!(
            words[RESOLVED_WORDS + 1],
            words[6],
            "the dropped count is the stat's"
        );
        Answer {
            global: words[0],
            sun: words[2],
            lamp: if words[8] == 1 {
                words[8 + 64]
            } else {
                u32::MAX
            },
            marched: words[LIST_AT..LIST_AT + count].to_vec(),
            dropped: words[6],
            rows_full_counted: words[RESOLVED_WORDS + 2],
        }
    }
}

/// A unit box `distance` metres ahead, `side` metres to the right.
fn ahead(distance: f32, side: f32, density: f32) -> RayFogVolumeRow {
    let mut row = RayFogVolumeRow::placed(
        Vec3::new(side, 0.0, -distance),
        Quat::IDENTITY,
        Vec3::splat(0.5),
    );
    row.density = density;
    row
}

#[test]
fn a_view_marches_the_nearest_volumes_it_sees() {
    let Some(resolve) = Resolve::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // No more than the list: all of them, in row order (today's order).
    let few: Vec<_> = (0..40).map(|i| ahead(100.0 - i as f32, 0.0, 0.1)).collect();
    let answer = resolve.run(&few);
    assert_eq!(answer.marched, (0..40).collect::<Vec<_>>());
    assert_eq!(answer.dropped, 0);

    // 200, stored in a scrambled order (row i is at distance 10 + (i * 77 mod 200)):
    // the 64 nearest are marched, listed in row order.
    let many: Vec<_> = (0..200u32)
        .map(|i| ahead(10.0 + ((i * 77) % 200) as f32, 0.0, 0.1))
        .collect();
    let answer = resolve.run(&many);
    let nearest: Vec<u32> = (0..200).filter(|i| (i * 77) % 200 < MAX_VOLUMES).collect();
    assert_eq!(answer.marched, nearest);
    assert_eq!(answer.dropped, 200 - MAX_VOLUMES);

    // Behind the camera and far off to the side are not candidates at all.
    let mut rows: Vec<_> = (0..100).map(|i| ahead(-5.0 - i as f32, 0.0, 0.1)).collect();
    rows.push(ahead(5.0, 500.0, 0.1));
    rows.push(ahead(50.0, 0.0, 0.1));
    let answer = resolve.run(&rows);
    assert_eq!(answer.marched, vec![101]);
    assert_eq!(answer.dropped, 0);

    // At the same distance, the denser first: the last 64 rows.
    let dense: Vec<_> = (0..100)
        .map(|i| ahead(20.0, 0.0, 0.01 + i as f32 * 0.001))
        .collect();
    let answer = resolve.run(&dense);
    assert_eq!(answer.marched, (100 - MAX_VOLUMES..100).collect::<Vec<_>>());
}

#[test]
fn any_number_of_volumes_is_bounded_work() {
    let Some(resolve) = Resolve::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // Every row nearer than the one before: the worst case for the ordering.
    let count = 4 * MAX_SCENE_VOLUMES;
    let rows: Vec<_> = (0..count)
        .map(|i| ahead((count - i) as f32 * 0.1 + 1.0, 0.0, 0.1))
        .collect();
    // The first run also pays the pipeline's compile.
    resolve.run(&rows);
    let start = std::time::Instant::now();
    let answer = resolve.run(&rows);
    let took = start.elapsed();
    assert!(took < std::time::Duration::from_secs(5), "{took:?}");
    assert_eq!(answer.marched.len(), MAX_VOLUMES as usize);
    // Rows past the scan are not looked at, and the view says the rows are full.
    assert_eq!(answer.marched.last(), Some(&(MAX_SCENE_VOLUMES - 1)));
    assert_eq!(answer.dropped, MAX_SCENE_VOLUMES - MAX_VOLUMES);
    assert_eq!(answer.rows_full_counted, 1);
}

/// A view takes the volumes, the global row and the lights of its own space.
#[test]
fn a_view_marches_the_fog_of_its_space() {
    let Some(resolve) = Resolve::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let volumes = [0, 3, 0, 3].map(|space| RayFogVolumeRow {
        space,
        ..ahead(10.0, 0.0, 0.1)
    });
    let globals = [0, 3].map(|space| RayFogRow {
        space,
        ..Default::default()
    });
    // A sun and a lamp of the world, then those of the space 3.
    let light = |kind: LightType, space: u32| GpuLight {
        position_range: [0.0, 0.0, -10.0, 20.0],
        direction_outer: [0.0, -1.0, 0.0, 0.0],
        color_intensity: [1.0; 4],
        light_type: kind as u32,
        god_rays_enabled: 1,
        shadow_index: u32::MAX,
        _pad: space << 23,
        ..GpuLight::default()
    };
    let lights = [
        light(LightType::Directional, 0),
        light(LightType::Point, 0),
        light(LightType::Directional, 3),
        light(LightType::Point, 3),
    ];
    let none = u32::MAX;
    for (space, marched, global, sun, lamp) in [
        (Some(0), vec![0, 2], 0, 0, 1),
        (Some(3), vec![1, 3], 1, 2, 3),
        (Some(5), vec![], none, none, none),
    ] {
        let answer = resolve.run_in(&volumes, &globals, &lights, space);
        assert_eq!(answer.marched, marched, "{space:?}");
        assert_eq!((answer.global, answer.sun), (global, sun), "{space:?}");
        assert_eq!(answer.lamp, lamp, "{space:?}");
        assert_eq!(answer.dropped, 0, "{space:?}");
    }
    let every = resolve.run_in(&volumes, &globals, &lights, None);
    assert_eq!(every.marched, vec![0, 1, 2, 3]);
    assert_eq!((every.global, every.sun), (0, 0));
}
