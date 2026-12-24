//! The traced fog ([`VolumetricFogPass::traced`]) through the production pass
//! on a device with ray queries: a wall in the frame's TLAS cuts a sun's and a
//! lamp's light in the medium behind it and glass tints it; a light without
//! traced shadows keeps it; the taps a froxel takes in turn average to what it
//! takes at once; a wall put up or taken down shows in its first frame, and a
//! frame without a TLAS is lit. Without ray queries each test returns at once.

use std::sync::Arc;

use glam::{Mat4, Vec3};
use helio_core::{
    BlasGeometry, BlasManager, BlasSegment, BufferHandle, BufferKey, GpuCameraUniforms, RenderPass,
    ResourceKey, SceneBufferProjection, SceneInput, TlasInstanceInput, TlasManager,
};
use helio_light_api::{GpuLight, LightType, LIGHT_LIST};
use helio_mesh_api::{RayInstance, MESH_INDICES, MESH_VERTICES, RAY_INSTANCES};
use helio_pass_volumetric_fog::{
    GlobalFogRow, VolumetricFogPass, GLOBAL_FOG_MEDIA, VOLUMETRIC_FOG_SETTINGS,
};
use wgpu::util::DeviceExt;

/// The device; none without ray queries.
fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    if !adapter
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        eprintln!("no ray queries on {:?}: skipped", adapter.get_info().name);
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY
            | adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES,
        required_limits: adapter.limits(),
        // wgpu's ray queries are experimental, and what this test is about.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .expect("a device with the adapter's own limits");
    Some((Arc::new(device), Arc::new(queue)))
}

/// What the wall is.
#[derive(Clone, Copy, PartialEq)]
enum Wall {
    None,
    /// The whole view's length, or up to `z` of it.
    Solid {
        far: f32,
    },
    Glass([f32; 3]),
}

/// The plane `x = 3`, right of the camera, which looks down -Z.
const WALL_X: f32 = 3.0;

/// A camera in uniform fog, a light and a wall, drawn frame after frame.
struct Rig {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    camera: wgpu::Buffer,
    data: GpuCameraUniforms,
    projection: SceneBufferProjection,
    frame: u64,
    lights: wgpu::Buffer,
    graph: helio_core::RenderGraph,
    output: wgpu::Buffer,
    target: wgpu::TextureView,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
}

impl SceneInput for Rig {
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

/// Publishes the frame's TLAS and its rows, as the meshes' projection does.
#[derive(Default)]
struct Casters {
    built: Option<(BlasManager, TlasManager, wgpu::Buffer)>,
}

impl RenderPass for Casters {
    fn name(&self) -> &'static str {
        "Casters"
    }
    fn writes(&self) -> &'static [&'static str] {
        &[helio_core::resource_keys::RENDER_ENVIRONMENT, RAY_INSTANCES]
    }
    fn publish<'a>(&self, registry: &mut helio_core::ResourceRegistry<'a>) {
        let Some((_, tlas, rows)) = &self.built else {
            return;
        };
        // The pass outlives the frame it publishes to.
        let tlas: &'a wgpu::Tlas = unsafe { std::mem::transmute(tlas.tlas().unwrap()) };
        let rows: &'a wgpu::Buffer = unsafe { std::mem::transmute(rows) };
        registry.write(
            helio_core::resource_keys::render_environment(),
            helio_core::RenderEnvironment {
                clear_color: [0.0; 4],
                ambient_color: [0.0; 3],
                ambient_intensity: 0.0,
                tlas: Some(tlas),
            },
            "Casters",
        );
        registry.write_buffer(ResourceKey::new(RAY_INSTANCES), rows, "Casters");
    }
    fn execute(&mut self, _ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        Ok(())
    }
}

/// Copies the light the middle column of the grid sends the camera: the
/// integrated scattering at its last slice.
struct ReadFog {
    pipeline: wgpu::ComputePipeline,
    output: wgpu::Buffer,
}

impl RenderPass for ReadFog {
    fn name(&self) -> &'static str {
        "ReadFog"
    }
    fn reads(&self) -> &'static [&'static str] {
        &[helio_pass_volumetric_fog::FOG_ACCUM]
    }
    fn execute(&mut self, ctx: &mut helio_core::PassContext) -> helio_core::Result<()> {
        let view = ctx
            .registry
            .get(ResourceKey::new(helio_pass_volumetric_fog::FOG_ACCUM))
            .unwrap();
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

impl Rig {
    fn new() -> Option<Self> {
        let (device, queue) = gpu()?;
        let init = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("traced shafts"),
                contents,
                usage,
            })
        };
        let rows = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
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
        let camera = init(bytemuck::cast_slice(&[data; 2]), rows);
        let lights = init(bytemuck::bytes_of(&GpuLight::default()), rows);
        let medium = init(
            bytemuck::bytes_of(&GlobalFogRow {
                enabled: 1,
                extinction: 0.05,
                albedo: [1.0; 3],
                ..Default::default()
            }),
            rows,
        );
        let settings = init(
            bytemuck::bytes_of(&helio_pass_volumetric_fog::VolumetricFogSettingsRow {
                max_distance: 40.0,
                ..Default::default()
            }),
            rows,
        );
        // The mesh pool's vertices (`PackedVertex`), positions first.
        let pool = rows | wgpu::BufferUsages::BLAS_INPUT;
        let stride = helio_mesh_api::PackedVertex::STRIDE as usize;
        let mut words = vec![0u8; stride * 4];
        for (i, (y, z)) in [(-1.0f32, 0.0f32), (1.0, 0.0), (1.0, -1.0), (-1.0, -1.0)]
            .into_iter()
            .enumerate()
        {
            words[i * stride..i * stride + 12].copy_from_slice(bytemuck::cast_slice(&[0.0, y, z]));
        }
        let vertices = init(&words, pool);
        let indices = init(bytemuck::cast_slice(&[0u32, 1, 2, 0, 2, 3]), pool);
        let handles = [
            (LIGHT_LIST, &lights),
            (GLOBAL_FOG_MEDIA.name(), &medium),
            (VOLUMETRIC_FOG_SETTINGS.name(), &settings),
            (MESH_VERTICES.name(), &vertices),
            (MESH_INDICES.name(), &indices),
        ]
        .map(|(name, buffer)| {
            (
                BufferKey::of(name),
                BufferHandle {
                    buffer: buffer.clone(),
                    epoch: 0,
                    row_bytes: 16,
                    content_generation: 0,
                },
            )
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let module = helio_core::shader::module(&device, "read fog", READ);
        let mut graph = helio_core::RenderGraph::new_with_external_device(&device, &queue);
        graph.add_pass(Box::new(Casters::default()));
        graph.add_pass(Box::new(VolumetricFogPass::traced(&device, &queue)));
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
        Some(Self {
            camera,
            data,
            projection: SceneBufferProjection::from_handles(handles),
            frame: 0,
            lights,
            graph,
            output,
            target,
            vertices,
            indices,
            device,
            queue,
        })
    }

    fn light(&self, light: GpuLight) {
        self.queue
            .write_buffer(&self.lights, 0, bytemuck::bytes_of(&light));
    }

    /// The TLAS with `wall` in it.
    fn wall(&mut self, wall: Wall) {
        // Behind the camera to past the medium's range.
        let far = match wall {
            Wall::Solid { far } => far,
            _ => -100.0,
        };
        let transmission = match wall {
            Wall::Glass(tint) => tint,
            _ => [0.0; 3],
        };
        let rows = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ray instances"),
                contents: bytemuck::bytes_of(&RayInstance {
                    transmission,
                    ..bytemuck::Zeroable::zeroed()
                }),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let mut blas = BlasManager::new(self.device.clone());
        let mut tlas = TlasManager::new(self.device.clone(), 1);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        blas.build(
            0,
            &mut encoder,
            vec![BlasSegment {
                geometry: BlasGeometry {
                    positions_revision: 0,
                    topology_revision: 0,
                    vertices: &self.vertices,
                    first_vertex: 0,
                    vertex_count: 4,
                    vertex_stride: helio_mesh_api::PackedVertex::STRIDE,
                    indices: Some(&self.indices),
                    first_index: 0,
                    index_count: 6,
                },
                opaque: transmission == [0.0; 3],
            }],
            helio_core::Movability::Static,
        )
        .unwrap();
        let near = 10.0;
        let placed = TlasInstanceInput {
            geometry_id: 0,
            custom_data: 0,
            transform: [
                1.0,
                0.0,
                0.0,
                WALL_X,
                0.0,
                100.0,
                0.0,
                0.0,
                0.0,
                0.0,
                near - far,
                near,
            ],
        };
        let instances = if wall == Wall::None {
            vec![]
        } else {
            vec![placed]
        };
        let masks = vec![helio_mesh_api::ray_instance_mask(0, false); instances.len()];
        tlas.build_masked(&mut encoder, &instances, &blas, &masks)
            .unwrap();
        self.queue.submit([encoder.finish()]);
        self.graph.find_pass_mut::<Casters>().unwrap().built = Some((blas, tlas, rows));
    }

    /// Draws a frame and reads the light the medium sends down the middle.
    fn draw(&mut self) -> Vec3 {
        self.frame += 1;
        let target = self.target.clone();
        let mut graph = std::mem::replace(
            &mut self.graph,
            helio_core::RenderGraph::new_with_external_device(&self.device, &self.queue),
        );
        graph.execute(self, &target, &target).unwrap();
        self.graph = graph;
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.output, 0, &read, 0, 16);
        self.queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
        let v: &[f32] = bytemuck::cast_slice(&bytes);
        Vec3::new(v[0], v[1], v[2])
    }

    /// A first frame's light: no history, every tap at once.
    fn first(&mut self) -> Vec3 {
        let (device, queue) = (self.device.clone(), self.queue.clone());
        *self.graph.find_pass_mut::<VolumetricFogPass>().unwrap() =
            VolumetricFogPass::traced(&device, &queue);
        self.draw()
    }
}

/// A light whose shafts the fog shows, their shadows at full strength, and
/// bright: the froxels are half floats, whose steps show in a dim one.
fn shafts(mut light: GpuLight) -> GpuLight {
    light.god_rays_enabled = 1;
    light.god_rays_density = 1.0;
    light.god_rays_weight = 1.0;
    light.god_rays_exposure = 1.0;
    light.god_rays_decay = 1.0;
    light
}

/// A sun shining along -X: from behind the wall.
fn sun() -> GpuLight {
    shafts(GpuLight {
        light_type: LightType::Directional as u32,
        direction_outer: [-1.0, 0.0, 0.0, 0.0],
        color_intensity: [1.0, 1.0, 1.0, 1e5],
        ..Default::default()
    })
}

/// A lamp behind the wall.
fn lamp() -> GpuLight {
    shafts(GpuLight {
        light_type: LightType::Point as u32,
        position_range: [WALL_X + 3.0, 0.0, -10.0, 60.0],
        color_intensity: [1.0, 1.0, 1.0, 1e7],
        ..Default::default()
    })
}

#[test]
fn a_wall_cuts_the_light_behind_it_and_glass_tints_it() {
    let Some(mut rig) = Rig::new() else { return };
    let bare = {
        rig.light(sun());
        rig.first()
    };
    assert!(
        bare.min_element() > 0.0,
        "a frame without a TLAS is lit: {bare}"
    );
    for (name, light) in [("sun", sun()), ("lamp", lamp())] {
        rig.light(light);
        rig.wall(Wall::None);
        let open = rig.first();
        assert!(open.min_element() > 0.0, "{name}: {open}");
        rig.wall(Wall::Solid { far: -100.0 });
        assert_eq!(rig.first(), Vec3::ZERO, "{name}: behind the wall");
        let tint = Vec3::new(0.75, 0.5, 0.25);
        rig.wall(Wall::Glass(tint.to_array()));
        let glass = rig.first() / open;
        assert!((glass - tint).abs().max_element() < 5e-3, "{name}: {glass}");

        rig.wall(Wall::Solid { far: -100.0 });
        let mut unshadowed = light;
        unshadowed.set_ray_traced_shadows(false);
        rig.light(unshadowed);
        assert_eq!(rig.first(), open, "{name}: casts no shadow");
        let mut half = light;
        half.god_rays_decay = 0.5;
        rig.light(half);
        let share = rig.first() / open;
        assert!((share - 0.5).abs().max_element() < 5e-3, "{name}: {share}");
    }
}

/// The taps a froxel takes in turn average to the four a first frame takes: a
/// wall that ends inside the medium, so froxels at its shadow's edge see it on
/// some taps alone.
#[test]
fn taps_in_turn_average_to_the_taps_at_once() {
    let Some(mut rig) = Rig::new() else { return };
    rig.light(sun());
    rig.wall(Wall::None);
    let open = rig.first();
    rig.wall(Wall::Solid { far: -11.3 });
    let once = rig.first();
    assert!(
        once.x > 0.05 * open.x && once.x < 0.95 * open.x,
        "{once} of {open}"
    );
    for frame in 0..80 {
        let turn = rig.draw();
        assert!(
            (turn - once).abs().max_element() < 0.01 * once.x,
            "frame {frame}: {turn} against {once}"
        );
    }
}

/// A shadow is not a fade: light that was there is gone in the frame a wall
/// stops it, and there in the frame it opens.
#[test]
fn a_wall_put_up_darkens_the_fog_that_frame() {
    let Some(mut rig) = Rig::new() else { return };
    rig.light(sun());
    rig.wall(Wall::None);
    let open = rig.first();
    for _ in 0..8 {
        rig.draw();
    }
    rig.wall(Wall::Solid { far: -100.0 });
    assert_eq!(rig.draw(), Vec3::ZERO, "nothing is lit behind it");
    rig.draw();
    rig.wall(Wall::None);
    let back = rig.draw();
    assert!(back.x > 0.0 && back.x <= open.x, "{back} of {open}");
}
