//! The ray tier's ray query on a real TLAS: a cut-out blocks only where its
//! alpha is opaque. Needs hardware ray queries: without them the test returns
//! at once.

use std::sync::Arc;

use helio_core::{BlasGeometry, BlasManager, BlasSegment, TlasInstanceInput, TlasManager};
use helio_mesh_api::{PackedVertex, RayInstance, RAY_INSTANCE_MASKED};
use wgpu::util::DeviceExt;

use super::CutOuts;
use crate::pass::{with_cut_out_alpha, RAYS_SHADER};
use crate::RayFogPass;

fn gpu() -> Option<(Arc<wgpu::Device>, wgpu::Queue)> {
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    if !adapter
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    {
        eprintln!("no ray queries on {:?}: skipped", adapter.get_info().name);
        return None;
    }
    let limits = adapter.limits();
    let bindless = adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY | bindless,
        required_limits: wgpu::Limits {
            max_buffer_size: limits.max_buffer_size.min(u32::MAX as u64),
            ..limits
        },
        // wgpu's ray queries are experimental.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), queue))
}

/// A material row: no textures but `base`, alpha-tested with `flags`.
fn material(base: u32, flags: u32) -> helio_mats::GpuMaterial {
    let none = helio_mats::GpuMaterial::NO_TEXTURE;
    helio_mats::GpuMaterial {
        base_color: [1.0; 4],
        emissive: [0.0; 4],
        roughness_metallic: [0.5, 0.0, 1.5, 0.0],
        tex_base_color: base,
        tex_normal: none,
        tex_roughness: none,
        tex_emissive: none,
        tex_occlusion: none,
        workflow: 0,
        flags,
        material_class: 0,
        class_params: [0.0; 4],
    }
}

/// The test shader around `ray_fog_rays.wgsl`: one ray straight down (-z) per
/// origin.
const BODY: &str = "//!use helio_prelude
@group(0) @binding(0) var acc_struct: acceleration_structure;
@group(0) @binding(1) var<storage, read> origins: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> blocked: array<u32>;
var<private> rays_cut: u32;

@compute @workgroup_size(1)
fn cs_test(@builtin(global_invocation_id) id: vec3<u32>) {
    blocked[id.x] = u32(ray_fog_blocked(origins[id.x].xyz, vec3<f32>(0.0, 0.0, -1.0), 10.0));
}
";

/// Three quads in the z = 0 plane, side by side along x: a cut-out whose left
/// half is opaque (x 0), an opaque one (x 4) and a non-opaque sheet that is
/// no cut-out (x 8). Rays fall on each and past them all.
#[test]
fn a_cut_out_blocks_light_only_where_it_is_opaque() {
    let Some((device, queue)) = gpu() else { return };
    let init = |label, contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    };

    // One quad in object space, shared by the three instances' indices.
    let vertex = |x: f32, y: f32| {
        let mut vertex = PackedVertex {
            position: [x, y, 0.0],
            tex_coords0: [(x + 1.0) / 2.0, (y + 1.0) / 2.0],
            ..Default::default()
        };
        vertex.set_bitangent_sign(1.0);
        vertex
    };
    let corners = [
        vertex(-1.0, -1.0),
        vertex(1.0, -1.0),
        vertex(1.0, 1.0),
        vertex(-1.0, 1.0),
    ];
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT;
    let vertices = init("vertices", bytemuck::cast_slice(&corners), usage);
    let indices = init(
        "indices",
        bytemuck::cast_slice(&[0u32, 1, 2, 0, 2, 3]),
        usage,
    );
    // (flags, material, BLAS opaque)
    let quads = [
        (RAY_INSTANCE_MASKED, 0u32, false),
        (0, 1, true),
        (0, 1, false),
    ];
    let rows: Vec<RayInstance> = quads
        .iter()
        .enumerate()
        .map(|(k, &(flags, material, _))| RayInstance {
            first_index: 0,
            base_vertex: 0,
            flags,
            material,
            transmission: [0.0; 3],
            instance: k as u32,
            skinned_vertex: 0,
            program: 0,
            emitter: 0,
            _pad: 0,
        })
        .collect();
    let instances = init(
        "instances",
        bytemuck::cast_slice(&rows),
        wgpu::BufferUsages::STORAGE,
    );
    let mut blas = BlasManager::new(device.clone());
    let mut tlas = TlasManager::new(device.clone(), quads.len() as u32);
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut inputs = Vec::new();
    for (k, &(_, _, opaque)) in quads.iter().enumerate() {
        blas.build(
            k as u64,
            &mut encoder,
            vec![BlasSegment {
                geometry: BlasGeometry {
                    positions_revision: 0,
                    topology_revision: 0,
                    vertices: &vertices,
                    first_vertex: 0,
                    vertex_count: 4,
                    vertex_stride: PackedVertex::STRIDE,
                    indices: Some(&indices),
                    first_index: 0,
                    index_count: 6,
                },
                opaque,
            }],
            helio_core::Movability::Static,
        )
        .unwrap();
        let x = 4.0 * k as f32;
        inputs.push(TlasInstanceInput {
            geometry_id: k as u64,
            custom_data: k as u32,
            transform: [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        });
    }
    tlas.build_masked(&mut encoder, &inputs, &blas, &[0xff; 3])
        .unwrap();
    queue.submit([encoder.finish()]);

    // The cut-out's alpha: the left half opaque, the right half clear.
    let size = wgpu::Extent3d {
        width: 64,
        height: 64,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("alpha"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let texels: Vec<u8> = (0..64 * 64)
        .flat_map(|i| [255, 255, 255, if i % 64 < 32 { 255 } else { 0 }])
        .collect();
    queue.write_texture(
        texture.as_image_copy(),
        &texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * 64),
            rows_per_image: None,
        },
        size,
    );
    let view = texture.create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let material_rows = init(
        "materials",
        bytemuck::cast_slice(&[
            material(
                0,
                helio_mats::FLAG_ALPHA_TEST | helio_mats::FLAG_DOUBLE_SIDED,
            ),
            material(helio_mats::GpuMaterial::NO_TEXTURE, 0),
        ]),
        wgpu::BufferUsages::STORAGE,
    );
    // One metadata row whose `params.w = -1` takes each material row's
    // texture ids with identity UVs.
    let mut metadata = [0u32; helio_mats::vg_alpha::MATERIAL_TEXTURE_WORDS as usize];
    metadata[metadata.len() - 1] = (-1f32).to_bits();
    let metadata = init(
        "material textures",
        bytemuck::cast_slice(&metadata),
        wgpu::BufferUsages::STORAGE,
    );
    let mut cut_outs = CutOuts::new(&device);
    let stand_in = helio_mats::MaterialStandIn::new(&device, &queue);
    let views = vec![&view; cut_outs.binding.max_textures];
    let textures = helio_mats::MaterialTextureBindings {
        material_textures: &metadata,
        texture_views: &views,
        sampler: &sampler,
        entries: stand_in.textures().entries,
        graph_textures: stand_in.textures().graph_textures,
        demand: stand_in.textures().demand,
        feedback: stand_in.textures().feedback,
        feedback_origin: [0, 0],
        version: 0,
    };
    let (meshes_group, materials_group) = cut_outs.bind(
        &device,
        &queue,
        [
            Some(instances.clone()),
            Some(vertices.clone()),
            Some(indices.clone()),
            None,
            None,
            None,
        ],
        Some((&material_rows, textures)),
    );

    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let storage = |read_only| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(
                0,
                wgpu::BindingType::AccelerationStructure {
                    vertex_return: false,
                },
            ),
            entry(1, storage(true)),
            entry(2, storage(false)),
        ],
    });
    let source = with_cut_out_alpha(&format!("{BODY}{RAYS_SHADER}"), cut_outs.binding);
    let module = helio_core::shader::module_with(
        &device,
        "ray fog rays",
        &source,
        &RayFogPass::march_rt_snippets(false),
    );
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[
            Some(&layout),
            Some(&cut_outs.meshes_layout),
            Some(&cut_outs.materials_layout),
        ],
        immediate_size: 0,
    });
    let pipeline = helio_core::shader::create_compute_pipeline(
        &device,
        wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cs_test"),
            compilation_options: Default::default(),
            cache: None,
        },
    );

    // x of each ray and whether it is blocked.
    let cases: [(f32, u32); 5] = [
        (-0.5, 1), // the cut-out where it is opaque
        (0.5, 0),  // the cut-out where it is clear
        (4.0, 1),  // the opaque quad
        (8.0, 0),  // the sheet
        (12.0, 0), // nothing
    ];
    let origins: Vec<[f32; 4]> = cases.iter().map(|&(x, _)| [x, 0.3, 2.0, 0.0]).collect();
    let origins = init(
        "origins",
        bytemuck::cast_slice(&origins),
        wgpu::BufferUsages::STORAGE,
    );
    let bytes = 4 * cases.len() as u64;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: tlas.tlas().unwrap().as_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: origins.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_bind_group(1, &meshes_group, &[]);
        pass.set_bind_group(2, &materials_group, &[]);
        pass.dispatch_workgroups(cases.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    let got: &[u32] = bytemuck::cast_slice(&data);
    let want: Vec<u32> = cases.iter().map(|&(_, blocked)| blocked).collect();
    assert_eq!(got, want.as_slice());
}
