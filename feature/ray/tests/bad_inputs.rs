//! The shaders fed what they must survive, on a GPU: lights and rows that are
//! not numbers, a sum too large for the history's texels, and non-finite texels
//! already in the march's result or the history. Nothing non-finite may be
//! stored, and a pixel the march gives up on is counted. Needs a GPU adapter
//! (lavapipe works); skips without one.

use glam::Mat4;
use helio_core::GpuCameraUniforms;
use helio_light_api::{GpuLight, LightType};
use helio_pass_ray_fog::{RayFogPass, RayFogRow};
use wgpu::util::DeviceExt;

#[path = "../../tests/support/air.rs"]
mod air;

const MARCH: &str = include_str!("../shaders/ray_fog_march.wgsl");
const TEMPORAL: &str = include_str!("../shaders/ray_fog_temporal.wgsl");
const COMPOSITE: &str = include_str!("../shaders/ray_fog_composite.wgsl");

/// The march grid and the textures: one workgroup.
const SIDE: u32 = 8;
const PIXELS: usize = (SIDE * SIDE) as usize;
/// Half floats: a quiet NaN, infinity, the largest finite value.
const HALF_NAN: u16 = 0x7e00;
const HALF_INF: u16 = 0x7c00;
const HALF_MAX: f32 = 65504.0;
/// The stats slot the march counts its non-finite pixels in (after the eight
/// the other counters take).
const NONFINITE_SLOT: u32 = 8;

fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let frac = f32::from(bits & 0x3ff);
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 if frac == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// A positive normal half float (or 0) of a value the tests write.
fn to_half(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    ((exp as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

/// The camera at the origin looking along -Z, still since the last frame.
fn cameras() -> [GpuCameraUniforms; 2] {
    let proj = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1);
    let mut camera: GpuCameraUniforms = bytemuck::Zeroable::zeroed();
    camera.view = Mat4::IDENTITY.to_cols_array();
    camera.proj = proj.to_cols_array();
    camera.view_proj = proj.to_cols_array();
    camera.inv_view_proj = proj.inverse().to_cols_array();
    camera.prev_view_proj = proj.to_cols_array();
    [camera; 2]
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        Some(Self { device, queue })
    }

    fn buffer(&self, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage,
            })
    }

    fn texture(
        &self,
        size: [u32; 3],
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: size[2],
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    /// An `Rgba16Float` texture of `SIDE` x `SIDE` holding `texels` (half bits).
    fn halves(&self, texels: &[[u16; 4]]) -> wgpu::Texture {
        let texture = self.texture(
            [SIDE, SIDE, 1],
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        self.queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIDE * 8),
                rows_per_image: Some(SIDE),
            },
            wgpu::Extent3d {
                width: SIDE,
                height: SIDE,
                depth_or_array_layers: 1,
            },
        );
        texture
    }

    /// Submits `encoder` and returns the texels of an `Rgba16Float` `texture`
    /// and the first 16 words of `words`.
    fn finish(
        &self,
        mut encoder: wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        words: Option<&wgpu::Buffer>,
    ) -> (Vec<[f32; 4]>, [u32; 16]) {
        // A row of 8 texels, padded to the copy alignment.
        const ROW: u32 = 256;
        let texels = u64::from(ROW * SIDE);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: texels + 64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ROW),
                    rows_per_image: Some(SIDE),
                },
            },
            wgpu::Extent3d {
                width: SIDE,
                height: SIDE,
                depth_or_array_layers: 1,
            },
        );
        if let Some(words) = words {
            encoder.copy_buffer_to_buffer(words, 0, &readback, texels, 64);
        }
        self.queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let halves: &[u16] = bytemuck::cast_slice(&data[..texels as usize]);
        let pixels = (0..PIXELS)
            .map(|i| {
                let at = (i / SIDE as usize) * (ROW as usize / 2) + (i % SIDE as usize) * 4;
                std::array::from_fn(|c| half(halves[at + c]))
            })
            .collect();
        let tail: &[u32] = bytemuck::cast_slice(&data[texels as usize..]);
        (pixels, std::array::from_fn(|i| tail[i]))
    }
}

struct March {
    /// The march's scatter and mean distance.
    pixels: Vec<[f32; 4]>,
    /// Pixels it counted as not a number.
    nonfinite: u32,
}

/// The resolve and the march of one sun over a global row, against the sky and
/// with no shadow atlas (everything lit).
fn march(gpu: &Gpu, sun: GpuLight, row: RayFogRow) -> March {
    let no_sky = [0; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize];
    march_under(gpu, sun, row, &no_sky)
}

/// [`march`] under the frame's sky `sky` (`SkyFrame`).
fn march_under(gpu: &Gpu, sun: GpuLight, row: RayFogRow, sky: &[u8]) -> March {
    let module = helio_core::shader::module_with(
        &gpu.device,
        "Ray Fog bad inputs",
        MARCH,
        &RayFogPass::march_snippets(),
    );
    let pipeline = |entry: &str| {
        gpu.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
    };
    let (resolve, march) = (pipeline("cs_resolve"), pipeline("cs_march"));

    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    // `RayFogGlobals`, 32 words: stat slots 0..4, grid, frame, 16 steps, 120 m,
    // then the other counters' slots.
    let mut globals = [0_u32; 32];
    globals[8..16].copy_from_slice(&[0, 1, 2, 3, SIDE, SIDE, SIDE * 4, SIDE * 4]);
    globals[18] = 16;
    globals[22] = 4;
    globals[23] = 120.0_f32.to_bits();
    globals[25..29].copy_from_slice(&[5, 6, 7, NONFINITE_SLOT]);

    let cameras = gpu.buffer(bytemuck::cast_slice(&cameras()), storage);
    let globals = gpu.buffer(bytemuck::cast_slice(&globals), wgpu::BufferUsages::UNIFORM);
    let lights = gpu.buffer(bytemuck::bytes_of(&sun), storage);
    let matrices = gpu.buffer(&[0; 96], storage);
    let global_rows = gpu.buffer(bytemuck::bytes_of(&row), storage);
    let volume_rows = gpu.buffer(&[0; 160], storage);
    let resolved = gpu.buffer(&vec![0; (8 + 64 + 512 + 64 + 8) * 4], storage);
    let stats = gpu.buffer(&[0; 64], storage);
    let wind = gpu.buffer(&[0; 48], storage);
    let sky = gpu.buffer(sky, wgpu::BufferUsages::UNIFORM);

    let binding = wgpu::TextureUsages::TEXTURE_BINDING;
    // A 1x1 atlas reads as lit; a zeroed depth is the sky (reversed Z).
    let array = wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    };
    let atlas = gpu
        .texture([1, 1, 1], wgpu::TextureFormat::Depth32Float, binding)
        .create_view(&array);
    let depth = gpu
        .texture(
            [SIDE * 4, SIDE * 4, 1],
            wgpu::TextureFormat::Depth32Float,
            binding,
        )
        .create_view(&Default::default());
    let noise = gpu
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 4,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: binding,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let written = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC;
    let target = |format| gpu.texture([SIDE, SIDE, 1], format, written);
    let scatter = target(wgpu::TextureFormat::Rgba16Float);
    let scatter_view = scatter.create_view(&Default::default());
    let info = target(wgpu::TextureFormat::Rgba16Float).create_view(&Default::default());
    let out_depth = target(wgpu::TextureFormat::R32Float).create_view(&Default::default());
    let compare = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    let filtering = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let view = wgpu::BindingResource::TextureView;
    let all = [
        (0, cameras.as_entire_binding()),
        (1, globals.as_entire_binding()),
        (2, lights.as_entire_binding()),
        (18, matrices.as_entire_binding()),
        (19, view(&atlas)),
        (20, view(&atlas)),
        (21, wgpu::BindingResource::Sampler(&compare)),
        (7, view(&depth)),
        (8, global_rows.as_entire_binding()),
        (9, volume_rows.as_entire_binding()),
        (10, resolved.as_entire_binding()),
        (11, view(&noise)),
        (12, wgpu::BindingResource::Sampler(&filtering)),
        (13, view(&scatter_view)),
        (14, view(&info)),
        (15, view(&out_depth)),
        (16, stats.as_entire_binding()),
        (17, wind.as_entire_binding()),
        (22, sky.as_entire_binding()),
    ];
    // The pipelines' own layouts hold only what each entry point uses.
    let group = |pipeline: &wgpu::ComputePipeline, used: &[u32]| {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &all
                .iter()
                .filter(|(binding, _)| used.contains(binding))
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                })
                .collect::<Vec<_>>(),
        })
    };
    let resolve_group = group(&resolve, &[0, 1, 2, 8, 9, 10, 16, 22]);
    let march_group = group(&march, &(0..22).collect::<Vec<_>>());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for (pipeline, group) in [(&resolve, &resolve_group), (&march, &march_group)] {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    let (pixels, words) = gpu.finish(encoder, &scatter, Some(&stats));
    March {
        pixels,
        nonfinite: words[NONFINITE_SLOT as usize],
    }
}

fn sun(color: [f32; 3], intensity: f32) -> GpuLight {
    GpuLight {
        direction_outer: [0.0, -1.0, 0.0, 0.0],
        color_intensity: [color[0], color[1], color[2], intensity],
        light_type: LightType::Directional as u32,
        god_rays_enabled: 1,
        shadow_index: u32::MAX,
        ..GpuLight::default()
    }
}

fn finite(pixels: &[[f32; 4]]) -> bool {
    pixels.iter().flatten().all(|v| v.is_finite())
}

#[test]
fn a_broken_light_or_row_adds_nothing_and_is_counted() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let healthy = march(&gpu, sun([1.0; 3], 3.0), RayFogRow::default());
    assert!(finite(&healthy.pixels));
    assert!(
        healthy.pixels.iter().all(|p| p[0] > 0.0),
        "{:?}",
        healthy.pixels[0]
    );
    assert_eq!(healthy.nonfinite, 0);

    let row_with = |change: fn(&mut RayFogRow)| {
        let mut row = RayFogRow::default();
        change(&mut row);
        row
    };
    let cases = [
        (
            "a NaN colour",
            sun([f32::NAN, 1.0, 1.0], 3.0),
            RayFogRow::default(),
        ),
        (
            "an infinite sun",
            sun([1.0; 3], f32::INFINITY),
            RayFogRow::default(),
        ),
        (
            "an infinite cap",
            sun([1.0; 3], 3.0),
            row_with(|r| r.tint[3] = f32::INFINITY),
        ),
        (
            "a NaN density",
            sun([1.0; 3], 3.0),
            row_with(|r| r.density = f32::NAN),
        ),
    ];
    for (what, light, row) in cases {
        let answer = march(&gpu, light, row);
        assert!(finite(&answer.pixels), "{what}: {:?}", answer.pixels[0]);
        assert!(
            answer.pixels.iter().all(|p| p[..3] == [0.0; 3]),
            "{what}: {:?}",
            answer.pixels[0]
        );
        assert_eq!(answer.nonfinite, PIXELS as u32, "{what}");
    }
}

/// The sun's shafts have the colour the air leaves of the sun, as the ground
/// has, and the same share of their cap.
#[test]
fn the_sun_crosses_the_frames_atmosphere() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // The sun stands straight up, over the thinnest air there is.
    let bare = march(&gpu, sun([1.0; 3], 100.0), RayFogRow::default());
    let sky = air::frame();
    let under = march_under(
        &gpu,
        sun([1.0; 3], 100.0),
        RayFogRow::default(),
        bytemuck::cast_slice(&sky),
    );
    let left = air::transmittance(1.0);
    assert!(left[0] / left[2] > 1.2, "{left:?}");
    for (with, without) in under.pixels.iter().zip(&bare.pixels) {
        for c in 0..3 {
            let share = with[c] / without[c];
            assert!(
                (share / left[c] - 1.0).abs() < 0.01,
                "channel {c}: {share} of the sun, the air leaves {}",
                left[c]
            );
        }
    }
}

/// A sum past any texel is still a number: it goes through the knee and is
/// stored as the texel's largest value, not as infinity and not as nothing.
#[test]
fn a_very_bright_sun_is_bright_not_black_and_not_infinite() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let row = RayFogRow {
        density: 1.0,
        ..Default::default()
    };
    let answer = march(&gpu, sun([1.0; 3], 1e9), row);
    assert!(finite(&answer.pixels), "{:?}", answer.pixels[0]);
    assert!(
        answer.pixels.iter().all(|p| p[0] == HALF_MAX),
        "{:?}",
        answer.pixels[0]
    );
    assert_eq!(answer.nonfinite, 0);
}

/// The temporal step over `current` and `history`, with the history valid.
fn temporal(gpu: &Gpu, current: &[[u16; 4]], history: &[[u16; 4]]) -> Vec<[f32; 4]> {
    let module =
        helio_core::shader::module_with(&gpu.device, "Ray Fog Temporal test", TEMPORAL, &[]);
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("cs_temporal"),
            compilation_options: Default::default(),
            cache: None,
        });
    // `TemporalParams`: blend, valid, the grid.
    let params = [0.1_f32.to_bits(), 1, SIDE, SIDE];
    let cameras = gpu.buffer(
        bytemuck::cast_slice(&cameras()),
        wgpu::BufferUsages::STORAGE,
    );
    let params = gpu.buffer(bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM);
    let current = gpu.halves(current).create_view(&Default::default());
    let history = gpu.halves(history).create_view(&Default::default());
    let out = gpu.texture(
        [SIDE, SIDE, 1],
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let out_view = out.create_view(&Default::default());
    let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let view = wgpu::BindingResource::TextureView;
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            (0, cameras.as_entire_binding()),
            (1, params.as_entire_binding()),
            (2, view(&current)),
            (3, view(&history)),
            (4, wgpu::BindingResource::Sampler(&sampler)),
            (5, view(&out_view)),
        ]
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }),
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    gpu.finish(encoder, &out, None).0
}

#[test]
fn a_non_finite_texel_never_enters_the_history() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    // Scatter 2 at a mean distance of 10 m.
    let clean = [to_half(2.0), to_half(2.0), to_half(2.0), to_half(10.0)];
    let mut broken = vec![clean; PIXELS];
    broken[9] = [HALF_NAN; 4];
    broken[27] = [HALF_INF, to_half(2.0), to_half(2.0), to_half(10.0)];
    broken[44] = [to_half(2.0), to_half(2.0), to_half(2.0), HALF_NAN];

    // In the march's result, over a clean history.
    let out = temporal(&gpu, &broken, &vec![clean; PIXELS]);
    assert!(finite(&out), "{out:?}");
    // In the history: rejected, and the current frame stands.
    for history in [
        vec![[HALF_NAN; 4]; PIXELS],
        vec![[HALF_INF; 4]; PIXELS],
        broken.clone(),
    ] {
        let out = temporal(&gpu, &vec![clean; PIXELS], &history);
        assert!(finite(&out), "{out:?}");
        assert!(out.iter().all(|p| (p[0] - 2.0).abs() < 1e-2), "{out:?}");
    }
}

/// The composite's output for a march result of `scatter` everywhere over a
/// grey scene and the sky.
fn composite(gpu: &Gpu, scatter: [u16; 4]) -> Vec<[f32; 4]> {
    let module =
        helio_core::shader::module_with(&gpu.device, "Ray Fog Composite test", COMPOSITE, &[]);
    let format = wgpu::TextureFormat::Rgba16Float;
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_composite"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
    // `CompositeParams`: the grid, the image (no debug view), the gain.
    let params = [SIDE, SIDE, 0, 8.0_f32.to_bits()];
    let cameras = gpu.buffer(
        bytemuck::cast_slice(&cameras()),
        wgpu::BufferUsages::STORAGE,
    );
    let params = gpu.buffer(bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM);
    let grey = [to_half(0.5), to_half(0.5), to_half(0.5), to_half(1.0)];
    let scene = gpu
        .halves(&vec![grey; PIXELS])
        .create_view(&Default::default());
    let scattered = gpu
        .halves(&vec![scatter; PIXELS])
        .create_view(&Default::default());
    // The march's info and surface depth (read by `.r`).
    let zero = gpu
        .halves(&vec![[0; 4]; PIXELS])
        .create_view(&Default::default());
    let depth = gpu
        .texture(
            [SIDE, SIDE, 1],
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
    let view = wgpu::BindingResource::TextureView;
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            (0, cameras.as_entire_binding()),
            (1, params.as_entire_binding()),
            (2, view(&scene)),
            (3, view(&depth)),
            (4, view(&scattered)),
            (5, view(&zero)),
            (6, view(&zero)),
        ]
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }),
    });
    let out = gpu.texture(
        [SIDE, SIDE, 1],
        format,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let out_view = out.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    gpu.finish(encoder, &out, None).0
}

#[test]
fn the_composite_keeps_the_scene_under_a_broken_scatter() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let added = composite(&gpu, [to_half(1.0), to_half(1.0), to_half(1.0), 0]);
    assert!(added.iter().all(|p| p[..3] == [1.5; 3]), "{:?}", added[0]);
    for broken in [[HALF_NAN; 4], [HALF_INF; 4]] {
        let out = composite(&gpu, broken);
        assert!(out.iter().all(|p| p[..3] == [0.5; 3]), "{:?}", out[0]);
    }
}
