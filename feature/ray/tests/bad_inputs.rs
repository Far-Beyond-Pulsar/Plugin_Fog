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
/// The slot the march adds all four cascades' tile sides to.
const TILES_SLOT: u32 = 15;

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
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.0, 0.1);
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
            texture_binding_view_dimension: None,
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
    /// The march's scatter.
    pixels: Vec<[f32; 4]>,
    /// Pixels it counted as not a number.
    nonfinite: u32,
    /// The sun cascades' texels as counted, mm, and the sum of their tiles.
    texel_mm: [u32; 4],
    tiles: u32,
}

/// The resolve and the march of one sun over a global row, against the sky and
/// with no shadow atlas (everything lit).
fn march(gpu: &Gpu, sun: GpuLight, row: RayFogRow) -> March {
    let no_sky = [0; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize];
    march_under(gpu, sun, row, &no_sky)
}

/// [`march`] under the frame's sky `sky` (`SkyFrame`).
fn march_under(gpu: &Gpu, sun: GpuLight, row: RayFogRow, sky: &[u8]) -> March {
    march_with(gpu, sun, row, sky, None, None)
}

/// [`march_under`] with, where `media` is given, the sun's transmittance read
/// through media that take that optical depth from it everywhere, and where
/// `faces` is, a shadow atlas with those face rows.
fn march_with(
    gpu: &Gpu,
    sun: GpuLight,
    row: RayFogRow,
    sky: &[u8],
    media: Option<f32>,
    faces: Option<&[u8]>,
) -> March {
    let module = helio_core::shader::module_with(
        &gpu.device,
        "Ray Fog bad inputs",
        MARCH,
        &RayFogPass::with_sun_terms(
            RayFogPass::march_snippets().to_vec(),
            false,
            media.is_some(),
        ),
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
    let mut globals = [0_u32; 40];
    globals[8..16].copy_from_slice(&[0, 1, 2, 3, SIDE, SIDE, SIDE * 4, SIDE * 4]);
    globals[18] = 16;
    globals[22] = 4;
    globals[23] = 120.0_f32.to_bits();
    globals[25..29].copy_from_slice(&[5, 6, 7, NONFINITE_SLOT]);
    globals[32..36].copy_from_slice(&[9, 10, 11, 12]);
    globals[36..40].copy_from_slice(&[TILES_SLOT; 4]);

    let cameras = gpu.buffer(bytemuck::cast_slice(&cameras()), storage);
    let globals = gpu.buffer(bytemuck::cast_slice(&globals), wgpu::BufferUsages::UNIFORM);
    let lights = gpu.buffer(bytemuck::bytes_of(&sun), storage);
    let matrices = gpu.buffer(faces.unwrap_or(&[0; 96]), storage);
    let global_rows = gpu.buffer(bytemuck::bytes_of(&row), storage);
    let volume_rows = gpu.buffer(&[0; 160], storage);
    let resolved = gpu.buffer(&vec![0; (8 + 64 + 512 + 64 + 8) * 4], storage);
    let stats = gpu.buffer(&[0; 64], storage);
    let wind = gpu.buffer(
        &[0; helio_frame_api::wind::FRAME_BYTES as usize],
        wgpu::BufferUsages::UNIFORM,
    );
    let sky = gpu.buffer(sky, wgpu::BufferUsages::UNIFORM);

    let binding = wgpu::TextureUsages::TEXTURE_BINDING;
    // A 1x1 atlas reads as lit; a zeroed depth is the sky (reversed Z).
    let array = wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    };
    let side = if faces.is_some() { 2 } else { 1 };
    let atlas = gpu
        .texture([side, side, 1], wgpu::TextureFormat::Depth32Float, binding)
        .create_view(&array);
    // `SunTransmittanceFrame`, 44 floats: the high part alone, along a sun straight
    // overhead, its two cascades a texel each and wider than the march. A high
    // texel's w is an optical depth taken at any depth.
    let mut transmittance = [0.0_f32; 44];
    transmittance[0..4].copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    transmittance[4..8].copy_from_slice(&[0.0, 0.0, 1.0, 0.0]);
    transmittance[8..12].copy_from_slice(&[0.0, -1.0, 0.0, 1.0]);
    transmittance[15] = 1000.0;
    transmittance[19] = 1000.0;
    let transmittance = gpu.buffer(
        bytemuck::cast_slice(&transmittance),
        wgpu::BufferUsages::UNIFORM,
    );
    let texel = [0, 0, 0, to_half(media.unwrap_or(0.0))];
    let media_map = gpu.texture(
        [2, 1, 1],
        wgpu::TextureFormat::Rgba16Float,
        binding | wgpu::TextureUsages::COPY_DST,
    );
    gpu.queue.write_texture(
        media_map.as_image_copy(),
        bytemuck::cast_slice(&[texel; 2]),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 2,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let media_view = media_map.create_view(&Default::default());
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
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let written = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC;
    let target = |format| gpu.texture([SIDE, SIDE, 1], format, written);
    let scatter = target(wgpu::TextureFormat::Rgba16Float);
    let scatter_view = scatter.create_view(&Default::default());
    let info = target(wgpu::TextureFormat::Rgba16Float).create_view(&Default::default());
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
        (16, stats.as_entire_binding()),
        (17, wind.as_entire_binding()),
        (22, sky.as_entire_binding()),
        (25, transmittance.as_entire_binding()),
        (26, view(&media_view)),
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
    let mut marched: Vec<u32> = (0..22).collect();
    if media.is_some() {
        marched.extend([25, 26]);
    }
    let march_group = group(&march, &marched);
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
        texel_mm: [words[9], words[10], words[11], words[12]],
        tiles: words[TILES_SLOT as usize],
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

/// The temporal step over `current` and `history`, with the history valid and
/// the light 10 m away.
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
    let info = gpu
        .halves(&vec![[to_half(10.0), 0, 0, 0]; PIXELS])
        .create_view(&Default::default());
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
            (6, view(&info)),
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
    let clean = [to_half(2.0), to_half(2.0), to_half(2.0), 0];
    let mut broken = vec![clean; PIXELS];
    broken[9] = [HALF_NAN; 4];
    broken[27] = [HALF_INF, to_half(2.0), to_half(2.0), 0];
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

/// Media between a point and the sun (clouds) dim the sun's shafts there, as
/// they dim the volumetric fog's.
#[test]
fn clouds_dim_the_suns_shafts() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let no_sky = [0; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize];
    let under = |media| {
        march_with(
            &gpu,
            sun([1.0; 3], 3.0),
            RayFogRow::default(),
            &no_sky,
            media,
            None,
        )
    };
    let bare = under(None);
    let clear = under(Some(0.0));
    let overcast = under(Some(50.0));
    for ((bare, clear), overcast) in bare.pixels.iter().zip(&clear.pixels).zip(&overcast.pixels) {
        assert!(bare[0] > 0.0, "{bare:?}");
        assert!(
            (clear[0] / bare[0] - 1.0).abs() < 0.01,
            "{clear:?} {bare:?}"
        );
        assert!(overcast[0] < bare[0] * 1e-3, "{overcast:?} {bare:?}");
    }
}

/// The statistics give each sun cascade's texel as its face row solved it: an
/// orthographic radius over the tile.
#[test]
fn the_cascade_texels_are_read_from_the_solved_faces() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    const TILE: u32 = 1024;
    // `LightMatrix`: the matrix, the atlas rectangle, then the policy (its z the tile).
    let mut faces = Vec::new();
    for radius in [8.0_f32, 40.0, 250.0, 500.0] {
        let view = glam::camera::rh::view::look_at_mat4(
            glam::Vec3::new(30.0, 4000.0, -20.0),
            glam::Vec3::new(30.0, 0.0, -20.0),
            glam::Vec3::Z,
        );
        let proj = glam::camera::rh::proj::directx::orthographic(
            -radius, radius, -radius, radius, 0.1, 8000.0,
        );
        faces.extend_from_slice(bytemuck::cast_slice(&(proj * view).to_cols_array()));
        faces.extend_from_slice(bytemuck::cast_slice(&[0.0_f32; 4]));
        faces.extend_from_slice(bytemuck::cast_slice(&[0_u32, 0, TILE, 2]));
    }
    // A sun holds six faces: the two past the cascades are not projections.
    faces.resize(6 * 96, 0);
    let mut light = sun([1.0; 3], 3.0);
    light.shadow_index = 0;
    let no_sky = [0; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize];
    let answer = march_with(
        &gpu,
        light,
        RayFogRow::default(),
        &no_sky,
        None,
        Some(&faces),
    );
    assert_eq!(answer.texel_mm, [16, 78, 488, 977]);
    assert_eq!(answer.tiles, 4 * TILE);
}
