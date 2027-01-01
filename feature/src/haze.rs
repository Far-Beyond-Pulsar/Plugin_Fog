//! What the global media leave of the sun for what stands in them: the haze of
//! the frame's sun transmittance (`helio_frame_api::lighting::sun_transmittance`),
//! so the ground under a dust storm is as dim as the sky over it. The froxels
//! count those media by their own way toward the sun and never read it.
//!
//! One small dispatch a frame, whatever the picture's size, says the share at
//! some heights (`shaders/fog_haze.wgsl`), of the light that gets down straight
//! or scattered. Haze that is thin over a place leaves it as it was. The media
//! are those over the camera: the weather's differ from place to place over
//! kilometres, and what is that far off in thick haze is not seen.

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Ports, Value};
use helio_core::graph::SceneContent;
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::{
    sky::{SKY_FRAME, SKY_FRAME_BYTES, SKY_SNIPPET},
    sun_transmittance::{self, Maps},
};

use crate::weather::{WeatherMaps, WeatherRound, WEATHER_ROUND};
use crate::{FogGlobals, FogSettings, GLOBAL_FOG_MEDIA};

/// The pass's ports.
pub struct FogHazePorts {
    media: Port<Buffer>,
    weather_round: Opt<Value<WeatherRound>>,
    sky_frame: Port<Buffer>,
    /// Written.
    _frame: Port<Buffer>,
}

impl Ports for FogHazePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            media: io.scene(GLOBAL_FOG_MEDIA),
            weather_round: io.payload(WEATHER_ROUND),
            sky_frame: io.optional("sky_frame", SKY_FRAME),
            _frame: io.modify(
                "sun_transmittance_frame",
                sun_transmittance::FRAME,
                Access::StorageReadWrite,
            ),
        }
    }
}

/// See the module docs.
pub struct FogHazePass {
    maps: Maps,
    weather: WeatherMaps,
    decls: Vec<PortDecl>,
    io: FogHazePorts,
    globals: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    sampler: wgpu::Sampler,
    /// A medium has a row this frame, and whether the frame may hold haze.
    live: bool,
    on: bool,
    cache: GpuCache,
    probe: wgpu::Buffer,
    staging: wgpu::Buffer,
    tick: u32,
    mapped: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl FogHazePass {
    /// The pass over the graph's maps (`sun_transmittance::request`), for a fog
    /// of these settings in this weather.
    pub fn new(
        device: &wgpu::Device,
        maps: Maps,
        settings: &FogSettings,
        weather: WeatherMaps,
    ) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Fog Haze",
            &format!(
                "{}\n{}\n{}",
                include_str!("../shaders/fog_medium.wgsl"),
                include_str!("../shaders/fog_weather.wgsl"),
                include_str!("../shaders/fog_haze.wgsl"),
            ),
            &[
                SKY_SNIPPET,
                sun_transmittance::SNIPPET,
                sun_transmittance::WRITER_SNIPPET,
            ],
        );
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let buffer = |ty, bytes| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(bytes),
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let uniform = wgpu::BufferBindingType::Uniform;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fog Haze"),
            entries: &[
                entry(0, buffer(storage(true), 0)),
                entry(1, buffer(uniform, crate::FOG_GLOBALS_BYTES as u64)),
                entry(2, buffer(storage(true), 0)),
                entry(3, buffer(uniform, SKY_FRAME_BYTES)),
                entry(4, buffer(uniform, 0)),
                entry(
                    5,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                ),
                entry(
                    6,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(7, buffer(storage(false), sun_transmittance::FRAME_BYTES)),
                entry(12, buffer(storage(false), 128)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fog Haze"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Fog Haze"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_haze"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("LIGHT_DISTANCE", f64::from(settings.row.light_max_distance))],
                    ..Default::default()
                },
                cache: None,
            },
        );
        let (decls, io) = FogHazePorts::declared(Vec::new());
        Self {
            maps,
            weather,
            decls,
            io,
            globals: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Fog Haze Globals"),
                size: crate::FOG_GLOBALS_BYTES as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            layout,
            pipeline,
            sampler: device.create_sampler(&crate::rays::point_sampler()),
            live: false,
            on: false,
            cache: GpuCache::new(),
            probe: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Haze Probe"),
                size: 128,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Haze Probe Staging"),
                size: 128,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            tick: 0,
            mapped: Default::default(),
        }
    }
}

impl RenderPass for FogHazePass {
    fn name(&self) -> &'static str {
        "FogHaze"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    /// While a medium has a row, and once more to take its haze away.
    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        self.live = scene.holds_rows(GLOBAL_FOG_MEDIA.name());
        self.live || self.on
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if !self.live {
            return Ok(());
        }
        self.weather.prepare(
            (ctx.device, ctx.queue),
            (ctx.frame_num, ctx.world_origin),
            ctx.try_value(self.io.weather_round).as_deref(),
        );
        let globals = FogGlobals {
            // No fog is drawn in a parallel projection.
            enabled: u32::from(!crate::orthographic(ctx.camera_data)),
            ..FogGlobals::of_medium(ctx.world_origin, 0.0)
        };
        ctx.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let media = ctx.rows(self.io.media).filter(|_| self.live);
        let Some(media) = media else {
            if std::mem::take(&mut self.on) {
                helio_core::upload::write_buffer(
                    ctx.queue,
                    &self.maps.frame,
                    sun_transmittance::HAZE_AT,
                    &[0u8; 16],
                );
            }
            return Ok(());
        };
        self.on = true;
        self.cache.end_frame();
        let sky_frame = ctx.buffer(self.io.sky_frame);
        let weather = self.weather.views(ctx.device);
        let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Fog Haze"),
                layout: &self.layout,
                entries: &[
                    bind(0, ctx.camera.as_entire_binding()),
                    bind(1, self.globals.as_entire_binding()),
                    bind(2, media.buffer.as_entire_binding()),
                    bind(3, sky_frame.as_entire_binding()),
                    bind(4, weather.frame.as_entire_binding()),
                    bind(5, wgpu::BindingResource::TextureView(&weather.points)),
                    bind(6, wgpu::BindingResource::Sampler(&self.sampler)),
                    bind(7, self.maps.frame.as_entire_binding()),
                    bind(12, self.probe.as_entire_binding()),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Fog Haze"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, Some(&group), &[]);
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        // Temporary probe: copy every 120 frames, map later, print when mapped.
        use std::sync::atomic::Ordering;
        self.tick += 1;
        match self.tick % 120 {
            1 => cmds.copy_buffer_to_buffer(&self.probe, 0, &self.staging, 0, 128),
            10 => {
                let mapped = self.mapped.clone();
                self.staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    mapped.store(r.is_ok(), Ordering::SeqCst)
                });
            }
            110 => {
                if self.mapped.swap(false, Ordering::SeqCst) {
                    let v: Vec<f32> = bytemuck::cast_slice(&self.staging.slice(..).get_mapped_range().expect("mapped")).to_vec();
                    use std::io::Write;
                    let out = std::env::var("JOB_OUT").unwrap_or_default();
                    let file = std::fs::OpenOptions::new().create(true).append(true).open(format!("{out}/probe.txt"));
                    if let Ok(mut file) = file {
                        let _ = writeln!(file, "HAZEPROBE tick {} {v:?}", self.tick);
                    }
                    self.staging.unmap();
                }
            }
            _ => {}
        }
        Ok(())
    }
}
