//! What the weather's dust, rain, snow and mist ([`crate::weather`]) leave of the
//! sun for whatever it lights: the wide part of the frame's sun transmittance
//! (`helio_frame_api::lighting::sun_transmittance`), over the places of the
//! weather's own map. The froxels take the same media from the sun themselves, and
//! authored fog dims no surface: only the weather's media are in it.
//!
//! [`crate::shadow::FogShadowPass`] records it, beside the shadow of smoke.

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, Value};
use helio_core::{PassContext, PortReads, PrepareContext};
use helio_frame_api::lighting::sky;
use helio_frame_api::lighting::sun_transmittance::{self, Maps};

use crate::weather::{WeatherMaps, WeatherRound, WEATHER_ROUND};
use crate::{FogGlobals, GLOBAL_FOG_MEDIA};

const SIDE: u32 = sun_transmittance::WIDE_SIDE;
// A place of the wide part is a point of the weather's map.
const _: () = assert!(SIDE as usize == crate::weather::SIDE);

pub(crate) struct SunlightPorts {
    global: Port<Buffer>,
    sun: Port<Buffer>,
    sky: Opt<Buffer>,
    weather: Opt<Value<WeatherRound>>,
}

impl SunlightPorts {
    pub fn declare(io: &mut Io) -> Self {
        Self {
            global: io.scene(GLOBAL_FOG_MEDIA),
            sun: io.scene(helio_light_api::DIRECTIONAL_LIGHTS_ROW),
            sky: io.maybe("sky_frame", sky::SKY_FRAME),
            weather: io.payload(WEATHER_ROUND),
        }
    }
}

pub(crate) struct Sunlight {
    layout: wgpu::BindGroupLayout,
    /// Finds the media, places the part, fills it.
    steps: [wgpu::ComputePipeline; 3],
    /// The row of each amount's medium (`listed`).
    rows: wgpu::Buffer,
    /// Zeroed: no planet, so no sky.
    no_sky: wgpu::Buffer,
    pub weather: WeatherMaps,
    /// The weather says something this frame, and the part is on.
    told: bool,
    on: bool,
}

impl Sunlight {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Fog Sunlight",
            &[
                include_str!("../shaders/fog_medium.wgsl"),
                include_str!("../shaders/fog_weather.wgsl"),
                include_str!("../shaders/fog_weather_depth.wgsl"),
                include_str!("../shaders/fog_sunlight.wgsl"),
            ]
            .join("\n"),
            &[
                helio_frame_api::media::SNIPPET,
                sky::SKY_SNIPPET,
                helio_light_api::LIGHT_LIST_SNIPPET,
                helio_light_api::LIGHT_MAIN_SUN_SNIPPET,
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
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let read = buffer(wgpu::BufferBindingType::Storage { read_only: true });
        let write = buffer(wgpu::BufferBindingType::Storage { read_only: false });
        let uniform = buffer(wgpu::BufferBindingType::Uniform);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fog Sunlight"),
            entries: &[
                entry(0, read),
                entry(1, uniform),
                entry(2, read),
                entry(3, uniform),
                entry(
                    4,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                ),
                entry(
                    5,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(6, read),
                entry(7, uniform),
                entry(8, write),
                entry(
                    9,
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: sun_transmittance::FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                ),
                entry(10, write),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fog Sunlight"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let steps = ["list_weather", "place", "light"].map(|entry_point| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Fog Sunlight"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        });
        let zeroed = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            layout,
            steps,
            rows: zeroed(
                "Fog Sunlight Rows",
                16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
            no_sky: zeroed(
                "Fog Sunlight No Sky",
                sky::SKY_FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM,
            ),
            weather: WeatherMaps::default(),
            told: false,
            on: false,
        }
    }

    /// Whether the weather says anything this frame.
    pub fn prepare(&mut self, ctx: &PrepareContext, io: &SunlightPorts) -> bool {
        let weather = ctx.try_value(io.weather);
        self.told = weather.is_some();
        self.weather.prepare(
            (ctx.device, ctx.queue),
            (ctx.frame_num, ctx.world_origin),
            weather.as_deref(),
        );
        if self.told {
            ctx.write_buffer(&self.rows, 0, &[0; 16]);
        }
        self.told
    }

    /// Fills the part, or switches it off. `globals`: this frame's [`FogGlobals`].
    pub fn record(
        &mut self,
        ctx: &mut PassContext,
        io: &SunlightPorts,
        (maps, globals, sampler): (&Maps, &wgpu::Buffer, &wgpu::Sampler),
        cache: &mut GpuCache,
    ) {
        debug_assert_eq!(globals.size(), size_of::<FogGlobals>() as u64);
        let rows = ctx.rows(io.global).zip(ctx.rows(io.sun));
        let Some((global, sun)) = rows.filter(|_| self.told) else {
            if std::mem::take(&mut self.on) {
                helio_core::upload::write_buffer(
                    ctx.queue,
                    &maps.frame,
                    sun_transmittance::WIDE_OFFSET,
                    &[0; sun_transmittance::WIDE_BYTES as usize],
                );
            }
            return;
        };
        self.on = true;
        let sky = ctx
            .try_buffer(io.sky)
            .unwrap_or_else(|| self.no_sky.clone());
        let weather = self.weather.views(ctx.device);
        let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Fog Sunlight"),
                layout: &self.layout,
                entries: &[
                    bind(0, ctx.camera.as_entire_binding()),
                    bind(1, globals.as_entire_binding()),
                    bind(2, global.buffer.as_entire_binding()),
                    bind(3, weather.frame.as_entire_binding()),
                    bind(4, wgpu::BindingResource::TextureView(&weather.points)),
                    bind(5, wgpu::BindingResource::Sampler(sampler)),
                    bind(6, sun.buffer.as_entire_binding()),
                    bind(7, sky.as_entire_binding()),
                    bind(8, maps.frame.as_entire_binding()),
                    bind(9, wgpu::BindingResource::TextureView(&maps.map)),
                    bind(10, self.rows.as_entire_binding()),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Fog Sunlight"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        let groups = SIDE.div_ceil(8);
        let sizes = [
            [1; 3],
            [1; 3],
            [groups, groups, sun_transmittance::WIDE_LEVELS],
        ];
        for (step, [x, y, z]) in self.steps.iter().zip(sizes) {
            pass.set_pipeline(step);
            pass.dispatch_workgroups(x, y, z);
        }
    }
}
