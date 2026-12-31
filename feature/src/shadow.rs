//! The shadow that the media given at points ([`LIVE_MEDIA`]) cast from the
//! sun: each is a caster in the low part of the frame's sun transmittance
//! (`helio_frame_api::lighting::sun_transmittance`), so whatever the sun lights
//! is under their smoke. The froxels march those media toward the sun
//! themselves, and take from that map only what is behind them
//! (`volumetric_fog.wgsl`, `inscatter_from_light`). The same pass fills the part of
//! that map which holds what the weather takes ([`crate::sunlight`]).

use helio_core::gpu_cache::GpuCache;
use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::shader::DeferredCompute;
use helio_core::{PassContext, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sun_transmittance::{self, Maps};

use crate::grids::{Grids, PlacedMedium, LIVE_MEDIA, MOST_GRIDS};
use crate::sunlight::{Sunlight, SunlightPorts};
use crate::weather::WeatherMaps;
use crate::{FogGlobals, LOCAL_FOG_MEDIA};

/// The pass's ports.
pub struct FogShadowPorts {
    local: Port<Buffer>,
    live: Opt<Value<Vec<PlacedMedium>>>,
    /// Drawn into.
    _map: Port<Texture>,
    _frame: Port<Buffer>,
    sunlight: SunlightPorts,
}

impl Ports for FogShadowPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            local: io.scene(LOCAL_FOG_MEDIA),
            live: io.payload(LIVE_MEDIA),
            _map: io.modify(
                "sun_transmittance_map",
                sun_transmittance::MAP,
                Access::ColorAttachment,
            ),
            _frame: io.modify(
                "sun_transmittance_frame",
                sun_transmittance::FRAME,
                Access::StorageReadWrite,
            ),
            sunlight: SunlightPorts::declare(io),
        }
    }
}

/// See the module docs.
pub struct FogShadowPass {
    maps: Maps,
    grids: Grids,
    decls: Vec<PortDecl>,
    io: FogShadowPorts,
    globals: wgpu::Buffer,
    /// The row of each grid, from 1 (`row_of`).
    row_of: wgpu::Buffer,
    list: DeferredCompute,
    layout: wgpu::BindGroupLayout,
    /// A pipeline a cascade.
    cascades: [wgpu::RenderPipeline; 2],
    sampler: wgpu::Sampler,
    /// How many of the grids may be there this frame: up to the last one.
    grids_used: u32,
    sunlight: Sunlight,
    cache: GpuCache,
}

impl FogShadowPass {
    /// The pass over the graph's maps (`sun_transmittance::request`) and grids.
    pub fn new(device: &wgpu::Device, maps: Maps, grids: Grids) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Fog Shadow",
            &format!(
                "{}\n{}",
                include_str!("../shaders/fog_medium.wgsl"),
                include_str!("../shaders/fog_shadow.wgsl"),
            ),
            &[
                sun_transmittance::SNIPPET,
                sun_transmittance::WRITER_SNIPPET,
            ],
        );
        let list = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Fog Shadow Rows"),
                layout: None,
                module: &module,
                entry_point: Some("list_rows"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let rows = buffer(wgpu::BufferBindingType::Storage { read_only: true });
        let uniform = buffer(wgpu::BufferBindingType::Uniform);
        let volume = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fog Shadow"),
            entries: &[
                entry(0, rows),
                entry(1, uniform),
                entry(2, rows),
                entry(3, uniform),
                entry(4, volume(wgpu::TextureSampleType::Uint)),
                entry(
                    5,
                    volume(wgpu::TextureSampleType::Float { filterable: true }),
                ),
                entry(
                    6,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(7, uniform),
                entry(8, rows),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fog Shadow"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let cascades = [0.0, 1.0].map(|cascade| {
            let constants = [("CASCADE", cascade)];
            let options = wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            };
            helio_core::shader::create_render_pipeline(
                device,
                wgpu::RenderPipelineDescriptor {
                    label: Some("Fog Shadow"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_cast"),
                        compilation_options: options.clone(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_cast"),
                        compilation_options: options,
                        targets: &[Some(wgpu::ColorTargetState {
                            format: sun_transmittance::FORMAT,
                            blend: Some(sun_transmittance::LOW_BLEND),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        });
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (decls, io) = FogShadowPorts::declared(Vec::new());
        Self {
            maps,
            grids,
            decls,
            io,
            globals: buffer(
                "Fog Shadow Globals",
                crate::FOG_GLOBALS_BYTES as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            row_of: buffer(
                "Fog Shadow Rows",
                4 * MOST_GRIDS as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            list,
            layout,
            cascades,
            sampler: device.create_sampler(&crate::rays::point_sampler()),
            grids_used: 0,
            sunlight: Sunlight::new(device),
            cache: GpuCache::new(),
        }
    }

    /// Reads the weather round the eye from `weather`, which the froxels do too.
    pub fn with_weather(mut self, weather: WeatherMaps) -> Self {
        self.sunlight.weather = weather;
        self
    }
}

impl RenderPass for FogShadowPass {
    fn name(&self) -> &'static str {
        "FogShadow"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let live = ctx.try_value(self.io.live);
        let live = live.as_deref().map_or(&[][..], |live| &live[..]);
        self.grids.prepare(
            (ctx.device, ctx.queue),
            (ctx.frame_num, ctx.world_origin),
            live,
        );
        self.grids_used = live.iter().map(|placed| placed.grid).max().unwrap_or(0);
        self.grids_used = self.grids_used.min(MOST_GRIDS as u32);
        let has_weather = self.sunlight.prepare(ctx, &self.io.sunlight);
        if self.grids_used > 0 || has_weather {
            let globals = FogGlobals::of_medium(ctx.world_origin, 0.0);
            ctx.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        }
        if self.grids_used > 0 {
            ctx.write_buffer(&self.row_of, 0, bytemuck::cast_slice(&[0u32; MOST_GRIDS]));
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.cache.end_frame();
        self.sunlight.record(
            ctx,
            &self.io.sunlight,
            (&self.maps, &self.globals, &self.sampler),
            &mut self.cache,
        );
        if self.grids_used == 0 || ctx.rows(self.io.local).is_none() {
            return Ok(());
        }
        let local = ctx.buffer(self.io.local);
        let grids = self.grids.views(ctx.device);
        let texture = |view| wgpu::BindingResource::TextureView(view);
        let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let listed = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Fog Shadow Rows"),
                layout: &self.list.get_bind_group_layout(0),
                entries: &[
                    bind(0, ctx.camera.as_entire_binding()),
                    bind(2, local.as_entire_binding()),
                    bind(9, self.row_of.as_entire_binding()),
                ],
            },
        );
        let drawn = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Fog Shadow"),
                layout: &self.layout,
                entries: &[
                    bind(0, ctx.camera.as_entire_binding()),
                    bind(1, self.globals.as_entire_binding()),
                    bind(2, local.as_entire_binding()),
                    bind(3, grids.grids.as_entire_binding()),
                    bind(4, texture(&grids.tiles)),
                    bind(5, texture(&grids.points)),
                    bind(6, wgpu::BindingResource::Sampler(&self.sampler)),
                    bind(7, self.maps.frame.as_entire_binding()),
                    bind(8, self.row_of.as_entire_binding()),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Fog Shadow Rows"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.list);
            pass.set_bind_group(0, Some(&listed), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let mut pass = self.maps.draw_low(&mut cmds, "Fog Shadow");
        pass.set_bind_group(0, Some(&drawn), &[]);
        for (cascade, pipeline) in (0..).zip(&self.cascades) {
            Maps::low_viewport(&mut pass, cascade);
            pass.set_pipeline(pipeline);
            pass.draw(0..4, 0..self.grids_used);
        }
        Ok(())
    }
}
