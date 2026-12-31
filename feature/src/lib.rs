//! Volumetric fog — froxel grid.
//!
//! A view-space 3D grid (Hillaire, "Physically Based and Unified Volumetric
//! Rendering in Frostbite", SIGGRAPH 2015), rather than a raymarch per pixel:
//!
//! 1. **Resolve/classify** — select SceneDB view settings and compact media/lights.
//! 2. **Cull** — conservatively assign lights to 8x8x4 froxel clusters.
//! 3. **Inject** — indirect dispatch over the selected quality tier, evaluating
//!    world media, geometric shadows, medium transmittance and rejected history.
//! 4. **Integrate** — one thread per (x,y) column: marches z once, producing
//!    accumulated in-scattering + transmittance.
//! 5. **March** — the media other plugins simulate ([`LIVE_MEDIA`]) are finer than
//!    a froxel: the injection keeps only their light, and each pixel's ray steps
//!    through them, half the picture's size, as a layer of the frame's media.
//!
//! The grid is the frame's integrated medium (`helio_frame_api::media`): the
//! frame's media composite puts it over the scene colour at each pixel's
//! depth, with the detailed media (clouds, smoke, shafts) at theirs.
//!
//! # Why a grid
//!
//! Cost is decoupled from screen resolution: ~2.65M froxels lit once each, against
//! ~59M samples for a 1280x720 per-pixel march at 64 steps. The trilinear fetch
//! filters in depth as well as x/y, so there is no reduced-resolution upsample to
//! hide — which is what made the earlier per-pixel version pixelate the geometry
//! seen through it.
//!
//! # Shadows
//!
//! Shafts are cut by the shadow maps, or, in a graph that draws none (the ray
//! tier), by rays against the frame's meshes: [`VolumetricFogPass::traced`]. Both
//! average four fixed taps a froxel; a ray costs more than a comparison, so
//! froxels with history trace their taps in turn over the frames.
//!
//! # Placement
//!
//! Runs after current-frame shadows on the graphics encoder. Optional scene
//! lights/shadow atlas illuminate pass-owned SceneDB world media (the global and
//! local media rows: the fog is the fog plugin's, not the post-process
//! settings'). Publishes the frame's medium (`media::GRID`) for compositing;
//! while no row can hold a medium it does nothing and publishes nothing.
//!
//! # Owned resources
//!
//! The graph's texture pool is 2D-only, so the three 3D textures are owned here
//! and handed to later passes through the `media_grid` port.

#[cfg(feature = "gpu")]
pub mod feature;
#[cfg(feature = "gpu")]
pub mod grids;
#[cfg(feature = "host-rows")]
pub mod host_rows;
#[cfg(feature = "gpu")]
mod march;
#[cfg(feature = "gpu")]
mod settings;
#[cfg(feature = "gpu")]
mod sunlight;
#[cfg(feature = "gpu")]
pub mod weather;
#[cfg(feature = "gpu")]
pub use settings::{FogSettings, FOG};
#[cfg(feature = "gpu")]
pub mod rays;
#[cfg(feature = "gpu")]
pub mod scene_rows;
#[cfg(feature = "gpu")]
pub mod shadow;
#[cfg(feature = "gpu")]
pub mod wisps;
#[cfg(feature = "gpu")]
pub use feature::FogFeature;
#[cfg(feature = "gpu")]
pub use grids::{PlacedMedium, LIVE_MEDIA, MOST_GRIDS};
#[cfg(feature = "gpu")]
pub use scene_rows::FogRowSources;

#[cfg(feature = "gpu")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "gpu")]
use std::sync::Arc;

#[cfg(feature = "gpu")]
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "gpu")]
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
#[cfg(feature = "gpu")]
use helio_core::{
    Demands, PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
#[cfg(feature = "gpu")]
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_SNIPPET, SKY_TABLE, SKY_TABLE_SNIPPET};
#[cfg(feature = "gpu")]
use helio_frame_api::lighting::sun_transmittance;
#[cfg(feature = "gpu")]
use helio_frame_api::{air_light, gbuffer, media, shelter, wind as frame_wind};

pub mod components;
pub use components::*;

/// Froxel grid dimensions.
///
/// Maximum screen footprint and 128 logarithmic slices, adjusted for aspect.
/// The economical tier lights half the extent on every axis (1/8 the froxels).
/// Both tiers share maximum-size allocations (~60.75 MiB at 16:9).
#[cfg(feature = "gpu")]
const FROXEL_W: u32 = 192;
#[cfg(feature = "gpu")]
const FROXEL_H: u32 = 108;
#[cfg(feature = "gpu")]
const FROXEL_D: u32 = 128;

#[cfg(feature = "gpu")]
const WG_X: u32 = 8;
#[cfg(feature = "gpu")]
const WG_Y: u32 = 8;

/// Weight of the current frame in the temporal blend.
///
/// Discontinuities, edited media and lights that join or leave reject the history instead.
#[cfg(feature = "gpu")]
const TEMPORAL_BLEND: f32 = 0.05;

#[cfg(feature = "gpu")]
const FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// `ActiveMedia` up to its trailing `lights` array: 32 header words plus the
/// volume, global and local lists of 64 each (volumetric_fog.wgsl).
#[cfg(feature = "gpu")]
const ACTIVE_MEDIA_HEADER_BYTES: u64 = (32 + 64 * 2) * 4;
/// Stride of a `"scene_lights"` row (the lights' `GpuLight`).
#[cfg(feature = "gpu")]
const LIGHT_ROW_BYTES: u64 = helio_light_api::GPU_LIGHT_BYTES as u64;
/// The most lights a froxel reads when more than its cluster holds (64) reach
/// it: the first of the frame's fog lights in row order. Far past any authored
/// scene; a frame that has more is reported by the pass's diagnostics.
#[cfg(feature = "gpu")]
pub const FOG_MAX_FROXEL_LIGHTS: u32 = 4096;
/// Byte offset of `ActiveMedia::light_count`.
#[cfg(feature = "gpu")]
const LIGHT_COUNT_OFFSET: u64 = 4;
/// The volumetric fog shader with the snippets it reads ahead of it, its
/// shafts cut by the shadow maps.
#[cfg(feature = "gpu")]
pub fn shader_source() -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}",
        shared_source(),
        helio_light_api::SHADOW_ATLAS_SNIPPET.source,
        helio_light_api::SHADOW_LOOKUP_SNIPPET.source,
        helio_light_api::SHADOW_VISIBILITY_SNIPPET.source,
        include_str!("../shaders/shaft_maps.wgsl"),
    )
}

/// The same with its shafts cut by a ray a tap against the frame's meshes
/// ([`helio_mesh_api::RayOccluders`] at group [`OCCLUDERS_GROUP`]), on a device
/// whose material textures are bound as `binding`. Resolves
/// [`traced_shader_snippets`].
#[cfg(feature = "gpu")]
pub fn traced_shader_source(binding: helio_mats::MaterialBindingConfig) -> String {
    format!(
        "enable wgpu_ray_query;\n{}//!use light_rays\n{}\n{}\n{}",
        helio_mats::vg_alpha::module_header(binding),
        helio_mesh_api::RayOccluders::bindings_wgsl(
            binding,
            helio_mesh_api::OccluderAlpha::OwnTable,
            OCCLUDERS_GROUP,
        ),
        shared_source(),
        include_str!("../shaders/shaft_rays.wgsl"),
    )
}

/// What [`traced_shader_source`] resolves.
#[cfg(feature = "gpu")]
pub fn traced_shader_snippets() -> Vec<helio_core::shader::ShaderSnippet> {
    let mut snippets = helio_mesh_api::RAY_OCCLUDER_SNIPPETS.to_vec();
    snippets.extend([
        helio_frame_api::rays::stream::SNIPPET,
        helio_light_api::LIGHT_RAY_SNIPPET,
    ]);
    snippets
}

/// The bind group of the traced shafts' scene.
#[cfg(feature = "gpu")]
const OCCLUDERS_GROUP: u32 = 2;

#[cfg(feature = "gpu")]
fn shared_source() -> String {
    // The terrain's sun occlusion (`//!use sun_occlusion`), the frame's
    // sun transmittance (`//!use sun_transmittance`) and sky
    // (`//!use frame_sky`, `//!use sky_table`), the lights' row
    // (`//!use light_list`), the frame's media grid mapping
    // (`//!use frame_media`), the light the air holds
    // (`//!use frame_air_light`) and what lies under a roof
    // (`//!use frame_shelter`) ahead of it; the prelude is the module's to
    // resolve.
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
        helio_frame_api::media::SNIPPET.source,
        helio_frame_api::air_light::SNIPPET.source,
        helio_frame_api::shelter::SNIPPET.source,
        helio_light_api::SUN_OCCLUSION_SNIPPET.source,
        helio_frame_api::lighting::sun_transmittance::SNIPPET.source,
        SKY_SNIPPET.source,
        SKY_TABLE_SNIPPET.source,
        helio_light_api::LIGHT_LIST_SNIPPET.source,
        include_str!("../shaders/fog_medium.wgsl"),
        include_str!("../shaders/fog_weather.wgsl"),
        include_str!("../shaders/fog_weather_depth.wgsl"),
        include_str!("../shaders/volumetric_fog.wgsl"),
        include_str!("../shaders/live_march.wgsl"),
    )
}

/// Preserve approximately square screen tiles, bounded by the tier's budget.
#[cfg(feature = "gpu")]
pub fn froxel_dimensions(width: u32, height: u32, quality: u32) -> [u32; 3] {
    let aspect = width.max(1) as f64 / height.max(1) as f64;
    let (w, h, d) = (192u32, 108u32, 128u32);
    let high = if aspect >= 16.0 / 9.0 {
        [w, ((w as f64 / aspect).round() as u32).clamp(2, h) & !1, d]
    } else {
        [((h as f64 * aspect).round() as u32).clamp(2, w) & !1, h, d]
    };
    high.map(|value| value / if quality == 0 { 2 } else { 1 })
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FogGlobals {
    _reserved: u32,
    frame: u32,
    history_valid: u32,
    temporal_blend: f32,
    time: f32,
    /// Last frame's camera jitter (NDC): history lives in its unjittered grid.
    prev_jitter: [f32; 2],
    /// Seconds since the previous frame: smoke history is advected by it.
    delta_time: f32,
    grid: [u32; 3],
    enabled: u32,
    /// The frame's world origin as an f32 pair (hi, lo): samples and volume
    /// bounds are in the frame's space; planet centres (world anchors) are
    /// rebased by it and heights along world Y add it back.
    origin_hi: [f32; 4],
    origin_lo: [f32; 4],
    /// The world origin modulo [`SMOKE_PERIOD`], which anchors smoke noise to
    /// the world.
    noise_phase: [f32; 4],
    /// The wind and how far it has taken the air: written by
    /// [`FogGlobals::take_wind`], zero in still air.
    wind: [f32; 4],
    blown: [f32; 4],
}

#[cfg(feature = "gpu")]
impl FogGlobals {
    /// What the medium itself reads (`fog_medium.wgsl`): where the frame is
    /// and how far its smoke has moved. The rest is the froxel grid's.
    fn of_medium(world_origin: glam::DVec3, time: f32) -> Self {
        let origin_hi = world_origin.as_vec3();
        Self {
            time,
            origin_hi: origin_hi.extend(0.0).to_array(),
            origin_lo: (world_origin - origin_hi.as_dvec3())
                .as_vec3()
                .extend(0.0)
                .to_array(),
            noise_phase: world_origin
                .map(|x| x.rem_euclid(SMOKE_PERIOD))
                .as_vec3()
                .extend(0.0)
                .to_array(),
            ..Zeroable::zeroed()
        }
    }

    /// Copies what smoke goes with from the frame's wind to `globals`, which
    /// this frame has written.
    fn take_wind(ctx: &mut PassContext, wind: Opt<Buffer>, globals: &wgpu::Buffer) {
        let Some(wind) = ctx.try_buffer(wind) else {
            return;
        };
        let mut cmds = ctx.graphics_cmds();
        for (from, to) in [
            (0, std::mem::offset_of!(FogGlobals, wind)),
            (
                frame_wind::BLOWN_AT,
                std::mem::offset_of!(FogGlobals, blown),
            ),
        ] {
            cmds.copy_buffer_to_buffer(&wind, from, globals, to as u64, 16);
        }
    }
}

/// Smoke noise repeats every this many metres of world position, so the frame
/// origin's phase in it is exact in f32 however far the origin is.
#[cfg(feature = "gpu")]
const SMOKE_PERIOD: f64 = 4096.0;

/// Bytes of the pass's globals uniform (binding 2), for callers that bind
/// the fog shader directly.
#[cfg(feature = "gpu")]
pub const FOG_GLOBALS_BYTES: usize = std::mem::size_of::<FogGlobals>();

/// The inject group's shadow map bindings (`shaft_maps.wgsl`), absent where the
/// shafts are traced.
#[cfg(feature = "gpu")]
const SHADOW_MAP_BINDINGS: [u32; 5] = [4, 5, 6, 20, 21];

/// What the pass reads and publishes. The shadow maps and the meshes' traced
/// occluders are both declared; a pass uses whichever it was built for.
#[cfg(feature = "gpu")]
#[derive(Clone, Copy)]
pub(crate) struct FogPorts {
    lights: Port<Buffer>,
    global_media: Port<Buffer>,
    local_media: Port<Buffer>,
    view_settings: Port<Buffer>,
    /// What of the local media is given at points.
    live_media: Opt<Value<Vec<PlacedMedium>>>,
    /// What the weather holds up in the air, by place.
    weather_round: Opt<Value<weather::WeatherRound>>,
    shadow_atlas: Opt<Texture>,
    static_shadow_atlas: Opt<Texture>,
    shadow_transmittance: Port<Texture>,
    shadow_matrices: Opt<Buffer>,
    sun_shadow_maps: Port<Value<()>>,
    sun_occlusion_maps: Port<Texture>,
    sun_occlusion_frame: Port<Buffer>,
    sun_occlusion_pages: Port<Buffer>,
    /// The sun's transmittance a medium published (the clouds' shadow).
    sun_transmittance_map: Port<Texture>,
    sun_transmittance_frame: Port<Buffer>,
    sky_frame: Port<Buffer>,
    sky_table: Port<Buffer>,
    /// What lies under a roof, where no rain is.
    shelter: Port<Buffer>,
    shelter_map: Port<Texture>,
    /// What smoke goes with.
    wind: Opt<Buffer>,
    /// The light the air holds; blank (nothing) without a publisher.
    air_light: Port<Texture>,
    occluders: helio_mesh_api::RayOccluderPorts,
    /// The surfaces the media given at points end at.
    depth: Port<Texture>,
    /// The frame's integrated medium.
    grid: Port<Value<media::MediaGrid>>,
    /// The media given at points.
    layer: Port<Value<media::MediaLayer>>,
}

#[cfg(feature = "gpu")]
impl Ports for FogPorts {
    fn declare(io: &mut Io) -> Self {
        let lights = io.scene(helio_light_api::SCENE_LIGHTS);
        let global_media = io.scene(GLOBAL_FOG_MEDIA);
        let local_media = io.scene(LOCAL_FOG_MEDIA);
        let view_settings = io.scene(VOLUMETRIC_FOG_SETTINGS);
        let scene = helio_mesh_api::OccluderScene::declare(io);
        Self {
            lights,
            global_media,
            local_media,
            view_settings,
            live_media: io.payload(LIVE_MEDIA),
            weather_round: io.payload(weather::WEATHER_ROUND),
            shadow_atlas: io.maybe("shadow_atlas", helio_light_api::SHADOW_ATLAS),
            static_shadow_atlas: io
                .maybe("static_shadow_atlas", helio_light_api::STATIC_SHADOW_ATLAS),
            shadow_transmittance: io.optional(
                "shadow_transmittance",
                helio_light_api::SHADOW_TRANSMITTANCE,
            ),
            shadow_matrices: io.maybe("shadow_matrices", helio_light_api::SHADOW_MATRICES),
            sun_shadow_maps: io.optional("sun_shadow_maps", helio_light_api::SUN_SHADOW_MAPS),
            sun_occlusion_maps: io
                .optional("sun_occlusion_maps", helio_light_api::SUN_OCCLUSION_MAPS),
            sun_occlusion_frame: io
                .optional("sun_occlusion_frame", helio_light_api::SUN_OCCLUSION_FRAME),
            sun_occlusion_pages: io
                .optional("sun_occlusion_pages", helio_light_api::SUN_OCCLUSION_PAGES),
            sun_transmittance_map: io.optional("sun_transmittance_map", sun_transmittance::MAP),
            sun_transmittance_frame: io
                .optional("sun_transmittance_frame", sun_transmittance::FRAME),
            sky_frame: io.optional("sky_frame", SKY_FRAME),
            sky_table: io.optional("sky_table", SKY_TABLE),
            shelter: io.optional(shelter::FRAME.name, shelter::FRAME),
            shelter_map: io.optional(shelter::MAP.name, shelter::MAP),
            wind: io.maybe(frame_wind::FRAME.name, frame_wind::FRAME),
            air_light: io.optional("air_light", air_light::VOLUME),
            occluders: helio_mesh_api::RayOccluderPorts::declare(io, scene),
            depth: io.read("depth", gbuffer::DEPTH),
            grid: io.publish("media_grid", media::GRID),
            layer: io.entry("media_layer", media::LAYER),
        }
    }
}

#[cfg(feature = "gpu")]
pub struct VolumetricFogPass {
    decls: Vec<PortDecl>,
    io: FogPorts,
    /// Whether this frame can contribute fog. The graph owns the pass even when
    /// the scene has no fog, so avoid dispatching the full froxel grid in that
    /// common case.
    active: bool,
    /// The media rows `cs_classify` reads; any non-zero row counts as a
    /// possible medium.
    global_media: helio_core::SceneBufferLiveness,
    local_media: helio_core::SceneBufferLiveness,
    /// No row can have held a medium this frame or last (the frame after a
    /// medium goes is still integrated).
    quiet: bool,
    medium_last_frame: bool,
    /// Asks the sun's cascades to reach this many metres while there is fog:
    /// the froxels are lit in mid-air past the farthest surface, and a sample
    /// outside its cascade reads as lit.
    media_reach: Option<(helio_light_api::MediaReach, f32)>,
    /// The media given at points, the graph's.
    grids: grids::Grids,
    /// The weather round the eye, the graph's.
    weather: weather::WeatherMaps,
    /// Set in the frames in which rain or snow falls at the eye, for who makes
    /// the frame's shelter.
    falls: Arc<AtomicBool>,
    /// Draws them.
    march: march::LiveMarch,
    timing_query: Option<wgpu::QuerySet>,
    classify_pipeline: helio_core::shader::DeferredCompute,
    resolve_pipeline: helio_core::shader::DeferredCompute,
    cull_pipeline: helio_core::shader::DeferredCompute,
    resolve_bgl: wgpu::BindGroupLayout,
    classify_bgl: wgpu::BindGroupLayout,
    resolve_bg: Option<wgpu::BindGroup>,
    classify_bg: Option<wgpu::BindGroup>,
    inject_pipeline: helio_core::shader::DeferredCompute,
    integrate_pipeline: helio_core::shader::DeferredCompute,
    inject_bgl: wgpu::BindGroupLayout,
    /// What the shafts' rays meet, where they are traced ([`Self::traced`]);
    /// without, the shadow maps cut them.
    occluders: Option<helio_mesh_api::RayOccluders>,
    /// Integration camera, resolved range, active-grid metadata and sampler.
    ///
    /// Deliberately *not* inject_bgl. That one binds the scattering grid as a
    /// write-only storage texture, and cs_integrate samples the same grid from
    /// group 1 — binding both in one dispatch is a usage conflict wgpu rejects
    /// outright (STORAGE_WRITE_ONLY is exclusive).
    integrate_g0_bgl: wgpu::BindGroupLayout,
    integrate_bgl: wgpu::BindGroupLayout,

    /// The GPU-resolved view range (`cs_resolve`).
    fog_uniform_buf: wgpu::Buffer,
    globals_buf: wgpu::Buffer,
    shadow_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    active_media_buf: wgpu::Buffer,
    /// The frame's fog light count, read back while the list can exceed
    /// [`FOG_MAX_FROXEL_LIGHTS`].
    light_count: LightCountReadback,
    resolved_fog_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    clusters_buf: wgpu::Buffer,
    fallback_settings: wgpu::Buffer,
    fallback_shadow: wgpu::TextureView,
    /// Cleared to the far plane on first use: a zeroed depth reads as fully
    /// shadowed, which blacked out every fog light in graphs without atlases.
    fallback_shadow_cleared: bool,
    /// Ping-ponged scattering grids: one is read as history while the other is
    /// written. Sampling and storing to one texture in a single dispatch is a
    /// data race, hence two.
    scatter_view: [wgpu::TextureView; 2],
    _scatter: [wgpu::Texture; 2],
    integrated_view: wgpu::TextureView,
    _integrated: wgpu::Texture,

    /// Index of the scatter grid written this frame; `1 - write_idx` is history.
    write_idx: usize,

    inject_bg: [Option<wgpu::BindGroup>; 2],
    inject_bg_key: Option<[wgpu::Buffer; 8]>,
    inject_shadow: Option<InjectViews>,
    inject_grids: Option<grids::GridViews>,
    /// The shelter's frame and map; a new map is another texture.
    inject_shelter: Option<(wgpu::Buffer, wgpu::TextureView)>,
    integrate_g0_bg: Option<wgpu::BindGroup>,
    integrate_bg: [Option<wgpu::BindGroup>; 2],

    frame: u32,
    history_valid: bool,
    /// A freshly allocated grid holds zeros (transmittance 0 = black), so the
    /// first integration after allocation is recorded directly, not GPU-gated.
    integrate_initialized: bool,
    temporal_blend: f32,
    time: f32,
    /// Told `time` each frame, for the fog's ray tracer.
    clock: rays::FogClock,
    grid: [u32; 3],
    previous_camera: Option<helio_core::GpuCameraUniforms>,
}

/// What the frame publishes into the inject bind group besides its scene
/// buffers: the shadow atlases, the terrain's sun occlusion, the clouds'
/// shadow and the light the air holds.
#[cfg(feature = "gpu")]
type InjectViews = (
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::TextureView,
    (wgpu::TextureView, wgpu::Buffer, wgpu::Buffer),
    wgpu::TextureView,
    wgpu::Buffer,
    wgpu::TextureView,
);

#[cfg(feature = "gpu")]
fn make_grid(
    device: &wgpu::Device,
    label: &str,
    grid: [u32; 3],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: grid[0],
            height: grid[1],
            depth_or_array_layers: grid[2],
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: FMT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    });
    (tex, view)
}

#[cfg(feature = "gpu")]
impl VolumetricFogPass {
    /// Computes views without a settings row of their own as `settings` says:
    /// the row goes in the view-settings buffer the pass binds when nothing
    /// publishes one. With the default settings the buffer stays empty, so
    /// the shader's own values (and the pass's setters) apply.
    pub fn with_settings(mut self, device: &wgpu::Device, settings: &FogSettings) -> Self {
        if *settings != FogSettings::default() {
            use wgpu::util::DeviceExt as _;
            self.fallback_settings = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Fog Host View Settings"),
                contents: bytemuck::bytes_of(&settings.row),
                usage: wgpu::BufferUsages::STORAGE,
            });
            self.resolve_bg = None;
            self.classify_bg = None;
        }
        self
    }

    /// Tells `clock` how far the smoke has moved each frame.
    pub fn with_clock(mut self, clock: rays::FogClock) -> Self {
        self.clock = clock;
        self
    }

    /// Reads the media given at points from `grids`, which the fog's rays do too.
    pub fn with_grids(mut self, grids: grids::Grids) -> Self {
        self.grids = grids;
        self
    }

    /// Reads the weather round the eye from `weather`, which the fog's rays do too.
    pub fn with_weather(mut self, weather: weather::WeatherMaps) -> Self {
        self.weather = weather;
        self
    }

    /// Sets `falls` in the frames in which it rains or snows at the eye.
    pub(crate) fn telling_what_falls(mut self, falls: Arc<AtomicBool>) -> Self {
        self.falls = falls;
        self
    }

    /// Its shafts are cut by the shadow maps the frame publishes.
    /// Keeps the sun's cascades reaching `metres` while the fog can hold a medium.
    pub fn with_media_reach(mut self, reader: helio_light_api::MediaReach, metres: f32) -> Self {
        self.media_reach = Some((reader, metres));
        self
    }

    pub fn new(device: &wgpu::Device) -> Self {
        Self::build(device, None)
    }

    /// Its shafts are cut by rays against the frame's meshes, for a graph that
    /// draws no shadow maps (`helio_light_api::shadows_traced`). The device has
    /// ray queries.
    pub fn traced(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let occluders = helio_mesh_api::RayOccluders::new(
            device,
            queue,
            wgpu::ShaderStages::COMPUTE,
            helio_mesh_api::OccluderAlpha::OwnTable,
        );
        Self::build(device, Some(occluders))
    }

    fn build(device: &wgpu::Device, occluders: Option<helio_mesh_api::RayOccluders>) -> Self {
        let label = "Volumetric Fog Shader";
        let shader = match &occluders {
            Some(_) => helio_core::shader::module_with(
                device,
                label,
                &traced_shader_source(helio_mats::MaterialBindingConfig::for_device(device)),
                &traced_shader_snippets(),
            ),
            None => helio_core::shader::module(device, label, &shader_source()),
        };

        let cv = wgpu::ShaderStages::COMPUTE;
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cv,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cv,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cv,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex3d = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cv,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let storage3d = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cv,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: FMT,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
            count: None,
        };

        let mut inject_entries = vec![
            // camera
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: cv,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            uniform(1),    // fog
            uniform(2),    // globals
            storage_ro(3), // lights
            storage_ro(4), // shadow matrices
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: cv,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: cv,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            // Static casters are cached in their own atlas; lighting takes the
            // minimum of both, and so must the medium or shafts ignore walls.
            wgpu::BindGroupLayoutEntry {
                binding: 20,
                visibility: cv,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // Coloured transmittance of translucent casters (stained glass).
            wgpu::BindGroupLayoutEntry {
                binding: 21,
                visibility: cv,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // The sun's occlusion by terrain outside the shadow maps.
            wgpu::BindGroupLayoutEntry {
                binding: 22,
                visibility: cv,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            uniform(23),
            storage_ro(26),
            // The clouds' shadow along the sun.
            wgpu::BindGroupLayoutEntry {
                binding: 24,
                visibility: cv,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            uniform(25),
            uniform(29), // the frame's sky
            uniform(28), // and its table
            tex3d(27),   // the light the air holds
            tex3d(7),    // scatter history
            uniform(30), // the media given at points
            wgpu::BindGroupLayoutEntry {
                binding: 31,
                visibility: cv,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            tex3d(32),
            uniform(37), // the weather round the eye
            tex3d(38),
            uniform(41), // what lies under a roof
            wgpu::BindGroupLayoutEntry {
                binding: 42,
                visibility: cv,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            tex3d(35),     // the light at them, the previous frame's
            storage3d(36), // and this one's
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: cv,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            storage3d(9),   // scatter out
            storage_ro(14), // global world media
            storage_ro(15), // local world media
            storage_rw(19), // per-cluster light lists
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: cv,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        if occluders.is_some() {
            inject_entries.retain(|entry| !SHADOW_MAP_BINDINGS.contains(&entry.binding));
        }
        let inject_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Volumetric Fog Inject BGL"),
            entries: &inject_entries,
        });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fog SceneDB Resolve BGL"),
            entries: &[
                storage_ro(0),
                uniform(2),
                storage_rw(12),
                storage_ro(15),
                storage_ro(16),
                storage_rw(18),
                uniform(37),
            ],
        });
        let classify_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fog Classify BGL"),
            entries: &[
                uniform(1),
                uniform(2),
                storage_ro(3),
                storage_rw(12),
                storage_rw(13),
                storage_ro(14),
                storage_ro(15),
            ],
        });

        // Only what cs_integrate actually reads — see the field's doc comment.
        let integrate_g0_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Volumetric Fog Integrate Group0 BGL"),
            entries: &[
                storage_ro(0),
                uniform(1),
                storage_rw(12),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: cv,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let integrate_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Volumetric Fog Integrate BGL"),
            entries: &[tex3d(0), storage3d(1)],
        });

        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fog Cluster Lights PL"),
            bind_group_layouts: &[Some(&inject_bgl)],
            immediate_size: 0,
        });
        // Group 1 is the integration's alone.
        let inject_groups = match &occluders {
            Some(occluders) => vec![Some(&inject_bgl), None, Some(occluders.layout())],
            None => vec![Some(&inject_bgl)],
        };
        let inject_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Volumetric Fog Inject PL"),
            bind_group_layouts: &inject_groups,
            immediate_size: 0,
        });
        let integrate_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Volumetric Fog Integrate PL"),
            bind_group_layouts: &[Some(&integrate_g0_bgl), Some(&integrate_bgl)],
            immediate_size: 0,
        });

        let classify_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fog Classify PL"),
            bind_group_layouts: &[Some(&classify_bgl)],
            immediate_size: 0,
        });
        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fog Resolve PL"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });
        let resolve_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Fog SceneDB Resolve"),
                layout: Some(&resolve_pl),
                module: &shader,
                entry_point: Some("cs_resolve"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let cull_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Fog Cluster Lights"),
                layout: Some(&cull_pl),
                module: &shader,
                entry_point: Some("cs_cull"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let classify_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Volumetric Fog Classify"),
                layout: Some(&classify_pl),
                module: &shader,
                entry_point: Some("cs_classify"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let inject_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Volumetric Fog Inject"),
                layout: Some(&inject_pl),
                module: &shader,
                entry_point: Some("cs_inject"),
                compilation_options: Default::default(),
                cache: None,
            },
        );
        let integrate_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("Volumetric Fog Integrate"),
                layout: Some(&integrate_pl),
                module: &shader,
                entry_point: Some("cs_integrate"),
                compilation_options: Default::default(),
                cache: None,
            },
        );

        let fog_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Volumetric Fog Uniforms"),
            // The shader's `FogUniforms`: 16 words.
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Volumetric Fog Globals"),
            size: std::mem::size_of::<FogGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Volumetric Fog Shadow Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        // Clamped + trilinear: history reprojection and the composite both rely on
        // filtering across all three axes.
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Volumetric Fog Linear Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let grid = [FROXEL_W, FROXEL_H, FROXEL_D];
        let (s0, v0) = make_grid(device, "Fog Scatter 0", grid);
        let (s1, v1) = make_grid(device, "Fog Scatter 1", grid);
        let (integrated, integrated_view) = make_grid(device, "Fog Integrated", grid);

        let active_media_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fog Active Volume and Light Indices"),
            size: ACTIVE_MEDIA_HEADER_BYTES + 256 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let empty_storage = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let fallback_settings = empty_storage(
            "Fog Empty View Settings",
            std::mem::size_of::<VolumetricFogSettingsRow>() as u64,
        );
        let clusters_buf = empty_storage("Fog Cluster Light Lists", (24 * 14 * 32 * 65 * 4) as u64);
        let resolved_fog_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fog Resolved Parameters"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fog Active Dispatch"),
            size: 40,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let fallback_shadow = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Fog Empty Shadow Atlas"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let (decls, io) = FogPorts::declared(Vec::new());
        Self {
            decls,
            io,
            occluders,
            active: true,
            global_media: helio_core::SceneBufferLiveness::default().current_only(),
            local_media: helio_core::SceneBufferLiveness::default().current_only(),
            quiet: false,
            medium_last_frame: true,
            media_reach: None,
            grids: grids::Grids::default(),
            weather: weather::WeatherMaps::default(),
            falls: Arc::default(),
            march: march::LiveMarch::new(device, &shader),
            timing_query: None,
            classify_pipeline,
            resolve_pipeline,
            cull_pipeline,
            resolve_bgl,
            classify_bgl,
            resolve_bg: None,
            classify_bg: None,
            resolved_fog_buf,
            indirect_buf,
            clusters_buf,
            fallback_settings,
            active_media_buf,
            light_count: LightCountReadback::default(),
            fallback_shadow,
            fallback_shadow_cleared: false,
            inject_pipeline,
            integrate_pipeline,
            inject_bgl,
            integrate_g0_bgl,
            integrate_bgl,
            fog_uniform_buf,
            globals_buf,
            shadow_sampler,
            linear_sampler,
            scatter_view: [v0, v1],
            _scatter: [s0, s1],
            integrated_view,
            _integrated: integrated,
            write_idx: 0,
            inject_bg: [None, None],
            inject_bg_key: None,
            inject_shadow: None,
            inject_grids: None,
            inject_shelter: None,
            integrate_g0_bg: None,
            integrate_bg: [None, None],
            frame: 0,
            history_valid: false,
            integrate_initialized: false,
            temporal_blend: TEMPORAL_BLEND,
            time: 0.0,
            clock: rays::FogClock::default(),
            grid,
            previous_camera: None,
        }
    }

    /// Optional explicit pass override retained for API compatibility. Normal
    /// activity comes entirely from SceneDB and GPU classification. Disabling
    /// still writes neutral output, so consumers cannot retain stale fog.
    pub fn set_active(&mut self, active: bool) {
        self.active = active;
    }

    /// Weight of the current frame in the temporal blend, 0..1.
    ///
    /// Lower is steadier but slower to react to lighting changes; higher reacts
    /// faster but lets the single-sample noise through.
    pub fn set_temporal_blend(&mut self, blend: f32) {
        self.temporal_blend = blend.clamp(0.01, 1.0);
    }

    /// Drop the temporal history — call after a camera cut, or reprojected fog
    /// from the previous shot smears across the first frames of the new one.
    pub fn reset_history(&mut self) {
        self.history_valid = false;
    }

    /// Optional GPU timestamps around classification, injection and integration.
    pub fn enable_timing(&mut self, device: &wgpu::Device) -> bool {
        if !device.features().contains(
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        ) {
            return false;
        }
        self.timing_query = Some(device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Volumetric fog timings"),
            ty: wgpu::QueryType::Timestamp,
            count: 4,
        }));
        true
    }

    pub fn timing_query(&self) -> Option<&wgpu::QuerySet> {
        self.timing_query.as_ref()
    }
}

/// Whether `camera` projects in parallel (`proj`'s `w` row is `0 0 0 1`).
#[cfg(feature = "gpu")]
fn orthographic(camera: &helio_core::GpuCameraUniforms) -> bool {
    camera.proj[15] == 1.0
}

#[cfg(feature = "gpu")]
impl RenderPass for VolumetricFogPass {
    fn name(&self) -> &'static str {
        "VolumetricFogPass"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if self.quiet {
            return;
        }
        // The graph's pool is 2D-only, so this texture is pass-owned.
        ports.publish(
            self.io.grid,
            media::MediaGrid {
                grid: self.integrated_view.clone(),
                parameters: self.fog_uniform_buf.clone(),
            },
        );
        if let Some(layer) = self.march.layer() {
            ports.publish(self.io.layer, layer);
        }
    }

    fn chain_transparent(&self) -> bool {
        // Shadows are produced on the graphics encoder. Fog must execute after
        // those writes, and before its graphics composite on the same encoder.
        false
    }

    fn diagnostics(&self) -> Option<String> {
        light_cut_warning(self.light_count.count)
            .or_else(|| left_out_warning(self.grids.left_out()))
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        if let Some((reader, metres)) = &self.media_reach {
            reader.set(if self.quiet { 0.0 } else { *metres });
        }
        if !self.quiet && self.occluders.is_none() {
            demands.demand(self.io.sun_shadow_maps);
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let mut medium = false;
        for (liveness, port) in [
            (&mut self.global_media, self.io.global_media),
            (&mut self.local_media, self.io.local_media),
        ] {
            let rows = ctx.rows(port);
            let rows = rows.as_ref();
            liveness.update(ctx.device, ctx.queue, rows);
            medium |= rows.is_some_and(|handle| liveness.maybe_live(handle));
        }
        self.quiet = !medium && !self.medium_last_frame;
        self.medium_last_frame = medium;
        let weather = ctx.try_value(self.io.weather_round);
        let eye = glam::Vec4::from(ctx.camera_data.position_near).truncate();
        let eye = ctx.world_origin + eye.as_dvec3();
        let falls = weather.as_deref().is_some_and(|told| told.falls_at(eye));
        self.falls.store(falls && !self.quiet, Ordering::Relaxed);
        if self.quiet {
            self.history_valid = false;
            return Ok(());
        }
        let live = ctx.try_value(self.io.live_media);
        let any_live = self.grids.prepare(
            (ctx.device, ctx.queue),
            (ctx.frame_num, ctx.world_origin),
            live.as_deref().map_or(&[], |live| &live[..]),
        );
        self.weather.prepare(
            (ctx.device, ctx.queue),
            (ctx.frame_num, ctx.world_origin),
            weather.as_deref(),
        );
        self.frame = ctx.frame_num as u32;
        self.time += ctx.delta_time.max(0.0);
        self.clock.set(self.time);
        let grid = froxel_dimensions(ctx.width, ctx.height, 1);
        // The light at the media given at points is kept as the scattering is.
        let picture = any_live.then_some((grid, [ctx.width, ctx.height]));
        if self.march.fit(ctx.device, picture) {
            self.inject_bg = [None, None];
        }
        if grid != self.grid {
            self.grid = grid;
            let (s0, v0) = make_grid(ctx.device, "Fog Scatter 0", grid);
            let (s1, v1) = make_grid(ctx.device, "Fog Scatter 1", grid);
            let (integrated, view) = make_grid(ctx.device, "Fog Integrated", grid);
            self._scatter = [s0, s1];
            self.scatter_view = [v0, v1];
            self._integrated = integrated;
            self.integrated_view = view;
            self.inject_bg = [None, None];
            self.integrate_bg = [None, None];
            self.integrate_initialized = false;
            self.history_valid = false;
        }
        if let Some(previous) = &self.previous_camera {
            // The previous matrix must describe the frame actually rendered by
            // this pass. This detects camera switches/cuts and skipped frames.
            let discontinuity = previous
                .view_proj
                .iter()
                .zip(ctx.camera_data.prev_view_proj)
                .any(|(a, b)| !b.is_finite() || (a - b).abs() > 0.001);
            if discontinuity
                || previous.jitter_frame[3].to_bits() != ctx.camera_data.jitter_frame[3].to_bits()
            {
                self.history_valid = false;
            }
        }
        // One light-list slot per SceneDB light row (Pulsar-Native#838): the
        // classify pass lists every active row, so per-froxel loops never
        // fall back to sweeping all rows, dead ones included.
        let light_rows = ctx
            .rows(self.io.lights)
            .map_or(0, |lights| lights.buffer.size() / LIGHT_ROW_BYTES);
        let required = ACTIVE_MEDIA_HEADER_BYTES + light_rows.max(256) * 4;
        if self.active_media_buf.size() < required {
            self.active_media_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Fog Active Volume and Light Indices"),
                size: required.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            // Every group binding the old buffer, and its persistent history
            // state, starts over.
            self.inject_bg = [None, None];
            self.integrate_g0_bg = None;
            self.resolve_bg = None;
            self.classify_bg = None;
            self.history_valid = false;
        }
        // The list can only be cut when it has room for more than the bound.
        let slots = (self.active_media_buf.size() - ACTIVE_MEDIA_HEADER_BYTES) / 4;
        self.light_count.update(
            ctx.device,
            ctx.queue,
            (slots > u64::from(FOG_MAX_FROXEL_LIGHTS)).then_some(&self.active_media_buf),
        );
        let prev_jitter = self.previous_camera.map_or(
            [
                ctx.camera_data.jitter_frame[0],
                ctx.camera_data.jitter_frame[1],
            ],
            |c| [c.jitter_frame[0], c.jitter_frame[1]],
        );
        self.previous_camera = Some(*ctx.camera_data);

        let globals = FogGlobals {
            _reserved: 0,
            frame: self.frame,
            history_valid: self.history_valid as u32,
            temporal_blend: self.temporal_blend,
            prev_jitter,
            delta_time: ctx.delta_time.clamp(0.0, 0.25),
            grid: self.grid,
            // Orthographic views never fog: fog is a function of the distance
            // from the eye, which means nothing in a parallel projection, and
            // a haze over a drawing meant for measuring defeats it.
            enabled: (self.active && !orthographic(ctx.camera_data)) as u32,
            ..FogGlobals::of_medium(ctx.world_origin, self.time)
        };
        ctx.queue
            .write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.quiet {
            return Ok(());
        }
        FogGlobals::take_wind(ctx, self.io.wind, &self.globals_buf);
        if !self.fallback_shadow_cleared {
            let mut cmds = ctx.graphics_cmds();
            let _clear = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Fog Empty Shadow Atlas clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.fallback_shadow,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.fallback_shadow_cleared = true;
        }
        let shadow_atlas = ctx.try_view(self.io.shadow_atlas);
        let shadow_atlas = shadow_atlas.as_ref().unwrap_or(&self.fallback_shadow);
        let static_shadow_atlas = ctx.try_view(self.io.static_shadow_atlas);
        let static_shadow_atlas = static_shadow_atlas
            .as_ref()
            .unwrap_or(&self.fallback_shadow);
        // Unbound or unwritten inputs read the graph's blanks: nothing filters
        // the light, no terrain occludes it, the sun arrives whole through a
        // zeroed sky frame, the air holds no light.
        let transmittance = ctx.view(self.io.shadow_transmittance);
        let sun_occlusion_maps = ctx.view(self.io.sun_occlusion_maps);
        let sun_occlusion_frame = ctx.buffer(self.io.sun_occlusion_frame);
        let sun_occlusion_pages = ctx.buffer(self.io.sun_occlusion_pages);
        let cloud_map = ctx.view(self.io.sun_transmittance_map);
        let cloud_frame = ctx.buffer(self.io.sun_transmittance_frame);
        let sky_frame = ctx.buffer(self.io.sky_frame);
        let sky_table = ctx.buffer(self.io.sky_table);
        let air_light = ctx.view(self.io.air_light);

        let camera_buf = ctx.camera;
        let lights_buf = ctx.buffer(self.io.lights);
        let global_buf = ctx.buffer(self.io.global_media);
        let local_buf = ctx.buffer(self.io.local_media);
        let settings_rows = ctx.rows(self.io.view_settings).map(|h| h.buffer);
        let settings_buf = settings_rows.as_ref().unwrap_or(&self.fallback_settings);
        let shadow_matrices = ctx.try_buffer(self.io.shadow_matrices);
        let shadow_matrices = shadow_matrices.as_ref().unwrap_or(ctx.camera);

        // Swap the ping-pong: last frame's write target is this frame's history.
        self.write_idx ^= 1;
        let write_idx = self.write_idx;
        let history_idx = 1 - write_idx;

        let key = [
            camera_buf.clone(),
            lights_buf.clone(),
            shadow_matrices.clone(),
            global_buf.clone(),
            local_buf.clone(),
            settings_buf.clone(),
            sky_frame.clone(),
            sky_table.clone(),
        ];
        if self.inject_bg_key.as_ref() != Some(&key)
            || self
                .inject_shadow
                .as_ref()
                .map(|(d, s, t, (o, f, p), c, cf, a)| (d, s, t, o, f, p, c, cf, a))
                != Some((
                    shadow_atlas,
                    static_shadow_atlas,
                    &transmittance,
                    &sun_occlusion_maps,
                    &sun_occlusion_frame,
                    &sun_occlusion_pages,
                    &cloud_map,
                    &cloud_frame,
                    &air_light,
                ))
        {
            // Both sides are rebuilt together: each pins a fixed history/write
            // pair, so a stale one would read the grid it is also writing.
            self.inject_bg = [None, None];
            self.inject_bg_key = Some(key);
            self.inject_shadow = Some((
                shadow_atlas.clone(),
                static_shadow_atlas.clone(),
                transmittance.clone(),
                (
                    sun_occlusion_maps.clone(),
                    sun_occlusion_frame.clone(),
                    sun_occlusion_pages.clone(),
                ),
                cloud_map.clone(),
                cloud_frame.clone(),
                air_light.clone(),
            ));
            self.integrate_g0_bg = None;
            self.resolve_bg = None;
            self.classify_bg = None;
        }

        let buffer_group =
            |label, layout: &wgpu::BindGroupLayout, entries: &[(u32, &wgpu::Buffer)]| {
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries: &entries
                        .iter()
                        .map(|(binding, buffer)| wgpu::BindGroupEntry {
                            binding: *binding,
                            resource: buffer.as_entire_binding(),
                        })
                        .collect::<Vec<_>>(),
                })
            };
        let weather = self.weather.views(ctx.device);
        if self.resolve_bg.is_none() {
            self.resolve_bg = Some(buffer_group(
                "Fog SceneDB Resolve BG",
                &self.resolve_bgl,
                &[
                    (0, camera_buf),
                    (2, &self.globals_buf),
                    (12, &self.active_media_buf),
                    (15, &local_buf),
                    (16, settings_buf),
                    (18, &self.resolved_fog_buf),
                    (37, &weather.frame),
                ],
            ));
            self.classify_bg = Some(buffer_group(
                "Fog Classify BG",
                &self.classify_bgl,
                &[
                    (1, &self.fog_uniform_buf),
                    (2, &self.globals_buf),
                    (3, &lights_buf),
                    (12, &self.active_media_buf),
                    (13, &self.indirect_buf),
                    (14, &global_buf),
                    (15, &local_buf),
                ],
            ));
        }

        let grids = self.grids.views(ctx.device);
        if self.inject_grids.as_ref() != Some(&grids) {
            self.inject_bg = [None, None];
        }
        let shelter = (ctx.buffer(self.io.shelter), ctx.view(self.io.shelter_map));
        if self.inject_shelter.as_ref() != Some(&shelter) {
            self.inject_bg = [None, None];
            self.inject_shelter = Some(shelter.clone());
        }
        if self.inject_bg[write_idx].is_none() {
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: global_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: local_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: self.clusters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: self.active_media_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.fog_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: shadow_matrices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(shadow_atlas),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::TextureView(static_shadow_atlas),
                },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: wgpu::BindingResource::TextureView(&transmittance),
                },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: wgpu::BindingResource::TextureView(&sun_occlusion_maps),
                },
                wgpu::BindGroupEntry {
                    binding: 23,
                    resource: sun_occlusion_frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 26,
                    resource: sun_occlusion_pages.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 24,
                    resource: wgpu::BindingResource::TextureView(&cloud_map),
                },
                wgpu::BindGroupEntry {
                    binding: 25,
                    resource: cloud_frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 29,
                    resource: sky_frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 28,
                    resource: sky_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 27,
                    resource: wgpu::BindingResource::TextureView(&air_light),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.scatter_view[history_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&self.scatter_view[write_idx]),
                },
            ];
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 30,
                    resource: grids.grids.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 31,
                    resource: wgpu::BindingResource::TextureView(&grids.tiles),
                },
                wgpu::BindGroupEntry {
                    binding: 32,
                    resource: wgpu::BindingResource::TextureView(&grids.points),
                },
                wgpu::BindGroupEntry {
                    binding: 37,
                    resource: weather.frame.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 38,
                    resource: wgpu::BindingResource::TextureView(&weather.points),
                },
                wgpu::BindGroupEntry {
                    binding: 41,
                    resource: shelter.0.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 42,
                    resource: wgpu::BindingResource::TextureView(&shelter.1),
                },
                wgpu::BindGroupEntry {
                    binding: 35,
                    resource: wgpu::BindingResource::TextureView(self.march.light(history_idx)),
                },
                wgpu::BindGroupEntry {
                    binding: 36,
                    resource: wgpu::BindingResource::TextureView(self.march.light(write_idx)),
                },
            ]);
            if self.occluders.is_some() {
                entries.retain(|entry| !SHADOW_MAP_BINDINGS.contains(&entry.binding));
            }
            self.inject_bg[write_idx] =
                Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Volumetric Fog Inject BG"),
                    layout: &self.inject_bgl,
                    entries: &entries,
                }));
            self.inject_grids = Some(grids.clone());
        }

        if self.integrate_g0_bg.is_none() {
            self.integrate_g0_bg = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Volumetric Fog Integrate Group0 BG"),
                layout: &self.integrate_g0_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: self.active_media_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: camera_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.fog_uniform_buf.as_entire_binding(),
                    },
                ],
            }));
        }

        if self.integrate_bg[write_idx].is_none() {
            self.integrate_bg[write_idx] =
                Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Volumetric Fog Integrate BG"),
                    layout: &self.integrate_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &self.scatter_view[write_idx],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.integrated_view),
                        },
                    ],
                }));
        }

        let (Some(inject_bg), Some(integrate_g0_bg), Some(integrate_bg)) = (
            self.inject_bg[write_idx].as_ref(),
            self.integrate_g0_bg.as_ref(),
            self.integrate_bg[write_idx].as_ref(),
        ) else {
            return Ok(());
        };

        let depth = ctx.view(self.io.depth);
        let occluders = self
            .occluders
            .as_ref()
            .map(|rays| rays.bind_group(ctx, &self.io.occluders));
        let mut cmds = ctx.graphics_cmds();

        if let Some(query) = &self.timing_query {
            cmds.write_timestamp(query, 0);
        }
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Fog SceneDB Resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, self.resolve_bg.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        cmds.copy_buffer_to_buffer(&self.resolved_fog_buf, 0, &self.fog_uniform_buf, 0, 64);
        {
            let mut cpass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Volumetric Fog Classify"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.classify_pipeline);
            cpass.set_bind_group(0, self.classify_bg.as_ref().unwrap(), &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        // Classification zeroes the published range (max_distance, byte 20)
        // while the grid is neutral, so the media composite and transparency
        // take it for no medium rather than sampling an identity grid.
        // Inject and integrate are dispatched with zero groups in that case,
        // so nothing below reads the zeroed range.
        cmds.copy_buffer_to_buffer(&self.indirect_buf, 36, &self.fog_uniform_buf, 20, 4);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Fog Cluster Lights"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cull_pipeline);
            pass.set_bind_group(0, inject_bg, &[]);
            pass.dispatch_workgroups_indirect(&self.indirect_buf, 12);
        }
        if let Some(query) = &self.timing_query {
            cmds.write_timestamp(query, 1);
        }
        {
            let mut cpass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Volumetric Fog Inject"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.inject_pipeline);
            cpass.set_bind_group(0, inject_bg, &[]);
            if let Some(occluders) = &occluders {
                cpass.set_bind_group(OCCLUDERS_GROUP, occluders, &[]);
            }
            cpass.dispatch_workgroups_indirect(&self.indirect_buf, 0);
        }

        if let Some(query) = &self.timing_query {
            cmds.write_timestamp(query, 2);
        }
        {
            // One thread per (x,y) column — each marches all FROXEL_D slices, so
            // z is 1 here, not FROXEL_D.
            let mut cpass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Volumetric Fog Integrate"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.integrate_pipeline);
            cpass.set_bind_group(0, integrate_g0_bg, &[]);
            cpass.set_bind_group(1, integrate_bg, &[]);
            if self.integrate_initialized {
                // Classification zeroes these args once the grid is neutral and
                // no medium exists, so an empty scene pays nothing here.
                cpass.dispatch_workgroups_indirect(&self.indirect_buf, 24);
            } else {
                cpass.dispatch_workgroups(
                    self.grid[0].div_ceil(WG_X),
                    self.grid[1].div_ceil(WG_Y),
                    1,
                );
                self.integrate_initialized = true;
            }
        }
        self.march.draw(
            ctx.device,
            &mut cmds,
            march::Read {
                camera: camera_buf,
                fog: &self.fog_uniform_buf,
                globals: &self.globals_buf,
                media: &self.active_media_buf,
                local_media: &local_buf,
                grids: &grids,
                sampler: &self.linear_sampler,
                depth: &depth,
                light: write_idx,
            },
        );

        if let Some(query) = &self.timing_query {
            cmds.write_timestamp(query, 3);
        }
        // History is only meaningful once a grid has actually been written.
        self.history_valid = true;

        Ok(())
    }
}

/// Reads `ActiveMedia::light_count` of the previous frame without waiting.
#[cfg(feature = "gpu")]
#[derive(Default)]
struct LightCountReadback {
    staging: Option<wgpu::Buffer>,
    done: std::sync::Arc<std::sync::Mutex<Option<bool>>>,
    in_flight: bool,
    count: u32,
}

#[cfg(feature = "gpu")]
impl LightCountReadback {
    fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, media: Option<&wgpu::Buffer>) {
        if self.in_flight {
            let finished = self.done.lock().unwrap_or_else(|e| e.into_inner()).take();
            let Some(ok) = finished else {
                return;
            };
            self.in_flight = false;
            if let (true, Some(staging)) = (ok, self.staging.as_ref()) {
                if let Ok(data) = staging.slice(..).get_mapped_range() {
                    self.count = bytemuck::pod_read_unaligned(&data[..4]);
                }
                staging.unmap();
            }
        }
        let Some(media) = media else {
            self.count = 0;
            return;
        };
        let staging = self.staging.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Fog Light Count Readback"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(media, LIGHT_COUNT_OFFSET, staging, 0, 4);
        queue.submit([encoder.finish()]);
        let done = self.done.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *done.lock().unwrap_or_else(|e| e.into_inner()) = Some(result.is_ok());
            });
        self.in_flight = true;
    }
}

/// The report of a frame whose fog lights exceed what a crowded froxel reads.
#[cfg(feature = "gpu")]
fn light_cut_warning(count: u32) -> Option<String> {
    (count > FOG_MAX_FROXEL_LIGHTS).then(|| {
        format!(
            "WARNING: a crowded fog cell reads only the first {FOG_MAX_FROXEL_LIGHTS} fog lights. \
             {count} lights scatter in the fog; turn off fog light on some of them."
        )
    })
}

/// The report of a frame with more smoke than there is room for.
#[cfg(feature = "gpu")]
fn left_out_warning(blocks: usize) -> Option<String> {
    (blocks > 0).then(|| {
        format!("WARNING: {blocks} blocks of simulated smoke are not shown: more is in the scene than fits.")
    })
}

#[cfg(test)]
mod light_bound_tests {
    use super::*;

    #[test]
    fn the_froxel_light_bound_is_the_shader_s() {
        let source = include_str!("../shaders/volumetric_fog.wgsl");
        assert!(source.contains(&format!(
            "const FOG_MAX_FROXEL_LIGHTS: u32 = {FOG_MAX_FROXEL_LIGHTS}u;"
        )));
        assert!(source.contains("min(light_count(), FOG_MAX_FROXEL_LIGHTS)"));
    }

    #[test]
    fn the_fog_reads_the_shadow_maps_through_the_lights_snippet_only() {
        let source = include_str!("../shaders/shaft_maps.wgsl");
        assert!(source.contains("shadow_map_lit("));
        // A comparison of its own would be a second copy of the lookup.
        assert!(!source.contains("budget_compare("));
    }

    #[test]
    fn a_cut_light_list_is_reported_and_only_then() {
        assert_eq!(light_cut_warning(FOG_MAX_FROXEL_LIGHTS), None);
        let warning = light_cut_warning(FOG_MAX_FROXEL_LIGHTS + 1).expect("reported");
        assert!(warning.starts_with("WARNING:"), "{warning}");
    }
}
