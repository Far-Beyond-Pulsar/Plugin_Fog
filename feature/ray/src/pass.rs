//! The ray fog pass: resolve, march and temporal in one graph node.
//!
//! One node owns the reduced-resolution targets and their history, so nothing
//! pooled has to survive a frame. Per frame, on the graphics stream:
//!
//! 1. `cs_resolve` (one group): the view's global row, the suns, each volume's lights.
//! 2. `cs_march` (the grid, 8x8 groups): the scatter and its distances.
//! 3. `cs_temporal`: the march blended with last frame's, reprojected at the
//!    in-scatter weighted mean distance, variance clipped.
//!
//! The result is a layer of the frame's media (`media::LAYER`): light with no opacity, so what is behind the fog is
//! not dimmed. While nothing can hold fog (no live row, this frame or last), the
//! pass draws and publishes nothing, so ray fog "on" with no component costs two
//! liveness reads.

use helio_core::graph::ports::{Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    DebugViewDescriptor, Demands, PassContext, PassIo, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::gbuffer;
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_SNIPPET};
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::{media, wind};

use crate::{RayFogSettings, RAY_FOG_GLOBAL_ROWS, RAY_FOG_VOLUME_ROWS};

/// What the pass reads and publishes. The shadow maps and the traced scene are
/// both declared; a pass uses whichever it was built for.
#[derive(Clone, Copy)]
pub(crate) struct RayFogPorts {
    lights: Port<Buffer>,
    global_rows: Port<Buffer>,
    volume_rows: Port<Buffer>,
    wind: Port<Buffer>,
    sky_frame: Port<Buffer>,
    depth: Port<Texture>,
    sun_shadow_maps: Port<Value<()>>,
    shadow_matrices: Port<Buffer>,
    shadow_atlas: Opt<Texture>,
    static_shadow_atlas: Opt<Texture>,
    sun_occlusion_maps: Port<Texture>,
    sun_occlusion_frame: Port<Buffer>,
    sun_occlusion_pages: Port<Buffer>,
    sun_transmittance_map: Port<Texture>,
    sun_transmittance_frame: Port<Buffer>,
    occluders: helio_mesh_api::RayOccluderPorts,
    /// The casters traced instead of drawn into the sun's maps, as a coarse
    /// map (`helio_light_api::COARSE_SUN_FRAME`); read only by a pass built
    /// with it.
    coarse_frame: Port<Buffer>,
    coarse_map: Port<Buffer>,
    /// This node's layer of the frame's media.
    layer: Port<Value<media::MediaLayer>>,
    probe: Port<Value<RayFogProbe>>,
}

impl Ports for RayFogPorts {
    fn declare(io: &mut Io) -> Self {
        let lights = io.scene(helio_light_api::SCENE_LIGHTS);
        let global_rows = io.scene(RAY_FOG_GLOBAL_ROWS);
        let volume_rows = io.scene(RAY_FOG_VOLUME_ROWS);
        let scene = helio_mesh_api::OccluderScene::declare(io);
        Self {
            lights,
            global_rows,
            volume_rows,
            wind: io.optional(wind::FRAME.name, wind::FRAME),
            sky_frame: io.optional("sky_frame", SKY_FRAME),
            depth: io.read("depth", gbuffer::DEPTH),
            sun_shadow_maps: io.optional("sun_shadow_maps", helio_light_api::SUN_SHADOW_MAPS),
            shadow_matrices: io.optional("shadow_matrices", helio_light_api::SHADOW_MATRICES),
            shadow_atlas: io.maybe("shadow_atlas", helio_light_api::SHADOW_ATLAS),
            static_shadow_atlas: io
                .maybe("static_shadow_atlas", helio_light_api::STATIC_SHADOW_ATLAS),
            sun_occlusion_maps: io
                .optional("sun_occlusion_maps", helio_light_api::SUN_OCCLUSION_MAPS),
            sun_occlusion_frame: io
                .optional("sun_occlusion_frame", helio_light_api::SUN_OCCLUSION_FRAME),
            sun_occlusion_pages: io
                .optional("sun_occlusion_pages", helio_light_api::SUN_OCCLUSION_PAGES),
            sun_transmittance_map: io.optional("sun_transmittance_map", sun_transmittance::MAP),
            sun_transmittance_frame: io
                .optional("sun_transmittance_frame", sun_transmittance::FRAME),
            occluders: helio_mesh_api::RayOccluderPorts::declare(io, scene),
            coarse_frame: io.optional("coarse_sun_frame", helio_light_api::COARSE_SUN_FRAME),
            coarse_map: io.optional("coarse_sun_map", helio_light_api::COARSE_SUN_MAP),
            layer: io.entry("media_layer", media::LAYER),
            probe: io.offer("probe", RAY_FOG_PROBE),
        }
    }
}

/// The first of the ray fog debug views' modes.
pub const DEBUG_VIEW_FIRST: u32 = 400;

/// The debug views, drawn by the march in place of the fog: the shadow provider, the taps used, the knee, the volumes.
pub const DEBUG_VIEWS: [DebugViewDescriptor; 4] = [
    DebugViewDescriptor {
        name: "Ray Fog: Shadow Provider",
        debug_mode: DEBUG_VIEW_FIRST,
        description: "Green where the sun's shadow maps light the fog, red where none exist",
    },
    DebugViewDescriptor {
        name: "Ray Fog: Taps Used",
        debug_mode: DEBUG_VIEW_FIRST + 1,
        description: "Visibility taps a pixel spent over its budget, green to red",
    },
    DebugViewDescriptor {
        name: "Ray Fog: Cap Hits",
        debug_mode: DEBUG_VIEW_FIRST + 2,
        description: "How far the scattered light is into the soft knee (red at 1 and over)",
    },
    DebugViewDescriptor {
        name: "Ray Fog: Volumes",
        debug_mode: DEBUG_VIEW_FIRST + 3,
        description: "Volumes the ray crosses at each pixel, over the per-pixel list",
    },
];

fn debug_view_of(mode: u32) -> u32 {
    if (DEBUG_VIEW_FIRST..DEBUG_VIEW_FIRST + DEBUG_VIEWS.len() as u32).contains(&mode) {
        mode - DEBUG_VIEW_FIRST + 1
    } else {
        0
    }
}

const STAT_PIXELS: &str = "ray_fog.pixels";
const STAT_TAPS: &str = "ray_fog.taps";
const STAT_TAPS_CUT: &str = "ray_fog.taps_cut";
const STAT_CAP_HITS: &str = "ray_fog.cap_hits";
const STAT_GRID: &str = "ray_fog.grid_pixels";
/// Traced lights' rays stopped at their candidate bounds.
const STAT_RAYS_CUT: &str = "ray_fog.rays_cut";
/// Volumes marched (one view's list; views add).
const STAT_VOLUMES: &str = "ray_fog.volumes";
/// Volumes in view left out of a full list.
const STAT_VOLUMES_DROPPED: &str = "ray_fog.volumes_dropped";
/// Views whose volume rows were full, so more may exist than were considered.
const STAT_VOLUMES_FULL: &str = "ray_fog.volume_rows_full";
/// Views drawn from the shadow maps, and with rays.
const STAT_PROVIDER_MAPS: &str = "ray_fog.provider_maps";
const STAT_PROVIDER_RAYS: &str = "ray_fog.provider_rays";
/// Grid pixels whose scattering was not a number (a broken light or row).
const STAT_NONFINITE: &str = "ray_fog.nonfinite";
/// The first sun's cascades where the maps are read: a texel's side in mm and
/// the tile's side in texels, nearest cascade first (views add).
const STAT_CASCADE_TEXEL: [&str; 4] = [
    "ray_fog.sun_texel_mm_0",
    "ray_fog.sun_texel_mm_1",
    "ray_fog.sun_texel_mm_2",
    "ray_fog.sun_texel_mm_3",
];
const STAT_CASCADE_TILE: [&str; 4] = [
    "ray_fog.sun_tile_0",
    "ray_fog.sun_tile_1",
    "ray_fog.sun_tile_2",
    "ray_fog.sun_tile_3",
];

/// The shader's `Resolved`, in bytes: eight words, the light counts and lists, the volumes,
/// the air before each sun.
pub(crate) const RESOLVED_BYTES: u64 = (8 + 64 + 512 + 64 + 8) * 4;

/// The Problems panel's line when volumes were left out.
pub(crate) fn volume_warning(dropped: u64, rows_full: bool) -> Option<String> {
    let max = crate::MAX_VOLUMES;
    let scene = crate::MAX_SCENE_VOLUMES;
    let full = format!(
        "Only the first {scene} ray fog volumes of the level are considered; remove or merge some."
    );
    match (dropped > 0, rows_full) {
        (false, false) => None,
        (false, true) => Some(format!(
            "WARNING: the level has too many ray fog volumes. {full}"
        )),
        (true, _) => {
            Some(format!(
            "WARNING: more than {max} ray fog volumes are in view. The {max} nearest the camera \
             are drawn and {dropped} others are left out.{}",
            if rows_full { format!(" {full}") } else { String::new() }
        ))
        }
    }
}

/// Storage buffers the maps march binds with the coarse sun map: its own seven
/// (six and the shadow matrices) and the map's frame row and texels. More than
/// wgpu's default limit of 8.
pub(crate) const COARSE_STORAGE_BUFFERS: u32 = 9;

/// Whether a device with `limits` can bind the coarse sun march.
pub(crate) fn coarse_sun_fits(limits: &wgpu::Limits) -> bool {
    limits.max_storage_buffers_per_shader_stage >= COARSE_STORAGE_BUFFERS
}

/// The Problems panel's line when the device cannot bind the coarse sun map.
pub(crate) fn coarse_refused_warning(limit: u32) -> String {
    format!(
        "WARNING: ray fog ignores the coarse sun map on this GPU. It needs \
         {COARSE_STORAGE_BUFFERS} storage buffers per shader stage and the device binds {limit}, \
         so casters held only by that map cast no shaft in the ray fog."
    )
}

/// Storage buffers the maps march binds with the terrain's sun occlusion: its
/// seven and the occlusion's page tables, and the coarse sun map's two where it
/// is read. Without that map they are within wgpu's default limit.
pub(crate) const fn terrain_storage_buffers(coarse: bool) -> u32 {
    if coarse {
        COARSE_STORAGE_BUFFERS + 1
    } else {
        8
    }
}

/// Whether a device with `limits` can bind the maps march with the terrain's sun
/// occlusion.
pub(crate) fn terrain_fits(limits: &wgpu::Limits, coarse: bool) -> bool {
    limits.max_storage_buffers_per_shader_stage >= terrain_storage_buffers(coarse)
}

/// The Problems panel's line when the device cannot bind the terrain's sun
/// occlusion beside the march's other buffers.
pub(crate) fn terrain_refused_warning(limit: u32) -> String {
    format!(
        "WARNING: ray fog's sun shafts ignore terrain the shadow maps do not hold on this GPU, \
         which binds {limit} storage buffers per shader stage. Clouds still dim them."
    )
}

/// The Problems panel's line when pixels were dropped as not a number.
pub(crate) fn nonfinite_warning(pixels: u64) -> Option<String> {
    (pixels > 0).then(|| {
        format!(
            "WARNING: ray fog computed a non-finite value on {pixels} of its pixels and left them \
             unlit: check the lights' colour, intensity and placement and the ray fog values."
        )
    })
}
const SCATTER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const NOISE_TILE: u32 = 64;

/// The shader's `RayFogGlobals` (160 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    origin_hi: [f32; 4],
    origin_lo: [f32; 4],
    stat_slots: [u32; 4],
    low_size: [u32; 2],
    full_size: [u32; 2],
    view_id: u32,
    frame: u32,
    steps: u32,
    local_lights: u32,
    flutter: f32,
    time: f32,
    rays_cut_slot: u32,
    /// `RayFogSettings::max_distance`: no medium is marched past it.
    max_distance: f32,
    shaft_cap: f32,
    volumes_slot: u32,
    dropped_slot: u32,
    full_slot: u32,
    nonfinite_slot: u32,
    debug_view: u32,
    _pad: [u32; 2],
    cascade_texel_slots: [u32; 4],
    cascade_tile_slots: [u32; 4],
}

/// The temporal shader's `TemporalParams` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TemporalParams {
    blend: f32,
    valid: u32,
    low_size: [u32; 2],
}

struct Tex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Tex {
    fn new(
        device: &wgpu::Device,
        label: &str,
        size: [u32; 2],
        format: wgpu::TextureFormat,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        Self { texture, view }
    }
}

/// What the grid's size decides.
struct Targets {
    low: [u32; 2],
    full: [u32; 2],
    scatter: Tex,
    info: Tex,
    history: [Tex; 2],
}

/// The buffers and views the march's group was made over, in binding order.
type MarchKey = (Vec<wgpu::Buffer>, Vec<wgpu::TextureView>);

/// The bind group of what the march's rays meet.
const OCCLUDERS_GROUP: u32 = 1;

/// The shadow maps' lookup, and what stands for it where none is read.
const MAPS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use ray_fog_map_reach", "../shaders/ray_fog_maps.wgsl");
const NO_MAPS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::shader::ShaderSnippet::new(
    "//!use ray_fog_map_reach",
    "fn map_reach(light: GpuLight, p: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0); }\n\
     fn report_sun_cascades() {}\n",
);
/// `light_reach` from the shadow maps alone, and by rays.
const MAPPED_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use ray_fog_light_reach",
    "../shaders/ray_fog_mapped.wgsl"
);
/// `light_reach` from the shadow maps and the coarse sun map.
const COARSE_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use ray_fog_light_reach",
    "../shaders/ray_fog_mapped_coarse.wgsl"
);
const RAYS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use ray_fog_light_reach", "../shaders/ray_fog_rays.wgsl");

/// What dims a sun past its casters, and what stands for each where it is not read.
const TERRAIN_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use ray_fog_sun_terrain",
    "../shaders/ray_fog_sun_terrain.wgsl"
);
const NO_TERRAIN_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::shader::ShaderSnippet::new(
        "//!use ray_fog_sun_terrain",
        "fn sun_terrain(p: vec3<f32>) -> f32 { return 1.0; }\n",
    );
const CLOUDS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use ray_fog_sun_clouds",
    "../shaders/ray_fog_sun_clouds.wgsl"
);
const NO_CLOUDS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::shader::ShaderSnippet::new(
    "//!use ray_fog_sun_clouds",
    "fn sun_clouds(toward: vec3<f32>, p: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0); }\n",
);

/// The march with its light traced ([`RayFogPass::march_rt_snippets`]): the one
/// march shader, declaring what the rays meet, on a device whose material
/// textures are bound as `binding`.
pub(crate) fn march_rt_source(binding: helio_mats::MaterialBindingConfig) -> String {
    format!(
        "enable wgpu_ray_query;\n{}//!use light_rays\n{}\n{}",
        helio_mats::vg_alpha::module_header(binding),
        helio_mesh_api::RayOccluders::bindings_wgsl(
            binding,
            helio_mesh_api::OccluderAlpha::OwnTable,
            OCCLUDERS_GROUP,
        ),
        include_str!("../shaders/ray_fog_march.wgsl"),
    )
}

/// How a march's light is cut.
enum LightReach {
    /// By the frame's shadow maps.
    Maps,
    /// By rays against its meshes.
    Rays {
        occluders: Box<helio_mesh_api::RayOccluders>,
    },
}

impl LightReach {
    /// Whether the march samples the shadow maps: always without rays, and
    /// with them when [`RayFogSettings::sun_maps`] asks.
    fn reads_maps(&self, settings: &RayFogSettings) -> bool {
        matches!(self, Self::Maps) || settings.sun_maps
    }
}

/// What a host or a test reads of the built pass (`graph.offered(RAY_FOG_PROBE)`).
/// Its reads block: never for a frame.
#[derive(Clone, Default)]
pub struct RayFogProbe(std::sync::Arc<std::sync::Mutex<Captured>>);

#[derive(Default)]
struct Captured {
    resolved: Option<wgpu::Buffer>,
    /// The last frame's result, and its size.
    scatter: Option<(wgpu::Texture, [u32; 2])>,
}

/// The handle the ray fog pass offers.
pub const RAY_FOG_PROBE: Contract<Value<RayFogProbe>> =
    Contract::<Value<RayFogProbe>>::value("ray_fog_probe", "helio.ray_fog.probe");

impl RayFogProbe {
    /// The march's last result (rgb scatter, no opacity) read back, for
    /// tests and tools. Blocks: never for a frame.
    pub fn capture_scatter(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<([u32; 2], Vec<[f32; 4]>)> {
        let (history, [w, h]) = self.0.lock().unwrap().scatter.clone()?;
        let row = (w * 8).next_multiple_of(256);
        let readback = buffer(
            device,
            "Ray Fog Readback",
            u64::from(row * h),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            history.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = readback.slice(..).get_mapped_range().ok()?.to_vec();
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let at = (y * row + x * 8) as usize;
                let px: [u16; 4] = std::array::from_fn(|i| {
                    u16::from_le_bytes([data[at + i * 2], data[at + i * 2 + 1]])
                });
                out.push(px.map(half_to_f32));
            }
        }
        Some(([w, h], out))
    }

    /// The resolve step's answer (`global_row, sun_count, sun_a, sun_b, volumes marched,
    /// suns dropped, volumes dropped`), for tests and tools.
    pub fn capture_resolved(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<[u32; 7]> {
        let resolved = self.0.lock().unwrap().resolved.clone()?;
        let readback = buffer(
            device,
            "Ray Fog Resolved Readback",
            RESOLVED_BYTES,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&resolved, 0, &readback, 0, RESOLVED_BYTES);
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = readback.slice(..).get_mapped_range().ok()?;
        let words: &[u32] = bytemuck::cast_slice(&data[..28]);
        Some(std::array::from_fn(|i| words[i]))
    }
}

pub struct RayFogPass {
    decls: Vec<PortDecl>,
    io: RayFogPorts,
    probe: RayFogProbe,
    settings: RayFogSettings,
    reach: LightReach,
    /// The march reads the coarse sun map too (a maps march only).
    coarse: bool,
    /// The device's storage buffer limit where it refused the coarse sun march,
    /// for [`coarse_refused_warning`].
    coarse_refused: Option<u32>,
    /// The march reads the terrain's sun occlusion
    /// ([`RayFogSettings::sun_shading`], and the device can bind it).
    terrain: bool,
    /// The device's storage buffer limit where it refused the terrain's sun
    /// occlusion, for [`terrain_refused_warning`].
    terrain_refused: Option<u32>,
    /// The maps' readers' say in how far the sun's cascades reach.
    media_reach: Option<helio_light_api::MediaReach>,

    noise_pipeline: wgpu::ComputePipeline,
    noise_layout: wgpu::BindGroupLayout,
    noise: wgpu::TextureView,
    noise_bg: Option<wgpu::BindGroup>,
    noise_ready: bool,

    resolve_pipeline: wgpu::ComputePipeline,
    march_pipeline: wgpu::ComputePipeline,
    march_layout: wgpu::BindGroupLayout,
    temporal_pipeline: wgpu::ComputePipeline,
    temporal_layout: wgpu::BindGroupLayout,

    shadow_sampler: wgpu::Sampler,
    repeat_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,

    globals: wgpu::Buffer,
    resolved: wgpu::Buffer,
    temporal_params: wgpu::Buffer,
    no_stats: wgpu::Buffer,
    fallback_shadow: wgpu::TextureView,
    fallback_shadow_cleared: bool,

    targets: Option<Targets>,
    march_bg: Option<(MarchKey, wgpu::BindGroup)>,
    temporal_bg: [Option<wgpu::BindGroup>; 2],

    global_rows: helio_core::SceneBufferLiveness,
    volume_rows: helio_core::SceneBufferLiveness,
    live_last_frame: bool,
    quiet: bool,
    debug_mode: u32,

    write_idx: usize,
    history_valid: bool,
    last_frame: Option<u64>,
    previous_view_proj: Option<[f32; 16]>,
    previous_origin: Option<[u64; 3]>,
    time: f32,
    frame: u32,
    /// The latest read-back volume counts, for [`volume_warning`].
    volumes_dropped: u64,
    volume_rows_full: bool,
    /// The latest read-back count, for [`nonfinite_warning`].
    nonfinite_pixels: u64,
}

fn texture_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn buffer_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn sampler_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::SamplerBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(ty),
        count: None,
    }
}

fn storage_texture_entry(
    binding: u32,
    format: wgpu::TextureFormat,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension,
        },
        count: None,
    }
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn half_to_f32(bits: u16) -> f32 {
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

impl RayFogPass {
    /// The snippets the march's shader reads on the shadow-atlas path.
    pub fn march_snippets() -> [helio_core::shader::ShaderSnippet; 11] {
        [
            helio_frame_api::media::SNIPPET,
            helio_light_api::LIGHT_LIST_SNIPPET,
            SKY_SNIPPET,
            MAPPED_SNIPPET,
            MAPS_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            wind::SNIPPET,
            NO_TERRAIN_SNIPPET,
            NO_CLOUDS_SNIPPET,
        ]
    }

    /// `snippets` (one of the `march_*snippets`, which leave the sun undimmed)
    /// reading the terrain's sun occlusion and the frame's sun transmittance as
    /// asked.
    pub fn with_sun_terms(
        mut snippets: Vec<helio_core::shader::ShaderSnippet>,
        terrain: bool,
        clouds: bool,
    ) -> Vec<helio_core::shader::ShaderSnippet> {
        for (asked, real, library) in [
            (
                terrain,
                TERRAIN_SNIPPET,
                helio_light_api::SUN_OCCLUSION_SNIPPET,
            ),
            (clouds, CLOUDS_SNIPPET, sun_transmittance::SNIPPET),
        ] {
            if asked {
                snippets.retain(|snippet| snippet.marker != real.marker);
                snippets.extend([real, library]);
            }
        }
        snippets
    }

    /// [`Self::march_snippets`] with the coarse sun map's lookup.
    pub fn march_coarse_snippets() -> Vec<helio_core::shader::ShaderSnippet> {
        let mut snippets: Vec<_> = Self::march_snippets()
            .into_iter()
            .map(|snippet| {
                if snippet.marker == MAPPED_SNIPPET.marker {
                    COARSE_SNIPPET
                } else {
                    snippet
                }
            })
            .collect();
        snippets.extend([
            helio_light_api::COARSE_SUN_FRAME_SNIPPET,
            helio_light_api::COARSE_SUN_SNIPPET,
        ]);
        snippets
    }

    /// The snippets the march's shader reads on the ray-query path; with
    /// `sun_maps` ([`RayFogSettings::sun_maps`]), the shadow maps' lookup too.
    pub fn march_rt_snippets(sun_maps: bool) -> Vec<helio_core::shader::ShaderSnippet> {
        let mut snippets = helio_mesh_api::RAY_OCCLUDER_SNIPPETS.to_vec();
        snippets.extend([
            helio_frame_api::media::SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
            helio_light_api::LIGHT_LIST_SNIPPET,
            SKY_SNIPPET,
            helio_light_api::LIGHT_RAY_SNIPPET,
            wind::SNIPPET,
            RAYS_SNIPPET,
            NO_TERRAIN_SNIPPET,
            NO_CLOUDS_SNIPPET,
        ]);
        if sun_maps {
            snippets.extend([
                MAPS_SNIPPET,
                helio_light_api::SHADOW_ATLAS_SNIPPET,
                helio_light_api::SHADOW_LOOKUP_SNIPPET,
                helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            ]);
        } else {
            snippets.push(NO_MAPS_SNIPPET);
        }
        snippets
    }

    /// Its light is cut by the shadow maps the frame publishes.
    pub fn new(device: &wgpu::Device, settings: RayFogSettings) -> Self {
        Self::build(device, settings, LightReach::Maps, false)
    }

    /// [`Self::new`], for a graph that publishes a coarse sun map
    /// (`helio_light_api::CoarseSunPublished`): the sun's scattering is also
    /// cut by the casters the map holds. A device that cannot bind the map
    /// ([`coarse_sun_fits`]) gets [`Self::new`]'s march and a warning in
    /// [`RenderPass::diagnostics`].
    pub fn with_coarse_sun(device: &wgpu::Device, settings: RayFogSettings) -> Self {
        Self::build(device, settings, LightReach::Maps, true)
    }

    /// Its light is cut by rays against the frame's meshes; the sun's shadow
    /// maps are read only when [`RayFogSettings::sun_maps`] asks. The device has
    /// ray queries.
    pub fn traced(device: &wgpu::Device, queue: &wgpu::Queue, settings: RayFogSettings) -> Self {
        let reach = LightReach::Rays {
            occluders: Box::new(helio_mesh_api::RayOccluders::new(
                device,
                queue,
                wgpu::ShaderStages::COMPUTE,
                helio_mesh_api::OccluderAlpha::OwnTable,
            )),
        };
        Self::build(device, settings, reach, false)
    }

    fn build(
        device: &wgpu::Device,
        settings: RayFogSettings,
        reach: LightReach,
        coarse: bool,
    ) -> Self {
        // Decided before any layout or pipeline is made: one over the limit is
        // a validation error, not a result.
        let limits = device.limits();
        let coarse_refused = (coarse && !coarse_sun_fits(&limits))
            .then_some(limits.max_storage_buffers_per_shader_stage);
        let coarse = coarse && coarse_refused.is_none();
        // Only the maps march is near the limit: a ray-query device binds far more.
        let terrain_capped = settings.sun_shading
            && matches!(reach, LightReach::Maps)
            && !terrain_fits(&limits, coarse);
        let terrain = settings.sun_shading && !terrain_capped;
        let terrain_refused = terrain_capped.then_some(limits.max_storage_buffers_per_shader_stage);
        let clouds = settings.sun_shading;
        let compute = wgpu::ShaderStages::COMPUTE;
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let uniform = wgpu::BufferBindingType::Uniform;
        let float = |filterable| wgpu::TextureSampleType::Float { filterable };
        let d2 = wgpu::TextureViewDimension::D2;
        let depth = wgpu::TextureSampleType::Depth;

        let pipeline = |module: &wgpu::ShaderModule,
                        layout: &wgpu::PipelineLayout,
                        label: &str,
                        entry: &str| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };

        // The resolve and the march share one layout: the same groups, two entry
        // points.
        let march_shader = match &reach {
            LightReach::Maps => helio_core::shader::module_with(
                device,
                "Ray Fog March",
                helio_core::include_wgsl!("../shaders/ray_fog_march.wgsl"),
                &Self::with_sun_terms(
                    if coarse {
                        Self::march_coarse_snippets()
                    } else {
                        Self::march_snippets().to_vec()
                    },
                    terrain,
                    clouds,
                ),
            ),
            LightReach::Rays { .. } => helio_core::shader::module_with(
                device,
                "Ray Fog March",
                &march_rt_source(helio_mats::MaterialBindingConfig::for_device(device)),
                &Self::with_sun_terms(Self::march_rt_snippets(settings.sun_maps), terrain, clouds),
            ),
        };
        let d2_array = wgpu::TextureViewDimension::D2Array;
        let mut march_entries = vec![
            buffer_entry(0, compute, ro),
            buffer_entry(1, compute, uniform),
            buffer_entry(2, compute, ro),
            texture_entry(7, compute, depth, d2),
            buffer_entry(8, compute, ro),
            buffer_entry(9, compute, ro),
            buffer_entry(10, compute, rw),
            texture_entry(11, compute, float(true), wgpu::TextureViewDimension::D3),
            sampler_entry(12, compute, wgpu::SamplerBindingType::Filtering),
            storage_texture_entry(13, SCATTER_FORMAT, d2),
            storage_texture_entry(14, SCATTER_FORMAT, d2),
            buffer_entry(16, compute, rw),
            buffer_entry(17, compute, uniform),
            buffer_entry(22, compute, uniform),
        ];
        if terrain {
            march_entries.extend([
                buffer_entry(3, compute, uniform),
                texture_entry(4, compute, float(false), d2),
                buffer_entry(5, compute, ro),
            ]);
        }
        if clouds {
            march_entries.extend([
                buffer_entry(25, compute, uniform),
                texture_entry(26, compute, float(false), d2),
            ]);
        }
        if reach.reads_maps(&settings) {
            march_entries.extend([
                buffer_entry(18, compute, ro),
                texture_entry(19, compute, depth, d2_array),
                texture_entry(20, compute, depth, d2_array),
                sampler_entry(21, compute, wgpu::SamplerBindingType::Comparison),
            ]);
        }
        if coarse {
            march_entries.extend([buffer_entry(23, compute, ro), buffer_entry(24, compute, ro)]);
        }
        let march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ray Fog March BGL"),
            entries: &march_entries,
        });
        let march_groups = match &reach {
            LightReach::Maps => vec![Some(&march_layout)],
            LightReach::Rays { occluders, .. } => {
                vec![Some(&march_layout), Some(occluders.layout())]
            }
        };
        let march_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Ray Fog March PL"),
            bind_group_layouts: &march_groups,
            immediate_size: 0,
        });
        let resolve_pipeline = pipeline(&march_shader, &march_pl, "Ray Fog Resolve", "cs_resolve");
        let march_pipeline = pipeline(&march_shader, &march_pl, "Ray Fog March", "cs_march");

        let temporal_shader = helio_core::shader::module_with(
            device,
            "Ray Fog Temporal",
            helio_core::include_wgsl!("../shaders/ray_fog_temporal.wgsl"),
            &[],
        );
        let temporal_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ray Fog Temporal BGL"),
            entries: &[
                buffer_entry(0, compute, ro),
                buffer_entry(1, compute, uniform),
                texture_entry(2, compute, float(false), d2),
                texture_entry(3, compute, float(true), d2),
                sampler_entry(4, compute, wgpu::SamplerBindingType::Filtering),
                storage_texture_entry(5, SCATTER_FORMAT, d2),
                texture_entry(6, compute, float(false), d2),
            ],
        });
        let temporal_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Ray Fog Temporal PL"),
            bind_group_layouts: &[Some(&temporal_layout)],
            immediate_size: 0,
        });
        let temporal_pipeline = pipeline(
            &temporal_shader,
            &temporal_pl,
            "Ray Fog Temporal",
            "cs_temporal",
        );

        let noise_shader = helio_core::shader::module_with(
            device,
            "Ray Fog Noise",
            helio_core::include_wgsl!("../shaders/ray_fog_noise.wgsl"),
            &[],
        );
        let noise_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ray Fog Noise BGL"),
            entries: &[storage_texture_entry(
                0,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureViewDimension::D3,
            )],
        });
        let noise_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Ray Fog Noise PL"),
            bind_group_layouts: &[Some(&noise_layout)],
            immediate_size: 0,
        });
        let noise_pipeline = pipeline(&noise_shader, &noise_pl, "Ray Fog Noise", "cs_noise");
        let noise_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Ray Fog Noise"),
            size: wgpu::Extent3d {
                width: NOISE_TILE,
                height: NOISE_TILE,
                depth_or_array_layers: NOISE_TILE,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let noise = noise_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Ray Fog Shadow Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Ray Fog Noise Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Ray Fog History Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        // Stands in for an atlas no shadow pass publishes: lit everywhere.
        let fallback_shadow = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Ray Fog Empty Shadow Atlas"),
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

        let (decls, io) = RayFogPorts::declared(Vec::new());
        Self {
            decls,
            io,
            probe: RayFogProbe::default(),
            settings,
            reach,
            coarse,
            coarse_refused,
            terrain,
            terrain_refused,
            media_reach: None,
            noise_pipeline,
            noise_layout,
            noise,
            noise_bg: None,
            noise_ready: false,
            resolve_pipeline,
            march_pipeline,
            march_layout,
            temporal_pipeline,
            temporal_layout,
            shadow_sampler,
            repeat_sampler,
            linear_sampler,
            globals: buffer(
                device,
                "Ray Fog Globals",
                std::mem::size_of::<Globals>() as u64,
                uniform_usage,
            ),
            resolved: buffer(
                device,
                "Ray Fog Resolved",
                RESOLVED_BYTES,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            temporal_params: buffer(device, "Ray Fog Temporal Params", 16, uniform_usage),
            no_stats: buffer(
                device,
                "Ray Fog No Stats",
                u64::from(helio_core::stats::CAPACITY) * 4,
                storage,
            ),
            fallback_shadow,
            fallback_shadow_cleared: false,
            targets: None,
            march_bg: None,
            temporal_bg: [None, None],
            global_rows: helio_core::SceneBufferLiveness::default(),
            volume_rows: helio_core::SceneBufferLiveness::default(),
            live_last_frame: true,
            quiet: false,
            debug_mode: 0,
            write_idx: 0,
            history_valid: false,
            last_frame: None,
            previous_view_proj: None,
            previous_origin: None,
            time: 0.0,
            frame: 0,
            volumes_dropped: 0,
            volume_rows_full: false,
            nonfinite_pixels: 0,
        }
    }

    fn reads_maps(&self) -> bool {
        self.reach.reads_maps(&self.settings)
    }

    /// Keeps the sun's cascades reaching the march's distance while there is
    /// fog to march: it samples them in mid-air, against the sky too.
    pub fn with_media_reach(mut self, reader: helio_light_api::MediaReach) -> Self {
        self.media_reach = Some(reader);
        self
    }

    /// Whether the pass draws nothing (nothing can hold fog).
    pub fn is_quiet(&self) -> bool {
        self.quiet
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, full: [u32; 2]) {
        let low = crate::reference::grid_size(full, self.settings.divisor);
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.low == low && t.full == full)
        {
            return;
        }
        self.targets = Some(Targets {
            low,
            full,
            scatter: Tex::new(device, "Ray Fog Scatter", low, SCATTER_FORMAT),
            info: Tex::new(device, "Ray Fog Info", low, SCATTER_FORMAT),
            history: [
                Tex::new(device, "Ray Fog History 0", low, SCATTER_FORMAT),
                Tex::new(device, "Ray Fog History 1", low, SCATTER_FORMAT),
            ],
        });
        self.march_bg = None;
        self.temporal_bg = [None, None];
        self.history_valid = false;
    }
}

impl RenderPass for RayFogPass {
    fn name(&self) -> &'static str {
        "RayFog"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn debug_views(&self) -> &'static [DebugViewDescriptor] {
        &DEBUG_VIEWS
    }

    fn debug_view_category(&self, _debug_mode: u32) -> &'static str {
        "Ray Fog"
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        let maps = !self.quiet && self.reads_maps();
        if let Some(reader) = &self.media_reach {
            reader.set(if maps {
                self.settings.max_distance
            } else {
                0.0
            });
        }
        if maps {
            demands.demand(self.io.sun_shadow_maps);
        }
        if self.coarse && !self.quiet {
            demands.demand(self.io.coarse_frame);
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let mut live = false;
        for (liveness, port) in [
            (&mut self.global_rows, self.io.global_rows),
            (&mut self.volume_rows, self.io.volume_rows),
        ] {
            let rows = ctx.rows(port);
            let rows = rows.as_ref();
            liveness.update(ctx.device, ctx.queue, rows);
            live |= rows.is_some_and(|handle| liveness.maybe_live(handle));
        }
        self.quiet = !live && !self.live_last_frame;
        if self.quiet {
            self.volumes_dropped = 0;
            self.volume_rows_full = false;
            self.nonfinite_pixels = 0;
        }
        self.live_last_frame = live;
        self.time += ctx.delta_time.max(0.0);
        Ok(())
    }

    fn diagnostics(&self) -> Option<String> {
        let lines: Vec<String> = [
            self.coarse_refused
                .filter(|_| !self.quiet)
                .map(coarse_refused_warning),
            self.terrain_refused
                .filter(|_| !self.quiet)
                .map(terrain_refused_warning),
            volume_warning(self.volumes_dropped, self.volume_rows_full),
            nonfinite_warning(self.nonfinite_pixels),
        ]
        .into_iter()
        .flatten()
        .collect();
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    fn offer(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.probe, self.probe.clone());
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let Some(targets) = self.targets.as_ref().filter(|_| !self.quiet) else {
            return;
        };
        ports.publish(
            self.io.layer,
            media::MediaLayer {
                colour: targets.history[self.write_idx].view.clone(),
                info: targets.info.view.clone(),
                metres: 1.0,
                in_scene_colour: false,
            },
        );
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.march_bg = None;
        self.temporal_bg = [None, None];
        self.history_valid = false;
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.quiet {
            return Ok(());
        }
        let device = ctx.device;
        let depth = ctx.view(self.io.depth);
        let size = depth.texture().size();
        self.ensure_targets(device, [size.width, size.height]);

        // History is good only for the frame right after one this pass drew, from the camera
        // this frame's matrices say it came from, in the same frame origin.
        let cam = ctx.camera_data;
        let origin = [
            ctx.world_origin.x.to_bits(),
            ctx.world_origin.y.to_bits(),
            ctx.world_origin.z.to_bits(),
        ];
        let continuous = self.last_frame.is_some_and(|f| f + 1 == ctx.frame_num)
            && self.previous_origin == Some(origin)
            && self.previous_view_proj.is_some_and(|prev| {
                prev.iter()
                    .zip(cam.prev_view_proj)
                    .all(|(a, b)| b.is_finite() && (a - b).abs() <= 0.001)
            });
        if !continuous {
            self.history_valid = false;
        }
        self.last_frame = Some(ctx.frame_num);
        self.previous_origin = Some(origin);
        self.previous_view_proj = Some(cam.view_proj);
        self.frame = self.frame.wrapping_add(1);

        if self.reads_maps() && !self.fallback_shadow_cleared {
            let mut cmds = ctx.graphics_cmds();
            let _clear = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Ray Fog Empty Shadow Atlas clear"),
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

        let (low, full) = {
            let t = self.targets.as_ref().expect("targets");
            (t.low, t.full)
        };
        let write_idx = self.write_idx ^ 1;
        let read_idx = 1 - write_idx;

        // Statistics: the GPU's counters, and what the CPU knows.
        let maps_read = self.reads_maps();
        let mut cascade_texel_slots = [helio_core::stats::CAPACITY - 1; 4];
        let mut cascade_tile_slots = [helio_core::stats::CAPACITY - 1; 4];
        let (stats_buffer, slots, rays_cut_slot, volume_slots, nonfinite_slot) = match ctx.stats() {
            Some(stats) => {
                stats.add_named(STAT_GRID, u64::from(low[0]) * u64::from(low[1]));
                if maps_read {
                    stats.add_named(STAT_PROVIDER_MAPS, 1);
                }
                if matches!(self.reach, LightReach::Rays { .. }) {
                    stats.add_named(STAT_PROVIDER_RAYS, 1);
                }
                if maps_read {
                    cascade_texel_slots = STAT_CASCADE_TEXEL.map(|name| stats.slot(name).index());
                    cascade_tile_slots = STAT_CASCADE_TILE.map(|name| stats.slot(name).index());
                }
                let latest = stats.latest();
                self.volumes_dropped = latest.get(STAT_VOLUMES_DROPPED).unwrap_or(0);
                self.volume_rows_full = latest.get(STAT_VOLUMES_FULL).unwrap_or(0) > 0;
                self.nonfinite_pixels = latest.get(STAT_NONFINITE).unwrap_or(0);
                (
                    stats.buffer().clone(),
                    [STAT_PIXELS, STAT_TAPS, STAT_TAPS_CUT, STAT_CAP_HITS]
                        .map(|name| stats.slot(name).index()),
                    stats.slot(STAT_RAYS_CUT).index(),
                    [STAT_VOLUMES, STAT_VOLUMES_DROPPED, STAT_VOLUMES_FULL]
                        .map(|name| stats.slot(name).index()),
                    stats.slot(STAT_NONFINITE).index(),
                )
            }
            None => (
                self.no_stats.clone(),
                [helio_core::stats::CAPACITY - 1; 4],
                helio_core::stats::CAPACITY - 1,
                [helio_core::stats::CAPACITY - 1; 3],
                helio_core::stats::CAPACITY - 1,
            ),
        };

        let o = ctx.world_origin;
        let hi = o.as_vec3();
        let lo = (o - hi.as_dvec3()).as_vec3();
        let globals = Globals {
            origin_hi: hi.extend(0.0).to_array(),
            origin_lo: lo.extend(0.0).to_array(),
            stat_slots: slots,
            low_size: low,
            full_size: full,
            view_id: cam.jitter_frame[3].to_bits(),
            frame: self.frame,
            steps: self.settings.steps,
            local_lights: u32::from(self.settings.local_lights),
            flutter: self.settings.flutter,
            time: self.time,
            rays_cut_slot,
            max_distance: self.settings.max_distance,
            shaft_cap: self.settings.shaft_cap,
            volumes_slot: volume_slots[0],
            dropped_slot: volume_slots[1],
            full_slot: volume_slots[2],
            nonfinite_slot,
            debug_view: debug_view_of(self.debug_mode),
            _pad: [0; 2],
            cascade_texel_slots,
            cascade_tile_slots,
        };
        ctx.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        ctx.queue.write_buffer(
            &self.temporal_params,
            0,
            bytemuck::bytes_of(&TemporalParams {
                blend: self.settings.temporal_blend,
                valid: u32::from(self.history_valid),
                low_size: low,
            }),
        );
        let lights = ctx.buffer(self.io.lights);
        let global_rows = ctx.buffer(self.io.global_rows);
        let volume_rows = ctx.buffer(self.io.volume_rows);
        let wind = ctx.buffer(self.io.wind);
        let sky_frame = ctx.buffer(self.io.sky_frame);

        // What dims the sun: bindings 3 to 5 the terrain, 25 and 26 the media.
        let sun_occlusion = self.terrain.then(|| {
            (
                ctx.view(self.io.sun_occlusion_maps),
                ctx.buffer(self.io.sun_occlusion_frame),
                ctx.buffer(self.io.sun_occlusion_pages),
            )
        });
        let sun_media = self.settings.sun_shading.then(|| {
            (
                ctx.view(self.io.sun_transmittance_map),
                ctx.buffer(self.io.sun_transmittance_frame),
            )
        });
        // What the rays read: the traced scene's own group.
        let occluders = match &self.reach {
            LightReach::Maps => None,
            LightReach::Rays { occluders } => Some(occluders.bind_group(ctx, &self.io.occluders)),
        };
        let mut reach_buffers = Vec::new();
        let mut reach_views = Vec::new();
        if let Some((maps, frame, pages)) = &sun_occlusion {
            reach_buffers.extend([(3, frame), (5, pages)]);
            reach_views.push((4, maps));
        }
        if let Some((map, frame)) = &sun_media {
            reach_buffers.push((25, frame));
            reach_views.push((26, map));
        }
        // The sun's matrices and the two atlases, where the march reads them.
        let matrices = ctx.buffer(self.io.shadow_matrices);
        let atlas = ctx.try_view(self.io.shadow_atlas);
        let static_atlas = ctx.try_view(self.io.static_shadow_atlas);
        if self.reads_maps() {
            reach_buffers.push((18, &matrices));
            reach_views.extend([
                (19, atlas.as_ref().unwrap_or(&self.fallback_shadow)),
                (20, static_atlas.as_ref().unwrap_or(&self.fallback_shadow)),
            ]);
        }
        let coarse = self.coarse.then(|| {
            (
                ctx.buffer(self.io.coarse_frame),
                ctx.buffer(self.io.coarse_map),
            )
        });
        if let Some((frame, map)) = &coarse {
            reach_buffers.extend([(23, frame), (24, map)]);
        }
        let mut buffers = vec![
            (0, ctx.camera),
            (1, &self.globals),
            (2, &lights),
            (8, &global_rows),
            (9, &volume_rows),
            (10, &self.resolved),
            (16, &stats_buffer),
            (17, &wind),
            (22, &sky_frame),
        ];
        buffers.extend(reach_buffers);
        let t = self.targets.as_ref().unwrap();
        let mut views = vec![
            (7, &depth),
            (11, &self.noise),
            (13, &t.scatter.view),
            (14, &t.info.view),
        ];
        views.extend(reach_views);
        let march_key: MarchKey = (
            buffers.iter().map(|(_, b)| (*b).clone()).collect(),
            views.iter().map(|(_, v)| (*v).clone()).collect(),
        );
        if self.march_bg.as_ref().map(|(k, _)| k) != Some(&march_key) {
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::Sampler(&self.repeat_sampler),
            }];
            if self.reads_maps() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 21,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                });
            }
            entries.extend(buffers.iter().map(|(binding, b)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: b.as_entire_binding(),
            }));
            entries.extend(views.iter().map(|(binding, v)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: wgpu::BindingResource::TextureView(v),
            }));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Ray Fog March BG"),
                layout: &self.march_layout,
                entries: &entries,
            });
            self.march_bg = Some((march_key, bg));
            self.temporal_bg = [None, None];
        }
        if self.temporal_bg[write_idx].is_none() {
            let t = self.targets.as_ref().unwrap();
            self.temporal_bg[write_idx] =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Ray Fog Temporal BG"),
                    layout: &self.temporal_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ctx.camera.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.temporal_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&t.scatter.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&t.history[read_idx].view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(
                                &t.history[write_idx].view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&t.info.view),
                        },
                    ],
                }));
        }
        if !self.noise_ready {
            self.noise_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Ray Fog Noise BG"),
                layout: &self.noise_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.noise),
                }],
            }));
        }

        let mut cmds = ctx.graphics_cmds();
        if !self.noise_ready {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Ray Fog Noise"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.noise_pipeline);
            pass.set_bind_group(0, self.noise_bg.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(NOISE_TILE / 4, NOISE_TILE / 4, NOISE_TILE / 4);
            drop(pass);
            self.noise_ready = true;
        }
        let march_bg = &self.march_bg.as_ref().unwrap().1;
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Ray Fog Resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, march_bg, &[]);
            if let Some(occluders) = &occluders {
                pass.set_bind_group(OCCLUDERS_GROUP, occluders, &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Ray Fog March"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.march_pipeline);
            pass.set_bind_group(0, march_bg, &[]);
            if let Some(occluders) = &occluders {
                pass.set_bind_group(OCCLUDERS_GROUP, occluders, &[]);
            }
            pass.dispatch_workgroups(low[0].div_ceil(8), low[1].div_ceil(8), 1);
        }
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Ray Fog Temporal"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.temporal_pipeline);
            pass.set_bind_group(0, self.temporal_bg[write_idx].as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(low[0].div_ceil(8), low[1].div_ceil(8), 1);
        }
        drop(cmds);
        self.write_idx = write_idx;
        {
            let t = self.targets.as_ref().expect("targets");
            let mut captured = self.probe.0.lock().unwrap();
            captured.resolved = Some(self.resolved.clone());
            captured.scatter = Some((t.history[write_idx].texture.clone(), t.low));
        }
        // A debug view's picture is no history.
        self.history_valid = debug_view_of(self.debug_mode) == 0;
        Ok(())
    }
}
