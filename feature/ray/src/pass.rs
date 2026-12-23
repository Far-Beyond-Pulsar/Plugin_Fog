//! The ray fog pass: resolve, march, temporal and composite in one graph node.
//!
//! One node owns the reduced-resolution targets and their history, so nothing
//! pooled has to survive a frame. Per frame, on the graphics stream:
//!
//! 1. `cs_resolve` (one group): the view's global row, the suns, each volume's lights.
//! 2. `cs_march` (the grid, 8x8 groups): scatter, info and surface depth.
//! 3. `cs_temporal`: the march blended with last frame's, reprojected at the
//!    in-scatter weighted mean distance, variance clipped.
//! 4. A full-screen pass: bilateral upsample and `color + S` into `ray_fogged_hdr`.
//!
//! While nothing can hold fog (no live row, this frame or last), the pass draws
//! nothing and publishes its input as its output, so ray fog "on" with no
//! component is the identity and costs two liveness reads.

use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{
    DebugViewDescriptor, PassContext, PrepareContext, RenderPass, ResourceKey,
    Result as HelioResult,
};
use helio_frame_api::gbuffer;
use helio_frame_api::lighting::sky::{SKY_FRAME, SKY_FRAME_BYTES, SKY_SNIPPET};
use pulsar_scenedb::gpu::BufferKey;

use crate::{RayFogSettings, RAY_FOGGED_HDR, RAY_FOG_GLOBAL, RAY_FOG_VOLUMES, RAY_FOG_WIND};

/// The first of the ray fog debug views' modes.
pub const DEBUG_VIEW_FIRST: u32 = 400;

/// The debug views: the scatter alone, the shadow provider, the taps used, the knee, the volumes.
pub const DEBUG_VIEWS: [DebugViewDescriptor; 5] = [
    DebugViewDescriptor {
        name: "Ray Fog: Scatter",
        debug_mode: DEBUG_VIEW_FIRST,
        description: "The scattered light alone, on black",
    },
    DebugViewDescriptor {
        name: "Ray Fog: Shadow Provider",
        debug_mode: DEBUG_VIEW_FIRST + 1,
        description: "Green where the sun's shadow maps light the fog, red where none exist",
    },
    DebugViewDescriptor {
        name: "Ray Fog: Taps Used",
        debug_mode: DEBUG_VIEW_FIRST + 2,
        description: "Visibility taps a pixel spent over its budget, green to red",
    },
    DebugViewDescriptor {
        name: "Ray Fog: Cap Hits",
        debug_mode: DEBUG_VIEW_FIRST + 3,
        description: "How far the scattered light is into the soft knee (red at 1 and over)",
    },
    DebugViewDescriptor {
        name: "Ray Fog: Volumes",
        debug_mode: DEBUG_VIEW_FIRST + 4,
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
        (false, true) => Some(format!("WARNING: the level has too many ray fog volumes. {full}")),
        (true, _) => Some(format!(
            "WARNING: more than {max} ray fog volumes are in view. The {max} nearest the camera \
             are drawn and {dropped} others are left out.{}",
            if rows_full { format!(" {full}") } else { String::new() }
        )),
    }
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
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const NOISE_TILE: u32 = 64;

/// The shader's `RayFogGlobals` (128 bytes).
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
    _pad: [u32; 3],
}

/// The temporal shader's `TemporalParams` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TemporalParams {
    blend: f32,
    valid: u32,
    low_size: [u32; 2],
}

/// The composite shader's `CompositeParams` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CompositeParams {
    low_size: [u32; 2],
    debug_view: u32,
    gain: f32,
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
    depth: Tex,
    history: [Tex; 2],
}

/// The buffers and views the march's group was made over, in binding order.
type MarchKey = (Vec<wgpu::Buffer>, Vec<wgpu::TextureView>);

type CompositeBound = (
    wgpu::TextureView,
    wgpu::Buffer,
    wgpu::TextureView,
    wgpu::BindGroup,
);

/// The bind group of what the march's rays meet.
const OCCLUDERS_GROUP: u32 = 1;

/// The shadow maps' lookup, and what stands for it where none is read.
const MAPS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use ray_fog_map_reach", "../shaders/ray_fog_maps.wgsl");
const NO_MAPS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::shader::ShaderSnippet::new(
    "//!use ray_fog_map_reach",
    "fn map_reach(light: GpuLight, p: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0); }\n",
);
/// `light_reach` from the shadow maps alone, and by rays.
const MAPPED_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use ray_fog_light_reach",
    "../shaders/ray_fog_mapped.wgsl"
);
const RAYS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use ray_fog_light_reach", "../shaders/ray_fog_rays.wgsl");

/// The march with its light traced ([`RayFogPass::march_rt_snippets`]): the one
/// march shader, declaring what the rays meet, on a device whose material
/// textures are bound as `binding`.
pub(crate) fn march_rt_source(binding: helio_mats::MaterialBindingConfig) -> String {
    format!(
        "enable wgpu_ray_query;\n{}//!use light_rays\n//!use sun_occlusion\n{}\n{}",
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
    /// By rays against its meshes, and the terrain's sun occlusion (its
    /// stand-ins, for a frame without one).
    Rays {
        occluders: Box<helio_mesh_api::RayOccluders>,
        no_sun_occlusion: (wgpu::TextureView, wgpu::Buffer, wgpu::Buffer),
    },
}

impl LightReach {
    /// Whether the march samples the shadow maps: always without rays, and
    /// with them when [`RayFogSettings::sun_maps`] asks.
    fn reads_maps(&self, settings: &RayFogSettings) -> bool {
        matches!(self, Self::Maps) || settings.sun_maps
    }
}

pub struct RayFogPass {
    settings: RayFogSettings,
    reach: LightReach,
    /// The maps' readers' say in how far the sun's cascades reach.
    media_reach: Option<helio_light_api::MediaReach>,
    input: &'static str,
    alias: Option<&'static str>,
    format: wgpu::TextureFormat,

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
    composite_pipeline: wgpu::RenderPipeline,
    composite_layout: wgpu::BindGroupLayout,

    shadow_sampler: wgpu::Sampler,
    repeat_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,

    globals: wgpu::Buffer,
    resolved: wgpu::Buffer,
    temporal_params: wgpu::Buffer,
    composite_params: wgpu::Buffer,
    fallback_lights: wgpu::Buffer,
    fallback_matrices: wgpu::Buffer,
    fallback_global: wgpu::Buffer,
    fallback_volumes: wgpu::Buffer,
    fallback_wind: wgpu::Buffer,
    /// No atmosphere: a zeroed sky frame, through which the suns arrive whole.
    fallback_sky: wgpu::Buffer,
    no_stats: wgpu::Buffer,
    fallback_shadow: wgpu::TextureView,
    fallback_shadow_cleared: bool,

    targets: Option<Targets>,
    march_bg: Option<(MarchKey, wgpu::BindGroup)>,
    temporal_bg: [Option<wgpu::BindGroup>; 2],
    composite_bg: [Option<CompositeBound>; 2],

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
    pub fn march_snippets() -> [helio_core::shader::ShaderSnippet; 8] {
        [
            helio_light_api::LIGHT_LIST_SNIPPET,
            SKY_SNIPPET,
            MAPPED_SNIPPET,
            MAPS_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            helio_foliage_api::WIND_SNIPPET,
        ]
    }

    /// The snippets the march's shader reads on the ray-query path; with
    /// `sun_maps` ([`RayFogSettings::sun_maps`]), the shadow maps' lookup too.
    pub fn march_rt_snippets(sun_maps: bool) -> Vec<helio_core::shader::ShaderSnippet> {
        let mut snippets = helio_mesh_api::RAY_OCCLUDER_SNIPPETS.to_vec();
        snippets.extend([
            helio_frame_api::rays::stream::SNIPPET,
            helio_light_api::LIGHT_LIST_SNIPPET,
            SKY_SNIPPET,
            helio_light_api::LIGHT_RAY_SNIPPET,
            helio_light_api::SUN_OCCLUSION_SNIPPET,
            helio_foliage_api::WIND_SNIPPET,
            RAYS_SNIPPET,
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
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        settings: RayFogSettings,
    ) -> Self {
        Self::build(device, format, settings, LightReach::Maps)
    }

    /// Its light is cut by rays against the frame's meshes and the terrain's
    /// sun occlusion; the sun's shadow maps are read only when
    /// [`RayFogSettings::sun_maps`] asks. The device has ray queries.
    pub fn traced(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        settings: RayFogSettings,
    ) -> Self {
        let reach = LightReach::Rays {
            occluders: Box::new(helio_mesh_api::RayOccluders::new(
                device,
                queue,
                wgpu::ShaderStages::COMPUTE,
                helio_mesh_api::OccluderAlpha::OwnTable,
            )),
            no_sun_occlusion: helio_light_api::sun_occlusion_stand_in(device),
        };
        Self::build(device, format, settings, reach)
    }

    fn build(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        settings: RayFogSettings,
        reach: LightReach,
    ) -> Self {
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
                &Self::march_snippets(),
            ),
            LightReach::Rays { .. } => helio_core::shader::module_with(
                device,
                "Ray Fog March",
                &march_rt_source(helio_mats::MaterialBindingConfig::for_device(device)),
                &Self::march_rt_snippets(settings.sun_maps),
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
            storage_texture_entry(15, DEPTH_FORMAT, d2),
            buffer_entry(16, compute, rw),
            buffer_entry(17, compute, ro),
            buffer_entry(22, compute, uniform),
        ];
        if let LightReach::Rays { .. } = &reach {
            march_entries.extend([
                buffer_entry(3, compute, uniform),
                texture_entry(4, compute, float(false), d2),
                buffer_entry(5, compute, ro),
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
        });
        let noise = noise_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });

        let composite_shader = helio_core::shader::module_with(
            device,
            "Ray Fog Composite",
            helio_core::include_wgsl!("../shaders/ray_fog_composite.wgsl"),
            &[],
        );
        let frag = wgpu::ShaderStages::FRAGMENT;
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Ray Fog Composite BGL"),
            entries: &[
                buffer_entry(0, frag, ro),
                buffer_entry(1, frag, uniform),
                texture_entry(2, frag, float(false), d2),
                texture_entry(3, frag, depth, d2),
                texture_entry(4, frag, float(false), d2),
                texture_entry(5, frag, float(false), d2),
                texture_entry(6, frag, float(false), d2),
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Ray Fog Composite PL"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
        let composite_pipeline = helio_core::shader::create_render_pipeline(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Ray Fog Composite"),
                layout: Some(&composite_pl),
                vertex: wgpu::VertexState {
                    module: &composite_shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &composite_shader,
                    entry_point: Some("fs_composite"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );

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
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });

        Self {
            settings,
            reach,
            media_reach: None,
            input: helio_frame_api::color::SCENE_COLOR,
            alias: None,
            format,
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
            composite_pipeline,
            composite_layout,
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
            composite_params: buffer(device, "Ray Fog Composite Params", 16, uniform_usage),
            fallback_lights: buffer(
                device,
                "Ray Fog No Lights",
                helio_light_api::GPU_LIGHT_BYTES as u64,
                storage,
            ),
            fallback_matrices: buffer(device, "Ray Fog No Shadow Matrices", 96, storage),
            fallback_global: buffer(device, "Ray Fog No Global Row", 64, storage),
            fallback_volumes: buffer(device, "Ray Fog No Volume Row", 160, storage),
            fallback_wind: buffer(device, "Ray Fog No Wind", 48, storage),
            fallback_sky: buffer(
                device,
                "Ray Fog No Sky",
                SKY_FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM,
            ),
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
            composite_bg: [None, None],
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

    /// The colour image ray fog is added to, and what it aliases (the colour chain's).
    pub fn with_color_input(mut self, input: &'static str, alias: Option<&'static str>) -> Self {
        self.input = input;
        self.alias = alias;
        self
    }

    /// The march's last result (rgb scatter, the mean distance in alpha) read back, for
    /// tests and tools. Blocks: never for a frame.
    pub fn capture_scatter(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<([u32; 2], Vec<[f32; 4]>)> {
        let targets = self.targets.as_ref()?;
        let [w, h] = targets.low;
        let row = (w * 8).next_multiple_of(256);
        let readback = buffer(
            device,
            "Ray Fog Readback",
            u64::from(row * h),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            targets.history[self.write_idx].texture.as_image_copy(),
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
        let readback = buffer(
            device,
            "Ray Fog Resolved Readback",
            RESOLVED_BYTES,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &readback, 0, RESOLVED_BYTES);
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = readback.slice(..).get_mapped_range().ok()?;
        let words: &[u32] = bytemuck::cast_slice(&data[..28]);
        Some(std::array::from_fn(|i| words[i]))
    }

    /// Whether the pass is passing its input through (nothing can hold fog).
    pub fn is_quiet(&self) -> bool {
        self.quiet
    }

    fn pass_through<'a>(
        &self,
        resources: &helio_core::ResourceRegistry<'a>,
    ) -> Option<&'a wgpu::TextureView> {
        if !self.quiet {
            return None;
        }
        let input = resources.get::<&wgpu::TextureView>(ResourceKey::new(self.input))?;
        let target = resources.get::<&wgpu::TextureView>(ResourceKey::new(RAY_FOGGED_HDR))?;
        let (i, t) = (input.texture(), target.texture());
        let compatible = i.format() == t.format()
            && i.size() == t.size()
            && i.sample_count() == t.sample_count()
            && i.usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT);
        compatible.then_some(input)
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
            depth: Tex::new(device, "Ray Fog Surface Depth", low, DEPTH_FORMAT),
            history: [
                Tex::new(device, "Ray Fog History 0", low, SCATTER_FORMAT),
                Tex::new(device, "Ray Fog History 1", low, SCATTER_FORMAT),
            ],
        });
        self.march_bg = None;
        self.temporal_bg = [None, None];
        self.composite_bg = [None, None];
        self.history_valid = false;
    }
}

impl RenderPass for RayFogPass {
    fn name(&self) -> &'static str {
        "RayFog"
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        &[
            helio_light_api::LIGHT_LIST,
            RAY_FOG_GLOBAL,
            RAY_FOG_VOLUMES,
            RAY_FOG_WIND,
        ]
    }

    fn reads(&self) -> &'static [&'static str] {
        let mut reads = vec![self.input, gbuffer::DEPTH];
        reads.extend(self.alias);
        helio_frame_api::static_names(&reads)
    }

    fn writes(&self) -> &'static [&'static str] {
        &[RAY_FOGGED_HDR]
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

    fn declare_frame_demands(
        &mut self,
        _ctx: &PrepareContext,
        demands: &mut helio_core::FrameDemands,
    ) {
        let maps = !self.quiet && self.reads_maps();
        if let Some(reader) = &self.media_reach {
            reader.set(if maps {
                self.settings.max_distance
            } else {
                0.0
            });
        }
        if maps {
            demands.demand(helio_light_api::SUN_SHADOW_MAPS);
        }
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(self.input);
        if let Some(alias) = self.alias {
            builder.read(alias);
        }
        builder.read_optional(SKY_FRAME);
        if let LightReach::Rays { .. } = &self.reach {
            helio_mesh_api::RayOccluders::declare(builder);
            builder.read_optional(helio_light_api::SUN_OCCLUSION_MAPS);
            builder.read_optional(helio_light_api::SUN_OCCLUSION_PAGES);
            builder.read_optional(helio_light_api::SUN_OCCLUSION_FRAME);
        }
        if self.reads_maps() {
            builder.read_optional(helio_light_api::SHADOW_ATLAS);
            builder.read_optional(helio_light_api::STATIC_SHADOW_ATLAS);
            builder.read_optional(helio_light_api::SHADOW_MATRICES);
        }
        builder.write_color_raw(RAY_FOGGED_HDR, self.format, ResourceSize::MatchSurface);
        // While quiet, the input's view is published as the output.
        builder.publish_alias(self.input, RAY_FOGGED_HDR);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let mut live = false;
        for (liveness, key) in [
            (&mut self.global_rows, RAY_FOG_GLOBAL),
            (&mut self.volume_rows, RAY_FOG_VOLUMES),
        ] {
            let rows = ctx.scene_buffers.get(BufferKey::of(key));
            liveness.update(ctx.device, ctx.queue, rows);
            live |= rows.is_some_and(|handle| liveness.maybe_live(handle));
        }
        self.quiet = !live && !self.live_last_frame && debug_view_of(self.debug_mode) == 0;
        if self.quiet {
            self.volumes_dropped = 0;
            self.volume_rows_full = false;
            self.nonfinite_pixels = 0;
        }
        self.live_last_frame = live;
        self.time += ctx.delta_time.max(0.0);
        Ok(())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        // The pass records its own passes on the graphics stream.
        None
    }

    fn diagnostics(&self) -> Option<String> {
        let lines: Vec<String> = [
            volume_warning(self.volumes_dropped, self.volume_rows_full),
            nonfinite_warning(self.nonfinite_pixels),
        ]
        .into_iter()
        .flatten()
        .collect();
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if let Some(input) = self.pass_through(frame) {
            frame.route_named_texture(RAY_FOGGED_HDR, input, "RayFog");
        }
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::RenderSize) {
        self.march_bg = None;
        self.temporal_bg = [None, None];
        self.composite_bg = [None, None];
        self.history_valid = false;
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if self.pass_through(ctx.registry).is_some() {
            return Ok(());
        }
        let device = ctx.device;
        let size = ctx.depth.texture().size();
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
        let (stats_buffer, slots, rays_cut_slot, volume_slots, nonfinite_slot) = match ctx.stats() {
            Some(stats) => {
                stats.add_named(STAT_GRID, u64::from(low[0]) * u64::from(low[1]));
                if maps_read {
                    stats.add_named(STAT_PROVIDER_MAPS, 1);
                }
                if matches!(self.reach, LightReach::Rays { .. }) {
                    stats.add_named(STAT_PROVIDER_RAYS, 1);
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
            _pad: [0; 3],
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
        ctx.queue.write_buffer(
            &self.composite_params,
            0,
            bytemuck::bytes_of(&CompositeParams {
                low_size: low,
                debug_view: debug_view_of(self.debug_mode),
                gain: 8.0,
            }),
        );

        let registry = ctx.registry;
        let scene = |name: &'static str, fallback: &wgpu::Buffer| -> wgpu::Buffer {
            ctx.scene_buffers
                .get(BufferKey::of(name))
                .map(|handle| handle.buffer.clone())
                .unwrap_or_else(|| fallback.clone())
        };
        let lights = scene(helio_light_api::LIGHT_LIST, &self.fallback_lights);
        let global_rows = scene(RAY_FOG_GLOBAL, &self.fallback_global);
        let volume_rows = scene(RAY_FOG_VOLUMES, &self.fallback_volumes);
        let wind = scene(RAY_FOG_WIND, &self.fallback_wind);
        let sky_frame = registry
            .get::<&wgpu::Buffer>(ResourceKey::new(SKY_FRAME))
            .unwrap_or(&self.fallback_sky);

        // What the rays read: bindings 3 to 5 and the traced scene's own group.
        let mut reach_buffers = Vec::new();
        let mut reach_views = Vec::new();
        let occluders = match &self.reach {
            LightReach::Maps => None,
            LightReach::Rays {
                occluders,
                no_sun_occlusion,
            } => {
                let (maps, frame, pages) = match (
                    registry.texture_binding(helio_light_api::SUN_OCCLUSION_MAPS),
                    registry.buffer_binding(helio_light_api::SUN_OCCLUSION_FRAME),
                    registry.buffer_binding(helio_light_api::SUN_OCCLUSION_PAGES),
                ) {
                    (Some(maps), Some(frame), Some(pages)) => (maps, frame, pages),
                    _ => {
                        let (maps, pages, frame) = no_sun_occlusion;
                        (maps, frame, pages)
                    }
                };
                reach_buffers.extend([(3, frame), (5, pages)]);
                reach_views.push((4, maps));
                Some(occluders.bind_group(ctx))
            }
        };
        // The sun's matrices and the two atlases, where the march reads them.
        if self.reads_maps() {
            let view = |name| {
                registry
                    .get(ResourceKey::new(name))
                    .unwrap_or(&self.fallback_shadow)
            };
            let matrices = registry
                .get::<helio_light_api::ShadowMatricesFrameData<'_>>(
                    helio_light_api::shadow_matrices(),
                )
                .map(|s| s.shadow_matrices)
                .unwrap_or(&self.fallback_matrices);
            reach_buffers.push((18, matrices));
            reach_views.extend([
                (19, view(helio_light_api::SHADOW_ATLAS)),
                (20, view(helio_light_api::STATIC_SHADOW_ATLAS)),
            ]);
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
            (22, sky_frame),
        ];
        buffers.extend(reach_buffers);
        let t = self.targets.as_ref().unwrap();
        let mut views = vec![
            (7, ctx.depth),
            (11, &self.noise),
            (13, &t.scatter.view),
            (14, &t.info.view),
            (15, &t.depth.view),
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
                    ],
                }));
        }
        let input: &wgpu::TextureView = registry
            .read(ResourceKey::new(self.input), "RayFog")
            .ok_or_else(|| {
                helio_core::Error::InvalidPassConfig(format!(
                    "RayFogPass requires published {} input",
                    self.input
                ))
            })?;
        let target: &wgpu::TextureView = registry
            .get(ResourceKey::new(RAY_FOGGED_HDR))
            .ok_or_else(|| {
                helio_core::Error::InvalidPassConfig("RayFogPass has no output".into())
            })?;
        let stale = match &self.composite_bg[write_idx] {
            Some((i, c, d, _)) => i != input || c != ctx.camera || d != ctx.depth,
            None => true,
        };
        if stale {
            let t = self.targets.as_ref().unwrap();
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Ray Fog Composite BG"),
                layout: &self.composite_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.composite_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(input),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(ctx.depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&t.history[write_idx].view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&t.info.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&t.depth.view),
                    },
                ],
            });
            self.composite_bg[write_idx] =
                Some((input.clone(), ctx.camera.clone(), ctx.depth.clone(), bg));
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
        {
            let mut pass = cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Ray Fog Composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    // Every pixel is written by the full-screen triangle.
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
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.composite_bg[write_idx].as_ref().unwrap().3, &[]);
            pass.draw(0..3, 0..1);
        }
        drop(cmds);
        self.write_idx = write_idx;
        self.history_valid = true;
        Ok(())
    }
}
