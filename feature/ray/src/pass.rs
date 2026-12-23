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
use pulsar_scenedb::gpu::BufferKey;

use crate::cut_outs::CutOuts;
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
/// Ray-tier rays stopped at their candidate bounds.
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

/// The shader's `Resolved`, in bytes: eight words, the light counts and lists, the volumes.
pub(crate) const RESOLVED_BYTES: u64 = (8 + 64 + 512 + 64) * 4;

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
    depth: Tex,
    history: [Tex; 2],
}

type MarchKey = (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
);

type CompositeBound = (
    wgpu::TextureView,
    wgpu::Buffer,
    wgpu::TextureView,
    wgpu::BindGroup,
);

type MarchRtKey = (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::TextureView,
    wgpu::Buffer,
    Option<wgpu::Tlas>,
    wgpu::TextureView,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    Option<ShadowMaps>,
);

/// The sun's matrices and the dynamic and static atlases.
type ShadowMaps = (wgpu::Buffer, wgpu::TextureView, wgpu::TextureView);

/// The ray query against the traced scene, appended to the ray tier's march.
pub(crate) const RAYS_SHADER: &str = include_str!("../shaders/ray_fog_rays.wgsl");

/// `body` (which holds [`RAYS_SHADER`]) with the cut-outs' alpha evaluator
/// (`helio_mats::vg_alpha`, group 2) in front, for `binding`'s device.
pub(crate) fn with_cut_out_alpha(body: &str, binding: helio_mats::MaterialBindingConfig) -> String {
    use helio_mats::vg_alpha;
    format!(
        "{}enable wgpu_ray_query;\n{}\n{}\n{body}",
        vg_alpha::module_header(binding),
        vg_alpha::bindings_wgsl(binding, 2, 0),
        vg_alpha::WGSL,
    )
}

/// Derives the ray-tier march shader from the single shared `ray_fog_march.wgsl`
/// source so resolve, phase, wisp, equiangular, and soft-cap math have one owner.
/// `tlas` is the ray query variant's material binding; `None` builds the
/// variant for a frame without an acceleration structure. With `sun_maps`
/// ([`RayFogSettings::sun_maps`]) a sun sample the rays leave lit is also
/// compared against the sun's shadow maps, which hold casters no acceleration
/// structure does.
pub(crate) fn march_rt_source(
    tlas: Option<helio_mats::MaterialBindingConfig>,
    sun_maps: bool,
) -> String {
    let base = include_str!("../shaders/ray_fog_march.wgsl").replace("\r\n", "\n");
    let old_uses = "//!use shadow_atlas\n//!use shadow_lookup\n//!use shadow_visibility";
    assert!(base.contains(old_uses), "ray_fog_march.wgsl uses changed");
    let uses = if sun_maps {
        format!("{old_uses}\n//!use sun_occlusion")
    } else {
        "//!use sun_occlusion".to_string()
    };
    let s = base.replacen(old_uses, &uses, 1);
    let with_tlas = tlas.is_some();

    let old_bindings = [
        "@group(0) @binding(3) var<storage, read> shadow_matrices: array<LightMatrix>;",
        "@group(0) @binding(4) var shadow_atlas: texture_depth_2d_array;",
        "@group(0) @binding(5) var static_shadow_atlas: texture_depth_2d_array;",
        "@group(0) @binding(6) var shadow_samp: sampler_comparison;",
    ]
    .join("\n");
    assert!(
        s.contains(&old_bindings),
        "ray_fog_march.wgsl bindings changed"
    );
    let mut new_bindings = vec![
        "@group(0) @binding(3) var<uniform> sun_occlusion_frame: SunOcclusionFrame;",
        "@group(0) @binding(4) var sun_occlusion_maps: texture_2d<f32>;",
        "@group(0) @binding(5) var<storage, read> sun_occlusion_pages: array<u32>;",
    ];
    if with_tlas {
        new_bindings.push("@group(0) @binding(6) var acc_struct: acceleration_structure;");
    }
    if sun_maps {
        new_bindings.extend([
            "@group(0) @binding(18) var<storage, read> shadow_matrices: array<LightMatrix>;",
            "@group(0) @binding(19) var shadow_atlas: texture_depth_2d_array;",
            "@group(0) @binding(20) var static_shadow_atlas: texture_depth_2d_array;",
            "@group(0) @binding(21) var shadow_samp: sampler_comparison;",
        ]);
    }
    let s = s.replacen(&old_bindings, &new_bindings.join("\n"), 1);

    let old_fn = [
        "    if textureDimensions(shadow_atlas).x <= 1u { return 1.0; }",
        "    let eye = cameras[0].position_near.xyz;",
        "    let face = shadow_map_face(light, p, eye);",
        "    if face >= arrayLength(&shadow_matrices) { return 1.0; }",
        "    let q = shadow_map_query_point(light, face, p, 1.5, 0.02);",
        "    let proj = shadow_project(shadow_matrices[face].mat, q);",
        "    if !proj.valid { return 1.0; }",
        "    return shadow_map_lit(shadow_atlas, static_shadow_atlas, shadow_samp, proj.uv, face, proj.depth);",
    ]
    .join("\n");
    assert!(
        s.contains(&old_fn),
        "ray_fog_march.wgsl light_visibility changed"
    );
    let tlas_block = if with_tlas {
        [
            "    var dir = vec3<f32>(0.0, 1.0, 0.0);",
            "    var t_max = 10000.0;",
            "    if light_is_sun(light) {",
            "        dir = normalize(-light.direction_outer.xyz);",
            "    } else {",
            "        let to_light = light.position_range.xyz - p;",
            "        let dist = length(to_light);",
            "        if dist <= MIN_LIGHT_DISTANCE { return 1.0; }",
            "        dir = to_light / dist;",
            "        t_max = max(dist - MIN_LIGHT_DISTANCE, 0.0);",
            "    }",
            "    if ray_fog_blocked(p, dir, t_max) {",
            "        return 0.0;",
            "    }",
            "",
        ]
        .join("\n")
    } else {
        String::new()
    };
    let sun_occ_block = if sun_maps {
        [
            "    if !light_is_sun(light) { return 1.0; }",
            "    var lit = 1.0;",
            "    if sun_occlusion_frame.info.x > 0.0 {",
            "        let cam_rel = p - cameras[0].position_near.xyz;",
            "        let footprint = max(length(cam_rel) * 0.02, 0.25);",
            "        lit = sun_occlusion_point(cam_rel, footprint);",
            "    }",
            "    if lit <= 0.0 { return 0.0; }",
            "    return lit * sun_map_visibility(light, p);",
        ]
        .join("\n")
    } else {
        [
            "    if light_is_sun(light) && sun_occlusion_frame.info.x > 0.0 {",
            "        let cam_rel = p - cameras[0].position_near.xyz;",
            "        let footprint = max(length(cam_rel) * 0.02, 0.25);",
            "        return sun_occlusion_point(cam_rel, footprint);",
            "    }",
            "    return 1.0;",
        ]
        .join("\n")
    };
    let new_fn = format!("{tlas_block}{sun_occ_block}");
    let mut s = s.replacen(&old_fn, &new_fn, 1);
    // The atlas path's own lookup, under another name.
    if sun_maps {
        s.push_str(&format!(
            "\nfn sun_map_visibility(light: GpuLight, p: vec3<f32>) -> f32 {{\n{old_fn}\n}}\n"
        ));
    }

    let old_provider = "select(0.0, 1.0, textureDimensions(shadow_atlas).x > 1u),";
    assert!(
        s.contains(old_provider),
        "ray_fog_march.wgsl provider flag changed"
    );
    let new_provider = if with_tlas || sun_maps {
        "1.0,"
    } else {
        "select(0.0, 1.0, sun_occlusion_frame.info.x > 0.0),"
    };
    let s = s.replacen(old_provider, new_provider, 1);

    let Some(binding) = tlas else {
        return s;
    };
    // The cut-outs' texture reads note their mips by turns, one pixel in
    // `TEXTURE_DEMAND_TURNS` a frame.
    let jitter = "    let jitter = pixel_noise(px);";
    assert!(s.contains(jitter), "ray_fog_march.wgsl march_pixel changed");
    let turn =
        format!("{jitter}\n    texture_demand_take_turn(px.y * g.low_size.x + px.x, g.frame);");
    let s = s.replacen(jitter, &turn, 1);
    with_cut_out_alpha(&format!("{s}\n{RAYS_SHADER}"), binding)
}

pub struct RayFogPass {
    settings: RayFogSettings,
    use_rt: bool,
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
    resolve_no_tlas_pipeline: Option<wgpu::ComputePipeline>,
    march_no_tlas_pipeline: Option<wgpu::ComputePipeline>,
    march_no_tlas_layout: Option<wgpu::BindGroupLayout>,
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
    no_stats: wgpu::Buffer,
    fallback_shadow: wgpu::TextureView,
    fallback_shadow_cleared: bool,
    fallback_sun_occlusion: Option<(wgpu::TextureView, wgpu::Buffer, wgpu::Buffer)>,

    targets: Option<Targets>,
    /// Groups 1 and 2 of the ray query march (the ray tier only).
    cut_outs: Option<CutOuts>,
    march_bg: Option<(MarchKey, wgpu::BindGroup)>,
    march_rt_bg: Option<(MarchRtKey, wgpu::BindGroup)>,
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
    pub fn march_snippets() -> [helio_core::shader::ShaderSnippet; 5] {
        [
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            helio_foliage_api::WIND_SNIPPET,
        ]
    }

    /// The snippets the march's shader reads on the ray-query path; with
    /// `sun_maps`, the shadow lookup's too.
    pub fn march_rt_snippets(sun_maps: bool) -> Vec<helio_core::shader::ShaderSnippet> {
        let mut snippets = vec![
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_light_api::SUN_OCCLUSION_SNIPPET,
            helio_foliage_api::WIND_SNIPPET,
            helio_frame_api::rays::stream::SNIPPET,
            helio_mesh_api::RAY_ROWS_SNIPPET,
            helio_mesh_api::MESH_VERTEX_DECODE_SNIPPET,
            helio_mesh_api::RAY_SURFACE_SNIPPET,
            helio_mesh_api::RAY_CUT_OUT_SNIPPET,
        ];
        if sun_maps {
            snippets.extend([
                helio_light_api::SHADOW_ATLAS_SNIPPET,
                helio_light_api::SHADOW_LOOKUP_SNIPPET,
                helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            ]);
        }
        snippets
    }

    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        settings: RayFogSettings,
    ) -> Self {
        Self::new_with_mode(device, format, settings, false)
    }

    /// Builds the pass using hardware ray queries + `SUN_OCCLUSION_*` when
    /// `use_rt` is true (with no shadow-atlas demand on the ray tier unless
    /// [`RayFogSettings::sun_maps`] is on), or the shadow atlas path when
    /// `use_rt` is false.
    pub fn new_with_mode(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        settings: RayFogSettings,
        use_rt: bool,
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

        let (
            resolve_pipeline,
            march_pipeline,
            march_layout,
            resolve_no_tlas_pipeline,
            march_no_tlas_pipeline,
            march_no_tlas_layout,
            fallback_sun_occlusion,
            cut_outs,
        ) = if use_rt {
            let cut_outs = CutOuts::new(device);
            let sun_maps = settings.sun_maps;
            // The maps' bindings, after the ray tier's own.
            let map_entries = if sun_maps {
                vec![
                    buffer_entry(18, compute, ro),
                    texture_entry(19, compute, depth, wgpu::TextureViewDimension::D2Array),
                    texture_entry(20, compute, depth, wgpu::TextureViewDimension::D2Array),
                    sampler_entry(21, compute, wgpu::SamplerBindingType::Comparison),
                ]
            } else {
                Vec::new()
            };
            let rt_src = march_rt_source(Some(cut_outs.binding), sun_maps);
            let rt_shader = helio_core::shader::module_with(
                device,
                "Ray Fog March RT",
                &rt_src,
                &Self::march_rt_snippets(sun_maps),
            );
            let rt_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Ray Fog March RT BGL"),
                entries: &[
                    vec![
                        buffer_entry(0, compute, ro),
                        buffer_entry(1, compute, uniform),
                        buffer_entry(2, compute, ro),
                        buffer_entry(3, compute, uniform),
                        texture_entry(4, compute, float(false), d2),
                        buffer_entry(5, compute, ro),
                        wgpu::BindGroupLayoutEntry {
                            binding: 6,
                            visibility: compute,
                            ty: wgpu::BindingType::AccelerationStructure {
                                vertex_return: false,
                            },
                            count: None,
                        },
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
                    ],
                    map_entries.clone(),
                ]
                .concat(),
            });
            let rt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Ray Fog March RT PL"),
                bind_group_layouts: &[
                    Some(&rt_layout),
                    Some(&cut_outs.meshes_layout),
                    Some(&cut_outs.materials_layout),
                ],
                immediate_size: 0,
            });
            let no_tlas_src = march_rt_source(None, sun_maps);
            let no_tlas_shader = helio_core::shader::module_with(
                device,
                "Ray Fog March SunOcc",
                &no_tlas_src,
                &Self::march_rt_snippets(sun_maps),
            );
            let no_tlas_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("Ray Fog March SunOcc BGL"),
                    entries: &[
                        vec![
                            buffer_entry(0, compute, ro),
                            buffer_entry(1, compute, uniform),
                            buffer_entry(2, compute, ro),
                            buffer_entry(3, compute, uniform),
                            texture_entry(4, compute, float(false), d2),
                            buffer_entry(5, compute, ro),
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
                        ],
                        map_entries.clone(),
                    ]
                    .concat(),
                });
            let no_tlas_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Ray Fog March SunOcc PL"),
                bind_group_layouts: &[Some(&no_tlas_layout)],
                immediate_size: 0,
            });
            let fallback_sun_occlusion = (
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("Ray Fog No Sun Occlusion"),
                        size: wgpu::Extent3d {
                            width: 1,
                            height: 1,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: helio_light_api::SUN_OCCLUSION_FORMAT,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    })
                    .create_view(&Default::default()),
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Ray Fog No Sun Occlusion Frame"),
                    size: helio_light_api::SUN_OCCLUSION_FRAME_BYTES,
                    usage: wgpu::BufferUsages::UNIFORM,
                    mapped_at_creation: false,
                }),
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Ray Fog No Sun Occlusion Pages"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
            );
            (
                pipeline(&rt_shader, &rt_pl, "Ray Fog Resolve RT", "cs_resolve"),
                pipeline(&rt_shader, &rt_pl, "Ray Fog March RT", "cs_march"),
                rt_layout,
                Some(pipeline(
                    &no_tlas_shader,
                    &no_tlas_pl,
                    "Ray Fog Resolve SunOcc",
                    "cs_resolve",
                )),
                Some(pipeline(
                    &no_tlas_shader,
                    &no_tlas_pl,
                    "Ray Fog March SunOcc",
                    "cs_march",
                )),
                Some(no_tlas_layout),
                Some(fallback_sun_occlusion),
                Some(cut_outs),
            )
        } else {
            // The resolve and the march share one layout: one bind group, two entry points.
            let march_shader = helio_core::shader::module_with(
                device,
                "Ray Fog March",
                helio_core::include_wgsl!("../shaders/ray_fog_march.wgsl"),
                &Self::march_snippets(),
            );
            let march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Ray Fog March BGL"),
                entries: &[
                    buffer_entry(0, compute, ro),
                    buffer_entry(1, compute, uniform),
                    buffer_entry(2, compute, ro),
                    buffer_entry(3, compute, ro),
                    texture_entry(4, compute, depth, wgpu::TextureViewDimension::D2Array),
                    texture_entry(5, compute, depth, wgpu::TextureViewDimension::D2Array),
                    sampler_entry(6, compute, wgpu::SamplerBindingType::Comparison),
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
                ],
            });
            let march_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Ray Fog March PL"),
                bind_group_layouts: &[Some(&march_layout)],
                immediate_size: 0,
            });
            (
                pipeline(&march_shader, &march_pl, "Ray Fog Resolve", "cs_resolve"),
                pipeline(&march_shader, &march_pl, "Ray Fog March", "cs_march"),
                march_layout,
                None,
                None,
                None,
                None,
                None,
            )
        };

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
            texture_binding_view_dimension: None,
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
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });

        Self {
            settings,
            use_rt,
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
            resolve_no_tlas_pipeline,
            march_no_tlas_pipeline,
            march_no_tlas_layout,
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
            no_stats: buffer(
                device,
                "Ray Fog No Stats",
                u64::from(helio_core::stats::CAPACITY) * 4,
                storage,
            ),
            fallback_shadow,
            fallback_shadow_cleared: false,
            fallback_sun_occlusion,
            targets: None,
            cut_outs,
            march_bg: None,
            march_rt_bg: None,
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

    /// Whether the march samples the shadow maps: always without rays, and
    /// with them when [`RayFogSettings::sun_maps`] asks.
    fn reads_maps(&self) -> bool {
        !self.use_rt || self.settings.sun_maps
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
        self.march_rt_bg = None;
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
        const BASE: &[&str] = &[
            helio_light_api::LIGHT_LIST,
            RAY_FOG_GLOBAL,
            RAY_FOG_VOLUMES,
            RAY_FOG_WIND,
        ];
        const RAYS: &[&str] = &[
            helio_light_api::LIGHT_LIST,
            RAY_FOG_GLOBAL,
            RAY_FOG_VOLUMES,
            RAY_FOG_WIND,
            helio_mesh_api::MESH_VERTICES.name(),
            helio_mesh_api::MESH_INDICES.name(),
            helio_mats::MATERIALS.name(),
        ];
        if self.use_rt {
            RAYS
        } else {
            BASE
        }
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
        if self.use_rt {
            builder.read_optional(helio_light_api::SUN_OCCLUSION_MAPS);
            builder.read_optional(helio_light_api::SUN_OCCLUSION_PAGES);
            builder.read_optional(helio_light_api::SUN_OCCLUSION_FRAME);
            CutOuts::declare_resources(builder);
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
        self.march_rt_bg = None;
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
                if self.use_rt {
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

        // The sun's matrices and the two atlases, where the march reads them.
        let maps = if self.reads_maps() {
            let shadow_atlas = registry
                .get(ResourceKey::new(helio_light_api::SHADOW_ATLAS))
                .unwrap_or(&self.fallback_shadow);
            let static_atlas = registry
                .get(ResourceKey::new(helio_light_api::STATIC_SHADOW_ATLAS))
                .unwrap_or(&self.fallback_shadow);
            let matrices = registry
                .get::<helio_light_api::ShadowMatricesFrameData<'_>>(
                    helio_light_api::shadow_matrices(),
                )
                .map(|s| s.shadow_matrices)
                .unwrap_or(&self.fallback_matrices);
            Some((matrices.clone(), shadow_atlas.clone(), static_atlas.clone()))
        } else {
            None
        };

        let mut rt_has_tlas = false;
        if self.use_rt {
            let environment = registry.read::<helio_core::RenderEnvironment>(
                helio_core::resource_keys::render_environment(),
                "RayFog",
            );
            let tlas = environment.and_then(|value| value.tlas);
            rt_has_tlas = tlas.is_some();
            let fallback_so = self
                .fallback_sun_occlusion
                .as_ref()
                .expect("fallback sun occlusion");
            let (so_maps, so_frame, so_pages) = match (
                registry.texture_binding(helio_light_api::SUN_OCCLUSION_MAPS),
                registry.buffer_binding(helio_light_api::SUN_OCCLUSION_FRAME),
                registry.buffer_binding(helio_light_api::SUN_OCCLUSION_PAGES),
            ) {
                (Some(maps), Some(frame), Some(pages)) => (maps, frame, pages),
                _ => (&fallback_so.0, &fallback_so.1, &fallback_so.2),
            };
            let rt_key: MarchRtKey = (
                ctx.camera.clone(),
                lights.clone(),
                so_frame.clone(),
                so_maps.clone(),
                so_pages.clone(),
                tlas.cloned(),
                ctx.depth.clone(),
                global_rows.clone(),
                volume_rows.clone(),
                stats_buffer.clone(),
                wind.clone(),
                maps.clone(),
            );
            if self.march_rt_bg.as_ref().map(|(k, _)| k) != Some(&rt_key) {
                let t = self.targets.as_ref().unwrap();
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.globals.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: lights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: so_frame.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(so_maps),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: so_pages.as_entire_binding(),
                    },
                ];
                let layout = if let Some(tlas_binding) = tlas {
                    entries.push(wgpu::BindGroupEntry {
                        binding: 6,
                        resource: tlas_binding.as_binding(),
                    });
                    &self.march_layout
                } else {
                    self.march_no_tlas_layout.as_ref().expect("no-tlas layout")
                };
                entries.extend([
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(ctx.depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: global_rows.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: volume_rows.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: self.resolved.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&self.noise),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::Sampler(&self.repeat_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(&t.scatter.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(&t.info.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::TextureView(&t.depth.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 16,
                        resource: stats_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: wind.as_entire_binding(),
                    },
                ]);
                if let Some((matrices, shadow_atlas, static_atlas)) = &maps {
                    entries.extend([
                        wgpu::BindGroupEntry {
                            binding: 18,
                            resource: matrices.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 19,
                            resource: wgpu::BindingResource::TextureView(shadow_atlas),
                        },
                        wgpu::BindGroupEntry {
                            binding: 20,
                            resource: wgpu::BindingResource::TextureView(static_atlas),
                        },
                        wgpu::BindGroupEntry {
                            binding: 21,
                            resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                        },
                    ]);
                }
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Ray Fog March RT BG"),
                    layout,
                    entries: &entries,
                });
                self.march_rt_bg = Some((rt_key, bg));
                self.temporal_bg = [None, None];
            }
        } else {
            let (matrices, shadow_atlas, static_atlas) = maps.as_ref().expect("the atlas path");
            let march_key: MarchKey = (
                ctx.camera.clone(),
                lights.clone(),
                matrices.clone(),
                shadow_atlas.clone(),
                static_atlas.clone(),
                ctx.depth.clone(),
                global_rows.clone(),
                volume_rows.clone(),
                stats_buffer.clone(),
                wind.clone(),
            );
            if self.march_bg.as_ref().map(|(k, _)| k) != Some(&march_key) {
                let t = self.targets.as_ref().unwrap();
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Ray Fog March BG"),
                    layout: &self.march_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ctx.camera.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.globals.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: lights.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: matrices.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(shadow_atlas),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(static_atlas),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(ctx.depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: global_rows.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: volume_rows.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: self.resolved.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: wgpu::BindingResource::TextureView(&self.noise),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: wgpu::BindingResource::Sampler(&self.repeat_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: wgpu::BindingResource::TextureView(&t.scatter.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 14,
                            resource: wgpu::BindingResource::TextureView(&t.info.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 15,
                            resource: wgpu::BindingResource::TextureView(&t.depth.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 16,
                            resource: stats_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 17,
                            resource: wind.as_entire_binding(),
                        },
                    ],
                });
                self.march_bg = Some((march_key, bg));
                self.temporal_bg = [None, None];
            }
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

        let cut_out_groups = match &mut self.cut_outs {
            Some(cut_outs) if rt_has_tlas => Some(cut_outs.bind_frame(ctx)),
            _ => None,
        };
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
        let (march_bg, resolve_pipe, march_pipe) = if self.use_rt {
            let bg = &self.march_rt_bg.as_ref().unwrap().1;
            if rt_has_tlas {
                (bg, &self.resolve_pipeline, &self.march_pipeline)
            } else {
                (
                    bg,
                    self.resolve_no_tlas_pipeline.as_ref().unwrap(),
                    self.march_no_tlas_pipeline.as_ref().unwrap(),
                )
            }
        } else {
            (
                &self.march_bg.as_ref().unwrap().1,
                &self.resolve_pipeline,
                &self.march_pipeline,
            )
        };
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Ray Fog Resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(resolve_pipe);
            pass.set_bind_group(0, march_bg, &[]);
            if let Some((meshes, materials)) = &cut_out_groups {
                pass.set_bind_group(1, meshes, &[]);
                pass.set_bind_group(2, materials, &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Ray Fog March"),
                timestamp_writes: None,
            });
            pass.set_pipeline(march_pipe);
            pass.set_bind_group(0, march_bg, &[]);
            if let Some((meshes, materials)) = &cut_out_groups {
                pass.set_bind_group(1, meshes, &[]);
                pass.set_bind_group(2, materials, &[]);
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
