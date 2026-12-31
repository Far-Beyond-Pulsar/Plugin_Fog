//! What the fog plugin's examples add to the shared example scene: its GPU
//! columns, its features and preset, and its shadowed and local media.
#![allow(dead_code)]

use helio::{Renderer, RendererConfig};
use helio_light_api::GpuLight;
use pulsar_scenedb::{Entity, World};
use std::sync::Arc;

pub use example_scene::*;

/// The shared scene with the columns of fog and what lights it.
pub fn new_scene_db_with_gpu_mirror(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
) -> pulsar_scenedb::SceneDb {
    new_scene_db(device, queue, |gpu_store| {
        helio_pass_sky::host_rows::AtmosphereComponent::register_gpu_columns_growable(
            gpu_store, 4, device,
        );
        helio_pass_post_volumes::host_rows::CameraPostProcessComponent::register_gpu_columns_growable(
            gpu_store, 4096, device,
        );
        helio_pass_volumetric_fog::host_rows::GlobalFogComponent::register_gpu_columns_growable(
            gpu_store, 4096, device,
        );
        helio_pass_volumetric_fog::host_rows::LocalFogVolumeComponent::register_gpu_columns_growable(
            gpu_store, 4096, device,
        );
        helio_pass_volumetric_fog::host_rows::VolumetricFogSettingsComponent::register_gpu_columns_growable(
            gpu_store,
            4096,
            device,
        );
        helio_pass_ray_fog::host_rows::RayFogComponent::register_gpu_columns_growable(
            gpu_store, 64, device,
        );
        helio_pass_ray_fog::host_rows::RayFogVolumeComponent::register_gpu_columns_growable(
            gpu_store, 64, device,
        );
    })
}

/// [`example_scene::build_default_renderer_with_context`] with the fog preset.
pub fn build_default_renderer_with_context(
    scene_db: &pulsar_scenedb::SceneDb,
    graphics: &mut helio::HelioGraphicsContext<'_>,
    config: RendererConfig,
) -> Renderer {
    example_scene::build_default_renderer_with_context(scene_db, graphics, config, preset())
}

/// [`example_scene::build_default_renderer`] with the fog preset.
pub fn build_default_renderer(
    scene_db: &pulsar_scenedb::SceneDb,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    config: RendererConfig,
) -> Renderer {
    example_scene::build_default_renderer(scene_db, device, queue, config, preset())
}

/// Shadow-map base layers for demo lights. The GPU shadow-matrix pass writes a
/// caster's layers at `[base, base + 6)` (a directional light uses 4 cascades,
/// a point light 6 cube faces) and tracks it as caster slot `base / 6`, so
/// bases are multiples of 6. The default 32-layer atlas fits five casters.
pub const SHADOW_BASES: [u32; 5] = [0, 6, 12, 18, 24];

/// Opt a light into the medium with a real shadow map, so it forms shafts
/// wherever geometry blocks it. Scattering gain 1, full volumetric shadow.
pub fn volumetric_light(mut light: GpuLight, shadow_base: u32) -> GpuLight {
    debug_assert!(
        shadow_base.is_multiple_of(6),
        "shadow bases are caster slots of 6 layers"
    );
    light.shadow_index = shadow_base;
    light.god_rays_enabled = 1;
    light.god_rays_density = 1.0;
    light.god_rays_weight = 1.0;
    light.god_rays_exposure = 1.0;
    light.god_rays_decay = 1.0;
    light
}

/// A medium confined to a world AABB, visible from outside it, with an inward
/// edge fade in metres.
pub fn spawn_local_fog(
    world: &mut World,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    medium: helio_pass_volumetric_fog::host_rows::GlobalFogComponent,
    edge_fade: f32,
) -> Entity {
    let mut volume = helio_pass_volumetric_fog::host_rows::LocalFogVolumeComponent::from(
        helio_pass_volumetric_fog::LocalFogVolumeRow::new(bounds_min, bounds_max, medium.row()),
    );
    volume.edge_fade = edge_fade;
    let entity = world.spawn();
    world.insert(entity, volume);
    entity
}

/// Volumetric render settings for every view: quality 0 economical, 1 high,
/// and the integration range in metres (keep it tight around the media).
pub fn set_volumetric_quality(world: &mut World, quality: u32, max_distance: f32) -> Entity {
    let entity = world.spawn();
    world.insert(
        entity,
        helio_pass_volumetric_fog::host_rows::VolumetricFogSettingsComponent {
            quality,
            max_distance,
            light_max_distance: max_distance,
            ..Default::default()
        },
    );
    entity
}

// ── The fog plugin ─────────────────────────────────────────────────────

/// The plugin's features (Helio's presets do not list them: fog is a
/// Pulsar plugin's).
pub fn features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new()
        .with(helio_pass_volumetric_fog::FogFeature)
        .with(helio_pass_post_volumes::PostVolumesFeature)
        .with(helio_pass_ray_fog::RayFogFeature)
        // The lighting plugins' (Helio's presets list neither).
        .with(helio_pass_sky::SkyFeature)
        .with(helio_pass_gi::GiFeature)
}

/// The deferred preset with the plugin's features.
pub fn preset() -> helio_presets::PresetGraph {
    helio_mesh_host::presets::with(helio_presets::Preset::Deferred, &features())
}
