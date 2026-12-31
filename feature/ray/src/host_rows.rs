//! The ray fog rows as SceneDB components, for standalone hosts (examples, tests):
//! each carries its row's exact fields (`same_layout!`), so SceneDB mirrors it into
//! the buffer the pass reads. Engines derive these rows from their own components
//! and the owner's transform instead. Behind the `host-rows` feature.

use helio_components::same_layout;
use pulsar_scenedb_derive::SceneStore;

/// The global ray fog of a view (`RayFogRow`).
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "ray_fog_global")]
pub struct RayFogComponent {
    #[gpu]
    pub active: u32,
    #[gpu]
    pub view_id: u32,
    #[gpu]
    pub enabled: u32,
    #[gpu]
    pub steps: u32,
    #[gpu]
    pub density: f32,
    #[gpu]
    pub anisotropy: f32,
    #[gpu]
    pub intensity: f32,
    #[gpu]
    pub max_distance: f32,
    #[gpu]
    pub tint: [f32; 4],
    #[gpu]
    pub height_falloff: f32,
    #[gpu]
    pub height: f32,
    #[gpu]
    pub space: u32,
    #[gpu]
    pub _pad: f32,
}

same_layout!(RayFogComponent, crate::RayFogRow, crate::RAY_FOG_GLOBAL_ROWS, "ray_fog_global"; active, view_id, enabled, steps, density, anisotropy, intensity, max_distance, tint, height_falloff, height, space, _pad);

/// A local ray fog volume, already placed (`RayFogVolumeRow`).
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "ray_fog_volumes")]
pub struct RayFogVolumeComponent {
    #[gpu]
    pub inv: [[f32; 4]; 3],
    #[gpu]
    pub enabled: u32,
    #[gpu]
    pub shape: u32,
    #[gpu]
    pub mode: u32,
    #[gpu]
    pub lights: u32,
    #[gpu]
    pub density: f32,
    #[gpu]
    pub anisotropy: f32,
    #[gpu]
    pub intensity: f32,
    #[gpu]
    pub max_distance: f32,
    #[gpu]
    pub tint: [f32; 4],
    #[gpu]
    pub wisp: [f32; 4],
    #[gpu]
    pub drift: [f32; 4],
    #[gpu]
    pub extent: [f32; 4],
    #[gpu]
    pub quality_bias: f32,
    #[gpu]
    pub space: u32,
    #[gpu]
    pub _pad: [f32; 2],
}

same_layout!(RayFogVolumeComponent, crate::RayFogVolumeRow, crate::RAY_FOG_VOLUME_ROWS, "ray_fog_volumes"; inv, enabled, shape, mode, lights, density, anisotropy, intensity, max_distance, tint, wisp, drift, extent, quality_bias, space, _pad);

impl Default for RayFogComponent {
    fn default() -> Self {
        crate::RayFogRow::default().into()
    }
}

impl Default for RayFogVolumeComponent {
    fn default() -> Self {
        crate::RayFogVolumeRow::default().into()
    }
}
