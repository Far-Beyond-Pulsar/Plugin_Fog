//! Ray fog authoring: a light-only fog (`helio_pass_ray_fog`). It adds the
//! light that crosses it and nothing else: no extinction, no ambient, no sky.
//!
//! - [`RayFogComponent`]: the global ray fog of the level (sun shafts, spot
//!   beams along any distance), one per level.
//! - [`RayFogVolumeComponent`]: a local volume (box or ellipsoid) at its owner,
//!   uniform or wispy (drifting smoke shapes), lit by the lights inside it.
//!
//! Their rows ([`RayFogSourceRow`], [`RayFogVolumeSourceRow`]) are derived from
//! the authored values; the plugin's row join places a volume at its owner.
use engine_class_derive::{engine_class, world_component};
use helio_pass_ray_fog::{lights, mode, shape, RayFogRow, RayFogVolumeRow};
use pulsar_reflection::Reflectable;
use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;
use serde::{Deserialize, Serialize};

/// Where the global ray fog's source rows live.
pub const RAY_FOG_SOURCES_BUFFER: &str = "ray_fog_sources";
/// Where the ray fog volumes' source rows live.
pub const RAY_FOG_VOLUME_SOURCES_BUFFER: &str = "ray_fog_volume_sources";

/// A volume's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, Reflectable)]
pub enum RayFogShape {
    /// The box of the volume's size.
    #[default]
    Box,
    /// The ellipsoid inscribed in that box (a sphere when it is a cube).
    Ellipsoid,
}

/// Which lights light a volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, Reflectable)]
pub enum RayFogLights {
    /// The sun and the point and spot lights that reach the volume.
    #[default]
    All,
    /// Only the sun (shafts through the volume).
    SunOnly,
    /// Only the point and spot lights (beams).
    LocalOnly,
}

#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[category("Ray Fog", category_color = "#E0B040")]
#[serde(default)]
pub struct RayFogComponent {
    #[property(category = "Ray Fog")]
    pub enabled: bool,
    /// Scattering per metre. Light-only: nothing dims what is behind it.
    #[property(min = 0.0, max = 1.0, step = 0.0005, category = "Ray Fog")]
    pub density: f32,
    /// Brightness of the light it scatters.
    #[property(min = 0.0, max = 20.0, step = 0.05, category = "Ray Fog")]
    pub intensity: f32,
    /// Forward scattering: 0 even, toward 1 a glow toward the light.
    #[property(min = -0.99, max = 0.99, step = 0.01, category = "Ray Fog")]
    pub anisotropy: f32,
    /// How far from the camera the fog is marched, in metres.
    #[property(min = 5.0, max = 500.0, step = 1.0, category = "Ray Fog")]
    pub max_distance: f32,
    /// Fades the fog with height above `height` (per metre); 0 is uniform.
    #[property(min = 0.0, max = 5.0, step = 0.01, category = "Ray Fog")]
    pub height_falloff: f32,
    #[property(category = "Ray Fog")]
    pub height: f32,
    /// Steps along the ray (0 uses the project setting).
    #[property(min = 0.0, max = 32.0, step = 1.0, category = "Ray Fog")]
    pub steps: u32,
    #[property(category = "Ray Fog")]
    pub tint: [f32; 3],
    /// The most light it may add, as a share of what a white surface takes
    /// from the same lights: the fog never burns the picture out.
    #[property(min = 0.01, max = 2.0, step = 0.01, category = "Ray Fog")]
    pub max_brightness: f32,
}

impl Default for RayFogComponent {
    fn default() -> Self {
        let row = RayFogRow::default();
        Self {
            enabled: true,
            density: row.density,
            intensity: row.intensity,
            anisotropy: row.anisotropy,
            max_distance: row.max_distance,
            height_falloff: row.height_falloff,
            height: row.height,
            steps: 0,
            tint: [1.0; 3],
            max_brightness: row.tint[3],
        }
    }
}

#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[category("Volume", category_color = "#E0B040")]
#[category("Smoke", category_color = "#9FB0C8")]
#[serde(default)]
pub struct RayFogVolumeComponent {
    #[property(category = "Volume")]
    pub enabled: bool,
    #[property(category = "Volume")]
    pub shape: RayFogShape,
    /// Full local extent in metres; the owner's scale multiplies it.
    #[property(category = "Volume")]
    pub size: [f32; 3],
    #[property(category = "Volume")]
    pub lights: RayFogLights,
    #[property(min = 0.0, max = 5.0, step = 0.001, category = "Volume")]
    pub density: f32,
    #[property(min = 0.0, max = 20.0, step = 0.05, category = "Volume")]
    pub intensity: f32,
    #[property(min = -0.99, max = 0.99, step = 0.01, category = "Volume")]
    pub anisotropy: f32,
    /// The inward fade from the boundary, as a share of the half extent.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Volume")]
    pub edge_falloff: f32,
    #[property(category = "Volume")]
    pub tint: [f32; 3],
    #[property(min = 5.0, max = 500.0, step = 1.0, category = "Volume")]
    pub max_distance: f32,
    /// Multiplies the steps marched through this volume: below 1 cheaper,
    /// above 1 finer.
    #[property(min = 0.5, max = 2.0, step = 0.05, category = "Volume")]
    pub quality_bias: f32,
    /// Drifting smoke shapes instead of an even medium.
    #[property(category = "Smoke")]
    pub wispy: bool,
    /// About one wisp's size, in metres.
    #[property(min = 0.1, max = 100.0, step = 0.1, category = "Smoke")]
    pub wisp_scale: f32,
    /// How fast the wisps drift, in wisps per second.
    #[property(min = 0.0, max = 10.0, step = 0.01, category = "Smoke")]
    pub wisp_speed: f32,
    /// How sharply the wisps separate from clear air.
    #[property(min = 0.1, max = 8.0, step = 0.05, category = "Smoke")]
    pub wisp_contrast: f32,
    /// How much the shapes are bent by a slower noise.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Smoke")]
    pub wisp_warp: f32,
    /// The finer detail's share of the shapes.
    #[property(min = 0.0, max = 1.0, step = 0.01, category = "Smoke")]
    pub wisp_detail: f32,
    /// A steady drift in metres per second, in the volume's frame.
    #[property(category = "Smoke")]
    pub drift: [f32; 3],
    /// How much of the level's wind the wisps follow.
    #[property(min = 0.0, max = 2.0, step = 0.05, category = "Smoke")]
    pub wind_follow: f32,
}

impl Default for RayFogVolumeComponent {
    fn default() -> Self {
        let row = RayFogVolumeRow::default();
        Self {
            enabled: true,
            shape: RayFogShape::Box,
            size: [10.0; 3],
            lights: RayFogLights::All,
            density: row.density,
            intensity: row.intensity,
            anisotropy: row.anisotropy,
            edge_falloff: row.tint[3],
            tint: [1.0; 3],
            max_distance: row.max_distance,
            quality_bias: row.quality[0],
            wispy: false,
            wisp_scale: row.wisp[0],
            wisp_speed: row.wisp[1],
            wisp_contrast: row.wisp[2],
            wisp_warp: row.wisp[3],
            wisp_detail: row.extent[3],
            drift: [row.drift[0], row.drift[1], row.drift[2]],
            wind_follow: row.drift[3],
        }
    }
}

// The plugin's root crate registers the classes.
#[world_component]
impl RayFogComponent {}

#[world_component]
impl RayFogVolumeComponent {}

/// A global ray fog (`RayFogRow`, bit for bit).
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "ray_fog_sources")]
pub struct RayFogSourceRow {
    #[gpu]
    pub row: [f32; 16],
}

/// A ray fog volume: its local size (`xyz`), then the pass row (`RayFogVolumeRow`,
/// 40 words, with its matrix and half extents left to the row join).
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "ray_fog_volume_sources")]
pub struct RayFogVolumeSourceRow {
    #[gpu]
    pub size: [f32; 4],
    /// Words 0..16, 16..32, 32..36 and 36..40 of the row.
    #[gpu]
    pub row_a: [f32; 16],
    #[gpu]
    pub row_b: [f32; 16],
    #[gpu]
    pub row_c: [f32; 4],
    #[gpu]
    pub row_d: [f32; 4],
}

impl RayFogSourceRow {
    pub fn of(fog: &RayFogComponent) -> Self {
        let row = RayFogRow {
            active: 1,
            view_id: u32::MAX,
            enabled: u32::from(fog.enabled),
            steps: fog.steps.min(helio_pass_ray_fog::MAX_STEPS),
            density: fog.density.max(0.0),
            anisotropy: fog.anisotropy.clamp(-0.99, 0.99),
            intensity: fog.intensity.max(0.0),
            max_distance: fog.max_distance.max(1.0),
            tint: [fog.tint[0], fog.tint[1], fog.tint[2], fog.max_brightness.max(0.0)],
            height_falloff: fog.height_falloff.max(0.0),
            height: fog.height,
            _pad: [0.0; 2],
        };
        Self { row: bytemuck::cast(row) }
    }
}

impl RayFogVolumeSourceRow {
    pub fn of(volume: &RayFogVolumeComponent) -> Self {
        let row = RayFogVolumeRow {
            inv: [[0.0; 4]; 3],
            enabled: u32::from(volume.enabled),
            shape: match volume.shape {
                RayFogShape::Box => shape::BOX,
                RayFogShape::Ellipsoid => shape::ELLIPSOID,
            },
            mode: if volume.wispy { mode::WISPY } else { mode::UNIFORM },
            lights: match volume.lights {
                RayFogLights::All => lights::ALL,
                RayFogLights::SunOnly => lights::SUN_ONLY,
                RayFogLights::LocalOnly => lights::LOCAL_ONLY,
            },
            density: volume.density.max(0.0),
            anisotropy: volume.anisotropy.clamp(-0.99, 0.99),
            intensity: volume.intensity.max(0.0),
            max_distance: volume.max_distance.max(1.0),
            tint: [volume.tint[0], volume.tint[1], volume.tint[2], volume.edge_falloff.clamp(0.0, 1.0)],
            wisp: [volume.wisp_scale, volume.wisp_speed, volume.wisp_contrast, volume.wisp_warp],
            drift: [volume.drift[0], volume.drift[1], volume.drift[2], volume.wind_follow],
            // The half extents are the join's; the detail share is authored.
            extent: [0.0, 0.0, 0.0, volume.wisp_detail.clamp(0.0, 1.0)],
            quality: [volume.quality_bias.clamp(0.5, 2.0), 0.0, 0.0, 0.0],
        };
        let words: [f32; 40] = bytemuck::cast(row);
        Self {
            size: [volume.size[0], volume.size[1], volume.size[2], 0.0],
            row_a: words[..16].try_into().unwrap(),
            row_b: words[16..32].try_into().unwrap(),
            row_c: words[32..36].try_into().unwrap(),
            row_d: words[36..].try_into().unwrap(),
        }
    }

    /// The pass row's 40 words.
    pub fn row_words(&self) -> [f32; 40] {
        let mut words = [0.0; 40];
        words[..16].copy_from_slice(&self.row_a);
        words[16..32].copy_from_slice(&self.row_b);
        words[32..36].copy_from_slice(&self.row_c);
        words[36..].copy_from_slice(&self.row_d);
        words
    }
}

macro_rules! derived_row {
    ($authored:ty, $row:ty, $dispatch:ident, $clear:ident) => {
        fn $dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
            // SAFETY: SceneDB reaches this only through the authored
            // component's own `ComponentId`, with a pointer to a live value.
            let authored = unsafe { &*(data as *const $authored) };
            pulsar_scenedb::gpu::write_derived_row(
                mirror,
                row,
                &<$row>::of(authored),
                is_new_insert,
            );
        }

        fn $clear(mirror: &GpuMirrorHandle, row: u32) {
            pulsar_scenedb::gpu::clear_derived_row::<$row>(mirror, row);
        }

        pulsar_scenedb::pulsar_reflection::inventory::submit! {
            pulsar_scenedb::gpu::GpuMirrorRegistration {
                component_id: pulsar_scenedb::component_id::<$authored>,
                dispatch: $dispatch,
            }
        }

        pulsar_scenedb::pulsar_reflection::inventory::submit! {
            pulsar_scenedb::gpu::GpuClearRegistration {
                component_id: pulsar_scenedb::component_id::<$authored>,
                clear: $clear,
            }
        }
    };
}

derived_row!(RayFogComponent, RayFogSourceRow, ray_fog_dispatch, ray_fog_clear);
derived_row!(
    RayFogVolumeComponent,
    RayFogVolumeSourceRow,
    ray_fog_volume_dispatch,
    ray_fog_volume_clear
);

/// Registers the source rows' SceneDB columns the row join reads.
pub fn register_columns(store: &mut SceneGpuStore, device: &std::sync::Arc<wgpu::Device>) {
    RayFogSourceRow::register_gpu_columns_growable(store, 4, device);
    RayFogVolumeSourceRow::register_gpu_columns_growable(store, 64, device);
}

/// The plugin's row join over the engine's rows (`scene_rows`).
pub fn derivation(
    device: &wgpu::Device,
    keys: helio_scene_join::RowJoinKeys,
) -> Box<dyn helio_scene_join::SceneDerivation> {
    Box::new(helio_pass_ray_fog::scene_rows::scene_rows(
        device,
        keys,
        helio_pass_ray_fog::scene_rows::RayFogRowSources {
            global: helio_scene_join::BufferKey::of(RAY_FOG_SOURCES_BUFFER),
            volumes: helio_scene_join::BufferKey::of(RAY_FOG_VOLUME_SOURCES_BUFFER),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_rows_have_the_join_sizes() {
        assert_eq!(
            std::mem::size_of::<RayFogSourceRow>() as u64,
            helio_pass_ray_fog::scene_rows::GLOBAL_SOURCE_ROW_BYTES
        );
        assert_eq!(
            std::mem::size_of::<RayFogVolumeSourceRow>() as u64,
            helio_pass_ray_fog::scene_rows::VOLUME_SOURCE_ROW_BYTES
        );
    }

    #[test]
    fn a_disabled_ray_fog_derives_an_inert_row() {
        let mut fog = RayFogComponent::default();
        let words = |row: &RayFogSourceRow| -> RayFogRow { bytemuck::cast(row.row) };
        assert_eq!(words(&RayFogSourceRow::of(&fog)).enabled, 1);
        fog.enabled = false;
        assert_eq!(words(&RayFogSourceRow::of(&fog)).enabled, 0);
    }

    #[test]
    fn the_volume_row_carries_the_authored_medium_and_leaves_the_matrix_to_the_join() {
        let volume = RayFogVolumeComponent {
            shape: RayFogShape::Ellipsoid,
            wispy: true,
            lights: RayFogLights::LocalOnly,
            size: [4.0, 6.0, 8.0],
            ..Default::default()
        };
        let source = RayFogVolumeSourceRow::of(&volume);
        let row: RayFogVolumeRow = bytemuck::cast(source.row_words());
        assert_eq!(source.size, [4.0, 6.0, 8.0, 0.0]);
        assert_eq!(row.inv, [[0.0; 4]; 3]);
        assert_eq!((row.shape, row.mode, row.lights), (shape::ELLIPSOID, mode::WISPY, lights::LOCAL_ONLY));
        assert_eq!(row.quality[0], 1.0);
        // The join's enabled word is where the source gate reads it.
        let words: [u32; 40] = bytemuck::cast(source.row_words());
        assert_eq!(words[12], 1);
    }

    #[test]
    fn a_volumes_quality_bias_reaches_its_row_within_bounds() {
        for (asked, stored) in [(0.0, 0.5), (0.5, 0.5), (1.5, 1.5), (9.0, 2.0)] {
            let volume = RayFogVolumeComponent { quality_bias: asked, ..Default::default() };
            let row: RayFogVolumeRow = bytemuck::cast(RayFogVolumeSourceRow::of(&volume).row_words());
            assert_eq!(row.quality[0], stored, "{asked}");
        }
        // A level saved before the field existed keeps today's steps.
        let old: RayFogVolumeComponent = serde_json::from_str(r#"{"enabled":true}"#).unwrap();
        assert_eq!(old.quality_bias, 1.0);
    }

    #[test]
    fn the_component_defaults_equal_the_row_defaults() {
        let row: RayFogRow = bytemuck::cast(RayFogSourceRow::of(&RayFogComponent::default()).row);
        assert_eq!(row, RayFogRow::default());
    }

    /// The demo level's component data (`forest_ref_layout_rayfog.level`) loads: the
    /// serialized names and enum spellings are the ones the level file uses.
    #[test]
    fn the_levels_component_data_deserializes() {
        let global: RayFogComponent = serde_json::from_str(
            r#"{"enabled":true,"density":0.004,"intensity":1,"anisotropy":0.65,"max_distance":150,"height_falloff":0.08,"height":161.95,"steps":0,"tint":[1,1,1],"max_brightness":0.25}"#,
        )
        .unwrap();
        assert_eq!(global.max_distance, 150.0);
        let volume: RayFogVolumeComponent = serde_json::from_str(
            r#"{"enabled":true,"shape":"Ellipsoid","size":[9,8,9],"lights":"LocalOnly","wispy":true,"wisp_scale":1.2}"#,
        )
        .unwrap();
        assert_eq!((volume.shape, volume.lights, volume.wispy), (RayFogShape::Ellipsoid, RayFogLights::LocalOnly, true));
        // Absent fields keep their defaults.
        assert_eq!(volume.density, RayFogVolumeComponent::default().density);
    }
}
