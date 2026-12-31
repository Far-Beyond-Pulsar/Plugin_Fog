//! Ray fog's source rows and the join that places a volume.

use super::*;

use helio_pass_ray_fog::{lights, mode, shape};
use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;

/// Where the global ray fog's source rows live.
pub const RAY_FOG_SOURCES_BUFFER: &str = "ray_fog_sources";

/// Where the ray fog volumes' source rows live.
pub const RAY_FOG_VOLUME_SOURCES_BUFFER: &str = "ray_fog_volume_sources";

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
            tint: [
                fog.tint[0],
                fog.tint[1],
                fog.tint[2],
                fog.max_brightness.max(0.0),
            ],
            height_falloff: fog.height_falloff.max(0.0),
            height: fog.height,
            // The join's.
            space: 0,
            _pad: 0.0,
        };
        Self {
            row: bytemuck::cast(row),
        }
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
            mode: if volume.wispy {
                mode::WISPY
            } else {
                mode::UNIFORM
            },
            lights: match volume.lights {
                RayFogLights::All => lights::ALL,
                RayFogLights::SunOnly => lights::SUN_ONLY,
                RayFogLights::LocalOnly => lights::LOCAL_ONLY,
            },
            density: volume.density.max(0.0),
            anisotropy: volume.anisotropy.clamp(-0.99, 0.99),
            intensity: volume.intensity.max(0.0),
            // 0 is the row's word for "as far as the project setting".
            max_distance: volume.max_distance.max(0.0),
            tint: [
                volume.tint[0],
                volume.tint[1],
                volume.tint[2],
                volume.edge_falloff.clamp(0.0, 1.0),
            ],
            wisp: [
                volume.wisp_scale,
                volume.wisp_speed,
                volume.wisp_contrast,
                volume.wisp_warp,
            ],
            drift: [
                volume.drift[0],
                volume.drift[1],
                volume.drift[2],
                volume.wind_follow,
            ],
            // The half extents are the join's; the detail share is authored.
            extent: [0.0, 0.0, 0.0, volume.wisp_detail.clamp(0.0, 1.0)],
            quality_bias: volume.quality_bias.clamp(0.5, 2.0),
            // The join's.
            space: 0,
            _pad: [0.0; 2],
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

derived_row!(
    RayFogComponent,
    RayFogSourceRow,
    ray_fog_dispatch,
    ray_fog_clear
);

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

// The join reads rows of these sizes.
const _: () = assert!(
    size_of::<RayFogSourceRow>() as u64 == helio_pass_ray_fog::scene_rows::GLOBAL_SOURCE_ROW_BYTES
);
const _: () = assert!(
    size_of::<RayFogVolumeSourceRow>() as u64
        == helio_pass_ray_fog::scene_rows::VOLUME_SOURCE_ROW_BYTES
);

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
        assert_eq!(
            (row.shape, row.mode, row.lights),
            (shape::ELLIPSOID, mode::WISPY, lights::LOCAL_ONLY)
        );
        assert_eq!(row.quality_bias, 1.0);
        // The join's enabled word is where the source gate reads it.
        let words: [u32; 40] = bytemuck::cast(source.row_words());
        assert_eq!(words[12], 1);
    }

    /// It was marched for one metre from the camera only.
    #[test]
    fn a_new_volume_is_drawn_as_far_as_the_project_setting() {
        let row_of = |max_distance| -> RayFogVolumeRow {
            let volume = RayFogVolumeComponent {
                max_distance,
                ..Default::default()
            };
            bytemuck::cast(RayFogVolumeSourceRow::of(&volume).row_words())
        };
        assert_eq!(RayFogVolumeComponent::default().max_distance, 0.0);
        assert_eq!(row_of(0.0).max_distance, 0.0);
        assert_eq!(row_of(-3.0).max_distance, 0.0);
        assert_eq!(row_of(40.0).max_distance, 40.0);
    }

    #[test]
    fn a_volumes_quality_bias_reaches_its_row_within_bounds() {
        for (asked, stored) in [(0.0, 0.5), (0.5, 0.5), (1.5, 1.5), (9.0, 2.0)] {
            let volume = RayFogVolumeComponent {
                quality_bias: asked,
                ..Default::default()
            };
            let row: RayFogVolumeRow =
                bytemuck::cast(RayFogVolumeSourceRow::of(&volume).row_words());
            assert_eq!(row.quality_bias, stored, "{asked}");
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
        assert_eq!(
            (volume.shape, volume.lights, volume.wispy),
            (RayFogShape::Ellipsoid, RayFogLights::LocalOnly, true)
        );
        // Absent fields keep their defaults.
        assert_eq!(volume.density, RayFogVolumeComponent::default().density);
    }
}
