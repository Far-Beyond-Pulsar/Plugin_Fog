//! Ray fog: a medium that is seen only where light crosses it.
//!
//! It adds in-scattered light and nothing else: it does not dim or tint what is
//! behind it and adds no ambient or sky glow, so it cannot wash a picture out or
//! impair vision. A global kind (one row per view) and a local kind (volumes:
//! box, sphere, ellipsoid, uniform or wispy). Plan and decisions:
//! `.agents/RAY_FOG_PLAN.md`.
//!
//! - [`RayFogRow`], [`RayFogVolumeRow`]: the rows the march reads (this crate
//!   owns their layout; the fog component crate asserts its source rows match).
//! - [`RayFogPass`]: resolve, march (reduced resolution), temporal, composite.
//! - [`RayFogFeature`]: the node, present only while the setting is on.
//! - [`reference`]: the shader's math on the CPU, which the tests check.
//! - [`RAY_FOG`], [`RayFogSettings`]: the host settings.

mod rows;
pub use rows::*;

#[cfg(feature = "gpu")]
pub mod feature;
#[cfg(feature = "gpu")]
mod pass;
#[cfg(feature = "gpu")]
pub mod reference;
#[cfg(feature = "gpu")]
pub mod scene_rows;
#[cfg(feature = "gpu")]
pub mod settings;

#[cfg(feature = "host-rows")]
pub mod host_rows;

#[cfg(feature = "gpu")]
pub use feature::RayFogFeature;
#[cfg(feature = "gpu")]
pub use pass::{RayFogPass, DEBUG_VIEWS, DEBUG_VIEW_FIRST};
#[cfg(feature = "gpu")]
pub use settings::{RayFogSettings, SunVisibility, RAY_FOG};

/// The level's global wind (one `FoliageWindRow`, zero without a wind): what the
/// wispy volumes drift with.
#[cfg(feature = "gpu")]
pub const RAY_FOG_WIND: &str = "ray_fog_wind";
/// Graph keys of the fog as a layer of the frame's media
/// (`helio_frame_api::media::MediaLayer`): its light and its distances.
#[cfg(feature = "gpu")]
pub const RAY_FOG_LAYER: &str = "ray_fog_layer";
#[cfg(feature = "gpu")]
pub const RAY_FOG_LAYER_INFO: &str = "ray_fog_layer_info";
/// The global rows' buffer (`RayFogRow`, one per view, [`MAX_GLOBAL_ROWS`]).
#[cfg(feature = "gpu")]
pub const RAY_FOG_GLOBAL: &str = "ray_fog_global";
/// The volume rows' buffer (`RayFogVolumeRow`, [`MAX_SCENE_VOLUMES`]).
#[cfg(feature = "gpu")]
pub const RAY_FOG_VOLUMES: &str = "ray_fog_volumes";

// The shader's bounds (`shaders/ray_fog_march.wgsl` declares the same constants;
// a test reads them from the source). No loop is bounded by data.
#[cfg(feature = "gpu")]
pub const MAX_GLOBAL_ROWS: u32 = 8;
/// The volumes one view marches: the nearest in its frustum, past that dropped.
#[cfg(feature = "gpu")]
pub const MAX_VOLUMES: u32 = 64;
/// The volume rows a view considers when it picks them (the join packs no more).
#[cfg(feature = "gpu")]
pub const MAX_SCENE_VOLUMES: u32 = 1024;
#[cfg(feature = "gpu")]
pub const MAX_PIXEL_VOLUMES: u32 = 8;
#[cfg(feature = "gpu")]
pub const MAX_VOLUME_LIGHTS: u32 = 8;
#[cfg(feature = "gpu")]
pub const MAX_SUNS: u32 = 2;
#[cfg(feature = "gpu")]
pub const MAX_LIGHT_SCAN: u32 = 256;
#[cfg(feature = "gpu")]
pub const MAX_STEPS: u32 = 32;
/// Visibility taps one pixel may spend across every medium and light; the rest
/// of its samples are dropped and counted (`ray_fog.taps_cut`).
#[cfg(feature = "gpu")]
pub const TAP_BUDGET: u32 = 64;

/// The buffer the march reads [`RayFogRow`]s from.
#[cfg(feature = "gpu")]
pub const RAY_FOG_GLOBAL_ROWS: helio_core::BufferContract<RayFogRow> =
    helio_core::BufferContract::new(RAY_FOG_GLOBAL);
/// The buffer the march reads [`RayFogVolumeRow`]s from.
#[cfg(feature = "gpu")]
pub const RAY_FOG_VOLUME_ROWS: helio_core::BufferContract<RayFogVolumeRow> =
    helio_core::BufferContract::new(RAY_FOG_VOLUMES);

/// The buffer the march reads the level's wind from.
#[cfg(feature = "gpu")]
pub const RAY_FOG_WIND_ROWS: helio_core::BufferContract<helio_foliage_api::FoliageWindRow> =
    helio_core::BufferContract::new(RAY_FOG_WIND);

#[cfg(test)]
pub(crate) const MARCH_SHADER: &str = include_str!("../shaders/ray_fog_march.wgsl");
#[cfg(test)]
pub(crate) const TEMPORAL_SHADER: &str = include_str!("../shaders/ray_fog_temporal.wgsl");
#[cfg(test)]
pub(crate) const NOISE_SHADER: &str = include_str!("../shaders/ray_fog_noise.wgsl");

#[cfg(test)]
mod tests;
