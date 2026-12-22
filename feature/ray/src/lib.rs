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

mod cut_outs;
pub mod feature;
mod pass;
pub mod reference;
pub mod scene_rows;
pub mod settings;

#[cfg(feature = "host-rows")]
pub mod host_rows;

pub use feature::RayFogFeature;
pub use pass::{RayFogPass, DEBUG_VIEWS, DEBUG_VIEW_FIRST};
pub use settings::{RayFogSettings, SunVisibility, RAY_FOG};

/// The level's global wind (one `FoliageWindRow`, zero without a wind): what the
/// wispy volumes drift with.
pub const RAY_FOG_WIND: &str = "ray_fog_wind";
/// Graph key of the scene colour with ray fog added.
pub const RAY_FOGGED_HDR: &str = "ray_fogged_hdr";
/// The global rows' buffer (`RayFogRow`, one per view, [`MAX_GLOBAL_ROWS`]).
pub const RAY_FOG_GLOBAL: &str = "ray_fog_global";
/// The volume rows' buffer (`RayFogVolumeRow`, [`MAX_SCENE_VOLUMES`]).
pub const RAY_FOG_VOLUMES: &str = "ray_fog_volumes";

// The shader's bounds (`shaders/ray_fog_march.wgsl` declares the same constants;
// a test reads them from the source). No loop is bounded by data.
pub const MAX_GLOBAL_ROWS: u32 = 8;
/// The volumes one view marches: the nearest in its frustum, past that dropped.
pub const MAX_VOLUMES: u32 = 64;
/// The volume rows a view considers when it picks them (the join packs no more).
pub const MAX_SCENE_VOLUMES: u32 = 1024;
pub const MAX_PIXEL_VOLUMES: u32 = 8;
pub const MAX_VOLUME_LIGHTS: u32 = 8;
pub const MAX_SUNS: u32 = 2;
pub const MAX_LIGHT_SCAN: u32 = 256;
pub const MAX_STEPS: u32 = 32;
/// Visibility taps one pixel may spend across every medium and light; the rest
/// of its samples are dropped and counted (`ray_fog.taps_cut`).
pub const TAP_BUDGET: u32 = 64;

/// A volume's shape.
pub mod shape {
    pub const BOX: u32 = 0;
    /// A sphere or an ellipsoid (the unit ball under the owner's scale).
    pub const ELLIPSOID: u32 = 1;
}
/// A volume's mode.
pub mod mode {
    pub const UNIFORM: u32 = 0;
    pub const WISPY: u32 = 1;
}
/// Which lights light a volume.
pub mod lights {
    pub const ALL: u32 = 0;
    pub const SUN_ONLY: u32 = 1;
    pub const LOCAL_ONLY: u32 = 2;
}

/// The global ray fog of one view (16 words).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayFogRow {
    /// 0 for an unused row.
    pub active: u32,
    /// The view this row is for (`Camera.jitter_frame.w`'s bits); `u32::MAX` every view.
    pub view_id: u32,
    pub enabled: u32,
    /// Steps along the ray (0: the setting's), at most [`MAX_STEPS`].
    pub steps: u32,
    /// Scattering per metre (nothing attenuates).
    pub density: f32,
    pub anisotropy: f32,
    pub intensity: f32,
    pub max_distance: f32,
    /// The tint (rgb) and the knee's share of what a white surface takes (w).
    pub tint: [f32; 4],
    pub height_falloff: f32,
    pub height: f32,
    pub _pad: [f32; 2],
}

impl Default for RayFogRow {
    fn default() -> Self {
        Self {
            active: 1,
            view_id: u32::MAX,
            enabled: 1,
            steps: 0,
            density: 0.006,
            anisotropy: 0.6,
            intensity: 1.0,
            max_distance: 120.0,
            tint: [1.0, 1.0, 1.0, 0.25],
            height_falloff: 0.2,
            height: 0.0,
            _pad: [0.0; 2],
        }
    }
}

/// A local ray fog volume (40 words): the world-to-unit transform (the frame's
/// space into the volume's `[-1, 1]` box or unit ball), then its medium.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayFogVolumeRow {
    /// Three rows of a 3x4 affine matrix, translation in `w`.
    pub inv: [[f32; 4]; 3],
    pub enabled: u32,
    pub shape: u32,
    pub mode: u32,
    pub lights: u32,
    pub density: f32,
    pub anisotropy: f32,
    pub intensity: f32,
    /// 0: to the surface.
    pub max_distance: f32,
    /// The tint (rgb) and the edge falloff, a fraction of the half extent (w).
    pub tint: [f32; 4],
    /// Wisp scale (m), speed, contrast, warp.
    pub wisp: [f32; 4],
    /// Drift (m/s along the volume's axes) and how much the level's wind carries it (w).
    pub drift: [f32; 4],
    /// Half extents (m) and the wisp detail (w).
    pub extent: [f32; 4],
    /// The quality bias (x: multiplies the volume's steps, 0 is 1); yzw unused.
    pub quality: [f32; 4],
}

impl Default for RayFogVolumeRow {
    fn default() -> Self {
        Self {
            inv: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            enabled: 1,
            shape: shape::BOX,
            mode: mode::UNIFORM,
            lights: lights::ALL,
            density: 0.05,
            anisotropy: 0.6,
            intensity: 1.0,
            max_distance: 0.0,
            tint: [1.0, 1.0, 1.0, 0.2],
            wisp: [1.2, 0.4, 5.0, 0.6],
            drift: [0.0, 0.2, 0.0, 1.0],
            extent: [1.0, 1.0, 1.0, 0.35],
            quality: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

impl RayFogVolumeRow {
    /// A volume at `centre` (frame space), `half` metres each way along axes
    /// rotated by `rotation`.
    pub fn placed(centre: glam::Vec3, rotation: glam::Quat, half: glam::Vec3) -> Self {
        let m = glam::Mat3::from_quat(rotation);
        // World to local: scale^-1 * R^T, then the centre taken out.
        let a = glam::Mat3::from_diagonal(half.recip()) * m.transpose();
        let t = -(a * centre);
        let row = |i: usize| [a.x_axis[i], a.y_axis[i], a.z_axis[i], t[i]];
        Self {
            inv: [row(0), row(1), row(2)],
            extent: [half.x, half.y, half.z, 0.35],
            ..Self::default()
        }
    }
}

// SAFETY: `#[repr(C)]` bytemuck `Pod` rows: no padding, any bit pattern valid. Lets an
// engine's SceneDB component embed them.
unsafe impl pulsar_scenedb::Pod for RayFogRow {}
unsafe impl pulsar_scenedb::Pod for RayFogVolumeRow {}

/// The buffer the march reads [`RayFogRow`]s from.
pub const RAY_FOG_GLOBAL_ROWS: helio_core::BufferContract<RayFogRow> =
    helio_core::BufferContract::new(RAY_FOG_GLOBAL);
/// The buffer the march reads [`RayFogVolumeRow`]s from.
pub const RAY_FOG_VOLUME_ROWS: helio_core::BufferContract<RayFogVolumeRow> =
    helio_core::BufferContract::new(RAY_FOG_VOLUMES);

/// The buffer the march reads the level's wind from.
pub const RAY_FOG_WIND_ROWS: helio_core::BufferContract<helio_foliage_api::FoliageWindRow> =
    helio_core::BufferContract::new(RAY_FOG_WIND);

#[cfg(test)]
pub(crate) const MARCH_SHADER: &str = include_str!("../shaders/ray_fog_march.wgsl");
#[cfg(test)]
pub(crate) const TEMPORAL_SHADER: &str = include_str!("../shaders/ray_fog_temporal.wgsl");
#[cfg(test)]
pub(crate) const NOISE_SHADER: &str = include_str!("../shaders/ray_fog_noise.wgsl");
#[cfg(test)]
pub(crate) const COMPOSITE_SHADER: &str = include_str!("../shaders/ray_fog_composite.wgsl");

#[cfg(test)]
mod tests;
