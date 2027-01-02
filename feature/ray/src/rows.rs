//! The rows the march reads, and what their fields mean. This crate owns their
//! layout; the fog component crate asserts its source rows match.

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
    /// The coordinate-space slot it is in, 0 the world: a view that is in
    /// another space does not show it (`helio_camera_sees_space`).
    pub space: u32,
    pub _pad: f32,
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
            space: 0,
            _pad: 0.0,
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
    /// Multiplies the volume's steps (0 is 1).
    pub quality_bias: f32,
    /// The coordinate-space slot it is in, as [`RayFogRow::space`].
    pub space: u32,
    pub _pad: [f32; 2],
}

impl Default for RayFogVolumeRow {
    fn default() -> Self {
        Self {
            inv: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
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
            quality_bias: 1.0,
            space: 0,
            _pad: [0.0; 2],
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

// SAFETY: as for `RayFogRow`.
unsafe impl pulsar_scenedb::Pod for RayFogVolumeRow {}
