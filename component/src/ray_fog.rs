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
#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

use engine_class_derive::{engine_class, world_component};
use helio_pass_ray_fog::{RayFogRow, RayFogVolumeRow};
use pulsar_reflection::Reflectable;
use serde::{Deserialize, Serialize};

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
    /// How far from the camera the volume is marched, in metres; 0 is as far as
    /// the project setting.
    #[property(min = 0.0, max = 500.0, step = 1.0, category = "Volume")]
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
            quality_bias: row.quality_bias,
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
