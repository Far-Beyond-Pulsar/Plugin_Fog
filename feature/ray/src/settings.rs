//! Ray fog's host settings, described once (`helio_settings`). What the fog is
//! made of (density, colour, volumes) is its components'; these are how it is
//! computed. Off, the graph has no ray fog node at all.

use helio_settings::quality_preset;
use helio_settings::{
    choice, following, number, only_when, pick, toggle, Fixed, Follows, Group, Resolved, CUSTOM,
};

/// The preset the march's quality settings follow ([`preset_gives`]).
const PRESET: &str = "preset";

/// What a preset gives one setting; under [`CUSTOM`] it has its own value.
const fn preset_gives(values: &'static [(&'static str, Fixed)]) -> Follows {
    Follows {
        group: "ray_fog",
        key: PRESET,
        values,
    }
}

/// Ray fog's quality. A host lists it with its other settings groups.
pub static RAY_FOG: Group = Group {
    key: "ray_fog",
    title: "Ray Fog",
    description: "A light-only fog: seen where light crosses it, never dims what is behind it",
    settings: &[
        toggle(
            "enabled",
            "Ray Fog",
            "Ray Fog",
            false,
            "Compute ray fog. Off, the frame has no ray fog pass and costs nothing",
        ),
        following(quality_preset!(Text: "low", "medium", "high", "high"), pick(
            PRESET,
            "Ray Fog Preset",
            "Quality",
            &[
                choice("low", "Low"),
                choice("medium", "Medium"),
                choice("high", "High"),
                choice(CUSTOM, "Custom (own values)"),
            ],
            CUSTOM,
            "Sets the resolution and the steps together. Medium is what they are out of the box. \
             Custom keeps each setting's own value",
        )),
        following(preset_gives(&[
            ("low", Fixed::Text("quarter")),
            ("medium", Fixed::Text("quarter")),
            ("high", Fixed::Text("third")),
        ]), pick(
            "resolution",
            "Ray Fog Resolution",
            "Quality",
            &[
                choice("quarter", "Quarter (each side /4)"),
                choice("third", "Third (each side /3)"),
                choice("half", "Half (each side /2)"),
            ],
            "quarter",
            "The march's resolution against the frame's: finer shafts at a larger cost",
        )),
        following(preset_gives(&[
            ("low", Fixed::Text("8")),
            ("medium", Fixed::Text("16")),
            ("high", Fixed::Text("24")),
        ]), pick(
            "steps",
            "Ray Fog Steps",
            "Quality",
            &[
                choice("8", "8 (Low)"),
                choice("12", "12"),
                choice("16", "16 (Medium)"),
                choice("24", "24 (High)"),
                choice("32", "32"),
            ],
            "16",
            "Samples along each ray; a component's own count replaces it",
        )),
        number(
            "max_distance",
            "Ray Fog Distance (m)",
            "Range",
            (20.0, 500.0, 10.0),
            120.0,
            "Farthest distance any ray fog is marched, whatever a component asks for",
        ),
        number(
            "shaft_cap",
            "Ray Fog Brightness Limit",
            "Range",
            (0.0, 2.0, 0.01),
            0.0,
            "The most light any ray fog may add, as a share of what a white surface takes from the \
             same lights, whatever a component asks for. 0 leaves each level's own brightness",
        ),
        pick(
            "sun_visibility",
            "Ray Fog Sun Visibility",
            "Lights",
            &[
                choice("auto", "Automatic (rays where the device has them)"),
                choice("maps", "Shadow maps"),
            ],
            "auto",
            "How the fog asks whether light reaches a point. Shadow maps builds the shadow atlas on \
             a ray-query device too: up to the shadow memory budget, plus its passes",
        ),
        only_when("sun_visibility", "auto", toggle(
            "sun_maps",
            "Ray Fog Sun Maps",
            "Lights",
            false,
            "With ray queries, also read the sun's shadow maps, for casters the rays do not reach \
             (stored foliage). Builds the shadow atlas: up to the shadow memory budget, plus its passes",
        )),
        toggle(
            "local_lights",
            "Ray Fog Local Lights",
            "Lights",
            true,
            "Point and spot lights light the ray fog in local volumes",
        ),
        toggle(
            "sun_shading",
            "Ray Fog Sun Shading",
            "Lights",
            true,
            "Clouds and terrain that block the sun also dim its shafts, as they dim volumetric fog's",
        ),
        number(
            "temporal_blend",
            "Ray Fog Responsiveness",
            "Temporal",
            (0.03, 0.5, 0.01),
            0.1,
            "How much of each frame the fog takes: lower is smoother and slower to follow changes",
        ),
        number(
            "flutter",
            "Ray Fog Flutter",
            "Lights",
            (0.0, 0.3, 0.01),
            0.1,
            "How much a slow noise dims the sun's shafts, standing in for leaves that move",
        ),
    ],
};

/// How the march finds whether a light reaches a sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SunVisibility {
    /// Rays where the device has ray queries, else the shadow maps.
    #[default]
    Auto,
    /// The shadow maps, ray queries or not.
    Maps,
}

/// Ray fog's settings in a graph build ([`RAY_FOG`] describes them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayFogSettings {
    pub enabled: bool,
    /// The march's grid is the frame's size over this.
    pub divisor: u32,
    pub steps: u32,
    pub max_distance: f32,
    /// A ceiling over every component's brightness cap; 0 is none.
    pub shaft_cap: f32,
    pub sun_visibility: SunVisibility,
    /// With ray queries, a sun sample the rays leave lit is also compared
    /// against the sun's shadow maps. Without them the march reads the maps
    /// either way.
    pub sun_maps: bool,
    pub local_lights: bool,
    /// A sun is also dimmed by the terrain's sun occlusion and the frame's sun
    /// transmittance (clouds), as the volumetric fog's shafts are.
    pub sun_shading: bool,
    pub temporal_blend: f32,
    pub flutter: f32,
}

impl Default for RayFogSettings {
    fn default() -> Self {
        Self::from_settings(&RAY_FOG.defaults())
    }
}

impl RayFogSettings {
    /// The settings `settings` (of [`RAY_FOG`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &RAY_FOG));
        Self {
            enabled: settings.bool("enabled"),
            divisor: match settings.text("resolution") {
                "half" => 2,
                "third" => 3,
                _ => 4,
            },
            steps: settings.text("steps").parse().unwrap_or(16),
            max_distance: settings.number("max_distance") as f32,
            shaft_cap: settings.number("shaft_cap") as f32,
            sun_visibility: match settings.text("sun_visibility") {
                "maps" => SunVisibility::Maps,
                _ => SunVisibility::Auto,
            },
            sun_maps: settings.bool("sun_maps"),
            local_lights: settings.bool("local_lights"),
            sun_shading: settings.bool("sun_shading"),
            temporal_blend: settings.number("temporal_blend") as f32,
            flutter: settings.number("flutter") as f32,
        }
    }

    /// Whether the march traces rays on a device that does (`ray_queries`) or
    /// does not support them.
    pub fn marches_with_rays(&self, ray_queries: bool) -> bool {
        ray_queries && self.sun_visibility == SunVisibility::Auto
    }

    /// Whether the march samples the shadow maps, so the atlas must exist.
    pub fn reads_maps(&self, ray_queries: bool) -> bool {
        !self.marches_with_rays(ray_queries) || self.sun_maps
    }
}
