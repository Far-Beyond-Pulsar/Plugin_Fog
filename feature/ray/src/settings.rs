//! Ray fog's host settings, described once (`helio_settings`). What the fog is
//! made of (density, colour, volumes) is its components'; these are how it is
//! computed. Off, the graph has no ray fog node at all.

use helio_settings::{choice, number, pick, toggle, Group, Resolved};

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
        pick(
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
        ),
        pick(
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
        ),
        number(
            "max_distance",
            "Ray Fog Distance (m)",
            "Range",
            (20.0, 500.0, 10.0),
            120.0,
            "Farthest distance any ray fog is marched, whatever a component asks for",
        ),
        toggle(
            "sun_maps",
            "Ray Fog Sun Maps",
            "Lights",
            false,
            "With ray queries, also read the sun's shadow maps, for casters the rays do not reach \
             (stored foliage). Builds the shadow atlas: up to the shadow memory budget, plus its passes",
        ),
        toggle(
            "local_lights",
            "Ray Fog Local Lights",
            "Lights",
            true,
            "Point and spot lights light the ray fog in local volumes",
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

/// Ray fog's settings in a graph build ([`RAY_FOG`] describes them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayFogSettings {
    pub enabled: bool,
    /// The march's grid is the frame's size over this.
    pub divisor: u32,
    pub steps: u32,
    pub max_distance: f32,
    /// With ray queries, a sun sample the rays leave lit is also compared
    /// against the sun's shadow maps. Without them the march reads the maps
    /// either way.
    pub sun_maps: bool,
    pub local_lights: bool,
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
            sun_maps: settings.bool("sun_maps"),
            local_lights: settings.bool("local_lights"),
            temporal_blend: settings.number("temporal_blend") as f32,
            flutter: settings.number("flutter") as f32,
        }
    }
}
