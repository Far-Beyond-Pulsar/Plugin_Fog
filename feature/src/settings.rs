//! Volumetric fog's host settings, described once (as `helio_settings`
//! describes the renderer's). What the fog is made of is its components'.
//!
//! They apply to every view without a settings row of its own: the pass puts
//! them in the view-settings buffer it binds when no producer publishes
//! [`crate::VOLUMETRIC_FOG_SETTINGS`].

use helio_settings::{choice, number, pick, toggle, Group, Resolved};
use helio_settings::{following, quality_preset};

use crate::VolumetricFogSettingsRow;

/// Volumetric fog's quality. A host lists it with its other settings groups.
pub static FOG: Group = Group {
    key: "fog",
    title: "Volumetric Fog",
    description: "How the volumetric fog is computed",
    settings: &[
        toggle(
            "enabled",
            "Volumetric Fog",
            "Fog",
            true,
            "Light the fog media in 3D. Off, no volumetric fog is computed",
        ),
        following(quality_preset!(Text: "standard", "standard", "standard", "high"), pick(
            "quality",
            "Fog Resolution",
            "Quality",
            &[
                choice("standard", "Standard (about 96x54x64)"),
                choice("high", "High (about 192x108x128)"),
            ],
            "standard",
            "The fog volume's resolution: High resolves sharper shafts and edges, at eight times \
             the cells",
        )),
        pick(
            "light_samples",
            "Fog Light Samples",
            "Quality",
            &[
                choice("0", "Automatic"),
                choice("8", "8"),
                choice("16", "16"),
                choice("24", "24"),
                choice("32", "32"),
            ],
            "0",
            "Lights sampled for each fog cell. Automatic: 16 at Standard, 24 at High",
        ),
        number(
            "max_distance",
            "Fog Distance (m)",
            "Range",
            (100.0, 20_000.0, 100.0),
            1000.0,
            "Metres from the eye the fog volume reaches; it grows to hold farther fog volumes",
        ),
        number(
            "light_max_distance",
            "Fog Lighting Distance (m)",
            "Range",
            (100.0, 20_000.0, 100.0),
            1000.0,
            "Metres from the eye that lights are sampled into the fog",
        ),
        toggle(
            "ambient_light",
            "Fog Ambient Light",
            "Lighting",
            true,
            "Light the fog by the light round it from all sides (the frame's air light)",
        ),
        pick(
            "scattering",
            "Fog Scattering",
            "Lighting",
            &[
                choice("multiple", "Multiple, self-shadowed"),
                choice("single", "Single"),
            ],
            "multiple",
            "How the sun and lights scatter in the fog: an estimate of repeated scattering with \
             the fog shading itself, or one scattering with no self-shadow",
        ),
        number(
            "temporal_blend",
            "Fog Responsiveness",
            "Temporal",
            (0.01, 1.0, 0.01),
            0.05,
            "How much of each frame's new samples the fog takes: lower is smoother, and slower \
             to follow changes",
        ),
        number(
            "history_rejection",
            "Fog History Rejection",
            "Temporal",
            (0.05, 1.0, 0.05),
            0.8,
            "The relative change in fog density at which history starts to be discarded: lower \
             reacts sooner to fog appearing or leaving",
        ),
    ],
};

/// Volumetric fog's settings in a graph build ([`FOG`] describes them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FogSettings {
    /// The settings of every view without a row of its own.
    pub row: VolumetricFogSettingsRow,
}

impl Default for FogSettings {
    fn default() -> Self {
        Self {
            row: VolumetricFogSettingsRow::default(),
        }
    }
}

impl FogSettings {
    /// The settings `settings` (of [`FOG`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &FOG));
        let number = |key| settings.number(key) as f32;
        Self {
            row: VolumetricFogSettingsRow {
                enabled: u32::from(settings.bool("enabled")),
                quality: u32::from(settings.text("quality") == "high"),
                light_samples: settings.text("light_samples").parse().unwrap_or(0),
                ambient_off: u32::from(!settings.bool("ambient_light")),
                single_scattering: u32::from(settings.text("scattering") == "single"),
                max_distance: number("max_distance"),
                light_max_distance: number("light_max_distance"),
                temporal_blend: number("temporal_blend"),
                history_rejection: number("history_rejection"),
                ..VolumetricFogSettingsRow::default()
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Kind, Value};

    #[test]
    fn host_defaults_are_the_default_settings() {
        assert_eq!(
            FogSettings::from_settings(&FOG.defaults()),
            FogSettings::default()
        );
    }

    #[test]
    fn every_setting_reaches_the_view_settings_row() {
        for setting in FOG.settings {
            let other = match (setting.kind, &setting.default) {
                (Kind::Toggle, Value::Bool(on)) => Value::Bool(!on),
                (Kind::Number { min, max, .. }, Value::Number(n)) => {
                    Value::Number(if *n == max { min } else { max })
                }
                (Kind::Choice(options), Value::Text(default)) => Value::Text(
                    options
                        .iter()
                        .find(|option| option.value != default)
                        .expect("another choice")
                        .value
                        .into(),
                ),
                _ => panic!("`{}`: a kind this test does not vary", setting.key),
            };
            let changed = FOG.resolve(|key| (key == setting.key).then(|| other.clone()));
            assert_ne!(
                FogSettings::from_settings(&changed),
                FogSettings::default(),
                "`{}` reaches nothing",
                setting.key
            );
        }
    }
}
