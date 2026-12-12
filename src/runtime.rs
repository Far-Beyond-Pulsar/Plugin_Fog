//! What the fog plugin registers for a game (and the editor): every runtime
//! contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::SceneRowsRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use engine_backend::subsystems::render::RenderFeatureRegistration;
use fog_component::{GlobalFogComponent, LocalFogVolumeComponent, RayFogComponent, RayFogVolumeComponent};

/// The volumetric fog settings from the project's `fog` settings.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config
        .with_feature(helio_pass_volumetric_fog::FogSettings::from_settings(
            &project_settings::resolved(&helio_pass_volumetric_fog::FOG),
        ))
        .with_feature(helio_pass_ray_fog::RayFogSettings::from_settings(
            &project_settings::resolved(&helio_pass_ray_fog::RAY_FOG),
        ))
}

/// Everything the plugin registers for a game (and the editor).
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    p.components()
        .class::<GlobalFogComponent>(ClassSpec::default())
        .class::<LocalFogVolumeComponent>(ClassSpec::default())
        .class::<RayFogComponent>(ClassSpec::default())
        .class::<RayFogVolumeComponent>(ClassSpec::default());

    // ── Rendering ───────────────────────────────────────────────────────────

    // The media's source rows and the row join that places a local volume at
    // its owner.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "fog.rows",
        register_columns: fog_component::register_columns,
        derivation: Some(fog_component::derivation),
    });

    // Ray fog's source rows and the join that places a volume at its owner.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "fog.ray_rows",
        register_columns: fog_component::ray_fog::register_columns,
        derivation: Some(fog_component::ray_fog::derivation),
    });

    // The volumetric medium and its composite, configured from the project's
    // `fog` settings.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: fog_component::render_features,
        configure: configure_renderer,
    });

    // The project's `fog` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_volumetric_fog::FOG,
        },
    );

    // The project's `ray_fog` settings group.
    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_ray_fog::RAY_FOG,
        },
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn registers_its_feature() {
        let features =
            engine_backend::subsystems::render::helio_renderer::render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.fog") && features.ids().contains(&"helio.ray_fog"),
            "features: {:?}",
            features.ids()
        );
    }

    /// Every registration of the plugin names this root, so it resolves to
    /// the plugin's id.
    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(
            ours.iter()
                .any(|summary| summary.category == "component.class")
        );
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.fog"),
                "{summary:?}"
            );
        }
    }
}
