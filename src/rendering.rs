//! What the fog plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::SceneRowsRegistration;
use engine_backend::subsystems::render::RenderFeatureRegistration;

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

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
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
