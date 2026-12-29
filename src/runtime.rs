//! What the fog plugin registers for a game (and the editor): every runtime
//! contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use fog_component::{
    GlobalFogComponent, LocalFogVolumeComponent, RayFogComponent, RayFogVolumeComponent,
};

/// Makes the global fog that of the weather, in the editor too.
#[cfg(feature = "gpu")]
const WEATHER: pulsar_world_registry::System = pulsar_world_registry::System::new(
    "pulsar.fog.weather",
    fog_component::weather::follow_weather,
)
.after(&[
    pulsar_world_registry::systems::COMPONENTS,
    "pulsar.sky.clouds",
])
.while_editing(fog_component::weather::is_settling);

/// Everything the plugin registers for a game (and the editor).
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Component classes ───────────────────────────────────────────────────

    p.components()
        .class::<GlobalFogComponent>(ClassSpec {
            #[cfg(feature = "gpu")]
            systems: &[WEATHER],
            ..ClassSpec::default()
        })
        .class::<LocalFogVolumeComponent>(ClassSpec::default())
        .class::<RayFogComponent>(ClassSpec::default())
        .class::<RayFogVolumeComponent>(ClassSpec::default());

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu")]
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
