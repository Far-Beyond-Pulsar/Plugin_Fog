//! What the fog plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::SceneRowsRegistration;
use engine_backend::subsystems::render::{AnimatedContentRegistration, RenderFeatureRegistration};
use fog_component::live::LiveMedia;
use pulsar_world_registry::{ScenePayloadRegistration, SceneSubsystemRegistration};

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

    // Shows the media that other plugins simulate.
    p.add(SceneSubsystemRegistration {
        origin: p.origin(),
        name: LiveMedia::NAME,
        install: |scene| scene.register_subsystem(LiveMedia::default()),
    });
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: helio_pass_volumetric_fog::LIVE_MEDIA.key(),
        publish: fog_component::live::publish_media,
        settling: |_| false,
    });

    // What the weather holds up in the air, by place.
    p.add(ScenePayloadRegistration {
        origin: p.origin(),
        key: helio_pass_volumetric_fog::weather::WEATHER_ROUND.key(),
        publish: fog_component::weather::publish_weather,
        settling: fog_component::weather::is_settling,
    });

    // Ray fog's source rows and the join that places a volume at its owner.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "fog.ray_rows",
        register_columns: fog_component::ray_fog::register_columns,
        derivation: Some(fog_component::ray_fog::derivation),
    });

    // Smoke and drifting wisps move on the frame clock.
    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "fog.global_smoke",
        watch: fog_component::watch_global_fog,
        animated: fog_component::global_smoke_live,
    });
    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "fog.local_smoke",
        watch: fog_component::watch_local_fog,
        animated: fog_component::local_smoke_live,
    });
    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "fog.ray_wisps",
        watch: fog_component::watch_ray_volumes,
        animated: fog_component::wisps_live,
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
    use super::*;
    use fog_component::LocalFogVolumeComponent;
    use fog_component::live::publish_media;
    use glam::DVec3;
    use helio_fog_api::LiveMedium;
    use helio_pass_volumetric_fog::PlacedMedium;
    use pulsar_scene_model::SceneWorldExt as _;
    use pulsar_scene_model::attachments::enabled_components_of;
    use pulsar_scenedb::World;
    use std::sync::Arc;

    #[test]
    fn each_medium_keeps_its_grid_and_a_new_one_takes_a_free_one() {
        let mut world = World::new();
        let medium = LiveMedium {
            edges: [[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [1.0, 0.0, 8.0]],
            side: 8,
            offset: [0; 3],
            blocks: Arc::from([]),
        };
        let mut media = LiveMedia::default();
        let entities = [(); 3].map(|()| {
            world.spawn_bundle((pulsar_scene_model::Transform::default(), medium.clone()))
        });
        media.show(&mut world);
        let grids = |world: &World| -> Vec<(u32, DVec3)> {
            let media = publish_media(world, &mut Vec::new()).expect("there are some");
            let media = media.downcast_ref::<Vec<PlacedMedium>>().unwrap();
            media
                .iter()
                .map(|placed| (placed.grid, placed.position))
                .collect()
        };
        assert_eq!(
            grids(&world)
                .iter()
                .map(|(grid, _)| *grid)
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
        world.despawn_tree(entities[1]);
        media.show(&mut world);
        assert_eq!(grids(&world).len(), 2);
        world.spawn_bundle((pulsar_scene_model::Transform::default(), medium.clone()));
        media.show(&mut world);
        let mut now: Vec<u32> = grids(&world).iter().map(|(grid, _)| *grid).collect();
        now.sort_unstable();
        assert_eq!(now, [1, 2, 3], "the one that is free again");
        let volumes = enabled_components_of::<LocalFogVolumeComponent>(&world, entities[0]);
        assert_eq!(volumes[0].1.size, [72.0, 32.0, 64.0]);
    }
}
