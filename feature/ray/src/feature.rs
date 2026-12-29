//! Ray fog as a feature: one node at the frame's media slot, present only while
//! the setting is on. It is a layer of the frame's media
//! (`helio_frame_api::media`), which the media composite puts over the scene
//! colour. With the setting off the graph has no ray fog pass.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{media, wind, FrameNode, Slot};

use crate::{RayFogPass, RayFogSettings, RAY_FOG_GLOBAL, RAY_FOG_VOLUMES};

/// Ray fog ([`crate`]).
pub struct RayFogFeature;

/// Where in the media slot ray fog sits: after the froxel fog (0).
pub const RAY_FOG_ORDER: i32 = 20;

impl Feature for RayFogFeature {
    fn id(&self) -> &'static str {
        "helio.ray_fog"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.swappable::<RayFogPass>();
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(crate::RAY_FOG_GLOBAL_ROWS);
        registrar.consumes(crate::RAY_FOG_VOLUME_ROWS);
        // On non-RT GPUs, ray fog marches sun and local-light shafts against the
        // shadow atlas, so demand it only when hardware ray queries are unavailable.
        // On ray-query GPUs, ray fog traces the frame's meshes and reads the
        // terrain's sun-occlusion pages without forcing the 160 MiB shadow atlas onto the
        // ray tier, unless the project asks for the maps (`sun_maps`, or `sun_visibility`).
        registrar.prepare(std::sync::Arc::new(|env| {
            let settings = env.setting::<RayFogSettings>().copied().unwrap_or_default();
            if settings.enabled
                && settings.reads_maps(helio_feature_api::ray_queries_supported(env))
            {
                let demand = env.shared(helio_light_api::ShadowAtlasDemand::default);
                demand.request();
            }
        }));
        registrar.node(
            pass_node(
                "ray_fog",
                "Fog: Ray Fog",
                "Passes: Post",
                "Adds the light that crosses a fog nothing else sees: shafts and beams, with no extinction.",
                |build| {
                    let settings = build.env.setting::<RayFogSettings>().copied().unwrap_or_default();
                    if !settings.enabled {
                        return Ok(());
                    }
                    // The wisps drift in it.
                    wind::request(build)?;
                    let ray_queries = helio_feature_api::ray_queries_supported(build.env);
                    // The graph publishes a coarse map of the casters traced
                    // instead of drawn into the sun's maps. Rays meet them.
                    let coarse = build
                        .env
                        .shared_existing::<helio_light_api::CoarseSunPublished>()
                        .is_some();
                    let mut pass = if settings.marches_with_rays(ray_queries) {
                        RayFogPass::traced(build.env.device, build.env.queue, settings)
                    } else if coarse {
                        RayFogPass::with_coarse_sun(build.env.device, settings)
                    } else {
                        RayFogPass::new(build.env.device, settings)
                    };
                    if settings.reads_maps(ray_queries) {
                        let demand = build.env.shared(helio_light_api::ShadowAtlasDemand::default);
                        pass = pass.with_media_reach(demand.media_reader());
                    }
                    build.graph.add_pass(Box::new(pass));
                    media::join_layer(
                        build.env,
                        media::LayerRows {
                            rows: &[RAY_FOG_GLOBAL, RAY_FOG_VOLUMES],
                            in_scene_colour: false,
                        },
                    )
                },
            )
            .with_ports::<crate::pass::RayFogPorts>()
            .in_slot(Slot::Media, RAY_FOG_ORDER),
        );
    }
}
