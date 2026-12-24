//! Fog as a feature: the volumetric medium, at the frame's media slot. It is
//! published as the frame's integrated medium (`helio_frame_api::media`),
//! which the frame's media composite puts over the scene colour.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::rays::stream::RegisterRayTracer;
use helio_frame_api::{air_light, media, FrameNode, Slot};

use crate::{
    FogSettings, VolumetricFogPass, FOG_ACCUM, FOG_PARAMETERS, GLOBAL_FOG_MEDIA, LOCAL_FOG_MEDIA,
};

/// The scene buffers its medium comes from.
const ROWS: &[&str] = &[GLOBAL_FOG_MEDIA.name(), LOCAL_FOG_MEDIA.name()];

/// Volumetric fog ([`crate`]).
pub struct FogFeature;

impl Feature for FogFeature {
    fn id(&self) -> &'static str {
        "helio.fog"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<VolumetricFogPass>();
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(GLOBAL_FOG_MEDIA);
        registrar.consumes(LOCAL_FOG_MEDIA);
        registrar.consumes(crate::VOLUMETRIC_FOG_SETTINGS);
        registrar.medium_tracer(crate::rays::tracer());
        registrar.node(
            pass_node(
                "volumetric_fog",
                "Fog: Volumetric",
                "Passes: Post",
                "Accumulates volumetric fog lit by the shadowed lights.",
                |build| {
                    let air_light = air_light::request(build, ROWS)?;
                    let settings = build
                        .env
                        .setting::<FogSettings>()
                        .copied()
                        .unwrap_or_default();
                    let pass = if helio_light_api::shadows_traced(build.env) {
                        VolumetricFogPass::traced(build.env.device, build.env.queue)
                    } else {
                        VolumetricFogPass::new(build.env.device)
                    };
                    let mut pass = pass
                        .with_settings(build.env.device, &settings)
                        .with_sun_transmittance(sun_transmittance::current(build.env))
                        .with_air_light(air_light)
                        .with_clock(build.env.shared(crate::rays::FogClock::default).clone());
                    if !helio_light_api::shadows_traced(build.env) {
                        // Untraced, the froxels read the maps out to the fog's distance, against
                        // the sky too. A view row may ask for another distance, which only the
                        // GPU resolves; the project's is what the cascades cover.
                        let demand = build
                            .env
                            .shared(helio_light_api::ShadowAtlasDemand::default);
                        pass =
                            pass.with_media_reach(demand.media_reader(), settings.row.max_distance);
                    }
                    build.graph.add_pass(Box::new(pass));
                    media::publish(
                        build.env,
                        media::MediaResources {
                            grid: FOG_ACCUM,
                            parameters: FOG_PARAMETERS,
                            rows: ROWS,
                        },
                    );
                    Ok(())
                },
            )
            .in_slot(Slot::Media, 0),
        );
    }
}
