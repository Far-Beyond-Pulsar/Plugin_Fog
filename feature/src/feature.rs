//! Fog as a feature: the volumetric medium and its composite over the scene
//! colour, at the frame's media slot. The medium is published as the frame's
//! participating media (`helio_frame_api::media`); the composite advances
//! the colour chain to the fogged colour, which is its input's view when no
//! fog is possible (`color::advance_aliasing`).

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::lighting::sun_transmittance;
use helio_frame_api::{color, media, FrameNode, Slot};

use crate::{
    FogCompositePass, FogSettings, VolumetricFogPass, FOGGED_HDR, FOG_ACCUM, FOG_PARAMETERS,
};

/// Volumetric fog ([`crate`]).
pub struct FogFeature;

impl Feature for FogFeature {
    fn id(&self) -> &'static str {
        "helio.fog"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<VolumetricFogPass>();
        registrar.swappable::<FogCompositePass>();
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(crate::GLOBAL_FOG_MEDIA);
        registrar.consumes(crate::LOCAL_FOG_MEDIA);
        registrar.consumes(crate::VOLUMETRIC_FOG_SETTINGS);
        registrar.node(
            pass_node(
                "volumetric_fog",
                "Fog: Volumetric",
                "Passes: Post",
                "Accumulates volumetric fog lit by the shadowed lights.",
                |build| {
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
                    let pass = pass
                        .with_settings(build.env.device, &settings)
                        .with_sun_transmittance(sun_transmittance::current(build.env));
                    build.graph.add_pass(Box::new(pass));
                    media::publish(
                        build.env,
                        media::MediaResources {
                            grid: FOG_ACCUM,
                            parameters: FOG_PARAMETERS,
                        },
                    );
                    Ok(())
                },
            )
            .in_slot(Slot::Media, 0),
        );

        registrar.node(
            pass_node(
                "fog_composite",
                "Fog: Composite",
                "Passes: Post",
                "Composites the fog over the scene colour into the fogged colour.",
                |build| {
                    let input = color::current(build.env);
                    // Untraced, the froxels read the maps out to the fog's distance, against
                    // the sky too. A view row may ask for another distance, which
                    // only the GPU resolves; the project's is what the cascades cover.
                    let distance = build
                        .env
                        .setting::<FogSettings>()
                        .copied()
                        .unwrap_or_default()
                        .row
                        .max_distance;
                    let mut pass =
                        FogCompositePass::with_format(build.env.device, build.env.scene_format())
                            .with_color_input(input);
                    if !helio_light_api::shadows_traced(build.env) {
                        let demand = build
                            .env
                            .shared(helio_light_api::ShadowAtlasDemand::default);
                        pass = pass.with_media_reach(demand.media_reader(), distance);
                    }
                    build.graph.add_pass(Box::new(pass));
                    color::advance_aliasing(build.env, FOGGED_HDR, input);
                    Ok(())
                },
            )
            .in_slot(Slot::Media, 10),
        );
    }
}
