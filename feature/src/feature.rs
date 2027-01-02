//! Fog as a feature: the volumetric medium, at the frame's media slot. It is
//! published as the frame's integrated medium (`helio_frame_api::media`),
//! which the frame's media composite puts over the scene colour. The media given
//! at points ([`crate::LIVE_MEDIA`]) are a layer of their own, and cast a shadow
//! ([`crate::shadow`]); the global media dim the sun for what is under them
//! ([`crate::haze`]).

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::lighting::sun_transmittance::{self, LOW_MEDIA_ORDER};
use helio_frame_api::rays::stream::RegisterRayTracer;
use helio_frame_api::{air_light, media, shelter, wind, FrameNode, Slot};

use crate::grids::Grids;
use crate::haze::{FogHazePass, FogHazePorts};
use crate::shadow::{FogShadowPass, FogShadowPorts};
use crate::weather::WeatherMaps;
use crate::{FogSettings, VolumetricFogPass, GLOBAL_FOG_MEDIA, LOCAL_FOG_MEDIA};

/// The scene buffers its medium comes from.
const ROWS: &[&str] = &[GLOBAL_FOG_MEDIA.name(), LOCAL_FOG_MEDIA.name()];
/// The one that places the media given at points.
const LIVE_ROWS: &[&str] = &[LOCAL_FOG_MEDIA.name()];

/// Volumetric fog ([`crate`]).
pub struct FogFeature;

impl Feature for FogFeature {
    fn id(&self) -> &'static str {
        "helio.fog"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<VolumetricFogPass>();
        registrar.swappable::<FogShadowPass>();
        registrar.swappable::<FogHazePass>();
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(GLOBAL_FOG_MEDIA);
        registrar.consumes(LOCAL_FOG_MEDIA);
        registrar.consumes(crate::VOLUMETRIC_FOG_SETTINGS);
        registrar.medium_tracer(crate::rays::tracer());
        registrar.prepare(Arc::new(|env| sun_transmittance::casts(env, LIVE_ROWS)));
        registrar.node(
            pass_node(
                "fog_shadow",
                "Fog: Shadow Of Smoke",
                "Passes: Scene Prep",
                "Draws the shadow that simulated smoke casts from the sun.",
                |build| {
                    let maps = sun_transmittance::request(build);
                    let grids = build.env.shared(Grids::default).clone();
                    let pass = FogShadowPass::new(build.env.device, maps, grids);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<FogShadowPorts>()
            .once_per_frame()
            .in_slot(Slot::Prepare, LOW_MEDIA_ORDER + 10),
        );
        registrar.node(
            pass_node(
                "fog_haze",
                "Fog: Sun Under Haze",
                "Passes: Scene Prep",
                "Works out how much of the sun thick haze, dust and mist leave for the ground under them.",
                |build| {
                    let settings = build
                        .env
                        .setting::<FogSettings>()
                        .copied()
                        .unwrap_or_default();
                    // No fog is drawn, so none takes the sun away.
                    if settings.row.enabled == 0 {
                        return Ok(());
                    }
                    let maps = sun_transmittance::request(build);
                    let weather = build.env.shared(WeatherMaps::default).clone();
                    let pass = FogHazePass::new(build.env.device, maps, &settings, weather);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<FogHazePorts>()
            .once_per_frame()
            .in_slot(Slot::Prepare, LOW_MEDIA_ORDER + 20),
        );
        registrar.node(
            pass_node(
                "volumetric_fog",
                "Fog: Volumetric",
                "Passes: Post",
                "Accumulates volumetric fog lit by the shadowed lights.",
                |build| {
                    // Adds whatever fills the air's light, before the pass reads it.
                    air_light::request(build, ROWS)?;
                    wind::request(build)?;
                    // What keeps the haze of rain out is asked only while it rains.
                    let falls = Arc::new(AtomicBool::new(false));
                    shelter::request_while(build, falls.clone())?;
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
                        .with_clock(build.env.shared(crate::rays::FogClock::default).clone())
                        .with_grids(build.env.shared(Grids::default).clone())
                        .with_weather(build.env.shared(WeatherMaps::default).clone())
                        .telling_what_falls(falls);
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
                    media::join_soft(build.env, ROWS);
                    media::join_layer(
                        build.env,
                        media::LayerRows {
                            rows: LIVE_ROWS,
                            in_scene_colour: false,
                        },
                    )
                },
            )
            .with_ports::<crate::FogPorts>()
            .in_slot(Slot::Media, 0),
        );
    }
}
