//! Headless ray fog probe: a canopy of plates over a ground plane, a sun and a spot
//! light, rendered with ray fog off and on. Writes PNGs and prints `[stats]` lines
//! the regression suite and the report read.
//!
//! Environment: `OUT` (directory, default `.`), `W`/`H` (default 1280x720),
//! `CASE` = `canopy` (global ray fog under the sun), `local` (a volume around the spot
//! light), `wispy` (the same volume in wisp mode), `empty` (ray fog on, no component),
//! `stress` (200 small volumes, more than a view marches). `BURST=1` (with `local`)
//! then flickers the spot light, ends with it off and prints what is left of the beam
//! one frame later (`ray_fog_burst_ghost`, a share of the lit mean).
//! `RF=0` renders with the setting off, `NOFEATURE=1` without the feature at all,
//! `DEBUG` = a debug mode (400..404), `FRAMES` (default 30).
#![allow(clippy::too_many_arguments)]

#[allow(dead_code)]
mod common;

use common::*;
use glam::{Mat4, Quat, Vec3};
use helio::{Camera, Renderer, RendererBuilder, RendererConfig};
use helio_pass_ray_fog::host_rows::{RayFogComponent, RayFogVolumeComponent};
use helio_pass_ray_fog::{RayFogRow, RayFogSettings, RayFogVolumeRow};
use pulsar_scenedb::SceneDb;
use std::sync::Arc;

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0")
}

struct Built {
    scene_db: SceneDb,
    renderer: Renderer,
    spot: Option<(pulsar_scenedb::Entity, helio_light_api::GpuLight)>,
}

/// The canopy: plates with gaps at a few heights and angles stand in for leaf cut-outs,
/// over a ground plane; a spot light hangs under it.
fn build(
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    size: (u32, u32),
    case: &str,
    rf: bool,
    feature: bool,
) -> Built {
    let mut config = RendererConfig::new(size.0, size.1, wgpu::TextureFormat::Rgba8UnormSrgb)
        .with_render_scale(1.0)
        .with_feature(RayFogSettings {
            enabled: rf,
            flutter: env_f32("FLUTTER", 0.0),
            sun_maps: env_u32("SUN_MAPS", 0) != 0,
            steps: env_u32("STEPS", 16),
            divisor: env_u32("DIV", 4),
            ..Default::default()
        });
    config.debug_mode = env_u32("DEBUG", 0);
    let mut scene_db = new_scene_db_with_gpu_mirror(&device, &queue);
    let graph_scene_db = scene_db_handle(&scene_db);
    // Keep the probe focused on direct lighting and ray fog ("over a dark
    // picture, light only"): GI's radiance-cache atomic slot allocation varies
    // by 1 LSB across separate renderer runs, which would break
    // `ray_fog_off_identical`'s exact pixel-equality check.
    let mut set = helio_feature_api::FeatureSet::new()
        .with(helio_pass_volumetric_fog::FogFeature)
        .with(helio_pass_post_volumes::PostVolumesFeature)
        .with(helio_pass_sky::SkyFeature);
    if feature {
        set = set.with(helio_pass_ray_fog::RayFogFeature);
    }
    let preset = helio_mesh_host::presets::with(helio_presets::Preset::Deferred, &set);
    let renderer = RendererBuilder::new(config.clone(), graph_scene_db)
        .with_external_device()
        .with_graph(preset)
        .build(
            device,
            queue,
            config.width,
            config.height,
            config.surface_format,
        );

    let world = &mut scene_db.world;
    let to_sun = Vec3::new(0.35, 0.9, 0.25).normalize();
    let sun = volumetric_light(
        directional_light([-to_sun.x, -to_sun.y, -to_sun.z], [1.0, 0.92, 0.78], 6.0),
        SHADOW_BASES[0],
    );
    spawn_light(world, sun);

    let local = matches!(case, "local" | "wispy");
    let mut lamp = None;
    if local || case == "stress" {
        let mut spot = common::directional_light([0.0, -1.0, 0.0], [1.0, 0.85, 0.6], 4000.0);
        spot.light_type = helio_light_api::LightType::Spot as u32;
        spot.position_range = [0.0, 6.0, 0.0, 14.0];
        spot.direction_outer[3] = 0.82;
        spot.inner_angle = 0.93;
        spot.shadow_index = SHADOW_BASES[1];
        spot.god_rays_enabled = 1;
        lamp = Some((spawn_light(world, spot), spot));
    }

    if matches!(case, "canopy") && !env_flag("QUIET") {
        let e = world.spawn();
        world.insert(
            e,
            RayFogComponent::from(RayFogRow {
                enabled: 1,
                active: 1,
                view_id: u32::MAX,
                density: env_f32("DENSITY", 0.1),
                height_falloff: env_f32("FALLOFF", 0.5),
                ..Default::default()
            }),
        );
    }
    if local {
        let mut row = RayFogVolumeRow::placed(
            Vec3::new(0.0, 3.5, 0.0),
            Quat::IDENTITY,
            Vec3::new(5.0, 3.5, 5.0),
        );
        row.enabled = 1;
        row.mode = u32::from(case == "wispy");
        row.lights = helio_pass_ray_fog::lights::LOCAL_ONLY;
        // Still wisps unless asked: the time is the wall clock's, and a regression image must repeat.
        row.wisp[1] = env_f32("VSPEED", 0.0);
        row.density = env_f32("VDENSITY", 0.12);
        let e = world.spawn();
        world.insert(e, RayFogVolumeComponent::from(row));
    }
    if case == "stress" {
        // 200 small volumes in front of the camera and around the lamp's beam.
        for i in 0..200 {
            let at = Vec3::new(
                (i % 10) as f32 * 1.4 - 6.3,
                1.5 + (i % 3) as f32,
                8.0 - (i / 10) as f32 * 1.2,
            );
            let mut row = RayFogVolumeRow::placed(at, Quat::IDENTITY, Vec3::splat(0.6));
            row.lights = helio_pass_ray_fog::lights::LOCAL_ONLY;
            let e = world.spawn();
            world.insert(e, RayFogVolumeComponent::from(row));
        }
    }
    let ground_mat = spawn_material(
        world,
        make_material([0.35, 0.33, 0.28, 1.0], 0.9, 0.0, [0.0; 3], 0.0),
    );
    let leaf_mat = spawn_material(
        world,
        make_material([0.12, 0.3, 0.08, 1.0], 0.8, 0.0, [0.0; 3], 0.0),
    );
    let ground = spawn_mesh(world, plane_mesh([0.0, 0.0, 0.0], 60.0));
    let _ = spawn_object(world, ground, ground_mat, Mat4::IDENTITY, 60.0);

    let plate = spawn_mesh(world, box_mesh([0.0; 3], [0.8, 0.03, 0.6]));
    let mut seed = 7u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    for ix in -14..=14 {
        for iz in -14..=14 {
            // Gaps: a third of the cells have no plate, the rest are tilted and jittered.
            if rnd() < env_f32("SKIP", 0.55)
                || matches!(case, "local" | "wispy" | "stress")
                || env_flag("NOPLATES")
            {
                continue;
            }
            let pos = Vec3::new(
                ix as f32 * 1.6 + rnd() * 0.5,
                9.0 + rnd() * 3.0,
                iz as f32 * 1.6 + rnd() * 0.5,
            );
            let rot = Quat::from_euler(
                glam::EulerRot::YXZ,
                rnd() * std::f32::consts::TAU,
                (rnd() - 0.5) * 0.8,
                (rnd() - 0.5) * 0.8,
            );
            let _ = spawn_object(
                world,
                plate,
                leaf_mat,
                Mat4::from_rotation_translation(rot, pos),
                1.2,
            );
        }
    }

    Built {
        scene_db,
        renderer,
        spot: lamp,
    }
}

fn main() {
    let out = std::env::var("OUT").unwrap_or_else(|_| ".".into());
    let size = (env_u32("W", 1280), env_u32("H", 720));
    let frames = env_u32("FRAMES", 30);
    let case = std::env::var("CASE").unwrap_or_else(|_| "canopy".into());
    let (device, queue) = headless_gpu();
    // `LOOKUP`: from under the canopy toward the sun, through the gaps.
    let (eye, look) = if matches!(case.as_str(), "local" | "wispy" | "stress") {
        (Vec3::new(2.0, 2.4, 14.0), Vec3::new(-0.1, 0.05, -1.0))
    } else if env_flag("LOOKUP") {
        (
            Vec3::new(-1.0, 1.6, 4.0),
            Vec3::new(0.35, 0.9, 0.25).normalize(),
        )
    } else {
        (Vec3::new(-2.0, 1.6, 6.0), Vec3::new(0.1, 0.2, -1.0))
    };
    let camera = Camera::perspective_look_at(
        eye,
        eye + look,
        Vec3::Y,
        std::f32::consts::FRAC_PI_4,
        size.0 as f32 / size.1 as f32,
        0.1,
        500.0,
    );
    std::fs::create_dir_all(&out).ok();
    if env_flag("IDENTICAL") {
        // The feature absent against the feature present with the setting off (`QUIET`: on, with no
        // ray fog in the world): one picture.
        let quiet = env_flag("QUIET");
        let a = format!("{out}/a.png");
        let b = format!("{out}/b.png");
        for (path, feature) in [(&a, false), (&b, true)] {
            let mut built = build(
                device.clone(),
                queue.clone(),
                size,
                &case,
                quiet && feature,
                feature,
            );
            capture_png(
                &built.scene_db,
                &mut built.renderer,
                &device,
                &queue,
                &camera,
                size,
                frames,
                path,
            );
        }
        let same = image::open(&a).unwrap().to_rgba8().as_raw()
            == image::open(&b).unwrap().to_rgba8().as_raw();
        println!("[stats] ray_fog_off_identical {}", u32::from(same));
        return;
    }
    let rf = !env_flag("OFF") && std::env::var("RF").map(|v| v != "0").unwrap_or(true);
    let mut built = build(
        device.clone(),
        queue.clone(),
        size,
        &case,
        rf,
        !env_flag("NOFEATURE"),
    );
    let start = std::time::Instant::now();
    let mean = capture_png(
        &built.scene_db,
        &mut built.renderer,
        &device,
        &queue,
        &camera,
        size,
        frames,
        &format!("{out}/f.png"),
    );
    let ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
    println!("[stats] ray_fog_mean {mean:.3}");
    println!("[stats] ray_fog_frame_ms {ms:.3}");
    // The renderer's per-pass GPU times of the last frame that came back.
    let snapshot = built.renderer.timing_snapshot();
    let mut passes: Vec<(&str, f32)> = snapshot
        .passes
        .iter()
        .filter_map(|p| p.gpu_ms.map(|ms| (p.name, ms as f32)))
        .collect();
    let ray: f32 = passes
        .iter()
        .filter(|(n, _)| n.contains("RayFog"))
        .map(|(_, ms)| ms)
        .sum();
    let total: f32 = passes.iter().map(|(_, ms)| ms).sum();
    println!("[stats] ray_fog_gpu_ms {ray:.4}");
    println!("[stats] ray_fog_gpu_total_ms {total:.4}");
    let graph: f32 = passes
        .iter()
        .filter(|(n, _)| *n == "__graph_graphics")
        .map(|(_, ms)| ms)
        .sum();
    println!("[stats] ray_fog_gpu_graph_ms {graph:.4}");
    passes.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, ms) in passes.iter().take(14) {
        println!("[timings] {name} {ms:.4}");
    }
    if let Some(pass) = built.renderer.offered(helio_pass_ray_fog::RAY_FOG_PROBE) {
        println!(
            "[stats] ray_fog_resolved {:?}",
            pass.capture_resolved(&device, &queue)
        );
        if let Some((_, px)) = pass.capture_scatter(&device, &queue) {
            let sum: f64 = px.iter().map(|p| f64::from(p[0] + p[1] + p[2]) / 3.0).sum();
            let max = px
                .iter()
                .map(|p| p[0].max(p[1]).max(p[2]))
                .fold(0.0_f32, f32::max);
            println!("[stats] ray_fog_scatter_mean {:.5}", sum / px.len() as f64);
            println!("[stats] ray_fog_scatter_max {max:.5}");
            println!(
                "[stats] ray_fog_nonfinite {}",
                px.iter()
                    .filter(|p| p.iter().any(|v| !v.is_finite()))
                    .count()
            );
        }
    }
    if let (true, Some((entity, lit))) = (env_flag("BURST"), built.spot) {
        let before = scatter_mean(&mut built, &device, &queue);
        let mut off = lit;
        off.color_intensity[3] = 0.0;
        let burst = format!("{out}/burst.png");
        // Eight flickering frames, then one with the lamp off.
        for frame in 0..9 {
            let light = if frame < 8 && frame % 2 == 1 {
                lit
            } else {
                off
            };
            common::update_light(&mut built.scene_db.world, entity, light);
            capture_png(
                &built.scene_db,
                &mut built.renderer,
                &device,
                &queue,
                &camera,
                size,
                1,
                &burst,
            );
        }
        let after = scatter_mean(&mut built, &device, &queue);
        println!("[stats] ray_fog_burst_lit {before:.5}");
        println!(
            "[stats] ray_fog_burst_ghost {:.5}",
            after / before.max(1e-9)
        );
    }
}

/// The mean of the fog the last frame left (after its temporal step).
fn scatter_mean(built: &mut Built, device: &wgpu::Device, queue: &wgpu::Queue) -> f64 {
    let pass = built
        .renderer
        .offered(helio_pass_ray_fog::RAY_FOG_PROBE)
        .expect("ray fog pass");
    let (_, px) = pass.capture_scatter(device, queue).expect("scatter");
    px.iter()
        .map(|p| f64::from(p[0] + p[1] + p[2]) / 3.0)
        .sum::<f64>()
        / px.len() as f64
}
