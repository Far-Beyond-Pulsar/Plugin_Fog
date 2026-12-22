use glam::{Quat, Vec3};

use crate::reference::*;
use crate::*;

/// `const NAME: u32 = N;` in a shader's source.
fn shader_const(source: &str, name: &str) -> u32 {
    let needle = format!("const {name}: u32 = ");
    let at = source.find(&needle).unwrap_or_else(|| panic!("`{name}` is not declared")) + needle.len();
    let end = source[at..].find(';').unwrap();
    source[at..at + end].trim_end_matches('u').parse().unwrap()
}

#[test]
fn the_shader_bounds_are_the_crates() {
    for (name, value) in [
        ("MAX_GLOBAL_ROWS", MAX_GLOBAL_ROWS),
        ("MAX_VOLUMES", MAX_VOLUMES),
        ("MAX_SCENE_VOLUMES", MAX_SCENE_VOLUMES),
        ("MAX_PIXEL_VOLUMES", MAX_PIXEL_VOLUMES),
        ("MAX_VOLUME_LIGHTS", MAX_VOLUME_LIGHTS),
        ("MAX_SUNS", MAX_SUNS),
        ("MAX_LIGHT_SCAN", MAX_LIGHT_SCAN),
        ("MAX_STEPS", MAX_STEPS),
        ("TAP_BUDGET", TAP_BUDGET),
    ] {
        assert_eq!(shader_const(MARCH_SHADER, name), value, "{name}");
    }
    assert_eq!(shader_const(MARCH_SHADER, "LIGHTS_ALL"), lights::ALL);
    assert_eq!(shader_const(MARCH_SHADER, "LIGHTS_SUN_ONLY"), lights::SUN_ONLY);
    assert_eq!(shader_const(MARCH_SHADER, "LIGHTS_LOCAL_ONLY"), lights::LOCAL_ONLY);
    assert_eq!(shader_const(MARCH_SHADER, "MODE_WISPY"), mode::WISPY);
    assert_eq!(shader_const(MARCH_SHADER, "SHAPE_BOX"), shape::BOX);
}

/// No loop in a ray fog shader is bounded by anything but a constant: every `for`
/// condition compares against an upper-case constant, or is the fixed 3x3 and
/// three-axis loops.
#[test]
fn every_loop_is_bounded_by_a_constant() {
    for (label, source) in [("march", MARCH_SHADER), ("temporal", TEMPORAL_SHADER), ("composite", COMPOSITE_SHADER)] {
        for line in source.lines().filter(|l| l.trim_start().starts_with("for (")) {
            let bound = line.split(';').nth(1).unwrap_or("");
            let constant = bound.split_whitespace().last().unwrap_or("");
            let ok = constant.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_' || c == 'u')
                && !constant.is_empty()
                || constant.trim_end_matches('u').parse::<u32>().is_ok()
                || constant == "1";
            assert!(ok, "{label}: `{}` is bounded by `{constant}`", line.trim());
        }
    }
}

#[test]
fn rows_have_the_documented_sizes() {
    assert_eq!(std::mem::size_of::<RayFogRow>(), 16 * 4);
    assert_eq!(std::mem::size_of::<RayFogVolumeRow>(), 40 * 4);
    assert!(MARCH_SHADER.contains("struct GlobalRow") && MARCH_SHADER.contains("struct VolumeRow"));
}

#[test]
fn the_phase_function_integrates_to_one() {
    for g in [0.0_f32, 0.6, -0.4, 0.9] {
        // Over the sphere: 2 pi * integral of phase(cos) d(cos).
        let n = 20_000;
        let mut sum = 0.0_f64;
        for i in 0..n {
            let c = -1.0 + 2.0 * (i as f32 + 0.5) / n as f32;
            sum += f64::from(hg_phase(c, g)) * 2.0 / f64::from(n);
        }
        let total = sum * 2.0 * std::f64::consts::PI;
        assert!((total - 1.0).abs() < 2e-3, "g {g}: {total}");
    }
}

#[test]
fn the_soft_cap_bounds_and_is_the_identity_for_small_values() {
    let cap = Vec3::new(0.8, 0.5, 0.3);
    for k in [0.001_f32, 0.01, 0.5, 5.0, 1e4, 1e30] {
        let out = soft_cap(Vec3::splat(k), cap);
        assert!(out.cmple(cap).all(), "{k}: {out:?}");
        assert!(out.is_finite());
    }
    let small = soft_cap(Vec3::splat(1e-4), cap);
    assert!((small.x - 1e-4).abs() < 1e-7);
    // Monotone.
    assert!(soft_cap(Vec3::splat(0.2), cap).x < soft_cap(Vec3::splat(0.4), cap).x);
}

#[test]
fn equiangular_sampling_is_unbiased_and_exact_for_the_inverse_square() {
    let (t0, t1, tc, h) = (0.5_f32, 30.0_f32, 12.0_f32, 1.5_f32);
    // The integral of 1 / (h^2 + (t - tc)^2): an arctangent difference.
    let exact = (((t1 - tc) / h).atan() - ((t0 - tc) / h).atan()) / h;
    for n in [4_u32, 8, 16] {
        let mut sum = 0.0;
        for i in 0..n {
            let u = (i as f32 + 0.5) / n as f32;
            let (t, w) = equiangular(t0, t1, tc, h, u, n);
            sum += w / (h * h + (t - tc) * (t - tc));
        }
        assert!((sum - exact).abs() < 1e-3 * exact, "n {n}: {sum} against {exact}");
    }
    // A constant integrand over the segment: its length, within a few percent at 64 steps.
    let n = 64;
    let mut length = 0.0;
    for i in 0..n {
        length += equiangular(t0, t1, tc, h, (i as f32 + 0.5) / n as f32, n).1;
    }
    assert!((length - (t1 - t0)).abs() < 0.05 * (t1 - t0), "{length}");
}

#[test]
fn a_placed_box_and_ellipsoid_give_the_intervals_of_their_shapes() {
    let half = Vec3::new(2.0, 1.0, 1.0);
    let row = RayFogVolumeRow::placed(Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY, half);
    // Along +x from the origin: enters at 8, leaves at 12.
    let (lo, hi) = volume_interval(&row, Vec3::ZERO, Vec3::X, 0.05, 1e3).unwrap();
    assert!((lo - 8.0).abs() < 1e-4 && (hi - 12.0).abs() < 1e-4, "{lo} {hi}");
    // Rotated a quarter turn about y, the long axis points along z.
    let turned = RayFogVolumeRow::placed(Vec3::new(10.0, 0.0, 0.0), Quat::from_rotation_y(std::f32::consts::FRAC_PI_2), half);
    let (lo, hi) = volume_interval(&turned, Vec3::ZERO, Vec3::X, 0.05, 1e3).unwrap();
    assert!((lo - 9.0).abs() < 1e-3 && (hi - 11.0).abs() < 1e-3, "{lo} {hi}");
    // A ray that misses, and a ray clipped by the surface.
    assert!(volume_interval(&row, Vec3::new(0.0, 5.0, 0.0), Vec3::X, 0.05, 1e3).is_none());
    let (lo, hi) = volume_interval(&row, Vec3::ZERO, Vec3::X, 0.05, 9.0).unwrap();
    assert!((lo - 8.0).abs() < 1e-4 && (hi - 9.0).abs() < 1e-4);
    // The ellipsoid with the same half extents: chord along x is 2 * 2.
    let mut ball = row;
    ball.shape = shape::ELLIPSOID;
    let (lo, hi) = volume_interval(&ball, Vec3::ZERO, Vec3::X, 0.05, 1e3).unwrap();
    assert!((lo - 8.0).abs() < 1e-3 && (hi - 12.0).abs() < 1e-3, "{lo} {hi}");
    // A ray from inside starts at the near plane.
    let (lo, _) = volume_interval(&row, Vec3::new(10.0, 0.0, 0.0), Vec3::X, 0.05, 1e3).unwrap();
    assert!((lo - 0.05).abs() < 1e-6);
}

#[test]
fn the_edge_falloff_fades_to_the_boundary() {
    let mut row = RayFogVolumeRow::placed(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(4.0));
    row.tint[3] = 0.5;
    let at = |x: f32| volume_shape(&row, volume_local(&row, Vec3::new(x, 0.0, 0.0)));
    assert_eq!(at(0.0), 1.0);
    assert_eq!(at(1.9), 1.0);
    assert!(at(3.0) > 0.0 && at(3.0) < 1.0);
    assert!(at(3.9) < at(3.0));
    assert_eq!(at(4.0), 0.0);
    assert_eq!(at(9.0), 0.0);
}

#[test]
fn the_noise_tiles_and_is_centred() {
    for i in 0..64 {
        let a = tile_noise([i, 3, 7]);
        assert_eq!(a, tile_noise([i + 64, 3, 7]));
        assert_eq!(a, tile_noise([i, 3 - 64, 7 + 128]));
    }
    let mut sum = 0.0;
    let mut n = 0.0;
    for x in (0..64).step_by(3) {
        for y in (0..64).step_by(3) {
            for z in (0..64).step_by(3) {
                let v = tile_noise([x, y, z]);
                assert!((0.0..=1.0).contains(&v.x) && (0.0..=1.0).contains(&v.y));
                sum += v.x;
                n += 1.0;
            }
        }
    }
    let mean = sum / n;
    assert!((mean - 0.5).abs() < 0.06, "mean {mean}");
    // Deterministic: a known texel never moves.
    assert_eq!(tile_noise([5, 9, 13]), tile_noise([5, 9, 13]));
}

#[test]
fn the_wisp_shape_is_bounded_and_monotone() {
    assert_eq!(wisp_shape(0.0, 2.0), 0.0);
    assert_eq!(wisp_shape(1.0, 2.0), 1.0);
    assert!((wisp_shape(0.5, 2.0) - 0.5).abs() < 1e-6);
    assert!(wisp_shape(0.45, 2.0) < wisp_shape(0.55, 2.0));
}

/// Candela is not lux: a lamp's knee reference falls with the distance of what it
/// lights from it, and stays bounded for a ray through the lamp.
#[test]
fn a_local_lights_reference_is_what_a_surface_takes_where_it_is_seen() {
    let (o, d) = (Vec3::ZERO, Vec3::X);
    let reference = |position: Vec3, range: f32| {
        let span = lit_interval(position, range, Vec3::NEG_Y, None, o, d, 0.05, 1e3).unwrap();
        local_reference(4000.0, position, o, d, span)
    };
    // A short lit chord 10 m off the lamp: about I / d^2.
    let far = reference(Vec3::new(20.0, 10.0, 0.0), 10.1);
    assert!((far - 40.0).abs() < 2.0, "{far}");
    // Through the lamp: the mean over the chord of 50 m, not the lamp's own point.
    let through = reference(Vec3::new(20.0, 0.0, 0.0), 25.0);
    assert!(through < 4000.0 / 100.0, "{through}");
    // Out of range: nothing.
    assert!(lit_interval(Vec3::new(0.0, 50.0, 0.0), 10.0, Vec3::NEG_Y, None, o, d, 0.05, 1e3).is_none());
}

/// The interval a spot lights is where its cone's test passes.
#[test]
fn a_spots_lit_interval_matches_its_cone() {
    let position = Vec3::new(10.0, 8.0, 1.0);
    let range = 30.0;
    let outer = 32.0_f32.to_radians().cos();
    for axis in [Vec3::NEG_Y, Vec3::X, Vec3::NEG_X, Vec3::new(0.4, -0.9, 0.1).normalize()] {
        for d in [Vec3::X, Vec3::new(1.0, 0.8, 0.1).normalize(), Vec3::new(0.3, 1.0, 0.0).normalize()] {
            let span = lit_interval(position, range, axis, Some(outer), Vec3::ZERO, d, 0.0, 100.0);
            for i in 0..2000 {
                let t = i as f32 * 0.05 + 0.011;
                let q = d * t - position;
                let inside = q.length() <= range && q.normalize().dot(axis) >= outer;
                let listed = span.is_some_and(|(lo, hi)| t >= lo && t <= hi);
                let edge = span.is_some_and(|(lo, hi)| (t - lo).abs() < 0.02 || (t - hi).abs() < 0.02);
                assert!(inside == listed || edge, "axis {axis}, ray {d}, t {t}: {span:?}");
            }
        }
    }
}

#[test]
fn the_wisps_move_with_the_wind_they_follow() {
    let mut row = RayFogVolumeRow::default();
    row.wisp = [2.0, 0.4, 5.0, 0.6];
    row.drift = [0.0, 0.0, 0.0, 0.5];
    let wind = Vec3::new(3.0, 0.0, 0.0);
    // What the pattern shows at m at time 0 it shows 0.5 * 3 m/s downwind a second later.
    let at = |m: Vec3, t: f32| m / row.wisp[0] - wisp_offset(&row, wind, t);
    let m = Vec3::new(1.0, 2.0, 3.0);
    assert!((at(m, 0.0) - at(m + wind * 0.5, 1.0)).length() < 1e-5);
    row.drift[3] = 0.0;
    assert_eq!(wisp_offset(&row, wind, 1.0), Vec3::ZERO);
    assert!(MARCH_SHADER.contains("level_wind[0].direction_speed"));
}

#[test]
fn the_grid_follows_the_resolution() {
    assert_eq!(grid_size([2760, 1220], 4), [690, 305]);
    assert_eq!(grid_size([1281, 721], 4), [321, 181]);
    assert_eq!(grid_size([1, 1], 4), [1, 1]);
}

fn validates(source: &str, snippets: &[helio_core::shader::ShaderSnippet]) {
    let resolved = helio_core::shader::resolve_with(source, snippets);
    let resolved = resolved.as_ref();
    let module = naga::front::wgsl::parse_str(resolved)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(resolved)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(resolved)));
}

#[test]
fn the_shaders_validate() {
    validates(
        MARCH_SHADER,
        &[
            helio_light_api::LIGHT_LIST_SNIPPET,
            helio_light_api::SHADOW_ATLAS_SNIPPET,
            helio_light_api::SHADOW_LOOKUP_SNIPPET,
            helio_light_api::SHADOW_VISIBILITY_SNIPPET,
            helio_foliage_api::WIND_SNIPPET,
        ],
    );
    validates(TEMPORAL_SHADER, &[]);
    validates(NOISE_SHADER, &[]);
    validates(COMPOSITE_SHADER, &[]);
}

#[test]
fn the_rt_march_shaders_validate() {
    use helio_mats::{MaterialBindingConfig, MaterialBindingMode};
    for (mode, max_textures) in [
        (MaterialBindingMode::BindingArray, 256),
        (MaterialBindingMode::Expanded, 16),
    ] {
        let binding = MaterialBindingConfig { mode, max_textures };
        for sun_maps in [false, true] {
            validates(
                &crate::pass::march_rt_source(Some(binding), sun_maps),
                &crate::RayFogPass::march_rt_snippets(sun_maps),
            );
        }
    }
    for sun_maps in [false, true] {
        validates(
            &crate::pass::march_rt_source(None, sun_maps),
            &crate::RayFogPass::march_rt_snippets(sun_maps),
        );
    }
}

/// Casters outside the acceleration structure (stored foliage) reach the ray
/// tier's fog only through the sun's maps: off by default, and when on, a sun
/// sample is compared against them after the rays, never instead of them.
#[test]
fn the_ray_tier_reads_the_sun_maps_only_when_asked() {
    assert!(!crate::RayFogSettings::default().sun_maps);
    let binding = helio_mats::MaterialBindingConfig {
        mode: helio_mats::MaterialBindingMode::Expanded,
        max_textures: 16,
    };
    let off = crate::pass::march_rt_source(Some(binding), false);
    assert!(!off.contains("shadow_atlas"));
    assert!(!off.contains("sun_map_visibility"));
    let on = crate::pass::march_rt_source(Some(binding), true);
    let blocked = on.find("ray_fog_blocked(p, dir, t_max)").expect("the ray");
    let maps = on.find("lit * sun_map_visibility(light, p)").expect("the maps");
    assert!(blocked < maps);
    assert!(on.contains("fn sun_map_visibility(light: GpuLight, p: vec3<f32>) -> f32"));
    assert!(on.contains("shadow_map_lit(shadow_atlas, static_shadow_atlas"));
}

/// The ray query alpha-tests the cut-outs by the meshes' own test, under a
/// candidate bound that leaves room for every cut-out the test allows, and a
/// scene's opaque triangles are never candidates of it.
#[test]
fn the_ray_tier_tests_cut_outs_within_a_constant_bound() {
    let cut_outs = shader_const(helio_mesh_api::RAY_CUT_OUT_SNIPPET.source, "MAX_CUT_OUTS");
    let candidates = shader_const(crate::pass::RAYS_SHADER, "RAY_FOG_CANDIDATES");
    assert!(
        candidates >= cut_outs,
        "{candidates} candidates, {cut_outs} cut-outs"
    );
    assert!(crate::pass::RAYS_SHADER.contains("candidates >= RAY_FOG_CANDIDATES"));
    assert!(crate::pass::RAYS_SHADER.contains("cut_out_shadow(hit"));
    let source = crate::pass::march_rt_source(
        Some(helio_mats::MaterialBindingConfig {
            mode: helio_mats::MaterialBindingMode::Expanded,
            max_textures: 16,
        }),
        false,
    );
    assert!(source.contains("ray_fog_blocked(p, dir, t_max)"));
    assert!(!source.contains("while rayQueryProceed(&rq) {}"));
    // No flag that would make opaque triangles candidates (they would be read).
    assert!(crate::pass::RAYS_SHADER.contains("RayDesc(0x04u,"));
}

#[test]
fn the_default_rows_are_off_the_picture_until_a_component_says_otherwise() {
    // An unauthored global row is zeroed: inactive, nothing marched.
    let zero: RayFogRow = bytemuck::Zeroable::zeroed();
    assert_eq!(zero.active, 0);
    let volume: RayFogVolumeRow = bytemuck::Zeroable::zeroed();
    assert_eq!(volume.enabled, 0);
}

#[test]
fn the_quality_bias_scales_a_volumes_steps() {
    // Unset and 1 are today's steps.
    for steps in [6, 8, 16] {
        assert_eq!(volume_steps(steps, 0.0), steps);
        assert_eq!(volume_steps(steps, 1.0), steps);
    }
    assert_eq!(volume_steps(8, 0.5), 4);
    assert_eq!(volume_steps(16, 2.0), MAX_STEPS);
    assert_eq!(volume_steps(16, 9.0), MAX_STEPS);
    assert_eq!(volume_steps(16, 0.01), 8);
    assert!(MARCH_SHADER.contains("volume_steps(vol_steps, row.quality.x)"));
}

#[test]
fn a_preset_is_data_its_settings_follow() {
    use helio_settings::{Value, HostValues};
    let groups = [&RAY_FOG];
    let resolve = |stored: &[(&str, &str)]| {
        let stored = |_: &str, key: &str| {
            stored.iter().find(|(k, _)| *k == key).map(|(_, v)| Value::Text(v.to_string().into()))
        };
        let values = HostValues { groups: &groups, stored: &stored };
        assert_eq!(values.faults(), Vec::<String>::new());
        RayFogSettings::from_settings(&values.resolve(&RAY_FOG))
    };
    // Nothing stored: what the engine had before there were presets.
    let default = RayFogSettings::default();
    assert_eq!((default.divisor, default.steps, default.shaft_cap), (4, 16, 0.0));
    assert_eq!(default.sun_visibility, SunVisibility::Auto);
    assert_eq!(resolve(&[]), default);
    // A project's own values stay its own until it picks a preset.
    let own = resolve(&[("resolution", "half"), ("steps", "32")]);
    assert_eq!((own.divisor, own.steps), (2, 32));
    for (preset, divisor, steps) in [("low", 4, 8), ("medium", 4, 16), ("high", 3, 24)] {
        let s = resolve(&[("preset", preset), ("resolution", "half"), ("steps", "32")]);
        assert_eq!((s.divisor, s.steps), (divisor, steps), "{preset}");
    }
}

#[test]
fn sun_visibility_decides_between_rays_and_maps() {
    let auto = RayFogSettings::default();
    assert!(auto.marches_with_rays(true) && !auto.reads_maps(true));
    assert!(!auto.marches_with_rays(false) && auto.reads_maps(false));
    let with_maps = RayFogSettings { sun_maps: true, ..auto };
    assert!(with_maps.marches_with_rays(true) && with_maps.reads_maps(true));
    let maps = RayFogSettings { sun_visibility: SunVisibility::Maps, ..auto };
    assert!(!maps.marches_with_rays(true) && maps.reads_maps(true));
}

#[test]
fn dropped_volumes_are_reported() {
    use crate::pass::volume_warning;
    assert_eq!(volume_warning(0, false), None);
    let over = volume_warning(12, false).expect("reported");
    assert!(over.starts_with("WARNING:") && over.contains("12") && over.contains("nearest"), "{over}");
    assert!(volume_warning(0, true).expect("reported").contains("1024"));
    assert!(volume_warning(3, true).unwrap().contains("1024"));
}

#[test]
fn non_finite_pixels_are_reported() {
    use crate::pass::nonfinite_warning;
    assert_eq!(nonfinite_warning(0), None);
    let line = nonfinite_warning(12).expect("reported");
    assert!(line.starts_with("WARNING:") && line.contains("12"), "{line}");
}

#[test]
fn the_resolved_buffer_is_the_shaders_struct() {
    let module = naga::front::wgsl::parse_str(
        helio_core::shader::resolve_with(MARCH_SHADER, &crate::RayFogPass::march_snippets()).as_ref(),
    )
    .unwrap();
    let size = module
        .types
        .iter()
        .find_map(|(_, ty)| match ty.inner {
            naga::TypeInner::Struct { span, .. } if ty.name.as_deref() == Some("Resolved") => Some(span),
            _ => None,
        })
        .expect("Resolved");
    assert_eq!(u64::from(size), crate::pass::RESOLVED_BYTES);
}
