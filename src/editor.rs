//! What the fog plugin registers for the editor (the `editor` feature): its
//! environment mixer entries and its ray fog volumes' viewport wireframes.

use engine_backend::subsystems::render::EditorLinesRegistration;
use fog_editor::{labels, level_editor};
use ui_level_editor::extend::{CreateEntry, EnvironmentListing};

/// Everything the plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Viewport ────────────────────────────────────────────────────────────

    p.add(EditorLinesRegistration {
        origin: p.origin(),
        name: "fog.ray_volume_guides",
        new: |_| Box::new(fog_editor::volume_guides::VolumeGuides::default()),
    });

    // ── Environment mixer ───────────────────────────────────────────────────

    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_global_fog",
        menu_label: None,
        environment_label: Some(labels::global_fog),
        quick_add: None,
        offered: None,
        order: 410,
        create: level_editor::add_global_fog,
    });

    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: "GlobalFogComponent",
        label: labels::global_fog,
        order: 10,
        create_entry: Some("environment_global_fog"),
    });

    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_local_fog_volume",
        menu_label: None,
        environment_label: Some(labels::local_fog_volume),
        quick_add: None,
        offered: None,
        order: 420,
        create: level_editor::add_local_fog_volume,
    });

    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: "LocalFogVolumeComponent",
        label: labels::local_fog_volume,
        order: 20,
        create_entry: Some("environment_local_fog_volume"),
    });

    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_ray_fog",
        menu_label: None,
        environment_label: Some(labels::ray_fog),
        quick_add: None,
        offered: None,
        order: 430,
        create: level_editor::add_ray_fog,
    });

    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: "RayFogComponent",
        label: labels::ray_fog,
        order: 30,
        create_entry: Some("environment_ray_fog"),
    });

    p.add(CreateEntry {
        origin: p.origin(),
        id: "environment_ray_fog_volume",
        menu_label: None,
        environment_label: Some(labels::ray_fog_volume),
        quick_add: None,
        offered: None,
        order: 440,
        create: level_editor::add_ray_fog_volume,
    });

    p.add(EnvironmentListing {
        origin: p.origin(),
        class_name: "RayFogVolumeComponent",
        label: labels::ray_fog_volume,
        order: 45,
        create_entry: Some("environment_ray_fog_volume"),
    });
}
