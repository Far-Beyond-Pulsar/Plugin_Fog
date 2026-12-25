//! The ray fog entries the editor offers, without a window (Plugin_Fog#19): each creates its object
//! with the component's defaults, a field edit is one undo step that reaches the live component, and
//! both survive saving and loading the level.

#![cfg(feature = "editor")]

// The plugin as a game links it: its root, with every registration.
use fog_plugin as _;

use ui_level_editor::LevelEditorState;
use ui_level_editor::commands::{SceneCommand, execute_command};
use ui_level_editor::scene_edit::{components::get_components, level_io};

/// A numeric field of the object's only component.
fn field(state: &LevelEditorState, id: &str, name: &str) -> f64 {
    let components = get_components(&state.scene.world(), id);
    assert_eq!(components.len(), 1, "{id}");
    components[0].data[name]
        .as_f64()
        .unwrap_or_else(|| panic!("{name}: {:?}", components[0].data))
}

#[test]
#[allow(clippy::disallowed_methods)] // A level file outside any project.
fn ray_fog_entries_create_defaults_edit_live_and_survive_a_save() {
    for (entry, class) in [
        ("environment_ray_fog", "RayFogComponent"),
        ("environment_ray_fog_volume", "RayFogVolumeComponent"),
    ] {
        let mut state = LevelEditorState::new();
        let created = ui_level_editor::extend::create(&mut state, entry);
        assert!(created.changed, "{entry}: {}", created.no_op_reason);
        let id = created.affected_ids[0].clone();
        assert_eq!(
            get_components(&state.scene.world(), &id)[0].class_name,
            class
        );
        let default = field(&state, &id, "density");
        assert!(default > 0.0 && default < 1.0, "{class}: {default}");
        assert_eq!(field(&state, &id, "intensity"), 1.0, "{class}");

        let edit = execute_command(
            &mut state,
            SceneCommand::SetComponentProperty {
                id: id.clone(),
                class_name: class.into(),
                component_index: 0,
                prop_name: "density".into(),
                value: Box::new(0.25f32),
            },
        );
        assert!(edit.changed, "{class}: {}", edit.no_op_reason);
        assert_eq!(field(&state, &id, "density"), 0.25);
        assert!(state.scene.undo());
        assert_eq!(field(&state, &id, "density"), default);
        assert!(state.scene.redo());
        assert_eq!(field(&state, &id, "density"), 0.25);

        let path =
            std::env::temp_dir().join(format!("pulsar-fog19-{}-{class}.level", std::process::id()));
        level_io::save_to_file(&state.scene.world(), &path).unwrap();
        let mut loaded = LevelEditorState::new();
        let result = level_io::load_from_file(&mut loaded.scene.world_mut(), &path);
        std::fs::remove_file(&path).ok();
        result.unwrap();
        assert_eq!(field(&loaded, &id, "density"), 0.25, "{class}");
    }
}
