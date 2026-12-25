#![cfg(feature = "editor")]

use engine_backend::scene::{SceneWorldExt, SpawnObject, TransformValue};
use engine_backend::subsystems::render::EditorLinesRegistration;
use fog_plugin::fog_component::{RayFogShape, RayFogVolumeComponent};
use glam::DVec3;
use pulsar_scenedb::World;

#[test]
fn a_selected_volume_shows_its_scaled_extent_and_clears_on_deselect() {
    let mut world = World::new();
    let object = world
        .spawn_object(SpawnObject::new("volume").with_transform(TransformValue {
            position: [1.0e9, 0.0, 0.0],
            scale: [2.0, 1.0, 1.0],
            ..Default::default()
        }))
        .unwrap();
    let volume = RayFogVolumeComponent {
        size: [4.0, 6.0, 8.0],
        ..Default::default()
    };
    pulsar_world_registry::attach_value(&mut world, object, volume).unwrap();
    let registration = pulsar_plugins::registered::<EditorLinesRegistration>()
        .find(|registration| registration.name == "fog.ray_volume_guides")
        .expect("fog registers its volume guides");
    let mut guides = (registration.new)(&world);
    assert!(guides.poll(&world).is_none());

    world.select(Some(object));
    let lines = guides.poll(&world).expect("the volume is selected");
    // A box: 12 edges, its corners at half the size times the scale.
    assert_eq!(lines.len(), 24);
    let corner = DVec3::new(1.0e9 + 4.0, 3.0, 4.0);
    assert!(lines.iter().any(|v| v.position == corner));
    assert!(
        guides.poll(&world).is_none(),
        "keep the existing line layer"
    );

    let instance = engine_backend::scene::attachments::instances(&world, object)[0];
    world
        .get_mut::<RayFogVolumeComponent>(instance)
        .unwrap()
        .shape = RayFogShape::Ellipsoid;
    let lines = guides.poll(&world).expect("the shape changed");
    let tip = DVec3::new(1.0e9 + 4.0, 0.0, 0.0);
    assert!(lines.iter().any(|v| v.position == tip));
    assert!(lines.iter().all(|v| v.position != corner));

    world.select(None);
    assert!(guides.poll(&world).expect("clear the layer").is_empty());
}
