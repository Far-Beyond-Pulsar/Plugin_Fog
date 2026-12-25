//! World-space wireframes of the ray fog volumes on the selected objects: the
//! box, or the ellipsoid in it, that the volume's size and its owner's
//! transform make (the same extent the volume's row has).

use engine_backend::scene::{SceneWorldExt as _, attachments, hierarchy_transform};
use engine_backend::subsystems::render::EditorLines;
use fog_component::{RayFogShape, RayFogVolumeComponent};
use glam::{DMat4, DVec3};
use helio::{DebugBatch, WorldVertex};
use pulsar_scenedb::World;

const VOLUME_COLOR: [f32; 4] = [0.88, 0.69, 0.25, 0.9];
const SEGMENTS: u32 = 48;

#[derive(Default)]
pub struct VolumeGuides {
    volumes: Vec<VolumeGuide>,
}

#[derive(PartialEq)]
struct VolumeGuide {
    /// The owner's local to world, scale included.
    matrix: DMat4,
    half: DVec3,
    shape: RayFogShape,
}

impl EditorLines for VolumeGuides {
    fn poll(&mut self, world: &World) -> Option<Vec<WorldVertex>> {
        let mut volumes = Vec::new();
        for object in world.selection() {
            let Some(matrix) = hierarchy_transform::world_matrix_of(world, object) else {
                continue;
            };
            if !matrix.is_finite() {
                continue;
            }
            for instance in attachments::instances(world, object) {
                let Some(volume) = world.get::<RayFogVolumeComponent>(instance) else {
                    continue;
                };
                let [x, y, z] = volume.size;
                let half = DVec3::new(f64::from(x), f64::from(y), f64::from(z)) * 0.5;
                if half.is_finite() {
                    volumes.push(VolumeGuide {
                        matrix,
                        half,
                        shape: volume.shape,
                    });
                }
            }
        }
        if self.volumes == volumes {
            return None;
        }
        self.volumes = volumes;
        Some(DebugBatch::collect_lines(|draw| {
            for volume in &self.volumes {
                volume.draw(draw);
            }
        }))
    }
}

impl VolumeGuide {
    fn draw(&self, draw: &mut DebugBatch<'_>) {
        let point = |local: DVec3| self.matrix.transform_point3(local * self.half);
        match self.shape {
            RayFogShape::Box => {
                let corner = |i: u32| {
                    let side = |bit: u32| if i & bit == 0 { -1.0 } else { 1.0 };
                    point(DVec3::new(side(1), side(2), side(4)))
                };
                // Each edge joins two corners that differ in one axis.
                for i in 0..8 {
                    for bit in [1, 2, 4] {
                        if i & bit == 0 {
                            draw.line(corner(i), corner(i | bit), VOLUME_COLOR);
                        }
                    }
                }
            }
            RayFogShape::Ellipsoid => {
                for (u, v) in [
                    (DVec3::X, DVec3::Y),
                    (DVec3::X, DVec3::Z),
                    (DVec3::Y, DVec3::Z),
                ] {
                    let rim = |k: u32| {
                        let angle = f64::from(k) / f64::from(SEGMENTS) * std::f64::consts::TAU;
                        point(u * angle.cos() + v * angle.sin())
                    };
                    for k in 0..SEGMENTS {
                        draw.line(rim(k), rim(k + 1), VOLUME_COLOR);
                    }
                }
            }
        }
    }
}
