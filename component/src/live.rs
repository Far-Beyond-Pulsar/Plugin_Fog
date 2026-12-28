//! Shows the media other plugins simulate ([`helio_fog_api::LiveMedium`]): a
//! local fog volume on the medium's object, filled by it.

use std::any::Any;
use std::sync::Arc;

use helio_fog_api::LiveMedium;
use helio_pass_volumetric_fog::{MOST_GRIDS, PlacedMedium};
use pulsar_scene_model::attachments::enabled_components_of;
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scenedb::phase::SimulateB;
use pulsar_scenedb::{Entity, Subsystem, World};

use crate::{LocalFogVolumeComponent, MediumProps};

/// A volume of nothing of its own: what it is comes from the grid, as it is.
fn volume(medium: &LiveMedium, grid: u32) -> LocalFogVolumeComponent {
    LocalFogVolumeComponent {
        size: medium.size(),
        grid,
        medium: MediumProps {
            extinction: 1.0,
            // Smoke and droplets are larger than light's waves: most goes on ahead.
            anisotropy: 0.4,
            ..MediumProps::default()
        },
        ..LocalFogVolumeComponent::default()
    }
}

/// Gives every live medium its volume, once a frame a renderer draws, after
/// the scene subsystems that publish them (in `simulate_a`).
#[derive(Default)]
pub struct LiveMedia {
    /// There are more of them than can be shown, and it was said.
    is_full: bool,
}

impl LiveMedia {
    pub const NAME: &'static str = "pulsar.fog.live_media";

    /// Every medium has a volume after it, as large as it is.
    pub fn show(&mut self, world: &mut World) {
        let media: Vec<(Entity, LiveMedium)> = world
            .query::<&LiveMedium>()
            .map(|(entity, medium)| (entity, medium.clone()))
            .collect();
        if media.is_empty() {
            return;
        }
        profiling::profile_scope!("Fog::LiveMedia");
        let mut taken = [false; MOST_GRIDS];
        let mut new = Vec::new();
        for (entity, medium) in media {
            let volume = enabled_components_of::<LocalFogVolumeComponent>(world, entity);
            let volume = volume.iter().find(|(_, volume)| volume.grid != 0);
            let Some((instance, grid, size)) =
                volume.map(|(instance, volume)| (*instance, volume.grid, volume.size))
            else {
                new.push((entity, medium));
                continue;
            };
            taken[grid as usize - 1] = true;
            if size != medium.size()
                && let Some(mut volume) = world.get_mut::<LocalFogVolumeComponent>(instance)
            {
                volume.size = medium.size();
            }
        }
        for (entity, medium) in new {
            let Some(free) = taken.iter().position(|taken| !taken) else {
                if !std::mem::replace(&mut self.is_full, true) {
                    tracing::warn!(
                        "more smoke is simulated than the fog can show: {MOST_GRIDS} volumes"
                    );
                }
                return;
            };
            taken[free] = true;
            let volume = volume(&medium, free as u32 + 1);
            if let Err(error) = pulsar_world_registry::attach_value(world, entity, volume) {
                tracing::warn!("a simulated medium is not shown: {error:?}");
            }
        }
        self.is_full = false;
    }
}

impl Subsystem for LiveMedia {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn simulate_b(&mut self, world: &mut World, _witness: &SimulateB) {
        self.show(world);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// The live media and where they are, for the passes that show them.
pub fn publish_media(
    world: &World,
    _problems: &mut Vec<String>,
) -> Option<Arc<dyn Any + Send + Sync>> {
    let placed = world.query::<&LiveMedium>().filter_map(|(entity, medium)| {
        let volumes = enabled_components_of::<LocalFogVolumeComponent>(world, entity);
        let grid = volumes
            .iter()
            .map(|(_, volume)| volume.grid)
            .find(|grid| *grid != 0)?;
        let (_, rotation, position) =
            world_matrix_of(world, entity)?.to_scale_rotation_translation();
        Some(PlacedMedium {
            grid,
            position,
            rotation,
            medium: medium.clone(),
        })
    });
    let placed: Vec<_> = placed.collect();
    (!placed.is_empty()).then(|| Arc::new(placed) as _)
}
