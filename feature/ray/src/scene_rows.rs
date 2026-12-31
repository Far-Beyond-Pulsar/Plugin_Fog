//! Ray fog's scene rows: the components' source rows placed into the rows the
//! march reads (a row join, `helio_scene_join::RowJoin`). A global row is copied
//! as it is, a volume's transform comes from its owner, and both say which
//! coordinate space the owner is in.

use helio_scene_join::{
    placement::GATE_HIDDEN, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable,
};

/// A global row: the space it is in (`rows_ray_fog_global.wgsl`).
const GLOBAL_PLACEMENT: Placement = Placement::new(
    "ray_fog_global",
    include_str!("../shaders/rows_ray_fog_global.wgsl"),
)
.spaced();

/// A volume: the owner's transform becomes the frame-to-unit-shape matrix
/// (`rows_ray_fog_volume.wgsl`).
const VOLUME_PLACEMENT: Placement = Placement::new(
    "ray_fog_volumes",
    include_str!("../shaders/rows_ray_fog_volume.wgsl"),
)
.from_owner()
.spaced();

/// `RayFogSourceRow`: the `RayFogRow`.
pub const GLOBAL_SOURCE_ROW_BYTES: u64 = size_of::<crate::RayFogRow>() as u64;
/// `RayFogVolumeSourceRow`: local size vec4, then the `RayFogVolumeRow` with
/// its matrix and half extents left to the join.
pub const VOLUME_SOURCE_ROW_BYTES: u64 = 16 + size_of::<crate::RayFogVolumeRow>() as u64;
/// The source word the global rows' `enabled` is, which gates placing it.
const GLOBAL_ENABLED_WORD: u32 = 2;
/// The volume source word of `enabled` (after the size vec4).
const VOLUME_ENABLED_WORD: u32 = 4 + 12;

/// Where the ray fog components' source rows live.
#[derive(Clone, Copy, Debug)]
pub struct RayFogRowSources {
    pub global: BufferKey,
    pub volumes: BufferKey,
}

/// Ray fog's row join.
pub fn scene_rows(device: &wgpu::Device, keys: RowJoinKeys, sources: RayFogRowSources) -> RowJoin {
    RowJoin::new(
        device,
        "RayFogRows",
        keys,
        vec![
            RowTable::new(
                "Ray Fog Rows Global",
                BufferKey::of(crate::RAY_FOG_GLOBAL),
                sources.global,
                GLOBAL_SOURCE_ROW_BYTES,
                (size_of::<crate::RayFogRow>() / 4) as u32,
                GATE_HIDDEN,
            )
            .placed_by(GLOBAL_PLACEMENT)
            .gated_on(GLOBAL_ENABLED_WORD)
            .packed(crate::MAX_GLOBAL_ROWS),
            RowTable::new(
                "Ray Fog Rows Volumes",
                BufferKey::of(crate::RAY_FOG_VOLUMES),
                sources.volumes,
                VOLUME_SOURCE_ROW_BYTES,
                (size_of::<crate::RayFogVolumeRow>() / 4) as u32,
                GATE_HIDDEN,
            )
            .placed_by(VOLUME_PLACEMENT)
            .gated_on(VOLUME_ENABLED_WORD)
            .packed(crate::MAX_SCENE_VOLUMES),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    /// The word each placement writes the space to is the row's.
    #[test]
    fn the_placements_write_the_rows_space() {
        for (placement, bytes) in [
            (GLOBAL_PLACEMENT, offset_of!(crate::RayFogRow, space)),
            (VOLUME_PLACEMENT, offset_of!(crate::RayFogVolumeRow, space)),
        ] {
            let word = format!("const SPACE_WORD: u32 = {}u;", bytes / 4);
            assert!(placement.wgsl.contains(&word), "{}: {word}", placement.name);
        }
    }
}
