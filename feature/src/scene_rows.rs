//! Fog's scene rows: the global fog and local fog volume components' rows
//! placed into the media rows the volumetric fog reads (a row join, see
//! `helio_scene_join::RowJoin`). A local volume's bounds are its
//! owner-oriented box's world AABB.
use helio_scene_join::{placement::*, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable};

use crate::{GlobalFogRow, LocalFogVolumeRow};

/// `GlobalFogSourceRow`: the `GlobalFogRow` pass row.
pub const GLOBAL_FOG_SOURCE_ROW_BYTES: u64 = size_of::<GlobalFogRow>() as u64;
/// `LocalFogSourceRow`: local size vec4, then the `LocalFogVolumeRow`
/// after its two bound vec4s (medium, edge fade).
pub const LOCAL_FOG_SOURCE_ROW_BYTES: u64 = size_of::<LocalFogVolumeRow>() as u64 - 32 + 16;

pub const GLOBAL_FOG_KEY: BufferKey = BufferKey::of("global_fog_media");
pub const LOCAL_FOG_KEY: BufferKey = BufferKey::of("local_fog_media");

/// A medium says which coordinate space its owner is in
/// (`GlobalFogRow::space`), so that a view of another one leaves it out.
const GLOBAL_PLACEMENT: Placement = Placement::new(
    "global_fog_media",
    include_str!("../shaders/rows_global_fog.wgsl"),
)
.spaced();
const LOCAL_PLACEMENT: Placement = Placement::new(
    "local_fog_media",
    include_str!("../shaders/rows_local_fog.wgsl"),
)
.spaced();

/// Where the fog components' source rows live.
#[derive(Clone, Copy, Debug)]
pub struct FogRowSources {
    pub global_fog: BufferKey,
    pub local_fog: BufferKey,
}

/// Fog's row join.
pub fn scene_rows(device: &wgpu::Device, keys: RowJoinKeys, sources: FogRowSources) -> RowJoin {
    RowJoin::new(
        device,
        "FogRows",
        keys,
        vec![
            RowTable::new(
                "Fog Rows Global",
                GLOBAL_FOG_KEY,
                sources.global_fog,
                GLOBAL_FOG_SOURCE_ROW_BYTES,
                (size_of::<GlobalFogRow>() / 4) as u32,
                GATE_HIDDEN,
            )
            .placed_by(GLOBAL_PLACEMENT),
            RowTable::new(
                "Fog Rows Local",
                LOCAL_FOG_KEY,
                sources.local_fog,
                LOCAL_FOG_SOURCE_ROW_BYTES,
                (size_of::<LocalFogVolumeRow>() / 4) as u32,
                OWNER_AABB | GATE_HIDDEN,
            )
            .placed_by(LOCAL_PLACEMENT),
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
            (GLOBAL_PLACEMENT, offset_of!(GlobalFogRow, space)),
            (
                LOCAL_PLACEMENT,
                offset_of!(LocalFogVolumeRow, medium) + offset_of!(GlobalFogRow, space),
            ),
        ] {
            let word = format!("const SPACE_WORD: u32 = {}u;", bytes / 4);
            assert!(placement.wgsl.contains(&word), "{}: {word}", placement.name);
        }
    }
}
