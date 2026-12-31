// A global ray fog's placement (`helio_scene_join::Placement`): the coordinate
// space its owner is in. The rest of the row is the source's.
const SPACE_WORD: u32 = 14u; // `RayFogRow::space`
fn placement_write(row: u32, output: u32) {
    rows_out[output + SPACE_WORD] = owner_space(row);
}
