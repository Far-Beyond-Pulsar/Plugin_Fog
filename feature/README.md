# Physical volumetric fog

The pass owns its row layouts, activity resolution, quality selection,
transient grids, light assignment, and history. The components that write the
rows are `fog_component`'s. No CPU scene scan is needed.

## SceneDB interface

| Row (`src/components.rs`) | GPU buffer key | Packed bytes |
| --- | --- | ---: |
| `GlobalFogRow` | `global_fog_media` | 80 |
| `LocalFogVolumeRow` | `local_fog_media` | 128 |
| `VolumetricFogSettingsRow` | `volumetric_fog_settings` | 48 |

All rows have removal/despawn callbacks that clear the packed GPU row. Zeroed
rows are inert, including holes before a component's first entity index.

A global medium has `enabled`, `mode` (0 uniform, 1 height, 2 smoke),
`extinction`, `height_falloff`, `height`, `anisotropy`, `albedo`, and `emission`.
One world unit is one metre. Extinction is absorption plus scattering in inverse
metres; albedo is the scattering fraction; emission is scene-linear radiance per
metre, independent of extinction. Media overlap additively. Anisotropy uses a
scattering-weighted effective HG phase. The light from all sides is the frame's
(`helio_frame_api::air_light`: the sky's and its ground's, mixed towards a
registered source of the scene's bounce where one exists), one filtered fetch per froxel; without a publisher there
is none, never a constant in its place.

`sky_lit_from` (metres; 0, the default, is off) lights the global medium by the
sky alone beyond that distance from the camera: no sun, lamp or shadow there,
and none of their cost in froxels wholly past it. The sky is the frame's sky
table under the medium's phase (`sky_inscatter`); a froxel the distance crosses
takes both lights by its share. It is the open sky, not darkened by what stands
round the froxel nor by the medium. Without an atmosphere it does nothing, and
local volumes keep their lights at any distance.

A global medium with a `map` (1 to 4) is as thick at each point as the weather
is there: the host publishes `WEATHER_ROUND` (`src/weather.rs`), two maps of 64 by
64 points round the eye, and the medium takes what of its amount they have, at
most its own extinction. The grid then reaches as far as the maps do. Without
`WEATHER_ROUND` such a medium is nowhere.

A local medium with a `grid` (1 to 128) is given at points instead: `LIVE_MEDIA`
hands the pass each grid's blocks and where it is (`src/grids.rs`), the row's
box bounds it, and the row's extinction and albedo scale what the points say.
Blocks are 18³ tiles of one `Rgba16Float` texture, which grows to 1,024 tiles
(48 MB), found through a table of 8³ tiles a grid. A block is sent again only
when its points are another slice. The light's way through the media and the
rays all read a medium through `shaders/fog_medium.wgsl` (`local_density`), so a
grid of even points looks as a box of that density does
(`smoke_given_at_points_looks_like_a_box_of_it`).

A froxel is metres deep a few metres away and would blur such a medium, so it is
not in the grid: `cs_inject` writes only the light at it (`live_light_out`, two
more grids of the froxels' size, 42 MB at 16:9, while there is one), and
`cs_march` (`shaders/live_march.wgsl`, `src/march.rs`) steps through it along the
ray of every second pixel each way, up to the scene's depth. That picture is a
layer of the frame's media (`media::LAYER`), so the media composite orders it
with the fog, the clouds and the others and scales it up by depth. Steps are 14 cm
near the eye and longer far away, always at the same places: nothing is noisy and
nothing is blended over frames. Tiles of 8 by 8 pixels first find the media their
rays can meet, and a step over an empty block goes to its end.

`MediumBlock::flow` makes it finer than its points: a pattern of wisps
(`src/wisps.rs`, 64³ points for 6.4 m, made once as a job) that goes with the
medium, bends where the points are looked up by up to about 0.25 m and makes
more of it here and less there. Its mean is nothing at every level of detail, so
there is as much of the medium as whoever simulates it says. A flame is as
bright, but the square of it, which draws its tongues.

Build a local AABB with `LocalFogVolumeRow::new(min, max, medium)` and
adjust `edge_fade` in metres. `set_medium` and `medium()` pack/unpack the medium;
the underlying array is opaque bytes, not authorable numeric floats. New world
media have no view-distance gate and no PP priority or camera-inside condition.

Settings match `view_id` against the u32 bits of `Camera.jitter_frame.w`.
`u32::MAX` is an all-view fallback; exact matches take precedence, then lowest
entity row wins ties. `active=0` means absent; `active=1, enabled=0` explicitly
disables rendering. Settings are `quality`, `max_distance`,
`light_max_distance`, `temporal_blend`, `history_rejection`, `light_samples`,
`history_epoch`, `ambient_off` and `single_scattering`. Increment the epoch for an explicit camera cut. The pass also
rejects history when the incoming previous-camera matrix does not match its
last rendered camera, on view switches, grid resize, range/quality changes,
when a light joins, leaves or changes type or shadow slot, when a medium is
edited, and where the local density changes much. A light that only moves,
flickers or changes colour keeps the history: the blend follows it.

Quality 0 lights 96x54x64 froxels; quality 1 lights 192x108x128. The footprint is
adjusted to the view aspect while staying within this budget. Both tiers share
the same maximum-resolution allocations and integration output. The economical
tier reduces lighting to one eighth as many samples, but does not reduce the
60.75 MiB maximum grid allocation at 16:9. GPU settings changes need no readback
or synchronous allocation. `light_samples=0` selects 16/24 samples for economical/
high quality; explicit counts are clamped to 8–32. Light-path optical depth through soft-edged media needs this many samples: with 4 the quadrature error forms diagonal creases and stripes.

## The shadow of the media given at points

Each is drawn into the low part of the frame's sun transmittance (`src/shadow.rs`, `shaders/fog_shadow.wgsl`): the
rectangle its box covers seen from the sun, 12.5 cm a texel out to 32 m from the camera and 1 m out to 256 m, and for
each texel a walk through its points along the light, two points a step and at most 64 steps. It costs what the smoke
covers there, whatever the picture's size, and nothing in a frame without any. The froxels count what the smoke
around them takes by their own march, since light that scatters more than once needs that depth and not only what is
left; they read the map where the light leaves the smoke. Against the same smoke without the map they differ by half a
percent (`tests/smoke_shadow.rs`).

Where two cubes of blocks meet, each has half of the medium in an edge a thousandth of a block wide (`grid_part`), and
every reader asks for it the same way (`local_span`, `grid_density`): a ray along that plane meets the smoke once,
whichever side rounding puts it.

## The ground under the global media

`src/haze.rs` and `shaders/fog_haze.wgsl` write the haze of the same frame: the share of the sun that the global media
leave, by channel, at 129 heights, closest around where the layer begins that thins the fastest. It is the light that
reaches level ground straight or scattered (`sun_haze_share`, a delta-Eddington two-stream), of the optical depth that
the froxels take too: as far toward the sun as `light_max_distance`, and as far as the weather is known for the
weather's media. Under an optical depth of 0.5 straight up the share is 1, and from there to 2 it goes over to the
two-stream's without a step. It is one workgroup, whatever the picture's size, and none in a frame without a global
medium. The froxels never read it, so the fog is not dimmed twice. Uniform media have no top and are left out, and a
view's own `enabled=0` row does not switch it off (the setting **Volumetric Fog** does).
`tests/haze.rs` compares it with a path tracer.

## Rays that meet the fog

`rays::tracer` is the fog's medium tracer on the frame's ray streams
(`RegisterRayTracer::medium_tracer`): it answers only consumers that cross media
(the reference path tracer), from the same rows and the same density
(`shaders/fog_medium.wgsl`), without the froxel grid's cells, distance or history.
Every medium is walked by delta tracking whose bound follows the height, so a ray to
the sky costs a few steps. A medium with emission and no extinction is never met.
The per-view settings (range, `enabled`) are the grid's: the tracer does not read them.

## Producer and consumer contract

The inputs are the ports in `FogPorts` (`src/lib.rs`): the lights and media rows, and, each optional, the shadow
maps and their matrices, the sun's occlusion maps, the clouds' transmittance, the sky and the air light. All fog
work is recorded on `ctx.graphics_cmds()`, after the current shadows.

It publishes one value, the frame's medium (`helio_frame_api::media::GRID`, port `media_grid`): a sampled 3D RGBA16F
grid, RGB the integrated in-scattering and A the transmittance, with the parameters that map a depth to a slice.
While no row can hold a medium it does nothing and publishes nothing.

Helio's media composite (`helio-pass-media-composite`) is that consumer: it takes
the grid through `helio_frame_api::media`, and hands transparency the grid with
the frame's other media in it.

## Lighting, performance, and limits

`god_rays_enabled` is participation;
`god_rays_weight` is the scattering gain. Density/exposure remain multiplicative
for legacy authoring; new lights should set both to one. `god_rays_decay` is now
geometric volumetric shadow strength: `mix(1, visibility, clamp(decay,0,1))`.
Medium absorption still applies when geometric shadows are disabled.

Point shadows use the producer's +X/-X/+Y/-Y/+Z/-Z face order and shared
`helio_shadow_project` helper. Directional/spot shadows retain the shared atlas
projection convention. Light-path attenuation includes all media: uniform and
height profiles are analytic, local paths are clipped to AABBs before sampling,
and smoke/boundary fades use bounded quadrature. Point/spot attenuation covers
the complete light segment; directional integration is truncated at
`light_max_distance`. Dense smoke remains a sampling approximation.

An 8x8x4 cluster computes a conservative world AABB and assigns intersecting
range spheres once. Directional lights are always assigned; spot cones are
evaluated during lighting. Each cluster stores 64 light indices. Overflow scans
the full compact light list; global lists over 256 lights or 64 media scan the
source rows. This preserves contributions at the cost of performance under
overflow. Classification still scans sparse capacity once per frame. Empty
scenes dispatch zero injection/culling groups, while integration clears output.

The stable segment integral uses its series expansion near zero optical depth.
The grids remain half precision; extreme radiance is clamped at 65504 and very
small coefficients can underflow. History rejection favors prompt response to
light/shadow changes over temporal smoothing. IES/gobo sampling is not added. Each pass instance handles one view (camera
slot zero); stereo views need separate pass instances/outputs.

### Light that scatters more than once

White fog is bright because light scatters in it many times; dark fog keeps
what it takes. A froxel measures the media's optical depth four ways out of it
(`look_around`, a tetrahedron's directions) and sums the orders after the first
in closed form from how much of the light leaves and how much is absorbed
(`later_orders`), for the sun and for lamps, whose light keeps to a ball about
them. The same measure says what of the light from all sides a froxel scatters
toward the eye, the four ways weighed by the phase function (Helio's
`media_lit_evenly`, which smoke uses too); a medium with no top (uniform, or no
falloff) has no outside, and that light is what it holds. Media that scatter
forward count as the thinner, more absorbing medium that turns light fully
(the similarity relation, Helio's `media_turned`).

`tests/scattered_light.rs` traces the light through boxes, layers and balls on
the CPU: the sun's and a lamp's light are typically within 15% (at worst 1.5 times),
the sky's within 8% (at worst 1.4 times, deep in dense, dark, forward fog). Below a height fog's froxel the ground is not known:
it counts as much fog as above. `single_scattering` turns all of this off.

## Ray fog: what dims the sun past its casters

With `ray_fog.sun_shading` (on by default) every march multiplies a sun sample by the terrain's sun occlusion and by the
frame's sun transmittance (clouds), the two terms the volumetric fog's shafts take. On the shadow-map march the
terrain's page tables are one storage buffer more: a device that binds only eight goes without them and the Problems
panel says so. `ray_fog.sun_texel_mm_0` to `_3` and `ray_fog.sun_tile_0` to `_3` are the sun cascades' texel (mm) and
tile (texels) as solved, where the march reads the maps.

## Ray fog: the sun's maps on the ray tier

With ray queries, ray fog tests the acceleration structure, which holds no stored
foliage. `ray_fog.sun_maps` (off by default) also compares lit sun samples against
the sun's shadow maps, which do. It builds the shadow atlas; see
`docs/public/docs/engine-dev/rendering/ray-fog.md` in Pulsar-Native for the cost and what it misses.

## Ray fog: volumes, presets and limits

A view marches at most 64 volumes: those its rays can cross, the nearest to the
camera first (the denser at the same distance). The rest are counted
(`ray_fog.volumes_dropped`) and listed in the Problems panel. At most 1024 volume
rows of a level are considered. A volume's `quality_bias` (0.5 to 2) scales its
steps. The `ray_fog.preset` choice (Low, Medium, High) sets resolution and steps
together; `sun_visibility = maps` marches the shadow maps on any device;
`shaft_cap` (0: off) is a ceiling over every component's brightness.

## Validation

Run `cargo test -p helio-pass-volumetric-fog` from the Pulsar-Native root.
GPU tests require an adapter and fail rather than silently skipping. They run
production WGSL and the graph: ABI/layout checks, thin/dense integration limits,
vacuum and lights-off history, all point-shadow faces using the real matrix
producer, shadow-strength interpolation, native SceneDB sparse rows,
world-space sampling, overlap, medium transmittance, quality changes, removal,
despawn/reinsertion and list overflow.

No frame-time speedup or final-scene visual quality claim is made without a
representative scene capture. The culling/tier reduction is implemented and
tested, not benchmarked against a complete application.
