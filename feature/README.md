# Physical volumetric fog

The pass owns its SceneDB schemas, activity resolution, quality selection,
transient grids, light assignment, and history. Core only supplies the generic
camera and SceneDB buffer projection. No CPU scene scan or renderer reach-in is
needed. All modifications in this implementation stay inside this crate.

## SceneDB interface

| Component | GPU buffer key | Packed bytes |
| --- | --- | ---: |
| `GlobalFogComponent` | `global_fog_media` | 64 |
| `LocalFogVolumeComponent` | `local_fog_media` | 112 |
| `VolumetricFogSettingsComponent` | `volumetric_fog_settings` | 48 |
| `FogComponent` (legacy) | `fog_components` | 64 |

All rows have removal/despawn callbacks that clear the packed GPU row. Zeroed
rows are inert, including holes before a component's first entity index.

`GlobalFogComponent` has `enabled`, `mode` (0 uniform, 1 height, 2 smoke),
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

Build a local AABB with `LocalFogVolumeComponent::new(min, max, medium)` and
adjust `edge_fade` in metres. `set_medium` and `medium()` pack/unpack the medium;
the underlying array is opaque bytes, not authorable numeric floats. New world
media have no view-distance gate and no PP priority or camera-inside condition.

Settings match `view_id` against the u32 bits of `Camera.jitter_frame.w`.
`u32::MAX` is an all-view fallback; exact matches take precedence, then lowest
entity row wins ties. `active=0` means absent; `active=1, enabled=0` explicitly
disables rendering. Settings are `quality`, `max_distance`,
`light_max_distance`, `temporal_blend`, `history_rejection`, `light_samples`, and
`history_epoch`. Increment the epoch for an explicit camera cut. The pass also
rejects history when the incoming previous-camera matrix does not match its
last rendered camera, on view switches, grid resize, range/quality changes,
lighting edits, and significant local density/radiance changes.

Quality 0 lights 96x54x64 froxels; quality 1 lights 192x108x128. The footprint is
adjusted to the view aspect while staying within this budget. Both tiers share
the same maximum-resolution allocations and integration output. The economical
tier reduces lighting to one eighth as many samples, but does not reduce the
60.75 MiB maximum grid allocation at 16:9. GPU settings changes need no readback
or synchronous allocation. `light_samples=0` selects 16/24 samples for economical/
high quality; explicit counts are clamped to 8–32. Light-path optical depth through soft-edged media needs this many samples: with 4 the quadrature error forms diagonal creases and stripes.

## Rays that meet the fog

`rays::tracer` is the fog's medium tracer on the frame's ray streams
(`RegisterRayTracer::medium_tracer`): it answers only consumers that cross media
(the reference path tracer), from the same rows and the same density
(`shaders/fog_medium.wgsl`), without the froxel grid's cells, distance or history.
Every medium is walked by delta tracking whose bound follows the height, so a ray to
the sky costs a few steps. A medium with emission and no extinction is never met.
The per-view settings (range, `enabled`) are the grid's: the tracer does not read them.

## Producer and consumer contract

Declare/read `shadow_matrices`, `shadow_atlas`, and optional
`postprocess_uniforms`. Record all fog work on `ctx.graphics_cmds()`, after current
shadows, with `chain_transparent=false`. The pass declares these dependencies
for the graph's parallel scheduler as well.

Publish:

- `fog_accum`: sampled 3D RGBA16F view, RGB integrated in-scattering, A
  transmittance. Disabled/empty scenes write exactly `(0,0,0,1)` throughout.
- `fog_parameters`: 64-byte uniform buffer with `GpuFogUniforms` layout.
  `fog_max_distance` at byte 20 is the resolved range. Composite using the
  shared prelude's froxel mapping. The enabled/density fields describe only the
  legacy adapter; **do not gate compositing on them**. Native media work when
  legacy fog is disabled. Always composite `color * fog.a + fog.rgb`.

Helio's media composite (`helio-pass-media-composite`) is that consumer: it takes
the grid through `helio_frame_api::media`, and hands transparency the grid with
the frame's other media in it. The consumer owns placement before bloom/exposure/optics. This crate does not
change PP shaders, central renderer code, or default graphs.

Legacy PP camera fog is copied from `GpuPostProcessUniforms::FOG_BLOCK_OFFSET` when
available. The first enabled `FogComponent` overrides that baseline. Bounded PP
volumes still inject spatial media. Their row's opaque head and tail are generated
from the `GpuPostProcessUniforms` layout, so the fog block can move with PP changes. Native media need no PP buffer at all. Legacy authored distance
gates remain adapter behavior; native medium data has no such gates.

## Lighting, performance, and limits

The 128-byte light ABI is unchanged. `god_rays_enabled` is participation;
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

## Ray fog: the sun's maps on the ray tier

With ray queries, ray fog tests the acceleration structure, which holds no stored
foliage. `ray_fog.sun_maps` (off by default) also compares lit sun samples against
the sun's shadow maps, which do. It builds the shadow atlas; see
`.agents/RAY_FOG_PLAN.md` in Pulsar-Native for the cost and what it misses.

## Ray fog: volumes, presets and limits

A view marches at most 64 volumes: those its rays can cross, the nearest to the
camera first (the denser at the same distance). The rest are counted
(`ray_fog.volumes_dropped`) and listed in the Problems panel. At most 1024 volume
rows of a level are considered. A volume's `quality_bias` (0.5 to 2) scales its
steps. The `ray_fog.preset` choice (Low, Medium, High) sets resolution and steps
together; `sun_visibility = maps` marches the shadow maps on any device;
`shaft_cap` (0: off) is a ceiling over every component's brightness.

## Validation

Run `cargo test -p helio-pass-volumetric-fog --offline` from the Helio workspace.
GPU tests require an adapter and fail rather than silently skipping. They run
production WGSL and the graph: ABI/layout checks, thin/dense integration limits,
vacuum and lights-off history, all point-shadow faces using the real matrix
producer, shadow-strength interpolation, native SceneDB sparse rows,
world-space sampling, overlap, medium transmittance, quality changes, removal,
despawn/reinsertion, list overflow, and legacy PP volume compatibility.

No frame-time speedup or final-scene visual quality claim is made without a
representative scene capture. The culling/tier reduction is implemented and
tested, not benchmarked against a complete application.
