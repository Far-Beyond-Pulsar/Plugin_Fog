# Plugin_Fog

Global and local fog media: their components, rows and the renderer features that make them visible: volumetric fog, and ray fog, a medium seen only where light crosses it.

`pulsar.fog` ("Fog") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/fog`.

## What it owns

The plugin brings everything about its kind: its data and methods, the contracts other plugins read, how it is
drawn, its settings and its editor UI. The engine and Helio do not know it by name.
[How Pulsar fits together](https://github.com/Far-Beyond-Pulsar/Pulsar-Native/blob/main/ARCHITECTURE.md) explains this on one page.

| Crate | Path | What |
|---|---|---|
| `fog_plugin` | `./` (`src/`) | The plugin's root crate: the one place it registers everything it contributes (`src/runtime.rs`; `src/editor.rs` with the `editor` feature). Its integration tests are in `tests/`. |
| `helio-fog-api` | `api/` | The contract for whoever simulates smoke or steam: `LiveMedium`, a medium given at points |
| `fog_component` | `component/` | The global fog and local fog volume components, their rows, their row join and the plugin's Helio feature set (volumetric fog, ray fog) |
| `fog_editor` | `editor/` | The editor crate: the environment mixer's global fog and local fog volume entries |
| `fog-examples` | `examples/` | The fog plugin's standalone hosts on Helio: the volumetric fog demo |
| `helio-pass-volumetric-fog` | `feature/` | Volumetric fog integration; Helio's media composite puts it over the scene. How it works: `feature/README.md` |
| `helio-pass-ray-fog` | `feature/ray/` | Ray fog: sun shafts, spot light cones and local volumes, marched through the light |

- **Media that are simulated** (`helio_fog_api::LiveMedium`): a plugin puts what its smoke is at points half a metre
  apart, in blocks, on an object of the scene. `fog_component::live` gives that object a local fog volume and
  `feature/src/grids.rs` keeps the blocks on the GPU, sending those that changed. The froxels light it, it shadows
  itself and the air behind it, and ray traced effects meet it, as any local volume. It is drawn apart from the fog
  (`feature/src/march.rs`): a step of 14 cm or more along each pixel's ray, at half the picture's size, as a layer of
  the frame's media, because a froxel is metres deep and would blur it. A block may also say how it moves and how
  torn it is (`MediumBlock::flow`): wisps finer than its points then go with it, and take nothing from it. A flame is
  a medium that gives light; it lights the picture through the fog, and what simulates it gives the lights plugin the
  light it throws on the surfaces around it (`helio_light_api::LiveLight`). At most 128 cubes and 1,024 blocks at a
  time; past them the Problems panel says so. Used by `pulsar.fluids`.
- **Their shadow** (`feature/src/shadow.rs`): each is drawn into the frame's map of what the media in the scene let
  through of the sun (`helio_frame_api::lighting::sun_transmittance`), as where it begins and ends along the light and
  how much it stops, so the ground, the water, other media and what rays meet are under its smoke, out to 256 m from
  the camera. The froxels march it toward the sun themselves, and take from that map only what is in front of it. A
  local volume that is not simulated casts none.
- **The weather** (`fog_component::weather`): where a sky simulates one (`pulsar_air::weather`), the global fog follows
  it. Damp air at the eye thickens the authored haze. Dust, rain, snow and mist are up to four more global media, on
  objects that are never saved, and differ from place to place: `component/src/maps.rs` keeps two maps round the eye, of
  the amounts (64 km wide, a new one each second) and of the ground (16 km), and `feature/src/weather.rs` gives them to
  the froxels and to the rays (`shaders/fog_weather.wgsl`). A medium's row names its amount (`GlobalFogRow::map`). Mist
  begins at the low land of each place, freshly lifted dust at the ground. Such rows say that they drift
  (`GlobalFogRow::drifts`), so the froxels blend the change and keep their history. The laws and their sources are in the
  module; how to use it is in Pulsar-Native's `docs/public/docs/engine-dev/rendering/weather.md`.
- **What the weather leaves of the sun** (`feature/src/sunlight.rs`): the same pass as the shadow of smoke fills the wide
  part of that map with the light that comes down through the weather's dust, rain, snow and mist, by channel, at 64 x 64
  places and 16 heights over the land. So the ground gets darker with the air over it. It is the light that comes down
  straight or scattered (`comes_down`, `shaders/fog_sunlight.wgsl`), not what is left of the beam, or each storm would be
  a night. The froxels take the sun through the same media with the same function (`shaders/fog_weather_depth.wgsl`) and
  do not read that part. Authored fog dims no surface.
- **Ray fog** (`feature/ray`): selected ray fog volumes are outlined in the viewport
  (`fog.ray_volume_guides`). Where a graph publishes a coarse sun map (`impostors.fog_shadows`, off by default), the
  march that reads the shadow maps is also shadowed by the traced distant trees; the ray-query march is unchanged.
  On a GPU binding fewer than 10 storage buffers per stage the map is left out and the Problems panel says so.
  Both are new and not yet checked in a running editor.
- **Root crate** `fog_plugin`: the only crate that registers anything (the
  component classes, their scene rows, the Helio feature; with `editor`, the
  environment mixer's fog entries). A game links it without `editor`; the
  editor links it with. Other plugins never depend on it.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Works with, when they are enabled**: lights, meshes, materials, portals and foliage, through
  `helio-light-api`, `helio-mesh-api`, `helio-mats`, `helio-portal-api` and `helio-foliage-api`. All optional.
- **Its examples and GPU tests** draw whole scenes, so they also use the plugins for lights, meshes, materials, sky, GI and post.
  The plugin itself does not need them.

## Render graph nodes

Every pass the plugin's feature adds to the default pipeline is a node of `.rendergraph` assets, registered from its feature (`registrar.node`, so only while the plugin is enabled) with generated pins, an `Enabled` parameter and the default placement below. A graph naming one while `pulsar.fog` is disabled fails validation with the plugin named. Test: `tests/graph_node.rs`; see Pulsar-Native's `docs/public/docs/engine-dev/rendering/render-graph.md` ("Plugin nodes").

| Node kind | Title | Default placement |
|---|---|---|
| `helio.pass.fog_shadow` | Fog: Shadow Of Smoke And Weather | Scene Prep, after the lights place the map; draws only while a medium is simulated or the weather is told |
| `helio.pass.volumetric_fog` | Fog: Volumetric | Media slot, order 0 |
| `helio.pass.ray_fog` | Fog: Ray Fog | Media slot, order 20 (only while ray fog is on) |

## Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p fog_component -p fog_editor -p fog_plugin --features fog_plugin/editor -p fog-examples -p helio-pass-volumetric-fog -p helio-pass-ray-fog --tests
cargo test -p fog_component -p fog_plugin -p helio-pass-volumetric-fog -p helio-pass-ray-fog
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/fog` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`docs/public/docs/engine-dev/foundations/crates.md`, "Submodule pins").

## Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `docs/public/docs/engine-dev/foundations/plugin-system.md` and `docs/public/docs/engine-dev/foundations/crates.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/fog`).

## License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
