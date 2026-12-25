# Plugin_Fog

Global and local fog media: their components, rows and the renderer features that make them visible: volumetric fog, and ray fog, a medium seen only where light crosses it.

`pulsar.fog` ("Fog") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/fog`.

## What it owns

Every object kind is a plugin. A plugin owns its SceneDB components (their
data and scriptable methods; the editor calls the same methods scripts do),
the contracts other kinds read (its `api` crate: graph keys, row ABIs, WGSL
snippets), the Helio feature that renders it (passes, scene derivations,
settings), its file formats and its editor UI. Helio knows no object kind,
and other kinds meet this one only through frame contracts, extension points,
draw phases and api crates.

| Crate | Path | What |
|---|---|---|
| `fog_plugin` | `./` (`src/`) | The plugin's root crate: the one place it registers everything it contributes (`src/runtime.rs`; `src/editor.rs` with the `editor` feature). Its integration tests are in `tests/`. |
| `fog_component` | `component/` | Fog (pulsar.fog): the global fog and local fog volume components, their rows, their row join and the plugin's Helio feature set (volumetric fog, ray fog) |
| `fog_editor` | `editor/` | Fog (pulsar.fog): the editor crate -- the environment mixer's global fog and local fog volume entries |
| `fog-examples` | `examples/` | The fog plugin's standalone hosts on Helio: the volumetric fog demo |
| `helio-pass-volumetric-fog` | `feature/` | Helio pass: volumetric fog integration; Helio's media composite puts it over the scene. How it works: `feature/README.md` |
| `helio-pass-ray-fog` | `feature/ray/` | Helio pass: ray fog: sun shafts, spot light cones and local volumes, marched through the light |

- **Ray fog** (`feature/ray`): selected ray fog volumes are outlined in the viewport
  (`fog.ray_volume_guides`). Where a graph publishes a coarse sun map (`impostors.fog_shadows`, off by default), the
  march that reads the shadow maps is also shadowed by the traced distant trees; the ray-query march is unchanged.
  On a GPU binding fewer than 10 storage buffers per stage the map is left out and the Problems panel says so.
  Both are new and not yet verified by a build or run.
- **Root crate** `fog_plugin`: the only crate that registers anything (the
  component classes, their scene rows, the Helio feature; with `editor`, the
  environment mixer's fog entries). A game links it without `editor`; the
  editor links it with. Other plugins never depend on it.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Reads other kinds through**: `helio-light-api` (lights).
- **Its standalone hosts also compose**: `helio-pass-gi` (gi); `helio-light-api, helio-light-host, helio-pass-shadow-matrix` (lights); `helio-mats` (materials); `helio-mesh-api, helio-mesh-host, helio-pass-forward-lit, helio-pass-object-batch` (meshes); `helio-pass-post-volumes` (post); `helio-pass-sky` (sky) (demos and GPU tests
  draw a whole scene; the plugin itself does not depend on these).

## Render graph nodes

Every pass the plugin's feature adds to the default pipeline is a node of `.rendergraph` assets, registered from its feature (`registrar.node`, so only while the plugin is enabled) with generated pins, an `Enabled` parameter and the default placement below. A graph naming one while `pulsar.fog` is disabled fails validation with the plugin named. Test: `tests/graph_node.rs`; see Pulsar-Native's `.agents/RENDER_GRAPH.md` ("Plugin nodes").

| Node kind | Title | Default placement |
|---|---|---|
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
`.agents/CRATES.md`, "Submodule pins").

## Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `.agents/PLUGIN_SYSTEM.md` and `.agents/CRATES.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/fog`).

## License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
