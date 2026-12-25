//! Fog (`pulsar.fog`): the editor crate -- the environment mixer's fog
//! entries ([`level_editor`]). It registers nothing itself: the plugin's
//! root crate (`fog_plugin`, with its `editor` feature) submits them
//! through the level editor's extension points. The inspector edits the
//! components through their reflected properties, and [`volume_guides`]
//! outlines the selected ray fog volumes in the viewport.

// The level editor UI's text (`locales/`).
rust_i18n::i18n!("locales", fallback = "en");

/// The names the level editor shows for this plugin's entries.
pub mod labels;
pub mod level_editor;
/// The selected ray fog volumes' viewport wireframes.
pub mod volume_guides;
