//! Fog (`pulsar.fog`): the component crate of the plugin that owns
//! participating media.
//!
//! - The components ([`component`]): [`GlobalFogComponent`] (a medium
//!   filling the world) and [`LocalFogVolumeComponent`] (one confined to its
//!   owner's box), with the medium they share ([`MediumProps`]).
//! - Their rows ([`GlobalFogSourceRow`], [`LocalFogSourceRow`]): the media
//!   rows SceneDB derives from the authored values; the plugin's row join
//!   places a local volume at its owner (`helio_pass_volumetric_fog::scene_rows`).
//! - What shows the media other plugins simulate ([`live`]), and what the
//!   weather holds up in the air ([`weather`]).
//! - The plugin's Helio feature ([`render_features`]:
//!   `helio_pass_volumetric_fog::FogFeature`, the volumetric medium, the
//!   frame's participating media, and its composite) and its scene rows
//!   ([`register_columns`], [`derivation`]).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`fog_plugin`) submits the component classes, the scene rows and the
//! feature, in one place.

#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

pub mod component;
pub mod ground;
#[cfg(feature = "gpu")]
pub mod live;
#[cfg(feature = "gpu")]
mod maps;
pub mod ray_fog;
#[cfg(feature = "gpu")]
pub mod weather;
pub use ground::{haze_for_air, haze_on_ground};

pub use component::*;
pub use ray_fog::{RayFogComponent, RayFogLights, RayFogShape, RayFogVolumeComponent};
