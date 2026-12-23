//! What the level editor calls this plugin's entries, in the current language (`locales/`).

pub fn global_fog() -> String {
    rust_i18n::t!("Fog.Label.GlobalFog").into_owned()
}

pub fn local_fog_volume() -> String {
    rust_i18n::t!("Fog.Label.LocalFogVolume").into_owned()
}

pub fn ray_fog() -> String {
    rust_i18n::t!("Fog.Label.RayFog").into_owned()
}

pub fn ray_fog_volume() -> String {
    rust_i18n::t!("Fog.Label.RayFogVolume").into_owned()
}
