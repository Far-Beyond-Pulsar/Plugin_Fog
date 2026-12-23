//! The Earth's air as a frame's sky ([`frame`]) and what it leaves of a sun
//! seen from the ground ([`transmittance`]): shared by the fogs' tests.

/// km: the ground's radius and the air's top.
const BOTTOM: f64 = 6360.0;
const TOP: f64 = 6460.0;
const RAYLEIGH: [f64; 3] = [5.802e-3, 13.558e-3, 33.1e-3];
const OZONE: [f64; 3] = [0.65e-3, 1.881e-3, 0.085e-3];
/// Aerosols scatter and absorb, per km, the same in every channel.
const MIE: [f64; 2] = [3.996e-3, 0.404e-3];

/// `SkyFrame`'s words with the eye on the ground under the Earth's air; what
/// the sun's transmittance does not read (the ambient, the suns) stays zero.
pub fn frame() -> Vec<f32> {
    let mut words = vec![0.0; helio_frame_api::lighting::sky::SKY_FRAME_BYTES as usize / 4];
    // The planet's centre from the eye (km), active; the sun's angular radius.
    words[..4].copy_from_slice(&[0.0, -BOTTOM as f32, 0.0, 1.0]);
    words[7] = 0.004675_f32.cos();
    words[13] = BOTTOM as f32;
    // `SkyMedium`, after the frame's four vectors.
    let medium = &mut words[16..44];
    let rgb = |v: [f64; 3]| v.map(|c| c as f32);
    medium[4..7].copy_from_slice(&rgb(RAYLEIGH));
    medium[7] = 8.0;
    medium[8..11].copy_from_slice(&[MIE[0] as f32; 3]);
    medium[11] = 1.2;
    medium[12..15].copy_from_slice(&[MIE[1] as f32; 3]);
    medium[15] = 0.8;
    medium[16..19].copy_from_slice(&rgb(OZONE));
    medium[19] = 25.0;
    medium[20..23].copy_from_slice(&[0.3; 3]);
    medium[23] = 30.0;
    medium[24..27].copy_from_slice(&[BOTTOM as f32, TOP as f32, 0.004675]);
    medium[27] = f32::from_bits(1);
    words
}

/// The light left of a sun `cos_zenith` from straight up, by channel: the
/// optical depth summed finely, apart from the shader's own steps.
pub fn transmittance(cos_zenith: f64) -> [f32; 3] {
    let through = -BOTTOM * cos_zenith
        + (BOTTOM * BOTTOM * (cos_zenith * cos_zenith - 1.0) + TOP * TOP).sqrt();
    let steps = 20_000;
    let dt = through / f64::from(steps);
    let (mut rayleigh, mut mie, mut ozone) = (0.0, 0.0, 0.0);
    for i in 0..steps {
        let t = (f64::from(i) + 0.5) * dt;
        let height = (BOTTOM * BOTTOM + t * t + 2.0 * BOTTOM * t * cos_zenith).sqrt() - BOTTOM;
        rayleigh += (-height / 8.0).exp() * dt;
        mie += (-height / 1.2).exp() * dt;
        ozone += (1.0 - (height - 25.0).abs() / 15.0).max(0.0) * dt;
    }
    std::array::from_fn(|c| {
        (-(RAYLEIGH[c] * rayleigh + (MIE[0] + MIE[1]) * mie + OZONE[c] * ozone)).exp() as f32
    })
}
