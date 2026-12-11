use nereids_core::constants;
/// Squared neutron wave number in inverse square femtometers.
///
/// # Arguments
/// * `energy_ev` — Neutron energy in eV (lab frame, as stored in ENDF).
/// * `awr` — Ratio of target mass to neutron mass (from ENDF).
pub(crate) fn k_squared(energy_ev: f64, awr: f64) -> f64 {
    if energy_ev <= 0.0 {
        return 0.0;
    }
    let mass_ratio = awr / (1.0 + awr);
    let mn_ev = constants::NEUTRON_MASS_MEV * 1e6;
    let hbar_c = constants::HBAR_EV_S * constants::SPEED_OF_LIGHT * 1e15;

    2.0 * mn_ev * mass_ratio * mass_ratio * energy_ev / (hbar_c * hbar_c)
}
/// Neutron wave number in inverse femtometers.
///
/// # Arguments
/// * `energy_ev` — Neutron energy in eV (must be positive).
/// * `awr` — Ratio of target mass to neutron mass.
pub(crate) fn wave_number(energy_ev: f64, awr: f64) -> f64 {
    k_squared(energy_ev, awr).sqrt()
}
/// Channel wave number in inverse femtometers.
///
/// # Arguments
/// * `e_cm` — Center-of-mass kinetic energy in this channel (eV). Must be ≥ 0.
/// * `reduced_mass_ratio` — μ = MA·MB/(MA+MB) in neutron mass units.
pub(crate) fn wave_number_from_cm(e_cm: f64, reduced_mass_ratio: f64) -> f64 {
    if e_cm <= 0.0 {
        return 0.0;
    }
    let mn_ev = constants::NEUTRON_MASS_MEV * 1e6;
    let hbar_c = constants::HBAR_EV_S * constants::SPEED_OF_LIGHT * 1e15;
    (2.0 * mn_ev * reduced_mass_ratio * e_cm / (hbar_c * hbar_c)).sqrt()
}
/// Dimensionless channel radius times wave number.
///
/// # Arguments
/// * `energy_ev` — Neutron energy in eV.
/// * `awr` — Mass ratio from ENDF.
/// * `channel_radius_fm` — Channel radius in fm.
pub(crate) fn rho(energy_ev: f64, awr: f64, channel_radius_fm: f64) -> f64 {
    wave_number(energy_ev, awr) * channel_radius_fm
}
/// Spin weight for an unpolarized neutron and target.
///
/// # Arguments
/// * `j_total` — Total angular momentum J (the sign distinguishes channel spin).
/// * `target_spin` — Target nucleus spin I.
pub(crate) fn statistical_weight(j_total: f64, target_spin: f64) -> f64 {
    let neutron_spin = 0.5;
    (2.0 * j_total.abs() + 1.0) / ((2.0 * target_spin + 1.0) * (2.0 * neutron_spin + 1.0))
}
/// ENDF channel radius in femtometers.
pub(crate) fn endf_channel_radius_fm(awr: f64) -> f64 {
    (0.123 * awr.cbrt() + 0.08) * 10.0
}
/// Center-of-mass energy for a stationary target in eV.
pub(crate) fn lab_to_cm_energy(energy_lab: f64, awr: f64) -> f64 {
    energy_lab * awr / (1.0 + awr)
}
/// Geometric cross section in barns.
///
/// # Arguments
/// * `energy_ev` — Neutron energy in eV.
/// * `awr` — Mass ratio from ENDF.
pub(crate) fn pi_over_k_squared_barns(energy_ev: f64, awr: f64) -> f64 {
    debug_assert!(
        energy_ev > 0.0,
        "pi_over_k_squared_barns called with non-positive energy: {energy_ev}"
    );
    let e_safe = energy_ev.max(1e-20);
    let k2 = k_squared(e_safe, awr);
    std::f64::consts::PI / k2 / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_number_u238() {
        let awr = 236.006;
        let k = wave_number(1.0, awr);
        assert!(
            (k - 2.188e-4).abs() < 1e-6,
            "k = {} fm⁻¹, expected ~2.188e-4",
            k
        );
    }

    #[test]
    fn test_rho_u238() {
        let awr = 236.006;
        let r = rho(6.674, awr, 9.4285);
        assert!((r - 5.33e-3).abs() < 1e-4, "ρ = {}, expected ~5.33e-3", r);
    }

    #[test]
    fn test_statistical_weight() {
        assert!((statistical_weight(0.5, 0.0) - 1.0).abs() < 1e-15);
        assert!((statistical_weight(1.5, 0.0) - 2.0).abs() < 1e-15);
        assert!((statistical_weight(3.0, 3.5) - 7.0 / 16.0).abs() < 1e-15);
    }

    #[test]
    fn test_pi_over_k2_u238() {
        let val = pi_over_k_squared_barns(6.674, 236.006);
        assert!(
            (val - 9.86e4).abs() < 1e3,
            "π/k² = {} barns, expected ~9.86e4",
            val
        );
    }
    #[test]
    fn test_k_squared_negative_energy() {
        assert_eq!(k_squared(-1.0, 236.006), 0.0);
        assert_eq!(k_squared(-100.0, 10.0), 0.0);
        assert_eq!(k_squared(0.0, 236.006), 0.0);
    }
    #[test]
    fn test_wave_number_from_cm_negative_energy() {
        assert_eq!(wave_number_from_cm(-1.0, 0.5), 0.0);
        assert_eq!(wave_number_from_cm(-1e-10, 0.9412), 0.0);
        assert_eq!(wave_number_from_cm(0.0, 0.5), 0.0);
        assert!(wave_number_from_cm(1.0, 0.5) > 0.0);
    }
}
