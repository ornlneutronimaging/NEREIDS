//! Independent oracle verification of the SLBW elastic cross-section.
//!
//! This integration test cross-checks `nereids_physics::slbw::slbw_cross_sections`
//! against a direct `|1 − U_nn|²` evaluation, exercising the high-ρ regime that
//! the existing `samtry` validation suite does not reach. It catches sign and
//! factor errors in the resonance-potential interference term that would be
//! numerically invisible at the low-ρ (s-wave, thermal-eV) energies the
//! `samtry` cases sample.
//!
//! SLBW elastic Γ_tot·sin²φ interference sign error.
//!
//! ## U-matrix convention
//! NEREIDS uses
//!
//!   U_nn = e^{−2iφ} · [1 + iΓ_n / (E_r − E − iΓ_tot/2)]
//!   σ_el = (π/k²) · g_J · |1 − U_nn|²

use nereids_endf::resonance::ResonanceData;
use nereids_endf::resonance::test_support::synthetic_swave_slbw;
use nereids_physics::channel::{pi_over_k_squared_barns, rho};
use nereids_physics::penetrability::{penetrability, phase_shift};
use nereids_physics::slbw::slbw_cross_sections;

/// Direct `|1 − U_nn|²` oracle for the elastic cross-section.
///
/// Restricted to the single-s-wave-resonance, I=0, J=1/2 configuration the
/// helper above produces. Uses NEREIDS primitives for ρ, P_l, φ_l, and π/k²
/// so the test isolates the elastic-formula algebra from constant choices.
fn oracle_elastic_swave_single_resonance(data: &ResonanceData, energy_ev: f64) -> f64 {
    let awr = data.awr;
    let range = &data.ranges[0];
    let l_group = &range.l_groups[0];
    let res = &l_group.resonances[0];

    // ρ, P_l, φ_l at incident energy
    let radius_e = range.scattering_radius_at(energy_ev.abs());
    let rho_e = rho(energy_ev, awr, radius_e);
    let p_l_e = penetrability(0, rho_e);
    let phi_e = phase_shift(0, rho_e);

    // P_l at the resonance energy (needed for the SLBW Γ_n(E) scaling)
    let radius_r = range.scattering_radius_at(res.energy.abs());
    let rho_r = rho(res.energy.abs(), awr, radius_r);
    let p_l_r = penetrability(0, rho_r);

    // Γ_n(E) = Γ_n(E_r) · P_l(E)/P_l(E_r) per ENDF-6 §D.1.1 eq D.7.
    // The penetrability ratio already carries the full √E dependence
    // for s-wave; an extra √(E/E_r) multiplier would double-count it.
    let gamma_n = res.gn.abs() * p_l_e / p_l_r;
    let gamma_total = gamma_n + res.gg + res.gfa.abs() + res.gfb.abs();

    let de = energy_ev - res.energy;
    let den = de * de + (gamma_total / 2.0).powi(2);

    // Inner factor 1 + iΓ_n / (E_r − E − iΓ_tot/2)
    // = (1 − Γ_n·Γ_tot/(2·Den)) + i · (Γ_n·(E_r − E)/Den).
    let inner_re = 1.0 - gamma_n * gamma_total / (2.0 * den);
    let inner_im = -gamma_n * de / den;

    // e^{−2iφ} = cos(2φ) − i·sin(2φ)
    let c2 = (2.0 * phi_e).cos();
    let s2 = (2.0 * phi_e).sin();

    // U_nn = (c2 − i·s2) · (inner_re + i·inner_im)
    let u_re = c2 * inner_re + s2 * inner_im;
    let u_im = c2 * inner_im - s2 * inner_re;

    // |1 − U_nn|² = (1 − Re U)² + (Im U)²
    let one_minus_u_re = 1.0 - u_re;
    let abs_sq = one_minus_u_re * one_minus_u_re + u_im * u_im;

    let pi_over_k2 = pi_over_k_squared_barns(energy_ev, awr);
    // g_J = (2J+1) / [2(2I+1)] = 2/2 = 1 for I=0, J=1/2
    let g_j = 1.0;

    pi_over_k2 * g_j * abs_sq
}

/// Tight tolerance: the SLBW evaluator and the oracle share the same primitives,
/// so any remaining disagreement is floating-point noise.
const REL_TOL: f64 = 1e-10;

/// SLBW elastic against the `|1 − U_nn|²` oracle at high and low ρ.
#[test]
fn slbw_elastic_matches_u_matrix_oracle() {
    // (label, AWR, E_r eV, Γ_n eV, Γ_γ eV, radius fm, probe energy eV)
    let cases = [
        // E_r = 25 keV with U-238 mass and 9.43 fm gives ρ ≈ 0.33, sin²φ ≈ 0.11:
        // the Γ_tot·sin²φ interference term is large.
        ("high ρ peak", 236.006, 25_000.0, 1.0, 1.0, 9.4285, 25_000.0),
        // About 5·Γ_tot off peak, where interference is a larger share of σ_el.
        (
            "high ρ off peak",
            236.006,
            25_000.0,
            1.0,
            1.0,
            9.4285,
            25_010.0,
        ),
        // Low-energy s-wave with ρ ≪ 1.
        ("low ρ", 236.006, 6.674, 0.001, 0.025, 9.4285, 6.674),
    ];
    for (label, awr, e_r, gamma_n, gamma_g, radius, energy_ev) in cases {
        let data = synthetic_swave_slbw(awr, e_r, gamma_n, gamma_g, radius);
        let nereids = slbw_cross_sections(&data, energy_ev);
        let oracle = oracle_elastic_swave_single_resonance(&data, energy_ev);

        let rel_err = (nereids.elastic - oracle).abs() / oracle.abs();
        assert!(
            rel_err < REL_TOL,
            "SLBW elastic disagrees with |1 − U_nn|² oracle ({label}):\n  \
                 E       = {} eV\n  \
                 NEREIDS = {} barns\n  \
                 Oracle  = {} barns\n  \
                 rel err = {:.6e}",
            energy_ev,
            nereids.elastic,
            oracle,
            rel_err
        );
    }
}
