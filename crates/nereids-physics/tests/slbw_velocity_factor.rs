//! Regression test for the SLBW/MLBW energy-dependent neutron-width formula.
//!
//! Per ENDF-6 §D.1.1 equation D.7 (ENDF-102 Formats Manual, IAEA public PDF
//! page 357), the SLBW/MLBW neutron width has the energy dependence
//!
//!   Γ_n(E) = Γ_n(E_r) × P_l(E) / P_l(E_r)
//!
//! with NO additional √(E/E_r) multiplier. For neutral s-wave (l=0),
//! P_0(ρ)=ρ ∝ √E so the penetrability ratio P_0(E)/P_0(E_r) = √(E/E_r)
//! already supplies the full √E low-energy velocity factor. Multiplying
//! by a separate √(E/E_r) would yield Γ_n ∝ E (and σ_capture ≈ constant
//! in the 1/v limit), not Γ_n ∝ √E (and σ_capture ∝ 1/v).

use nereids_endf::resonance::ResonanceFormalism;
use nereids_endf::resonance::test_support::u238_with_formalism_wide_range;
use nereids_physics::reich_moore;
use nereids_physics::slbw::slbw_cross_sections;

/// SLBW and MLBW capture fall as 1/v below the 6.674 eV resonance.
#[test]
fn breit_wigner_capture_scales_as_one_over_v_below_resonance() {
    // Far below E_r the denominator is ≈ E_r², so σ_cap ∝ Γ_n(E)·(π/k²) ∝ √E/E:
    // σ_cap(E_lo)/σ_cap(4·E_lo) = 2, and 1 if Γ_n ∝ E.
    let e_lo = 0.001_f64; // 1 meV
    let e_hi = 4.0 * e_lo; // 4 meV

    let slbw_data = u238_with_formalism_wide_range(ResonanceFormalism::SLBW);
    let ratio = slbw_cross_sections(&slbw_data, e_lo).capture
        / slbw_cross_sections(&slbw_data, e_hi).capture;
    assert!(
        (ratio - 2.0).abs() < 0.02,
        "σ_cap(E/4)/σ_cap(E) = {ratio:.4} (expected ≈ 2.0 for 1/v); \
         a ratio near 1 indicates the double-counted velocity factor \
         (Γ_n ∝ E) is back."
    );

    // MLBW is dispatched via reich_moore::cross_sections_at_energy.
    let mlbw = u238_with_formalism_wide_range(ResonanceFormalism::MLBW);
    let ratio = reich_moore::cross_sections_at_energy(&mlbw, e_lo).capture
        / reich_moore::cross_sections_at_energy(&mlbw, e_hi).capture;
    assert!(
        (ratio - 2.0).abs() < 0.02,
        "MLBW σ_cap(E/4)/σ_cap(E) = {ratio:.4} (expected ≈ 2.0 for 1/v); \
         a ratio near 1 indicates the double-counted velocity factor \
         (Γ_n ∝ E) is back in the MLBW path."
    );
}

/// SLBW capture equals Reich-Moore's below one isolated s-wave resonance,
/// where the formalisms differ only by resonance-mixing terms, which vanish.
#[test]
fn slbw_matches_reich_moore_capture_below_resonance() {
    let slbw_data = u238_with_formalism_wide_range(ResonanceFormalism::SLBW);
    let rm_data = u238_with_formalism_wide_range(ResonanceFormalism::ReichMoore);
    for &e in &[0.0253, 0.1, 0.5, 1.0, 3.0] {
        let slbw = slbw_cross_sections(&slbw_data, e);
        let rm = reich_moore::cross_sections_at_energy(&rm_data, e);
        let denom = rm.capture.abs().max(1e-12);
        let rel = (slbw.capture - rm.capture).abs() / denom;
        assert!(
            rel < 5e-3,
            "SLBW vs Reich-Moore capture disagree at E = {e} eV: \
             SLBW = {} barns, RM = {} barns, rel = {:.4}. \
             Disagreement at this scale below resonance indicates the \
             velocity-factor double-count is still present.",
            slbw.capture,
            rm.capture,
            rel
        );
    }
}
