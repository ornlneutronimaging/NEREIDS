//! Single-Level Breit-Wigner (SLBW) cross-section calculation.
//!
//! SLBW is the simplest resonance formalism. It treats each resonance
//! independently (no interference between resonances). It is useful as:
//! - A validation check against the more complex Reich-Moore calculation
//! - A quick approximation for isolated resonances
//! - An educational/debugging tool
//!
//! For isolated, well-separated resonances, SLBW and Reich-Moore should
//! give nearly identical results.
//!
//! This module also provides true MLBW (Multi-Level Breit-Wigner) via
//! `mlbw_evaluate_with_cached_jgroups`, which includes resonance-resonance
//! interference in the elastic channel (see SAMMY `mlb/mmlb3.f90`).
//! MLBW is dispatched through the `reich_moore` crate's unified
//! precompute+evaluate pipeline (public entry points
//! `cross_sections_at_energy` and `cross_sections_on_grid`) like every
//! other formalism.
//!
//! ## SAMMY Reference
//! - `mlb/mmlb3.f90` Elastc_Mlb subroutine (line 56, SLBW branch) — the elastic
//!   cross-section formula this module mirrors.
//! - `mlb/mmlb4.f90` Abpart_Mlb subroutine — populates the Aaaone/Aaatwo/Aaathr
//!   accumulators consumed by Elastc_Mlb.
//! - `xxx/mxxx9.f90` lines 68-71 (`Cs2sn2`) — confirms SAMMY's `Cs/Si` arrays
//!   hold `cos(2φ)/sin(2φ)`, not `cos(φ)/sin(φ)`.
//! - SAMMY manual Section II.B.3 (Breit-Wigner approximations).
//!
//! ## Formulas
//! For each resonance at energy E_r with total J, write Δ = E − E_r and
//! D = Δ² + (Γ_tot/2)². Then:
//!
//! σ_capture(E) = g_J · π/k² · Γ_n(E)·Γ_γ / D
//!
//! σ_elastic(E) = g_J · π/k² · [
//!                  4·sin²φ                                  (potential)
//!                + Γ_n(E)² / D                              (resonance peak)
//!                + 2·Γ_n(E)·Δ·sin(2φ) / D                   (interference, Δ part)
//!                − 2·Γ_n(E)·Γ_tot·sin²φ / D                 (interference, Γ part)
//!              ]
//!
//! where Γ_n(E) = Γ_n(E_r) × P_l(E)/P_l(E_r) per ENDF-6 §D.1.1 eq D.7
//! (ENDF-102 Formats Manual, IAEA public PDF page 357), and
//! Γ_tot = Γ_n(E) + Γ_γ + Γ_f.
//!
//! The penetrability ratio already carries the full energy dependence of
//! the neutron width. For s-wave (l=0), P_0(ρ) = ρ ∝ √E, so the ratio
//! P_0(E)/P_0(E_r) = √(E/E_r) supplies the entire √E low-energy scaling;
//! multiplying by a separate √(E/E_r) factor double-counts the wave-number
//! dependence and yields Γ_n ∝ E, not the physically correct
//! Γ_n ∝ √E (1/v capture). Accumulating `Γ_n(E) = 2·P_l(E)·γ_n²` from
//! reduced amplitudes `γ_n² = GN/(2·P_l(E_r))` is algebraically identical
//! to ENDF D.7.
//!
//! The sign of the `Γ_tot·sin²φ` interference term is negative, equivalent
//! to `σ_el = g_J · π/k² · |1 − U_nn|²` with
//! `U_nn = e^{−2iφ} · [1 + iΓ_n / (E_r − E − iΓ_tot/2)]`.
//!
//! The SLBW `samtry` cases all sit at ρ ≪ 1, where sin²φ ≈ ρ²; the high-ρ
//! check is `crates/nereids-physics/tests/slbw_elastic_oracle.rs`.

use nereids_core::constants::{DIVISION_FLOOR, PIVOT_FLOOR};
use nereids_endf::resonance::ResonanceData;

use crate::channel;
use crate::penetrability;
use crate::reich_moore::{CrossSections, PrecomputedJGroup, group_resonances_by_j};

// ─── Per-resonance precomputed invariants for SLBW ────────────────────────────
//
// In SLBW, the energy-dependent neutron width is (ENDF-6 §D.1.1 eq D.7):
//   Γ_n(E) = Γ_n(E_r) × P_l(E)/P_l(E_r)
//
// The quantities that depend only on resonance parameters (not on E):
//   - P_l(E_r): penetrability at resonance energy
//   - |Γ_n(E_r)|: neutron width magnitude
//   - Γ_γ, Γ_f: capture and fission widths
//   - E_r: resonance energy
//
// Pre-compute P_l(E_r) and J-groups once before the energy loop.

/// Per-resonance invariants for SLBW, pre-computed once per resonance.
pub(crate) struct PrecomputedSlbwResonance {
    /// Resonance energy E_r (eV).
    pub(crate) energy: f64,
    /// Capture width Γ_γ (eV).
    pub(crate) gamma_g: f64,
    /// Fission width |Γ_fa| + |Γ_fb| (eV).
    pub(crate) gamma_f: f64,
    /// Absolute neutron width |Γ_n(E_r)| (eV).
    pub(crate) gn_abs: f64,
    /// Penetrability at resonance energy P_l(ρ_r).
    /// Pre-computed to avoid redundant `penetrability(l, rho_r)` calls.
    pub(crate) p_at_er: f64,
}

/// Pre-computed J-group for SLBW (type alias for the generic J-group).
pub(crate) type PrecomputedSlbwJGroup = PrecomputedJGroup<PrecomputedSlbwResonance>;

/// Build pre-computed J-groups for SLBW.
///
/// All quantities depend only on resonance parameters (not incident energy),
/// so the result can be computed once and reused across all energy points.
///
/// Uses the shared `group_resonances_by_j` helper with an
/// SLBW-specific closure for per-resonance invariant construction.
pub(crate) fn precompute_slbw_jgroups(
    resonances: &[nereids_endf::resonance::Resonance],
    l: u32,
    awr_l: f64,
    range: &nereids_endf::resonance::ResonanceRange,
    l_group: &nereids_endf::resonance::LGroup,
    target_spin: f64,
) -> Vec<PrecomputedSlbwJGroup> {
    group_resonances_by_j(resonances, target_spin, |res| {
        let e_r = res.energy;

        // P_l(E_r) is energy-independent, so it is computed once here.
        let p_at_er = if e_r.abs() > PIVOT_FLOOR {
            let radius_at_er = if l_group.apl > 0.0 {
                l_group.apl
            } else if range.naps == 0 {
                // NAPS=0: use channel radius per ENDF-6 §2.2.1
                channel::endf_channel_radius_fm(awr_l)
            } else {
                // NAPS=1 (default): use scattering radius AP or AP(E)
                range.scattering_radius_at(e_r.abs())
            };
            let rho_r = channel::rho(e_r.abs(), awr_l, radius_at_er);
            penetrability::penetrability(l, rho_r)
        } else {
            0.0 // Will produce gamma_n = 0 in the energy loop
        };

        PrecomputedSlbwResonance {
            energy: e_r,
            gamma_g: res.gg,
            gamma_f: res.gfa.abs() + res.gfb.abs(),
            gn_abs: res.gn.abs(),
            p_at_er,
        }
    })
}

/// Compute SLBW cross-sections at a single energy.
///
/// Works with both SLBW and Reich-Moore ENDF data (uses the same
/// resonance parameters but applies the SLBW formulas).
pub fn slbw_cross_sections(data: &ResonanceData, energy_ev: f64) -> CrossSections {
    let awr = data.awr;

    let mut total = 0.0;
    let mut elastic = 0.0;
    let mut capture = 0.0;
    let mut fission = 0.0;

    // Closed intervals: only resolved ranges are evaluated here, so a half-open
    // range ending at a URR range would give zero at the shared boundary.
    for range in &data.ranges {
        if !range.is_evaluable() || energy_ev < range.energy_low || energy_ev > range.energy_high {
            continue;
        }

        // Each range carries its own target_spin — pass per-range, not
        // from the first range, to correctly compute statistical weights g_J.
        let (t, e, c, f) = slbw_cross_sections_for_range(range, energy_ev, awr, range.target_spin);
        total += t;
        elastic += e;
        capture += c;
        fission += f;
    }

    CrossSections {
        total,
        elastic,
        capture,
        fission,
        reaction: 0.0,
    }
}

/// Compute SLBW cross-sections for a single resolved resonance range.
///
/// Thin wrapper: per L-group, builds the precomputed J-groups once and
/// delegates to `slbw_evaluate_with_cached_jgroups`.  The batch grid
/// path (`cross_sections_on_grid`) calls the same evaluator with
/// J-groups precomputed once per range, which is how we guarantee
/// batch/per-point bit-exact equivalence.
///
/// Returns `(total, elastic, capture, fission)` in barns; zero for a range
/// that [`nereids_endf::resonance::ResonanceRange::is_evaluable`] rejects.
///
/// # Panics
/// Panics if `energy_ev` is not finite or is non-positive.  This is a
/// defensive guard at the public boundary; the Python wrapper and the
/// SAMMY-style dispatcher already validate the energy grid via
/// `validate_energy_grid`, so this assertion only fires for direct
/// callers (other Rust crates, tests) that bypass the grid check.
pub fn slbw_cross_sections_for_range(
    range: &nereids_endf::resonance::ResonanceRange,
    energy_ev: f64,
    awr: f64,
    target_spin: f64,
) -> (f64, f64, f64, f64) {
    // Enforced in release builds for Rust callers that bypass the Python
    // wrapper's `validate_energy_grid`.
    assert!(
        energy_ev.is_finite() && energy_ev > 0.0,
        "expected positive finite energy_ev, got {energy_ev}"
    );
    if !range.is_evaluable() {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let pi_over_k2 = channel::pi_over_k_squared_barns(energy_ev, awr);

    let mut total = 0.0;
    let mut elastic = 0.0;
    let mut capture = 0.0;
    let mut fission = 0.0;

    for l_group in &range.l_groups {
        let l = l_group.l;
        let awr_l = if l_group.awr > 0.0 { l_group.awr } else { awr };

        // Scattering radius for phase shift (always AP/APL).
        let scatt_radius = if l_group.apl > 0.0 {
            l_group.apl
        } else {
            range.scattering_radius_at(energy_ev)
        };
        // Penetrability radius: NAPS=0 uses channel radius formula,
        // NAPS=1 uses scattering radius (ENDF-6 §2.2.1).
        let pen_radius = if l_group.apl > 0.0 {
            l_group.apl
        } else if range.naps == 0 {
            channel::endf_channel_radius_fm(awr_l)
        } else {
            scatt_radius
        };

        let rho_phase = channel::rho(energy_ev, awr_l, scatt_radius);
        let rho_pen = channel::rho(energy_ev, awr_l, pen_radius);
        let phi = penetrability::phase_shift(l, rho_phase);
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        let sin2_phi = sin_phi * sin_phi;
        let p_at_e = penetrability::penetrability(l, rho_pen);

        let j_groups =
            precompute_slbw_jgroups(&l_group.resonances, l, awr_l, range, l_group, target_spin);

        let (t, e, c, f) = slbw_evaluate_with_cached_jgroups(
            &j_groups, energy_ev, pi_over_k2, p_at_e, sin_phi, cos_phi, sin2_phi,
        );
        let uncovered = channel::uncovered_channel_weight(
            l,
            target_spin,
            l_group.resonances.iter().map(|r| r.j),
        );
        let hard_sphere = pi_over_k2 * uncovered * 4.0 * sin2_phi;
        total += t + hard_sphere;
        elastic += e + hard_sphere;
        capture += c;
        fission += f;
    }

    (total, elastic, capture, fission)
}

/// Evaluate SLBW cross-sections for a single L-group using pre-cached J-groups.
///
/// The per-energy inner loop of `slbw_cross_sections_for_range`, used by the
/// batch grid path (`cross_sections_on_grid`) to avoid redundant J-group
/// precomputation at every energy point.
///
/// # Arguments
/// * `jgroups` — Pre-computed J-groups (energy-independent invariants).
/// * `energy_ev` — Incident neutron energy (eV).
/// * `pi_over_k2` — π/k² in barns at this energy.
/// * `p_at_e` — Penetrability P_l(ρ) at incident energy.
/// * `sin_phi` — sin(φ_l) at incident energy.
/// * `cos_phi` — cos(φ_l) at incident energy.
/// * `sin2_phi` — sin²(φ_l) at incident energy.
///
/// # Returns
/// `(total, elastic, capture, fission)` in barns for this L-group.
#[allow(clippy::too_many_arguments)]
pub(crate) fn slbw_evaluate_with_cached_jgroups(
    jgroups: &[PrecomputedSlbwJGroup],
    energy_ev: f64,
    pi_over_k2: f64,
    p_at_e: f64,
    sin_phi: f64,
    cos_phi: f64,
    sin2_phi: f64,
) -> (f64, f64, f64, f64) {
    let mut total = 0.0;
    let mut elastic = 0.0;
    let mut capture = 0.0;
    let mut fission = 0.0;

    for jg in jgroups {
        let g_j = jg.g_j;

        // Potential scattering for this (l, J) group.
        let pot_scatter = pi_over_k2 * g_j * 4.0 * sin2_phi;
        elastic += pot_scatter;
        total += pot_scatter;

        for res in &jg.resonances {
            let e_r = res.energy;

            // Energy-dependent neutron width (ENDF-6 §D.1.1 eq D.7):
            //   Γ_n(E) = Γ_n(E_r) × P_l(E)/P_l(E_r)
            // The penetrability ratio already carries the full √E (s-wave)
            // velocity dependence; an extra √(E/E_r) multiplier would
            // double-count the wave-number factor (see module docstring).
            // P_l(E_r) is pre-computed in res.p_at_er.
            let gamma_n = if e_r.abs() > PIVOT_FLOOR && res.p_at_er > PIVOT_FLOOR {
                res.gn_abs * p_at_e / res.p_at_er
            } else {
                0.0
            };

            let gamma_total = gamma_n + res.gamma_g + res.gamma_f;
            let de = energy_ev - e_r;
            let denom = de * de + (gamma_total / 2.0).powi(2);

            if denom < DIVISION_FLOOR {
                continue;
            }

            // Capture cross-section (symmetric Breit-Wigner).
            let sigma_c = pi_over_k2 * g_j * gamma_n * res.gamma_g / denom;
            capture += sigma_c;
            total += sigma_c;

            // Fission cross-section.
            let sigma_f = pi_over_k2 * g_j * gamma_n * res.gamma_f / denom;
            fission += sigma_f;
            total += sigma_f;

            // Elastic resonance scattering (interference term + resonance peak).
            let sigma_e_res = pi_over_k2 * g_j * gamma_n * gamma_n / denom;
            elastic += sigma_e_res;
            total += sigma_e_res;

            // Resonance-potential interference; the negative Γ_tot·sin²φ part
            // attenuates near-resonance potential scattering (module docs).
            let interf = pi_over_k2
                * g_j
                * 2.0
                * gamma_n
                * (de * cos_phi * 2.0 * sin_phi - (gamma_total / 2.0) * 2.0 * sin2_phi)
                / denom;
            elastic += interf;
            total += interf;
        }
    }

    (total, elastic, capture, fission)
}

/// Evaluate **true MLBW** cross-sections for a single L-group using
/// pre-cached J-groups (resonance-resonance interference in elastic).
///
/// The per-energy MLBW inner loop. The batch grid path
/// (`reich_moore::cross_sections_on_grid`) and the single-energy entry
/// point (`reich_moore::cross_sections_at_energy`) both precompute the
/// J-groups once per range and call this evaluator, so neither routes
/// MLBW through `slbw_evaluate_with_cached_jgroups`, SLBW's incoherent
/// elastic sum.
///
/// # Arguments
/// * `jgroups` — Pre-computed J-groups (energy-independent invariants).
///   Uses the same `PrecomputedSlbwJGroup` type as SLBW; the cached
///   `p_at_er` and `gn_abs` have identical meaning across both
///   formalisms.
/// * `energy_ev` — Incident neutron energy (eV).
/// * `pi_over_k2` — π/k² in barns at this energy.
/// * `p_at_e` — Penetrability P_l(ρ) at the incident energy.
/// * `phi` — Hard-sphere phase shift φ_l at the incident energy.
///
/// # Returns
/// `(total, elastic, capture, fission)` in barns for this L-group.
///
/// # Physics
///   U_nn = e^{-2iφ} · [1 + i · Σ_r Γ_n^r / (E_r - E - iΓ_tot^r/2)]
///   σ_elastic = (π/k²) · g_J · |1 - U_nn|²
///
/// Capture and fission are identical to SLBW (per-resonance incoherent
/// sums).
///
/// # SAMMY reference
/// `mlb/mmlb3.f90` Elastc_Mlb, `mlb/mmlb4.f90` Abpart_Mlb.
pub(crate) fn mlbw_evaluate_with_cached_jgroups(
    jgroups: &[PrecomputedSlbwJGroup],
    energy_ev: f64,
    pi_over_k2: f64,
    p_at_e: f64,
    phi: f64,
) -> (f64, f64, f64, f64) {
    use num_complex::Complex64;

    // Phase factor e^{-2iφ} = cos(2φ) - i·sin(2φ), with U = e^{-2iφ} · (1 + iX);
    // e^{+2iφ} · (1 - iX) gives negative MLBW totals.
    let phase2 = Complex64::new((2.0 * phi).cos(), -(2.0 * phi).sin());

    let mut elastic = 0.0;
    let mut capture = 0.0;
    let mut fission = 0.0;

    for jg in jgroups {
        let g_j = jg.g_j;

        // Coherent sum over resonances: X = Σ_r Γ_n^r / (E_r - E - iΓ_tot^r/2)
        let mut x_sum = Complex64::new(0.0, 0.0);

        for res in &jg.resonances {
            let e_r = res.energy;
            // Energy-dependent neutron width (ENDF-6 §D.1.1 eq D.7;
            // section D.1.2 states MLBW uses the same width conversion as
            // SLBW). Matches NJOY/RECONR `csmlbw` `gne = gn*pe*rper`.
            let gamma_n = if e_r.abs() > PIVOT_FLOOR && res.p_at_er > PIVOT_FLOOR {
                res.gn_abs * p_at_e / res.p_at_er
            } else {
                0.0
            };

            let gamma_total = gamma_n + res.gamma_g + res.gamma_f;
            let de = energy_ev - e_r;
            let denom = de * de + (gamma_total / 2.0).powi(2);

            if denom < DIVISION_FLOOR {
                continue;
            }

            // Capture — identical to SLBW (incoherent per-resonance).
            let sigma_c = pi_over_k2 * g_j * gamma_n * res.gamma_g / denom;
            capture += sigma_c;

            // Fission — identical to SLBW (incoherent per-resonance).
            let sigma_f = pi_over_k2 * g_j * gamma_n * res.gamma_f / denom;
            fission += sigma_f;

            // Coherent U-matrix sum of Γ_n / (E_r - E - iΓ_tot/2), with E_r - E = -de,
            // as Γ_n · (E_r - E + iΓ_tot/2) / [(E_r-E)² + (Γ_tot/2)²].
            let x_r = Complex64::new(
                gamma_n * (-de) / denom,
                gamma_n * (gamma_total / 2.0) / denom,
            );
            x_sum += x_r;
        }

        // Collision matrix: U_nn = e^{-2iφ} · (1 + i·X)
        //   1 + i·X = (1 - X_im) + i·X_re
        let one_plus_ix = Complex64::new(1.0 - x_sum.im, x_sum.re);
        let u_nn = phase2 * one_plus_ix;

        // σ_elastic = (π/k²) · g_J · |1 - U_nn|²
        let one_minus_u = Complex64::new(1.0 - u_nn.re, -u_nn.im);
        let sigma_el = pi_over_k2 * g_j * one_minus_u.norm_sqr();
        elastic += sigma_el;

        // σ_total is the sum of the channel components (NOT the optical
        // theorem).  The optical theorem σ_total = 2π/k² · g · (1 - Re(U))
        // holds only for a UNITARY S-matrix.  In MLBW capture and fission
        // remove flux from the elastic channel, so |U| < 1 and the
        // optical theorem overestimates absorption.
    }

    let total = elastic + capture + fission;
    (total, elastic, capture, fission)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nereids_endf::resonance::{LGroup, Resonance, ResonanceFormalism, ResonanceRange};

    #[test]
    fn a_range_with_a_competitive_width_is_not_evaluated() {
        let data = nereids_endf::parser::parse_endf_file2(include_str!(
            "../../../tests/data/synthetic/mlbw_lrx1_plus_resolved_mixed.endf"
        ))
        .unwrap();
        let xs = slbw_cross_sections(&data, 1000.0);
        assert_eq!((xs.total, xs.capture), (0.0, 0.0));
        let range = &data.ranges[1];
        assert_eq!(
            slbw_cross_sections_for_range(range, 1000.0, data.awr, range.target_spin),
            (0.0, 0.0, 0.0, 0.0)
        );
        assert!(slbw_cross_sections(&data, 6.674).capture > 0.0);
    }

    #[test]
    fn test_slbw_capture_peak() {
        // Single resonance at 6.674 eV (U-238).
        // SLBW and RM should agree well for an isolated resonance.
        let data =
            nereids_endf::resonance::test_support::u238_with_formalism(ResonanceFormalism::SLBW);

        let xs = slbw_cross_sections(&data, 6.674);

        // Same estimate as RM: ~22,000 barns.
        assert!(
            xs.capture > 15000.0 && xs.capture < 30000.0,
            "Capture should be ~22000 barns, got {}",
            xs.capture
        );
    }

    #[test]
    fn test_slbw_vs_rm_single_resonance() {
        // For a single isolated resonance, SLBW and RM should be very close.
        use crate::reich_moore;
        use nereids_endf::resonance::test_support::u238_with_formalism;

        let rm_data = u238_with_formalism(ResonanceFormalism::ReichMoore);
        let slbw_data = u238_with_formalism(ResonanceFormalism::SLBW);

        // Compare at several energies near the resonance peak.
        // Both formalisms apply the ENDF-6 §D.1.1 eq D.7 energy dependence
        // Γ_n(E) = Γ_n(E_r) · P_l(E)/P_l(E_r) (no extra √(E/E_r) factor;
        // see module docstring). No broadening kernel is applied on either
        // side — both are evaluated on the same unbroadened energy grid, so
        // Doppler is not a source of discrepancy here.
        //
        // For a single isolated resonance there is no multi-level interference
        // contribution: MLBW summation degenerates to SLBW when only one
        // resonance is present (the cross-resonance interference terms in
        // SAMMY `mlb/mmlb3.f90` vanish term-by-term). The residual we expect
        // is therefore purely the algebraic difference between RM's
        // channel-matrix denominator det(I − K) (3×3 here: elastic + capture +
        // two fission channels collapse to elastic + capture for Γ_f = 0) and
        // SLBW's scalar (E − E_r) − iΓ/2 denominator. This is much smaller
        // than the ~10-15 % gap the previous comment claimed, which was a
        // symptom of a double-counted velocity factor that has since been
        // removed.
        for &e in &[6.5, 6.674, 7.0] {
            let rm = reich_moore::cross_sections_at_energy(&rm_data, e);
            let slbw = slbw_cross_sections(&slbw_data, e);

            let rel_diff_cap =
                (rm.capture - slbw.capture).abs() / rm.capture.max(slbw.capture).max(1e-10);

            // Near the peak, the formalisms should agree within ~5%.
            assert!(
                rel_diff_cap < 0.05,
                "RM vs SLBW capture differ by {:.1}% at E={} eV",
                rel_diff_cap * 100.0,
                e
            );
        }
    }

    /// Verify the SLBW NAPS=0 code path uses the channel radius formula.
    ///
    /// Same structure as the RM `test_naps_zero_uses_channel_radius_formula`:
    /// 1. NAPS=0 with AP = formula_radius matches NAPS=1 with AP = formula_radius
    ///    (confirming the formula gives the expected value)
    /// 2. NAPS=0 with a different AP still produces valid XS (no NaN/panic)
    #[test]
    fn test_slbw_naps_zero_uses_channel_radius_formula() {
        let awr: f64 = 55.345; // Fe-56-like
        let formula_radius = channel::endf_channel_radius_fm(awr);

        // NAPS=0: penetrability uses formula, phase shift uses AP (= formula here)
        let data_naps0 = ResonanceData {
            isotope: nereids_core::types::Isotope::new(26, 56).unwrap(),
            za: 26056,
            awr,
            smooth: Default::default(),
            ranges: vec![ResonanceRange {
                energy_low: 1e-5,
                energy_high: 1e5,
                resolved: true,
                formalism: ResonanceFormalism::SLBW,
                target_spin: 0.0,
                scattering_radius: formula_radius, // AP = formula → same as pen_radius
                naps: 0,
                l_groups: vec![LGroup {
                    l: 1,
                    awr,
                    apl: 0.0,
                    qx: 0.0,
                    lrx: 0,
                    resonances: vec![Resonance {
                        energy: 30000.0,
                        j: 1.5,
                        gn: 5.0,
                        gg: 1.0,
                        gfa: 0.0,
                        gfb: 0.0,
                    }],
                }],
                ap_table: None,
                r_external: vec![],
                r_matrix_limited: None,
            }],
        };

        // NAPS=1 with AP = formula_radius: both penetrability and phase use AP
        let data_naps1 = ResonanceData {
            isotope: nereids_core::types::Isotope::new(26, 56).unwrap(),
            za: 26056,
            awr,
            smooth: Default::default(),
            ranges: vec![ResonanceRange {
                energy_low: 1e-5,
                energy_high: 1e5,
                resolved: true,
                formalism: ResonanceFormalism::SLBW,
                target_spin: 0.0,
                scattering_radius: formula_radius,
                naps: 1,
                l_groups: vec![LGroup {
                    l: 1,
                    awr,
                    apl: 0.0,
                    qx: 0.0,
                    lrx: 0,
                    resonances: vec![Resonance {
                        energy: 30000.0,
                        j: 1.5,
                        gn: 5.0,
                        gg: 1.0,
                        gfa: 0.0,
                        gfb: 0.0,
                    }],
                }],
                ap_table: None,
                r_external: vec![],
                r_matrix_limited: None,
            }],
        };

        let e = 30000.0;
        let xs_naps0 = slbw_cross_sections(&data_naps0, e);
        let xs_naps1 = slbw_cross_sections(&data_naps1, e);

        // When AP equals the formula radius, NAPS=0 and NAPS=1 should
        // give identical results (both use the same radius everywhere).
        assert!(
            (xs_naps0.total - xs_naps1.total).abs() < 1e-10 * xs_naps1.total.abs().max(1.0),
            "NAPS=0 total={} vs NAPS=1 total={}: should match when AP=formula",
            xs_naps0.total,
            xs_naps1.total,
        );
        assert!(
            (xs_naps0.capture - xs_naps1.capture).abs() < 1e-10 * xs_naps1.capture.abs().max(1.0),
            "NAPS=0 capture={} vs NAPS=1 capture={}: should match when AP=formula",
            xs_naps0.capture,
            xs_naps1.capture,
        );

        // Verify finite and positive cross-sections (no NaN from formula)
        assert!(xs_naps0.total.is_finite() && xs_naps0.total > 0.0);
        assert!(xs_naps0.capture.is_finite() && xs_naps0.capture > 0.0);

        // Also verify NAPS=0 with a different AP still produces valid XS
        let data_naps0_diff_ap = ResonanceData {
            isotope: nereids_core::types::Isotope::new(26, 56).unwrap(),
            za: 26056,
            awr,
            smooth: Default::default(),
            ranges: vec![ResonanceRange {
                energy_low: 1e-5,
                energy_high: 1e5,
                resolved: true,
                formalism: ResonanceFormalism::SLBW,
                target_spin: 0.0,
                scattering_radius: 9.0, // Different from formula
                naps: 0,
                l_groups: vec![LGroup {
                    l: 1,
                    awr,
                    apl: 0.0,
                    qx: 0.0,
                    lrx: 0,
                    resonances: vec![Resonance {
                        energy: 30000.0,
                        j: 1.5,
                        gn: 5.0,
                        gg: 1.0,
                        gfa: 0.0,
                        gfb: 0.0,
                    }],
                }],
                ap_table: None,
                r_external: vec![],
                r_matrix_limited: None,
            }],
        };
        let xs_diff = slbw_cross_sections(&data_naps0_diff_ap, e);
        assert!(
            xs_diff.total.is_finite() && xs_diff.total > 0.0,
            "NAPS=0 with different AP should still produce valid XS"
        );
    }

    /// MLBW cross-sections must be non-negative for multi-resonance data.
    /// Guard: catches e^{+2iφ} phase convention bug (commit 5508fea, fixed f0eadc1).
    #[test]
    fn test_mlbw_multi_resonance_positive() {
        use crate::reich_moore::cross_sections_at_energy;
        let data = nereids_endf::resonance::test_support::hf178_mlbw_two_resonances();
        for &e in &[1.0, 5.0, 7.0, 7.8, 8.0, 10.0, 12.0, 16.9, 17.0, 20.0, 50.0] {
            let xs = cross_sections_at_energy(&data, e);
            assert!(xs.total >= 0.0, "MLBW total < 0 at E={e}: {:.4}", xs.total);
            assert!(
                xs.elastic >= 0.0,
                "MLBW elastic < 0 at E={e}: {:.4}",
                xs.elastic
            );
        }
    }

    /// Total = elastic + capture + fission for MLBW.
    /// Guard: catches optical theorem misuse (U not unitary for MLBW).
    #[test]
    fn test_mlbw_total_equals_components() {
        use crate::reich_moore::cross_sections_at_energy;
        let data = nereids_endf::resonance::test_support::hf178_mlbw_two_resonances();
        for &e in &[1.0, 5.0, 7.8, 10.0, 50.0] {
            let xs = cross_sections_at_energy(&data, e);
            let sum = xs.elastic + xs.capture + xs.fission;
            assert!(
                (xs.total - sum).abs() < 1e-10,
                "MLBW total ({:.6}) != el+cap+fis ({:.6}) at E={e}",
                xs.total,
                sum
            );
        }
    }


    #[test]
    #[should_panic(expected = "expected positive finite energy_ev")]
    fn slbw_for_range_panics_on_zero_energy() {
        let range = nereids_endf::resonance::test_support::minimal_slbw_range();
        let _ = slbw_cross_sections_for_range(&range, 0.0, 236.006, 0.0);
    }

    #[test]
    #[should_panic(expected = "expected positive finite energy_ev")]
    fn slbw_for_range_panics_on_negative_energy() {
        let range = nereids_endf::resonance::test_support::minimal_slbw_range();
        let _ = slbw_cross_sections_for_range(&range, -1.0, 236.006, 0.0);
    }

    #[test]
    #[should_panic(expected = "expected positive finite energy_ev")]
    fn slbw_for_range_panics_on_nan_energy() {
        let range = nereids_endf::resonance::test_support::minimal_slbw_range();
        let _ = slbw_cross_sections_for_range(&range, f64::NAN, 236.006, 0.0);
    }

    #[test]
    #[should_panic(expected = "expected positive finite energy_ev")]
    fn slbw_for_range_panics_on_infinite_energy() {
        let range = nereids_endf::resonance::test_support::minimal_slbw_range();
        let _ = slbw_cross_sections_for_range(&range, f64::INFINITY, 236.006, 0.0);
    }
}
