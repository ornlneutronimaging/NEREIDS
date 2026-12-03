//! Regression tests for the VENUS-like USR resolution operator and
//! CSR-compiled [`nereids_physics::resolution::ResolutionMatrix`].
//!
//! These tests build a synthetic SAMMY USR-format kernel via
//! [`common::synthetic_venus_usr_tab`] (see that module for the
//! ORNL-release-policy rationale that rules out vendoring the real
//! VENUS BL10 fixture). The kernel is parsed via the same
//! [`TabulatedResolution::from_text`] entry point the production
//! pipeline uses, so every stage of the SAMMY USR path is exercised
//! on every `cargo test` run.
//!
//! Each broadening-equivalence test calls [`common::assert_kernel_broadens`]
//! up front so a future regression that collapses the synthetic
//! kernel toward a delta — which would silently turn every
//! equivalence test into a vacuous identity — fails loudly at the
//! first test instead. See for the silent-no-op-via-kernel
//! shrink failure mode this pre-check guards against, and
//! for the original CI-coverage gap that motivated the synthetic
//! replacement.

mod common;

use nereids_physics::resolution::{ResolutionMatrix, ResolutionPlan, apply_r};

/// Build a `TabulatedResolution` + plan + matrix on a uniform energy
/// grid using the synthetic VENUS-like USR kernel from
/// [`common::synthetic_venus_usr_tab`]. Helper duplicated from
/// `src/resolution.rs` rather than promoted to the public API.
///
/// **Does not** call `common::assert_kernel_broadens` itself — that
/// pre-check is meaningless at small grid sizes (the synthetic
/// kernel's energy-space FWHM is sub-bin once the grid coarsens to
/// `n_grid ≤ 128` on the 7 – 200 eV range), and small-grid callers
/// like `resolution_matrix_grid_mismatch_detected` only need a valid
/// matrix to test validation-path errors. Tests that exercise the
/// actual broadening math must call
/// [`common::assert_kernel_broadens`] themselves; see the equivalence
/// tests below for the pattern.
fn build_fixture_plan_and_matrix(n_grid: usize) -> (Vec<f64>, ResolutionPlan, ResolutionMatrix) {
    let res = common::synthetic_venus_usr_tab();
    let energies: Vec<f64> = (0..n_grid)
        .map(|i| 7.0 + (200.0 - 7.0) * (i as f64) / ((n_grid - 1) as f64))
        .collect();
    let plan = res.plan(&energies).expect("build plan on sorted grid");
    let matrix = plan.compile_to_matrix();
    (energies, plan, matrix)
}

/// End-to-end row-stochasticity on the synthetic VENUS-like kernel,
/// 512-point grid.
#[test]
fn resolution_matrix_is_row_stochastic_on_venus_kernel() {
    fn max_hybrid_err(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let denom = x.abs().max(y.abs()).max(1e-12);
                (x - y).abs() / denom
            })
            .fold(0.0_f64, f64::max)
    }

    // Production-size accumulation check.
    {
        let (energies, plan, matrix) = build_fixture_plan_and_matrix(3471);
        common::assert_kernel_broadens(&plan, &energies);
        let n_grid = matrix.len();
        // Same Beer-Lambert test spectrum as the 512-point test.
        let spec: Vec<f64> = (0..n_grid)
            .map(|i| {
                let e = 7.0 + (200.0 - 7.0) * (i as f64) / ((n_grid - 1) as f64);
                let sigma = 50.0 * (-((e - 80.0).powi(2)) / 8.0).exp()
                    + 10.0 * (-((e - 150.0).powi(2)) / 4.0).exp();
                (-1.6e-4 * sigma).exp()
            })
            .collect();
        let plan_out = plan.apply(&spec);
        let matrix_out = apply_r(&matrix, &spec);
        let max_err = max_hybrid_err(&plan_out, &matrix_out);
        eprintln!(
            "3471-grid apply_r vs plan.apply observed max_hybrid_err = {:.3e} \
         (ceiling 1e-12; theoretical bound ~1e-13 per row × NNZ/entry)",
            max_err,
        );
        assert!(
            max_err < 1e-12,
            "3471-grid apply_r vs plan.apply max hybrid err = {:.3e} (expected < 1e-12)",
            max_err,
        );
    }

    let (energies, plan, matrix) = build_fixture_plan_and_matrix(512);
    common::assert_kernel_broadens(&plan, &energies);
    for i in 0..matrix.len() {
        let start = matrix.row_starts()[i] as usize;
        let end = matrix.row_starts()[i + 1] as usize;
        let row_sum: f64 = matrix.values()[start..end].iter().sum();
        assert!(
            (row_sum - 1.0).abs() < 1e-13,
            "row {} sum = {} (expected 1.0 within 1e-13)",
            i,
            row_sum,
        );
    }
}
