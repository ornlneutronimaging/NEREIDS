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

use nereids_physics::resolution::{
    ResolutionError, ResolutionMatrix, ResolutionPlan, apply_r, apply_resolution_with_matrix,
    test_support,
};

fn assert_bit_exact(reference: &[f64], actual: &[f64], label: &str) {
    assert_eq!(reference.len(), actual.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in reference.iter().zip(actual.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: element {i} mismatch: reference={a:.17e} actual={b:.17e}"
        );
    }
}

/// Hybrid abs+rel tolerance used across equivalence tests.  Guards
/// against the `a ≈ 0` trap where `a.abs().max(1e-300)` produces
/// meaningless relative errors for genuinely-zero reference values.
fn max_hybrid_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let denom = x.abs().max(y.abs()).max(1e-12);
            (x - y).abs() / denom
        })
        .fold(0.0_f64, f64::max)
}

/// Build a `TabulatedResolution` + plan + matrix on a uniform energy
/// grid using the synthetic VENUS-like USR kernel from
/// [`common::synthetic_venus_usr_tab`].
///
/// **Does not** call `common::assert_kernel_broadens` itself — that
/// pre-check is meaningless at small grid sizes (the synthetic
/// kernel's energy-space FWHM is sub-bin once the grid coarsens to
/// `n_grid ≤ 128` on the 7 – 200 eV range), and small-grid callers
/// like `apply_resolution_with_matrix_rejects_mismatched_inputs` only need a valid
/// matrix to test validation-path errors. Tests that exercise the
/// actual broadening math must call
/// [`common::assert_kernel_broadens`] themselves; see the equivalence
/// test below for the pattern.
fn build_fixture_plan_and_matrix(n_grid: usize) -> (Vec<f64>, ResolutionPlan, ResolutionMatrix) {
    let res = common::synthetic_venus_usr_tab();
    let energies: Vec<f64> = (0..n_grid)
        .map(|i| 7.0 + (200.0 - 7.0) * (i as f64) / ((n_grid - 1) as f64))
        .collect();
    let plan = res.plan(&energies).expect("build plan on sorted grid");
    let matrix = plan.compile_to_matrix();
    (energies, plan, matrix)
}

// ── Tests ─────────────────────────────────────────────────────────

/// The fast broadening paths agree with their references on the synthetic
/// VENUS-like USR kernel: two-pointer presorted walk bit-exact against the
/// binary-search reference, and CSR `apply_r` within 1e-12 of `plan.apply`.
#[test]
fn venus_usr_fast_paths_match_reference() {
    let tab = common::synthetic_venus_usr_tab();

    // Production-like grid: uniform 7..200 eV with ~3500 bins
    let n = 3471;
    let energies: Vec<f64> = (0..n)
        .map(|i| 7.0 + i as f64 * ((200.0 - 7.0) / (n - 1) as f64))
        .collect();
    let plan = tab.plan(&energies).expect("build plan on sorted grid");
    common::assert_kernel_broadens(&plan, &energies);
    // Resonance-dip spectrum (toy model, exercises the math regardless
    // of actual Hf σ, which is what we want for an interp test).
    let spectrum: Vec<f64> = energies
        .iter()
        .map(|&e| {
            1.0 - 0.8 * (-((e - 7.8).powi(2) / 0.01)).exp()
                - 0.5 * (-((e - 13.9).powi(2) / 0.04)).exp()
                - 0.6 * (-((e - 22.4).powi(2) / 0.1)).exp()
        })
        .collect();

    let reference = test_support::broaden_presorted_reference(&tab, &energies, &spectrum);
    let actual = test_support::broaden_presorted(&tab, &energies, &spectrum);
    assert_bit_exact(&reference, &actual, "venus_usr_synthetic_resolution");

    // CSR matvec vs plan apply on Beer-Lambert spectra; the 3471-bin grid
    // has many entries per row, so it bounds summation-order error at scale.
    let beer_lambert = |n_grid: usize, n_density: f64| -> Vec<f64> {
        (0..n_grid)
            .map(|i| {
                let e = 7.0 + (200.0 - 7.0) * (i as f64) / ((n_grid - 1) as f64);
                let sigma = 50.0 * (-((e - 80.0).powi(2)) / 8.0).exp()
                    + 10.0 * (-((e - 150.0).powi(2)) / 4.0).exp();
                (-n_density * sigma).exp()
            })
            .collect()
    };
    let cases: [(usize, &[f64]); 2] = [(512, &[1e-5, 1e-4, 1.6e-4, 1e-3]), (3471, &[1.6e-4])];
    for (n_grid, densities) in cases {
        let (energies, plan, matrix) = build_fixture_plan_and_matrix(n_grid);
        common::assert_kernel_broadens(&plan, &energies);
        for &n_density in densities {
            let spec = beer_lambert(matrix.len(), n_density);
            let plan_out = plan.apply(&spec);
            let matrix_out = apply_r(&matrix, &spec);
            let max_err = max_hybrid_err(&plan_out, &matrix_out);
            assert!(
                max_err < 1e-12,
                "grid {n_grid}, density n={n_density:.1e}: apply_r vs plan.apply \
                 max hybrid err {max_err:.3e} (expected < 1e-12)",
            );
        }
    }
}

/// CSR structure on the synthetic VENUS-like kernel: rows sum to one and
/// column indices are strictly ascending within each row.
#[test]
fn resolution_matrix_structure_on_venus_kernel() {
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

    let (_energies, _plan, matrix) = build_fixture_plan_and_matrix(256);
    for i in 0..matrix.len() {
        let start = matrix.row_starts()[i] as usize;
        let end = matrix.row_starts()[i + 1] as usize;
        let row_cols = &matrix.col_indices()[start..end];
        for w in row_cols.windows(2) {
            assert!(
                w[0] < w[1],
                "row {} col_indices not strictly ascending: {:?}",
                i,
                row_cols,
            );
        }
    }
}

#[test]
fn apply_resolution_with_matrix_rejects_mismatched_inputs() {
    let (energies, _plan, matrix) = build_fixture_plan_and_matrix(128);
    let spec = vec![1.0_f64; matrix.len()];

    // Same grid → passes.
    let ok = apply_resolution_with_matrix(&energies, &matrix, &spec);
    assert!(ok.is_ok());

    // Perturb one energy → MatrixGridMismatch with the offending index.
    let mut mutated = energies.clone();
    mutated[37] += 1e-12;
    let err = apply_resolution_with_matrix(&mutated, &matrix, &spec)
        .expect_err("grid mismatch must error");
    assert_eq!(
        err,
        ResolutionError::MatrixGridMismatch {
            first_diff_index: 37,
        }
    );

    let (energies, _plan, matrix) = build_fixture_plan_and_matrix(64);
    let short_spec = vec![1.0_f64; matrix.len() - 1];
    let err = apply_resolution_with_matrix(&energies, &matrix, &short_spec)
        .expect_err("length mismatch must error");
    assert!(matches!(err, ResolutionError::LengthMismatch { .. }));
}
