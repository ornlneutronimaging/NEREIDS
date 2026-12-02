//! Conservation and production-grid parity for a synthetic VENUS-like USR kernel.
//!
//! The fixture has finite broadening. An accidental identity operator must fail
//! the broadening check before it reaches the conservation or parity assertion.

mod common;

use nereids_physics::resolution::{ResolutionMatrix, ResolutionPlan, apply_r};

/// Build a parsed kernel, plan, and matrix on a uniform grid in eV.
/// The caller checks that the grid resolves finite broadening.
fn build_fixture_plan_and_matrix(n_grid: usize) -> (Vec<f64>, ResolutionPlan, ResolutionMatrix) {
    let res = common::synthetic_venus_usr_tab();
    let energies: Vec<f64> = (0..n_grid)
        .map(|i| 7.0 + (200.0 - 7.0) * (i as f64) / ((n_grid - 1) as f64))
        .collect();
    let plan = res.plan(&energies).expect("build plan on sorted grid");
    let matrix = plan.compile_to_matrix();
    (energies, plan, matrix)
}

/// Row stochasticity on 512 points and accumulation parity on 3,471 points.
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
