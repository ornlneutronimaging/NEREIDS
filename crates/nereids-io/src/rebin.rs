//! Rebinning: coarsen the TOF axis by an integer factor.
//!
//! Counts in adjacent bins are summed, and the merged bins keep every
//! `factor`-th edge. Rebinning needs bin edges: a merged bin's position
//! depends on the widths of the bins it merges, which centres do not give.

use ndarray::{Array3, Axis, s};

/// Rebin a 3D counts array along axis 0 by summing groups of `factor` slices.
///
/// Remainder slices at the end are summed into the last output bin.
/// Returns the original array unchanged if `factor < 2`.
///
/// **NaN handling**: NaN values propagate through the sum — any NaN in a
/// group produces NaN in that output bin. This matches ndarray semantics.
pub fn rebin_counts(data: &Array3<f64>, factor: usize) -> Array3<f64> {
    if factor < 2 {
        return data.clone();
    }
    let n_old = data.shape()[0];
    let height = data.shape()[1];
    let width = data.shape()[2];
    let n_new = n_old.div_ceil(factor);
    let mut out = Array3::<f64>::zeros((n_new, height, width));
    for i in 0..n_new {
        let start = i * factor;
        let end = (start + factor).min(n_old);
        out.slice_mut(s![i, .., ..])
            .assign(&data.slice(s![start..end, .., ..]).sum_axis(Axis(0)));
    }
    out
}

/// Rebin bin edges by keeping every `factor`-th edge, always including
/// the final edge.
///
/// Input: N+1 edges for N bins.
/// Output: ceil(N/factor)+1 edges for ceil(N/factor) bins.
///
/// Returns the original edges unchanged if `factor < 2`.
pub fn rebin_edges(edges: &[f64], factor: usize) -> Vec<f64> {
    if factor < 2 || edges.len() <= 1 {
        return edges.to_vec();
    }
    let mut out: Vec<f64> = edges.iter().step_by(factor).copied().collect();
    // Always include the final edge
    if out.last() != edges.last() {
        out.push(*edges.last().unwrap());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn counts_conservation() {
        let cases: [(&str, Array3<f64>, usize, [usize; 3]); 4] = [
            (
                "even division",
                Array3::from_shape_fn((6, 2, 3), |(t, y, x)| (t + y + x) as f64),
                2,
                [3, 2, 3],
            ),
            (
                "7 bins / 3 keeps the remainder",
                Array3::from_shape_fn((7, 2, 2), |(t, _y, _x)| t as f64 + 1.0),
                3,
                [3, 2, 2],
            ),
            (
                "factor above n_bins gives one bin",
                Array3::from_shape_fn((4, 2, 2), |(t, _y, _x)| t as f64),
                100,
                [1, 2, 2],
            ),
            ("empty array", Array3::<f64>::zeros((0, 2, 2)), 3, [0, 2, 2]),
        ];
        for (label, data, factor, shape) in cases {
            let rebinned = rebin_counts(&data, factor);
            assert_eq!(rebinned.shape(), &shape, "{label}");
            assert!((rebinned.sum() - data.sum()).abs() < 1e-10, "{label}");
        }
    }

    #[test]
    fn counts_identity_below_two_and_nan_propagation() {
        let data = Array3::from_shape_fn((5, 2, 2), |(t, y, x)| (t * 10 + y + x) as f64);
        assert_eq!(rebin_counts(&data, 1), data, "factor 1");
        let data = Array3::from_shape_fn((4, 1, 1), |(t, _, _)| t as f64);
        assert_eq!(rebin_counts(&data, 0), data, "factor 0");

        let mut data = Array3::from_shape_fn((4, 1, 1), |(t, _, _)| t as f64);
        data[[1, 0, 0]] = f64::NAN;
        let rebinned = rebin_counts(&data, 2);
        assert!(rebinned[[0, 0, 0]].is_nan());
        assert!((rebinned[[1, 0, 0]] - 5.0).abs() < 1e-10);
    }

    #[test]
    fn edges_keep_every_factor_th_and_the_last() {
        let cases: [(&str, Vec<f64>, usize, Vec<f64>); 4] = [
            (
                "even division",
                vec![0.0, 1.0, 2.0, 3.0, 4.0],
                2,
                vec![0.0, 2.0, 4.0],
            ),
            (
                "remainder appends the last edge",
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                2,
                vec![0.0, 2.0, 4.0, 5.0],
            ),
            ("factor 1", vec![1.0, 2.0, 3.0], 1, vec![1.0, 2.0, 3.0]),
            (
                "factor 0",
                vec![0.0, 1.0, 2.0, 3.0],
                0,
                vec![0.0, 1.0, 2.0, 3.0],
            ),
        ];
        for (label, edges, factor, expected) in cases {
            assert_eq!(rebin_edges(&edges, factor), expected, "{label}");
        }
    }
}
