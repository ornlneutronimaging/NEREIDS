//! Small robust-statistics helpers shared across NEREIDS crates.
//!
//! Each helper returns a plain `Option`/value, not a formatted error; the
//! calling crate maps degenerate inputs onto its own error type.
//!
//! Precondition: callers pass **finite** inputs (they enforce this via
//! [`crate::validation`] before calling in).  The helpers nevertheless sort
//! with [`f64::total_cmp`], which is a total order even over NaN (NaN sorts
//! last), so a violated precondition degrades to a deterministic — if
//! meaningless — result, not a `partial_cmp` panic.

/// Consistency factor converting a median absolute deviation into a Gaussian
/// standard-deviation estimate: `sigma ≈ MAD_TO_SIGMA * MAD`.
///
/// Derivation: for X ~ N(μ, σ²), the MAD about the median satisfies
/// P(|X − μ| ≤ MAD) = 1/2, i.e. MAD = σ·Φ⁻¹(3/4) where Φ is the standard
/// normal CDF.  The consistency factor is therefore
///
///   1 / Φ⁻¹(3/4) = 1 / 0.674489750196081… = 1.482602218505601…
///
/// so that `MAD_TO_SIGMA * MAD` is an unbiased estimate of σ for Gaussian
/// data while staying robust (50% breakdown point) against outliers.
pub const MAD_TO_SIGMA: f64 = 1.482_602_218_505_601_8;

/// Median of a slice of values.
///
/// Copies the input and sorts with [`f64::total_cmp`] (total, deterministic —
/// see the module-level precondition note on NaN).  For even `n` the median
/// is the midpoint mean of the two central order statistics.
///
/// # Arguments
/// * `values` — Sample values.  Precondition: finite (callers enforce via
///   [`crate::validation`]).
///
/// # Returns
/// `Some(median)`, or `None` if `values` is empty.
pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        Some(sorted[n / 2])
    } else {
        // Even n: midpoint mean of the two central order statistics.
        Some((sorted[n / 2 - 1] + sorted[n / 2]) / 2.0)
    }
}

/// Median absolute deviation of a slice about a given center.
///
/// Computes `median(|v − center|)` with the same conventions as [`median`]
/// (total-order sort, even-`n` midpoint mean).  Note this returns the *raw*
/// MAD — multiply by [`MAD_TO_SIGMA`] to obtain a Gaussian-consistent σ
/// estimate.
///
/// # Arguments
/// * `values` — Sample values.  Precondition: finite (callers enforce via
///   [`crate::validation`]).
/// * `center` — Center to take deviations about (typically the sample
///   median).
///
/// # Returns
/// `Some(mad)`, or `None` if `values` is empty.
pub fn median_abs_deviation(values: &[f64], center: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let deviations: Vec<f64> = values.iter().map(|v| (v - center).abs()).collect();
    median(&deviations)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `median` of hand-sorted slices; even length takes the midpoint mean.
    #[test]
    fn median_matches_hand_values() {
        let cases: [(&str, &[f64], Option<f64>); 4] = [
            ("empty", &[], None),
            ("single", &[3.5], Some(3.5)),
            ("odd, unsorted", &[9.0, 1.0, 2.0], Some(2.0)),
            ("even: mean of 2 and 3", &[10.0, 3.0, 1.0, 2.0], Some(2.5)),
        ];
        for (label, values, expected) in cases {
            assert_eq!(median(values), expected, "{label}");
        }
    }

    /// `median_abs_deviation` of hand-computed |deviation| sets.
    #[test]
    fn median_abs_deviation_matches_hand_values() {
        let cases: [(&str, &[f64], f64, Option<f64>); 4] = [
            ("empty", &[], 0.0, None),
            // |dev| = {2, 1, 1, 5} → mean of 1 and 2.
            ("about 3", &[1.0, 2.0, 4.0, 8.0], 3.0, Some(1.5)),
            // |dev| = {2, 1, 0, 1, 97}: the outlier does not move the scale.
            (
                "about own median, outlier",
                &[1.0, 2.0, 3.0, 4.0, 100.0],
                3.0,
                Some(1.0),
            ),
            ("constant", &[7.0; 5], 7.0, Some(0.0)),
        ];
        for (label, values, center, expected) in cases {
            assert_eq!(median_abs_deviation(values, center), expected, "{label}");
        }
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0, 100.0]), Some(3.0));
        assert_eq!(median(&[7.0; 5]), Some(7.0));
    }

    #[test]
    fn mad_to_sigma_matches_inverse_normal_quantile() {
        // Published Φ⁻¹(3/4) to 15 significant digits.
        let q = 1.0 / MAD_TO_SIGMA;
        assert!((q - 0.674_489_750_196_081_7).abs() < 1e-15);
    }
}
