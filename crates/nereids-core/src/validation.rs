//! Small numeric-invariant helpers shared across NEREIDS crates.
//!
//! Each helper returns the *first* offending `(index, value)`, not a
//! formatted error; the calling crate maps it onto its own error type.

/// Locate the first element that is not finite-and-non-negative.
///
/// Detector counts (and other count-like quantities) are non-negative by
/// construction — zero is legitimate, but a NaN, ±∞, or negative entry signals
/// an upstream loader / normalisation bug.  A bare `v < 0.0` test is *not*
/// sufficient because `NaN < 0.0` is `false`; this helper therefore rejects on
/// `!v.is_finite() || v < 0.0`, pairing the order comparison with a finiteness
/// check (NaN bypasses `<`).
///
/// Returns `Err((i, v))` for the first offending element at flat index `i`, or
/// `Ok(())` if every element is finite and `>= 0.0`.  An empty iterator is
/// vacuously `Ok(())`.
pub fn first_non_finite_or_negative<I>(values: I) -> Result<(), (usize, f64)>
where
    I: IntoIterator<Item = f64>,
{
    for (i, v) in values.into_iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err((i, v));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first negative or non-finite entry is reported with its index.
    #[test]
    fn reports_first_non_finite_or_negative_entry() {
        assert!(first_non_finite_or_negative(std::iter::empty::<f64>()).is_ok());
        assert!(first_non_finite_or_negative([0.0, 1.0, 1e9, 2.5]).is_ok());
        let cases: [(&str, &[f64], (usize, f64)); 4] = [
            ("negative", &[1.0, 2.0, -3.0, 4.0], (2, -3.0)),
            ("+inf", &[1.0, f64::INFINITY], (1, f64::INFINITY)),
            ("-inf", &[f64::NEG_INFINITY], (0, f64::NEG_INFINITY)),
            (
                "negative before NaN",
                &[1.0, -1.0, 2.0, f64::NAN],
                (1, -1.0),
            ),
        ];
        for (label, values, expected) in cases {
            assert_eq!(
                first_non_finite_or_negative(values.iter().copied()),
                Err(expected),
                "{label}"
            );
        }
        // `NaN < 0.0` is false; only the `is_finite()` half of the guard catches it.
        let err = first_non_finite_or_negative([1.0, f64::NAN, 3.0]).unwrap_err();
        assert_eq!(err.0, 1);
        assert!(err.1.is_nan());
    }
}
