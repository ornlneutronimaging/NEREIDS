//! Regression tests for the `doppler_broaden` energy-grid contract.
//!
//! `doppler_broaden` and `doppler_broaden_with_derivative` are public
//! positive, finite, strictly ascending energy grid. A malformed grid
//! would not panic but would silently propagate NaN through the FGM
//! convolution kernel (because `NaN < FLOOR` is false, bypassing the
//! per-point velocity guard) or return unspecified `partition_point`
//! indices on an unsorted slice — both yielding wrong outputs rather
//! than typed errors.
//!
//! These tests pin the typed-error contract:
//! - NaN / ±∞ / 0 / negative energies → `DopplerError::InvalidEnergy`.
//! - Non-strictly-ascending grids → `DopplerError::UnsortedEnergies`.
//! - The same contract applies to the derivative variant (which
//!   delegates to `doppler_broaden` for its forward pass).

use nereids_physics::doppler::{
    DopplerError, DopplerParams, doppler_broaden, doppler_broaden_with_derivative,
};

fn params() -> DopplerParams {
    // Pick any valid params; we never reach the convolution because
    // validation rejects the bad grid first.
    DopplerParams::new(300.0, 238.0).expect("valid params")
}

/// Expected typed error for a malformed grid.
#[derive(Debug)]
enum Expected {
    Invalid {
        index: usize,
        value: f64,
    },
    Unsorted {
        index: usize,
        previous: f64,
        current: f64,
    },
}

/// Label, derivative variant, energies, cross sections, expected error.
type Case = (&'static str, bool, Vec<f64>, Vec<f64>, Expected);

fn matches_expected(err: &DopplerError, expected: &Expected) -> bool {
    match (err, expected) {
        (
            DopplerError::InvalidEnergy { index, value },
            Expected::Invalid {
                index: want_index,
                value: want_value,
            },
        ) => {
            index == want_index && (value == want_value || (value.is_nan() && want_value.is_nan()))
        }
        (
            DopplerError::UnsortedEnergies {
                index,
                previous,
                current,
            },
            Expected::Unsorted {
                index: want_index,
                previous: want_previous,
                current: want_current,
            },
        ) => index == want_index && previous == want_previous && current == want_current,
        _ => false,
    }
}

#[test]
fn test_doppler_rejects_malformed_grids() {
    let cases: [Case; 8] = [
        (
            "NaN",
            false,
            vec![1.0, f64::NAN, 3.0],
            vec![10.0, 20.0, 30.0],
            Expected::Invalid {
                index: 1,
                value: f64::NAN,
            },
        ),
        (
            "negative",
            false,
            vec![1.0, -2.0, 3.0],
            vec![10.0, 20.0, 30.0],
            Expected::Invalid {
                index: 1,
                value: -2.0,
            },
        ),
        // E = 0 gives v = 0, which has no meaning as an incident neutron energy.
        (
            "zero",
            false,
            vec![0.0, 1.0, 2.0],
            vec![10.0, 20.0, 30.0],
            Expected::Invalid {
                index: 0,
                value: 0.0,
            },
        ),
        (
            "+inf",
            false,
            vec![1.0, 2.0, f64::INFINITY],
            vec![10.0, 20.0, 30.0],
            Expected::Invalid {
                index: 2,
                value: f64::INFINITY,
            },
        ),
        // The violation is at index 3, where 2.5 < 4.0.
        (
            "descending segment",
            false,
            vec![1.0, 2.0, 4.0, 2.5, 5.0],
            vec![10.0, 20.0, 30.0, 25.0, 50.0],
            Expected::Unsorted {
                index: 3,
                previous: 4.0,
                current: 2.5,
            },
        ),
        // Equal neighbours would give zero-width FGM segments.
        (
            "duplicate",
            false,
            vec![1.0, 2.0, 2.0, 3.0],
            vec![10.0, 20.0, 20.0, 30.0],
            Expected::Unsorted {
                index: 2,
                previous: 2.0,
                current: 2.0,
            },
        ),
        (
            "derivative NaN",
            true,
            vec![1.0, f64::NAN, 3.0],
            vec![10.0, 20.0, 30.0],
            Expected::Invalid {
                index: 1,
                value: f64::NAN,
            },
        ),
        (
            "derivative unsorted",
            true,
            vec![1.0, 3.0, 2.0],
            vec![10.0, 30.0, 20.0],
            Expected::Unsorted {
                index: 2,
                previous: 3.0,
                current: 2.0,
            },
        ),
    ];
    for (label, derivative, energies, xs, expected) in &cases {
        let err = if *derivative {
            doppler_broaden_with_derivative(energies, xs, &params()).map(|_| ())
        } else {
            doppler_broaden(energies, xs, &params()).map(|_| ())
        }
        .expect_err(label);
        assert!(
            matches_expected(&err, expected),
            "{label}: expected {expected:?}, got {err:?}"
        );
    }

    let energies = vec![1.0, 2.0, 5.0, 10.0];
    let xs = vec![10.0, 5.0, 1.0, 0.5];
    let result = doppler_broaden(&energies, &xs, &params()).expect("valid grid must succeed");
    assert_eq!(result.len(), energies.len());
    for v in &result {
        assert!(v.is_finite() && *v >= 0.0, "got non-finite/neg result {v}");
    }
}
