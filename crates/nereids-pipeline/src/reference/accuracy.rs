//! Test-only qualification of temperature comparisons. Agreement alone does not
//! establish accuracy when either calculation has insufficient precision.

/// Which criteria the reference can judge, before the model is evaluated.
pub struct Judgeable {
    pub bias: bool,
    pub residual: bool,
    pub slope: bool,
    pub measured: bool,
    pub reasons: Vec<String>,
}

impl Judgeable {
    /// `d` and `half` are the reference's central differences with steps of 1 K
    /// and 0.5 K. `eps` bounds its values at T + [-1, -0.5, 0, 0.5, 1] K.
    /// Each error must use at most one tenth of the comparison's error budget.
    pub fn new(d: &[f64], half: &[f64], eps: Option<[f64; 5]>, bias_limit_k: f64) -> Self {
        assert!(!d.is_empty() && d.len() == half.len());
        assert!(d.iter().chain(half).all(|x| x.is_finite()));
        assert!(bias_limit_k.is_finite() && bias_limit_k > 0.0);
        let Some(eps) = eps else {
            return Self {
                bias: false,
                residual: false,
                slope: false,
                measured: false,
                reasons: vec!["reference numerical error is not measured".into()],
            };
        };
        assert!(eps.iter().all(|x| x.is_finite() && *x >= 0.0));
        // For a cubic in T, the 1 K difference's step error is 4/3 of its
        // change from the 0.5 K difference. Include both differences' errors.
        let step_error = 4.0 / 3.0
            * (d.iter()
                .zip(half)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
                + 0.5 * (eps[0] + eps[4])
                + eps[1]
                + eps[3]);
        let largest_d = d.iter().map(|x| x.abs()).fold(0.0, f64::max);
        if largest_d == 0.0 {
            return Self {
                bias: false,
                residual: false,
                slope: false,
                measured: true,
                reasons: vec!["reference has zero temperature sensitivity".into()],
            };
        }
        // Form the ratio in scaled units: squaring D can overflow, while
        // reconstructing its RMS can underflow for sparse subnormal D.
        let scaled_rms =
            (d.iter().map(|x| (x / largest_d).powi(2)).sum::<f64>() / d.len() as f64).sqrt();
        let bias_error = (eps[2] / largest_d) / scaled_rms;
        let bias = bias_error <= 0.1 * bias_limit_k;
        let residual = eps[2] <= 0.01 * largest_d;
        let slope_error = 0.5 * (eps[0] + eps[4]) + step_error;
        let slope = slope_error <= 0.001 * largest_d;
        let mut reasons = Vec::new();
        if !bias {
            reasons.push(format!(
                "(i) eps/RMS(D) = {:.2e} K exceeds {:.2e} K",
                bias_error,
                0.1 * bias_limit_k
            ));
        }
        if !residual {
            reasons.push(format!(
                "(ii) eps = {:.2e} exceeds {:.2e}",
                eps[2],
                0.01 * largest_d
            ));
        }
        if !slope {
            reasons.push(format!(
                "(iii) slope error {slope_error:.2e} exceeds {:.2e}",
                0.001 * largest_d
            ));
        }
        Self {
            bias,
            residual,
            slope,
            measured: true,
            reasons,
        }
    }

    pub fn marks(&self) -> [bool; 3] {
        [self.bias, self.residual, self.slope]
    }
}

/// A criterion's measured discrepancy and precision budget. `numerical_error`
/// is the model's numerical error estimate, paired with its required upper bound.
/// The caller identifies how that estimate was obtained. A failed precision
/// check leaves physical accuracy unjudged; both statuses are reported.
/// `model_explains` identifies a known difference in the reference's model.
pub fn criterion(
    value: f64,
    limit: f64,
    reference_qualified: bool,
    numerical_error: Option<(f64, f64)>,
    model_explains: bool,
) -> serde_json::Value {
    let finite = value.is_finite() && limit.is_finite() && limit >= 0.0;
    let refined = numerical_error.is_some_and(|(error, bound)| {
        error.is_finite() && error >= 0.0 && bound.is_finite() && bound >= 0.0 && error <= bound
    });
    let (status, reason) = if !reference_qualified {
        ("unjudged", "reference precision is missing or insufficient")
    } else if !finite {
        ("fail", "non-finite comparison or invalid limit")
    } else if !refined {
        (
            "unjudged",
            "model numerical precision is missing or insufficient",
        )
    } else if value > limit && model_explains {
        (
            "unjudged",
            "reference model difference can explain the discrepancy",
        )
    } else if value > limit {
        ("fail", "discrepancy exceeds the limit")
    } else {
        ("pass", "qualified comparison")
    };
    let precision_status = if numerical_error.is_none() {
        "unjudged"
    } else if refined {
        "pass"
    } else {
        "fail"
    };
    serde_json::json!({"status": status, "reason": reason, "value": value,
        "limit": limit, "reference_qualified": reference_qualified,
        "numerical_error": numerical_error, "numerical_precision_status": precision_status})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measured_reference_must_resolve_the_temperature_criteria_at_any_scale() {
        {
            assert_eq!(
                Judgeable::new(&[0.001], &[0.001], Some([1e-9; 5]), 0.05).marks(),
                [true; 3]
            );
            assert_eq!(
                Judgeable::new(&[0.001], &[0.001], Some([0.1; 5]), 0.05).marks(),
                [false; 3]
            );
            assert_eq!(
                Judgeable::new(&[0.0], &[0.0], Some([0.0; 5]), 0.05).marks(),
                [false; 3]
            );
        }
        {
            // True eps/RMS(D) is 0.1 K, above the unchanged 0.005 K budget.
            let large = Judgeable::new(&[1e155], &[1e155], Some([0.0, 0.0, 1e154, 0.0, 0.0]), 0.05);
            assert!(!large.bias);
            // The sensitivity is nonzero, and zero reference error resolves it.
            // Reconstructing the tiny RMS before division would underflow.
            let d = [f64::from_bits(1), 0.0, 0.0, 0.0, 0.0];
            assert!(Judgeable::new(&d, &d, Some([0.0; 5]), 0.05).bias);
        }
    }

    #[test]
    fn precision_is_required_even_when_values_agree() {
        assert_eq!(
            criterion(f64::NAN, 1.0, true, None, false)["status"],
            "fail"
        );
        assert_eq!(
            criterion(0.0, 1.0, true, Some((0.2, 0.1)), false)["numerical_precision_status"],
            "fail"
        );
        assert_eq!(
            criterion(0.0, 1.0, false, Some((0.0, 0.1)), false)["status"],
            "unjudged"
        );
        assert_eq!(criterion(0.0, 1.0, true, None, false)["status"], "unjudged");
        assert_eq!(
            criterion(0.0, 1.0, true, Some((0.2, 0.1)), false)["status"],
            "unjudged"
        );
        assert_eq!(
            criterion(0.0, 1.0, true, Some((0.1, 0.1)), false)["status"],
            "pass"
        );
        assert_eq!(
            criterion(2.0, 1.0, true, Some((0.1, 0.1)), false)["status"],
            "fail"
        );
        assert_eq!(
            criterion(2.0, 1.0, true, Some((0.1, 0.1)), true)["status"],
            "unjudged"
        );
        assert_eq!(
            criterion(f64::NAN, 1.0, false, None, false)["status"],
            "unjudged"
        );
    }
}
