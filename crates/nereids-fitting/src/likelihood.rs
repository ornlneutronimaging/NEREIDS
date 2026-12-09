//! Count observation laws on the model's expected arrivals.
//!
//! For first-hit counts, `C | history ~ Binomial(R, 1-exp(-mu/N))`.
//! `N` is the number of triggers and `R` the observed risk set before this
//! bin. The negative log likelihood, apart from constants, is
//! `-C log(1-exp(-mu/N)) + (R-C) mu/N`. Its score and expected information
//! are `(R*p-C)/(N*p)` and `R*q/(N²*p)`, with `q=exp(-mu/N)`, `p=1-q`.
//! Products of these conditional probabilities give the multinomial
//! first-arrival law. The counts must remain integers; live-corrected counts
//! are not observations of this law.

use crate::{error::FittingError, poisson::half_deviance};

/// Keep a representable scaled survival when exp(-lambda) is subnormal.
/// Splitting the exponent also avoids subtracting ln(scale) from lambda.
fn scaled_survival(scale: f64, lambda: f64) -> f64 {
    let q = (-lambda).exp();
    if q >= f64::MIN_POSITIVE {
        scale * q
    } else {
        let root_q = (-0.5 * lambda).exp();
        (scale * root_q) * root_q
    }
}

fn log_hit_probability(lambda: f64) -> f64 {
    if lambda <= std::f64::consts::LN_2 {
        (-(-lambda).exp_m1()).ln()
    } else {
        (-(-lambda).exp()).ln_1p()
    }
}

// (x + expm1(-x))/x and (x - log1p(x))/x, respectively. For
// 0 <= x <= 1/2 these convergent series avoid subtracting equal terms.
fn exp_remainder(x: f64) -> f64 {
    let (mut term, mut sum) = (x / 2.0, x / 2.0);
    for k in 2..200 {
        term *= -x / f64::from(k + 1);
        let next = sum + term;
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

fn log_remainder(x: f64) -> f64 {
    let (mut term, mut sum) = (x / 2.0, x / 2.0);
    for k in 2..200 {
        term *= -x * f64::from(k) / f64::from(k + 1);
        let next = sum + term;
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

// NLL(b)-NLL(a) = (R-C)d - C log(p_b/p_a), d=b-a >= 0.
// Recenter small changes on the score so large terms do not cancel.
fn first_hit_nll_change(r: f64, c: f64, a: f64, d: f64) -> f64 {
    if c == 0.0 {
        return r * d;
    }
    let missed = r - c;
    let p = -(-a).exp_m1();
    let q = (-a).exp();
    let g = -(-d).exp_m1();
    let (z, scaled_z) = if q <= 0.5 {
        (q * g / p, scaled_survival(c, a) * (g / p))
    } else if g <= p {
        ((g / p) * q, ((c * g) / p) * q)
    } else {
        return missed * d - c * (log_hit_probability(a + d) - p.ln());
    };
    let log_term = scaled_z * if z == 0.0 { 1.0 } else { z.ln_1p() / z };
    if missed == 0.0 {
        return -log_term;
    }
    if d <= 0.5 && z <= 0.5 {
        let difference = if p <= 0.5 {
            r * p - c
        } else {
            missed - scaled_survival(r, a)
        };
        let u = d / p;
        let terms = [
            difference * u,
            scaled_survival(c, a) * u * exp_remainder(d),
            scaled_z * log_remainder(z),
        ];
        let (mut sum, mut correction) = (0.0_f64, 0.0);
        for term in terms {
            let next = sum + term;
            correction += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
            sum = next;
        }
        sum + correction
    } else {
        missed * d - log_term
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Law {
    Poisson,
    FirstHit { triggers: u64, at_risk: u64 },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_hit_likelihood_changes_match_decimal() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../tests/first_hit_oracle/changes.json")).unwrap();
        for case in cases.as_array().unwrap() {
            let number = |key: &str| case[key].as_f64().unwrap();
            let (r, c, a, b) = (number("r"), number("c"), number("a"), number("b"));
            let expected = case["nll_change"].as_str().unwrap().parse::<f64>().unwrap();
            let actual = first_hit_nll_change(r, c, a, b - a);
            // Probability rounding affects the score near a stationary point.
            // Bound that arithmetic error separately from the application gate.
            let rounding = 256.0 * f64::EPSILON * ((r - c) * (b - a) + expected.abs())
                + 128.0 * f64::from_bits(1);
            assert!(
                (actual - expected).abs() <= rounding,
                "{case}: {actual} != {expected}"
            );
            if c == r && expected != 0.0 {
                assert_ne!(actual, 0.0);
            }
        }
    }

    #[test]
    fn change_metric_preserves_endpoints_and_excluded_rows() {
        let unresolved = CountObservation::first_hit(1.0, 1_u64 << 53, 1_u64 << 53).unwrap();
        assert_eq!(
            unresolved.change_between(f64::from_bits(1), f64::from_bits(1)),
            f64::INFINITY
        );
        let o = CountObservation::first_hit(1.0, 1, 1).unwrap();
        let forward = o.change_between(1.0, 1e-320);
        assert!(forward.is_finite() && (forward - 736.3685657455868).abs() < 1e-10);
        for (fine, old) in [
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (-1.0, 1.0),
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
        ] {
            assert_eq!(o.change_between(fine, old), f64::INFINITY);
            assert_eq!(o.with_weight(0.0).unwrap().change_between(fine, old), 0.0);
        }
        assert_eq!(o.change_between(1.0, 1.0), 0.0);
        assert_eq!(
            CountObservation::first_hit(0.0, 1, 0)
                .unwrap()
                .change_between(0.0, 1.0),
            0.0
        );
        let empty = CountObservation::first_hit(0.0, 100, 100).unwrap();
        assert_eq!(empty.change_between(100.0, 0.0), 100.0);
        assert_eq!(empty.change_between(0.0, 100.0), f64::INFINITY);
        let p = CountObservation::poisson(3.0)
            .unwrap()
            .with_weight(0.25)
            .unwrap();
        for fine in [0.0, 1.0, 20.0] {
            assert_eq!(
                p.change_metric(fine, 2.0),
                if fine > 0.0 {
                    4.0 * p.information(fine)
                } else {
                    0.0
                }
            );
        }
        // Squaring delta first overflows, although its rare-survival weighted
        // value and the full observed likelihood change remain finite.
        let saturated =
            CountObservation::first_hit((1_u64 << 53) as f64, 1_u64 << 53, 1_u64 << 53).unwrap();
        assert!(
            saturated
                .change_between(1e200, 745.0 * ((1_u64 << 53) as f64))
                .is_finite()
        );
    }

    #[test]
    fn first_hit_linearization_matches_decimal() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../tests/first_hit_oracle/cases.json")).unwrap();
        for case in cases.as_array().unwrap() {
            let number = |key: &str| case[key].as_str().unwrap().parse::<f64>().unwrap();
            let mu = number("arrivals");
            // The changed arithmetic concerns the rare-survival tail. Near
            // a stationary point, input rounding can dominate the residual.
            if mu / (case["triggers"].as_u64().unwrap() as f64) < 700.0 {
                continue;
            }
            let observation = CountObservation::first_hit(
                case["count"].as_f64().unwrap(),
                case["triggers"].as_u64().unwrap(),
                case["risk"].as_u64().unwrap(),
            )
            .unwrap();
            let (divisor, multiplier, residual, _) = observation.linearization(mu);
            let jacobian = if divisor == 0.0 {
                0.0
            } else {
                multiplier / divisor
            };
            for (actual, expected) in [
                (jacobian, number("root_information")),
                (residual, number("residual")),
                (jacobian * residual, number("score")),
            ] {
                assert!(
                    (actual - expected).abs()
                        <= 64.0 * f64::EPSILON * expected.abs() + 64.0 * f64::from_bits(1),
                    "{case}: {actual} != {expected}"
                );
                if expected != 0.0 {
                    assert_ne!(actual, 0.0, "lost tail {case}");
                }
            }
        }
    }
}

/// One count with its observation law and an explicit likelihood weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CountObservation {
    count: f64,
    law: Law,
    weight: f64,
}

impl CountObservation {
    /// A finite nonnegative Poisson count. Fractional counts remain supported
    /// for callers that already scale a Poisson objective by dispersion.
    pub fn poisson(count: f64) -> Result<Self, FittingError> {
        if !count.is_finite() || count < 0.0 {
            return Err(FittingError::InvalidConfig(format!(
                "observed counts must be finite and non-negative, got {count}"
            )));
        }
        Ok(Self {
            count,
            law: Law::Poisson,
            weight: 1.0,
        })
    }

    /// Raw first-hit counts in one pixel/bin, conditional on observed history.
    /// Trigger and risk counts must be exactly representable as `f64` integers.
    /// A zero risk set contains no observations and requires a zero count.
    pub fn first_hit(count: f64, triggers: u64, at_risk: u64) -> Result<Self, FittingError> {
        let mut observation = Self::poisson(count)?;
        if triggers == 0
            || triggers > (1_u64 << 53)
            || at_risk > triggers
            || count.fract() != 0.0
            || count > at_risk as f64
        {
            return Err(FittingError::InvalidConfig(format!(
                "first-hit counts need integer 0 <= count <= risk <= triggers <= 2^53 \
                 and positive triggers, got {count}, {at_risk}, {triggers}"
            )));
        }
        observation.law = Law::FirstHit { triggers, at_risk };
        Ok(observation)
    }

    /// Weight a Poisson likelihood, or exclude an observation with weight zero.
    /// First-hit likelihoods support only zero or one: an additional dispersion
    /// law is not part of the conditional-binomial acquisition model.
    pub fn with_weight(mut self, weight: f64) -> Result<Self, FittingError> {
        if !weight.is_finite()
            || weight < 0.0
            || (matches!(self.law, Law::FirstHit { .. }) && weight != 0.0 && weight != 1.0)
        {
            return Err(FittingError::InvalidConfig(
                "invalid count likelihood weight".into(),
            ));
        }
        self.weight = weight;
        Ok(self)
    }

    /// The observed count before likelihood weighting.
    pub fn count(self) -> f64 {
        self.count
    }

    /// Absolute count residual with the same weight as the objective.
    /// Excluded rows make no contribution to its rounding budget.
    pub fn misfit(self, arrivals: f64) -> f64 {
        if self.weight == 0.0 {
            0.0
        } else {
            self.weight * (self.count - self.recorded_mean(arrivals)).abs()
        }
    }

    /// Numerical prediction-change metric; delta is new minus old arrivals.
    /// Poisson retains delta² times information. First-hit uses the larger
    /// of that distance and the absolute observed negative-log-likelihood
    /// change. Summing per-row maxima bounds both sums without cancellation.
    pub fn change_metric(self, arrivals: f64, delta: f64) -> f64 {
        self.change_with_endpoints(arrivals, arrivals - delta, delta)
    }

    /// Prediction-change metric with both endpoints retained explicitly.
    pub fn change_between(self, arrivals: f64, previous: f64) -> f64 {
        self.change_with_endpoints(arrivals, previous, arrivals - previous)
    }

    fn change_with_endpoints(self, arrivals: f64, previous: f64, delta: f64) -> f64 {
        if self.weight == 0.0 {
            return 0.0;
        }
        let Law::FirstHit { triggers, at_risk } = self.law else {
            return if arrivals > 0.0 {
                delta.powi(2) * self.information(arrivals)
            } else {
                0.0
            };
        };
        if at_risk == 0 {
            return 0.0;
        }
        if !arrivals.is_finite()
            || !previous.is_finite()
            || !delta.is_finite()
            || arrivals < 0.0
            || previous < 0.0
            || (self.count > 0.0 && (arrivals == 0.0 || previous == 0.0))
        {
            return f64::INFINITY;
        }
        let (n, r) = (triggers as f64, at_risk as f64);
        let lambda = arrivals / n;
        if self.count > 0.0 && (lambda == 0.0 || previous / n == 0.0) {
            return f64::INFINITY;
        }
        if delta == 0.0 {
            return 0.0;
        }
        let p = -(-lambda).exp_m1();
        if p == 0.0 {
            return f64::INFINITY;
        }
        let root_distance = (r.sqrt() / p.sqrt()) * scaled_survival(delta.abs() / n, lambda / 2.0);
        let fisher = root_distance.powi(2);
        let likelihood =
            first_hit_nll_change(r, self.count, arrivals.min(previous) / n, delta.abs() / n).abs();
        if fisher.is_nan() || likelihood.is_nan() {
            f64::INFINITY
        } else {
            fisher.max(likelihood)
        }
    }

    /// Expected recorded count, conditional on history for first-hit data.
    /// Returns NaN for a negative or non-finite arrival prediction.
    pub fn recorded_mean(self, arrivals: f64) -> f64 {
        if !arrivals.is_finite() || arrivals < 0.0 {
            return f64::NAN;
        }
        match self.law {
            Law::Poisson => arrivals,
            Law::FirstHit { triggers, at_risk } => {
                at_risk as f64 * -(-arrivals / triggers as f64).exp_m1()
            }
        }
    }

    /// Conditional count variance, before any likelihood weight.
    /// Returns NaN for a negative or non-finite arrival prediction.
    pub fn variance(self, arrivals: f64) -> f64 {
        if !arrivals.is_finite() || arrivals < 0.0 {
            return f64::NAN;
        }
        match self.law {
            Law::Poisson => arrivals,
            Law::FirstHit { triggers, at_risk } => {
                let lambda = arrivals / triggers as f64;
                -(-lambda).exp_m1() * scaled_survival(at_risk as f64, lambda)
            }
        }
    }

    /// Half the deviance from the saturated observation model.
    /// Impossible or non-finite arrival predictions have infinite deviance.
    pub fn half_deviance(self, arrivals: f64) -> f64 {
        if !arrivals.is_finite() || arrivals < 0.0 {
            return f64::INFINITY;
        }
        if self.weight == 0.0 {
            return 0.0;
        }
        let value = match self.law {
            Law::Poisson => half_deviance(self.count, arrivals),
            Law::FirstHit { triggers, at_risk } => {
                let r = at_risk as f64;
                let lambda = arrivals / triggers as f64;
                let p = -(-lambda).exp_m1();
                let q = (-lambda).exp();
                if self.count == 0.0 {
                    r * lambda
                } else if self.count == r {
                    // log1p retains the small tail when p rounds to one.
                    if q < f64::MIN_POSITIVE {
                        // -log(1-q)/q = 1 + O(q). In this range its
                        // correction is far below binary64 rounding.
                        scaled_survival(r, lambda)
                    } else {
                        -r * if q < 0.5 { (-q).ln_1p() } else { p.ln() }
                    }
                } else {
                    let missed = r - self.count;
                    let failure = if q >= f64::MIN_POSITIVE {
                        half_deviance(missed, r * q)
                    } else {
                        // Use log(q) = -lambda before q loses precision.
                        missed * ((missed / r).ln() + lambda) - missed + scaled_survival(r, lambda)
                    };
                    half_deviance(self.count, r * p) + failure
                }
            }
        };
        self.weight * value
    }

    /// Negative-log-likelihood score with respect to expected arrivals.
    /// Returns NaN for a negative or non-finite arrival prediction.
    pub fn score(self, arrivals: f64) -> f64 {
        if !arrivals.is_finite() || arrivals < 0.0 {
            return f64::NAN;
        }
        if self.weight == 0.0 {
            return 0.0;
        }
        self.weight
            * match self.law {
                Law::Poisson => {
                    if self.count == 0.0 {
                        1.0
                    } else {
                        1.0 - self.count / arrivals
                    }
                }
                Law::FirstHit { triggers, at_risk } => {
                    let (n, r) = (triggers as f64, at_risk as f64);
                    if self.count == 0.0 {
                        return self.weight * r / n;
                    }
                    let p = -(-arrivals / n).exp_m1();
                    let difference = if p <= 0.5 {
                        r * p - self.count
                    } else {
                        (r - self.count) - scaled_survival(r, arrivals / n)
                    };
                    difference / n / p
                }
            }
    }

    /// Fisher information with respect to expected arrivals.
    /// Returns NaN for a negative or non-finite arrival prediction.
    pub fn information(self, arrivals: f64) -> f64 {
        if !arrivals.is_finite() || arrivals < 0.0 {
            return f64::NAN;
        }
        if self.weight == 0.0 {
            return 0.0;
        }
        self.weight
            * match self.law {
                Law::Poisson => 1.0 / arrivals,
                Law::FirstHit { triggers, at_risk } => {
                    if at_risk == 0 {
                        return 0.0;
                    }
                    let n = triggers as f64;
                    let p = -(-arrivals / n).exp_m1();
                    scaled_survival(at_risk as f64 / n / n, arrivals / n) / p
                }
            }
    }

    /// The negative log likelihood's slope in the law's natural parameter `η`, and the divisor `d`
    /// with `∇η = ∇μ/d`: `μ` for Poisson counts and `N·p` for first hits, `η` being `ln μ` and
    /// `ln(exp(μ/N) − 1)`. `None` where `η` is undefined or the row is excluded.
    pub(crate) fn natural(self, arrivals: f64) -> Option<(f64, f64)> {
        if self.weight == 0.0 || !(arrivals > 0.0 && arrivals.is_finite()) {
            return None;
        }
        match self.law {
            Law::Poisson => Some((self.weight * (arrivals - self.count), arrivals)),
            Law::FirstHit { triggers, at_risk } => {
                if at_risk == 0 {
                    return None;
                }
                let (n, r) = (triggers as f64, at_risk as f64);
                let p = -(-arrivals / n).exp_m1();
                if p == 0.0 {
                    return None;
                }
                let difference = if p <= 0.5 {
                    r * p - self.count
                } else {
                    (r - self.count) - scaled_survival(r, arrivals / n)
                };
                Some((self.weight * difference, n * p))
            }
        }
    }

    /// `(d − d₊)/d₊` for the [`Self::natural`] divisors `d` at arrivals `before` and `d₊` at
    /// `after`, both positive.
    pub(crate) fn divisor_change(self, before: f64, after: f64) -> f64 {
        match self.law {
            Law::Poisson => (before - after) / after,
            Law::FirstHit { triggers, .. } => {
                // p − p₊ = q₊ − q = q·expm1(−Δλ), exact where p rounds to one.
                let n = triggers as f64;
                let survival = (-(before / n)).exp() * (-((after - before) / n)).exp_m1();
                survival / -(-(after / n)).exp_m1()
            }
        }
    }

    /// Jacobian divisor and multiplier, Fisher residual, and score when the divisor is zero.
    /// Keep the survival square root separate: its reciprocal can overflow
    /// while both the weighted Jacobian and the residual remain finite.
    pub(crate) fn linearization(self, arrivals: f64) -> (f64, f64, f64, f64) {
        if self.weight == 0.0 || matches!(self.law, Law::FirstHit { at_risk: 0, .. }) {
            return (0.0, 1.0, 0.0, 0.0);
        }
        if arrivals == 0.0 {
            return (0.0, 1.0, 0.0, self.score(arrivals));
        }
        let root_weight = self.weight.sqrt();
        match self.law {
            Law::Poisson => {
                let root = arrivals.sqrt();
                (
                    root / root_weight,
                    1.0,
                    (arrivals - self.count) / root * root_weight,
                    0.0,
                )
            }
            Law::FirstHit { triggers, at_risk } => {
                let (n, r) = (triggers as f64, at_risk as f64);
                let p = -(-arrivals / n).exp_m1();
                let root_q = (-0.5 * (arrivals / n)).exp();
                let difference = if p <= 0.5 {
                    r * p - self.count
                } else {
                    (r - self.count) - scaled_survival(r, arrivals / n)
                };
                let residual = if self.count == r {
                    -r.sqrt() * root_q / p.sqrt()
                } else {
                    difference / r.sqrt() / p.sqrt() / root_q
                };
                (
                    n / r.sqrt() * p.sqrt() / root_weight,
                    root_q,
                    residual * root_weight,
                    0.0,
                )
            }
        }
    }
}
