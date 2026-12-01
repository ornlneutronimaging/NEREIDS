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

#[derive(Debug, Clone, Copy, PartialEq)]
enum Law {
    Poisson,
    FirstHit { triggers: u64, at_risk: u64 },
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
            Law::FirstHit { triggers, .. } => {
                self.recorded_mean(arrivals) * (-arrivals / triggers as f64).exp()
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
                    -r * if q < 0.5 { (-q).ln_1p() } else { p.ln() }
                } else {
                    let missed = r - self.count;
                    let failure = if q > 0.0 {
                        half_deviance(missed, r * q)
                    } else {
                        // log(q) = -lambda remains finite after q underflows.
                        missed * ((missed / r).ln() + lambda) - missed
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
                    let q = (-arrivals / n).exp();
                    let p = -(-arrivals / n).exp_m1();
                    let difference = if p <= 0.5 {
                        r * p - self.count
                    } else {
                        (r - self.count) - r * q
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
                    at_risk as f64 / n / n * (-arrivals / n).exp() / p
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
                let q = (-arrivals / n).exp();
                let difference = if p <= 0.5 {
                    r * p - self.count
                } else {
                    (r - self.count) - r * q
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
