use super::*;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ReleaseFailure {
    Sensitive,
    Indeterminate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundEffect {
    /// Index in the fitted parameter list.
    pub target: usize,
    pub term: String,
    pub reason: ReleaseFailure,
}

impl BoundEffect {
    /// Tests each conditional variance against a release of the last covariance column.
    pub fn check(
        term: &str,
        width: f64,
        scale: Option<f64>,
        targets: &[(usize, f64)],
        released: Option<&[Vec<f64>]>,
    ) -> Vec<Self> {
        let evaluate = |i: usize, variance: f64| {
            let c = released?;
            let j = c.len().checked_sub(1)?;
            let sigma = c[j][j].sqrt();
            let u = sigma * scale?;
            let ratio = c[i][i].sqrt() / variance.sqrt();
            if !(sigma > 0. && u.is_finite() && u >= 0. && ratio.is_finite() && ratio > 0.) {
                return None;
            }
            let fraction = if u == 0. { 1. } else { (width / u).min(1.) };
            let shift = (ratio * ratio - 1.).max(0.).sqrt() * fraction;
            Some(shift >= (1. / 0.9_f64.powi(2) - 1.).sqrt())
        };
        targets
            .iter()
            .enumerate()
            .filter_map(|(i, &(target, v))| {
                let reason = match evaluate(i, v) {
                    Some(false) => return None,
                    Some(true) => ReleaseFailure::Sensitive,
                    None => ReleaseFailure::Indeterminate,
                };
                Some(Self {
                    target,
                    term: term.into(),
                    reason,
                })
            })
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StartResult {
    pub level: usize,
    pub loss: f64,
    pub status: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TemperatureRetry {
    #[serde(default)]
    pub skipped: bool,
    pub requested_k: f64,
    pub effective_k: f64,
    pub first: Result<StartResult, String>,
    #[serde(default)]
    pub compared_losses: Option<[f64; 2]>,
    pub second: Result<StartResult, String>,
    /// Frozen variance divisor for the loss difference, absent if unavailable.
    pub variance: Option<f64>,
    pub replaced: bool,
}

impl TemperatureRetry {
    /// Choose the farther endpoint in Doppler width, proportional to the square root of temperature.
    pub fn start(t: f64, (lo, hi): (f64, f64)) -> Option<f64> {
        let high = if hi.is_finite() {
            hi
        } else {
            (4. * t.max(1.)).min(f64::MAX)
        };
        let span = high.sqrt() - lo.sqrt();
        if span <= f64::EPSILON.sqrt() * high.sqrt() {
            return None;
        }
        Some(if t.sqrt() - lo.sqrt() > high.sqrt() - t.sqrt() {
            lo
        } else {
            high
        })
    }

    /// Return the selected start when the comparison was recorded.
    pub fn selected_second(&self) -> Option<bool> {
        match (&self.first, &self.second) {
            (Ok(a), Ok(b)) => {
                let [x, y] = self.compared_losses?;
                let converged = a.status == "Roundoff"
                    && matches!(b.status.as_str(), "Stationary" | "Statistical" | "StepSize");
                Some(match self.variance {
                    Some(v) if v.is_finite() && v > 0. => {
                        let gain = (x - y) / v;
                        gain > 1e-5 || (gain.abs() <= 1e-5 && converged)
                    }
                    _ => x.is_finite() && x == y && converged,
                })
            }
            _ => Some(self.first.is_err() && self.second.is_ok()),
        }
    }

    /// Compare on the finer grid and prefer convergence at equal loss.
    pub fn choose<T, E: std::fmt::Display>(
        first: Result<T, E>,
        second: Option<(f64, Result<T, E>)>,
        initial: f64,
        variance: Option<f64>,
        describe: impl Fn(&T) -> StartResult,
        evaluate: impl Fn(&T, usize) -> Option<f64>,
    ) -> Result<(T, Self), E> {
        let describe =
            |fit: &Result<T, E>| fit.as_ref().map(&describe).map_err(ToString::to_string);
        let Some((effective_k, second)) = second else {
            let record = Self {
                skipped: true,
                requested_k: initial,
                effective_k: initial,
                first: describe(&first),
                second: Err("Temperature range too narrow for a second start.".into()),
                variance,
                compared_losses: None,
                replaced: false,
            };
            return Ok((first?, record));
        };
        let mut record = Self {
            skipped: false,
            requested_k: effective_k,
            effective_k,
            first: describe(&first),
            second: describe(&second),
            variance,
            compared_losses: None,
            replaced: false,
        };
        if let (Ok(a), Ok(b)) = (&record.first, &record.second) {
            let level = a.level.max(b.level);
            record.compared_losses = if a.level == b.level {
                Some([a.loss, b.loss])
            } else {
                let loss = |fit: &Result<T, E>| {
                    evaluate(fit.as_ref().ok()?, level).filter(|x| x.is_finite())
                };
                loss(&first).zip(loss(&second)).map(|(x, y)| [x, y])
            };
        }
        record.replaced = record.selected_second().unwrap_or(false);
        let winner = if record.replaced { second? } else { first? };
        Ok((winner, record))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum RetryStatus {
    #[default]
    Unavailable,
    Held,
    TooNarrow,
    Attempted(TemperatureRetry),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PixelChecks {
    /// Deviance above the conditional mean by more than three standard deviations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_deviance: Option<bool>,
    #[serde(default)]
    pub shape: Option<Vec<ShapeCheck>>,
    /// Effective open counts per bin for a transmission weighting warning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_counts: Option<f64>,
    pub bound_effects: Vec<BoundEffect>,
    #[serde(default)]
    pub temperature: RetryStatus,
    /// Interior parameter indices in covariance order.
    pub interior: Vec<usize>,
    /// Row-major covariance conditional on held parameters and active limits.
    pub conditional_covariance: Vec<f64>,
}

impl PixelChecks {
    pub fn from_fit(
        shape: Option<Vec<ShapeCheck>>,
        effects: Option<Vec<BoundEffect>>,
        retry: Option<TemperatureRetry>,
        covariance: &[Vec<Option<f64>>],
    ) -> Option<Self> {
        let bound_effects = effects?;
        let interior: Vec<_> = covariance
            .iter()
            .enumerate()
            .filter_map(|(i, row)| row[i].map(|_| i))
            .collect();
        let mut conditional_covariance = Vec::with_capacity(interior.len().pow(2));
        for &i in &interior {
            for &j in &interior {
                conditional_covariance.push(covariance[i][j]?);
            }
        }
        Some(Self {
            shape,
            weight_counts: None,
            high_deviance: None,
            bound_effects,
            temperature: match retry {
                None => RetryStatus::Held,
                Some(r) if r.skipped => RetryStatus::TooNarrow,
                Some(r) => RetryStatus::Attempted(r),
            },
            interior,
            conditional_covariance,
        })
    }
}
