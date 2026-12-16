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
            let u = c[j][j].sqrt() * scale?;
            let ratio = c[i][i].sqrt() / variance.sqrt();
            if !(u.is_finite() && u > 0. && ratio.is_finite() && ratio > 0.) {
                return None;
            }
            let shift = (ratio * ratio - 1.).max(0.).sqrt() * (width / u).min(1.);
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
    pub requested_k: f64,
    pub effective_k: f64,
    pub first: StartResult,
    pub second: Result<StartResult, String>,
    /// Frozen variance divisor for the loss difference, absent if unavailable.
    pub variance: Option<f64>,
    pub replaced: bool,
}

impl TemperatureRetry {
    /// Retry at 900 K through 150 K and at 1 K above it, clipped to the temperature limits.
    ///
    /// Replace the first result only for a deviance gain above 1e-5 on the same grid.
    pub fn run<T, E: std::fmt::Display>(
        winner: &mut T,
        temperature: f64,
        bounds: (f64, f64),
        variance: Option<f64>,
        describe: impl Fn(&T) -> StartResult,
        solve: impl FnOnce(f64) -> Result<T, E>,
    ) -> Self {
        let requested_k: f64 = if temperature <= 150. { 900. } else { 1. };
        let effective_k = requested_k.clamp(bounds.0, bounds.1);
        let first = describe(winner);
        let mut replaced = false;
        let second = solve(effective_k)
            .map(|other| {
                let candidate = describe(&other);
                if first.level == candidate.level
                    && variance.is_some_and(|v| {
                        v.is_finite() && v > 0. && (first.loss - candidate.loss) / v > 1e-5
                    })
                {
                    *winner = other;
                    replaced = true;
                }
                candidate
            })
            .map_err(|e| e.to_string());
        Self {
            requested_k,
            effective_k,
            first,
            second,
            variance,
            replaced,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RetryStatus {
    Held,
    Attempted(TemperatureRetry),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PixelChecks {
    #[serde(default)]
    pub shape: Option<Vec<ShapeCheck>>,
    /// Effective open counts per bin for a transmission weighting warning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_counts: Option<f64>,
    pub bound_effects: Vec<BoundEffect>,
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
            bound_effects,
            temperature: retry.map_or(RetryStatus::Held, RetryStatus::Attempted),
            interior,
            conditional_covariance,
        })
    }
}
