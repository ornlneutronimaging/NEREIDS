use serde::{Deserialize, Serialize};

/// Dependence sensitivity in covariance order on the fitted face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CountSensitivity {
    pub version: u32,
    pub bins: usize,
    pub observations: usize,
    pub interior: usize,
    pub factor: Option<f64>,
    pub weights: [f64; 3],
    pub pairs: [usize; 2],
    /// Minimum and maximum lag-two separation of included bin centres in microseconds.
    #[serde(default)]
    pub lag_two_us: Option<[f64; 2]>,
    pub conditional: bool,
    pub provisional: bool,
    pub short_spectrum: bool,
    pub targets: Vec<TargetSensitivity>,
}

/// Two-lag sensitivity of a scalar target to dependence between counts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetSensitivity {
    pub robust_se: Option<f64>,
    pub reason: Option<String>,
    pub effective_bins: Option<f64>,
    pub imbalance: Option<f64>,
    pub lag_products: Option<[f64; 2]>,
}

impl CountSensitivity {
    pub fn consistent(&self, estimates: &[super::Estimate], names: &[String], n: usize) -> bool {
        let b = self.bins;
        let q = self.interior;
        let factor =
            (b > 1 && b > q).then(|| b as f64 / (b - 1) as f64 * (b - 1) as f64 / (b - q) as f64);
        let close = |x: f64, y: f64| x.is_finite() && (x - y).abs() <= 16. * f64::EPSILON * y;
        self.version == 1
            && b > 0
            && b <= n
            && self.observations == b
            && self.targets.len() == estimates.len()
            && !estimates.is_empty()
            && estimates.iter().map(|e| &e.name).eq(names)
            && q <= estimates
                .iter()
                .filter(|e| e.bound == super::Bound::Free)
                .count()
            && self.conditional
                == estimates
                    .iter()
                    .any(|e| matches!(e.bound, super::Bound::Lower | super::Bound::Upper))
            && self.factor.is_some() == factor.is_some()
            && self.factor.zip(factor).is_none_or(|(x, y)| close(x, y))
            && self
                .weights
                .into_iter()
                .zip([1., 2. / 3., 1. / 3.])
                .all(|(x, y)| close(x, y))
            && self.pairs.iter().enumerate().all(|(i, &v)| {
                let possible = n.saturating_sub(i + 1);
                v <= possible.min(b - 1) && v >= possible.saturating_sub((n - b).saturating_mul(2))
            })
            && self
                .lag_two_us
                .is_none_or(|[lo, hi]| self.pairs[1] > 0 && lo > 0. && lo <= hi && hi.is_finite())
            && self.targets.iter().zip(estimates).all(|(t, e)| {
                t.effective_bins
                    .is_none_or(|x| x > 0. && x <= b as f64 * (1. + f64::EPSILON.sqrt()))
                    && t.imbalance.is_none_or(f64::is_finite)
                    && t.lag_products
                        .is_none_or(|p| p.into_iter().all(f64::is_finite))
                    && match t.robust_se {
                        Some(x) => {
                            x.is_finite()
                                && x >= 0.
                                && e.bound == super::Bound::Free
                                && q > 0
                                && factor.is_some()
                                && !self.pairs.contains(&0)
                                && t.effective_bins.is_some()
                                && t.reason.is_none()
                        }
                        None => t.reason.as_ref().is_some_and(|s| !s.trim().is_empty()),
                    }
            })
    }
}
