use serde::{Deserialize, Serialize};

/// Dependence sensitivity in covariance order on the fitted face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CountSensitivity {
    pub version: u32,
    #[serde(default)]
    pub software: String,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub excluded: Option<Vec<usize>>,
    #[serde(default)]
    pub cautions: Vec<String>,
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
    pub fn complete(&mut self) {
        let concentrated = self
            .targets
            .iter()
            .any(|t| t.effective_bins.is_some_and(|b| b <= 26.));
        self.short_spectrum |= self.bins <= 64 || concentrated;
        let mut cautions:Vec<String> = vec![
        "The robust error checks dependence between neighbouring pixels and up to two time bins apart. It can be smaller than the Poisson error. For short simulated spectra with independent counts, the Poisson error was more reliable.".into(),
        "At low counts the robust error can be too small even for long spectra.".into(),
    ];
        if let Some([a, b]) = self.lag_two_us {
            let span = if a == b {
                format!("{a:.4e}")
            } else {
                format!("{a:.4e}–{b:.4e}")
            };
            cautions.push(format!(
                "Bin centres two positions apart are separated by {span} µs."
            ));
        }
        if self.short_spectrum {
            let bins = self.bins;
            let unit = if bins == 1 { "bin" } else { "bins" };
            let why = if bins <= 64 {
                format!("Short spectrum ({bins} {unit})")
            } else if concentrated {
                "At most 26 effective bins for at least one estimate".into()
            } else {
                "Short spectrum".into()
            };
            cautions.push(format!(
                "{why}. In simulations with 16 and 64 bins, 79.67% to 93.47% of estimates fell within two robust errors of the true value, below the expected 95.45%."
            ));
        }
        if self.conditional {
            cautions.push("Conditional on the fitted limits.".into());
        }
        if self.provisional {
            cautions
                .push("Provisional result at numerical resolution. Check score imbalance.".into());
        }
        if self.excluded.is_none() {
            cautions.push("The excluded bins were not recorded.".into());
        }
        for note in cautions {
            if !self.cautions.contains(&note) {
                self.cautions.push(note)
            }
        }
    }

    pub fn matches_support(
        &self,
        n: usize,
        masked: &[bool],
        fitted: &[bool],
        [sample, open]: [&[u64]; 2],
        shapes: &[Option<Vec<f64>>; 2],
        scales: [super::FitParameter; 2],
    ) -> bool {
        use super::FitParameter;
        if fitted.len() != n
            || (!masked.is_empty() && masked.len() != n)
            || shapes.iter().flatten().any(|v| v.len() != n)
            || masked.iter().zip(fitted).any(|(&skip, &used)| skip && used)
        {
            return false;
        }
        let background = |i: usize| {
            shapes.iter().zip(scales).any(|(shape, scale)| {
                let upper = match scale {
                    FitParameter::Fixed(value) => value,
                    FitParameter::Free { upper, .. } => upper.unwrap_or(f64::INFINITY),
                };
                upper > 0. && shape.as_ref().is_some_and(|v| v[i] > 0.)
            })
        };
        let included = |i: usize| {
            fitted[i] && (sample.get(i) != Some(&0) || open.get(i) != Some(&0) || background(i))
        };
        if let Some(indices) = &self.excluded {
            return indices.iter().copied().eq((0..n).filter(|&i| !included(i)));
        }
        self.bins == (0..n).filter(|&i| included(i)).count()
            && (1..=2).all(|lag| {
                self.pairs[lag - 1]
                    == (lag..n)
                        .filter(|&i| included(i) && included(i - lag))
                        .count()
            })
    }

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
            && self.excluded.as_ref().is_none_or(|excluded| {
                if excluded.len() != n - b
                    || excluded.iter().any(|&k| k >= n)
                    || excluded.windows(2).any(|v| v[0] >= v[1])
                {
                    return false;
                }
                let kept = |i| excluded.binary_search(&i).is_err();
                (1..=2).all(|lag| {
                    self.pairs[lag - 1] == (lag..n).filter(|&i| kept(i) && kept(i - lag)).count()
                })
            })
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
