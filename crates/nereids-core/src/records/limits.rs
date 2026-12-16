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
