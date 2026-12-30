use super::{
    Bounds, CANCELLED, PoissonError, PoissonModel, Scoring, Step, active_bounds, half_deviance,
};
use crate::CountsError;
use nereids_physics::resolution::ResolutionError;

pub(super) struct Region {
    radius: Option<f64>,
    hessian: Option<Vec<Vec<f64>>>,
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(h: &[Vec<f64>], d: &[f64]) -> f64 {
    d.iter()
        .enumerate()
        .fold(0_f64, |s, (i, v)| s.hypot(h[i][i].sqrt() * v))
}

pub(super) fn predicted(score: &[f64], h: &[Vec<f64>], d: &[f64]) -> f64 {
    dot(score, d) - 0.5 * h.iter().zip(d).map(|(row, v)| v * dot(row, d)).sum::<f64>()
}

// BFGS learns curvature missing from expected information without changing the reported covariance.
fn update(mut h: Vec<Vec<f64>>, score: &[f64], next: &[f64], d: &[f64]) -> Option<Vec<Vec<f64>>> {
    let y: Vec<_> = score.iter().zip(next).map(|(a, b)| a - b).collect();
    let hd: Vec<_> = h.iter().map(|r| dot(r, d)).collect();
    let sy = dot(d, &y);
    let sh = dot(d, &hd);
    if !(sy > 0. && sh > 0.) {
        return None;
    }
    for (i, row) in h.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v += y[i] * y[j] / sy - hd[i] * hd[j] / sh;
        }
    }
    Some(h)
}

// Diagonal damping solves the scaled trust-region subproblem to 10% in radius.
fn damped(
    score: &[f64],
    h: &[Vec<f64>],
    radius: f64,
    direction: impl Fn(f64) -> Option<Vec<f64>>,
) -> Option<Vec<f64>> {
    let mut low = 0.;
    let mut high = 2.
        * score
            .iter()
            .enumerate()
            .fold(0_f64, |s, (i, v)| s.hypot(v / h[i][i].sqrt()))
        / radius;
    for _ in 0..60 {
        let lambda = f64::midpoint(low, high);
        let d = direction(lambda)?;
        let length = norm(h, &d);
        if length > radius {
            low = lambda;
        } else if length >= radius * 0.9 {
            return Some(d);
        } else {
            high = lambda;
        }
    }
    None
}

impl Region {
    pub(super) fn new() -> Self {
        Self {
            radius: None,
            hessian: None,
        }
    }

    pub(super) fn step(
        &mut self,
        fisher: &Scoring,
        model: &impl PoissonModel,
        counts: &[Option<u64>],
        p: &[f64],
        bounds: &Bounds,
        truncated: bool,
    ) -> Option<Result<Step, PoissonError>> {
        let local: Vec<_> = fisher.free.iter().map(|&j| p[j]).collect();
        let limits: Vec<_> = fisher.free.iter().map(|&j| bounds[j]).collect();
        let indices: Vec<_> = (0..local.len()).collect();
        let full = fisher
            .direction(&fisher.information, &local, &limits, &indices, 0.)
            .ok()?;
        if fisher
            .roundoff_gain(&local, &full, &fisher.information)
            .is_some()
        {
            return None;
        }
        let corrected = self.hessian.take();
        let h = corrected.as_deref().unwrap_or(&fisher.information);
        let direction =
            |set: &[usize], damping| fisher.direction(h, &local, &limits, set, damping).ok();
        let mut d = if corrected.is_some() {
            direction(&indices, 0.)?
        } else {
            full
        };
        let interior: Vec<_> = indices
            .iter()
            .copied()
            .filter(|&i| local[i] > limits[i].0 && local[i] < limits[i].1)
            .collect();
        // Only the full step can establish stationarity, before damping or restricting to a face.
        if corrected.is_some()
            && !truncated
            && let Some(pred) = fisher.roundoff_gain(&local, &d, h)
        {
            let mut trial = p.to_vec();
            for (&j, &v) in fisher.free.iter().zip(&d) {
                trial[j] = nereids_core::solver::project_step(p[j], v, bounds[j]);
            }
            match model.expected(&trial) {
                Err(CANCELLED) => return Some(Err(CANCELLED)),
                Ok(mu) if half_deviance(counts, &mu).is_ok() => {
                    let gain = fisher.reduction(counts, &mu).0;
                    let limit = super::GAIN_ROUNDOFF * fisher.fitted_deviance;
                    if gain.abs() <= limit && (gain - pred).abs() <= limit {
                        return Some(Ok(Step::Stationary));
                    }
                }
                _ => {}
            }
        }
        let mut set = &indices;
        // Stay on the face only while it supplies most of the joint predicted gain.
        if interior.len() < indices.len()
            && let Some(face) = direction(&interior, 0.)
            && predicted(&fisher.score, h, &face) > 0.5 * predicted(&fisher.score, h, &d)
        {
            d = face;
            set = &interior;
        }
        let mut size = None;
        let mut invalid = None;

        for attempt in 0..16 {
            if let Some(radius) = self.radius
                && norm(h, &d) > radius
            {
                let Some(next) = damped(&fisher.score, h, radius, |lambda| direction(set, lambda))
                else {
                    break;
                };
                d = next;
            }
            let mut length = norm(h, &d);
            let mut pred = predicted(&fisher.score, h, &d);
            if !pred.is_finite() || pred <= 0. || !length.is_finite() {
                break;
            }
            let mut trial = p.to_vec();
            for (&j, &v) in fisher.free.iter().zip(&d) {
                trial[j] = nereids_core::solver::project_step(p[j], v, bounds[j]);
            }
            if trial == p {
                break;
            }
            let mut constrained = false;
            let mut evaluate = || {
                let (mu, limit) = super::feasible_trial(model, p, &mut trial)?;
                if let Some(reason) = limit {
                    constrained = true;
                    for (v, &j) in d.iter_mut().zip(&fisher.free) {
                        *v = trial[j] - p[j];
                    }
                    length = norm(h, &d);
                    pred = predicted(&fisher.score, h, &d);
                    if truncated && super::negligible_gain(pred, fisher.fitted_deviance) {
                        return Err(PoissonError::Model(CountsError::PreOriginLimit(reason)));
                    }
                }
                let value = half_deviance(counts, &mu)?;
                let gain = fisher.reduction(counts, &mu).0;
                if !gain.is_finite() || gain / pred < 0.1 {
                    return Ok((gain, None));
                }
                let jac = match model.jacobian(&trial) {
                    Err(PoissonError::Model(CountsError::PreOriginLimit(e))) => {
                        return Err(PoissonError::Model(CountsError::Resolution(e)));
                    }
                    result => result?,
                };
                let scoring = Scoring::evaluate(
                    counts,
                    mu,
                    &jac,
                    &active_bounds(&trial, bounds),
                    model.bins(counts),
                )?;
                Ok((gain, Some((value, scoring))))
            };
            let (reduction, candidate) = match evaluate() {
                Ok(v) => v,
                Err(CANCELLED) => return Some(Err(CANCELLED)),
                Err(
                    e @ PoissonError::Model(
                        CountsError::DerivativeWorker { .. } | CountsError::PreOriginLimit(_),
                    ),
                ) => {
                    return Some(Err(e));
                }
                Err(e) => {
                    match e {
                        PoissonError::Model(CountsError::Resolution(
                            reason @ ResolutionError::ResponseSize { .. },
                        )) => size = Some(Box::new(reason)),
                        PoissonError::Model(reason @ CountsError::InvalidBin { .. }) => {
                            invalid = Some(Box::new(reason))
                        }
                        _ => {}
                    }
                    self.radius = Some(0.1 * length);
                    continue;
                }
            };
            let ratio = reduction / pred;
            // Compare both curvature models on the same accepted displacement.
            let restart = corrected.is_some() && (0.1..0.25).contains(&ratio) && {
                let gain = predicted(&fisher.score, &fisher.information, &d);
                gain > 0. && (gain - reduction).abs() <= 0.25 * gain
            };
            if restart || ratio >= 0.75 {
                self.radius = Some(self.radius.unwrap_or_default().max(length * 2.));
            } else if ratio < 0.25 {
                let slope = dot(&fisher.score, &d);
                let factor = (0.5 * slope / (slope - reduction)).clamp(0.1, 0.5);
                self.radius = Some(length * factor);
            }
            if let Some((deviance, scoring)) = candidate {
                // A negative predicted deviance cannot diagnose persistent excess curvature.
                let start_correction =
                    pred <= fisher.fitted_deviance && (attempt > 0 || ratio < 0.75);
                if !restart
                    && fisher.free == scoring.free
                    && (corrected.is_some() || start_correction)
                    && !fisher.free.iter().any(|&j| {
                        (trial[j] == bounds[j].0 || trial[j] == bounds[j].1) && trial[j] != p[j]
                    })
                {
                    self.hessian = update(h.to_vec(), &fisher.score, &scoring.score, &d);
                }
                return Some(Ok(Step::Accepted {
                    constrained,
                    parameters: trial,
                    deviance,
                    scoring,
                }));
            }
        }
        if size.is_some() || invalid.is_some() {
            Some(Ok(Step::NoDescent { invalid, size }))
        } else {
            None
        }
    }
}
