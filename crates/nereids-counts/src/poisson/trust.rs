use super::{
    Bounds, MAX_LOG_INTENSITY_STEP, PoissonError, PoissonModel, Scoring, Step, active_bounds,
    half_deviance,
};

pub(super) struct Region {
    radius: Option<f64>,
    hessian: Option<Vec<Vec<f64>>>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(h: &[Vec<f64>], d: &[f64]) -> f64 {
    d.iter()
        .enumerate()
        .fold(0_f64, |s, (i, v)| s.hypot(h[i][i].sqrt() * v))
}

fn predicted(score: &[f64], h: &[Vec<f64>], d: &[f64]) -> f64 {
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
        deviance: f64,
    ) -> Option<Result<Step, PoissonError>> {
        let local: Vec<_> = fisher.free.iter().map(|&j| p[j]).collect();
        let logs = model.log_intensities();
        let limits: Vec<_> = fisher
            .free
            .iter()
            .map(|&j| {
                let (lo, hi) = bounds[j];
                if logs.contains(&j) {
                    (
                        lo.max(p[j] - MAX_LOG_INTENSITY_STEP),
                        hi.min(p[j] + MAX_LOG_INTENSITY_STEP),
                    )
                } else {
                    (lo, hi)
                }
            })
            .collect();
        let indices: Vec<_> = (0..local.len()).collect();
        let full = fisher
            .direction(&fisher.information, &local, &limits, &indices, 0.)
            .ok()?;
        if fisher.roundoff_gain(&local, &full, deviance).is_some() {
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
        let mut set = &indices;
        // Stay on the face only while it supplies most of the joint predicted gain.
        if interior.len() < indices.len()
            && let Some(face) = direction(&interior, 0.)
            && predicted(&fisher.score, h, &face) > 0.5 * predicted(&fisher.score, h, &d)
        {
            d = face;
            set = &interior;
        }
        for attempt in 0..16 {
            if let Some(radius) = self.radius
                && norm(h, &d) > radius
            {
                d = damped(&fisher.score, h, radius, |lambda| direction(set, lambda))?;
            }
            let length = norm(h, &d);
            let pred = predicted(&fisher.score, h, &d);
            if !pred.is_finite() || pred <= 0. || !length.is_finite() {
                return None;
            }
            let mut trial = p.to_vec();
            for (&j, &v) in fisher.free.iter().zip(&d) {
                trial[j] = nereids_core::solver::project_step(p[j], v, bounds[j]);
            }
            let value = model
                .expected(&trial)
                .ok()
                .and_then(|mu| Some((half_deviance(counts, &mu).ok()?, mu)));
            let reduction = value
                .as_ref()
                .map_or(f64::NEG_INFINITY, |(v, _)| deviance - v);
            let ratio = reduction / pred;
            // Compare both curvature models on the same accepted displacement.
            let restart = (corrected.is_some() && (0.1..0.25).contains(&ratio))
                .then(|| predicted(&fisher.score, &fisher.information, &d))
                .filter(|&gain| gain > 0. && (gain - reduction).abs() < (pred - reduction).abs());
            let quality = reduction / restart.unwrap_or(pred);
            if quality < 0.25 {
                let slope = dot(&fisher.score, &d);
                let factor = (0.5 * slope / (slope - reduction)).clamp(0.1, 0.5);
                self.radius = Some(length * factor);
            } else if quality >= 0.75 {
                self.radius = Some(self.radius.unwrap_or_default().max(length * 2.));
            }
            if ratio >= 0.1 {
                // A negative predicted deviance cannot diagnose persistent excess curvature.
                let start_correction = pred <= deviance && (attempt > 0 || ratio < 0.75);
                let (deviance, mu) = value?;
                let jac = match model.jacobian(&trial) {
                    Err(e @ PoissonError::Model(crate::CountsError::DerivativeWorker { .. })) => {
                        return Some(Err(e));
                    }
                    other => other.ok()?,
                };
                let included = counts.iter().flatten().count();
                let scoring =
                    Scoring::evaluate(counts, &mu, &jac, &active_bounds(&trial, bounds), included)
                        .ok()?;
                if restart.is_none()
                    && fisher.free == scoring.free
                    && (corrected.is_some() || start_correction)
                    && !fisher.free.iter().any(|&j| {
                        (trial[j] == bounds[j].0 || trial[j] == bounds[j].1) && trial[j] != p[j]
                    })
                {
                    self.hessian = update(h.to_vec(), &fisher.score, &scoring.score, &d);
                }
                return Some(Ok(Step::Accepted {
                    parameters: trial,
                    deviance,
                    scoring,
                }));
            }
        }
        None
    }
}
