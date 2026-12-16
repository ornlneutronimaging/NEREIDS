use super::*;

impl<M: Model> Problem<'_, M> {
    pub(super) fn retained(
        &self,
        linear: &Linearization,
        last: &LmState,
        bounds: &[(f64, f64)],
        residuals: &[f64],
        roundoff: f64,
    ) -> Option<LmFit> {
        let p = &last.parameters;
        let varied: Vec<_> = (0..p.len())
            .filter(|&j| last.active_bounds[j] != ActiveBound::Fixed)
            .collect();
        if last.response_error.is_some()
            || varied.len() > residuals.len()
            || varied.iter().any(|&j| linear.scales[j] == 0.)
        {
            return None;
        }
        let limits: Vec<_> = varied
            .iter()
            .map(|&j| {
                let scale = linear.scales[j];
                ((bounds[j].0 - p[j]) * scale, (bounds[j].1 - p[j]) * scale)
            })
            .collect();
        let (score, h) = linear.quadratic(&varied);
        let (step, distance) = nereids_core::solver::remaining_step(&score, &h, &limits)?;
        let mut trial = p.clone();
        for (&j, d) in varied.iter().zip(step) {
            trial[j] = (p[j] + d / linear.scales[j]).clamp(bounds[j].0, bounds[j].1);
            if !trial[j].is_finite() {
                return None;
            }
        }
        let evaluate = |x: &[f64]| {
            let next = self.residuals(x).ok()?;
            let cost = chi_square(&next).ok()?;
            let gain: f64 = residuals
                .iter()
                .zip(&next)
                .map(|(a, b)| (a - b) * (a + b))
                .sum();
            let endpoint = self.linearize(x, &next).ok()?;
            if varied.iter().any(|&j| endpoint.scales[j] == 0.) {
                return None;
            }
            Some((cost, 0.5 * gain, endpoint))
        };
        let (cost, gain, endpoint) = evaluate(&trial)?;
        let slope = |l: &Linearization| {
            varied
                .iter()
                .map(|&j| l.gradient[j] * ((trial[j] - p[j]) * l.scales[j]))
                .sum()
        };
        let remaining_se = nereids_core::solver::retained_distance(
            last.chi_square,
            cost,
            gain,
            0.5 * roundoff,
            distance,
            (slope(linear), slope(&endpoint)),
            |t| {
                let short: Vec<_> = p
                    .iter()
                    .zip(&trial)
                    .map(|(&x, &y)| (y - x).mul_add(t, x))
                    .collect();
                if short == *p {
                    return None;
                }
                let (value, gain, _) = evaluate(&short)?;
                Some((value, gain, 0.5 * roundoff))
            },
        )?;
        let interior: Vec<_> = varied
            .iter()
            .copied()
            .filter(|&j| last.active_bounds[j] == ActiveBound::Free)
            .collect();
        Some(LmFit {
            termination: Termination::Roundoff,
            remaining_se: Some(remaining_se),
            releases: linear.releases(&interior, &last.active_bounds),
            covariance: linear.covariance(&interior).ok()?,
            degrees_of_freedom: residuals.len() - varied.len(),
            undetermined: vec![],
            state: last.clone(),
        })
    }
}

impl Linearization {
    pub(super) fn quadratic(&self, varied: &[usize]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let score: Vec<_> = varied.iter().map(|&j| self.gradient[j]).collect();
        let h: Vec<Vec<_>> = varied
            .iter()
            .map(|&i| {
                varied
                    .iter()
                    .map(|&j| dot(&self.columns[i], &self.columns[j]))
                    .collect()
            })
            .collect();
        (score, h)
    }
}

impl Trial {
    pub(super) fn termination(
        &self,
        statistical: Option<f64>,
        step_size: bool,
        roundoff: f64,
        residuals: &[f64],
    ) -> Option<Termination> {
        let loss = if step_size {
            64. * (roundoff + f64::EPSILON * self.cost)
        } else {
            self.loss_limit(statistical, roundoff, residuals)
        };
        if !(-loss..=roundoff).contains(&self.reduction) {
            return None;
        }
        match (statistical, step_size) {
            (Some(t), true) if t < roundoff => Some(Termination::StepSize),
            (Some(_), _) => Some(Termination::Statistical),
            (_, true) => Some(Termination::StepSize),
            _ => None,
        }
    }

    fn loss_limit(&self, statistical: Option<f64>, roundoff: f64, residuals: &[f64]) -> f64 {
        // Only changed rows can lose precision in a difference of squared residuals.
        let changed: f64 = self
            .residuals
            .iter()
            .zip(residuals)
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a * a)
            .sum();
        roundoff + statistical.unwrap_or(0.).min(1e-4) + 64. * f64::EPSILON * changed
    }

    pub(super) fn short_descent(
        &self,
        p: &[f64],
        linear: &Linearization,
        roundoff: f64,
        evaluate: impl Fn(Vec<f64>) -> Option<Trial>,
    ) -> Option<Termination> {
        if self.reduction >= 0. || self.predicted <= 0. || roundoff == 0. {
            return None;
        }
        let mut slope = p
            .iter()
            .zip(&self.parameters)
            .enumerate()
            .map(|(j, (a, b))| 2. * (b - a) * linear.scales[j] * linear.gradient[j])
            .sum::<f64>();
        // Stop at the first decrease so shortening cannot hide a useful step.
        let mut short = self.parameters.clone();
        for _ in 0..20 {
            for (x, &a) in short.iter_mut().zip(p) {
                *x = x.midpoint(a);
            }
            slope *= 0.5;
            let gain = evaluate(short.clone())?.reduction;
            if gain > 0. {
                return (gain <= roundoff && gain >= 0.1 * slope && slope > 0.)
                    .then_some(Termination::Statistical);
            }
        }
        None
    }
}
