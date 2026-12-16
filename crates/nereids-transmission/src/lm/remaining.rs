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
