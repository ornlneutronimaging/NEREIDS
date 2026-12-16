use super::*;
use nereids_core::records::ShapeCheck;

impl Prepared<'_> {
    pub(super) fn shapes(
        &self,
        data: &TransmissionData<'_>,
        fit: &TransmissionFit,
        unweighted: bool,
    ) -> Vec<ShapeCheck> {
        let variance = if unweighted {
            (fit.degrees_of_freedom > 0)
                .then(|| fit.chi_square / fit.degrees_of_freedom as f64)
                .filter(|v| *v > 0. && v.is_finite())
        } else {
            Some(1.)
        };
        let free: Vec<_> = fit
            .parameters
            .iter()
            .enumerate()
            .filter(|(_, e)| e.bound != ActiveBound::Fixed)
            .collect();
        let p: Vec<_> = free.iter().map(|(_, e)| e.value).collect();
        let n = p.len();
        let interior: Vec<_> = free
            .iter()
            .enumerate()
            .filter_map(|(j, (_, e))| {
                (e.bound == ActiveBound::Free && !fit.undetermined.contains(&e.role)).then_some(j)
            })
            .collect();
        let mut covariance = vec![vec![None; n]; n];
        for (&j, row) in interior.iter().zip(&fit.covariance) {
            for (&k, &v) in interior.iter().zip(row) {
                covariance[j][k] = Some(v);
            }
        }
        let mut bounds = self.bounds.clone();
        for &j in &self.variance {
            bounds[j] = (bounds[j].0.sqrt(), bounds[j].1.sqrt());
        }
        let solver = |x: &[f64]| {
            let mut v = x.to_vec();
            for &j in &self.variance {
                v[j] = x[j].powi(2);
            }
            v
        };
        let bins = || {
            (0..self.bins)
                .filter(|&i| !data.excluded.is_some_and(|m| m[i]) && data.sigma[i].is_finite())
        };
        let score = |x: &[f64]| {
            let v = solver(x);
            let pred = self.evaluate(&v, false).ok()?;
            let mut jac = self.evaluate(&v, true).ok()?;
            let mut g = vec![0.; n];
            let mut h = vec![vec![0.; n]; n];
            for i in bins() {
                let row = &mut jac[i * n..(i + 1) * n];
                for &j in &self.variance {
                    row[j] *= 2. * x[j];
                }
                let r = (data.transmission[i] - pred[i]) / data.sigma[i];
                for j in 0..n {
                    let d = row[j] / data.sigma[i];
                    g[j] += d * r;
                    for k in 0..n {
                        h[j][k] += d * (row[k] / data.sigma[i]);
                    }
                }
            }
            Some((g, h))
        };
        let rise = |x: &[f64]| {
            let y = self.evaluate(&solver(x), false).ok()?;
            let gain = bins()
                .map(|i| {
                    let delta = (y[i] - fit.predicted[i]) / data.sigma[i];
                    let residual = (data.transmission[i] - fit.predicted[i]) / data.sigma[i];
                    delta * (delta - 2. * residual)
                })
                .sum::<f64>();
            Some(gain / variance?)
        };
        free.iter()
            .enumerate()
            .filter(|(_, (_, e))| matches!(e.role, Role::Density(_) | Role::Temperature))
            .map(|(j, (i, e))| {
                let error = e.standard_error.zip(variance).map(|(s, v)| s * v.sqrt());
                let mut check = ShapeCheck::probe(j, error, &p, &bounds, &covariance, score, rise);
                check.target = *i;
                check
            })
            .collect()
    }
}
