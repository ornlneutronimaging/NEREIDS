use crate::CountsData;
use crate::poisson::{ActiveBound, PoissonFit, PoissonModel};
use nereids_core::records::{CountSensitivity, SensitivityError};

#[derive(Clone, Copy)]
pub(crate) enum Output {
    Spectrum,
    Pixel(bool),
}

impl Output {
    pub(crate) fn spectra(self) -> bool {
        !matches!(self, Self::Pixel(false))
    }
}

// Newey and West (1987), two lags. Padded three-bin sums give weights 1, 2/3, 1/3.
fn error(h: &[f64]) -> f64 {
    let mut sum = 0.;
    let (mut a, mut b) = (0., 0.);
    for &x in h.iter().chain(&[0., 0.]) {
        sum += (x + a + b).powi(2);
        (a, b) = (x, a);
    }
    (sum / 3.).sqrt()
}

pub(crate) fn estimate(
    data: &CountsData,
    model: &impl PoissonModel,
    fit: &PoissonFit,
    fitted: &crate::model::CountsModel<'_>,
) -> CountSensitivity {
    let n = data.open.len();
    let offset = fit.parameters.len() - fitted.parameters.len();
    let spectra = fitted.spectra(&fit.parameters[offset..]).ok();
    let means = spectra.map(|mut s| {
        s.open.extend(s.sample);
        (s.open, s.transmission)
    });
    let included = |i: usize| {
        data.included(i)
            && (data.open[i] > 0
                || data.sample[i] > 0
                || means
                    .as_ref()
                    .is_some_and(|(m, _)| m[i] > 0. || m[n + i] > 0.))
    };
    let bins = (0..n).filter(|&i| included(i)).count();
    let pairs = [1, 2].map(|lag| {
        (lag..n)
            .filter(|&i| included(i) && included(i - lag))
            .count()
    });
    let mut report = CountSensitivity {
        dip_temperatures: vec![],
        temperature_error_with_scatter: None,
        note: "Robust SE measures sensitivity to dependence up to two bins apart. A smaller second error does not mean a more precise value. Neither error gives calibrated intervals under dependence or weak identification.".into(),
        bins,
        pairs,
        targets: Vec::new(),
    };
    let free: Vec<_> = (0..fit.parameters.len())
        .filter(|&j| fit.active_bounds[j].is_none())
        .collect();
    let mut separate_arms = false;
    let mut lev = vec![0.; n];
    // Pair scores before windowing, keeping holes at their original indices.
    let mut project = || {
        let (mu, _) = means.as_ref()?;
        let jac = model.jacobian(&fit.parameters).ok()?;
        // At zero beam each free background needs its own leverage.
        let only = |a: usize, b: usize| free.iter().any(|&j| jac[a][j] != 0. && jac[b][j] == 0.);
        separate_arms = data.background.iter().all(Option::is_some)
            && (0..n).any(|i| included(i) && only(i, n + i) && only(n + i, i));
        let mut rows = vec![Vec::new(); fit.parameters.len()];
        for &k in &free {
            let mut row = vec![(0., 0.); n];
            for (i, (h, v)) in row.iter_mut().enumerate() {
                if !included(i) {
                    continue;
                }
                for (a, y) in [(i, data.open[i]), (n + i, data.sample[i])] {
                    let mut projected = 0.;
                    for &j in &free {
                        projected += fit.covariance[k][j]? * jac[a][j];
                    }
                    if mu[a] == 0. && projected == 0. {
                        continue;
                    }
                    let d = projected / mu[a].sqrt();
                    *h += d * ((y as f64 - mu[a]) / mu[a].sqrt());
                    *v += d * d;
                    lev[i] += d * (jac[a][k] / mu[a].sqrt());
                }
            }
            rows[k] = row;
        }
        Some((rows, jac))
    };
    let rows = project();
    let target = |k: usize, effective: &mut Option<f64>| -> Result<f64, String> {
        match fit.active_bounds[k] {
            Some(ActiveBound::Both) => return Err("Fixed parameter.".into()),
            Some(_) => return Err("Parameter at a limit.".into()),
            None => {}
        }
        let row = &rows.as_ref().ok_or("Projected scores unavailable.")?.0[k];
        let var = row.iter().map(|&(_, v)| v).sum::<f64>();
        let concentration = row.iter().map(|&(_, v)| (v / var).powi(2)).sum::<f64>();
        if !(concentration > 0. && concentration.is_finite()) || bins == 0 {
            return Err("No finite information.".into());
        }
        let count = concentration.recip().clamp(1., bins as f64);
        *effective = Some(count);
        if separate_arms {
            return Err(
                "A bin with zero fitted beam depends on both free background scales.".into(),
            );
        }
        report.support(free.len(), count)?;
        // HC3 (MacKinnon and White, 1985), with the profiled pair as one observation.
        let mut h = Vec::with_capacity(n);
        for (&(x, _), &l) in row.iter().zip(&lev) {
            if !l.is_finite() || 1. - l <= f64::EPSILON.sqrt() {
                return Err("A single bin determines a fitted term.".into());
            }
            h.push(x / (1. - l));
        }
        let se = error(&h);
        (se.is_finite() && se > var.sqrt() * f64::EPSILON.sqrt())
            .then_some(se)
            .ok_or_else(|| "No score variation above numerical noise.".into())
    };
    report.targets = (0..fit.parameters.len())
        .map(|k| {
            let mut effective_bins = None;
            let result = target(k, &mut effective_bins);
            SensitivityError {
                effective_bins,
                robust_se: result.as_ref().ok().copied(),
                reason: result.err(),
            }
        })
        .collect();
    let t = offset + fitted.norm_start - 1;
    if let (Some((mu, transmission)), Some((_, jac))) = (means, rows)
        && free.contains(&t)
        && !separate_arms
    {
        report.temperature_error_with_scatter = crate::poisson::dips::estimate(
            &mut report,
            fit,
            t,
            &data.observed(),
            &mu,
            &transmission,
            &jac,
        );
    }
    report
}

pub(crate) fn rescale_width(target: &mut SensitivityError, scale: f64) {
    if let Some(se) = target.robust_se {
        let width_se = se / scale;
        target.robust_se = (width_se.is_finite() && width_se > 0.).then_some(width_se);
        if target.robust_se.is_none() {
            target.reason = Some("Width conversion unavailable.".into());
        }
    }
}

#[cfg(test)]
pub(crate) fn dense_check() {
    let h = [1., 0., -1., 0.].map(|x| x / 64.);
    for (total, expected) in [(720., 0.024072764955161714), (540., 0.03614010987294833)] {
        let mut adjusted = h;
        for (x, counts) in adjusted.iter_mut().zip([170., 180., 190., 180.]) {
            *x *= 720. / (total - counts);
        }
        assert!((error(&adjusted) - expected).abs() < 1e-15);
    }
    let h = [1., -2., 0., 5., 2., -1., 4.];
    let mut dense = 0.;
    for (i, x) in h.iter().enumerate() {
        for (j, y) in h.iter().enumerate() {
            dense += x * y * (1. - i.abs_diff(j) as f64 / 3.).max(0.);
        }
    }
    assert!((error(&h).powi(2) - dense).abs() < 1e-13);
}
