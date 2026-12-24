use crate::poisson::{ActiveBound, PoissonFit, PoissonModel};
use crate::{CountsConfig, CountsData};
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
// HC1 (MacKinnon and White, 1985) counts one observation per profiled pair.
fn error(h: &[f64], bins: usize, free: usize) -> f64 {
    let mut sum = 0.;
    let (mut a, mut b) = (0., 0.);
    for &x in h.iter().chain(&[0., 0.]) {
        sum += (x + a + b).powi(2);
        (a, b) = (x, a);
    }
    (sum / 3. * bins as f64 / (bins - free) as f64).sqrt()
}

pub(crate) fn estimate(
    data: &CountsData,
    config: &CountsConfig,
    model: &impl PoissonModel,
    fit: &PoissonFit,
) -> CountSensitivity {
    let n = data.open.len();
    let included = |i: usize| {
        data.included(i)
            && (data.open[i] > 0
                || data.sample[i] > 0
                || data
                    .background
                    .iter()
                    .zip(config.background_scales)
                    .any(|(v, p)| p.upper > 0. && v.as_ref().is_some_and(|v| v[i] > 0.)))
    };
    let bins = (0..n).filter(|&i| included(i)).count();
    let pairs = [1, 2].map(|lag| {
        (lag..n)
            .filter(|&i| included(i) && included(i - lag))
            .count()
    });
    let free: Vec<_> = (0..fit.parameters.len())
        .filter(|&j| fit.active_bounds[j].is_none())
        .collect();
    let scores_fn = || {
        let means = model.expected(&fit.parameters).ok()?;
        let mut jac = model.jacobian(&fit.parameters).ok()?;
        for i in 0..n {
            if !included(i) {
                jac[i].fill(0.);
                continue;
            }
            for &j in &free {
                let arm = |a: usize, y: u64| {
                    let d = jac[a][j];
                    if y == 0 {
                        -d
                    } else {
                        d / means[a].sqrt() * ((y as f64 - means[a]) / means[a].sqrt())
                    }
                };
                jac[i][j] = arm(i, data.open[i]) + arm(n + i, data.sample[i]);
            }
        }
        jac.truncate(n);
        Some(jac)
    };
    let scores = std::cell::OnceCell::new();
    let target = |k: usize| {
        match fit.active_bounds[k] {
            Some(ActiveBound::Both) => return Err("Fixed parameter."),
            Some(_) => return Err("Parameter at a limit."),
            None => {}
        }
        if bins <= free.len() || pairs.contains(&0) {
            return Err("Need residual degrees of freedom and pairs one and two bins apart.");
        }
        let rows = scores
            .get_or_init(scores_fn)
            .as_ref()
            .ok_or("Projected scores unavailable.")?;
        let mut h = vec![0.; n];
        for &j in &free {
            let c = fit.covariance[k][j].ok_or("Covariance unavailable.")?;
            for (v, row) in h.iter_mut().zip(rows) {
                *v += c * row[j];
            }
        }
        let se = error(&h, bins, free.len());
        (se.is_finite() && se > 0.)
            .then_some(se)
            .ok_or("No finite positive score variance.")
    };
    let targets = (0..fit.parameters.len())
        .map(|k| match target(k) {
            Ok(se) => SensitivityError {
                robust_se: Some(se),
                reason: None,
            },
            Err(reason) => SensitivityError {
                robust_se: None,
                reason: Some(reason.into()),
            },
        })
        .collect();
    CountSensitivity {
        bins,
        pairs,
        targets,
    }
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
    assert!((error(&h, 4, 1) - 1. / 48.).abs() < 1e-15);
    let h = [1., -2., 0., 5., 2., -1., 4.];
    let mut dense = 0.;
    for (i, x) in h.iter().enumerate() {
        for (j, y) in h.iter().enumerate() {
            dense += x * y * (1. - i.abs_diff(j) as f64 / 3.).max(0.);
        }
    }
    assert!((error(&h, 6, 2).powi(2) - dense * 1.5).abs() < 1e-13);
}
