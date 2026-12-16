use crate::dependence::Window;
use crate::poisson::{PoissonFit, PoissonModel};
use crate::{ActiveBound, CountsData, CountsTermination};
use nereids_core::records::{CountSensitivity, TargetSensitivity};

pub(crate) fn region(
    data: &CountsData,
    model: &impl PoissonModel,
    fit: &PoissonFit,
) -> CountSensitivity {
    let n = data.open.len();
    let mut support = Window::default();
    for i in 0..n {
        support.push(usize::from(data.included(i)), 0., 0.);
    }
    let free: Vec<_> = (0..fit.parameters.len())
        .filter(|&j| fit.active_bounds[j].is_none() && fit.covariance[j][j].is_some())
        .collect();
    let q = free.len();
    let scores = model
        .expected(&fit.parameters)
        .ok()
        .zip(model.jacobian(&fit.parameters).ok());
    let target = |k: usize| {
        let mut value = TargetSensitivity {
            robust_se: None,
            reason: None,
            effective_bins: None,
            imbalance: None,
            lag_products: None,
        };
        let mut evaluate = || {
            match fit.active_bounds[k] {
                Some(ActiveBound::Both) => return Err("Fixed parameter."),
                Some(_) => return Err("Parameter at a fitted limit."),
                None => {}
            }
            let positive = fit.covariance[k][k].is_some_and(|v| v.is_finite() && v > 0.);
            if !positive || q != fit.active_bounds.iter().filter(|b| b.is_none()).count() {
                return Err("Singular or unidentified information.");
            }
            let (means, jac) = scores
                .as_ref()
                .ok_or("Projected count scores unavailable.")?;
            let mut window = Window::default();
            for i in 0..n {
                if !data.included(i) {
                    window.push(0, 0., 0.);
                    continue;
                }
                let (mut h, mut info) = (0., 0.);
                for (a, y) in [(i, data.open[i]), (n + i, data.sample[i])] {
                    let mut derivative = 0.;
                    for &j in &free {
                        derivative +=
                            jac[a][j] * fit.covariance[k][j].ok_or("Incomplete covariance.")?;
                    }
                    let mu = means[a];
                    if mu == 0. && y == 0 {
                        h -= derivative;
                    } else if mu.is_finite() && mu > 0. {
                        h += derivative * ((y as f64 - mu) / mu);
                        info += (derivative / mu.sqrt()).powi(2);
                    } else {
                        return Err("Invalid fitted count mean.");
                    }
                }
                window.push(1, h, info);
            }
            value.effective_bins = window.effective();
            value.imbalance = window.imbalance.is_finite().then_some(window.imbalance);
            value.lag_products = window
                .products
                .iter()
                .all(|v| v.is_finite())
                .then_some(window.products);
            window.error(q)
        };
        match evaluate() {
            Ok(se) => value.robust_se = Some(se),
            Err(why) => value.reason = Some(why.into()),
        }
        value
    };
    let conditional = fit
        .active_bounds
        .iter()
        .any(|a| matches!(a, Some(ActiveBound::Lower | ActiveBound::Upper)));
    let provisional = fit.termination == Some(CountsTermination::Roundoff);
    let mut cautions = vec![
        "Robust SE measures sensitivity to dependence between counts over two time lags. Model misfit can affect it. Neither error establishes interval coverage.".into(),
        "Effective bins measure information concentration. Sparse controls averaged 4.5–6.4 or 14.4–26.3. No safe minimum is established.".into()
    ];
    if support.bins <= 64 {
        cautions.push("Short spectrum. Coverage failed in tests at 16 and 64 bins.".into());
    }
    if conditional {
        cautions.push("Conditional on the fitted limits. Coverage is unreliable.".into());
    }
    if provisional {
        cautions.push("Provisional result at numerical resolution. Check score imbalance.".into());
    }
    CountSensitivity {
        version: 1,
        software: env!("CARGO_PKG_VERSION").into(),
        method: "Projected Poisson scores of the fitted paired spectrum on the final grid. Two-lag Bartlett covariance with finite-sample adjustment.".into(),
        excluded: (0..n).filter(|&i| !data.included(i)).collect(),
        cautions,
        bins: support.bins,
        observations: support.observations,
        interior: q,
        factor: support.factor(q),
        pairs: support.pairs,
        weights: [1., 2. / 3., 1. / 3.],
        conditional,
        provisional,
        short_spectrum: support.bins <= 64,
        targets: (0..fit.parameters.len()).map(target).collect(),
    }
}
