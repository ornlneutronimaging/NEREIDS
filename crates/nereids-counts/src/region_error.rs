use crate::dependence::Window;
use crate::poisson::{PoissonFit, PoissonModel};
use crate::{ActiveBound, CountsData, CountsTermination};
use nereids_core::records::{CountSensitivity, TargetSensitivity};

pub(crate) fn region(
    data: &CountsData,
    config: &crate::CountsConfig,
    model: &impl PoissonModel,
    fit: &PoissonFit,
) -> CountSensitivity {
    let n = data.open.len();
    let included = |i| data.informative(i, config);
    let edges = &data.bin_edges_us;
    let centre = |i: usize| edges[i].midpoint(edges[i + 1]);
    let lag_two_us = (2..n)
        .filter(|&i| included(i) && included(i - 2))
        .map(|i| {
            let span = centre(i) - centre(i - 2);
            [span, span]
        })
        .reduce(|[a, b], [x, y]| [a.min(x), b.max(y)]);
    let mut support = Window::default();
    for i in 0..n {
        support.push(usize::from(included(i)), 0., 0.);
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
                if !included(i) {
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
    let targets: Vec<_> = (0..fit.parameters.len()).map(target).collect();
    let concentrated = targets
        .iter()
        .any(|t| t.effective_bins.is_some_and(|b| b <= 26.));
    let short_spectrum = support.bins <= 64 || concentrated;
    let mut cautions = vec![
        "The robust error checks dependence between neighbouring pixels and up to two time bins apart. It can be smaller than the Poisson error. For short simulated spectra with independent counts, the Poisson error was more reliable.".into(),
        "At low counts the robust error can be too small even for long spectra.".into(),
    ];
    if let Some([a, b]) = lag_two_us {
        let span = if a == b {
            format!("{a:.4e}")
        } else {
            format!("{a:.4e}–{b:.4e}")
        };
        cautions.push(format!(
            "Bin centres two positions apart are separated by {span} µs."
        ));
    }
    if short_spectrum {
        let bins = support.bins;
        let unit = if bins == 1 { "bin" } else { "bins" };
        let why = if bins <= 64 {
            format!("Short spectrum ({bins} {unit})")
        } else {
            "At most 26 effective bins for at least one estimate".into()
        };
        cautions.push(format!(
            "{why}. In simulations with 16 and 64 bins, 79.67% to 93.47% of estimates fell within two robust errors of the true value, below the expected 95.45%."
        ));
    }
    if conditional {
        cautions.push("Conditional on the fitted limits.".into());
    }
    if provisional {
        cautions.push("Provisional result at numerical resolution. Check score imbalance.".into());
    }
    CountSensitivity {
        version: 1,
        software: env!("CARGO_PKG_VERSION").into(),
        method: "Projected Poisson scores of the fitted paired spectrum on the final grid. Two-lag Bartlett covariance with finite-sample adjustment.".into(),
        excluded: (0..n).filter(|&i| !included(i)).collect(),
        cautions,
        bins: support.bins,
        observations: support.observations,
        interior: q,
        factor: support.factor(q),
        pairs: support.pairs,
        lag_two_us,
        weights: [1., 2. / 3., 1. / 3.],
        conditional,
        provisional,
        short_spectrum,
        targets,
    }
}
