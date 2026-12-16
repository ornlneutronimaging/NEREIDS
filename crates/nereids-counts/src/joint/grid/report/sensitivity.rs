use super::*;
use crate::dependence::Window;
use crate::joint::influence::{Target, Windows, stream};
use nereids_core::records::{JointErrorCheck, JointOptimum, JointRank, JointValue};

const SINGULAR: &str = "Singular or unidentified information.";
const UNAVAILABLE: &str = "Projected count scores unavailable.";
const LIMIT: &str = "Parameter at a fitted limit.";

#[derive(Debug, Default)]
pub(in crate::joint) struct Error {
    pub(in crate::joint) poisson_se: Option<f64>,
    pub(in crate::joint) robust_se: Option<f64>,
    pub(in crate::joint) reason: Option<&'static str>,
    pub(in crate::joint) effective_bins: Option<f64>,
    pub(in crate::joint) imbalance: Option<f64>,
    pub(in crate::joint) lag_products: Option<[f64; 2]>,
}

pub(in crate::joint) struct Sensitivity {
    pub(in crate::joint) bins: usize,
    pub(in crate::joint) observations: usize,
    pub(in crate::joint) pairs: [usize; 2],
    pub(in crate::joint) interior: usize,
    pub(in crate::joint) factor: Option<f64>,
    pub(in crate::joint) conditional: bool,
    pub(in crate::joint) provisional: bool,
    pub(in crate::joint) cautions: Vec<&'static str>,
    pub(in crate::joint) fixed: Vec<Error>,
    pub(in crate::joint) shared: Vec<Error>,
    pub(in crate::joint) local: Vec<Vec<Error>>,
    pub(in crate::joint) summaries: Vec<Error>,
}

fn scores(
    r: &JointReport,
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    targets: &[Target],
    control: &FitControl<'_>,
) -> Result<Windows, &'static str> {
    let config = CountsConfig {
        reference_energy_ev: Some(r.reference_ev),
        uniform_flux: r.incident_flux.is_none(),
        incident_flux: r.incident_flux.clone().map(Into::into),
        ..cfg.clone()
    };
    let resolved = crate::fit::initial_moderator(cfg, cal).map_err(|_| UNAVAILABLE)?;
    let order: Vec<_> = [Role::Pixel, Role::Shared]
        .into_iter()
        .flat_map(|role| {
            r.roles
                .iter()
                .enumerate()
                .filter_map(move |(j, &k)| (k == role).then_some(j))
        })
        .collect();
    let mut last = None;
    let mut grid = None;
    let mut spectrum = |p: &JointPixel| {
        if (control.progress)(r.iterations, r.deviance, r.score_norm) {
            return Err("Cancelled.");
        }
        let d = pixels[p.index].as_ref().ok_or(UNAVAILABLE)?;
        let x = r.parameters(p.index).ok_or(SINGULAR)?;
        if last.as_ref() != Some(&d.excluded) {
            last = Some(d.excluded.clone());
            grid = Some(Arc::new(
                Prepared::new(d, resolved.as_ref().unwrap_or(cal), &config, r.grid.level)
                    .map_err(|_| UNAVAILABLE)?,
            ));
        }
        let model = CountsModel::with_support(d, &config, grid.clone().unwrap(), [false; 2])
            .map_err(|_| UNAVAILABLE)?;
        let (ratios, rows) = model.evaluate(&x, true).map_err(|_| UNAVAILABLE)?;
        let jac = model
            .projected(&x, &ratios, rows, 0)
            .map_err(|_| UNAVAILABLE)?;
        let mut data = Vec::with_capacity(ratios.len());
        for (i, pair) in model
            .pairs(&x, &ratios, None)
            .map_err(|_| UNAVAILABLE)?
            .iter()
            .enumerate()
        {
            if !d.included(i) {
                data.push(None);
                continue;
            }
            let (a, b) = pair.means();
            let mut arms = vec![];
            for (k, mu, y) in [(i, a, d.open[i]), (i + ratios.len(), b, d.sample[i])] {
                if mu == 0. && y == 0 {
                    continue;
                }
                if !mu.is_finite() || mu <= 0. {
                    return Err("Invalid fitted count mean.");
                }
                let root = mu.sqrt();
                arms.push(
                    order
                        .iter()
                        .map(|&j| jac[k][j] / root)
                        .chain([(y as f64 - mu) / root])
                        .collect(),
                );
            }
            data.push(Some(arms));
        }
        Ok(data)
    };
    // Bound scratch space even when many contrasts are requested.
    let mut batches = targets.chunks(64);
    let mut out = stream(r, batches.next().unwrap_or_default(), &mut spectrum)?;
    for batch in batches {
        out.summaries
            .extend(stream(r, batch, &mut spectrum)?.summaries);
    }
    Ok(out)
}

fn blocked(r: &JointReport) -> Option<&'static str> {
    if !r.active_zero_means.is_empty() {
        return Some(JointReport::ZERO_MEAN);
    }
    if r.optimum == JointOptimum::Unverified {
        return Some("optimum not verified");
    }
    if r.pixels.iter().any(|p| {
        p.local
            .iter()
            .any(|x| !matches!(x, JointValue::Estimate(_)))
    }) {
        return Some(SINGULAR);
    }
    None
}

pub(in crate::joint) fn fit_errors(
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
    targets: &[Target],
) -> Result<(JointReport, Sensitivity), Stop> {
    let r = fit(pixels, cfg, cal, roles, control)?;
    let requested: Vec<_> = targets
        .iter()
        .map(|t| {
            let mut seen = std::collections::BTreeSet::new();
            if t.weights.is_empty()
                || t.term >= r.roles.iter().filter(|&&k| k == Role::Pixel).count()
                || t.weights.iter().any(|&(i, w)| {
                    !w.is_finite()
                        || !seen.insert(i)
                        || r.pixels.binary_search_by_key(&i, |p| p.index).is_err()
                })
            {
                return Err(CountsError::InvalidInput(
                    "Use distinct fitted pixels and finite weights for each spatial target.",
                ));
            }
            Ok(r.spatial_estimate(t.term, &t.weights)
                .and_then(|v| v.1)
                .map(|v| v.0))
        })
        .collect::<Result<_, _>>()?;
    let result = match blocked(&r) {
        Some(why) => Err(why),
        None => scores(&r, pixels, cfg, cal, targets, control),
    };
    if matches!(result, Err("Cancelled.")) {
        return Err(Stop {
            reason: Reason::Cancelled,
            iterations: r.iterations,
            ..CountsError::NoCounts.into()
        });
    }
    let mut support = Window::default();
    let mut selected = vec![r.pixels.len(); r.edges_us.len() - 1];
    for p in &r.pixels {
        for &i in &p.excluded_bins {
            selected[i] -= 1;
        }
    }
    let varying = selected.iter().any(|&v| v != 0 && v != r.pixels.len());
    for n in selected {
        support.push(n, 0., 0.);
    }
    let q = r
        .shared_bounds
        .iter()
        .filter(|b| **b == Bound::Free)
        .count()
        + r.pixels
            .iter()
            .map(|p| {
                p.bound
                    .iter()
                    .zip(&p.local)
                    .filter(|(b, v)| **b == Bound::Free && matches!(v, JointValue::Estimate(_)))
                    .count()
            })
            .sum::<usize>();
    let error = |nominal: Option<f64>, active: bool, w: Option<&Window>| {
        let mut e = Error {
            poisson_se: nominal,
            ..Error::default()
        };
        let mut assess = || {
            if active && r.active_zero_means.is_empty() {
                return Err(LIMIT);
            }
            if let Err(why) = &result {
                return Err(*why);
            }
            if nominal.is_none() {
                return Err(SINGULAR);
            }
            let w = w.ok_or(UNAVAILABLE)?;
            e.effective_bins = w.effective();
            e.imbalance = w.imbalance.is_finite().then_some(w.imbalance);
            e.lag_products = w
                .products
                .iter()
                .all(|v| v.is_finite())
                .then_some(w.products);
            w.error(q)
        };
        match assess() {
            Ok(v) => e.robust_se = Some(v),
            Err(why) => e.reason = Some(why),
        }
        e
    };
    let windows = result.as_ref().ok();
    let shared = r
        .shared_bounds
        .iter()
        .enumerate()
        .map(|(k, b)| {
            error(
                r.shared_error(k).map(|v| v.0),
                *b != Bound::Free,
                windows.map(|w| &w.shared[k]),
            )
        })
        .collect();
    // Marginals share a single conditioning flag across the map.
    let uncertain = |rank: &Option<JointRank>| {
        rank.as_ref()
            .is_some_and(|r| r.certificate_ratio.is_none_or(|v| v >= 1.))
    };
    let names: Vec<_> = r
        .names
        .iter()
        .zip(&r.roles)
        .filter_map(|(n, &role)| (role == Role::Pixel).then_some(n))
        .collect();
    let marginal = |p: &JointPixel, k: usize| {
        let row = &p.loading[k];
        if p.bound[k] != Bound::Free
            || !matches!(p.local[k], JointValue::Estimate(_))
            || uncertain(&p.rank_evidence)
            || (uncertain(&r.rank_evidence) && row.iter().any(|&x| x != 0.))
            || matches!(
                p.error_checks.get(names[k]),
                Some(JointErrorCheck::Withheld(_) | JointErrorCheck::Unavailable(_))
            )
        {
            return None;
        }
        let mut v = p.covariance[k][k];
        for (i, &a) in row.iter().enumerate() {
            for (j, &b) in row.iter().enumerate() {
                v += a * b * r.shared_covariance[i][j];
            }
        }
        (v > 0. && v.is_finite()).then(|| v.sqrt())
    };
    let local = r
        .pixels
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p.bound
                .iter()
                .enumerate()
                .map(|(k, b)| {
                    error(
                        marginal(p, k),
                        *b != Bound::Free,
                        windows.map(|w| &w.local[i][k]),
                    )
                })
                .collect()
        })
        .collect();
    let summaries = targets
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let active = t.weights.iter().any(|&(p, w)| {
                w != 0.
                    && r.pixels[r.pixels.binary_search_by_key(&p, |p| p.index).unwrap()].bound
                        [t.term]
                        != Bound::Free
            });
            error(requested[i], active, windows.map(|w| &w.summaries[i]))
        })
        .collect();
    let mut cautions = vec![
        "Robust SE measures sensitivity to dependence between counts over two time lags. Model misfit can affect it. Neither error establishes interval coverage.",
        "Effective bins measure information concentration. Sparse controls averaged 4.5–6.4 or 14.4–26.3. No safe minimum is established.",
    ];
    if let Err(why) = result {
        cautions.push(why);
    }
    if support.bins <= 64 {
        cautions.push("Short spectrum. Coverage failed in tests at 16 and 64 bins.");
    }
    if varying {
        cautions.push("Different pixel masks. The finite-sample adjustment is unvalidated.");
    }
    let conditional = r.conditional();
    let provisional = r.termination == JointStop::Roundoff;
    if conditional {
        cautions.push("Conditional on the fitted limits. Coverage is unreliable.");
    }
    if provisional {
        cautions.push("Provisional result at numerical resolution. Check score imbalance.");
    }
    let fixed = r
        .fixed
        .iter()
        .map(|_| Error {
            reason: Some("Fixed parameter."),
            ..Error::default()
        })
        .collect();
    Ok((
        r,
        Sensitivity {
            bins: support.bins,
            observations: support.observations,
            pairs: support.pairs,
            interior: q,
            factor: support.factor(q),
            conditional,
            provisional,
            cautions,
            fixed,
            shared,
            local,
            summaries,
        },
    ))
}

pub(super) fn check(mut d: CountsData, mut cfg: CountsConfig, cal: &Calibration) {
    d.bin_edges_us = (100..=104).map(f64::from).collect();
    d.sample = vec![70, 80, 90, 80];
    d.open = vec![100; 4];
    cfg.uniform_flux = true;
    let mut other = d.clone();
    other.sample = vec![60, 80, 100, 80];
    let mut roles = [Role::Fixed; 10];
    roles[0] = Role::Pixel;
    let control = FitControl::new(100);
    let ts = [(0.5, 0.5), (1., -1.)].map(|(a, b)| Target {
        term: 0,
        weights: vec![(0, a), (2, b)],
    });
    let mut data = [Some(d.clone()), None, Some(other)];
    let (mut r, s) = fit_errors(&data, &cfg, cal, &roles, &control, &ts).unwrap();
    let plain = fit(&data, &cfg, cal, &roles, &control).unwrap();
    assert_eq!(
        serde_json::to_vec(&r).unwrap(),
        serde_json::to_vec(&plain).unwrap()
    );
    let close = |v: Option<f64>, x: f64| assert!((v.unwrap() - x).abs() < 1e-10, "{v:?} vs {x}");
    assert_eq!(
        (s.bins, s.observations, s.interior, s.pairs),
        (4, 8, 2, [3, 2])
    );
    close(s.factor, 14. / 9.);
    assert!(!s.conditional && !s.provisional && s.cautions.len() >= 3);
    assert_eq!(s.fixed[0].reason, Some("Fixed parameter."));
    let u = (7_f64 / 6.).sqrt() / 48.;
    let a = &s.local[0][0];
    close(a.robust_se, u);
    close(a.imbalance, 0.);
    close(a.effective_bins, 720. * 720. / 129800.);
    close(a.lag_products.map(|v| v[1]), -1. / 4096.);
    assert_eq!(a.poisson_se, r.local_error(0, 0).map(|v| v.0));
    close(
        s.summaries[0].poisson_se,
        a.poisson_se.unwrap() / 2_f64.sqrt(),
    );
    close(s.summaries[0].robust_se, 1.5 * u);
    close(s.summaries[1].robust_se, u);
    r.optimum = JointOptimum::Unverified;
    assert_eq!(blocked(&r), Some("optimum not verified"));
    d.excluded = Some([false, false, true, true].into());
    data[0] = Some(d.clone());
    let (_, masked) = fit_errors(&data, &cfg, cal, &roles, &control, &ts).unwrap();
    assert_eq!(masked.observations, 6);
    assert!(masked.cautions.iter().any(|v| v.starts_with("Different")));
    let (_, short) = fit_errors(&[Some(d)], &cfg, cal, &roles, &control, &[]).unwrap();
    assert_eq!(
        short.local[0][0].reason,
        Some("No included pairs two bins apart.")
    );
    cfg.groups[0].density.upper = 0.2;
    let (_, c) = fit_errors(&data, &cfg, cal, &roles, &control, &ts).unwrap();
    assert!(c.conditional);
    assert_eq!(c.local[1][0].reason, Some(LIMIT));
    assert_eq!(c.summaries[0].reason, Some(LIMIT));
}
