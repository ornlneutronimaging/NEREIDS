use crate::{run::Inputs, *};
use std::sync::Arc;

fn exposure(input: &Inputs<'_>, k: usize, p: (usize, usize)) -> f64 {
    let i = [k, p.0, p.1];
    match &input.dataset.measurement {
        Measurement::Counts { open_beam, .. } => open_beam[i],
        Measurement::Transmission {
            values,
            uncertainty,
        } => f64::from(
            values[i].is_finite()
                && !matches!(uncertainty,Uncertainty::Supplied(s) if !(s[i].is_finite() && s[i] > 0.)),
        ),
    }
}

fn chi_square_tail(df: usize, q: f64) -> f64 {
    let x = q / 2.;
    if x == 0. {
        return 1.;
    }
    if x.is_infinite() {
        return 0.;
    }
    // Q(a+1,x) = Q(a,x) + x^a exp(-x) / Gamma(a+1).
    let (mut k, mut tail, mut term) = if df % 2 == 0 {
        (2, (-x).exp(), x * (-x).exp())
    } else {
        (
            1,
            libm::erfc(x.sqrt()),
            2. * (x / std::f64::consts::PI).sqrt() * (-x).exp(),
        )
    };
    while k < df {
        tail += term;
        k += 2;
        term *= 2. * x / k as f64;
    }
    tail
}

fn spread(
    name: String,
    d: &EstimateMap,
    points: &[(usize, usize)],
    weights: &[f64],
    groups: usize,
) -> Option<DensitySpread> {
    let total = weights.iter().sum::<f64>();
    if !total.is_finite() || total <= 0. {
        return None;
    }
    let mean = points
        .iter()
        .zip(weights)
        .map(|(&p, &w)| (w / total) * d.value[p])
        .sum::<f64>();
    let (mut observed, mut noise, mut cross) = (0., 0., 0.);
    let (mut trace, mut centre, mut max) = (0., 0., 0_f64);
    let mut limited = false;
    let (mut count, mut precision, mut location, mut q) = (0, 0., 0., 0.);
    for (&p, &weight) in points.iter().zip(weights) {
        if weight == 0. {
            continue;
        }
        let w = weight / total;
        let dev = (d.value[p] - mean).powi(2);
        let v = match d.bound[p] {
            0 => d.standard_error[p].powi(2),
            3 => 0.,
            1 | 2 => {
                limited = true;
                0.
            }
            _ => return None,
        };
        if d.determined[p] == 0 || !v.is_finite() || !dev.is_finite() {
            return None;
        }
        let a = w * v;
        observed += w * dev;
        noise += (1. - w) * a;
        trace += (1. - 2. * w) * a * a;
        centre += w * a;
        max = max.max(a);
        cross += w * a * dev;
        if v > 0. {
            let delta = d.value[p] - location;
            precision += 1. / v;
            location += delta / (v * precision);
            q += delta * (d.value[p] - location) / v;
            count += 1;
        }
    }
    let excess = (observed - noise).max(0.);
    let shrink2 = if observed > 0. { excess / observed } else { 0. };
    // Squared Frobenius norm of the noise covariance after weighted centering.
    trace = (trace + centre * centre).max(0.);
    let variance_se = (2. * trace + 4. * shrink2 * cross).sqrt();
    let alpha = 0.01 / groups as f64;
    let significant = if (2..=10).contains(&count) && count == points.len() {
        excess > 0. && chi_square_tail(count - 1, q) < alpha
    } else {
        // Laurent and Massart (2000), Lemma 1.
        let x = -alpha.ln();
        excess > 2. * ((trace * x).sqrt() + max * x)
    };
    Some(DensitySpread {
        name,
        sd: observed.sqrt(),
        mean,
        noise_variance: noise,
        excess_sd: excess.sqrt(),
        variance_se,
        significant,
        limited,
    })
}

pub(super) fn attach(
    inputs: &Inputs<'_>,
    map: &mut MapReport,
    fit: Option<&mut FitReport>,
    omitted: bool,
) {
    let mut report = Thickness::default();
    let region = fit.as_ref().and_then(|f| match &f.selection {
        Selection::Map(m) => Some(m),
        _ => None,
    });
    let ok = map
        .status
        .indexed_iter()
        .filter(|&(p, &v)| v == FITTED && region.is_none_or(|m| m[p]))
        .map(|(p, _)| p)
        .collect::<Vec<_>>();
    report.pixels = ok.len();
    let groups = &inputs.settings.spectrum.groups;
    let weights = ok
        .iter()
        .map(|&p| {
            (0..inputs.times.len())
                .filter(|&i| !inputs.excluded[i] && map.domain_excluded.get(i) != Some(&true))
                .map(|i| exposure(inputs, i, p))
                .sum::<f64>()
        })
        .collect::<Vec<_>>();
    for group in groups {
        let name = group.density_name();
        if let Some(d) = map.estimates.get(&name)
            && let Some(stats) = spread(name, d, &ok, &weights, groups.len())
        {
            report.density_sd.push(stats);
        }
    }
    let reason = if !map.complete
        || omitted
        || region.is_some_and(|m| m.iter().filter(|&&v| v).count() != ok.len())
    {
        "incomplete or differing pixel support"
    } else if ok.len() < 2 || report.density_sd.len() != groups.len() {
        "insufficient determined pixels or errors"
    } else if report.density_sd.iter().any(|s| s.limited) {
        "bound pixels have unknown error variance"
    } else {
        "independent Gaussian pixel errors with known variances give at most 1% false alarms per map"
    };
    report.status = format!(
        "{reason}. A shared open beam can hide real steps. Blur between neighboring pixels can cause too many warnings."
    );
    if let Some(f) = fit {
        Arc::make_mut(&mut f.provenance).thickness = report.clone();
    }
    Arc::make_mut(&mut map.provenance).thickness = report;
}
