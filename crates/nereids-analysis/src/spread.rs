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

fn significant_tail(df: usize, q: f64, alpha: f64) -> bool {
    if q <= df as f64 {
        return false;
    }
    let x = q / 2.;
    let mut tail = if df % 2 == 0 {
        0.
    } else {
        libm::erfc(x.sqrt())
    };
    // Sum Q(a+1,x) − Q(a,x) from the largest term to avoid underflow on large maps.
    let mut a = df as f64 / 2. - 1.;
    let mut term = (a * x.ln() - x - libm::lgamma(a + 1.)).exp();
    while a >= 0. {
        if tail + term == tail {
            break;
        }
        tail += term;
        term *= a / x;
        a -= 1.;
    }
    tail < alpha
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
    let (mut trace, mut centre) = (0., 0.);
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
            1..=3 => 0.,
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
        cross += w * a * dev;
        if v > 0. {
            let delta = d.value[p] - location;
            precision += 1. / v;
            location += delta / (v * precision);
            q += delta * (d.value[p] - location) / v;
            count += 1;
        } else {
            limited = true;
        }
    }
    let excess = (observed - noise).max(0.);
    let shrink2 = if observed > 0. { excess / observed } else { 0. };
    // Squared Frobenius norm of the noise covariance after weighted centering.
    trace = (trace + centre * centre).max(0.);
    let variance_se = (2. * trace + 4. * shrink2 * cross).sqrt();
    let alpha = 0.01 / groups as f64;
    let significant = count >= 2 && excess > 0. && significant_tail(count - 1, q, alpha);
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
    progress: &Progress<'_>,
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
    } else if groups.iter().all(|g| matches!(g.density, Param::Fixed(_))) {
        "no free densities"
    } else {
        match mixture(
            inputs,
            map,
            &ok,
            fit.as_deref(),
            &report.density_sd,
            progress,
        ) {
            Ok(shifts) => {
                report.shifts = shifts;
                if report.density_sd.iter().all(|s| s.excess_sd == 0.) {
                    "no excess spread, mixture fit unnecessary"
                } else {
                    "mixture refitted with excess spread"
                }
            }
            Err(reason) => reason,
        }
    };
    let caveat = if report.density_sd.iter().any(|s| s.limited) {
        " Only free pixels with positive error variance enter the uniformity test."
    } else {
        ""
    };
    report.status = format!(
        "{reason}.{caveat} Flag above 0.5 statistical standard deviations with significant excess variance. Estimated errors at low degrees of freedom can cause excess warnings. A shared open beam can hide real steps. Blur between neighboring pixels can cause too many warnings."
    );
    if let Some(f) = fit {
        Arc::make_mut(&mut f.provenance).thickness = report.clone();
    }
    Arc::make_mut(&mut map.provenance).thickness = report;
}

type Check<T> = Result<T, &'static str>;

fn mixture(
    original: &Inputs<'_>,
    map: &MapReport,
    pixels: &[(usize, usize)],
    region: Option<&FitReport>,
    stats: &[DensitySpread],
    progress: &Progress<'_>,
) -> Check<Vec<DensityBias>> {
    let mut settings = original.settings.clone();
    settings.region_nuisance = None;
    if settings.background_shapes.iter().any(Option::is_some) {
        return Err("count background templates supplied");
    }
    let mut input = original.clone();
    input.settings = &settings;
    let selection = Selection::Map(map.status.mapv(|v| v == FITTED));
    let cancel = std::cell::Cell::new(false);
    let completed = map
        .status
        .iter()
        .filter(|&&v| v != nereids_core::records::pixel_status::MASKED)
        .count();
    let notify = |_, value, _| {
        cancel.set(cancel.get() || progress(completed, completed, Some(value)));
        cancel.get()
    };
    let mut control = settings.control(&notify);
    control.relative_weights = input.unweighted();
    let failure = |_: AnalysisError| {
        if cancel.get() {
            transfer::CANCELLED
        } else {
            "pooled fit unavailable"
        }
    };
    if progress(completed, completed, None) {
        return Err(transfer::CANCELLED);
    }
    let pooled;
    let fit = if let Some(f) = region {
        f
    } else {
        pooled = match settings.path {
            FitPath::Transmission => transmission::fit(
                &input,
                &dataset::masked_spectrum(input.dataset, &selection, &input.excluded)
                    .map_err(failure)?,
                &control,
            ),
            FitPath::Counts => counts::fit_using(
                &input,
                &selection,
                &control,
                nereids_counts::fit_counts_for_projection,
            ),
        }
        .map_err(failure)?;
        &pooled
    };
    if fit.errors_conditional() || !fit.undetermined.is_empty() {
        return Err("pooled bound or deficient rank");
    }
    let mask: Vec<_> = fit.residuals.values.iter().map(Option::is_none).collect();
    let mut sum = vec![0.; mask.len()];
    let mut mass = vec![0.; mask.len()];
    let mut centre = vec![0.; stats.len()];
    let mut total = 0.;
    let mut trial = fit.clone();
    let significant = stats.iter().any(|s| s.significant);
    if stats.iter().all(|s| s.excess_sd == 0.) {
        return shifts(
            fit,
            fit,
            &fit.estimates
                .iter()
                .take(stats.len())
                .map(|e| e.value)
                .collect::<Vec<_>>(),
            false,
        );
    }
    for &p in pixels {
        if progress(completed, completed, None) {
            return Err(transfer::CANCELLED);
        }
        for (e, s) in trial.estimates.iter_mut().zip(stats) {
            let x = map.estimates[&s.name].value[p];
            e.value = if s.sd > 0. {
                s.mean + (x - s.mean) * (s.excess_sd / s.sd)
            } else {
                s.mean
            };
        }
        if fit.counts.is_some() {
            counts::replay(&input, &mut trial, true)
        } else {
            transmission::replay(&input, &mask, &mut trial, false, None)
        }
        .map_err(|_| "pixel prediction unavailable")?;
        let mut weight = 0.;
        for (k, &skip) in mask.iter().enumerate() {
            if skip {
                continue;
            }
            let w = exposure(&input, k, p);
            sum[k] += w * trial.predicted[k];
            mass[k] += w;
            weight += w;
        }
        for (x, e) in centre.iter_mut().zip(&trial.estimates) {
            *x += weight * e.value;
        }
        total += weight;
    }
    for x in &mut centre {
        *x /= total;
    }
    for (i, y) in sum.iter_mut().enumerate() {
        if !mask[i] {
            if mass[i] <= 0. {
                return Err("no illuminated pixels");
            }
            *y /= mass[i];
        }
    }
    let seed = transfer::seeded(&input, fit);
    input.settings = &seed;
    let result = if fit.counts.is_some() {
        counts::mixture(&input, &fit.selection, &sum, &control)
    } else {
        let mut data = dataset::masked_spectrum(input.dataset, &fit.selection, &input.excluded)
            .map_err(failure)?;
        data.values = sum;
        transmission::fit(&input, &data, &control)
    }
    .map_err(failure)?;
    if result.errors_conditional() || !result.undetermined.is_empty() {
        return Err("mixture bound or deficient rank");
    }
    shifts(fit, &result, &centre, significant)
}

fn shifts(
    fit: &FitReport,
    result: &FitReport,
    centre: &[f64],
    significant: bool,
) -> Check<Vec<DensityBias>> {
    fit.estimates
        .iter()
        .take(centre.len() + 1)
        .enumerate()
        .filter(|(_, e)| e.bound == Bound::Free)
        .map(|(i, e)| {
            let shift = result.estimates[i].value - centre.get(i).copied().unwrap_or(e.value);
            let sd = e
                .standard_error
                .filter(|x| *x > 0.)
                .ok_or("pooled statistical error unavailable")?;
            if !shift.is_finite() {
                return Err("nonfinite mixture shift");
            }
            Ok(DensityBias {
                name: e.name.clone(),
                shift,
                statistical_sd: sd,
                flagged: significant && shift.abs() > 0.5 * sd,
            })
        })
        .collect()
}

#[cfg(test)]
pub(super) fn check_uniformity() {
    use ndarray::Array2;
    let points = (0..11).map(|i| (0, i)).collect::<Vec<_>>();
    let mut map = EstimateMap {
        value: Array2::zeros((1, 11)),
        standard_error: Array2::ones((1, 11)),
        bound: Array2::zeros((1, 11)),
        determined: Array2::ones((1, 11)),
    };
    let check = |map: &EstimateMap| spread(String::new(), map, &points, &[1.; 11], 1).unwrap();
    for bound in 1..=3 {
        map.bound[[0, 0]] = bound;
        map.value[[0, 0]] = 8.;
        let result = check(&map);
        assert!(result.limited && !result.significant);
        map.value[[0, 1]] = -8.;
        assert!(check(&map).significant);
        map.value[[0, 1]] = 0.;
    }
    map.bound[[0, 0]] = 0;
    map.value[[0, 0]] = (24_f64 * 11. / 10.).sqrt();
    assert!(check(&map).significant);
    assert!(!significant_tail(2048, 2050., 0.01));
    assert!(significant_tail(2048, 3000., 0.01));
}
