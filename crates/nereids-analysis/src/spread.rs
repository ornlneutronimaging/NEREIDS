use crate::{run::Inputs, *};
use std::sync::Arc;
type Check<T> = Result<T, &'static str>;

fn covariance(points: impl Iterator<Item = (f64, f64, f64)>) -> Option<f64> {
    let (mut n, mut a, mut b, mut sum) = (0., 0., 0., 0.);
    for (x, y, w) in points.filter(|p| p.2 > 0.) {
        n += w;
        sum += w * (x - a) * (y - b) * (1. - w / n);
        a += (x - a) * (w / n);
        b += (y - b) * (w / n);
    }
    (n > 0.).then(|| sum / n)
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
    for group in groups {
        let name = group.density_name();
        if let Some(d) = map.estimates.get(&name)
            && let Some(var) = covariance(ok.iter().map(|&p| (d.value[p], d.value[p], 1.)))
            && var.is_finite()
        {
            report.density_sd.push(DensitySpread {
                name,
                sd: var.sqrt(),
            });
        }
    }
    let reason = if !map.complete
        || omitted
        || region.is_some_and(|m| m.iter().filter(|&&v| v).count() != ok.len())
    {
        "incomplete or differing pixel support"
    } else if ok.len() < 2 || report.density_sd.is_empty() {
        "too few fitted pixels"
    } else {
        match project(inputs, map, &ok, fit.as_deref()) {
            Ok(shifts) => {
                report.shifts = shifts;
                "no independent block information. Projection uses the observed spread including noise"
            }
            Err(why) => why,
        }
    };
    report.status = format!(
        "Region not checked for uneven thickness: {reason}. Flag above 0.5 statistical standard deviations."
    );
    if let Some(f) = fit {
        Arc::make_mut(&mut f.provenance).thickness = report.clone();
    }
    Arc::make_mut(&mut map.provenance).thickness = report;
}

fn project(
    original: &Inputs<'_>,
    map: &MapReport,
    pixels: &[(usize, usize)],
    region: Option<&FitReport>,
) -> Check<Vec<DensityBias>> {
    let mut settings = original.settings.clone();
    settings.region_nuisance = None;
    if settings.background_shapes.iter().any(Option::is_some) {
        return Err("count background shapes supplied");
    }
    let mut input = original.clone();
    input.settings = &settings;
    let selection = Selection::Map(map.status.mapv(|v| v == FITTED));
    let pooled;
    let fit = if let Some(r) = region {
        r
    } else {
        let control = settings.control(&|_, _, _| false);
        pooled = match settings.path {
            FitPath::Transmission => transmission::fit(
                &input,
                &spectrum(input.dataset, &selection).map_err(|_| "no pooled spectrum")?,
                &control,
            ),
            FitPath::Counts => counts::fit_using(
                &input,
                &selection,
                &control,
                nereids_counts::fit_counts_for_projection,
            ),
        }
        .map_err(|_| "pooled fit unavailable")?;
        &pooled
    };
    if fit.errors_conditional() || !fit.undetermined.is_empty() {
        return Err("pooled bound or deficient rank");
    }
    let n = settings.spectrum.groups.len();
    let free = fit
        .estimates
        .iter()
        .enumerate()
        .filter(|(_, p)| p.bound == Bound::Free)
        .collect::<Vec<_>>();
    let densities = free
        .iter()
        .copied()
        .filter(|(i, _)| *i < n)
        .collect::<Vec<_>>();
    if densities.is_empty() {
        return Err("no free densities");
    }
    for (_, e) in &densities {
        let m = map.estimates.get(&e.name).ok_or("missing density plane")?;
        if pixels
            .iter()
            .any(|&p| m.determined[p] == 0 || m.bound[p] != 0)
        {
            return Err("bound or undetermined pixel");
        }
    }
    let mask: Vec<_> = fit.residuals.values.iter().map(Option::is_none).collect();
    let mut weight = vec![0.; mask.len()];
    if let Some(counts) = &fit.counts {
        let c = fit
            .provenance
            .exposure
            .ok_or("missing exposure")?
            .for_replay()
            .ratio();
        for (k, w) in weight.iter_mut().enumerate().filter(|(k, _)| !mask[*k]) {
            let r = fit.predicted[k] * c;
            let total = counts.expected_open[k] + counts.expected_sample[k];
            if total > 0. && r > 0. {
                *w = c * (total / r).sqrt() / (1. + r);
            }
        }
    } else {
        let data = spectrum(input.dataset, &fit.selection).map_err(|_| "no pooled errors")?;
        for (k, w) in weight.iter_mut().enumerate().filter(|(k, _)| !mask[*k]) {
            *w = 1. / data.uncertainty[k];
        }
    }
    let replay = |steps: &[(usize, f64)]| -> Check<Vec<f64>> {
        let mut f = fit.clone();
        for &(i, s) in steps {
            f.estimates[i].value += s;
        }
        if fit.counts.is_some() {
            counts::replay(&input, &mut f, true)
        } else {
            transmission::replay(&input, &mask, &mut f, false, None)
        }
        .map_err(|_| "density perturbation outside model domain")?;
        Ok(f.predicted)
    };
    let mut columns = vec![];
    let mut correction = vec![0.; mask.len()];
    let h = |i: usize| {
        fit.estimates[i]
            .value
            .abs()
            .max(if i < n { 1e-6 } else { 1. })
            * 1e-4
    };
    for &(i, _) in &free {
        let a = replay(&[(i, h(i))])?;
        let b = replay(&[(i, -h(i))])?;
        columns.push(
            weight
                .iter()
                .enumerate()
                .map(|(k, w)| {
                    if *w == 0. {
                        0.
                    } else {
                        w * (a[k] - b[k]) / (2. * h(i))
                    }
                })
                .collect(),
        );
    }
    for (j, &(i, e)) in densities.iter().enumerate() {
        for &(l, f) in &densities[..=j] {
            let x = &map.estimates[&e.name].value;
            let y = &map.estimates[&f.name].value;
            let a = replay(&[(i, h(i)), (l, h(l))])?;
            let b = replay(&[(i, h(i)), (l, -h(l))])?;
            let c = replay(&[(i, -h(i)), (l, h(l))])?;
            let d = replay(&[(i, -h(i)), (l, -h(l))])?;
            for (k, w) in weight.iter().enumerate().filter(|(_, w)| **w > 0.) {
                let cov=covariance(pixels.iter().map(|&p|{
                    let idx=[k,p.0,p.1];
                    let wt=match &input.dataset.measurement {
                        Measurement::Counts{open_beam,..}=>open_beam[idx],
                        Measurement::Transmission{values,uncertainty}=>f64::from(values[idx].is_finite() && !matches!(uncertainty,Uncertainty::Supplied(s) if !s[idx].is_finite())),
                    };
                    (x[p],y[p],wt)
                })).ok_or("no illuminated pixels")?;
                let mixed = ((a[k] - b[k]) - (c[k] - d[k])) / (4. * h(i) * h(l));
                correction[k] -= w * cov * mixed * if i == l { 0.5 } else { 1. };
            }
        }
    }
    let shift = transfer::project(columns, vec![correction])?.remove(0);
    free.iter()
        .zip(shift)
        .filter(|((j, _), _)| *j <= n)
        .map(|((_, e), bias)| {
            let sd = e
                .standard_error
                .filter(|x| *x > 0.)
                .ok_or("pooled statistical error unavailable")?;
            if !(bias / sd).is_finite() {
                return Err("unresolved pooled shift");
            }
            Ok(DensityBias {
                name: e.name.clone(),
                shift: bias,
                statistical_sd: sd,
                flagged: bias.abs() > 0.5 * sd,
            })
        })
        .collect()
}
