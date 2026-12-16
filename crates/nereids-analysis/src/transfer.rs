use crate::run::Inputs;
use crate::*;
use nereids_physics::calibration::{Calibration, CalibrationRole::*};
use nereids_physics::resolution::Resolution;
use std::sync::Arc;

type Check<T> = Result<T, &'static str>;

pub(super) fn shifted(c: &Calibration, i: usize, d: f64) -> Option<Calibration> {
    let mut p = calibration::save(c);
    let v = p.values[i];
    let value = v + d;
    p.values[i] = value;
    use SavedResolution::*;
    match (c.covariance_roles[i], &mut p.resolution) {
        (TimeZero, _) => p.time_zero_us = value,
        (FlightPath, _) => {
            p.flight_path_m = value;
            p.resolution_path_m = value;
        }
        (TimingWidth, Gaussian { widths }) => widths[0] = value,
        (PathWidth, Gaussian { widths }) => widths[1] = value,
        (DecayTime, Gaussian { widths }) => widths[2] = value,
        (
            AlphaSqrt,
            Moderator {
                alpha: SavedLaw::SqrtE(a, _),
                ..
            },
        ) => *a = value,
        (
            AlphaConstant,
            Moderator {
                alpha: SavedLaw::SqrtE(_, b),
                ..
            },
        ) => *b = value,
        (Beta, Moderator { beta, .. }) => *beta = value,
        (
            StorageFraction,
            Moderator {
                storage: SavedLaw::Constant(s),
                ..
            },
        ) => *s = value,
        (BurstSigma, Moderator { burst_sigma_us, .. }) => *burst_sigma_us = Some(value),
        (
            ChannelFwhm,
            Moderator {
                channel_fwhm_us, ..
            },
        ) => *channel_fwhm_us = Some(value),
        (role @ (WidthScale | WidthExponent), Tabulated { .. }) => {
            let Resolution::Tabulated(table) = &c.resolution else {
                return None;
            };
            let (scale, power, pivot) = if role == WidthScale {
                (value / v, 0., 1.)
            } else {
                (1., d, c.reference_support.as_ref()?.width_reference_ev?)
            };
            let mut changed = c.clone();
            changed.resolution =
                Resolution::Tabulated(Arc::new(table.width_corrected(scale, power, pivot).ok()?));
            return Some(changed);
        }
        _ => return None,
    }
    calibration::load(p).ok()
}

pub(super) fn factor(c: &Calibration) -> Check<Vec<Vec<f64>>> {
    let n = c.covariance_roles.len();
    if n == 0 {
        return Err("no varied calibration parameters");
    }
    if c.values.len() != n
        || c.active_bounds.len() != n
        || c.covariance.len() != n
        || c.covariance.iter().any(|r| r.len() != n)
    {
        return Err("incomplete calibration record");
    }
    if c.active_bounds.iter().any(Option::is_some) {
        return Err("unreliable calibration at a bound or deficient rank");
    }
    let at = |i: usize, j: usize| {
        c.covariance[i][j]
            .filter(|x| x.is_finite())
            .ok_or("missing calibration covariance")
    };
    let mut l = vec![vec![0.; n]; n];
    for i in 0..n {
        if c.covariance_roles[..i].contains(&c.covariance_roles[i]) {
            return Err("duplicate calibration parameter");
        }
        for j in 0..=i {
            let a = at(i, j)?;
            if (a - at(j, i)?).abs() > 1e-9 * (at(i, i)? * at(j, j)?).sqrt() {
                return Err("asymmetric calibration covariance");
            }
            let v = a - dot(&l[i][..j], &l[j][..j]);
            l[i][j] = if i != j {
                v / l[j][j]
            } else if v > 1e-12 * a && v > 0. {
                v.sqrt()
            } else {
                return Err("unreliable calibration covariance rank");
            };
        }
    }
    Ok(l)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn project(mut cols: Vec<Vec<f64>>, mut rhs: Vec<Vec<f64>>) -> Check<Vec<Vec<f64>>> {
    let n = cols.len();
    let mut r = vec![vec![0.; n]; n];
    for i in 0..n {
        let (before, after) = cols.split_at_mut(i);
        let q = &mut after[0];
        let norm = dot(q, q).sqrt();
        for _ in 0..2 {
            for (j, col) in before.iter().enumerate() {
                let t = dot(q, col);
                r[j][i] += t;
                for (x, y) in q.iter_mut().zip(col) {
                    *x -= t * y;
                }
            }
        }
        r[i][i] = dot(q, q).sqrt();
        if !norm.is_finite() || r[i][i] <= 1e-8 * norm {
            return Err("unreliable sample Jacobian rank");
        }
        for x in q {
            *x /= r[i][i];
        }
    }
    for b in &mut rhs {
        let mut x: Vec<_> = cols.iter().map(|q| -dot(q, b)).collect();
        for i in (0..n).rev() {
            x[i] = (x[i] - dot(&r[i][i + 1..], &x[i + 1..])) / r[i][i];
        }
        *b = x;
    }
    Ok(rhs)
}

fn propagate(input: &Inputs<'_>, fit: &FitReport) -> Check<Vec<CalibrationError>> {
    let c = input.calibration.ok_or("no calibration supplied")?;
    let l = factor(c)?;
    if fit.errors_conditional() || !fit.undetermined.is_empty() {
        return Err("unreliable sample at a bound or deficient rank");
    }
    let free: Vec<_> = fit
        .estimates
        .iter()
        .enumerate()
        .filter(|(_, e)| e.bound == Bound::Free)
        .collect();
    let groups = input.settings.spectrum.groups.len();
    if !free.iter().any(|(i, _)| *i <= groups) {
        return Err("density and temperature fixed");
    }
    let mask: Vec<_> = fit.residuals.values.iter().map(Option::is_none).collect();
    if mask.len() != input.times.len() {
        return Err("observations unavailable");
    }
    if input.settings.region_nuisance.is_some() {
        return Err("regional nuisance parameters held between fits");
    }
    let data = if fit.counts.is_none() {
        Some(spectrum(input.dataset, &fit.selection).map_err(|_| "sample spectrum unavailable")?)
    } else {
        None
    };
    let response = |cal: &Calibration, parameter: Option<usize>, delta: f64| -> Check<Vec<f64>> {
        let mut local = input.clone();
        local.calibration = Some(cal);
        let mut out = fit.clone();
        if let Some(j) = parameter {
            out.estimates[j].value += delta;
        }
        let error = "unreliable perturbation outside the model domain";
        if let Some(data) = &data {
            transmission::replay(&local, &mask, &mut out, true, None).map_err(|_| error)?;
            Ok(out
                .predicted
                .iter()
                .enumerate()
                .filter(|(i, _)| !mask[*i])
                .map(|(i, x)| x / data.uncertainty[i])
                .collect())
        } else {
            counts::replay(&local, &mut out, true).map_err(|_| error)?;
            let means =
                |s: &CountSpectra| [s.expected_open.clone(), s.expected_sample.clone()].concat();
            let weights = means(fit.counts.as_ref().unwrap());
            let values = means(out.counts.as_ref().unwrap());
            Ok(values
                .iter()
                .zip(weights)
                .enumerate()
                .filter(|(i, (_, w))| !mask[i % mask.len()] && *w > 0.)
                .map(|(_, (x, w))| x / w.sqrt())
                .collect())
        }
    };
    let column = |index: Option<usize>, i: usize, h: f64| -> Check<Vec<f64>> {
        let probe = |d| {
            if index.is_some() {
                response(c, index, d)
            } else {
                response(
                    &shifted(c, i, d).ok_or("unreliable calibration perturbation")?,
                    None,
                    0.,
                )
            }
        };
        Ok(probe(h)?
            .iter()
            .zip(probe(-h)?)
            .map(|(a, b)| (a - b) / (2. * h))
            .collect())
    };
    let columns = free
        .iter()
        .map(|&(i, e)| {
            column(
                Some(i),
                0,
                1e-5 * e.value.abs().max(if i < groups { 1e-5 } else { 1. }),
            )
        })
        .collect::<Check<_>>()?;
    let rhs = c
        .values
        .iter()
        .enumerate()
        .map(|(i, v)| column(None, i, 1e-5 * v.abs().max(0.1)))
        .collect::<Check<_>>()?;
    let changes = project(columns, rhs)?;
    let mut errors = vec![];
    for (j, &(i, e)) in free.iter().enumerate() {
        if i > groups {
            continue;
        }
        let sensitivity: Vec<_> = changes.iter().map(|v| v[j]).collect();
        let variance: f64 = (0..l.len())
            .map(|k| {
                l.iter()
                    .zip(&sensitivity)
                    .map(|(row, x)| row[k] * x)
                    .sum::<f64>()
                    .powi(2)
            })
            .sum();
        if !variance.is_finite() {
            return Err("nonfinite calibration variance");
        }
        errors.push(CalibrationError {
            name: e.name.clone(),
            standard_error: variance.sqrt(),
            sensitivity,
        });
    }
    Ok(errors)
}

pub(super) fn attach(input: &Inputs<'_>, fit: &mut FitReport) {
    let inventory = crate::inventory::inventory(input, fit);
    Arc::make_mut(&mut fit.provenance).first_collision = Some(inventory);
    let screen = crate::residual::screen(input, fit);
    Arc::make_mut(&mut fit.provenance).residual_screen = screen;
    let coverage = crate::support::coverage(input, |i| {
        fit.residuals.values.get(i).is_some_and(Option::is_some)
    });
    Arc::make_mut(&mut fit.provenance).calibration_coverage = coverage;
    let mut transfer = match propagate(input, fit) {
        Ok(errors) => CalibrationTransfer {
            reference_terms: vec![],
            status: "linear calibration covariance".into(),
            errors,
        },
        Err(reason) => CalibrationTransfer {
            reference_terms: vec![],
            status: format!("not included: {reason}"),
            errors: vec![],
        },
    };
    transfer.reference_terms = crate::reference::effects(input, fit, &transfer);
    Arc::make_mut(&mut fit.provenance).calibration_transfer = transfer;
}
