use crate::run::Inputs;
use crate::*;
use nereids_core::solver::FitControl;
use nereids_physics::calibration::{Calibration, CalibrationRole::*};
use nereids_physics::resolution::Resolution;
use std::sync::Arc;

type Check<T> = Result<T, &'static str>;

fn shifted(c: &Calibration, i: usize, d: f64) -> Option<Calibration> {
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
            changed.values[i] = value;
            changed.resolution =
                Resolution::Tabulated(Arc::new(table.width_corrected(scale, power, pivot).ok()?));
            return Some(changed);
        }
        _ => return None,
    }
    calibration::load(p).ok()
}

fn factor(c: &Calibration) -> Check<Vec<Vec<f64>>> {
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

fn directions(c: &Calibration) -> Check<Vec<Vec<f64>>> {
    let l = factor(c)?;
    let n = l.len();
    if n > 8 {
        return Err("more than eight independent calibration directions");
    }
    let sd: Vec<_> = l.iter().map(|r| dot(r, r).sqrt()).collect();
    let mut cols: Vec<Vec<_>> = (0..n)
        .map(|i| l.iter().zip(&sd).map(|(r, s)| r[i] / s).collect())
        .collect();
    // One-sided Jacobi rotations orthogonalize a square root of the correlation matrix.
    for _ in 0..64 {
        let mut converged = true;
        for j in 1..n {
            let (before, after) = cols.split_at_mut(j);
            let y = &mut after[0];
            for x in before {
                let (a, b, g) = (dot(x, x), dot(y, y), dot(x, y));
                if g.abs() <= 16. * f64::EPSILON * (a * b).sqrt() {
                    continue;
                }
                converged = false;
                let (sin, cos) = (0.5 * (2. * g).atan2(a - b)).sin_cos();
                for (p, q) in x.iter_mut().zip(&mut *y) {
                    (*p, *q) = (cos * *p + sin * *q, cos * *q - sin * *p);
                }
            }
        }
        if converged {
            for v in &mut cols {
                for (x, s) in v.iter_mut().zip(&sd) {
                    *x *= s;
                }
            }
            return Ok(cols);
        }
    }
    Err("calibration eigenvectors did not converge")
}

pub(super) fn seeded(input: &Inputs<'_>, fit: &FitReport) -> FitSettings {
    let mut settings = input.settings.clone();
    let s = &mut settings.spectrum;
    let set = |p: &mut Param, name: String| {
        if let Param::Free { start, .. } = p
            && let Some(e) = fit.estimates.iter().find(|e| e.name == name)
        {
            *start = e.value;
        }
    };
    for g in &mut s.groups {
        let name = g.density_name();
        set(&mut g.density, name);
    }
    let mut t = input.temperature;
    set(&mut t, EstimateRole::Temperature.name());
    s.temperature = Some(t);
    for (i, p) in s.normalization.iter_mut().enumerate() {
        set(p, EstimateRole::Normalization(i).name());
    }
    for (i, p) in settings.background.iter_mut().enumerate() {
        set(p, EstimateRole::Background(i).name());
    }
    for (p, name) in settings
        .background_scales
        .iter_mut()
        .zip(["open background", "sample background"])
    {
        set(p, name.into());
    }
    settings
}

pub(super) const CANCELLED: &str = "not computed (cancelled)";
pub(super) fn refit(
    input: &Inputs<'_>,
    fit: &FitReport,
    delta: &[f64],
    scale: f64,
    control: &FitControl<'_>,
) -> Check<FitReport> {
    if (control.progress)(0, 0., 0.) {
        return Err(CANCELLED);
    }
    let mut c = input.calibration.ok_or("no calibration supplied")?.clone();
    if delta.len() != c.values.len() || !scale.is_finite() {
        return Err("invalid calibration displacement");
    }
    for (i, d) in delta.iter().enumerate() {
        if *d != 0. {
            c = shifted(&c, i, d * scale)
                .ok_or("calibration displacement crosses a physical bound")?;
        }
    }
    let settings = seeded(input, fit);
    let varied = Inputs::new(input.dataset, input.isotopes, &settings, Some(&c))
        .map_err(|_| "invalid shifted calibration")?;
    let selection = &fit.selection;
    let result = match settings.path {
        FitPath::Transmission => transmission::fit(
            &varied,
            &dataset::masked_spectrum(input.dataset, selection, &varied.excluded)
                .map_err(|_| "sample spectrum unavailable")?,
            control,
        ),
        FitPath::Counts => counts::fit(&varied, selection, control),
    }
    .map_err(|e| match e {
        AnalysisError::Convergence { last, .. } if last.cancelled => CANCELLED,
        _ => "shifted sample fit failed",
    })?;
    let mask = |r: &FitReport| {
        r.residuals
            .values
            .iter()
            .map(Option::is_some)
            .collect::<Vec<_>>()
    };
    if mask(&result) != mask(fit) || !result.undetermined.is_empty() {
        return Err("different sample support or deficient rank");
    }
    check_shift(&varied, fit, &result)?;
    Ok(result)
}

fn check_shift(input: &Inputs<'_>, fit: &FitReport, result: &FitReport) -> Check<()> {
    let scale = if fit.errors_scaled_by_residual_variance {
        fit.statistic
            .reduced(fit.degrees_of_freedom)
            .filter(|s| *s > 0.)
            .unwrap_or(1.)
            .sqrt()
    } else {
        1.
    };
    let norm = |s: Statistic| match s {
        Statistic::ChiSquare(v) | Statistic::Deviance(v) => v.sqrt() / scale,
    };
    let change = (norm(result.statistic) - norm(fit.statistic)).abs();
    let step = fit
        .estimates
        .iter()
        .zip(&result.estimates)
        .filter_map(|(a, b)| {
            a.standard_error
                .filter(|s| *s > 0.)
                .map(|s| (a.value - b.value).abs() / s)
        })
        .fold(0., f64::max);
    if change.max(step) <= 0.1 {
        return Ok(());
    }
    // At a linear least-squares minimum the residual and each standardized step are contractions.
    let mut fixed = fit.clone();
    match input.settings.path {
        FitPath::Counts => counts::replay(input, &mut fixed, true),
        FitPath::Transmission => {
            let mask: Vec<_> = fit.residuals.values.iter().map(Option::is_none).collect();
            transmission::replay(input, &mask, &mut fixed, true, None)
        }
    }
    .map_err(|_| "cannot check the displaced sample minimum")?;
    let residual = |r: &FitReport, i: usize| {
        r.standardized_residuals
            .as_ref()
            .unwrap_or(&r.residuals)
            .values[i]
    };
    let mut distance = 0_f64;
    for i in 0..fit.residuals.values.len() {
        match (residual(fit, i), residual(&fixed, i)) {
            (Some(a), Some(b)) => distance = distance.hypot(a - b),
            (None, None) => (),
            _ => return Err("different displaced sample support"),
        }
    }
    if !distance.is_finite() || change.max(step) > 8. * distance {
        return Err("possible different sample minimum after displacement");
    }
    Ok(())
}

fn propagate(
    input: &Inputs<'_>,
    fit: &FitReport,
    control: &FitControl<'_>,
) -> Check<CalibrationTransfer> {
    let c = input.calibration.ok_or("no calibration supplied")?;
    let dirs = directions(c)?;
    if !fit.undetermined.is_empty() {
        return Err("unreliable sample rank");
    }
    let groups = input.settings.spectrum.groups.len();
    let targets: Vec<_> = fit
        .estimates
        .iter()
        .take(groups + 1)
        .enumerate()
        .filter(|(_, e)| e.bound != Bound::Fixed)
        .collect();
    if targets.is_empty() {
        return Err("density and temperature fixed");
    }
    if input.settings.region_nuisance.is_some() {
        return Err("regional nuisance parameters held between fits");
    }
    let mut bound = fit.errors_conditional();
    let mut asymmetric = false;
    let mut errors: Vec<_> = targets
        .iter()
        .map(|(_, e)| CalibrationError {
            name: e.name.clone(),
            standard_error: 0.,
            sensitivity: vec![0.; dirs.len()],
            mean_shift: 0.,
            shifts: vec![],
        })
        .collect();
    for d in &dirs {
        let left = refit(input, fit, d, -1., control)?;
        let right = refit(input, fit, d, 1., control)?;
        bound |= left.errors_conditional() || right.errors_conditional();
        let norm: f64 = d
            .iter()
            .enumerate()
            .map(|(i, x)| x * x / c.covariance[i][i].unwrap())
            .sum();
        for (&(j, e), out) in targets.iter().zip(&mut errors) {
            let shift = |r: &FitReport| {
                r.estimates
                    .get(j)
                    .filter(|v| v.name == e.name)
                    .map(|v| v.value - e.value)
                    .filter(|v| v.is_finite())
                    .ok_or("missing shifted sample parameter")
            };
            let (a, b) = (shift(&left)?, shift(&right)?);
            out.shifts.push([a, b]);
            out.mean_shift += a.midpoint(b);
            out.standard_error = out.standard_error.hypot(a.hypot(b) / 2_f64.sqrt());
            let tolerance =
                (0.1 * a.abs().max(b.abs())).max(0.01 * e.standard_error.unwrap_or_default());
            asymmetric |= (a + b).abs() > tolerance;
            for (i, x) in d.iter().enumerate() {
                out.sensitivity[i] += 0.5 * (b - a) * x / (norm * c.covariance[i][i].unwrap());
            }
        }
    }
    let covariance = errors
        .iter()
        .map(|e| {
            errors
                .iter()
                .map(|f| {
                    e.shifts
                        .iter()
                        .zip(&f.shifts)
                        .map(|(x, y)| 0.25 * (x[1] - x[0]) * (y[1] - y[0]))
                        .sum()
                })
                .collect()
        })
        .collect();
    let mut status =
        String::from("two-sided calibration RMS, mixed curvature between directions is unmeasured");
    if asymmetric {
        status.push_str(", asymmetric shifts");
    }
    if bound {
        status.push_str(", sample at a bound");
    }
    if errors
        .iter()
        .any(|e| e.mean_shift.abs() > 0.5 * e.standard_error)
    {
        status.push_str(", mean shift exceeds half the RMS");
    }
    Ok(CalibrationTransfer {
        status,
        errors,
        covariance,
        directions: dirs,
        reference_terms: vec![],
    })
}

pub(super) fn attach(input: &Inputs<'_>, fit: &mut FitReport, control: Option<&FitControl<'_>>) {
    let inventory = crate::inventory::inventory(input, fit);
    Arc::make_mut(&mut fit.provenance).first_collision = Some(inventory);
    let screen = crate::residual::screen(input, fit);
    Arc::make_mut(&mut fit.provenance).residual_screen = screen;
    let coverage = crate::support::coverage(input, |i| {
        fit.residuals.values.get(i).is_some_and(Option::is_some)
    });
    Arc::make_mut(&mut fit.provenance).calibration_coverage = coverage;
    let Some(control) = control else {
        return;
    };
    let mut transfer =
        propagate(input, fit, control).unwrap_or_else(|reason| CalibrationTransfer {
            status: if reason == CANCELLED {
                reason.into()
            } else {
                format!("not included: {reason}")
            },
            ..Default::default()
        });
    transfer.reference_terms =
        crate::reference::effects(input, fit, transfer.status == CANCELLED, control);
    Arc::make_mut(&mut fit.provenance).calibration_transfer = transfer;
}
