use crate::*;
use nereids_physics::calibration::Calibration;

/// Start from the dataset's time origin and flight path, holding any supplied calibration's
/// pulse kernel constant and using its energy scale for bin selection.
pub fn calibrate(
    dataset: &Dataset,
    selection: &Selection,
    reference: &Isotopes,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    progress: &Progress<'_>,
) -> Result<CalibrationReport, AnalysisError> {
    let run = |s: &FitSettings, notify: &Progress<'_>| {
        run::calibrate_once(dataset, selection, reference, s, calibration, notify)
    };
    let known = settings.reference.clone().unwrap_or_default();
    let n = known.densities.len();
    let uncertainties = &known.density_uncertainties;
    if (!uncertainties.is_empty() && uncertainties.len() != n)
        || uncertainties
            .iter()
            .chain([&known.temperature_uncertainty_k])
            .flatten()
            .any(|x| !x.is_finite() || *x < 0.)
    {
        return Err(AnalysisError::Input("Supply one optional standard uncertainty per reference density and a nonnegative temperature uncertainty in kelvin.".into()));
    }
    let mut result = run(settings, progress)?;
    let cancelled = std::cell::Cell::new(false);
    let notify = |i, n, x| {
        cancelled.set(cancelled.get() || progress(i, n, x));
        cancelled.get()
    };
    let mut terms = vec![];
    for i in 0..=n {
        let (source, step, uncertainty) = if i == n {
            (
                "reference temperature per K".into(),
                1.,
                known.temperature_uncertainty_k,
            )
        } else {
            (
                format!(
                    "reference {} per 1%",
                    settings.spectrum.groups[i].density_name()
                ),
                known.densities[i].unwrap() * 0.01,
                uncertainties.get(i).copied().flatten(),
            )
        };
        let increment = step.max(uncertainty.unwrap_or(0.));
        let probe = |sign: f64| -> Result<Vec<f64>, &'static str> {
            if !known.sensitivities && uncertainty.is_none() {
                return Err("not computed");
            }
            if notify(0, settings.max_iterations, None) {
                return Err(transfer::CANCELLED);
            }
            reliable(&result)?;
            if step <= 0. {
                return Err("zero reference density");
            }
            let mut changed = settings.clone();
            let values = changed.reference.as_mut().unwrap();
            let value = if i == n {
                &mut values.temperature_k
            } else {
                &mut values.densities[i]
            };
            let varied = value.unwrap() + sign * increment;
            if varied < 0. {
                return Err("negative reference perturbation");
            }
            *value = Some(varied);
            let trial = run(&changed, &notify).map_err(|_| {
                if cancelled.get() {
                    transfer::CANCELLED
                } else {
                    "reference perturbation failed"
                }
            })?;
            reliable(&trial)?;
            let nominal = &result.calibration;
            if trial.calibration.roles != nominal.roles {
                return Err("different fitted calibration parameters");
            }
            let delta: Vec<_> = trial
                .calibration
                .values
                .iter()
                .zip(&nominal.values)
                .map(|(x, y)| (x - y) * step / increment)
                .collect();
            if delta.iter().all(|x| x.is_finite()) {
                Ok(delta)
            } else {
                Err("nonfinite reference sensitivity")
            }
        };
        let (minus, plus, status) = match probe(-1.).and_then(|a| Ok((a, probe(1.)?))) {
            Ok((a, b)) => (a, b, String::new()),
            Err(why @ ("not computed" | transfer::CANCELLED)) => (vec![], vec![], why.into()),
            Err(why) => (vec![], vec![], format!("not included: unreliable, {why}")),
        };
        terms.push(ReferenceSensitivity {
            source,
            step,
            uncertainty,
            minus,
            plus,
            status,
        });
    }
    if let Some(s) = &mut result.calibration.reference_support {
        s.terms = terms;
    }
    Ok(result)
}

fn reliable(report: &CalibrationReport) -> Result<(), &'static str> {
    if report.errors_conditional {
        return Err("calibration at a bound");
    }
    calibration::load(report.calibration.clone()).map_err(|_| "invalid calibration")?;
    Ok(())
}

pub(super) fn effects(
    input: &run::Inputs<'_>,
    fit: &FitReport,
    stopped: bool,
    control: &nereids_core::solver::FitControl<'_>,
) -> Vec<ReferenceEffect> {
    let Some(s) = input
        .calibration
        .and_then(|c| c.reference_support.as_ref())
        .filter(|s| !s.terms.is_empty())
    else {
        return vec![missing(
            "reference",
            "not included: no stored reference sensitivities",
        )];
    };
    let mut out = vec![];
    for t in &s.terms {
        if !t.status.is_empty() {
            out.push(missing(&t.source, &t.status));
            continue;
        }
        let reason = if stopped {
            Some(transfer::CANCELLED)
        } else if input.settings.region_nuisance.is_some() || !fit.undetermined.is_empty() {
            Some("not included: regional nuisance parameters or deficient rank")
        } else if !t.step.is_finite()
            || t.step <= 0.
            || t.uncertainty.is_some_and(|u| !u.is_finite() || u < 0.)
            || t.minus.iter().chain(&t.plus).any(|v| !v.is_finite())
        {
            Some("not included: invalid reference sensitivity")
        } else {
            None
        };
        if let Some(reason) = reason {
            out.push(missing(&t.source, reason));
            continue;
        }
        let scale = t.uncertainty.unwrap_or(0.).max(t.step) / t.step;
        let refit = |delta: &[f64]| transfer::refit(input, fit, delta, scale, control);
        let (left, right) = match refit(&t.minus).and_then(|a| Ok((a, refit(&t.plus)?))) {
            Ok(pair) => pair,
            Err(why) => {
                out.push(missing(&t.source, why));
                if why == transfer::CANCELLED {
                    break;
                }
                continue;
            }
        };
        let limited =
            fit.errors_conditional() || left.errors_conditional() || right.errors_conditional();
        for (i, e) in fit
            .estimates
            .iter()
            .take(input.settings.spectrum.groups.len() + 1)
            .enumerate()
        {
            if e.bound == Bound::Fixed {
                continue;
            }
            let shift = |r: &FitReport| {
                r.estimates
                    .get(i)
                    .filter(|v| v.name == e.name)
                    .map(|v| v.value - e.value)
                    .filter(|v| v.is_finite())
            };
            let (Some(minus), Some(plus)) = (shift(&left), shift(&right)) else {
                out.push(missing(
                    &t.source,
                    "not included: missing shifted sample parameter",
                ));
                continue;
            };
            let (a, b) = (minus / scale, plus / scale);
            let centre = (-a).midpoint(b);
            let floor = 0.01 * e.standard_error.unwrap_or_default() / scale;
            let status = if limited {
                "not included: unreliable reference estimate at a sample bound"
            } else if (a + b).abs() > floor.max(0.1 * a.abs().max(b.abs())) {
                "not included: unreliable asymmetric reference shifts"
            } else if t.uncertainty.is_none() {
                "not included: reference uncertainty not supplied"
            } else {
                "two-sided reference contribution"
            };
            out.push(ReferenceEffect {
                source: t.source.clone(),
                name: e.name.clone(),
                shift: Some(centre),
                minus: Some(a),
                plus: Some(b),
                refit_minus: Some(minus),
                refit_plus: Some(plus),
                standard_error: t
                    .uncertainty
                    .filter(|_| !status.starts_with("not included"))
                    .map(|sd| centre.abs() * (sd / t.step)),
                status: status.into(),
            });
        }
    }
    out
}

fn missing(source: &str, status: &str) -> ReferenceEffect {
    ReferenceEffect {
        source: source.into(),
        status: status.into(),
        ..Default::default()
    }
}
