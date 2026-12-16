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
            let trial =
                run(&changed, &|_, _, _| false).map_err(|_| "reference perturbation failed")?;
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
    let c = calibration::load(report.calibration.clone()).map_err(|_| "invalid calibration")?;
    transfer::factor(&c).map(|_| ())
}

fn refit(input: &run::Inputs<'_>, fit: &FitReport, delta: &[f64], scale: f64) -> Option<FitReport> {
    let mut c = input.calibration?.clone();
    if delta.len() != c.values.len() || !scale.is_finite() {
        return None;
    }
    for (i, d) in delta.iter().enumerate() {
        c = transfer::shifted(&c, i, d * scale)?;
    }
    let varied = run::Inputs::new(input.dataset, input.isotopes, input.settings, Some(&c)).ok()?;
    let control = input.settings.control(&|_, _, _| false);
    let selection = &fit.selection;
    let r = match input.settings.path {
        FitPath::Transmission => {
            transmission::fit(&varied, &spectrum(input.dataset, selection).ok()?, &control)
        }
        FitPath::Counts => counts::fit(&varied, selection, &control),
    }
    .ok()?;
    let mask = |x: &FitReport| {
        x.residuals
            .values
            .iter()
            .map(Option::is_some)
            .collect::<Vec<_>>()
    };
    (!r.errors_conditional() && r.undetermined.is_empty() && mask(&r) == mask(fit)).then_some(r)
}

pub(super) fn effects(
    input: &run::Inputs<'_>,
    fit: &FitReport,
    transfer: &CalibrationTransfer,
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
        if !t.status.is_empty() || transfer.errors.is_empty() {
            out.push(missing(
                &t.source,
                if t.status.is_empty() {
                    &transfer.status
                } else {
                    &t.status
                },
            ));
            continue;
        }
        let scale = t.uncertainty.unwrap_or(0.).max(t.step) / t.step;
        let projection = |e: &CalibrationError, delta: &[f64]| {
            e.sensitivity
                .iter()
                .zip(delta)
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let index =
            |e: &CalibrationError| fit.estimates.iter().position(|x| x.name == e.name).unwrap();
        let outside = |e: &CalibrationError, shift: f64| {
            let j = index(e);
            let value = fit.estimates[j].value + shift;
            let g = input.settings.spectrum.groups.get(j);
            match g.map_or(input.temperature, |group| group.density) {
                Param::Free { lower, upper, .. } => {
                    (g.is_none() && value <= 0.)
                        || lower.is_some_and(|x| value <= x)
                        || upper.is_some_and(|x| value >= x)
                }
                Param::Fixed(_) => true,
            }
        };
        let check = |delta: &[f64]| {
            if transfer
                .errors
                .iter()
                .any(|e| outside(e, projection(e, delta) * scale))
            {
                return None;
            }
            refit(input, fit, delta, scale)
        };
        let left = check(&t.minus);
        let right = check(&t.plus);
        for e in &transfer.errors {
            let (a, b) = (projection(e, &t.minus), projection(e, &t.plus));
            let shift = (b - a) * 0.5;
            let sigma = t.uncertainty.map(|sd| shift.abs() * sd / t.step);
            if !t.step.is_finite()
                || t.step <= 0.
                || t.uncertainty.is_some_and(|u| u < 0.)
                || [t.minus.len(), t.plus.len()] != [e.sensitivity.len(); 2]
                || !shift.is_finite()
                || sigma.is_some_and(|v| v < 0. || !v.is_finite())
            {
                out.push(missing(
                    &t.source,
                    "not included: invalid reference sensitivity",
                ));
                continue;
            }
            let j = index(e);
            let value = fit.estimates[j].value;
            let limited = outside(e, a * scale)
                || outside(e, b * scale)
                || sigma.is_some_and(|v| outside(e, -v) || outside(e, v));
            let observed = |r: &Option<FitReport>| {
                let est = r.as_ref()?.estimates.get(j)?;
                let change = (est.value - value) / scale;
                (est.name == e.name && change.is_finite()).then_some(change)
            };
            let refit_minus = observed(&left);
            let refit_plus = observed(&right);
            let consistent = refit_minus.zip(refit_plus).is_some_and(|(x, y)| {
                let tolerance = 0.1 * a.abs().max(b.abs()).max(x.abs()).max(y.abs());
                (x + y).abs().max((x - a).abs()).max((y - b).abs()) <= tolerance
            });
            let status = if limited {
                "not included: unreliable linear estimate crossing a sample bound"
            } else if !consistent {
                "not included: unreliable linear estimate from the two sample refits"
            } else if (a + b).abs() > 0.1 * a.abs().max(b.abs()) {
                "not included: unreliable linear estimate with asymmetric reference response"
            } else if sigma.is_none() {
                "not included: reference uncertainty not supplied"
            } else {
                "linear reference contribution"
            };
            out.push(ReferenceEffect {
                source: t.source.clone(),
                name: e.name.clone(),
                shift: Some(shift),
                minus: Some(a),
                plus: Some(b),
                refit_minus,
                refit_plus,
                standard_error: sigma.filter(|_| !status.starts_with("not included")),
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
