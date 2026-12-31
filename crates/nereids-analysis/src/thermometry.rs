//! Temperature readings from one series of paired counts on a Debye solid.
mod map;
mod spectra;
#[cfg(test)]
pub(crate) mod tests;
pub use map::{TemperatureMap, map};
pub use spectra::{GeometrySettings, Pair, Spectrum, block_sums, spectra};

use crate::{
    AnalysisError, CalibrationReport, Dataset, EstimateRole, FitGroup, FitPath, FitReport,
    FitSettings, Isotopes, Param, ReferenceValues, RunControl, SavedCalibration, SavedLaw,
    SavedResolution, Selection, TransmissionInstrument, background::input, calibration, defaults,
    termination_code,
};
use nereids_physics::{
    calibration::Calibration as Instrument,
    doppler::{SampleTemperature, effective_temperature, sample_temperature},
    xs::{CrossSectionError, CrossSectionPlan},
};
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{}", .0.explanation())]
    Analysis(#[from] AnalysisError),
    #[error(transparent)]
    Physics(#[from] CrossSectionError),
    #[error("{0}")]
    Value(String),
    #[error("{0}")]
    Calibration(String, #[source] AnalysisError),
}

type Result<T> = std::result::Result<T, Error>;
type Probe = (&'static str, [(Instrument, f64); 2]);

#[derive(Clone)]
pub struct Calibration {
    pub reference: Spectrum,
    pub report: CalibrationReport,
    pub debye_k: f64,
    pub lines: Vec<(f64, f64, f64)>,
    pub probes: Vec<Probe>,
    pub note: String,
    isotopes: Isotopes,
    group: FitGroup,
}

pub struct Reading {
    pub fit: FitReport,
    pub conversion: SampleTemperature,
    pub effective_k: f64,
    pub interval_k: Option<(Option<f64>, f64)>,
    pub error_k: Option<f64>,
    pub effective_errors_k: Vec<(&'static str, Option<f64>)>,
    pub note: String,
}

fn shifted(mut cal: SavedCalibration, step: &[f64], sign: f64) -> Result<(Instrument, f64)> {
    for (value, d) in cal.values.iter_mut().zip(step) {
        *value += sign * d;
    }
    let set = |role: &str, x: &mut f64| {
        if let Some(i) = cal.roles.iter().position(|r| r == role) {
            *x = cal.values[i];
        }
    };
    set("TimeZero", &mut cal.time_zero_us);
    if cal.resolution_path_m == cal.flight_path_m {
        set("FlightPath", &mut cal.resolution_path_m);
    }
    set("FlightPath", &mut cal.flight_path_m);
    match &mut cal.resolution {
        SavedResolution::Gaussian { widths } => {
            set("TimingWidth", &mut widths[0]);
            set("PathWidth", &mut widths[1]);
            set("DecayTime", &mut widths[2]);
        }
        SavedResolution::Moderator {
            alpha: SavedLaw::SqrtE(a, b),
            beta,
            storage: SavedLaw::Constant(r),
            burst_sigma_us: Some(sigma),
            channel_fwhm_us: Some(width),
            ..
        } => {
            let roles = nereids_physics::resolution::Moderator::<Param>::ROLES;
            for (v, role) in [a, b, beta, r, sigma, width].into_iter().zip(roles) {
                set(&format!("{role:?}"), v);
            }
        }
        _ => {
            if let Some(role) = cal.roles.iter().find(|r| r.starts_with("Width")) {
                return Err(Error::Value(format!(
                    "Cannot propagate {role}. Supply a measured response or moderator."
                )));
            }
        }
    }
    Ok((calibration::load(cal)?, 1.))
}

fn check_bounds(report: &CalibrationReport, label: &str) -> Result<()> {
    if report.bound_parameters.is_empty() {
        return Ok(());
    }
    let cal = calibration::load(report.calibration.clone())?;
    let mut names = report.bound_parameters.clone();
    let mut annotate = |name: &str, bound: String| {
        if let Some(n) = names.iter_mut().find(|n| *n == name) {
            n.push_str(&format!(" ({})", bound.to_lowercase()));
        }
    };
    for (role, bound) in cal.covariance_roles.iter().zip(cal.active_bounds) {
        if let Some(b) = bound {
            annotate(&role.to_string(), format!("{b:?}"));
        }
    }
    for d in &report.reference_densities {
        annotate(&d.name, format!("{:?}", d.bound));
    }
    Err(Error::Value(format!(
        "{label} at a bound on {}",
        names.join(", ")
    )))
}

fn directions(report: &CalibrationReport) -> Result<Vec<Vec<f64>>> {
    let cov = &report.calibration.covariance;
    let n = cov.len();
    if n == 0
        || cov
            .iter()
            .any(|row| row.len() != n || row.iter().any(|v| !v.is_some_and(f64::is_finite)))
    {
        return Err(Error::Value("Missing calibration covariance".into()));
    }
    let scale = report
        .statistic
        .reduced(report.degrees_of_freedom)
        .ok_or_else(|| Error::Value("No residual degrees of freedom in the calibration".into()))?
        .max(1.);
    // The counts solver equilibrates the diagonal and rejects small positive pivots.
    let mut cols = Vec::<Vec<f64>>::new();
    for i in 0..n {
        let mut col = vec![0.; n];
        for j in i..n {
            let x = cov[j][i].unwrap_or_default() * scale
                - cols.iter().map(|c| c[i] * c[j]).sum::<f64>();
            if i == j && x <= 0. {
                return Err(Error::Value("Matrix is not positive definite".into()));
            }
            col[j] = if i == j { x.sqrt() } else { x / col[i] };
        }
        cols.push(col);
    }
    Ok(cols)
}

fn probes(
    report: &CalibrationReport,
    bg: &crate::DetectorBackground,
    reference_k: f64,
    error: f64,
    mut solve: impl FnMut(f64, f64, Option<&str>) -> Result<CalibrationReport>,
) -> Result<Vec<Probe>> {
    check_bounds(report, "Calibration")?;
    let mut probes = Vec::new();
    for direction in directions(report)? {
        let shift = |sign| shifted(report.calibration.clone(), &direction, sign);
        probes.push(("calibration", [shift(-1.)?, shift(1.)?]));
    }
    if bg.strength <= bg.standard_error {
        return Err(Error::Value(
            "The detector strength interval reaches zero".into(),
        ));
    }
    for (name, dt, ds) in [
        ("reference", error, 0.),
        ("strength", 0., bg.standard_error / bg.strength),
    ] {
        if dt == 0. && ds == 0. {
            continue;
        }
        let mut shift = |sign: f64| -> Result<_> {
            let scale = 1. + sign * ds;
            let r = solve(reference_k + sign * dt, scale, Some(name))?;
            check_bounds(&r, &format!("{name} probe"))?;
            stationary(&format!("The {name} calibration probe"), &r.termination)?;
            Ok((calibration::load(r.calibration)?, scale))
        };
        probes.push((name, [shift(-1.)?, shift(1.)?]));
    }
    Ok(probes)
}

fn calibration_error(
    e: AnalysisError,
    instrument: &TransmissionInstrument,
    probe: Option<&str>,
) -> Error {
    use AnalysisError::{Convergence, Model};
    use TransmissionInstrument::{Gaussian, Moderator, Tabulated};
    let limit = match &e {
        Convergence { last, .. } if !last.cancelled => last.omission_limit_reached,
        Model { context, .. } if context.pre_origin_stop == Some(FitPath::Counts) => true,
        _ => return e.into(),
    };
    let reason = if limit {
        "reached the pre-origin limit"
    } else {
        "did not converge"
    };
    if let Some(name) = probe {
        return Error::Value(format!("The {name} refit {reason}."));
    }
    let params: &[Param] = match instrument {
        Gaussian(p) => p,
        Moderator { shape, .. } => shape,
        Tabulated { width, .. } => width,
        _ => &[],
    };
    let advice = if params.iter().any(|p| matches!(p, Param::Free { .. })) {
        "Check the masks first, then the starting pulse."
    } else {
        "Check the masks."
    };
    Error::Calibration(format!("Calibration {reason}. {advice}"), e)
}

fn failure(error: Error) -> Result<String> {
    if let Error::Analysis(e) = &error
        && (matches!(e, AnalysisError::Cancelled)
            || matches!(e, AnalysisError::Convergence { last, .. } if last.cancelled))
    {
        return Err(error);
    }
    Ok(format!(
        "Error estimate failed. No combined interval. {error}"
    ))
}

fn start_probes(data: &mut Dataset, settings: &mut FitSettings, report: &CalibrationReport) {
    use TransmissionInstrument::{Gaussian, Moderator, Tabulated};
    let cal = &report.calibration;
    data.geometry.time_zero_us = Some(cal.time_zero_us);
    data.geometry.flight_path_m = Some(cal.flight_path_m);
    let pulse: &mut [Param] = match &mut settings.instrument {
        Some(Gaussian(p)) => p,
        Some(Moderator { shape, .. }) => shape,
        Some(Tabulated { width, .. }) => width,
        _ => &mut [],
    };
    // Counts reports free parameters in this order, omitting equal bounds.
    let starts = settings
        .time_zero_us
        .iter_mut()
        .chain(&mut settings.flight_path_m)
        .chain(pulse)
        .chain(settings.spectrum.groups.iter_mut().map(|g| &mut g.density))
        .filter_map(|p| match p {
            Param::Free {
                start,
                lower,
                upper,
            } if lower.is_none() || lower != upper => Some(start),
            _ => None,
        });
    let densities = report.reference_densities.iter().map(|d| &d.value);
    for (start, &value) in starts.zip(cal.values.iter().chain(densities)) {
        *start = value;
    }
}

/// Fit a reference and prepare shared uncertainty probes for its series.
pub fn calibrate<'a>(
    reference: &Spectrum,
    isotopes: Isotopes,
    mut group: FitGroup,
    instrument: TransmissionInstrument,
    debye_k: f64,
    reference_k: f64,
    reference_error_k: f64,
    control: impl Into<RunControl<'a>>,
) -> Result<Calibration> {
    let control = control.into();
    if !reference_error_k.is_finite() || reference_error_k < 0. {
        return Err(
            input("Supply a finite nonnegative reference temperature error in kelvin.").into(),
        );
    }
    let (lo, hi) = reference.geometry.window_ev;
    let mut lines = Vec::new();
    for &(z, a, _) in &group.members {
        let data = isotopes
            .get(&(z, a))
            .ok_or_else(|| AnalysisError::missing_isotope(z, a))?;
        for (e, w) in CrossSectionPlan::new(data)?.resolved_poles()? {
            if (lo..=hi).contains(&e) {
                lines.push((e, w, data.awr));
            }
        }
    }
    let effective = |k| effective_temperature(k, debye_k);
    sample_temperature(effective(reference_k)?, debye_k, &lines)?;
    let mut settings = defaults::fit(vec![], FitPath::Counts);
    settings.spectrum.groups.push(group.clone());
    settings.time_zero_us = Some(reference.geometry.t0_us);
    settings.flight_path_m = Some(reference.geometry.flight_path_m);
    settings.instrument = Some(instrument.clone());
    let pixel = &Selection::Pixel(0, 0);
    let mut data = reference.data.clone();
    let mut solve = |t, scale, probe: Option<&str>| {
        settings.reference = Some(ReferenceValues {
            temperature_k: Some(effective(t)?),
            densities: vec![Some(settings.spectrum.groups[0].density.start())],
        });
        settings.background_shapes = reference.scaled(scale);
        let report = calibration::calibrate_foil(&data, pixel, &isotopes, &settings, control)
            .map_err(|e| calibration_error(e, &instrument, probe))?;
        if probe.is_none() {
            start_probes(&mut data, &mut settings, &report);
        }
        Ok(report)
    };
    let report = solve(reference_k, 1., None)?;
    let bg = &reference.background;
    let (probes, note) = match probes(&report, bg, reference_k, reference_error_k, solve) {
        Ok(p) => (p, String::new()),
        Err(e) => (vec![], failure(e)?),
    };
    group.density = defaults::density(group.density.start());
    Ok(Calibration {
        reference: reference.clone(),
        report,
        debye_k,
        lines,
        probes,
        note,
        isotopes,
        group,
    })
}

fn stationary(subject: &str, code: &str) -> Result<()> {
    if code == "stationary" {
        return Ok(());
    }
    Err(Error::Value(format!(
        "{subject} was not stationary ({code})."
    )))
}

fn temperature(fit: &FitReport) -> Result<f64> {
    if !fit.errors_conditional()
        && let Some(t) = fit.estimate(EstimateRole::Temperature)
        && t.standard_error.is_some()
    {
        return Ok(t.value);
    }
    let limits = fit.bound_parameters().collect::<Vec<_>>().join(", ");
    Err(Error::Value(format!(
        "Sample fit at a bound or undetermined. {limits}"
    )))
}

impl Calibration {
    fn settings(&self, temperature: Param) -> crate::FitSettings {
        let mut settings = defaults::fit(vec![], FitPath::Counts);
        settings.spectrum.groups.push(self.group.clone());
        settings.spectrum.temperature = Some(temperature);
        settings
    }

    fn convert(&self, t: f64) -> Result<SampleTemperature> {
        Ok(sample_temperature(t, self.debye_k, &self.lines)?)
    }
    fn interval(
        &self,
        r: &mut Reading,
        scatter: f64,
        mut solve: impl FnMut(&Instrument, f64) -> Result<FitReport>,
    ) -> Result<()> {
        let mut parts = [("calibration", 0_f64), ("reference", 0.), ("strength", 0.)];
        for (name, pair) in &self.probes {
            let mut probe = |(cal, scale): &(Instrument, f64)| {
                let fit = solve(cal, *scale)?;
                let subject = format!("The {name} reading probe");
                stationary(&subject, termination_code(&fit.termination))?;
                temperature(&fit)
            };
            let low = probe(&pair[0])?;
            let shift = (probe(&pair[1])? - low) / 2.;
            if let Some((_, v)) = parts.iter_mut().find(|(key, _)| key == name) {
                *v = v.hypot(shift);
            }
        }
        let width = parts.iter().fold(scatter, |s, (_, v)| s.hypot(*v));
        let lower = r.effective_k - width;
        let lo = if lower <= 0.375 * self.debye_k {
            None
        } else {
            Some(self.convert(lower)?.sample_k)
        };
        let hi = self.convert(r.effective_k + width)?.sample_k;
        if lo.is_none() {
            r.note = "The interval reaches the Debye floor and has no positive lower bound.".into();
        }
        r.interval_k = Some((lo, hi));
        r.error_k = lo.map(|x| (hi - x) / 2.);
        r.effective_errors_k
            .extend(parts.map(|(k, v)| (k, Some(v))));
        Ok(())
    }
}

/// Read another pair from the calibrated series using free effective-temperature bounds.
pub fn read<'a>(
    run: &Spectrum,
    cal: &Calibration,
    temperature_k: Param,
    control: impl Into<RunControl<'a>>,
) -> Result<Reading> {
    if !Arc::ptr_eq(&run.background, &cal.reference.background) || run.index == cal.reference.index
    {
        return Err(input("Use another pair from the same spectra call as the reference.").into());
    }
    if matches!(temperature_k, Param::Fixed(_)) {
        return Err(input("Supply a free effective temperature in kelvin.").into());
    }
    let control = control.into();
    let mut settings = cal.settings(temperature_k);
    let pixel = &Selection::Pixel(0, 0);
    reading(cal, |c, scale| {
        settings.background_shapes = run.scaled(scale);
        crate::fit(&run.data, pixel, &cal.isotopes, &settings, Some(c), control)
            .map_err(Error::from)
    })
}

fn reading(
    cal: &Calibration,
    mut solve: impl FnMut(&Instrument, f64) -> Result<FitReport>,
) -> Result<Reading> {
    let report = &cal.report;
    let instrument = calibration::load(report.calibration.clone())?;
    let fit = solve(&instrument, 1.)?;
    let t = temperature(&fit)?;
    let scatter = fit
        .counts
        .as_ref()
        .and_then(|x| x.sensitivity.as_ref())
        .and_then(|s| s.temperature_error_with_scatter);
    let mut r = Reading {
        fit,
        effective_k: t,
        conversion: cal.convert(t)?,
        note: cal.note.clone(),
        interval_k: None,
        error_k: None,
        effective_errors_k: vec![("scatter", scatter)],
    };
    if let Some(s) = scatter {
        if r.note.is_empty()
            && let Err(e) = cal.interval(&mut r, s, solve)
        {
            r.note = failure(e)?;
        }
    } else {
        r.note
            .push_str(" Too few informative dips or singular dip contrast. No combined interval.");
    }
    for (label, code) in [
        ("Calibration", report.termination.as_str()),
        ("Sample fit", termination_code(&r.fit.termination)),
    ] {
        if let Err(reason) = stationary(label, code) {
            r.note.push_str(&format!(" {reason}"));
        }
    }
    if let (Some(sample), Some(reference)) = (
        r.fit.statistic.reduced(r.fit.degrees_of_freedom),
        report.statistic.reduced(report.degrees_of_freedom),
    ) && sample > 2. * reference
    {
        r.note.push_str(" Run deviance per degree of freedom exceeds twice the reference's. Check the masks and setup.");
    }
    r.note = r.note.trim().into();
    Ok(r)
}
