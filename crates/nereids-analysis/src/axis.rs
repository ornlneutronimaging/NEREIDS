use crate::{
    AnalysisError, Dataset, FitSettings, FlightPathReason, Geometry, Selection, SpectrumData,
    requires_flight_path,
};
use nereids_core::units::EnergyScale;
use nereids_physics::calibration::Calibration;
use serde::{Deserialize, Serialize};
pub(crate) fn exclusion_mask(
    energies: &[f64],
    flagged: &[bool],
    window: Option<(f64, f64)>,
) -> Result<Vec<bool>, AnalysisError> {
    if !flagged.is_empty() && flagged.len() != energies.len() {
        return Err(AnalysisError::Input(
            "Supply one exclusion flag per measured bin.".into(),
        ));
    }
    if window.is_some_and(|(lo, hi)| !(lo.is_finite() && hi.is_finite() && lo > 0. && lo <= hi)) {
        return Err(AnalysisError::Input(
            "Enter a positive, ordered energy window.".into(),
        ));
    }
    Ok(energies
        .iter()
        .enumerate()
        .map(|(i, e)| {
            flagged.get(i) == Some(&true) || window.is_some_and(|(lo, hi)| !(lo..=hi).contains(e))
        })
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Spacing {
    Linear,
    Log,
}

pub fn energy_grid(
    low: f64,
    high: f64,
    n: usize,
    spacing: Spacing,
) -> Result<Vec<f64>, AnalysisError> {
    if n < 2 {
        return Err(AnalysisError::Input(
            "Enter at least two energy points.".into(),
        ));
    }
    if !(low.is_finite() && high.is_finite() && low > 0. && high > low) {
        return Err(AnalysisError::Input(
            "Enter finite, positive energy limits in increasing order.".into(),
        ));
    }
    Ok(match spacing {
        Spacing::Linear => ndarray::Array1::linspace(low, high, n).to_vec(),
        Spacing::Log => ndarray::Array1::linspace(low.ln(), high.ln(), n)
            .mapv(f64::exp)
            .to_vec(),
    })
}

pub fn detector_time(energy_ev: f64, geometry: Geometry) -> Option<f64> {
    let t = energy_scale(geometry, true).ok()?.tof_us(energy_ev);
    t.is_finite().then_some(t)
}

pub fn energy_scale(geometry: Geometry, physical: bool) -> Result<EnergyScale, AnalysisError> {
    if !physical && (geometry.flight_path_m.is_none() || geometry.time_zero_us.is_none()) {
        return Ok(EnergyScale::nominal(1.));
    }
    match (geometry.time_zero_us, geometry.flight_path_m) {
        (Some(t), Some(l)) if t.is_finite() && l.is_finite() && l > 0. => Ok(EnergyScale {
            t0_us: t,
            flight_path_m: l,
        }),
        _ => Err(AnalysisError::Geometry(
            "Enter a time origin and a positive flight path.".into(),
        )),
    }
}

/// Energy in eV for each measured bin, with NaN for bins starting at or before light arrival.
pub fn display_energies(axis: &crate::Axis, scale: EnergyScale) -> Result<Vec<f64>, AnalysisError> {
    if axis.unit != nereids_io::spectrum::SpectrumUnit::TofMicroseconds {
        return Ok(axis.energies(scale)?);
    }
    Ok(fit_axis(axis, scale, scale, &[], None)?.energies)
}

/// Bin energies for choosing the fit window, before any fitted change to the scale.
pub fn result_energies(source: &crate::Provenance) -> Result<Vec<f64>, AnalysisError> {
    let scale = energy_scale(source.geometry, false)?;
    let Some(c) = &source.calibration else {
        return display_energies(&source.axis, scale);
    };
    let measured = EnergyScale {
        t0_us: c.time_zero_us,
        flight_path_m: c.flight_path_m,
    };
    calibrated_energies(&source.axis, scale, measured)
}

/// Energies of the fitted spectrum in acquisition order, with NaN before light arrival.
pub fn fitted_energies(report: &crate::FitReport) -> Result<Vec<f64>, AnalysisError> {
    let p = &report.provenance;
    let (_, fitted) = fit_geometries(report);
    calibrated_energies(
        &p.axis,
        energy_scale(p.geometry, false)?,
        energy_scale(fitted, false)?,
    )
}

/// Geometry for selecting detector bins and geometry for displaying the fitted spectrum.
pub fn fit_geometries(report: &crate::FitReport) -> (Geometry, Geometry) {
    use crate::EstimateRole::{FlightPath, TimeOrigin};
    let p = &report.provenance;
    let geometry = |c: &crate::SavedCalibration| Geometry {
        time_zero_us: Some(c.time_zero_us),
        flight_path_m: Some(c.flight_path_m),
    };
    let start = p.calibration.as_ref().map_or(p.geometry, geometry);
    let mut fitted = report.fitted_calibration.as_ref().map_or(start, geometry);
    for (role, value) in [
        (TimeOrigin, &mut fitted.time_zero_us),
        (FlightPath, &mut fitted.flight_path_m),
    ] {
        if let Some(e) = report
            .estimate(role)
            .filter(|e| e.bound != crate::Bound::Fixed)
        {
            *value = Some(e.value);
        }
    }
    (start, fitted)
}

/// Calibrated energies in eV, with NaN for bins at or before light arrival.
///
/// # Errors
/// Invalid geometry, an empty axis, invalid input energies or all bins excluded by light arrival.
pub fn calibrated_energies(
    axis: &crate::Axis,
    scale: EnergyScale,
    measured: EnergyScale,
) -> Result<Vec<f64>, AnalysisError> {
    Ok(fit_axis(axis, scale, measured, &[], None)?.energies)
}

pub(crate) struct FitAxis {
    energies: Vec<f64>,
    pub times: Vec<f64>,
    pub edges: Option<Vec<f64>>,
    pub excluded: Vec<bool>,
    pub light_time_note: Option<String>,
}

pub(crate) fn configured_axis(
    dataset: &Dataset,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
) -> Result<(EnergyScale, FitAxis), AnalysisError> {
    let reason = requires_flight_path(dataset, settings)
        .or(calibration.map(|_| FlightPathReason::Calibration));
    if let Some(message) = reason.and_then(|r| r.missing(dataset.geometry)) {
        return Err(AnalysisError::Geometry(message.into()));
    }
    let scale = energy_scale(dataset.geometry, reason.is_some())?;
    let measured = calibration.map_or(scale, |c| c.energy_scale);
    let axis = fit_axis(
        &dataset.axis,
        scale,
        measured,
        &settings.spectrum.excluded,
        settings.spectrum.energy_range_ev,
    )?;
    Ok((scale, axis))
}

/// Return calibrated energies in eV and optional pooled observations in acquisition order.
///
/// Excluded bins have NaN energy and missing observations. Omit the selection for a map.
pub fn fit_observations(
    dataset: &Dataset,
    settings: &FitSettings,
    calibration: Option<&Calibration>,
    selection: Option<&Selection>,
) -> Result<(Vec<f64>, Option<SpectrumData>), AnalysisError> {
    let (_, mut axis) = configured_axis(dataset, settings, calibration)?;
    let mut data = selection
        .map(|s| crate::dataset::masked_spectrum(dataset, s, Some(&axis.excluded), &|| false))
        .transpose()?;
    for (i, excluded) in axis.excluded.into_iter().enumerate() {
        if excluded {
            axis.energies[i] = f64::NAN;
            if let Some(d) = &mut data {
                d.missing[i] = true;
                d.uncertainty[i] = f64::INFINITY;
            }
        }
    }
    Ok((axis.energies, data))
}

pub(crate) fn fit_axis(
    axis: &crate::Axis,
    scale: EnergyScale,
    measured: EnergyScale,
    flagged: &[bool],
    window: Option<(f64, f64)>,
) -> Result<FitAxis, AnalysisError> {
    use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
    if [scale, measured]
        .iter()
        .any(|s| !s.t0_us.is_finite() || !s.flight_path_m.is_finite() || s.flight_path_m <= 0.)
    {
        return Err(AnalysisError::Geometry(
            "Enter a time origin and a positive flight path.".into(),
        ));
    }
    let tof = axis.unit == SpectrumUnit::TofMicroseconds;
    let edges = if tof {
        (axis.kind == SpectrumValueKind::BinEdges).then(|| axis.values.clone())
    } else {
        axis.bin_edges_us(scale)?
    };
    let times = if !tof {
        axis.detector_times(scale)?
    } else if let Some(raw) = &edges {
        raw.windows(2).map(|w| w[0].midpoint(w[1])).collect()
    } else {
        axis.values.clone()
    };
    let limit = measured.t0_us + measured.light_time_us();
    if times.is_empty() || !limit.is_finite() {
        return Err(AnalysisError::Geometry(
            "Supply a nonempty axis and a finite light arrival time.".into(),
        ));
    }
    let mut early = Vec::new();
    let mut flags = exclusion_mask(&times, flagged, None)?;
    let energies = if !tof && scale == measured {
        axis.energies(scale)?
    } else {
        times
            .iter()
            .enumerate()
            .map(|(i, &time)| {
                if flags[i] {
                    return f64::NAN;
                }
                let first = edges.as_ref().map_or(time, |e| e[i].min(e[i + 1]));
                if first.is_finite() && first <= limit {
                    early.push(i);
                    flags[i] = true;
                    return f64::NAN;
                }
                measured.energy_ev(time)
            })
            .collect()
    };
    let excluded = exclusion_mask(&energies, &flags, window)?;
    if (window.is_some() || !early.is_empty()) && excluded.iter().all(|v| *v) {
        return Err(AnalysisError::Input(
            crate::Diagnostic::from(
                "The fit window contains no usable bins. Widen the fit window.",
            )
            .with_remedy(crate::Remedy::WidenFitRange),
        ));
    }
    let light_time_note = (!early.is_empty()).then(|| {
        let count = early.len();
        let unit = if count == 1 { "bin" } else { "bins" };
        let ranges = early
            .chunk_by(|a, b| *b == *a + 1)
            .map(|run| match run {
                [i] => i.to_string(),
                _ => format!("{}–{}", run[0], run[run.len() - 1]),
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "Excluded {count} detector {unit} starting at or before the light arrival time \
             ({limit} µs). Zero-based indices {ranges}."
        )
    });
    Ok(FitAxis {
        energies,
        times,
        edges,
        excluded,
        light_time_note,
    })
}

pub(crate) fn check_tables(input: &mut crate::run::Inputs<'_>) {
    let mut bins = input.excluded.iter().enumerate().filter(|(_, x)| !**x);
    let Some((i, _)) = bins.next() else { return };
    let j = bins.next_back().map_or(i, |(j, _)| j);
    let (a, b) = (input.times[i], input.times[j]);

    let p = std::sync::Arc::make_mut(&mut input.provenance);
    let mut note = String::new();
    let mut check = |name, unit, [lo, hi]: [f64; 2], x: f64, y: f64, selected| {
        let (min, max) = (x.min(y), x.max(y));
        if min < lo - lo.abs() * 1e-12 || max > hi + hi.abs() * 1e-12 {
            note += &format!(
                "{name} covers {lo}–{hi} {unit}. Selected {selected} span {min}–{max} {unit}. "
            );
        }
    };
    if let Some(f) = &p.incident_flux
        && f.windows(2).any(|w| w[0].1 != w[1].1)
    {
        let range = [f[0].0, f[f.len() - 1].0];
        check("Beam spectrum", "µs", range, a, b, "centres");
    }
    if let Some((name, bounds)) = pulse_range(p) {
        let scale = input.calibration.map_or(input.scale, |c| c.energy_scale);
        let (times, span) = match &input.edges {
            Some(v) => ([v[i], v[j + 1]], "bin edges"),
            None => ([a, b], "centres"),
        };
        let [x, y] = times.map(|t| scale.energy_ev(t));
        check(name, "eV", bounds, x, y, span);
    }
    if !note.is_empty() {
        note.push_str("Outside a table the response is held at the end value.");
        p.warnings.push(note);
    }
}

fn pulse_range(p: &crate::Provenance) -> Option<(&'static str, [f64; 2])> {
    use crate::Param::Fixed;
    use L::{Constant, InverseLambda, SqrtE};
    use nereids_core::records::{SavedLaw as L, SavedResolution as R, TransmissionInstrument as I};
    let fixed = |l: &L| matches!(l, Constant(_) | SqrtE(0., _) | InverseLambda(_, 0.));
    let saved = match (&p.calibration, &p.settings.instrument) {
        (Some(c), _) => Some(&c.resolution),
        (_, Some(I::Measured(r))) => Some(r),
        _ => None,
    };
    let (e, k, scaled) = if let Some(r) = saved {
        match r {
            R::Moderator {
                alpha: a,
                storage: s,
                energy_bounds: b,
                ..
            } if !fixed(a) || !fixed(s) => return Some(("Moderator grid", *b)),
            R::Tabulated { energies, kernels } => (energies, kernels, false),
            _ => return None,
        }
    } else {
        match &p.settings.instrument {
            Some(I::Moderator {
                energy_bounds: b,
                shape,
                ..
            }) if shape[0] != Fixed(0.) => return Some(("Moderator grid", *b)),
            Some(I::Tabulated {
                energies,
                kernels,
                width,
                ..
            }) => (energies, kernels, width[1] != Fixed(0.)),
            _ => return None,
        }
    };
    k.windows(2)
        .any(|w| scaled || w[0] != w[1])
        .then_some(("Tabulated pulse", [*e.first()?, *e.last()?]))
}
