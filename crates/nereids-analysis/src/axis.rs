use crate::{AnalysisError, Geometry};
use nereids_core::units::EnergyScale;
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
    let bins = fit_axis(axis, scale, scale, &[], None)?;
    Ok(bins
        .times
        .iter()
        .zip(bins.excluded)
        .map(|(&t, skip)| if skip { f64::NAN } else { scale.energy_ev(t) })
        .collect())
}

/// Energy in eV at the measured bins on the scale used to select the fit window.
pub fn result_energies(p: &crate::Provenance) -> Result<Vec<f64>, AnalysisError> {
    let scale = energy_scale(p.geometry, false)?;
    let Some(c) = &p.calibration else {
        return display_energies(&p.axis, scale);
    };
    let measured = energy_scale(
        Geometry {
            time_zero_us: Some(c.time_zero_us),
            flight_path_m: Some(c.flight_path_m),
        },
        true,
    )?;
    Ok(fit_axis(&p.axis, scale, measured, &[], None)?.energies)
}

pub(crate) struct FitAxis {
    pub energies: Vec<f64>,
    pub times: Vec<f64>,
    pub edges: Option<Vec<f64>>,
    pub excluded: Vec<bool>,
    pub light_time_note: Option<String>,
}

pub(crate) fn fit_axis(
    axis: &crate::Axis,
    scale: EnergyScale,
    measured: EnergyScale,
    flagged: &[bool],
    window: Option<(f64, f64)>,
) -> Result<FitAxis, AnalysisError> {
    use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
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
                if tof && first.is_finite() && first <= limit {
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

pub(crate) fn flux_extensions(
    dataset: &crate::Dataset,
    settings: &crate::FitSettings,
    edges: Option<&[f64]>,
    excluded: &[bool],
) -> Result<Vec<crate::TableExtension>, AnalysisError> {
    let Some(edges) = edges else {
        return Ok(vec![]);
    };
    let mut bins = edges
        .windows(2)
        .zip(excluded)
        .filter_map(|(pair, &skip)| (!skip).then_some(pair));
    let Some(first) = bins.next() else {
        return Ok(vec![]);
    };
    let last = bins.next_back().unwrap_or(first);
    let lo = first[0].min(last[1]);
    let hi = first[0].max(last[1]);
    let (a, b) = match dataset.incident_flux.as_deref() {
        Some([]) => {
            return Err(AnalysisError::Input(
                "Supply a nonempty incident flux table.".into(),
            ));
        }
        Some(f) => {
            let (a, b) = (f[0].0, f[f.len() - 1].0);
            if !settings.extend_flux_nearest && (lo < a || hi > b) {
                return Err(AnalysisError::Input(
                    format!(
                        "The flux table covers {a} to {b} µs. Cover the bins from {lo} to {hi} µs or set extend_flux_nearest."
                    )
                    .into(),
                ));
            }
            (a, b)
        }
        None if settings.path == crate::FitPath::Counts && !settings.uniform_flux => {
            (first[0].midpoint(first[1]), last[0].midpoint(last[1]))
        }
        None => return Ok(vec![]),
    };
    let mut spans: Vec<crate::TableExtension> = Vec::new();
    for (i, pair) in edges.windows(2).enumerate() {
        if excluded[i] {
            continue;
        }
        let (lo, hi) = (pair[0].min(pair[1]), pair[0].max(pair[1]));
        for (start, end) in [(lo, a.min(hi)), (b.max(lo), hi)] {
            if start >= end {
                continue;
            }
            if let Some(last) = spans.last_mut()
                && (last.end == start || last.start == end)
            {
                last.start = last.start.min(start);
                last.end = last.end.max(end);
            } else {
                spans.push(crate::TableExtension {
                    table: "incident flux".into(),
                    start,
                    end,
                    unit: "µs".into(),
                });
            }
        }
    }
    Ok(spans)
}
