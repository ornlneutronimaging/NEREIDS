use crate::*;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Quality {
    Good,
    Caution,
    Poor,
    Unknown,
    Unweighted,
}

impl Quality {
    pub fn from_reduced(value: Option<f64>, unweighted: bool) -> Self {
        if unweighted {
            return Self::Unweighted;
        }
        match value {
            Some(v) if v.is_finite() && v >= 0. => {
                if v < 2. {
                    Self::Good
                } else if v < 5. {
                    Self::Caution
                } else {
                    Self::Poor
                }
            }
            _ => Self::Unknown,
        }
    }
}

pub fn fit_caution(report: &FitReport) -> Option<&'static str> {
    if !report.undetermined.is_empty() {
        Some("Fit has undetermined parameters")
    } else if report
        .estimates
        .iter()
        .any(|e| matches!(e.bound, Bound::Lower | Bound::Upper))
    {
        Some("Fit reached a parameter bound")
    } else if report.dropped_bins > 0 {
        Some("Fit excluded bins with missing uncertainty")
    } else {
        None
    }
}

pub fn plot_point(x: f64, y: f64) -> Option<[f64; 2]> {
    (x.is_finite() && y.is_finite()).then_some([x, y])
}

pub(crate) fn residuals(values: impl Iterator<Item = Option<f64>>) -> Residuals {
    let values: Vec<_> = values.map(|v| v.filter(|x| x.is_finite())).collect();
    let n = values.iter().flatten().count();
    let mean = (n > 0).then(|| values.iter().flatten().sum::<f64>() / n as f64);
    let rms =
        (n > 0).then(|| (values.iter().flatten().map(|v| v * v).sum::<f64>() / n as f64).sqrt());
    let max_abs = values.iter().flatten().map(|v| v.abs()).reduce(f64::max);
    Residuals {
        values,
        mean,
        rms,
        max_abs,
    }
}
pub(crate) fn collect_map(
    complete: bool,
    provenance: Arc<Provenance>,
    shape: (usize, usize),
    fits: impl IntoIterator<Item = ((usize, usize), Result<FitReport, AnalysisError>)>,
) -> MapReport {
    let mut out = MapReport {
        complete,
        provenance,
        estimates: BTreeMap::new(),
        pixels: Array2::from_elem(shape, None),
        statistic: Array2::from_elem(shape, None),
        degrees_of_freedom: Array2::from_elem(shape, None),
        status_counts: BTreeMap::new(),
    };
    let mut masked = shape.0 * shape.1;
    for (p, fit) in fits {
        masked -= 1;
        let status = match &fit {
            Ok(f) => {
                out.statistic[p] = Some(f.statistic);
                out.degrees_of_freedom[p] = Some(f.degrees_of_freedom);
                for e in &f.estimates {
                    let map = out
                        .estimates
                        .entry(e.name.clone())
                        .or_insert_with(|| EstimateMap {
                            value: Array2::from_elem(shape, None),
                            standard_error: Array2::from_elem(shape, None),
                        });
                    map.value[p] = Some(e.value);
                    map.standard_error[p] = e.standard_error;
                }
                "fitted"
            }
            Err(AnalysisError::Cancelled) => "cancelled",
            Err(AnalysisError::Input(_)) => "input",
            Err(AnalysisError::Geometry(_)) => "geometry",
            Err(AnalysisError::Model { .. }) => "model",
            Err(AnalysisError::Io(_)) => "io",
            Err(AnalysisError::Convergence { .. }) => "convergence",
        };
        *out.status_counts.entry(status.into()).or_default() += 1;
        out.pixels[p] = Some(fit.map(Arc::new).map_err(Into::into));
    }
    out.status_counts.insert("masked".into(), masked);
    out
}
pub(crate) fn calibration_report(
    (c, s): (
        nereids_physics::calibration::Calibration,
        nereids_physics::calibration::CalibrationStatistics,
    ),
    bin_averaged: bool,
    errors_scaled_by_residual_variance: bool,
) -> CalibrationReport {
    use nereids_physics::calibration::FitStatistic;
    CalibrationReport {
        errors_scaled_by_residual_variance,
        standard_errors: crate::calibration::standard_errors(&c),
        calibration: crate::calibration::save(&c),
        statistic: match s.statistic {
            FitStatistic::ChiSquare(v) => Statistic::ChiSquare(v),
            FitStatistic::Deviance(v) => Statistic::Deviance(v),
        },
        degrees_of_freedom: s.degrees_of_freedom,
        termination: s.termination.into(),
        iterations: s.iterations,
        grid: GridDiagnostics {
            bin_averaged,
            level: s.refinement_level,
            max_shift: s.max_grid_shift,
            max_pre_origin_fraction: None,
        },
        reference_energy_ev: s.reference_energy_ev,
    }
}

pub fn map_mean(values: &Array2<f64>, converged: &Array2<bool>) -> Option<f64> {
    if values.dim() != converged.dim() {
        return None;
    }
    let (sum, n) = values
        .iter()
        .zip(converged)
        .filter(|(v, c)| v.is_finite() && **c)
        .fold((0., 0usize), |(sum, n), (&v, _)| (sum + v, n + 1));
    (n > 0).then(|| sum / n as f64)
}

pub fn convergence_count(fitted: usize, total: usize) -> (f64, Quality) {
    let pct = if total > 0 {
        100. * fitted as f64 / total as f64
    } else {
        0.
    };
    (
        pct,
        if pct > 95. {
            Quality::Good
        } else if pct > 50. {
            Quality::Caution
        } else {
            Quality::Poor
        },
    )
}
