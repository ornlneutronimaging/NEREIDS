use crate::*;
use ndarray::Array2;
use std::collections::BTreeMap;

pub const CALIBRATION_NOTE: &str =
    "Standard errors do not include uncertainty in the reference calibration.";

pub(crate) fn stop_message(distance: f64) -> String {
    format!(
        "{SEARCH_STOP}. The search could not improve the fit further. The estimated distance to the optimum is {distance:.4e} standard errors."
    )
}

pub fn fit_caution(report: &FitReport) -> Option<&'static str> {
    if report.termination == SEARCH_STOP {
        Some(SEARCH_STOP)
    } else if report.termination == ROUNDOFF {
        Some(ROUNDOFF)
    } else if !report.undetermined.is_empty() {
        Some("Fit has undetermined parameters")
    } else if report.errors_conditional() {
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
#[derive(Default)]
pub struct RegionalFit {
    pub fit: Option<FitReport>,
    pub held: Vec<(String, String, bool)>,
}

pub use nereids_core::records::pixel_status::{FITTED, UNVISITED};
pub const ROUNDOFF: &str = "Deviance reached round-off before convergence";
pub const SEARCH_STOP: &str = "Search stopped before convergence";
pub const ROUNDOFF_CODE: u8 = 4;
pub const STATIONARY: &str = "Stationary Poisson score";
pub const STATISTICAL: &str = "Statistical convergence";
pub const STEP_SIZE: &str = "Step-size convergence";

pub fn termination_code(reason: &str) -> &str {
    match reason {
        STATISTICAL => "statistical",
        STEP_SIZE => "step_size",
        STATIONARY => "stationary",
        ROUNDOFF | SEARCH_STOP => "roundoff",
        other => other,
    }
}

pub(crate) fn empty_map(input: &crate::run::Inputs<'_>, coords: &[(usize, usize)]) -> MapReport {
    let (_, h, w) = input.dataset.shape();
    let shape = (h, w);
    let mut status = Array2::from_elem(shape, pixel_status::MASKED);
    for &p in coords {
        status[p] = UNVISITED;
    }
    MapReport {
        region_warning: None,
        complete: false,
        threads_used: Some(0),
        provenance: input.provenance.clone(),
        names: vec![],
        parameter_names: vec![],
        estimates: BTreeMap::new(),
        status,
        statistic: Array2::from_elem(shape, f64::NAN),
        degrees_of_freedom: Array2::zeros(shape),
        iterations: Array2::zeros(shape),
        refinement_level: Array2::zeros(shape),
        termination: Array2::zeros(shape),
        stop_messages: BTreeMap::new(),
        max_shift: Array2::from_elem(shape, f64::NAN),
        max_pre_origin_fraction: None,
        reference_ev: Array2::from_elem(shape, f64::NAN),
        dropped_bins: Array2::zeros(shape),
        failure_messages: BTreeMap::new(),
        solver_failures: BTreeMap::new(),
        uniform_fallback_bins: Array2::zeros(shape),
        status_counts: BTreeMap::from([("masked".into(), h * w - coords.len())]),
        domain_excluded: vec![],
        unweighted: matches!(
            input.dataset.measurement,
            Measurement::Transmission {
                uncertainty: Uncertainty::Unweighted,
                ..
            }
        ),
    }
}

pub(crate) fn with_support(
    source: &std::sync::Arc<Provenance>,
    minimum: f64,
) -> std::sync::Arc<Provenance> {
    let mut p = source.clone();
    let limit = ScatteringLimit::at(minimum);
    if limit.is_some() || p.scattering_limit.is_some() {
        std::sync::Arc::make_mut(&mut p).scattering_limit = limit;
    }
    p
}

pub(crate) fn store_pixel(
    out: &mut MapReport,
    p: (usize, usize),
    result: Result<FitReport, AnalysisError>,
) {
    if let Err(e) = &result {
        let index = p.0 * out.status.ncols() + p.1;
        match e {
            AnalysisError::Input(diagnostic) => {
                if let Some(context) = diagnostic.context.as_deref() {
                    out.solver_failures
                        .insert(index, SolverFailure::InputContext(context.clone()));
                } else if e.detail() != e.summary() {
                    out.solver_failures
                        .insert(index, SolverFailure::Input(e.detail()));
                }
            }
            AnalysisError::Model { context, .. } => {
                out.solver_failures.insert(
                    index,
                    SolverFailure::Model(context.as_ref().clone(), e.detail()),
                );
            }
            AnalysisError::Convergence { last, .. } => {
                out.iterations[p] = last.iterations;
                out.solver_failures
                    .insert(index, SolverFailure::Stopped(last.as_ref().clone()));
            }
            _ => {}
        }
        out.failure_messages.insert(
            index,
            if matches!(e, AnalysisError::Convergence { .. }) {
                e.detail()
            } else {
                e.to_string()
            },
        );
    }
    let (code, label) = match result {
        Ok(f) => {
            if let Some(limit) = &f.provenance.scattering_limit
                && out
                    .provenance
                    .scattering_limit
                    .as_ref()
                    .is_none_or(|old| limit.minimum_ev < old.minimum_ev)
            {
                std::sync::Arc::make_mut(&mut out.provenance).scattering_limit =
                    Some(limit.clone());
            }
            if out.names.is_empty() {
                out.parameter_names = f.parameter_names;
                out.names = f.estimates.iter().map(|e| e.name.clone()).collect();
            }
            let shape = out.status.dim();
            for e in f.estimates {
                let m = out
                    .estimates
                    .entry(e.name.clone())
                    .or_insert_with(|| EstimateMap {
                        value: Array2::from_elem(shape, f64::NAN),
                        standard_error: Array2::from_elem(shape, f64::NAN),
                        bound: Array2::zeros(shape),
                        determined: Array2::zeros(shape),
                    });
                m.value[p] = e.value;
                m.standard_error[p] = e.standard_error.unwrap_or(f64::NAN);
                m.bound[p] = match e.bound {
                    Bound::Free => 0,
                    Bound::Lower => 1,
                    Bound::Upper => 2,
                    Bound::Fixed => 3,
                };
                m.determined[p] = u8::from(!f.undetermined.contains(&e.name));
            }
            let (Statistic::ChiSquare(v) | Statistic::Deviance(v)) = f.statistic;
            out.statistic[p] = v;
            out.degrees_of_freedom[p] = f.degrees_of_freedom;
            out.iterations[p] = f.iterations;
            out.refinement_level[p] = f.grid.level as u8;
            out.termination[p] = match f.termination.as_str() {
                STATISTICAL => 1,
                STEP_SIZE => 2,
                ROUNDOFF | SEARCH_STOP => ROUNDOFF_CODE,
                _ => 3,
            };
            if let Some(message) = f.stop_message {
                out.stop_messages
                    .insert(p.0 * out.status.ncols() + p.1, message);
            }
            out.uniform_fallback_bins[p] = f.grid.uniform_fallback_bins;
            out.dropped_bins[p] = f.dropped_bins;
            if let Some(omitted) = f.grid.max_pre_origin_fraction {
                out.max_pre_origin_fraction
                    .get_or_insert_with(|| Array2::from_elem(shape, f64::NAN))[p] = omitted;
            }
            out.max_shift[p] = f.grid.max_shift.unwrap_or(f64::NAN);
            out.reference_ev[p] = f.reference_energy_ev;
            (FITTED, "fitted")
        }
        Err(AnalysisError::Input(_)) => (pixel_status::INPUT, "input"),
        Err(AnalysisError::Geometry(_)) => (pixel_status::GEOMETRY, "geometry"),
        Err(AnalysisError::Model { .. }) => (pixel_status::MODEL, "model"),
        Err(AnalysisError::Io(_)) => (pixel_status::IO, "io"),
        Err(AnalysisError::Convergence { .. }) => (pixel_status::CONVERGENCE, "convergence"),
        Err(AnalysisError::Cancelled) => (pixel_status::CANCELLED, "cancelled"),
    };
    out.status[p] = code;
    *out.status_counts.entry(label.into()).or_default() += 1;
}

pub(crate) fn calibration_report(
    (c, s): (
        nereids_physics::calibration::Calibration,
        nereids_physics::calibration::CalibrationStatistics,
    ),
    region_warning: Option<String>,
    bin_averaged: bool,
    errors_scaled_by_residual_variance: bool,
    provenance: std::sync::Arc<Provenance>,
) -> CalibrationReport {
    use nereids_physics::calibration::FitStatistic;
    CalibrationReport {
        reference_densities: s.reference_densities,
        reference_selection: None,
        region_warning,
        errors_conditional: !s.bound_parameters.is_empty(),
        bound_parameters: s.bound_parameters,
        flux_weighting: provenance.flux_weighting.clone(),
        provenance: Some(with_support(&provenance, s.minimum_energy_ev)),
        threads_used: Some(s.threads_used),
        errors_scaled_by_residual_variance,
        standard_errors: crate::calibration::standard_errors(&c),
        calibration: crate::calibration::save(&c),
        statistic: match s.statistic {
            FitStatistic::ChiSquare(v) => Statistic::ChiSquare(v),
            FitStatistic::Deviance(v) => Statistic::Deviance(v),
        },
        degrees_of_freedom: s.degrees_of_freedom,
        termination: s.termination.into(),
        stop_message: s.remaining_se.map(stop_message),
        iterations: s.iterations,
        grid: GridDiagnostics {
            uniform_fallback_bins: s.uniform_fallback_bins,
            bin_averaged,
            level: s.refinement_level,
            max_shift: s.max_grid_shift,
            max_pre_origin_fraction: Some(s.max_pre_origin_fraction),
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

pub fn degrees_of_freedom_map(report: &MapReport) -> Array2<f64> {
    Array2::from_shape_fn(report.status.dim(), |p| {
        if report.status[p] == FITTED {
            report.degrees_of_freedom[p] as f64
        } else {
            f64::NAN
        }
    })
}

pub fn counts_statistic_maps(report: &MapReport) -> (Array2<f64>, Array2<f64>) {
    (
        Array2::from_shape_fn(report.status.dim(), |p| {
            report
                .pixel_statistic(p)
                .half_deviance()
                .unwrap_or(f64::NAN)
        }),
        degrees_of_freedom_map(report),
    )
}

pub(super) fn wrong_observations() -> AnalysisError {
    AnalysisError::Input(
        "Map replay failed. The observations, nuclear evaluations or exclusion mask may differ. Reopen the saved project, restore the original inputs or refit the map.".into(),
    )
}

pub(super) fn check_statistic(
    report: &FitReport,
    sigma: Option<&[f64]>,
) -> Result<(), AnalysisError> {
    let (Statistic::ChiSquare(value) | Statistic::Deviance(value)) = report.statistic;
    let mut replayed = 0.;
    let mut bins = 0;
    for (i, residual) in report.residuals.values.iter().enumerate() {
        if let Some(r) = residual {
            replayed += (r / sigma.map_or(1., |s| s[i])).powi(2);
            bins += 1;
        }
    }
    if (value - replayed).abs() <= 1e-8 * value + 1e-12 * f64::from(bins) {
        Ok(())
    } else {
        Err(wrong_observations())
    }
}

pub(super) fn check_replay(
    recorded: &Provenance,
    supplied: &mut Provenance,
) -> Result<(), AnalysisError> {
    let saved = &recorded.evaluations;
    let current = &supplied.evaluations;
    if (!saved.is_empty() && saved.len() != current.len())
        || saved.iter().zip(current).any(|(a, b)| {
            a.isotope != b.isotope
                || (a.evaluation.sha256.is_some() && a.evaluation.sha256 != b.evaluation.sha256)
        })
    {
        return Err(AnalysisError::Input(
            "Nuclear data differ from this map. Load the original evaluation or refit the map."
                .into(),
        ));
    }
    if (saved.is_empty() && !current.is_empty())
        || saved.iter().any(|m| m.evaluation.sha256.is_none())
    {
        supplied.warnings.push("No digest was saved for one or more evaluations. The nuclear data for this curve cannot be checked.".into());
    }
    Ok(())
}

pub(super) fn evaluation_library(
    members: &[MemberEvaluation],
    dataset: &Dataset,
) -> Option<String> {
    let names = members
        .iter()
        .filter_map(|m| m.evaluation.library.as_deref())
        .collect::<std::collections::BTreeSet<_>>();
    if !names.is_empty() {
        Some(names.into_iter().collect::<Vec<_>>().join(", "))
    } else if members.iter().all(|m| {
        matches!(
            m.evaluation.source,
            EvaluationSource::Synthetic | EvaluationSource::Unknown
        )
    }) {
        dataset.endf_library.clone()
    } else {
        None
    }
}

pub(crate) fn low_counts(
    values: &[f64],
    sigma: &[f64],
    excluded: Option<&[bool]>,
) -> Option<(f64, usize)> {
    let mut counts: Vec<_> = values
        .iter()
        .zip(sigma)
        .enumerate()
        .filter(|(i, (_, s))| s.is_finite() && !excluded.is_some_and(|mask| mask[*i]))
        .map(|(_, (&t, &s))| (t / s).powi(2))
        .collect();
    let n = counts.len();
    if n == 0 {
        return None;
    }
    let (left, middle, _) = counts.select_nth_unstable_by(n / 2, f64::total_cmp);
    let mut median = *middle;
    if n.is_multiple_of(2) {
        median = median.midpoint(left.iter().copied().fold(0., f64::max));
    }
    (median < 1.5 * n as f64).then_some((median, n))
}

pub(super) fn warn_ratio(
    p: &mut std::sync::Arc<Provenance>,
    low: Option<(f64, usize)>,
    pixels: Option<usize>,
) {
    let detail = if let Some((m, n)) = low {
        let which = if pixels.is_some() {
            "shared region, "
        } else {
            ""
        };
        let unit = if m.round() == 1. { "count" } else { "counts" };
        format!("{which}about {m:.0} effective {unit} per bin across {n} fitted bins")
    } else if let Some(count @ 1..) = pixels {
        let unit = if count == 1 {
            "pixel meets"
        } else {
            "pixels meet"
        };
        format!("{count} {unit} the low-count condition")
    } else {
        return;
    };
    std::sync::Arc::make_mut(p).warnings.push(format!(
        "If these uncertainties were computed from the same counts, low counts may bias the fit ({detail}) — fit the original counts if they are whole counts with bin edges, or use fewer, wider bins."
    ));
}

pub(super) fn spectrum_low(
    input: &crate::run::Inputs<'_>,
    data: &SpectrumData,
) -> Option<(f64, usize)> {
    if input.unweighted() {
        return None;
    }
    low_counts(&data.values, &data.uncertainty, Some(&input.excluded))
}

pub(super) fn warn_map(
    out: &mut MapReport,
    pixels: usize,
    fit: &mut Option<FitReport>,
    shared: Option<(f64, usize)>,
) {
    if let Some(f) = fit {
        warn_ratio(&mut f.provenance, shared, None);
    }
    warn_ratio(&mut out.provenance, shared, Some(0));
    warn_ratio(&mut out.provenance, None, Some(pixels));
}
