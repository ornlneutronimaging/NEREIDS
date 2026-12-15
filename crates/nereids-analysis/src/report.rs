use crate::*;
mod summary;
use ndarray::Array2;
use std::collections::BTreeMap;
pub use summary::*;

#[derive(Debug, PartialEq)]
pub struct GaussianReference {
    pub spread: f64,
    pub distance: f64,
}

/// Approximate reduced chi-square spread and signed distance from one for a weighted Gaussian fit.
pub fn statistic_reference(
    statistic: Statistic,
    degrees_of_freedom: usize,
) -> Option<GaussianReference> {
    let Statistic::ChiSquare(_) = statistic else {
        return None;
    };
    let reduced = statistic.reduced(degrees_of_freedom)?;
    let spread = (2. / degrees_of_freedom as f64).sqrt();
    let distance = (reduced - 1.) / spread;
    Some(GaussianReference { spread, distance })
}

pub(crate) fn stop_message(distance: f64) -> String {
    format!(
        "{SEARCH_STOP}. The search could not improve the fit further. The estimated distance to the optimum is {distance:.4e} standard errors."
    )
}

pub fn stopped_early(termination: &str) -> bool {
    matches!(termination, ROUNDOFF | SEARCH_STOP)
}

fn policy_limit(s: &FitSettings, name: &str) -> bool {
    use EstimateRole as E;
    use nereids_physics::{calibration::CalibrationRole::*, resolution::Moderator};
    let policy = |p| {
        matches!(
            p,
            Param::Free {
                bound_source: BoundSource::Policy,
                ..
            }
        )
    };
    let spec = &s.spectrum;
    for (role, p) in [
        (E::Temperature, spec.temperature),
        (E::TimeOrigin, s.time_zero_us),
        (E::FlightPath, s.flight_path_m),
    ] {
        if name == role.name() {
            return p.is_some_and(policy);
        }
    }
    for (i, &p) in spec.normalization.iter().enumerate() {
        if name == E::Normalization(i).name() {
            return policy(p);
        }
    }
    let (shape, roles): (&[Param], &[_]) = match &s.instrument {
        Some(TransmissionInstrument::Gaussian(p)) => (p, &[TimingWidth, PathWidth, DecayTime]),
        Some(TransmissionInstrument::Tabulated { width, .. }) => {
            (width, &[WidthScale, WidthExponent])
        }
        Some(TransmissionInstrument::Moderator { shape, .. }) => {
            (shape, &Moderator::<Param>::ROLES)
        }
        _ => return false,
    };
    shape.iter().zip(roles).enumerate().any(|(i, (&p, role))| {
        policy(p) && (name == E::Resolution(i).name() || name == role.to_string())
    })
}

pub(crate) fn policy_hits(s: &FitSettings, estimates: &[Estimate]) -> Vec<String> {
    estimates
        .iter()
        .filter(|e| matches!(e.bound, Bound::Lower | Bound::Upper) && policy_limit(s, &e.name))
        .map(|e| e.name.clone())
        .collect()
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

pub(crate) fn standardized(
    raw: &Residuals,
    sigma: &[f64],
    variance: Option<f64>,
) -> Option<Residuals> {
    let scale = variance.filter(|v| v.is_finite() && *v > 0.)?.sqrt();
    Some(residuals(raw.values.iter().zip(sigma).map(|(r, s)| {
        (s.is_finite() && *s > 0.)
            .then(|| r.map(|v| v / (s * scale)))
            .flatten()
    })))
}

pub struct CountRatios {
    pub observed: Vec<Option<f64>>,
    pub predicted: Vec<Option<f64>>,
    pub differences: Residuals,
}

/// Compare raw and expected arm ratios using the recorded exposure.
pub fn count_ratios(report: &FitReport) -> Option<CountRatios> {
    let arms = report.counts.as_ref()?;
    let c = report.provenance.exposure?.for_replay().ratio();
    let n = arms.open.len();
    if n == 0
        || arms.sample.len() != n
        || arms.expected_open.len() != n
        || arms.expected_sample.len() != n
        || report.residuals.values.len() != n
    {
        return None;
    }
    let ratio = |s: f64, o: f64| {
        let value = s / (c * o);
        (o > 0. && value.is_finite()).then_some(value)
    };
    let observed: Vec<_> = (0..n)
        .map(|i| ratio(arms.sample[i] as f64, arms.open[i] as f64))
        .collect();
    let predicted: Vec<_> = (0..n)
        .map(|i| {
            report.residuals.values[i]?;
            ratio(arms.expected_sample[i], arms.expected_open[i])
        })
        .collect();
    let differences = residuals((0..n).map(|i| {
        report.residuals.values[i]?;
        Some(observed[i]? - predicted[i]?)
    }));
    Some(CountRatios {
        observed,
        predicted,
        differences,
    })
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

pub(crate) fn weight_warning(path: FitPath, unweighted: bool) -> Option<String> {
    (path == FitPath::Transmission).then(|| {
        if unweighted {
            "Unweighted transmission. Unit weights cannot be checked. Errors use the residual variance."
        } else {
            "Supplied transmission weights cannot be checked against the original counts."
        }.into()
    })
}

pub(crate) fn empty_map(input: &crate::run::Inputs<'_>, coords: &[(usize, usize)]) -> MapReport {
    let (_, h, w) = input.dataset.shape();
    let shape = (h, w);
    let mut status = Array2::from_elem(shape, pixel_status::MASKED);
    for &p in coords {
        status[p] = UNVISITED;
    }
    let unweighted = matches!(
        input.dataset.measurement,
        Measurement::Transmission {
            uncertainty: Uncertainty::Unweighted,
            ..
        }
    );
    MapReport {
        pixel_checks: BTreeMap::new(),
        default_bound_parameters: vec![],
        weight_warning: weight_warning(input.settings.path, unweighted),
        region_warning: None,
        complete: false,
        threads_used: Some(0),
        provenance: input.provenance.clone(),
        held_bound_parameters: vec![],
        held_default_bound_parameters: vec![],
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
        status_counts: BTreeMap::new(),
        domain_excluded: vec![],
        unweighted,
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
    let code = match result {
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
            if let Some(checks) = f.pixel_checks {
                out.pixel_checks
                    .insert(p.0 * out.status.ncols() + p.1, checks);
            }
            for name in f.default_bound_parameters {
                if let Err(i) = out.default_bound_parameters.binary_search(&name) {
                    out.default_bound_parameters.insert(i, name);
                }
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
                stop if stopped_early(stop) => ROUNDOFF_CODE,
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
            FITTED
        }
        Err(AnalysisError::Input(_)) => pixel_status::INPUT,
        Err(AnalysisError::Geometry(_)) => pixel_status::GEOMETRY,
        Err(AnalysisError::Model { .. }) => pixel_status::MODEL,
        Err(AnalysisError::Io(_)) => pixel_status::IO,
        Err(AnalysisError::Convergence { .. }) => pixel_status::CONVERGENCE,
        Err(AnalysisError::Cancelled) => pixel_status::CANCELLED,
    };
    out.status[p] = code;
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
        weight_warning: weight_warning(
            provenance.settings.path,
            errors_scaled_by_residual_variance,
        ),
        region_warning,
        errors_conditional: !s.bound_parameters.is_empty(),
        default_bound_parameters: s
            .bound_parameters
            .iter()
            .filter(|name| policy_limit(&provenance.settings, name))
            .cloned()
            .collect(),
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

fn converged(map: &MapReport, p: (usize, usize)) -> bool {
    map.status[p] == FITTED && map.termination[p] != ROUNDOFF_CODE
}

/// Select fitted pixels that did not stop at deviance round-off.
pub fn converged_mask(map: &MapReport) -> Array2<bool> {
    Array2::from_shape_fn(map.status.dim(), |p| converged(map, p))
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

/// Count pixel outcomes and overlapping conditions among fitted pixels.
///
/// Returns an error for mismatched detector planes or unknown status codes.
pub fn pixel_counts(map: &MapReport) -> Result<PixelCounts, String> {
    if !map.planes_match() {
        return Err("Inconsistent detector dimensions.".into());
    }
    let mut counts = PixelCounts::default();
    for (p, &code) in map.status.indexed_iter() {
        pixel_status::decode(code).map_err(|e| e.to_string())?;
        match code {
            FITTED if map.termination[p] == ROUNDOFF_CODE => counts.roundoff += 1,
            FITTED => counts.converged += 1,
            pixel_status::MASKED => counts.masked += 1,
            pixel_status::UNVISITED | pixel_status::CANCELLED => counts.unfinished += 1,
            _ => counts.failed += 1,
        }
        if code != FITTED {
            continue;
        }
        counts.on_bound += usize::from(map.estimates.values().any(|e| matches!(e.bound[p], 1 | 2)));
        counts.not_estimable += usize::from(map.estimates.values().any(|e| e.determined[p] == 0));
    }
    Ok(counts)
}

pub fn counts_statistic_maps(report: &MapReport) -> (Array2<f64>, Array2<f64>) {
    (
        Array2::from_shape_fn(report.status.dim(), |p| {
            report
                .pixel_statistic(p)
                .half_deviance()
                .unwrap_or(f64::NAN)
        }),
        Array2::from_shape_fn(report.status.dim(), |p| {
            if report.status[p] == FITTED {
                report.degrees_of_freedom[p] as f64
            } else {
                f64::NAN
            }
        }),
    )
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

/// Conditional mean and standard deviation of the counts deviance.
pub struct DevianceReference {
    pub mean: f64,
    pub spread: f64,
}

/// Conditional deviance moments at the fitted probabilities, without a parameter-count correction.
pub fn deviance_reference(report: &FitReport) -> Result<DevianceReference, &'static str> {
    let missing = "counts spectra unavailable";
    let counts = report.counts.as_ref().ok_or(missing)?;
    let settings = &report.provenance.settings;
    for (arm, name) in ["open background", "sample background"].iter().enumerate() {
        if let Some(shape) = &settings.background_shapes[arm]
            && shape.iter().any(|&v| v != 0.)
            && report
                .estimates
                .iter()
                .find(|e| e.name == *name)
                .map(|e| e.value)
                .or(match settings.background_scales[arm] {
                    FitParameter::Fixed(x) => Some(x),
                    _ => None,
                })
                != Some(0.)
        {
            return Err("additive detector background");
        }
    }
    let len = counts.sample.len();
    if len == 0
        || [
            counts.open.len(),
            counts.expected_sample.len(),
            counts.expected_open.len(),
            report.residuals.values.len(),
        ]
        .iter()
        .any(|&n| n != len)
    {
        return Err(missing);
    }
    let (mut mean, mut variance) = (0., 0.);
    for i in 0..len {
        if report.residuals.values[i].is_none() {
            continue;
        }
        let n = counts.sample[i]
            .checked_add(counts.open[i])
            .ok_or("count total too large")?;
        if n == 0 {
            continue;
        }
        let (s, o) = (counts.expected_sample[i], counts.expected_open[i]);
        let sum = s + o;
        if !sum.is_finite() || s < 0. || o < 0. || (sum - n as f64).abs() > 8. * f64::EPSILON * sum
        {
            return Err("fitted means incompatible with bin totals");
        }
        let (m, v) =
            nereids_counts::binomial_deviance(n, s.min(o) / sum).ok_or("count total too large")?;
        mean += m;
        variance += v;
    }
    Ok(DevianceReference {
        mean,
        spread: variance.sqrt(),
    })
}

pub(super) fn name_effects<'a>(
    effects: &mut Option<Vec<BoundEffect>>,
    parameters: impl Iterator<Item = &'a str> + Clone,
    estimates: &[Estimate],
) {
    for effect in effects.iter_mut().flatten() {
        if let Some((_, estimate)) = parameters
            .clone()
            .zip(estimates)
            .find(|(name, _)| *name == effect.term)
        {
            effect.term.clone_from(&estimate.name);
        }
    }
}
