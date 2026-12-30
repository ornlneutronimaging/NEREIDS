use crate::model::{CountsModel, Prepared};
use crate::poisson::{PoissonError, PoissonFit, PoissonModel, fit_poisson};
use crate::sensitivity::{self, Output};
use crate::{Calibration, CountsConfig, CountsData, CountsError, CountsFit};
use nereids_core::solver::{FitControl, TEMPERATURE_GAIN, temperature_restart};
use nereids_physics::resolution::ResolutionError::Cancelled;
use std::sync::Arc;

impl From<PoissonError> for CountsError {
    fn from(e: PoissonError) -> Self {
        let no_progress = matches!(e, PoissonError::NoProgress(_));
        match e {
            PoissonError::Model(e) => e,
            PoissonError::NoCounts => Self::NoCounts,
            PoissonError::InvalidDimensions | PoissonError::InvalidParameter(_) => {
                Self::InvalidInput("invalid solver dimensions or bounds")
            }
            PoissonError::Overflow { .. }
            | PoissonError::InvalidExpected(_)
            | PoissonError::NonFiniteJacobian { .. }
            | PoissonError::NumericalRange => Self::NumericalRange,
            PoissonError::InsufficientBins { included, free } => Self::UnidentifiableParameters(
                format!("{free} free parameters from {included} included bins"),
            ),
            PoissonError::SingularInformation => {
                Self::Unidentifiable("linearly dependent parameters")
            }
            PoissonError::NoProgress(f) | PoissonError::IterationLimit(f) => {
                let state = crate::CountsStop {
                    omission: None,
                    last_invalid: f.last_invalid,
                    response_error: f.response_error,
                    refinement_level: 0,
                    cancelled: f.cancelled,
                    insensitive: f.insensitive,
                    moving: f.moving,
                    active_bounds: f.active_bounds,
                    parameter_names: vec![],
                    parameters: f.parameters,
                    deviance: 2. * f.half_deviance,
                    iterations: f.iterations,
                };
                if no_progress {
                    Self::NoProgress(state)
                } else {
                    Self::IterationLimit(state)
                }
            }
        }
    }
}

pub(crate) fn named_error(
    e: PoissonError,
    data: &CountsData,
    level: usize,
    names: impl FnOnce() -> Vec<String>,
) -> CountsError {
    if let PoissonError::Overflow {
        bin,
        parameter,
        quantity,
        value,
    } = e
    {
        return data.invalid_bin(bin, format!("{quantity} for {}", names()[parameter]), value);
    }
    let mut err = CountsError::from(e);
    if let CountsError::IterationLimit(state) | CountsError::NoProgress(state) = &mut err {
        state.refinement_level = level;
        state.parameter_names = names();
    }
    err
}

pub(crate) fn counts_parameter_names(config: &CountsConfig, data: &CountsData) -> Vec<String> {
    let mut names: Vec<_> = config
        .groups
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let isotopes = g
                .members
                .iter()
                .map(|(r, _)| r.isotope.to_string())
                .collect::<Vec<_>>()
                .join(" + ");
            format!("density group {} ({isotopes})", i + 1)
        })
        .collect();
    names.push("temperature".into());
    names.extend(
        [
            "normalization coefficient 1",
            "normalization coefficient 2",
            "normalization coefficient 3",
        ]
        .map(String::from),
    );
    names.extend((1..=5).map(|i| format!("background coefficient {i}")));
    for (shape, name) in data.background.iter().zip([
        "background coefficient 1 (open arm)",
        "background coefficient 2 (sample arm)",
    ]) {
        if shape.is_some() {
            names.push(name.into());
        }
    }
    names
}

pub(crate) fn singular_parameters(names: &[String], indices: &[usize]) -> PoissonError {
    let involved = indices
        .iter()
        .map(|&i| names[i].as_str())
        .collect::<Vec<_>>()
        .join(", ");
    PoissonError::Model(CountsError::UnidentifiableParameters(format!(
        "{involved}. Fix a listed parameter or include bins with independent sensitivity"
    )))
}

pub(crate) fn check_observations(
    free: impl Iterator<Item = bool> + Clone,
    bins: usize,
    names: impl FnOnce() -> Vec<String>,
) -> Result<(), CountsError> {
    if free.clone().filter(|&is_free| is_free).count() > bins {
        let involved = names()
            .into_iter()
            .zip(free)
            .filter_map(|(name, is_free)| is_free.then_some(name))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(CountsError::UnidentifiableParameters(format!(
            "{involved} from {bins} included observations. Fix parameters or include more bins"
        )));
    }
    Ok(())
}

pub fn fit_counts(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
) -> Result<CountsFit, CountsError> {
    fit_counts_with_control(
        data,
        calibration,
        config,
        &FitControl::new(config.max_iterations),
    )
}

pub fn fit_counts_with_control(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    control: &FitControl,
) -> Result<CountsFit, CountsError> {
    data.validate()?;
    let config = config.with_rates(data)?;
    solve(
        data,
        calibration,
        &config,
        &mut Vec::new(),
        Output::Spectrum,
        control,
    )
}

type CheckedFit<M> = (PoissonFit, M, Option<f64>, f64);

pub(crate) fn retry_storage<M: Clone>(
    mut first: CheckedFit<M>,
    storage: Option<(usize, f64, crate::Parameter)>,
    solve: impl FnOnce(M, Vec<f64>, usize) -> Result<CheckedFit<M>, CountsError>,
) -> Result<CheckedFit<M>, CountsError> {
    let Some((rate, initial, fraction)) = storage else {
        return Ok(first);
    };
    let i = rate + 1;
    let fit = &mut first.0;
    if !fraction.free() || fit.active_bounds[i].is_none() || fit.half_deviance == 0. {
        return Ok(first);
    }
    // A large storage rate can hide the effect of moving the fraction off its bound.
    let mut start = fit.parameters.clone();
    start[rate] = initial;
    start[i] = fraction.lower.max(0.).midpoint(fraction.upper.min(1.));
    match solve(first.1.clone(), start, fit.iterations) {
        Ok(other) if other.0.half_deviance < fit.half_deviance => return Ok(other),
        Ok(other) => fit.iterations = other.0.iterations,
        Err(e @ CountsError::Resolution(Cancelled)) => return Err(e),
        Err(CountsError::IterationLimit(s)) if s.cancelled => {
            return Err(CountsError::IterationLimit(s));
        }
        Err(CountsError::IterationLimit(s) | CountsError::NoProgress(s)) => {
            fit.iterations = s.iterations
        }
        Err(_) => {}
    }
    Ok(first)
}

pub(crate) fn grid_shift(
    model: &impl PoissonModel,
    fine: &impl PoissonModel,
    observed: &[Option<u64>],
    fit: &PoissonFit,
    exposure: f64,
) -> Result<Option<f64>, CountsError> {
    let pinned = fit.active_bounds.iter().all(Option::is_some);
    let p = &fit.parameters;
    let coarse = model.expected(p)?;
    let finer = fine.expected(p)?;
    if finer == coarse {
        return Ok((!pinned).then_some(0.));
    }
    let mut largest = 0_f64;
    let bins = observed.len() / 2;
    for (i, obs) in observed.iter().enumerate() {
        if obs.is_none() || coarse[i] == finer[i] {
            continue;
        }
        if coarse[i] < 0. || finer[i] < 0. {
            return Err(CountsError::NumericalRange);
        }
        // Twice the square-root difference stays finite at zero expected counts.
        let noise = 0.5 * (coarse[i].sqrt() + finer[i].sqrt());
        let beam = coarse[i % bins.max(1)];
        let floor = 1e-4 * beam * if i >= bins { exposure } else { 1. };
        let change = (finer[i] - coarse[i]).abs() / noise.max(floor);
        if !change.is_finite() {
            return Err(CountsError::NumericalRange);
        }
        largest = largest.max(change);
    }
    if pinned {
        return Ok((largest > 0.1).then_some(largest));
    }
    let jac = model.jacobian(p)?;
    let mut score = vec![0.; p.len()];
    for (i, row) in jac.iter().enumerate() {
        if observed[i].is_none() || finer[i] == coarse[i] {
            continue;
        }
        // At zero mean the spectrum test covers the change without dividing by the empty bin.
        if coarse[i] == 0. && observed[i] == Some(0) && finer[i] > 0. {
            continue;
        }
        if coarse[i] <= 0. {
            return Err(CountsError::NumericalRange);
        }
        let residual = (finer[i] - coarse[i]) / coarse[i];
        for (s, j) in score.iter_mut().zip(row) {
            *s += residual * j;
        }
    }
    for (i, row) in fit.covariance.iter().enumerate() {
        let Some(v) = row[i] else { continue };
        let shift = row
            .iter()
            .zip(&score)
            .filter_map(|(a, b)| a.map(|c| c * b))
            .sum::<f64>()
            .abs()
            / v.sqrt();
        if !shift.is_finite() {
            return Err(CountsError::NumericalRange);
        }
        largest = largest.max(shift);
    }
    Ok(Some(largest))
}

pub(crate) fn initial_moderator(
    config: &CountsConfig,
    calibration: &Calibration,
) -> Result<Option<Calibration>, CountsError> {
    let Some(m) = &config.moderator else {
        return Ok(None);
    };
    for p in &m.shape {
        p.validate()?;
    }
    let scale = calibration.energy_scale;
    let resolution = m.resolution(&m.shape.map(|p| p.initial), scale.flight_path_m)?;
    Ok(Some(Calibration::new(scale, resolution)))
}

fn solve<'a>(
    data: &CountsData,
    calibration: &Calibration,
    config: &'a CountsConfig,
    levels: &mut Vec<Arc<Prepared<'a>>>,
    keep: Output,
    control: &FitControl,
) -> Result<CountsFit, CountsError> {
    let positive = |counts: &[u64]| {
        counts
            .iter()
            .enumerate()
            .any(|(i, &n)| n > 0 && data.included(i))
    };
    // One empty arm can put the profile likelihood supremum at infinite optical depth.
    if config
        .groups
        .iter()
        .any(|g| g.density.lower == f64::NEG_INFINITY)
        && !positive(&data.open)
        && positive(&data.sample)
    {
        return Err(CountsError::EmptyDensityArm("open-beam"));
    }
    if config
        .groups
        .iter()
        .any(|g| g.density.upper == f64::INFINITY)
        && config.background[..4].iter().all(|p| p.lower >= 0.)
        && !positive(&data.sample)
        && positive(&data.open)
    {
        return Err(CountsError::EmptyDensityArm("sample"));
    }
    let fit = solve_once(data, calibration, config, levels, keep, control, None)?;
    let t = config.temperature;
    let Some(start) =
        temperature_restart(fit.temperature_k, fit.temperature_error, (t.lower, t.upper))
    else {
        return Ok(fit);
    };
    if fit.iterations >= control.max_iterations {
        return Ok(fit);
    }
    // Fitting the moderator can move integration nodes enough to mimic small gains.
    const MODERATOR_GAIN: f64 = 1.;
    let threshold = if fit.fitted_calibration.is_some() {
        MODERATOR_GAIN
    } else {
        TEMPERATURE_GAIN
    };
    let retry = Some((&fit, start));
    match solve_once(data, calibration, config, levels, keep, control, retry) {
        Ok(other)
            if other.termination == crate::CountsTermination::Stationary
                && other.refinement_level == fit.refinement_level
                && 2. * (fit.half_deviance - other.half_deviance) > threshold =>
        {
            Ok(other)
        }
        Err(e @ CountsError::Resolution(Cancelled)) => Err(e),
        Err(CountsError::IterationLimit(s)) if s.cancelled => Err(CountsError::IterationLimit(s)),
        _ => Ok(fit),
    }
}

impl CountsFit {
    pub(crate) fn seed_temperature(&self, start: &mut [f64], temperature: f64) {
        let n = self.densities.len();
        start[..n].copy_from_slice(&self.densities);
        start[n] = temperature;
    }
}

fn solve_once<'a>(
    data: &CountsData,
    calibration: &Calibration,
    config: &'a CountsConfig,
    levels: &mut Vec<Arc<Prepared<'a>>>,
    output: Output,
    control: &FitControl,
    retry: Option<(&CountsFit, f64)>,
) -> Result<CountsFit, CountsError> {
    if let Some(m) = &config.moderator
        && m.shape.iter().any(|p| p.free())
    {
        let scale = calibration.energy_scale;
        let reference = crate::Reference {
            composition: config.groups.clone(),
            temperature_k: config.temperature.initial,
            t0_us: crate::Parameter::fixed(scale.t0_us),
            flight_path_m: crate::Parameter::fixed(scale.flight_path_m),
            kernel: crate::CalibrationKernel::Moderator(m.clone()),
        };
        let keep = Some(output);
        let (_, _, result) =
            crate::calibrate::fit_reference(data, &reference, config, keep, control, retry)?;
        return Ok(result.unwrap());
    }
    let resolved = initial_moderator(config, calibration)?;
    let calibration = resolved.as_ref().unwrap_or(calibration);
    let stop = control.stop;
    let prepare = |level, plans: Option<&[_]>| {
        Prepared::with_stencil(data, calibration, config, level, plans, None, None, stop)
            .map(Arc::new)
    };
    if levels.is_empty() {
        levels.push(prepare(0, None)?);
    }
    let first = CountsModel::for_region(data, config, levels[0].clone(), stop)?;
    crate::profile::check(data, &first.parameters, config)?;
    let mut start = first.fit_start();
    let bounds: Vec<_> = first
        .parameters
        .iter()
        .map(|p| (p.lower, p.upper))
        .collect();
    let mut offset = 0;
    let mut level = 0;
    if let Some((fit, temperature)) = retry {
        offset = fit.iterations;
        level = fit.refinement_level;
        fit.seed_temperature(&mut start, temperature);
    }
    let observed = &data.observed();
    let (model, fit, max_grid_shift) = loop {
        let model = CountsModel::for_region(data, config, levels[level].clone(), stop)?;
        let fit = fit_poisson(&model, observed, &start, &bounds, control, offset).map_err(|e| {
            let mut error = named_error(e, data, level, || counts_parameter_names(config, data));
            if matches!(
                calibration.resolution,
                nereids_physics::resolution::Resolution::IkedaCarpenter(_)
            ) && let CountsError::IterationLimit(state) | CountsError::NoProgress(state) =
                &mut error
            {
                state.omission =
                    Some((model.max_pre_origin_fraction(), config.pre_origin_limit, 0));
            }
            error
        })?;
        offset = fit.iterations;
        if levels.len() == level + 1 {
            levels.push(prepare(level + 1, Some(&levels[0].plans))?);
        }
        let fine = CountsModel::for_region(data, config, levels[level + 1].clone(), stop)?;
        let shift = grid_shift(&model, &fine, observed, &fit, data.exposure_ratio)?;
        let pinned = shift.is_none() && bounds.iter().any(|(lo, hi)| lo < hi);
        if !(level == 0 && pinned) && shift.is_none_or(|s| s <= 0.1) {
            break (model, fit, shift);
        }
        if retry.is_some() {
            return Err(CountsError::InvalidInput(
                "temperature retry requires a finer grid",
            ));
        }
        if level == 3 {
            let shift = shift.unwrap();
            return Err(CountsError::GridNotConverged {
                max_grid_shift: shift,
            });
        }
        level += 1;
        start = fit.parameters;
    };
    let sensitivity = matches!(output, Output::Spectrum)
        .then(|| sensitivity::estimate(data, &model, &fit, &model));
    let mut result = summarize(
        &model,
        data,
        config,
        fit,
        level,
        max_grid_shift,
        output.spectra(),
    )?;
    result.sensitivity = sensitivity;
    Ok(result)
}

pub(crate) fn reference_densities(
    fit: &PoissonFit,
    names: &[String],
    offset: usize,
    config: &CountsConfig,
) -> Vec<nereids_core::records::Estimate> {
    use crate::ActiveBound;
    use nereids_core::records::{Bound, Estimate};
    (offset..offset + config.groups.len())
        .filter_map(|i| {
            let bound = match fit.active_bounds[i] {
                Some(ActiveBound::Both) => return None,
                Some(ActiveBound::Lower) => Bound::Lower,
                Some(ActiveBound::Upper) => Bound::Upper,
                None => Bound::Free,
            };
            Some(Estimate {
                name: names[i].clone(),
                value: fit.parameters[i],
                standard_error: fit.covariance[i][i].map(f64::sqrt),
                bound,
            })
        })
        .collect()
}

pub(crate) fn summarize(
    model: &CountsModel<'_>,
    data: &CountsData,
    config: &CountsConfig,
    fit: PoissonFit,
    level: usize,
    max_grid_shift: Option<f64>,
    keep_spectra: bool,
) -> Result<CountsFit, CountsError> {
    let p = &fit.parameters;
    let ng = config.groups.len();
    let errors: Vec<_> = fit
        .covariance
        .iter()
        .enumerate()
        .map(|(i, row)| row[i].map(f64::sqrt))
        .collect();
    let mut scales = p[model.detector_start()..].iter().copied();
    let fitted_background =
        std::array::from_fn(|i| data.background[i].as_ref().and_then(|_| scales.next()));
    let spectra = if keep_spectra {
        model.spectra(p)?
    } else {
        Default::default()
    };
    Ok(CountsFit {
        opaque_floor: model.opaque_floor(p),
        sensitivity: None,
        remaining_se: fit.remaining_se,
        termination: fit.termination.expect("successful Poisson fit"),
        fitted_calibration: None,
        max_pre_origin_fraction: model.max_pre_origin_fraction(),
        minimum_energy_ev: model.minimum_energy_ev(),
        parameter_names: counts_parameter_names(config, data),
        uniform_fallback_bins: model.prepared.fallback,
        residuals: spectra.residuals,
        transmission: spectra.transmission,
        refinement_level: level,
        max_grid_shift,
        expected_open: spectra.open,
        expected_sample: spectra.sample,
        densities: p[..ng].to_vec(),
        density_errors: errors[..ng].to_vec(),
        temperature_k: p[ng],
        temperature_error: errors[ng],
        normalization: std::array::from_fn(|i| p[model.norm_start + i]),
        reference_energy_ev: model.reference_energy,
        background: *model.background(p),
        fitted_background,
        covariance: fit.covariance,
        half_deviance: fit.half_deviance,
        degrees_of_freedom: fit.degrees_of_freedom,
        active_bounds: fit.active_bounds,
        iterations: fit.iterations,
    })
}

pub fn replay_counts_at_level(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    level: usize,
    parameters: &[f64],
    stop: &dyn Fn() -> bool,
) -> Result<crate::CountPrediction, CountsError> {
    data.validate()?;
    if level > 3 {
        return Err(CountsError::InvalidInput("invalid fitted grid level"));
    }
    let weighted = config.with_rates(data)?;
    let config = &weighted;
    let prepare = |level, plans| {
        Prepared::with_stencil(data, calibration, config, level, plans, None, None, stop)
    };
    let coarse = prepare(0, None)?;
    let prepared = if level == 0 {
        coarse
    } else {
        prepare(level, Some(&coarse.plans))?
    };
    let model = CountsModel::for_region(data, config, Arc::new(prepared), stop)?;
    if parameters.len() != model.parameters.len() {
        return Err(CountsError::InvalidInput("invalid fitted parameter count"));
    }
    model.spectra(parameters)
}

#[derive(Clone, Debug)]
pub struct CountsCube {
    pub regions: Vec<CountsData>,
}

#[derive(Clone, Debug)]
pub struct CountsMap {
    pub complete: bool,
    pub fits: Vec<Result<CountsFit, CountsError>>,
}

/// Reports completed and total fits with a true return requesting cancellation while work remains.
pub type Progress<'a> = dyn Fn(usize, usize) -> bool + 'a;

pub fn map_counts(
    cube: &CountsCube,
    calibration: &Calibration,
    config: &CountsConfig,
    progress: &Progress<'_>,
) -> Result<CountsMap, CountsError> {
    if config
        .moderator
        .as_ref()
        .is_some_and(|m| m.shape.iter().any(|p| p.free()))
    {
        return Err(CountsError::FreeModeratorMap);
    }
    let first = cube
        .regions
        .first()
        .ok_or(CountsError::InvalidInput("empty counts cube"))?;
    for region in &cube.regions {
        region.validate()?;
        if region.bin_edges_us != first.bin_edges_us {
            return Err(CountsError::InvalidInput("region detector edges differ"));
        }
    }
    let total = cube.regions.len();
    let mut regional = config.clone();
    if !regional.uniform_flux && regional.incident_flux.is_none() {
        let mut sum = vec![0.; first.open.len()];
        let mut contributors = vec![0_usize; first.open.len()];
        for region in &cube.regions {
            for (i, &v) in region
                .open
                .iter()
                .enumerate()
                .filter(|(i, _)| region.included(*i))
            {
                sum[i] += v as f64;
                contributors[i] += 1;
            }
        }
        // Each open spectrum covers the same exposure, even when sample exposures differ.
        for (value, &count) in sum.iter_mut().zip(&contributors) {
            if count > 0 {
                *value /= count as f64;
            }
        }
        regional.incident_flux = Some(crate::profile::rates(&first.bin_edges_us, &sum, |i| {
            contributors[i] > 0
        }));
    }
    let mut fits = Vec::with_capacity(cube.regions.len());
    visit_counts_pixels(
        cube.regions.len(),
        calibration,
        &regional,
        &FitControl::new(config.max_iterations),
        progress,
        |i| Ok(&cube.regions[i]),
        |_, fit| fits.push(fit.and_then(|(_, fit)| fit)),
    )?;
    let complete = fits.len() == cube.regions.len();
    if complete {
        progress(total, total);
    }
    Ok(CountsMap { complete, fits })
}

/// Fit spectra on common bin edges with precomputed incident rates.
pub fn visit_counts_pixels<
    'a,
    D: std::borrow::Borrow<CountsData> + Send,
    E: Send + From<nereids_core::solver::PixelWorkerStopped>,
>(
    count: usize,
    calibration: &Calibration,
    config: &'a CountsConfig,
    control: &FitControl,
    progress: &Progress<'_>,
    read: impl Fn(usize) -> Result<D, E> + Sync,
    store: impl FnMut(usize, Result<(D, Result<CountsFit, CountsError>), E>),
) -> Result<(), CountsError> {
    if config
        .moderator
        .as_ref()
        .is_some_and(|m| m.shape.iter().any(|p| p.free()))
    {
        return Err(CountsError::FreeModeratorMap);
    }
    if !config.uniform_flux && config.incident_flux.is_none() {
        return Err(CountsError::InvalidInput(
            "supply pooled incident rates for the pixel visitor",
        ));
    }
    #[derive(Default)]
    struct Cache<'a> {
        mask: Option<Arc<[bool]>>,
        edges: Arc<[f64]>,
        levels: Vec<Arc<Prepared<'a>>>,
    }
    control.visit_pixels(
        count,
        |i| progress(i, count),
        |i, cache: &mut Cache<'a>, local| {
            let pixel = read(i)?;
            let region = pixel.borrow();
            if region.excluded != cache.mask || region.bin_edges_us != cache.edges {
                cache.levels.clear();
                cache.mask.clone_from(&region.excluded);
                cache.edges.clone_from(&region.bin_edges_us);
            }
            let result = region.validate().and_then(|()| {
                if region
                    .excluded
                    .as_ref()
                    .is_some_and(|m| m.iter().all(|&v| v))
                {
                    return Err(CountsError::NoCounts);
                }
                solve(
                    region,
                    calibration,
                    config,
                    &mut cache.levels,
                    Output::Pixel(config.keep_map_spectra),
                    local,
                )
            });
            Ok((pixel, result))
        },
        store,
    );
    Ok(())
}
