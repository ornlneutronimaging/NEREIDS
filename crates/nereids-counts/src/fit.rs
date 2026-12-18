use crate::model::{CountsModel, Prepared};
use crate::poisson::{PoissonError, PoissonFit, PoissonModel, fit_poisson};
use crate::{Calibration, CountsConfig, CountsData, CountsError, CountsFit};
use nereids_core::records::{StartResult, TemperatureRetry};
use nereids_core::solver::FitControl;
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
    fit_spectrum(data, calibration, config, control, Output::Reported)
}

/// Fit a pooled spectrum for a thickness projection without reporting its solver warnings as pixel diagnostics.
pub fn fit_counts_for_projection(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    control: &FitControl,
) -> Result<CountsFit, CountsError> {
    fit_spectrum(data, calibration, config, control, Output::Projection)
}

#[derive(Clone, Copy)]
pub(crate) enum Output {
    Reported,
    Pixel(bool),
    Projection,
}

impl Output {
    pub(crate) fn spectra(self) -> bool {
        !matches!(self, Self::Pixel(false))
    }
}

fn fit_spectrum(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    control: &FitControl,
    output: Output,
) -> Result<CountsFit, CountsError> {
    data.validate()?;
    let config = config.with_rates(data)?;
    solve(
        data,
        calibration,
        &config,
        &mut Vec::new(),
        &data.observed(),
        output,
        None,
        control,
    )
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
    observed: &[Option<u64>],
    output: Output,
    pixel: Option<f64>,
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
    if let Some(m) = &config.moderator
        && m.shape.iter().any(|p| p.free())
    {
        return crate::calibrate::fit_moderator(
            data,
            calibration.energy_scale,
            config,
            m,
            output,
            control,
        );
    }
    let resolved = initial_moderator(config, calibration)?;
    let calibration = resolved.as_ref().unwrap_or(calibration);
    if levels.is_empty() {
        levels.push(Arc::new(Prepared::new(data, calibration, config, 0)?));
    }
    let first = CountsModel::for_region(data, config, levels[0].clone())?;
    crate::profile::check(data, &first.parameters, config)?;
    let mut start = first.fit_start();
    if let Some(t) = pixel {
        start[config.groups.len()] = t;
    }
    let bounds: Vec<_> = first
        .parameters
        .iter()
        .map(|p| (p.lower, p.upper))
        .collect();
    let mut level = 0;
    let mut offset = 0;
    let mut repeats = 0;
    let mut selected = None;
    let (model, fit, max_grid_shift) = loop {
        let grid = selected.take().unwrap_or_else(|| levels[level].clone());
        let model = CountsModel::for_region(data, config, grid)?;
        let fit = fit_poisson(
            &model,
            observed,
            &start,
            &bounds,
            control,
            offset,
            !matches!(output, Output::Projection),
        )
        .map_err(|e| {
            let mut error = named_error(e, data, level, || counts_parameter_names(config, data));
            if matches!(
                calibration.resolution,
                nereids_physics::resolution::Resolution::IkedaCarpenter(_)
            ) && let CountsError::IterationLimit(state) | CountsError::NoProgress(state) =
                &mut error
            {
                state.omission = match model.fitted_omission(&state.parameters) {
                    Ok(f) => Some((f, config.pre_origin_limit, repeats)),
                    Err(cause) => return cause,
                };
            }
            error
        })?;
        offset = fit.iterations;
        let fraction = model.fitted_omission(&fit.parameters)?;
        if fraction > config.pre_origin_limit {
            if repeats == 3 {
                let CountsError::NoProgress(mut state) =
                    named_error(PoissonError::NoProgress(fit), data, level, || {
                        counts_parameter_names(config, data)
                    })
                else {
                    unreachable!()
                };
                state.omission = Some((fraction, config.pre_origin_limit, repeats));
                return Err(CountsError::OmissionLimit {
                    state,
                    fraction,
                    limit: config.pre_origin_limit,
                });
            }

            repeats += 1;
            start = fit.parameters;
            // Pixel workers share the initial levels across fits.
            selected = Some(Arc::new(Prepared::at_grid_temperature(
                data,
                calibration,
                config,
                level,
                Some(&levels[0].plans),
                None,
                None,
                start[config.groups.len()],
            )?));
            continue;
        }
        repeats = 0;
        if levels.len() == level + 1 {
            levels.push(Arc::new(Prepared::with_plans(
                data,
                calibration,
                config,
                level + 1,
                Some(&levels[0].plans),
                None,
            )?));
        }
        let fine = CountsModel::for_region(data, config, levels[level + 1].clone())?;
        let shift = grid_shift(&model, &fine, observed, &fit, data.exposure_ratio)?;
        let pinned = shift.is_none() && bounds.iter().any(|(lo, hi)| lo < hi);
        if !(level == 0 && pinned) && shift.is_none_or(|s| s <= 0.1) {
            break (model, fit, shift);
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
    let effects = pixel
        .is_some()
        .then(|| fit.effects(&bounds, &counts_parameter_names(config, data)));
    let sensitivity = matches!(output, Output::Reported)
        .then(|| crate::region_error::region(data, config, &model, &fit));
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
    if let Some(effects) = effects {
        for effect in &effects {
            if effect.target == result.densities.len() {
                result.temperature_error = None;
            } else if let Some(error) = result.density_errors.get_mut(effect.target) {
                *error = None;
            }
        }
        result.bound_effects = Some(effects);
    }
    Ok(result)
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
    let fraction = model.fitted_omission(&fit.parameters)?;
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
        remaining_se: fit.remaining_se,
        shape: None,
        temperature_retry: None,
        bound_effects: None,
        sensitivity: None,
        termination: fit.termination.expect("successful Poisson fit"),
        fitted_calibration: None,
        max_pre_origin_fraction: fraction,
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
) -> Result<crate::CountPrediction, CountsError> {
    data.validate()?;
    if level > 3 {
        return Err(CountsError::InvalidInput("invalid fitted grid level"));
    }
    let weighted = config.with_rates(data)?;
    let config = &weighted;
    let coarse = Prepared::new(data, calibration, config, 0)?;
    let prepared = if level == 0 {
        coarse
    } else {
        Prepared::with_plans(data, calibration, config, level, Some(&coarse.plans), None)?
    };
    let model = CountsModel::for_region(data, config, Arc::new(prepared))?;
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
        regional.extend_flux_nearest = true;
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
    let t = config.temperature;
    control.visit_starts(
        count,
        t.free(),
        |i| progress(i, count),
        |i, cache: &mut Cache<'a>, local, checkpoint| {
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
                let observed = region.observed();
                let mut run = |temperature| {
                    solve(
                        region,
                        calibration,
                        config,
                        &mut cache.levels,
                        &observed,
                        Output::Pixel(config.keep_map_spectra),
                        Some(temperature),
                        local,
                    )
                };
                let first = run(t.initial);
                if t.free() && checkpoint() {
                    return first;
                }
                let mut fit = if t.free() {
                    let second =
                        TemperatureRetry::start(t.initial, (t.lower, t.upper)).map(|k| (k, run(k)));
                    let (first, second) = match (first, second) {
                        (Err(a), Some((_, Err(b)))) => {
                            return Err(CountsError::BothStarts(Box::new(a), Box::new(b)));
                        }
                        attempts => attempts,
                    };
                    let (mut fit, retry) = TemperatureRetry::choose(
                        first,
                        second,
                        t.initial,
                        Some(1.),
                        |f| StartResult {
                            level: f.refinement_level,
                            loss: 2. * f.half_deviance,
                            status: format!("{:?}", f.termination),
                        },
                        |f, level| {
                            let model = CountsModel::for_region(
                                region,
                                config,
                                cache.levels[level].clone(),
                            )
                            .ok()?;
                            let mut p = f.densities.clone();
                            p.push(f.temperature_k);
                            p.extend(f.normalization);
                            p.extend(f.background);
                            p.extend(f.fitted_background.into_iter().flatten());
                            let means = model.expected(&p).ok()?;
                            Some(2. * crate::poisson::half_deviance(&observed, &means).ok()?)
                        },
                    )?;
                    fit.temperature_retry = Some(retry);
                    fit
                } else {
                    first?
                };
                if let Ok(model) = CountsModel::for_region(
                    region,
                    config,
                    cache.levels[fit.refinement_level].clone(),
                ) {
                    fit.shape = Some(crate::poisson::check_shape(&model, &observed, &fit));
                }
                Ok(fit)
            });
            Ok((pixel, result))
        },
        store,
    );
    Ok(())
}
