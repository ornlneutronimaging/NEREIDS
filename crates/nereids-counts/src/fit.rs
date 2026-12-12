use crate::model::{CountsModel, Prepared};
use crate::poisson::{PoissonError, PoissonFit, PoissonModel, fit_poisson};
use crate::{Beam, Calibration, CountsConfig, CountsData, CountsError, CountsFit};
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

pub(crate) fn counts_parameter_names(
    config: &CountsConfig,
    data: &CountsData,
    beam_count: usize,
) -> Vec<String> {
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
    match config.beam {
        Beam::Free => names.extend((0..beam_count).map(|i| format!("beam coefficient {}", i + 1))),
        Beam::FixedShape(_) => names.push("beam gain".into()),
    }
    names.extend(
        [
            "normalization coefficient 1",
            "normalization coefficient 2",
            "normalization coefficient 3",
        ]
        .map(String::from),
    );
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
    solve(
        data,
        calibration,
        config,
        &mut Vec::new(),
        &data.observed(),
        true,
        control,
    )
}

pub(crate) fn grid_shift(
    model: &impl PoissonModel,
    fine: &impl PoissonModel,
    observed: &[Option<u64>],
    fit: &PoissonFit,
) -> Result<Option<f64>, CountsError> {
    if fit.active_bounds.iter().all(Option::is_some) {
        return Ok(None);
    }
    let p = &fit.parameters;
    let coarse = model.expected(p)?;
    let finer = fine.expected(p)?;
    if finer == coarse {
        return Ok(Some(0.));
    }
    let jac = model.jacobian(p)?;
    let mut score = vec![0.; p.len()];
    for (i, row) in jac.iter().enumerate() {
        if observed[i].is_none() || finer[i] == coarse[i] {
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
    let mut largest: f64 = 0.;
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
    keep_spectra: bool,
    control: &FitControl,
) -> Result<CountsFit, CountsError> {
    if let Some(m) = &config.moderator
        && m.shape.iter().any(|p| p.free())
    {
        return crate::calibrate::fit_moderator(
            data,
            calibration.energy_scale,
            config,
            m,
            keep_spectra,
            control,
        );
    }
    let resolved = initial_moderator(config, calibration)?;
    let calibration = resolved.as_ref().unwrap_or(calibration);
    if levels.is_empty() {
        levels.push(Arc::new(Prepared::new(data, calibration, config, 0)?));
    }
    let first = CountsModel::for_region(data, config, levels[0].clone())?;
    let mut start = first.fit_start();
    let bounds: Vec<_> = first
        .parameters
        .iter()
        .map(|p| (p.lower, p.upper))
        .collect();
    let mut level = 0;
    let mut offset = 0;
    let (model, fit, max_grid_shift) = loop {
        let model = CountsModel::for_region(data, config, levels[level].clone())?;
        let fit = fit_poisson(&model, observed, &start, &bounds, control, offset).map_err(|e| {
            let mut error = named_error(e, data, level, || {
                counts_parameter_names(config, data, model.norm_start - model.beam_start)
            });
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
        let shift = grid_shift(&model, &fine, observed, &fit)?;
        let Some(shift) = shift else {
            break (model, fit, None);
        };
        if shift <= 0.1 {
            break (model, fit, Some(shift));
        }
        if level == 3 {
            return Err(CountsError::GridNotConverged {
                max_grid_shift: shift,
            });
        }
        level += 1;
        start = fit.parameters;
    };
    summarize(
        &model,
        data,
        config,
        fit,
        level,
        max_grid_shift,
        keep_spectra,
    )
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
    let coefficients = match &config.beam {
        Beam::Free => p[model.beam_start..model.norm_start].to_vec(),
        Beam::FixedShape(shape) => shape
            .coefficients
            .iter()
            .map(|s| s + p[model.beam_start])
            .collect(),
    };
    let mut scales = p[model.norm_start + 3..].iter().copied();
    let fitted_background =
        std::array::from_fn(|i| data.background[i].as_ref().and_then(|_| scales.next()));
    let (expected_open, expected_sample) = if keep_spectra {
        model.predict(p)?
    } else {
        Default::default()
    };
    Ok(CountsFit {
        fitted_calibration: None,
        max_pre_origin_fraction: model.max_pre_origin_fraction(),
        parameter_names: counts_parameter_names(config, data, coefficients.len()),
        beam_gain: matches!(config.beam, Beam::FixedShape(_)).then(|| p[model.beam_start]),
        beam_shape_held: matches!(config.beam, Beam::FixedShape(_)),
        refinement_level: level,
        max_grid_shift,
        expected_open,
        expected_sample,
        densities: p[..ng].to_vec(),
        density_errors: errors[..ng].to_vec(),
        temperature_k: p[ng],
        temperature_error: errors[ng],
        beam_shape: crate::BeamShape {
            knots_us: model.prepared.knots_us.clone(),
            coefficients,
        },
        normalization: std::array::from_fn(|i| p[model.norm_start + i]),
        reference_energy_ev: model.reference_energy,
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
) -> Result<(Vec<f64>, Vec<f64>), CountsError> {
    data.validate()?;
    if level > 3 {
        return Err(CountsError::InvalidInput("invalid fitted grid level"));
    }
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
    model.predict(parameters)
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

/// Reports completed and total fits including pooling, with a true return requesting cancellation while work remains.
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
    let shared = config.shared_beam_shape && matches!(config.beam, Beam::Free);
    let total = cube.regions.len() + usize::from(shared);
    let mut regional = config.clone();
    let mut pool_error = None;
    if shared {
        if progress(0, total) {
            return Ok(CountsMap {
                fits: vec![],
                complete: false,
            });
        }
        match pooled_shape(cube, calibration, config) {
            Ok(coefficients) => regional.beam = Beam::FixedShape(coefficients),
            Err(e) => pool_error = Some(e),
        }
    }
    let mut fits = Vec::with_capacity(cube.regions.len());
    visit_counts_pixels(
        cube.regions.len(),
        calibration,
        &regional,
        &FitControl::new(config.max_iterations),
        &|i, _| progress(i + usize::from(shared), total),
        |i| match &pool_error {
            Some(e)
                if !cube.regions[i]
                    .excluded
                    .as_ref()
                    .is_some_and(|m| m.iter().all(|&v| v)) =>
            {
                Err(e.clone())
            }
            _ => Ok(&cube.regions[i]),
        },
        |_, fit| fits.push(fit.and_then(|(_, fit)| fit)),
    )?;
    let complete = fits.len() == cube.regions.len();
    if complete {
        progress(total, total);
    }
    Ok(CountsMap { complete, fits })
}

/// Fit spectra on common bin edges with any shared beam shape already determined.
pub fn visit_counts_pixels<'a, D: std::borrow::Borrow<CountsData> + Send, E: Send>(
    count: usize,
    calibration: &Calibration,
    config: &'a CountsConfig,
    control: &FitControl,
    progress: &Progress<'_>,
    read: impl Fn(usize) -> Result<D, E> + Sync,
    mut store: impl FnMut(usize, Result<(D, Result<CountsFit, CountsError>), E>),
) -> Result<(), CountsError> {
    if config
        .moderator
        .as_ref()
        .is_some_and(|m| m.shape.iter().any(|p| p.free()))
    {
        return Err(CountsError::FreeModeratorMap);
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
                    &region.observed(),
                    config.keep_map_spectra,
                    local,
                )
            });
            Ok((pixel, result))
        },
        |i, result| {
            store(i, result);
            true
        },
    );
    Ok(())
}

fn pooled_shape(
    cube: &CountsCube,
    calibration: &Calibration,
    config: &CountsConfig,
) -> Result<crate::BeamShape, CountsError> {
    let mut regions = cube
        .regions
        .iter()
        .filter(|r| r.excluded.as_ref().is_none_or(|m| m.iter().any(|&v| !v)));
    let first = regions.next().ok_or(CountsError::NoCounts)?;
    let mut total = first.clone();
    for region in regions {
        if region.excluded != total.excluded {
            total.excluded = Some(
                (0..total.open.len())
                    .map(|i| !total.included(i) || !region.included(i))
                    .collect(),
            );
        }
        for (i, (sum, add)) in total.open.iter_mut().zip(&region.open).enumerate() {
            if total.excluded.as_ref().is_some_and(|mask| mask[i]) {
                continue;
            }
            *sum = sum
                .checked_add(*add)
                .ok_or(CountsError::InvalidInput("pooled count overflow"))?;
        }
        match (&mut total.background[0], &region.background[0]) {
            (Some(sum), Some(add)) => {
                for (v, a) in Arc::make_mut(sum).iter_mut().zip(add.iter()) {
                    *v += *a;
                }
            }
            (None, None) => {}
            _ => {
                return Err(CountsError::InvalidInput(
                    "pooled open background shapes differ",
                ));
            }
        }
    }
    fit_open_beam_shape(total, calibration, config)
}

/// Estimate log-beam coefficients from an aggregate open spectrum and its detector background.
pub fn fit_open_beam_shape(
    total: CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
) -> Result<crate::BeamShape, CountsError> {
    fit_open_beam_shape_with_control(
        total,
        calibration,
        config,
        &FitControl::new(config.max_iterations),
    )
    .map(|fit| fit.beam_shape)
}

pub fn fit_open_beam_shape_with_control(
    mut total: CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    control: &FitControl,
) -> Result<CountsFit, CountsError> {
    total.sample.resize(total.open.len(), 0);
    total.background[1] = None;
    total.exposure_ratio = 1.;
    total.validate()?;
    let open_config = CountsConfig {
        moderator: config.moderator.clone().map(|mut m| {
            m.shape = m.shape.map(|p| crate::Parameter::fixed(p.initial));
            m
        }),
        pre_origin_limit: config.pre_origin_limit,
        interior_knots: config.interior_knots,
        nodes_per_bin: config.nodes_per_bin,
        max_iterations: config.max_iterations,
        background_scales: config.background_scales,
        ..Default::default()
    };
    let mut observed = total.observed();
    observed[total.open.len()..].fill(None);
    solve(
        &total,
        calibration,
        &open_config,
        &mut Vec::new(),
        &observed,
        false,
        control,
    )
}
