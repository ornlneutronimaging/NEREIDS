use crate::model::{CountsModel, Prepared};
use crate::poisson::{PoissonError, PoissonFit, PoissonModel, fit_poisson};
use crate::{Beam, Calibration, CountsConfig, CountsData, CountsError, CountsFit};
use std::sync::Arc;

impl From<PoissonError> for CountsError {
    fn from(e: PoissonError) -> Self {
        match e {
            PoissonError::Model(e) => e,
            PoissonError::NoCounts => Self::NoCounts,
            PoissonError::NoDescent => Self::NoDescent,
            PoissonError::InvalidDimensions | PoissonError::InvalidParameter(_) => {
                Self::InvalidInput("invalid solver dimensions or bounds")
            }
            PoissonError::InvalidExpected(_)
            | PoissonError::NonFiniteJacobian { .. }
            | PoissonError::NumericalRange => Self::InvalidPrediction,
            PoissonError::InsufficientBins { .. } | PoissonError::SingularInformation => {
                Self::Unidentifiable("Poisson information")
            }
            PoissonError::IterationLimit(f) => Self::IterationLimit {
                parameters: f.parameters,
                half_deviance: f.half_deviance,
                iterations: f.iterations,
            },
        }
    }
}

pub fn fit_counts(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
) -> Result<CountsFit, CountsError> {
    let mut levels = vec![Arc::new(Prepared::new(data, calibration, config, 0)?)];
    solve(data, calibration, config, config, &mut levels)
}

pub(crate) fn grid_shift(
    model: &impl PoissonModel,
    fine: &impl PoissonModel,
    observed: &[Option<u64>],
    fit: &PoissonFit,
) -> Result<f64, CountsError> {
    let p = &fit.parameters;
    let coarse = model.expected(p)?;
    let finer = fine.expected(p)?;
    if finer == coarse {
        return Ok(0.);
    }
    let jac = model.jacobian(p)?;
    let mut score = vec![0.; p.len()];
    for (i, row) in jac.iter().enumerate() {
        if observed[i].is_none() || finer[i] == coarse[i] {
            continue;
        }
        if coarse[i] <= 0. {
            return Err(CountsError::InvalidPrediction);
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
            return Err(CountsError::InvalidPrediction);
        }
        largest = largest.max(shift);
    }
    Ok(largest)
}

fn solve<'a>(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    grid_config: &'a CountsConfig,
    levels: &mut Vec<Arc<Prepared<'a>>>,
) -> Result<CountsFit, CountsError> {
    let observed = data.observed();
    let first = CountsModel::for_region(data, config, levels[0].clone())?;
    let mut start: Vec<_> = first.parameters.iter().map(|p| p.initial).collect();
    let bounds: Vec<_> = first
        .parameters
        .iter()
        .map(|p| (p.lower, p.upper))
        .collect();
    let mut level = 0;
    let (model, fit, max_grid_shift) = loop {
        let model = CountsModel::for_region(data, config, levels[level].clone())?;
        let fit = fit_poisson(&model, &observed, &start, &bounds, config.max_iterations)?;
        if levels.len() == level + 1 {
            levels.push(Arc::new(Prepared::new(
                data,
                calibration,
                grid_config,
                level + 1,
            )?));
        }
        let fine = CountsModel::for_region(data, config, levels[level + 1].clone())?;
        let shift = grid_shift(&model, &fine, &observed, &fit)?;
        if shift <= 0.1 {
            break (model, fit, shift);
        }
        if level == 3 {
            return Err(CountsError::GridNotConverged {
                max_grid_shift: shift,
            });
        }
        level += 1;
        start = fit.parameters;
    };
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
        Beam::FixedShape(shape) => shape.iter().map(|s| s + p[model.beam_start]).collect(),
    };
    let mut scales = p[model.norm_start + 3..].iter().copied();
    let fitted_background =
        std::array::from_fn(|i| data.background[i].as_ref().and_then(|_| scales.next()));
    let (expected_open, expected_sample) = model.predict(p)?;
    Ok(CountsFit {
        refinement_level: level,
        max_grid_shift,
        expected_open,
        expected_sample,
        densities: p[..ng].to_vec(),
        density_errors: errors[..ng].to_vec(),
        temperature_k: p[ng],
        temperature_error: errors[ng],
        beam_coefficients: coefficients,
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

#[derive(Clone, Debug)]
pub struct CountsCube {
    pub regions: Vec<CountsData>,
}

#[derive(Clone, Debug)]
pub struct CountsMap {
    pub fits: Vec<Result<CountsFit, CountsError>>,
}

pub type Progress<'a> = dyn Fn(usize, usize) + 'a;

pub fn map_counts(
    cube: &CountsCube,
    calibration: &Calibration,
    config: &CountsConfig,
    progress: &Progress<'_>,
) -> Result<CountsMap, CountsError> {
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
    let mut levels = vec![Arc::new(Prepared::new(first, calibration, config, 0)?)];
    let mut regional = config.clone();
    if config.shared_beam_shape && matches!(config.beam, Beam::Free) {
        let mut total = first.clone();
        for region in &cube.regions[1..] {
            if region.excluded != first.excluded || region.exposure_ratio != first.exposure_ratio {
                return Err(CountsError::InvalidInput(
                    "pooled regions require common exclusions and exposure ratio",
                ));
            }
            for (sum, add) in total
                .open
                .iter_mut()
                .zip(&region.open)
                .chain(total.sample.iter_mut().zip(&region.sample))
            {
                *sum = sum
                    .checked_add(*add)
                    .ok_or(CountsError::InvalidInput("pooled count overflow"))?;
            }
            for (sum, add) in total.background.iter_mut().zip(&region.background) {
                match (sum, add) {
                    (Some(sum), Some(add)) => {
                        for (v, a) in sum.iter_mut().zip(add) {
                            *v += *a;
                        }
                    }
                    (None, None) => {}
                    _ => {
                        return Err(CountsError::InvalidInput(
                            "pooled detector background shapes differ",
                        ));
                    }
                }
            }
        }
        match solve(&total, calibration, config, config, &mut levels) {
            Ok(fit) => regional.beam = Beam::FixedShape(fit.beam_coefficients),
            Err(e) => {
                return Ok(CountsMap {
                    fits: vec![Err(e); cube.regions.len()],
                });
            }
        }
    }
    for d in &cube.regions {
        CountsModel::for_region(d, &regional, levels[0].clone())?;
    }
    let mut fits = Vec::with_capacity(cube.regions.len());
    for (i, d) in cube.regions.iter().enumerate() {
        fits.push(solve(d, calibration, &regional, config, &mut levels));
        progress(i + 1, cube.regions.len());
    }
    Ok(CountsMap { fits })
}
