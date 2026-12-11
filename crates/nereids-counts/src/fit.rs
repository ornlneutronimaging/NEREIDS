use crate::model::{CountsModel, Prepared};
use crate::poisson::{PoissonError, fit_poisson};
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
    let model = CountsModel::new(data, calibration, config)?;
    solve(&model, data, config)
}

fn solve(
    model: &CountsModel<'_>,
    data: &CountsData,
    config: &CountsConfig,
) -> Result<CountsFit, CountsError> {
    let start: Vec<_> = model.parameters.iter().map(|p| p.initial).collect();
    let bounds: Vec<_> = model
        .parameters
        .iter()
        .map(|p| (p.lower, p.upper))
        .collect();
    let fit = fit_poisson(
        model,
        &data.observed(),
        &start,
        &bounds,
        config.max_iterations,
    )?;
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
    let prepared = Arc::new(Prepared::new(first, calibration, config)?);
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
        let pooled = CountsModel::for_region(&total, config, prepared.clone())?;
        match solve(&pooled, &total, config) {
            Ok(fit) => regional.beam = Beam::FixedShape(fit.beam_coefficients),
            Err(e) => {
                return Ok(CountsMap {
                    fits: vec![Err(e); cube.regions.len()],
                });
            }
        }
    }
    let models: Vec<_> = cube
        .regions
        .iter()
        .map(|d| CountsModel::for_region(d, &regional, prepared.clone()))
        .collect::<Result<_, _>>()?;
    let mut fits = Vec::with_capacity(models.len());
    for (i, (d, model)) in cube.regions.iter().zip(models).enumerate() {
        fits.push(solve(&model, d, &regional));
        progress(i + 1, cube.regions.len());
    }
    Ok(CountsMap { fits })
}
