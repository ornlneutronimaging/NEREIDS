use crate::model::CountsModel;
use crate::poisson::{PoissonError, PoissonModel, fit_poisson};
use crate::{Calibration, CountsConfig, CountsData, CountsError, CountsGroup, Parameter};
use crate::{CalibrationBound, CalibrationRole};
use nereids_core::units::EnergyScale;
use nereids_physics::calibration::{CalibrationStatistics, FitStatistic};
use nereids_physics::resolution::ikeda_carpenter::{IkedaCarpenterParams, SynthesisGrid};
use nereids_physics::resolution::{
    GaussianParams, IkedaCarpenter, Resolution, TabulatedResolution,
};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum CalibrationKernel {
    /// Timing width in microseconds, path width in metres, and exponential decay in microseconds.
    Gaussian([Parameter; 3]),
    /// Global width scale and log-energy exponent around the reference energy in eV.
    Tabulated {
        table: Arc<TabulatedResolution>,
        reference_ev: f64,
        widths: [Parameter; 2],
    },
    /// Constant prompt rate, storage rate, and storage fraction.
    Moderator {
        grid: SynthesisGrid,
        pulse: [Parameter; 3],
    },
}

#[derive(Clone, Debug)]
pub struct Reference {
    pub composition: Vec<CountsGroup>,
    pub temperature_k: f64,
    pub t0_us: Parameter,
    pub flight_path_m: Parameter,
    pub kernel: CalibrationKernel,
}

impl Reference {
    fn geometry(&self) -> Vec<Parameter> {
        let mut p = vec![self.t0_us, self.flight_path_m];
        p.extend_from_slice(match &self.kernel {
            CalibrationKernel::Gaussian(v) => &v[..],
            CalibrationKernel::Tabulated { widths, .. } => &widths[..],
            CalibrationKernel::Moderator { pulse, .. } => &pulse[..],
        });
        p
    }
    fn calibration(&self, p: &[f64]) -> Result<Calibration, CountsError> {
        let path = p[1];
        let resolution = match &self.kernel {
            CalibrationKernel::Gaussian(_) => {
                Resolution::Gaussian(GaussianParams::new(path, p[2], p[3], p[4])?)
            }
            CalibrationKernel::Tabulated {
                table,
                reference_ev,
                ..
            } => Resolution::Tabulated(Arc::new(table.width_corrected(
                p[2],
                p[3],
                *reference_ev,
            )?)),
            CalibrationKernel::Moderator { grid, .. } => Resolution::IkedaCarpenter(Arc::new(
                IkedaCarpenter::new(IkedaCarpenterParams::constant(p[2], p[3], p[4]), path, grid)?,
            )),
        }
        .with_flight_path(path)?;
        Ok(Calibration::new(
            EnergyScale {
                t0_us: p[0],
                flight_path_m: path,
            },
            resolution,
        ))
    }
}

#[derive(Clone)]
struct CalibrationModel<'a> {
    level: usize,
    data: &'a CountsData,
    config: CountsConfig,
    reference: &'a Reference,
    geometry: Vec<Parameter>,
    parameter_names: &'a [String],
}

impl CalibrationModel<'_> {
    fn predict(&self, p: &[f64]) -> Result<Vec<f64>, CountsError> {
        let c = self.reference.calibration(p)?;
        let model = CountsModel::at_level(self.data, &c, &self.config, self.level)?;
        let (mut open, sample) = model.predict(&p[self.geometry.len()..])?;
        open.extend(sample);
        Ok(open)
    }
    fn derivatives(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, CountsError> {
        let c = self.reference.calibration(p)?;
        let model = CountsModel::at_level(self.data, &c, &self.config, self.level)?;
        let n = self.geometry.len();
        let mut rows = model
            .jacobian(&p[n..])?
            .into_iter()
            .map(|row| {
                let mut r = vec![0.0; n];
                r.extend(row);
                r
            })
            .collect::<Vec<_>>();
        for (i, bound) in self.geometry.iter().enumerate().filter(|(_, b)| b.free()) {
            let h = f64::EPSILON.cbrt() * p[i].abs().max(1.0);
            let mut left = p.to_vec();
            let mut right = p.to_vec();
            left[i] = (p[i] - h).max(bound.lower);
            right[i] = (p[i] + h).min(bound.upper);
            let width = right[i] - left[i];
            if width <= 0.0 {
                return Err(CountsError::UnidentifiableParameters(format!(
                    "{} at the supplied displacement bounds",
                    self.parameter_names[i]
                )));
            }
            let l = self.predict(&left)?;
            let r = self.predict(&right)?;
            for (row, (a, b)) in rows.iter_mut().zip(l.into_iter().zip(r)) {
                row[i] = (b - a) / width;
            }
        }
        Ok(rows)
    }
}
impl PoissonModel for CalibrationModel<'_> {
    fn singular_information(&self, columns: &[usize]) -> PoissonError {
        crate::fit::singular_parameters(self.parameter_names, columns)
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        self.predict(p).map_err(PoissonError::Model)
    }
    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        self.derivatives(p).map_err(PoissonError::Model)
    }
}

pub fn calibrate_counts(
    data: &CountsData,
    reference: &Reference,
    config: &CountsConfig,
) -> Result<(Calibration, CalibrationStatistics), CountsError> {
    let mut config = config.clone();
    config.groups = reference.composition.clone();
    config.temperature = Parameter::fixed(reference.temperature_k);
    if reference
        .composition
        .iter()
        .any(|g| !g.density.lower.is_finite() || !g.density.upper.is_finite())
    {
        return Err(CountsError::InvalidInput(
            "reference densities require a fixed value or finite tolerance",
        ));
    }
    let geometry = reference.geometry();
    for p in &geometry {
        p.validate()?;
    }
    let mut start: Vec<_> = geometry.iter().map(|p| p.initial).collect();
    let mut bounds: Vec<_> = geometry.iter().map(|p| (p.lower, p.upper)).collect();
    let initial = reference.calibration(&start)?;
    let counts_model = CountsModel::new(data, &initial, &config)?;
    for p in &counts_model.parameters {
        start.push(p.initial);
        bounds.push((p.lower, p.upper));
    }
    use CalibrationRole::*;
    let widths: &[CalibrationRole] = match reference.kernel {
        CalibrationKernel::Gaussian(_) => &[TimingWidth, PathWidth, DecayTime],
        CalibrationKernel::Tabulated { .. } => &[WidthScale, WidthExponent],
        CalibrationKernel::Moderator { .. } => &[AlphaConstant, Beta, StorageFraction],
    };
    let roles: Vec<_> = [TimeZero, FlightPath]
        .into_iter()
        .chain(widths.iter().copied())
        .collect();
    let mut parameter_names: Vec<_> = roles.iter().map(|role| format!("{role:?}")).collect();
    parameter_names.extend(crate::fit::counts_parameter_names(
        &config,
        data,
        counts_model.norm_start - counts_model.beam_start,
    ));
    let observed = data.observed();
    crate::fit::check_observations(
        bounds.iter().map(|(lo, hi)| lo < hi),
        observed.iter().flatten().count(),
        || parameter_names.clone(),
    )?;
    let mut model = CalibrationModel {
        level: 0,
        data,
        config,
        reference,
        geometry,
        parameter_names: &parameter_names,
    };
    let (fit, max_grid_shift) = loop {
        let fit = fit_poisson(
            &model,
            &observed,
            &start,
            &bounds,
            model.config.max_iterations,
        )?;
        let fine = CalibrationModel {
            level: model.level + 1,
            ..model.clone()
        };
        let Some(shift) = crate::fit::grid_shift(&model, &fine, &observed, &fit)? else {
            break (fit, None);
        };
        if shift <= 0.1 {
            break (fit, Some(shift));
        }
        if model.level == 3 {
            return Err(CountsError::GridNotConverged {
                max_grid_shift: shift,
            });
        }
        start = fit.parameters;
        model = fine;
    };
    let mut result = reference.calibration(&fit.parameters)?;
    let indices: Vec<_> = model
        .geometry
        .iter()
        .enumerate()
        .filter(|(_, p)| p.free())
        .map(|(i, _)| i)
        .collect();
    result.covariance_roles = indices.iter().map(|&i| roles[i]).collect();
    result.values = indices.iter().map(|&i| fit.parameters[i]).collect();
    result.active_bounds = indices
        .iter()
        .map(|&i| match fit.active_bounds[i] {
            Some(crate::ActiveBound::Lower) => Some(CalibrationBound::Lower),
            Some(crate::ActiveBound::Upper) => Some(CalibrationBound::Upper),
            _ => None,
        })
        .collect();
    result.covariance = indices
        .iter()
        .map(|&i| indices.iter().map(|&j| fit.covariance[i][j]).collect())
        .collect();
    let reference_energy_ev =
        CountsModel::at_level(data, &result, &model.config, model.level)?.reference_energy;
    Ok((
        result,
        CalibrationStatistics {
            statistic: FitStatistic::Deviance(2. * fit.half_deviance),
            degrees_of_freedom: fit.degrees_of_freedom,
            termination: "stationary",
            iterations: fit.iterations,
            refinement_level: model.level,
            max_grid_shift,
            reference_energy_ev,
        },
    ))
}
