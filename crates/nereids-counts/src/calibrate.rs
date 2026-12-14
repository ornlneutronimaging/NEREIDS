use crate::model::{CountsModel, GroupPlan, Prepared, Sources};
use crate::poisson::{PoissonError, PoissonModel, fit_poisson};
use crate::{Calibration, CountsConfig, CountsData, CountsError, CountsGroup, Parameter};
use crate::{CalibrationBound, CalibrationRole};
use nereids_core::solver::FitControl;
use nereids_core::units::EnergyScale;
use nereids_physics::calibration::{CalibrationStatistics, FitStatistic};
use nereids_physics::doppler::SourceSpectrum;
use nereids_physics::resolution::ikeda_carpenter::{IkedaCarpenterParams, SynthesisGrid};
use nereids_physics::resolution::{
    GaussianParams, IkedaCarpenter, Resolution, TabulatedResolution,
};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum CalibrationKernel {
    Fixed(Resolution),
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
            CalibrationKernel::Fixed(_) => &[][..],
            CalibrationKernel::Gaussian(v) => &v[..],
            CalibrationKernel::Tabulated { widths, .. } => &widths[..],
            CalibrationKernel::Moderator { pulse, .. } => &pulse[..],
        });
        p
    }
    fn calibration(&self, p: &[f64]) -> Result<Calibration, CountsError> {
        let path = p[1];
        let resolution = match &self.kernel {
            CalibrationKernel::Fixed(r) => r.clone(),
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
    workers: usize,
    data: &'a CountsData,
    config: &'a CountsConfig,
    plans: Vec<GroupPlan<'a>>,
    sources: Arc<Sources<'a>>,
    cache: std::cell::RefCell<Option<(Vec<f64>, Arc<Prepared<'a>>)>>,
    reference: &'a Reference,
    geometry: Vec<Parameter>,
    parameter_names: &'a [String],
    log_intensities: std::ops::Range<usize>,
}

impl CalibrationModel<'_> {
    fn prepare(&self, p: &[f64]) -> Result<CountsModel<'_>, CountsError> {
        let key = &p[..self.geometry.len()];
        let mut cache = self.cache.borrow_mut();
        if cache.as_ref().is_none_or(|(g, _)| g != key) {
            let c = self.reference.calibration(key)?;
            let prepared = Prepared::with_plans(
                self.data,
                &c,
                self.config,
                self.level,
                Some(&self.plans),
                Some(&self.sources),
            )?;
            *cache = Some((key.to_vec(), Arc::new(prepared)));
        }
        CountsModel::for_region(self.data, self.config, cache.as_ref().unwrap().1.clone())
    }

    fn predict(&self, p: &[f64]) -> Result<Vec<f64>, CountsError> {
        let model = self.prepare(p)?;
        let (mut open, sample) = model.predict(&p[self.geometry.len()..])?;
        open.extend(sample);
        Ok(open)
    }
    fn derivatives(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, CountsError> {
        let model = self.prepare(p)?;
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
        let indices: Vec<_> = self
            .geometry
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.free().then_some(i))
            .collect();
        for batch in indices.chunks(self.workers) {
            let columns = std::thread::scope(|scope| {
                let jobs: Vec<_> = batch[1..]
                    .iter()
                    .map(|&i| {
                        let m = self.clone();
                        std::thread::Builder::new().spawn_scoped(scope, move || m.column(p, i))
                    })
                    .collect();
                let mut columns = vec![self.column(p, batch[0])];
                // Join every worker even if an earlier column failed.
                for (&i, job) in batch[1..].iter().zip(jobs) {
                    let failure = |reason| CountsError::DerivativeWorker {
                        parameter: self.parameter_names[i].clone(),
                        reason,
                    };
                    columns.push(match job {
                        Ok(job) => job.join().unwrap_or_else(|_| Err(failure("panicked"))),
                        Err(_) => Err(failure("could not start")),
                    });
                }
                columns
            });
            for (&i, column) in batch.iter().zip(columns) {
                for (row, v) in rows.iter_mut().zip(column?) {
                    row[i] = v;
                }
            }
        }
        Ok(rows)
    }
    fn column(&self, p: &[f64], i: usize) -> Result<Vec<f64>, CountsError> {
        let base = self.cache.take();
        let result = self.difference(p, i);
        self.cache.replace(base);
        result
    }
    fn difference(&self, p: &[f64], i: usize) -> Result<Vec<f64>, CountsError> {
        let bound = &self.geometry[i];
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
        let symmetric = left[i] < p[i]
            && right[i] > p[i]
            && (right[i] - p[i] - (p[i] - left[i])).abs() <= f64::EPSILON * p[i].abs().max(1.);
        left[i] = f64::midpoint(p[i], left[i]);
        right[i] = f64::midpoint(p[i], right[i]);
        let inner_width = right[i] - left[i];
        if inner_width == 0. {
            return Err(CountsError::UnidentifiableParameters(format!(
                "{} at the supplied displacement bounds",
                self.parameter_names[i]
            )));
        }
        let inner_left = self.predict(&left)?;
        let inner_right = self.predict(&right)?;
        let multiplier = if symmetric { 4. } else { 2. };
        let mut column = vec![0.; l.len()];
        for (bin, v) in column.iter_mut().enumerate() {
            let inner = (inner_right[bin] - inner_left[bin]) / inner_width;
            let outer = (r[bin] - l[bin]) / width;
            *v = (multiplier * inner - outer) / (multiplier - 1.);
            if !v.is_finite() {
                return Err(self.data.invalid_bin(
                    bin,
                    format!("derivative for {}", self.parameter_names[i]),
                    *v,
                ));
            }
        }
        Ok(column)
    }
}
impl PoissonModel for CalibrationModel<'_> {
    fn trust_region(&self) -> bool {
        true
    }
    fn log_intensities(&self) -> std::ops::Range<usize> {
        self.log_intensities.clone()
    }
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

fn group_plans(config: &CountsConfig) -> Result<Vec<GroupPlan<'_>>, CountsError> {
    config
        .groups
        .iter()
        .map(|g| {
            g.members
                .iter()
                .map(|(data, f)| {
                    Ok((
                        Arc::new(nereids_physics::xs::CrossSectionPlan::new(data)?),
                        *f,
                    ))
                })
                .collect::<Result<_, CountsError>>()
        })
        .collect()
}

fn calibration_sources<'a>(
    plans: &[GroupPlan<'a>],
    t: f64,
    level: usize,
) -> Result<Arc<Sources<'a>>, CountsError> {
    Ok(Arc::new(
        plans
            .iter()
            .map(|g| {
                g.iter()
                    .map(|(plan, _)| {
                        #[cfg(test)]
                        crate::model::SPECTRUM_BUILDS.set(crate::model::SPECTRUM_BUILDS.get() + 1);
                        Ok(SourceSpectrum::new(Arc::clone(plan), t, level, [t, t])?)
                    })
                    .collect::<Result<_, CountsError>>()
            })
            .collect::<Result<_, _>>()?,
    ))
}

/// Computes the paired count means for a calibration grid level.
///
/// Supply free-beam coefficients or the held shape's log gain. Other parameters use their configured initial values. Open bins precede sample bins.
pub fn predict_counts_at_level(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    beam: &[f64],
    level: usize,
) -> Result<Vec<f64>, CountsError> {
    data.validate()?;
    if level > 3 || config.temperature.free() {
        return Err(CountsError::InvalidInput(
            "count predictions need a fixed temperature and a grid level from 0 to 3",
        ));
    }
    let plans = group_plans(config)?;
    let sources = calibration_sources(&plans, config.temperature.initial, level)?;
    let prepared = Prepared::with_plans(
        data,
        calibration,
        config,
        level,
        Some(&plans),
        Some(&sources),
    )?;
    let model = CountsModel::for_region(data, config, Arc::new(prepared))?;
    if model.norm_start - model.beam_start != beam.len() {
        return Err(CountsError::InvalidInput(
            "incorrect number of beam coefficients",
        ));
    }
    let mut p: Vec<_> = model.parameters.iter().map(|v| v.initial).collect();
    p[model.beam_start..model.norm_start].copy_from_slice(beam);
    model.expected(&p).map_err(CountsError::from)
}

pub(crate) fn calibration_workers(limit: Option<usize>, bins: usize, columns: usize) -> usize {
    if bins < 1024 || columns < 2 {
        return 1;
    }
    limit
        .or_else(|| std::env::var("RAYON_NUM_THREADS").ok()?.parse().ok())
        .unwrap_or(1)
        .clamp(1, columns.min(4))
}

pub fn calibrate_counts(
    data: &CountsData,
    reference: &Reference,
    config: &CountsConfig,
) -> Result<(Calibration, CalibrationStatistics), CountsError> {
    calibrate_counts_with_control(
        data,
        reference,
        config,
        &FitControl::new(config.max_iterations),
    )
}

pub fn calibrate_counts_with_control(
    data: &CountsData,
    reference: &Reference,
    config: &CountsConfig,
    control: &FitControl,
) -> Result<(Calibration, CalibrationStatistics), CountsError> {
    data.validate()?;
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
    let plans = group_plans(&config)?;
    let sources_at = |level| calibration_sources(&plans, reference.temperature_k, level);
    let sources = sources_at(0)?;
    let prepared = Prepared::with_plans(data, &initial, &config, 0, Some(&plans), Some(&sources))?;
    let prepared = Arc::new(prepared);
    let counts_model = CountsModel::for_region(data, &config, prepared.clone())?;
    let log_intensities =
        geometry.len() + counts_model.beam_start..geometry.len() + counts_model.norm_start;
    start.extend(counts_model.fit_start());
    for p in &counts_model.parameters {
        bounds.push((p.lower, p.upper));
    }
    use CalibrationRole::*;
    let widths: &[CalibrationRole] = match reference.kernel {
        CalibrationKernel::Fixed(_) => &[],
        CalibrationKernel::Gaussian(_) => &[TimingWidth, PathWidth, DecayTime],
        CalibrationKernel::Tabulated { .. } => &[WidthScale, WidthExponent],
        CalibrationKernel::Moderator { .. } => &[AlphaConstant, Beta, StorageFraction],
    };
    let roles: Vec<_> = [TimeZero, FlightPath]
        .into_iter()
        .chain(widths.iter().copied())
        .collect();
    let mut parameter_names: Vec<_> = roles.iter().map(ToString::to_string).collect();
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
    let columns = geometry.iter().filter(|p| p.free()).count();
    let workers = calibration_workers(control.threads, data.open.len(), columns);
    let mut model = CalibrationModel {
        level: 0,
        workers,
        data,
        config: &config,
        cache: std::cell::RefCell::new(Some((start[..geometry.len()].to_vec(), prepared))),
        plans: plans.clone(),
        sources,
        reference,
        geometry,
        parameter_names: &parameter_names,
        log_intensities,
    };
    let mut offset = 0;
    let (fit, max_grid_shift) = loop {
        let fit =
            fit_poisson(&model, &observed, &start, &bounds, control, offset).map_err(|e| {
                crate::fit::named_error(e, data, model.level, || parameter_names.clone())
            })?;
        offset = fit.iterations;
        let fine = CalibrationModel {
            level: model.level + 1,
            sources: sources_at(model.level + 1)?,
            cache: Default::default(),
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
    let reference_energy_ev = model.prepare(&fit.parameters)?.reference_energy;
    Ok((
        result,
        CalibrationStatistics {
            threads_used: model.workers,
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
