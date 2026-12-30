use crate::model::{CountsModel, GroupPlan, Prepared, Sources};
use crate::poisson::{PoissonError, PoissonModel, fit_poisson};
use crate::sensitivity::{self, Output};
use crate::{Calibration, CountsConfig, CountsData, CountsError, CountsGroup, Parameter};
use crate::{CalibrationBound, CalibrationRole, CountsFit};
use nereids_core::solver::FitControl;
use nereids_core::units::EnergyScale;
use nereids_physics::calibration::{CalibrationStatistics, FitStatistic};
use nereids_physics::resolution::{GaussianParams, Moderator, Resolution, TabulatedResolution};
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
    Fixed(Resolution),
    Moderator(Moderator<Parameter>),
}

#[derive(Clone, Debug)]
pub struct Reference {
    pub composition: Vec<CountsGroup>,
    /// Free-gas effective temperature in kelvin.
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
            CalibrationKernel::Moderator(m) => &m.shape[..],
            CalibrationKernel::Fixed(_) => &[],
        });
        p
    }
    fn variance(&self, i: usize) -> bool {
        matches!(&self.kernel, CalibrationKernel::Moderator(m) if (6..8).contains(&i) && m.shape[i-2].free())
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
            CalibrationKernel::Moderator(m) => {
                let mut shape = [0.; 6];
                shape.copy_from_slice(&p[2..8]);
                for (j, v) in shape.iter_mut().enumerate() {
                    if self.variance(j + 2) {
                        *v = v.sqrt();
                    }
                }
                m.resolution(&shape, path)?
            }
            CalibrationKernel::Fixed(r) => r.clone(),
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
    stop: &'a (dyn Fn() -> bool + Sync),
    data: &'a CountsData,
    config: &'a CountsConfig,
    plans: Vec<GroupPlan<'a>>,
    sources: Arc<Sources<'a>>,
    layout: std::cell::OnceCell<Arc<Prepared<'a>>>,
    cache: std::cell::RefCell<Option<(Vec<f64>, Arc<Prepared<'a>>)>>,
    reference: &'a Reference,
    geometry: Vec<Parameter>,
    parameter_names: &'a [String],
}

impl CalibrationModel<'_> {
    fn prepare(&self, p: &[f64]) -> Result<CountsModel<'_>, CountsError> {
        let key = &p[..self.geometry.len()];
        let mut cache = self.cache.borrow_mut();
        if cache.as_ref().is_none_or(|(g, _)| g != key) {
            let c = self.reference.calibration(key)?;
            let prepared = Prepared::with_stencil(
                self.data,
                &c,
                self.config,
                self.level,
                Some(&self.plans),
                Some(&self.sources),
                self.layout.get().map(Arc::as_ref),
                self.stop,
            )?;
            let prepared = Arc::new(prepared);
            if matches!(c.resolution, Resolution::IkedaCarpenter(_)) {
                self.layout.get_or_init(|| prepared.clone());
            }
            *cache = Some((key.to_vec(), prepared));
        }
        let prepared = cache.as_ref().unwrap().1.clone();
        CountsModel::for_region(self.data, self.config, prepared, self.stop)
    }

    fn predict(&self, p: &[f64]) -> Result<Vec<f64>, CountsError> {
        let model = self.prepare(p)?;
        Ok(model.evaluate(&p[self.geometry.len()..], false)?.0)
    }
    fn derivatives(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, CountsError> {
        let model = self.prepare(p)?;
        let n = self.geometry.len();
        let (ratios, jac) = model.evaluate(&p[n..], true)?;
        let mut rows = jac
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
        let values = ratios.as_slice();
        for batch in indices.chunks(self.workers) {
            let columns = std::thread::scope(|scope| {
                let jobs: Vec<_> = batch[1..]
                    .iter()
                    .map(|&i| {
                        let m = self.clone();
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || m.column(p, i, values))
                    })
                    .collect();
                let mut columns = vec![self.column(p, batch[0], values)];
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
        model.projected(&p[n..], &ratios, rows, n)
    }
    fn column(&self, p: &[f64], i: usize, values: &[f64]) -> Result<Vec<f64>, CountsError> {
        let base = self.cache.borrow().clone();
        // A flight-path displacement of L Δt / t moves a resonance by one detector bin.
        let scale = if i == 1 {
            self.data
                .bin_edges_us
                .windows(2)
                .enumerate()
                .filter(|(j, _)| self.data.included(*j))
                .map(|(_, e)| p[1] * (e[1] - e[0]) / (e[1] - p[0]))
                .fold(p[1], f64::min)
        } else {
            p[i].abs().max(1.)
        };
        let mut h = f64::EPSILON.cbrt() * scale;
        let mut result = None;
        for _ in 0..f64::MANTISSA_DIGITS {
            match self.difference(p, i, h, values) {
                Err(e) if e.invalid_shape() => h *= 0.5,
                column => {
                    result = Some(column);
                    break;
                }
            }
        }
        self.cache.replace(base);
        result.unwrap_or_else(|| Err(self.unidentified(i)))
    }
    fn unidentified(&self, i: usize) -> CountsError {
        CountsError::UnidentifiableParameters(format!(
            "{} at the supplied displacement bounds",
            self.parameter_names[i]
        ))
    }
    fn difference(
        &self,
        p: &[f64],
        i: usize,
        h: f64,
        values: &[f64],
    ) -> Result<Vec<f64>, CountsError> {
        let bound = &self.geometry[i];
        let mut left = p.to_vec();
        let mut right = p.to_vec();
        left[i] = (p[i] - h).max(bound.lower);
        right[i] = (p[i] + h).min(bound.upper);
        let width = right[i] - left[i];
        if width <= 0.0 {
            return Err(self.unidentified(i));
        }
        let is_shape = i >= 2 && matches!(self.reference.kernel, CalibrationKernel::Moderator(_));
        let feasible = |v: &mut [f64]| {
            if v[i] == p[i] {
                return Ok(Ok(values.to_vec()));
            }
            let mut halvings = 0;
            loop {
                let prediction = if is_shape {
                    self.reference.calibration(v).and_then(|c| {
                        self.prepare(p)?
                            .predict_shape(&p[self.geometry.len()..], &c.resolution)
                    })
                } else {
                    self.predict(v)
                };
                match prediction {
                    Err(CountsError::Resolution(
                        e @ nereids_physics::resolution::ResolutionError::PreOrigin { .. },
                    )) => break Ok(Err(CountsError::PreOriginLimit(e))),
                    Err(
                        e @ CountsError::Resolution(
                            nereids_physics::resolution::ResolutionError::ResponseSize { .. },
                        ),
                    ) => break Ok(Err(e)),
                    Err(e) if e.invalid_shape() => break Ok(Err(e)),
                    Err(e @ CountsError::InvalidBin { .. }) => {
                        let next = v[i].midpoint(p[i]);
                        if halvings == 30 || next == v[i] || next == p[i] {
                            break Ok(Err(e));
                        }
                        halvings += 1;
                        v[i] = next;
                    }
                    Err(e) => break Err(e),
                    Ok(y) => break Ok(Ok(y)),
                }
            }
        };
        let (l, r, width) = match (feasible(&mut left)?, feasible(&mut right)?) {
            (Ok(l), Ok(r)) => (l, r, right[i] - left[i]),
            (Err(_), Ok(r)) if right[i] > p[i] => {
                left[i] = p[i];
                (values.to_vec(), r, right[i] - p[i])
            }
            (Ok(l), Err(_)) if left[i] < p[i] => {
                right[i] = p[i];
                (l, values.to_vec(), p[i] - left[i])
            }
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let symmetric = left[i] < p[i]
            && right[i] > p[i]
            && (right[i] - p[i] - (p[i] - left[i])).abs() <= f64::EPSILON * p[i].abs().max(1.);
        left[i] = f64::midpoint(p[i], left[i]);
        right[i] = f64::midpoint(p[i], right[i]);
        let inner_width = right[i] - left[i];
        if inner_width == 0. {
            return Err(self.unidentified(i));
        }
        let (inner_left, inner_right) = match (feasible(&mut left)?, feasible(&mut right)?) {
            (Ok(l), Ok(r)) if right[i] - left[i] == inner_width => (l, r),
            _ => {
                return Ok(r.iter().zip(&l).map(|(r, l)| (r - l) / width).collect());
            }
        };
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
        self.data.background.iter().all(Option::is_none)
    }
    fn has_background(&self) -> bool {
        self.data.background.iter().any(Option::is_some)
    }
    fn bins(&self, _: &[Option<u64>]) -> usize {
        self.data.informative_bins()
    }
    fn reported_bins(&self, _: &[Option<u64>]) -> usize {
        self.data.supported_bins(self.config)
    }
    fn singular_information(&self, columns: &[usize]) -> PoissonError {
        crate::fit::singular_parameters(self.parameter_names, columns)
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        self.prepare(p)
            .map_err(PoissonError::Model)?
            .expected(&p[self.geometry.len()..])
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

/// Predict paired count means at a calibration grid level, with NaN in excluded bins.
///
/// Supply expected open counts before background in detector order. Open bins precede sample bins.
pub fn predict_counts_at_level(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    beam: &[f64],
    level: usize,
) -> Result<Vec<f64>, CountsError> {
    Ok(predict_counts_with_support(data, calibration, config, beam, level)?.0)
}

pub fn predict_counts_with_support(
    data: &CountsData,
    calibration: &Calibration,
    config: &CountsConfig,
    beam: &[f64],
    level: usize,
) -> Result<(Vec<f64>, f64), CountsError> {
    data.validate()?;
    if level > 3 || config.temperature.free() {
        return Err(CountsError::InvalidInput(
            "count predictions need a fixed temperature and a grid level from 0 to 3",
        ));
    }
    if beam.len() != data.open.len()
        || beam
            .iter()
            .enumerate()
            .any(|(i, &b)| data.included(i) && (!b.is_finite() || b < 0.))
    {
        return Err(CountsError::InvalidInput(
            "supply nonnegative expected open counts per bin",
        ));
    }
    let mut weighted = config.clone();
    if !config.uniform_flux && config.incident_flux.is_none() {
        weighted.incident_flux = Some(crate::profile::rates(&data.bin_edges_us, beam, |i| {
            data.included(i)
        }));
    }
    let config = &weighted;
    let resolved = crate::fit::initial_moderator(config, calibration)?;
    let calibration = resolved.as_ref().unwrap_or(calibration);
    let plans = group_plans(config)?;
    let sources = Prepared::sources_at(&plans, config.temperature.initial, level)?;
    let prepared = Prepared::with_plans(
        data,
        calibration,
        config,
        level,
        Some(&plans),
        Some(&sources),
    )?;
    let model = CountsModel::for_region(data, config, Arc::new(prepared), &|| false)?;
    let (mut open, sample): (Vec<_>, Vec<_>) = model
        .prediction_pairs(&model.fit_start(), Some(beam))?
        .iter()
        .map(|pair| pair.means())
        .unzip();
    open.extend(sample);
    Ok((open, model.minimum_energy_ev()))
}

pub(crate) fn calibration_workers(limit: Option<usize>, bins: usize, columns: usize) -> usize {
    if bins < crate::MIN_PARALLEL_CALIBRATION_BINS || columns < 2 {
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
    let control = FitControl::new(config.max_iterations);
    calibrate_counts_with_control(data, reference, config, &control)
}

pub fn calibrate_counts_with_control(
    data: &CountsData,
    reference: &Reference,
    config: &CountsConfig,
    control: &FitControl,
) -> Result<(Calibration, CalibrationStatistics), CountsError> {
    data.validate()?;
    let mut config = config.with_rates(data)?;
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
    let (cal, stats, _) = fit_reference(data, reference, &config, None, control, None)?;
    Ok((cal, stats))
}

pub(crate) fn fit_reference(
    data: &CountsData,
    reference: &Reference,
    config: &CountsConfig,
    output: Option<Output>,
    control: &FitControl,
    retry: Option<(&CountsFit, f64)>,
) -> Result<(Calibration, CalibrationStatistics, Option<CountsFit>), CountsError> {
    let mut geometry = reference.geometry();
    for (i, p) in geometry.iter_mut().enumerate() {
        p.validate()?;
        if reference.variance(i) {
            if p.initial < 0. {
                return Err(CountsError::InvalidInput("widths must be nonnegative"));
            }
            let underflow = "positive width start or bound underflows when squared";
            let square = |w: f64| match w.powi(2) {
                0. if w > 0. => Err(CountsError::InvalidInput(underflow)),
                variance => Ok(variance),
            };
            p.initial = square(p.initial)?;
            p.lower = square(p.lower.max(0.))?;
            p.upper = square(p.upper)?;
            p.validate()?;
            if !p.free() {
                return Err(CountsError::InvalidInput(
                    "free width bounds must span a nonzero interval after squaring",
                ));
            }
        }
    }
    let mut start: Vec<_> = geometry.iter().map(|p| p.initial).collect();
    let mut bounds: Vec<_> = geometry.iter().map(|p| (p.lower, p.upper)).collect();

    let plans = group_plans(config)?;
    let sources_at = |level| Prepared::sources_at(&plans, reference.temperature_k, level);
    let level = retry.map_or(0, |(fit, _)| fit.refinement_level);
    let sources = sources_at(level)?;
    let mut model = CalibrationModel {
        level,
        stop: control.stop,
        workers: calibration_workers(
            control.threads,
            data.open.len(),
            geometry.iter().filter(|p| p.free()).count(),
        ),
        data,
        config,
        cache: Default::default(),
        layout: Default::default(),
        plans: plans.clone(),
        sources,
        reference,
        geometry,
        parameter_names: &[],
    };
    let counts_model = model.prepare(&start)?;
    start.extend(counts_model.fit_start());
    bounds.extend(counts_model.parameters.iter().map(|p| (p.lower, p.upper)));
    use CalibrationRole::*;
    let widths: &[CalibrationRole] = match reference.kernel {
        CalibrationKernel::Gaussian(_) => &[TimingWidth, PathWidth, DecayTime],
        CalibrationKernel::Tabulated { .. } => &[WidthScale, WidthExponent],
        CalibrationKernel::Moderator(_) => &Moderator::<Parameter>::ROLES,
        CalibrationKernel::Fixed(_) => &[],
    };
    let mut roles = vec![TimeZero, FlightPath];
    roles.extend_from_slice(widths);
    let storage = roles
        .windows(2)
        .position(|pair| pair == [Beta, StorageFraction] && output.is_none())
        .map(|r| (r, model.geometry[r].initial, model.geometry[r + 1]));
    let mut parameter_names: Vec<_> = roles.iter().map(ToString::to_string).collect();
    parameter_names.extend(crate::fit::counts_parameter_names(config, data));
    let observed = data.observed();
    crate::fit::check_observations(
        bounds.iter().map(|(lo, hi)| lo < hi),
        data.informative_bins(),
        || parameter_names.clone(),
    )?;
    model.parameter_names = &parameter_names;
    let offset = retry.map_or(0, |(fit, temperature)| {
        fit.seed_temperature(&mut start[model.geometry.len()..], temperature);
        fit.iterations
    });
    let mut repeats = 0;
    let mut solve = |mut model, mut start: Vec<_>, mut offset| loop {
        let CalibrationModel { level, .. } = model;
        let result = fit_poisson(&model, &observed, &start, &bounds, control, offset);
        let last = match &result {
            Ok(fit) | Err(PoissonError::IterationLimit(fit) | PoissonError::NoProgress(fit)) => {
                Some(fit)
            }
            _ => None,
        };
        let omission = if model.layout.get().is_some()
            && let Some(last) = last
        {
            let pulse = reference.calibration(&last.parameters)?.resolution;
            let fraction = model.prepare(&last.parameters)?.final_omission(&pulse)?;
            Some((fraction, config.pre_origin_limit, repeats))
        } else {
            None
        };
        let named_error = |e| {
            let mut error = crate::fit::named_error(e, data, level, || parameter_names.clone());
            if let CountsError::IterationLimit(state) | CountsError::NoProgress(state) = &mut error
            {
                state.omission = omission;
                for (i, value) in state
                    .parameters
                    .iter_mut()
                    .enumerate()
                    .take(model.geometry.len())
                {
                    if reference.variance(i) {
                        *value = value.sqrt();
                    }
                }
            }
            error
        };
        let fit = result.map_err(named_error)?;
        offset = fit.iterations;
        let fraction = if let Some((fraction, _, _)) = omission {
            if fraction > config.pre_origin_limit {
                if repeats == 3 {
                    let CountsError::NoProgress(state) = named_error(PoissonError::NoProgress(fit))
                    else {
                        unreachable!()
                    };
                    return Err(CountsError::OmissionLimit {
                        state,
                        fraction,
                        limit: config.pre_origin_limit,
                    });
                }
                repeats += 1;
                start = fit.parameters;
                model.cache.get_mut().take();
                model.layout.take();
                continue;
            }
            fraction
        } else {
            model.prepare(&fit.parameters)?.max_pre_origin_fraction()
        };
        repeats = 0;
        let fine = CalibrationModel {
            level: level + 1,
            sources: sources_at(level + 1)?,
            cache: Default::default(),
            layout: Default::default(),
            ..model.clone()
        };
        let shift = crate::fit::grid_shift(&model, &fine, &observed, &fit, data.exposure_ratio)?;
        if shift.is_some_and(|s| s <= 0.1) || (level > 0 && shift.is_none()) {
            break Ok((fit, model, shift, fraction));
        }
        if retry.is_some() {
            return Err(CountsError::InvalidInput(
                "temperature retry requires a finer grid",
            ));
        }
        if level == 3 {
            return Err(CountsError::GridNotConverged {
                max_grid_shift: shift.unwrap(),
            });
        }
        start = fit.parameters;
        model = fine;
    };
    let first = solve(model, start, offset)?;
    let (mut fit, model, max_grid_shift, fraction) =
        crate::fit::retry_storage(first, storage, solve)?;
    let fitted = model.prepare(&fit.parameters)?;
    let mut sensitivity = matches!(output, Some(Output::Spectrum))
        .then(|| sensitivity::estimate(data, &model, &fit, &fitted));
    let mut result = reference.calibration(&fit.parameters)?;
    let indices: Vec<_> = (0..model.geometry.len())
        .filter(|&i| model.geometry[i].free())
        .collect();
    for i in 0..model.geometry.len() {
        if reference.variance(i) {
            fit.parameters[i] = fit.parameters[i].sqrt();
            if fit.active_bounds[i].is_none() {
                let scale = 2. * fit.parameters[i];
                if let Some(s) = &mut sensitivity {
                    sensitivity::rescale_width(&mut s.targets[i], scale);
                }
                for column in &mut fit.covariance[i] {
                    *column = column.map(|x| x / scale);
                }
                for row in &mut fit.covariance {
                    row[i] = row[i].map(|x| x / scale);
                }
            }
        }
    }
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
    let n = model.geometry.len();
    let stats = CalibrationStatistics {
        reference_densities: crate::fit::reference_densities(&fit, &parameter_names, n, config),
        opaque_floor: fitted.opaque_floor(&fit.parameters[n..]),
        remaining_se: fit.remaining_se,
        bound_parameters: crate::types::bound_parameters(&parameter_names, &fit.active_bounds)
            .map(str::to_owned)
            .collect(),
        uniform_fallback_bins: fitted.prepared.fallback,
        threads_used: model.workers,
        statistic: FitStatistic::Deviance(2. * fit.half_deviance),
        degrees_of_freedom: fit.degrees_of_freedom,
        termination: match fit.termination.expect("successful Poisson fit") {
            crate::CountsTermination::Stationary => "stationary",
            crate::CountsTermination::Roundoff => "roundoff",
        },
        iterations: fit.iterations,
        refinement_level: model.level,
        max_grid_shift,
        reference_energy_ev: fitted.reference_energy,
        max_pre_origin_fraction: fraction,
        minimum_energy_ev: fitted.minimum_energy_ev(),
    };
    let counts = if let Some(keep) = output {
        let mut fit = fit;
        let order: Vec<_> = (n..fit.parameters.len())
            .chain(indices.iter().copied())
            .collect();
        fit.parameters.drain(..n);
        fit.covariance = order
            .iter()
            .map(|&i| order.iter().map(|&j| fit.covariance[i][j]).collect())
            .collect();
        fit.active_bounds = order.iter().map(|&i| fit.active_bounds[i]).collect();
        use crate::fit::summarize;
        let spectra = keep.spectra();
        let level = model.level;
        let mut counts = summarize(&fitted, data, config, fit, level, max_grid_shift, spectra)?;
        counts.sensitivity = sensitivity.map(|mut s| {
            s.targets = order.iter().map(|&i| s.targets[i].clone()).collect();
            s
        });
        counts.max_pre_origin_fraction = fraction;
        counts
            .parameter_names
            .extend(indices.iter().map(|&i| parameter_names[i].clone()));
        counts.fitted_calibration = Some(result.clone());
        Some(counts)
    } else {
        None
    };
    Ok((result, stats, counts))
}

#[cfg(test)]
pub(crate) fn moderator_columns(
    data: &CountsData,
    config: &CountsConfig,
    reference: &Reference,
    level: usize,
    columns: bool,
) -> (Vec<Vec<f64>>, [[Vec<f64>; 2]; 3]) {
    let plans = group_plans(config).unwrap();
    let sources = Prepared::sources_at(&plans, reference.temperature_k, level).unwrap();
    let mut geometry = reference.geometry();
    geometry[6].upper = geometry[6].upper.powi(2);
    let mut point: Vec<_> = geometry.iter().map(|x| x.initial).collect();
    point[6] = point[6].powi(2);
    let model = CalibrationModel {
        level,
        workers: 3,
        stop: &|| false,
        data,
        config,
        reference,
        geometry,
        plans,
        sources,
        cache: Default::default(),
        layout: Default::default(),
        parameter_names: &[],
    };
    let base = model.prepare(&point).unwrap();
    point.extend(base.fit_start());
    assert!(Arc::ptr_eq(
        model.layout.get().unwrap(),
        model.clone().layout.get().unwrap()
    ));
    let jac = if columns {
        model.derivatives(&point).unwrap()
    } else {
        vec![]
    };
    let pairs = [3, 2, 4].map(|j| {
        [-1e-5, 1e-5].map(|h| {
            let mut probe = point.clone();
            if j == 4 {
                probe[6] = (point[6].sqrt() + h).powi(2);
            } else {
                probe[j + 2] += h;
            }
            let cal = reference.calibration(&probe).unwrap();
            let prepared = Prepared::with_stencil(
                data,
                &cal,
                config,
                level,
                Some(&model.plans),
                Some(&model.sources),
                Some(&base.prepared),
                &|| false,
            )
            .unwrap();
            let rebuilt =
                CountsModel::for_region(data, config, Arc::new(prepared), &|| false).unwrap();
            rebuilt.expected(&probe[8..]).unwrap()
        })
    });
    (jac, pairs)
}
