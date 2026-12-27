use crate::lm::{LmError, LmState, solve_controlled};
use crate::model::{SharedLevels, TransmissionModel};
use crate::{Layout, Parameter, Role};
pub use nereids_core::solver::FitControl;
use nereids_core::solver::TEMPERATURE_GAIN;
use nereids_core::units::EnergyScale;
use nereids_endf::resonance::ResonanceData;
use nereids_physics::calibration::{CalibrationStatistics, FitStatistic};
use nereids_physics::resolution::ResolutionError::Cancelled;
use std::sync::{Arc, Mutex};

pub use crate::lm::{ActiveBound, Termination};
pub use crate::model::ModelError;
pub use nereids_physics::calibration::{Calibration, CalibrationBound, CalibrationRole};

mod error;
mod support;
pub use error::{LastIterate, TransmissionError};
pub use support::{predict_at_level, predict_transmission_at_level, replay_with_support};

pub struct TransmissionConfig<'a> {
    /// Maximum fraction of a flat-flux bin originating before zero flight time.
    pub pre_origin_limit: f64,
    /// Isotopes and atom fractions within each density group.
    pub groups: &'a [Vec<(&'a ResonanceData, f64)>],
    pub layout: Layout,
}

impl<'a> TransmissionConfig<'a> {
    /// Configure a fit allowing up to one part per million of a bin's response before the time origin.
    pub fn new(groups: &'a [Vec<(&'a ResonanceData, f64)>], layout: Layout) -> Self {
        Self {
            pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
            groups,
            layout,
        }
    }
}

/// Transmission observations and their standard uncertainties.
///
/// Uncertainties estimated from observed Poisson counts can bias fitted densities upward by order √(bins / open counts per bin) standard errors. Joint sample and open count fits avoid this weighting bias in low-count maps and averages over many pixels.
pub struct TransmissionData<'a> {
    pub times_us: &'a [f64],
    /// Measured time-bin edges in microseconds, in observation order.
    pub bin_edges_us: Option<&'a [f64]>,
    /// Incident rate versus unbroadened detector-clock time (µs), linearly interpolated with constant endpoints.
    pub incident_flux: Option<&'a [(f64, f64)]>,
    pub transmission: &'a [f64],
    pub sigma: &'a [f64],
    /// True excludes the observation from the fit.
    pub excluded: Option<&'a [bool]>,
}

#[derive(Debug)]
pub struct Estimate {
    pub role: Role,
    pub name: String,
    pub value: f64,
    pub bound: ActiveBound,
    pub standard_error: Option<f64>,
}

#[derive(Debug)]
pub struct TransmissionFit {
    /// Local distance in standard errors when the search exhausted its steps.
    pub remaining_se: Option<f64>,
    pub region_warning: Option<&'static str>,
    pub max_pre_origin_fraction: f64,
    pub minimum_energy_ev: f64,
    pub undetermined: Vec<Role>,
    pub dropped_infinite_sigma: usize,
    pub bin_averaged: bool,
    pub refinement_level: usize,
    pub max_grid_shift: Option<f64>,
    pub termination: Termination,
    pub reference_energy_ev: f64,
    pub predicted: Vec<f64>,
    pub parameters: Vec<Estimate>,
    /// Unscaled covariance in parameter order over entries with a standard error.
    pub covariance: Vec<Vec<f64>>,
    pub chi_square: f64,
    pub degrees_of_freedom: usize,
    pub iterations: usize,
}

struct Prepared<'a> {
    variance: Vec<usize>,
    reference_energy_ev: f64,
    segments: Vec<(std::ops::Range<usize>, TransmissionModel<'a>)>,
    bins: usize,
    entries: Vec<(Role, Parameter)>,
    names: Vec<String>,
    start: Vec<f64>,
    bounds: Vec<(f64, f64)>,
    lines: Option<Vec<LineCoverage>>,
}

struct LineCoverage {
    at_point: bool,
    from_previous: bool,
}

#[cfg(test)]
thread_local! { static PREPARED_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

impl<'a> Prepared<'a> {
    fn at_level(
        data: &TransmissionData<'_>,
        config: &TransmissionConfig<'a>,
        level: usize,
        excluded: Option<&[bool]>,
        previous: Option<&Self>,
        cache: &SharedLevels<'a>,
    ) -> Result<Self, TransmissionError> {
        #[cfg(test)]
        PREPARED_BUILDS.set(PREPARED_BUILDS.get() + 1);
        let layout = &config.layout;
        let (times, edges) = (data.times_us, data.bin_edges_us);
        if edges.is_some_and(|e| e.len() != times.len() + 1)
            || excluded.is_some_and(|m| m.len() != times.len())
        {
            return Err(TransmissionError::InvalidInput);
        }
        let mut segments: Vec<(std::ops::Range<usize>, TransmissionModel)> = Vec::new();
        let mut i = 0;
        while i < times.len() {
            if excluded.is_some_and(|m| m[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < times.len() && !excluded.is_some_and(|m| m[i]) {
                i += 1;
            }
            let model = TransmissionModel::with_plans(
                &times[start..i],
                config.groups,
                layout.clone(),
                (level, &cache[level], segments.len()),
                edges.map(|e| &e[start..=i]),
                data.incident_flux,
                config.pre_origin_limit,
                previous
                    .and_then(|p| p.segments.first())
                    .or_else(|| segments.first())
                    .map(|(_, m)| &m.plans),
            )?;
            segments.push((start..i, model));
        }
        let free = layout.free_parameters();
        let variance: Vec<_> = free
            .iter()
            .enumerate()
            .filter_map(|(j, (role, x, _))| {
                let squared = match layout.instrument {
                    crate::Instrument::Moderator(_) => {
                        matches!(role, Role::Resolution(4 | 5)) && *x > 0.
                    }
                    crate::Instrument::Gaussian(_) => {
                        edges.is_none() && matches!(role, Role::Resolution(0 | 1)) && *x == 0.
                    }
                    _ => false,
                };
                squared.then_some(j)
            })
            .collect();
        for (_, model) in &mut segments {
            model.use_variances(&variance);
        }
        let (start, bounds) = free
            .into_iter()
            .enumerate()
            .map(|(j, (_, x, (lo, hi)))| {
                (
                    x,
                    if variance.contains(&j) {
                        (lo.max(0.).powi(2), hi.powi(2))
                    } else {
                        (lo, hi)
                    },
                )
            })
            .unzip();
        if layout.densities.len() != config.groups.len() {
            return Err(TransmissionError::InvalidInput);
        }
        let entries = layout.entries();
        Ok(Self {
            variance,
            segments,
            bins: times.len(),
            reference_energy_ev: layout.normalization.reference_ev,
            names: entries
                .iter()
                .map(|(role, _)| role.label(&layout.instrument, config.groups))
                .collect(),
            entries,
            start,
            bounds,
            lines: estimates::line_coverage(times, edges, config),
        })
    }

    fn evaluate(&self, p: &[f64], derivatives: bool) -> Result<Vec<f64>, ModelError> {
        let width = if derivatives { p.len() } else { 1 };
        let mut output = vec![f64::NAN; self.bins * width];
        for (range, model) in &self.segments {
            let values = if derivatives {
                model.jacobian(p)?
            } else {
                model.predict(p)?
            };
            output[range.start * width..range.end * width].copy_from_slice(&values);
        }
        Ok(output)
    }

    fn validate(&self, data: &TransmissionData<'_>) -> Result<(), TransmissionError> {
        let len = data.times_us.len();
        if data.transmission.len() != len
            || data.sigma.len() != len
            || data.excluded.is_some_and(|m| m.len() != len)
        {
            return Err(TransmissionError::InvalidInput);
        }
        let mut count = 0;
        let mut resonance = self.lines.is_none();
        let mut previous_included = false;
        let mut positive = false;
        for i in 0..len {
            if data.excluded.is_some_and(|m| m[i]) {
                previous_included = false;
                continue;
            }
            if !data.transmission[i].is_finite() {
                return Err(TransmissionError::InvalidInput);
            }
            if !(data.sigma[i].is_finite() && data.sigma[i] > 0.) {
                return Err(TransmissionError::InvalidSigma { point: i });
            }
            positive |= data.transmission[i] > 0.;
            count += 1;
            if let Some(lines) = &self.lines {
                resonance |= lines[i].at_point || (previous_included && lines[i].from_previous);
            }
            previous_included = true;
        }
        if count == 0 && !self.start.is_empty() {
            return Err(TransmissionError::InsufficientPoints {
                included: count,
                free: self.start.len(),
            });
        }
        if !resonance {
            return Err(TransmissionError::NoResonance);
        }
        if count == 0 {
            return Err(TransmissionError::InvalidInput);
        }
        if !positive && self.unbounded_at_zero() {
            return Err(TransmissionError::NoPositiveTransmission);
        }
        Ok(())
    }

    fn error(&self, error: LmError, level: usize) -> TransmissionError {
        let free_name = |j| {
            self.entries
                .iter()
                .zip(&self.names)
                .filter(|((_, p), _)| matches!(p, Parameter::Free { .. }))
                .nth(j)
                .unwrap()
                .1
                .clone()
        };
        let last = |s: LmState, insensitive: Vec<usize>| LastIterate {
            refinement_level: level,
            parameters: self.estimates(&s, &[], &[]),
            insensitive: insensitive.into_iter().map(free_name).collect(),
            moving: s.moving.iter().copied().map(free_name).collect(),
            cancelled: s.cancelled,
            response_error: s.response_error,
            chi_square: s.chi_square,
            iterations: s.iterations,
        };
        match error {
            LmError::LostSensitivity { parameter } => TransmissionError::LostSensitivity {
                role: free_name(parameter),
            },
            LmError::Model(e) => e.into(),
            LmError::PreOriginLimit(e) => TransmissionError::PreOriginLimit(e),
            LmError::InvalidInput => TransmissionError::InvalidInput,
            LmError::InvalidSigma { point } => TransmissionError::InvalidSigma { point },
            LmError::NonFinitePrediction { point } => {
                TransmissionError::NonFinitePrediction { point }
            }
            LmError::NonFiniteJacobian { point, parameter } => {
                TransmissionError::NonFiniteJacobian {
                    point,
                    role: free_name(parameter),
                }
            }
            LmError::InsufficientPoints { included, free } => {
                TransmissionError::InsufficientPoints { included, free }
            }
            LmError::SingularNormalMatrix => TransmissionError::SingularNormalMatrix,
            LmError::ArithmeticOverflow => TransmissionError::ArithmeticOverflow,
            LmError::IterationLimit(s) => TransmissionError::IterationLimit(last(s, vec![])),
            LmError::NoProgress(s, insensitive) => {
                TransmissionError::NoProgress(last(s, insensitive))
            }
        }
    }

    fn solve(
        &self,
        data: &TransmissionData<'_>,
        start: &[f64],
        fine: &Self,
        level: usize,
        control: &FitControl,
        offset: usize,
    ) -> Result<(TransmissionFit, f64), TransmissionError> {
        let y: Vec<_> = data
            .transmission
            .iter()
            .enumerate()
            .map(|(i, &x)| (!data.excluded.is_some_and(|m| m[i])).then_some(x))
            .collect();
        let mut start = start.to_vec();
        for &j in &self.variance {
            start[j] = start[j].powi(2);
        }
        let mut fit = solve_controlled(self, &y, data.sigma, &start, &self.bounds, control, offset)
            .map_err(|e| self.error(e, level))?;
        let p = &fit.state.parameters;
        let predicted = self.evaluate(p, false).map_err(TransmissionError::from)?;
        let finer = fine.evaluate(p, false).map_err(TransmissionError::from)?;
        let free: Vec<_> = fit
            .state
            .active_bounds
            .iter()
            .enumerate()
            .filter_map(|(j, &b)| {
                (b == ActiveBound::Free && !fit.undetermined.contains(&j)).then_some(j)
            })
            .collect();
        let noise = if control.relative_weights && fit.degrees_of_freedom > 0 {
            (fit.state.chi_square / fit.degrees_of_freedom as f64).sqrt()
        } else {
            1.
        };
        let mut max_grid_shift: f64 = y
            .iter()
            .enumerate()
            .filter(|(_, obs)| obs.is_some())
            .map(|(i, _)| (finer[i] - predicted[i]).abs() / (data.sigma[i] * noise).max(1e-4))
            .fold(0., f64::max);
        if !free.is_empty()
            && y.iter()
                .enumerate()
                .any(|(i, y)| y.is_some() && finer[i] != predicted[i])
        {
            let jacobian = self.evaluate(p, true).map_err(TransmissionError::from)?;
            let mut score = vec![0.; free.len()];
            for (i, row) in jacobian
                .chunks_exact(p.len())
                .enumerate()
                .filter(|(i, _)| y[*i].is_some())
            {
                let delta = (finer[i] - predicted[i]) / data.sigma[i];
                for (s, &j) in score.iter_mut().zip(&free) {
                    *s += (row[j] / data.sigma[i]) * delta;
                }
            }
            for (i, row) in fit.covariance.iter().enumerate() {
                let shift = row
                    .iter()
                    .zip(&score)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    .abs()
                    / row[i].sqrt();
                if !shift.is_finite() {
                    return Err(TransmissionError::ArithmeticOverflow);
                }
                max_grid_shift = max_grid_shift.max(if noise > 0. { shift / noise } else { 0. });
            }
        }
        for (row, &i) in fit.covariance.iter_mut().zip(&free) {
            for (v, &j) in row.iter_mut().zip(&free) {
                if self.variance.contains(&i) {
                    *v /= 2. * p[i].sqrt();
                }
                if self.variance.contains(&j) {
                    *v /= 2. * p[j].sqrt();
                }
            }
        }
        let parameters = self.estimates(&fit.state, &fit.covariance, &fit.undetermined);
        let mut max_pre_origin_fraction = 0.0_f64;
        let mut minimum_energy_ev = f64::INFINITY;
        for (range, model) in &self.segments {
            let mask = data.excluded.map(|m| &m[range.clone()]);
            let (fraction, minimum) = model.support(p, mask)?;
            max_pre_origin_fraction = max_pre_origin_fraction.max(fraction);
            minimum_energy_ev = minimum_energy_ev.min(minimum);
        }
        let result = TransmissionFit {
            remaining_se: fit.remaining_se,
            region_warning: None,
            max_pre_origin_fraction,
            minimum_energy_ev,
            undetermined: self
                .entries
                .iter()
                .filter(|(_, p)| matches!(p, Parameter::Free { .. }))
                .enumerate()
                .filter_map(|(j, (role, _))| fit.undetermined.contains(&j).then_some(*role))
                .collect(),
            dropped_infinite_sigma: 0,
            bin_averaged: data.bin_edges_us.is_some(),
            refinement_level: level,
            max_grid_shift: (!free.is_empty() || max_grid_shift > 0.1).then_some(max_grid_shift),
            termination: fit.termination,
            reference_energy_ev: self.reference_energy_ev,
            predicted,
            parameters,
            covariance: fit.covariance,
            chi_square: fit.state.chi_square,
            iterations: fit.state.iterations,
            degrees_of_freedom: fit.degrees_of_freedom,
        };
        Ok((result, noise))
    }
}

impl crate::lm::Model for Prepared<'_> {
    fn pre_origin_binding(&self, p: &[f64], limit: f64) -> Result<bool, ModelError> {
        for (_, model) in &self.segments {
            if model.support(p, None)?.0 >= limit * (1. - f64::EPSILON.sqrt()) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn predict(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
        out.copy_from_slice(&self.evaluate(p, false)?);
        Ok(())
    }
    fn jacobian(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
        out.copy_from_slice(&self.evaluate(p, true)?);
        Ok(())
    }
}

fn checked_fit<'a>(
    data: &TransmissionData<'_>,
    config: &TransmissionConfig<'a>,
    levels: &Mutex<Vec<Arc<Prepared<'a>>>>,
    cache: &SharedLevels<'a>,
    domain_excluded: Option<&[bool]>,
    control: &FitControl,
) -> Result<TransmissionFit, TransmissionError> {
    let mut coarse = crate::lock(levels, control.stop)?[0].clone();
    coarse.validate(data)?;
    let mut start = coarse.start.clone();
    let mut level = 0;
    let mut offset = 0;
    loop {
        let fine = {
            let mut levels = crate::lock(levels, control.stop)?;
            if levels.len() == level + 1 {
                let next = Prepared::at_level(
                    data,
                    config,
                    level + 1,
                    domain_excluded,
                    Some(&levels[0]),
                    cache,
                )?;
                levels.push(Arc::new(next));
            }
            levels[level + 1].clone()
        };
        let (fit, noise) = coarse.solve(data, &start, &fine, level, control, offset)?;
        offset = fit.iterations;
        if fit.grid_resolved(!start.is_empty()) {
            if offset < control.max_iterations
                && let Some(seed) = fit.retry_start(&coarse, noise)
            {
                match coarse.solve(data, &seed, &fine, level, control, offset) {
                    Ok((other, _))
                        if other.termination != Termination::Roundoff
                            && other.grid_resolved(!start.is_empty())
                            && fit.chi_square - other.chi_square > TEMPERATURE_GAIN =>
                    {
                        return Ok(other);
                    }
                    Err(e @ TransmissionError::Model(ModelError::Resolution(Cancelled))) => {
                        return Err(e);
                    }
                    Err(TransmissionError::IterationLimit(s)) if s.cancelled => {
                        return Err(TransmissionError::IterationLimit(s));
                    }
                    _ => {}
                }
            }
            return Ok(fit);
        }
        coarse = fine;
        if level == 5 {
            return Err(TransmissionError::GridNotConverged {
                level,
                max_grid_shift: fit.max_grid_shift,
            });
        }
        level += 1;
        start = fit
            .parameters
            .iter()
            .filter(|p| p.bound != ActiveBound::Fixed)
            .map(|p| p.value)
            .collect();
    }
}

pub fn fit_transmission(
    data: &TransmissionData<'_>,
    config: &TransmissionConfig<'_>,
) -> Result<TransmissionFit, TransmissionError> {
    fit_transmission_with_control(data, config, &FitControl::new(500))
}

fn controlled_levels(stop: &(dyn Fn() -> bool + Sync)) -> SharedLevels<'_> {
    let mut cache = SharedLevels::default();
    for level in &mut cache {
        level.stop = Some(stop);
    }
    cache
}
pub fn fit_transmission_with_control(
    data: &TransmissionData<'_>,
    config: &TransmissionConfig<'_>,
    control: &FitControl,
) -> Result<TransmissionFit, TransmissionError> {
    if data
        .bin_edges_us
        .is_some_and(|e| e.len() != data.times_us.len() + 1)
    {
        return Err(TransmissionError::InvalidInput);
    }
    crate::model::validate_axis(data.times_us, data.bin_edges_us)?;
    let cache = controlled_levels(control.stop);
    fit_cached(data, config, &Mutex::default(), &cache, None, control)
}

fn fit_cached<'a>(
    data: &TransmissionData<'_>,
    config: &TransmissionConfig<'a>,
    levels: &Mutex<Vec<Arc<Prepared<'a>>>>,
    cache: &SharedLevels<'a>,
    shared_domain: Option<&[bool]>,
    control: &FitControl,
) -> Result<TransmissionFit, TransmissionError> {
    let n = data.times_us.len();
    if data.sigma.len() != n
        || data.transmission.len() != n
        || data.excluded.is_some_and(|m| m.len() != n)
    {
        return Err(TransmissionError::InvalidInput);
    }
    let mut dropped = 0;
    let mask: Vec<_> = (0..n)
        .map(|i| {
            let excluded = data.excluded.is_some_and(|m| m[i]);
            let infinite = data.sigma[i] == f64::INFINITY;
            dropped += usize::from(infinite && !excluded);
            excluded || infinite
        })
        .collect();
    let domain_excluded = Some(shared_domain.unwrap_or(&mask));
    let data = &TransmissionData {
        excluded: Some(&mask),
        ..*data
    };
    {
        let mut levels = crate::lock(levels, control.stop)?;
        if levels.is_empty() {
            levels.push(Arc::new(Prepared::at_level(
                data,
                config,
                0,
                domain_excluded,
                None,
                cache,
            )?));
        }
    }
    let mut fit = checked_fit(data, config, levels, cache, domain_excluded, control)?;
    for (prediction, exclude) in fit.predicted.iter_mut().zip(mask) {
        if exclude {
            *prediction = f64::NAN;
        }
    }
    fit.dropped_infinite_sigma = dropped;
    Ok(fit)
}

mod estimates;
mod map;
pub use map::{
    PixelAxis, Progress, RegionNuisance, RegionSpectrum, TransmissionCube, TransmissionMap,
    map_transmission, map_transmission_with_control, map_transmission_with_region,
    visit_transmission_map, visit_transmission_pixels, visit_transmission_pixels_with_spectrum,
};

pub struct Reference<'a> {
    /// Known areal densities in configuration group order, in atoms per barn.
    pub densities: &'a [f64],
    /// Free-gas effective temperature in kelvin.
    pub temperature_k: f64,
}

pub fn predict_transmission(
    times_us: &[f64],
    config: &TransmissionConfig<'_>,
) -> Result<Vec<f64>, TransmissionError> {
    predict_sampled_transmission(times_us, None, None, config)
}

pub fn predict_sampled_transmission(
    times_us: &[f64],
    bin_edges_us: Option<&[f64]>,
    incident_flux: Option<&[(f64, f64)]>,
    config: &TransmissionConfig<'_>,
) -> Result<Vec<f64>, TransmissionError> {
    predict_transmission_at_level(times_us, bin_edges_us, incident_flux, config, 0)
}

/// Evaluates the sampled transmission and the lowest retained energy in eV.
pub fn predict_with_support(
    times_us: &[f64],
    bin_edges_us: Option<&[f64]>,
    incident_flux: Option<&[(f64, f64)]>,
    config: &TransmissionConfig<'_>,
    level: usize,
) -> Result<(Vec<f64>, f64), TransmissionError> {
    if level > 5 {
        return Err(TransmissionError::InvalidInput);
    }
    let model = TransmissionModel::with_plans(
        times_us,
        config.groups,
        config.layout.clone(),
        (level, &Default::default(), 0),
        bin_edges_us,
        incident_flux,
        config.pre_origin_limit,
        None,
    )?;
    let free = config.layout.free_parameters();
    let start: Vec<_> = free.iter().map(|x| x.1).collect();
    Ok((model.predict(&start)?, model.support(&start, None)?.1))
}

pub fn calibrate_transmission(
    data: &TransmissionData<'_>,
    reference: &Reference<'_>,
    config: &TransmissionConfig<'_>,
) -> Result<(Calibration, CalibrationStatistics), TransmissionError> {
    calibrate_transmission_with_control(data, reference, config, &FitControl::new(500))
}

pub fn calibrate_transmission_with_control(
    data: &TransmissionData<'_>,
    reference: &Reference<'_>,
    config: &TransmissionConfig<'_>,
    control: &FitControl,
) -> Result<(Calibration, CalibrationStatistics), TransmissionError> {
    let mut layout = config.layout.clone();
    let total: f64 = reference.densities.iter().sum();
    if !total.is_finite()
        || total <= 0.
        || reference.densities.len() != config.groups.len()
        || !reference.temperature_k.is_finite()
        || reference.temperature_k < 0.
        || reference
            .densities
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
        || !layout.free_parameters().iter().any(|(role, _, _)| {
            matches!(
                role,
                Role::TimeZero | Role::FlightPath | Role::Resolution(_)
            )
        })
    {
        return Err(TransmissionError::InvalidReference);
    }
    layout.densities = reference
        .densities
        .iter()
        .copied()
        .map(Parameter::Fixed)
        .collect();
    layout.temperature_k = Parameter::Fixed(reference.temperature_k);
    let fit = fit_transmission_with_control(
        data,
        &TransmissionConfig {
            pre_origin_limit: config.pre_origin_limit,
            groups: config.groups,
            layout,
        },
        control,
    )?;
    let mut scale = EnergyScale::nominal(config.layout.path_m.value());
    let mut widths = Vec::new();
    for p in &fit.parameters {
        match p.role {
            Role::TimeZero => scale.t0_us = p.value,
            Role::FlightPath => scale.flight_path_m = p.value,
            Role::Resolution(_) => widths.push(p.value),
            _ => {}
        }
    }
    let resolution = config
        .layout
        .instrument
        .build(&widths, scale.flight_path_m)
        .map_err(TransmissionError::from)?;
    let mut result = Calibration::new(scale, resolution);
    use CalibrationRole::*;
    let widths = config.layout.instrument.roles();
    let mut free_column = 0;
    let mut indices = Vec::new();
    for p in &fit.parameters {
        let index = p.standard_error.map(|_| {
            let col = free_column;
            free_column += 1;
            col
        });
        if p.bound == ActiveBound::Fixed {
            continue;
        }
        let role = match p.role {
            Role::TimeZero => TimeZero,
            Role::FlightPath => FlightPath,
            Role::Resolution(i) => widths[i],
            _ => continue,
        };
        result.covariance_roles.push(role);
        result.values.push(p.value);
        result.active_bounds.push(match p.bound {
            _ if fit.undetermined.contains(&p.role) => Some(CalibrationBound::Undetermined),
            ActiveBound::Lower => Some(CalibrationBound::Lower),
            ActiveBound::Upper => Some(CalibrationBound::Upper),
            _ => None,
        });
        indices.push(index);
    }
    result.covariance = indices
        .iter()
        .map(|&i| {
            indices
                .iter()
                .map(|&j| Some(fit.covariance[i?][j?]))
                .collect()
        })
        .collect();
    Ok((
        result,
        CalibrationStatistics {
            opaque_floor: false,
            remaining_se: fit.remaining_se,
            bound_parameters: fit.bound_parameters().map(str::to_owned).collect(),
            uniform_fallback_bins: 0,
            max_pre_origin_fraction: fit.max_pre_origin_fraction,
            minimum_energy_ev: fit.minimum_energy_ev,
            threads_used: 1,
            statistic: FitStatistic::ChiSquare(fit.chi_square),
            degrees_of_freedom: fit.degrees_of_freedom,
            termination: match fit.termination {
                Termination::Statistical => "statistical",
                Termination::StepSize => "step_size",
                Termination::Roundoff => "roundoff",
            },
            iterations: fit.iterations,
            refinement_level: fit.refinement_level,
            max_grid_shift: fit.max_grid_shift,
            reference_energy_ev: fit.reference_energy_ev,
        },
    ))
}

#[cfg(test)]
mod tests;
