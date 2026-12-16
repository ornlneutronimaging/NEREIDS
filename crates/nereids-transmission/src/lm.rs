use crate::model::ModelError;
use nereids_core::solver::FitControl;
use nereids_physics::resolution::ResolutionError;

pub(crate) trait Model {
    fn pre_origin_binding(&self, _p: &[f64], _limit: f64) -> Result<bool, ModelError> {
        Ok(false)
    }

    /// Writes one prediction per observation in data order.
    fn predict(&self, parameters: &[f64], values: &mut [f64]) -> Result<(), ModelError>;

    /// Writes the analytic prediction derivatives in observation-major order.
    fn jacobian(&self, parameters: &[f64], derivatives: &mut [f64]) -> Result<(), ModelError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveBound {
    Free,
    Lower,
    Upper,
    Fixed,
}

impl ActiveBound {
    fn at(value: f64, (lower, upper): (f64, f64)) -> Self {
        if lower == upper {
            Self::Fixed
        } else if value == lower {
            Self::Lower
        } else if value == upper {
            Self::Upper
        } else {
            Self::Free
        }
    }

    fn allows_step(self, direction: f64, roundoff: f64) -> bool {
        match self {
            Self::Free => true,
            Self::Lower => direction > roundoff,
            Self::Upper => direction < -roundoff,
            Self::Fixed => false,
        }
    }
}

#[derive(Debug)]
pub(crate) struct LmState {
    pub(crate) parameters: Vec<f64>,
    pub(crate) chi_square: f64,
    pub(crate) iterations: usize,
    pub(crate) active_bounds: Vec<ActiveBound>,
    pub(crate) moving: Vec<usize>,
    pub(crate) cancelled: bool,
    pub(crate) response_error: Option<Box<ResolutionError>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    Statistical,
    StepSize,
}

#[derive(Debug)]
pub(crate) struct LmFit {
    pub(crate) releases: Vec<(usize, Option<Vec<Vec<f64>>>)>,
    pub(crate) undetermined: Vec<usize>,
    pub(crate) termination: Termination,
    pub(crate) state: LmState,
    pub(crate) degrees_of_freedom: usize,
    /// Inverse weighted normal matrix in ascending free-parameter order.
    pub(crate) covariance: Vec<Vec<f64>>,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum LmError {
    #[error("{0}")]
    Model(ModelError),
    #[error("The fit is pressing against the pre-origin limit. {0}")]
    PreOriginLimit(nereids_physics::resolution::ResolutionError),
    #[error("Invalid least-squares observations, starting values or bounds.")]
    InvalidInput,
    #[error("Invalid standard uncertainty at bin {point}.")]
    InvalidSigma { point: usize },
    #[error("Non-finite prediction at bin {point}.")]
    NonFinitePrediction { point: usize },
    #[error("Non-finite derivative for parameter {parameter} at bin {point}.")]
    NonFiniteJacobian { point: usize, parameter: usize },
    #[error("The fit has {included} observations for {free} free parameters.")]
    InsufficientPoints { included: usize, free: usize },
    #[error("The model lost sensitivity to parameter {parameter}.")]
    LostSensitivity { parameter: usize },
    #[error("The free parameters have linearly dependent derivatives.")]
    SingularNormalMatrix,
    #[error("The least-squares fit exceeded the floating-point range.")]
    ArithmeticOverflow,
    #[error("Fit stopped after {} iterations at chi-square {}.", .0.iterations, .0.chi_square)]
    IterationLimit(LmState),
    #[error("No feasible descent at chi-square {}.", .0.chi_square)]
    NoProgress(LmState, Vec<usize>),
}

/// Minimizes weighted squared residuals inside inclusive parameter bounds.
///
/// A missing datum excludes its observation. Included observations require finite values and positive finite standard deviations. Supply one bound pair per feasible starting parameter, using infinities for open ends.
#[cfg(test)]
pub(crate) fn least_squares(
    model: &impl Model,
    data: &[Option<f64>],
    sigma: &[f64],
    start: &[f64],
    bounds: &[(f64, f64)],
) -> Result<LmFit, LmError> {
    solve(model, data, sigma, start, bounds, 500)
}

struct Observation {
    index: usize,
    value: f64,
    sigma: f64,
}

struct Problem<'a, M> {
    model: &'a M,
    points: Vec<Observation>,
    count: usize,
}

impl<M: Model> Problem<'_, M> {
    fn residuals(&self, parameters: &[f64]) -> Result<Vec<f64>, LmError> {
        let mut predictions = vec![f64::NAN; self.count];
        self.model
            .predict(parameters, &mut predictions)
            .map_err(LmError::Model)?;
        self.points
            .iter()
            .map(|p| {
                let prediction = predictions[p.index];
                if !prediction.is_finite() {
                    return Err(LmError::NonFinitePrediction { point: p.index });
                }
                Ok((p.value - prediction) / p.sigma)
            })
            .collect()
    }

    fn linearize(&self, parameters: &[f64], residuals: &[f64]) -> Result<Linearization, LmError> {
        let n = parameters.len();
        let mut derivatives = vec![f64::NAN; self.count * n];
        self.model
            .jacobian(parameters, &mut derivatives)
            .map_err(|error| match error {
                ModelError::Resolution(e @ ResolutionError::PreOrigin { .. }) => {
                    LmError::PreOriginLimit(e)
                }
                e => LmError::Model(e),
            })?;
        let mut columns = Vec::new();
        let mut scales = Vec::new();
        for j in 0..n {
            let mut col = Vec::with_capacity(self.points.len());
            for p in &self.points {
                let derivative = derivatives[p.index * n + j];
                if !derivative.is_finite() {
                    return Err(LmError::NonFiniteJacobian {
                        point: p.index,
                        parameter: j,
                    });
                }
                col.push(derivative / p.sigma);
            }
            let norm = col.iter().fold(0.0_f64, |s, &x| s.hypot(x));
            if !norm.is_finite() {
                return Err(LmError::ArithmeticOverflow);
            }
            let scale = if norm == 0.0 { 1.0 } else { norm };
            for x in &mut col {
                *x /= scale;
            }
            columns.push(col);
            scales.push(norm);
        }
        let gradient = columns.iter().map(|c| dot(c, residuals)).collect();
        Ok(Linearization {
            columns,
            scales,
            gradient,
        })
    }
}

struct Linearization {
    columns: Vec<Vec<f64>>,
    scales: Vec<f64>,
    gradient: Vec<f64>,
}

impl Linearization {
    // Unit-norm columns turn Marquardt diagonal damping into a scalar shift (Moré, 1978).
    fn factor(&self, free: &[usize], damping: f64) -> Result<Vec<Vec<f64>>, LmError> {
        let n = free.len();
        let mut lower = vec![vec![0.0; n]; n];
        for (i, &a) in free.iter().enumerate() {
            for (j, &b) in free[..=i].iter().enumerate() {
                let v =
                    dot(&self.columns[a], &self.columns[b]) - dot(&lower[i][..j], &lower[j][..j]);
                if i == j {
                    let pivot = v + damping;
                    if pivot <= f64::EPSILON * n as f64 {
                        return Err(LmError::SingularNormalMatrix);
                    }
                    lower[i][j] = pivot.sqrt();
                } else {
                    lower[i][j] = v / lower[j][j];
                }
            }
        }
        Ok(lower)
    }

    fn convergence_bounds(
        &self,
        free: &[usize],
        (parameters, trial): (&[f64], &[f64]),
        bounds: &[(f64, f64)],
        predicted: f64,
        gradient_roundoff: &[f64],
        variance: f64,
    ) -> (Option<f64>, Option<f64>) {
        let xtol = f64::EPSILON.sqrt();
        let mut radius = 0.0_f64;
        let mut step = 0.0_f64;
        let mut gradient = 0.0_f64;
        let mut predicted_roundoff = 0.0;
        for &j in free {
            let delta = (trial[j] - parameters[j]) * self.scales[j];
            radius = radius.hypot(xtol * parameters[j] * self.scales[j]);
            step = step.hypot(delta);
            gradient = gradient.hypot(self.gradient[j]);
            predicted_roundoff += 2.0 * delta.abs() * gradient_roundoff[j];
        }
        // One scaled unit is a conditional standard error in the undamped, full-rank system.
        if radius < xtol
            && !free.is_empty()
            && free.iter().all(|&j| {
                let error = self.scales[j].recip();
                error.is_finite()
                    && error > 0.
                    && ActiveBound::at(parameters[j], bounds[j]) == ActiveBound::Free
                    && ActiveBound::at(trial[j], bounds[j]) == ActiveBound::Free
            })
        {
            radius = xtol;
        }
        let statistical = 1e-8 * variance;
        let statistical_passes = predicted.abs() <= statistical
            && (predicted >= 0.0 || -predicted <= predicted_roundoff);
        // For unit-column B and ‖s‖ ≤ R, |2gᵀs − ‖Bs‖²| ≤ 2‖g‖R + nR² since ‖B‖₂ ≤ √n.
        let step_bound = radius * (2.0 * gradient + free.len() as f64 * radius);
        (
            statistical_passes.then_some(statistical),
            (step <= radius && step_bound.is_finite()).then_some(step_bound),
        )
    }

    fn covariance(&self, free: &[usize]) -> Result<Vec<Vec<f64>>, LmError> {
        let factor = self.factor(free, 0.0)?;
        let mut covariance = Vec::new();
        for (i, &a) in free.iter().enumerate() {
            let mut row = vec![0.0; free.len()];
            row[i] = 1.0;
            substitute(&factor, &mut row);
            for (x, &b) in row.iter_mut().zip(free) {
                *x = *x / self.scales[a] / self.scales[b];
                if !x.is_finite() {
                    return Err(LmError::ArithmeticOverflow);
                }
            }
            covariance.push(row);
        }
        Ok(covariance)
    }

    fn trial(
        &self,
        parameters: &[f64],
        bounds: &[(f64, f64)],
        free: &[usize],
        damping: f64,
        residuals: &[f64],
    ) -> Result<(Vec<f64>, f64), LmError> {
        let change_at = |p: &[f64]| {
            let mut change = vec![0.; residuals.len()];
            for &j in free {
                let delta = (p[j] - parameters[j]) * self.scales[j];
                if delta != 0. {
                    for (c, derivative) in change.iter_mut().zip(&self.columns[j]) {
                        *c += delta * derivative;
                    }
                }
            }
            change
        };
        let trial = nereids_core::solver::bounded_quadratic_step(
            parameters,
            bounds,
            free,
            |p, remaining| {
                let factor = self.factor(remaining, damping)?;
                let mut step: Vec<_> = remaining.iter().map(|&j| self.gradient[j]).collect();
                if remaining.len() != free.len() {
                    let change = change_at(p);
                    for (s, &j) in step.iter_mut().zip(remaining) {
                        *s -= dot(&self.columns[j], &change)
                            + damping * (p[j] - parameters[j]) * self.scales[j];
                    }
                }
                substitute(&factor, &mut step);
                for (s, &j) in step.iter_mut().zip(remaining) {
                    *s /= self.scales[j];
                    if !s.is_finite() {
                        return Err(LmError::ArithmeticOverflow);
                    }
                }
                Ok(step)
            },
        )?;
        let change = change_at(&trial);
        let predicted = change
            .iter()
            .zip(residuals)
            .map(|(d, r)| d * (2.0 * r - d))
            .sum();
        Ok((trial, predicted))
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn substitute(lower: &[Vec<f64>], rhs: &mut [f64]) {
    for i in 0..rhs.len() {
        rhs[i] = (rhs[i] - dot(&lower[i][..i], &rhs[..i])) / lower[i][i];
    }
    for i in (0..rhs.len()).rev() {
        let sum: f64 = (i + 1..rhs.len()).map(|j| lower[j][i] * rhs[j]).sum();
        rhs[i] = (rhs[i] - sum) / lower[i][i];
    }
}

fn chi_square(residuals: &[f64]) -> Result<f64, LmError> {
    let value = dot(residuals, residuals);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(LmError::ArithmeticOverflow)
    }
}

struct Trial {
    linear: Option<Linearization>,
    parameters: Vec<f64>,
    residuals: Vec<f64>,
    cost: f64,
    reduction: f64,
    predicted: f64,
}

impl Trial {
    fn termination(
        &self,
        statistical: Option<f64>,
        step_size: Option<f64>,
        roundoff: f64,
    ) -> Option<Termination> {
        let acceptable = |bound: &f64| (-(bound + roundoff)..=roundoff).contains(&self.reduction);
        match (statistical.filter(acceptable), step_size.filter(acceptable)) {
            (Some(t), Some(_)) if t < roundoff => Some(Termination::StepSize),
            (Some(_), _) => Some(Termination::Statistical),
            (_, Some(_)) => Some(Termination::StepSize),
            _ => None,
        }
    }
}

#[cfg(test)]
fn solve(
    model: &impl Model,
    data: &[Option<f64>],
    sigma: &[f64],
    start: &[f64],
    bounds: &[(f64, f64)],
    limit: usize,
) -> Result<LmFit, LmError> {
    solve_controlled(
        model,
        data,
        sigma,
        start,
        bounds,
        &FitControl::new(limit),
        0,
    )
}

pub(crate) fn solve_controlled(
    model: &impl Model,
    data: &[Option<f64>],
    sigma: &[f64],
    start: &[f64],
    bounds: &[(f64, f64)],
    control: &FitControl,
    offset: usize,
) -> Result<LmFit, LmError> {
    let limit = control.max_iterations;
    if data.len() != sigma.len()
        || bounds.len() != start.len()
        || start
            .iter()
            .zip(bounds)
            .any(|(&p, &(lo, hi))| !(p.is_finite() && lo <= p && p <= hi))
    {
        return Err(LmError::InvalidInput);
    }
    let mut points = Vec::new();
    for (index, (&value, &sigma)) in data.iter().zip(sigma).enumerate() {
        if let Some(value) = value {
            if !value.is_finite() {
                return Err(LmError::InvalidInput);
            }
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err(LmError::InvalidSigma { point: index });
            }
            points.push(Observation {
                index,
                value,
                sigma,
            });
        }
    }
    let included = points.len();
    let problem = Problem {
        model,
        points,
        count: data.len(),
    };
    let mut parameters = start.to_vec();
    let mut residuals = problem.residuals(&parameters)?;
    let mut cost = chi_square(&residuals)?;
    let residual_roundoff: Vec<_> = problem
        .points
        .iter()
        .map(|p| (f64::EPSILON * p.value.abs()) / p.sigma)
        .collect();
    let mut damping = 1.0e-3;
    let mut growth = 2.0;
    let mut trial_error = None;
    let size = std::cell::RefCell::new(None);
    let mut cached_linearization = None;
    let mut had_sensitivity = vec![false; start.len()];
    let mut previous = parameters.clone();
    let mut moving = Vec::new();
    'iterations: for iterations in offset..=limit {
        let cancelled = control.report(iterations, cost, &previous, &parameters);
        if previous != parameters {
            size.take();
            moving = previous
                .iter()
                .zip(&parameters)
                .enumerate()
                .filter_map(|(i, (a, b))| (a != b).then_some(i))
                .collect();
            previous.clone_from(&parameters);
        }
        let active_bounds: Vec<_> = parameters
            .iter()
            .zip(bounds)
            .map(|(&p, &b)| ActiveBound::at(p, b))
            .collect();
        let state = |active_bounds| LmState {
            parameters: parameters.clone(),
            chi_square: cost,
            iterations,
            active_bounds,
            moving: moving.clone(),
            cancelled,
            response_error: size.borrow().clone(),
        };
        if cancelled {
            return Err(LmError::IterationLimit(state(active_bounds)));
        }
        let linear = match cached_linearization.take() {
            Some(linear) => linear,
            None => problem.linearize(&parameters, &residuals)?,
        };
        for (seen, &scale) in had_sensitivity.iter_mut().zip(&linear.scales) {
            *seen |= scale != 0.;
        }
        let gradient_roundoff: Vec<f64> = linear
            .columns
            .iter()
            .map(|column| {
                column
                    .iter()
                    .zip(&residual_roundoff)
                    .filter(|(c, _)| **c != 0.0)
                    .map(|(c, e)| c.abs() * e)
                    .sum()
            })
            .collect();
        let mut free: Vec<_> = (0..start.len())
            .filter(|&j| {
                linear.scales[j] > 0.
                    && active_bounds[j].allows_step(linear.gradient[j], gradient_roundoff[j])
            })
            .collect();
        if free.len() > included {
            return Err(LmError::InsufficientPoints {
                included,
                free: free.len(),
            });
        }
        let step = |lambda| linear.trial(&parameters, bounds, &free, lambda, &residuals);
        let dof = included - free.len();
        let variance = if dof == 0 { 1.0 } else { cost / dof as f64 };
        let roundoff: f64 = residual_roundoff
            .iter()
            .zip(&residuals)
            .map(|(e, r)| e * (2.0 * r.abs() + e))
            .sum();
        let remember = |e: &LmError| {
            if let LmError::Model(ModelError::Resolution(
                reason @ ResolutionError::ResponseSize { .. },
            )) = e
            {
                size.replace(Some(Box::new(reason.clone())));
            }
        };
        let gain_ok =
            |reduction: f64, predicted: f64| predicted > 0. && reduction >= 0.1 * predicted;
        let evaluate =
            |(parameters, predicted): (Vec<f64>, f64), damped: bool| -> Result<Trial, LmError> {
                let next = problem.residuals(&parameters).inspect_err(remember)?;
                let next_cost = chi_square(&next)?;
                let reduction = residuals
                    .iter()
                    .zip(&next)
                    .map(|(a, b)| (a - b) * (a + b))
                    .sum();
                // Nocedal and Wright, Algorithm 4.1.
                let enough = if damped {
                    gain_ok(reduction, predicted)
                } else {
                    reduction > roundoff
                };
                let linear = if next_cost < cost && enough && iterations < limit {
                    match problem.linearize(&parameters, &next).inspect_err(remember) {
                        Ok(jac) => Some(jac),
                        Err(LmError::Model(e)) if e.infeasible_pulse() => {
                            return Err(LmError::Model(e));
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                };
                Ok(Trial {
                    linear,
                    parameters,
                    residuals: next,
                    cost: next_cost,
                    reduction,
                    predicted,
                })
            };
        let undamped = step(0.0);
        let singular = matches!(undamped, Err(LmError::SingularNormalMatrix));
        if let Ok((parameters_gn, predicted)) = undamped {
            let (statistical, step_size) = linear.convergence_bounds(
                &free,
                (&parameters, &parameters_gn),
                bounds,
                predicted,
                &gradient_roundoff,
                variance,
            );
            if (statistical.is_some() || step_size.is_some())
                && let Some(trial) = match evaluate((parameters_gn, predicted), false) {
                    Ok(t) => Some(t),
                    Err(e @ LmError::Model(_)) => {
                        trial_error = Some(e);
                        None
                    }
                    Err(_) => None,
                }
            {
                if let Some(termination) = trial.termination(statistical, step_size, roundoff) {
                    for j in 0..start.len() {
                        if linear.scales[j] != 0. {
                            continue;
                        }
                        if matches!(active_bounds[j], ActiveBound::Lower | ActiveBound::Upper) {
                            let h = f64::EPSILON.cbrt() * parameters[j].abs().max(1.);
                            let mut probe = parameters.clone();
                            let sign = if active_bounds[j] == ActiveBound::Lower {
                                1.
                            } else {
                                -1.
                            };
                            probe[j] = (parameters[j] + sign * h).clamp(bounds[j].0, bounds[j].1);
                            if let Ok(inward) = evaluate((probe, 0.), false)
                                && inward.reduction > roundoff
                                && inward.cost < cost
                            {
                                if iterations == limit {
                                    return Err(LmError::IterationLimit(state(active_bounds)));
                                }
                                cached_linearization = inward.linear;
                                parameters = inward.parameters;
                                residuals = inward.residuals;
                                cost = inward.cost;
                                growth = 2.;
                                damping = 1e-3;
                                trial_error = None;
                                continue 'iterations;
                            }
                        } else if had_sensitivity[j] && active_bounds[j] == ActiveBound::Free {
                            let mut probe = parameters.clone();
                            probe[j] = start[j];
                            let sensitivity = match problem.linearize(&probe, &residuals) {
                                Err(LmError::Model(e)) if e.infeasible_pulse() => continue,
                                other => other?.scales[j],
                            };
                            if sensitivity != 0. {
                                return Err(LmError::LostSensitivity { parameter: j });
                            }
                        }
                    }
                    free.retain(|&j| active_bounds[j] == ActiveBound::Free);
                    let covariance = linear.covariance(&free)?;
                    return Ok(LmFit {
                        releases: linear.releases(&free, &active_bounds),
                        undetermined: (0..start.len())
                            .filter(|&j| {
                                linear.scales[j] == 0. && active_bounds[j] == ActiveBound::Free
                            })
                            .collect(),
                        termination,
                        degrees_of_freedom: included
                            .saturating_sub(bounds.iter().filter(|(lo, hi)| lo < hi).count()),
                        state: state(active_bounds),
                        covariance,
                    });
                }
                if trial.cost < cost && trial.reduction > roundoff && iterations < limit {
                    trial_error = None;
                    growth = 2.;
                    cached_linearization = trial.linear;
                    parameters = trial.parameters;
                    residuals = trial.residuals;
                    cost = trial.cost;
                    continue;
                }
            }
        }
        let pressing = |error: &LmError| -> Result<Option<LmError>, LmError> {
            let LmError::Model(ModelError::Resolution(ResolutionError::PreOrigin {
                limit, ..
            })) = error
            else {
                return Ok(None);
            };
            if !model
                .pre_origin_binding(&parameters, *limit)
                .map_err(LmError::Model)?
            {
                return Ok(None);
            }
            let (trial, predicted) = step(0.).or_else(|_| step(1.))?;
            if predicted <= 0. {
                return Ok(None);
            }
            let relative = parameters
                .iter()
                .zip(&trial)
                .map(|(p, t)| (t - p).abs() / p.abs().max(1.))
                .fold(0., f64::max);
            let scale = (1e-5 / relative).min(1.);
            let near: Vec<_> = parameters
                .iter()
                .zip(trial)
                .map(|(p, t)| (t - p).mul_add(scale, *p))
                .collect();
            Ok(match problem.residuals(&near) {
                Err(LmError::Model(ModelError::Resolution(
                    e @ ResolutionError::PreOrigin { .. },
                ))) => Some(LmError::PreOriginLimit(e)),
                Err(LmError::Model(e)) if e.infeasible_pulse() => None,
                Err(e) => return Err(e),
                Ok(_) => None,
            })
        };
        if iterations == limit {
            if let Some(error) = &trial_error
                && let Some(stop) = pressing(error)?
            {
                return Err(stop);
            }
            return Err(LmError::IterationLimit(state(active_bounds)));
        }
        match step(damping).and_then(|s| evaluate(s, true)) {
            Ok(trial) if trial.cost < cost && gain_ok(trial.reduction, trial.predicted) => {
                trial_error = None;
                let gain = trial.reduction / trial.predicted;
                cached_linearization = trial.linear;
                parameters = trial.parameters;
                residuals = trial.residuals;
                cost = trial.cost;
                damping =
                    (damping * (1.0 - (2.0 * gain - 1.0).powi(3)).max(1.0 / 3.0)).max(f64::EPSILON);
                growth = 2.0;
            }
            rejected => {
                // A descending damped step satisfies λ‖s‖² ≤ 2gᵀs, so its predicted gain is at most 4‖g‖²/λ.
                let score_square: f64 = free.iter().map(|&j| linear.gradient[j].powi(2)).sum();
                let exhausted = rejected.is_ok()
                    && growth > 2.
                    && !singular
                    && 4. * score_square / damping <= roundoff.max(f64::EPSILON * cost);
                if let Err(e @ LmError::Model(_)) = rejected {
                    trial_error = Some(e);
                } else if damping >= 1.0 / f64::EPSILON && trial_error.is_none() {
                    if singular {
                        return Err(LmError::SingularNormalMatrix);
                    }
                    if let Err(error) = rejected {
                        return Err(error);
                    }
                }
                if exhausted || damping >= 1.0 / f64::EPSILON {
                    for lambda in [0., (0.25 * damping).min(f64::EPSILON.sqrt())] {
                        let Ok((target, predicted)) = step(lambda) else {
                            continue;
                        };
                        let mut trial_point = target;
                        for _ in 0..20 {
                            if trial_point == parameters {
                                break;
                            }
                            if let Ok(trial) = evaluate((trial_point.clone(), predicted), false)
                                && trial.cost < cost
                                && trial.reduction > roundoff
                            {
                                cached_linearization = trial.linear;
                                parameters = trial.parameters;
                                residuals = trial.residuals;
                                cost = trial.cost;
                                growth = 2.;
                                damping = lambda.max(f64::EPSILON);
                                trial_error = None;
                                continue 'iterations;
                            }
                            for (x, p) in trial_point.iter_mut().zip(&parameters) {
                                *x = x.midpoint(*p);
                            }
                        }
                    }
                    if let Some(error) = trial_error.take() {
                        if let Some(stop) = pressing(&error)? {
                            return Err(stop);
                        }
                        if !matches!(&error, LmError::Model(e) if e.infeasible_pulse()) {
                            return Err(error);
                        }
                    }
                    let insensitive = (0..parameters.len())
                        .filter(|&j| {
                            linear.scales[j] == 0. && active_bounds[j] != ActiveBound::Fixed
                        })
                        .collect();
                    return Err(LmError::NoProgress(state(active_bounds), insensitive));
                }
                damping = (damping * growth).min(1.0 / f64::EPSILON);
                growth *= 2.0;
                cached_linearization = Some(linear);
            }
        }
    }
    unreachable!()
}

#[cfg(test)]
mod nist;
mod release;
#[cfg(test)]
mod tests;
