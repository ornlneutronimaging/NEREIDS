use crate::CountsError;
use nereids_core::solver::FitControl;
use nereids_physics::resolution::ResolutionError;
mod fallback;
mod linear;
mod release;
mod shape;
pub(crate) use shape::check_shape;
mod trust;

use linear::Cholesky;

pub(crate) trait PoissonModel {
    fn trust_region(&self) -> bool {
        false
    }
    fn has_background(&self) -> bool {
        false
    }
    fn bins(&self, counts: &[Option<u64>]) -> usize {
        counts.iter().flatten().count()
    }
    fn singular_information(&self, _columns: &[usize]) -> PoissonError {
        PoissonError::SingularInformation
    }
    fn expected(&self, parameters: &[f64]) -> Result<Vec<f64>, PoissonError>;
    /// Returns one row of partial derivatives per bin, in parameter order.
    fn jacobian(&self, parameters: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveBound {
    Lower,
    Upper,
    Both,
}

#[derive(Debug, PartialEq)]
pub(crate) struct PoissonFit {
    pub remaining_se: Option<f64>,
    pub(crate) releases: Vec<(usize, Option<Vec<Vec<f64>>>)>,
    pub(crate) termination: Option<crate::CountsTermination>,
    pub(crate) response_error: Option<Box<nereids_physics::resolution::ResolutionError>>,
    pub(crate) last_invalid: Option<Box<crate::CountsError>>,
    pub(crate) parameters: Vec<f64>,
    pub(crate) half_deviance: f64,
    pub(crate) degrees_of_freedom: usize,
    /// Entries involving a held parameter are absent.
    pub(crate) covariance: Vec<Vec<Option<f64>>>,
    pub(crate) iterations: usize,
    pub(crate) moving: Vec<usize>,
    pub(crate) insensitive: Vec<usize>,
    pub(crate) cancelled: bool,
    pub(crate) active_bounds: Vec<Option<ActiveBound>>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum PoissonError {
    Model(crate::CountsError),
    InvalidDimensions,
    InvalidParameter(usize),
    InvalidExpected(usize),
    Overflow {
        bin: usize,
        parameter: usize,
        quantity: &'static str,
        value: f64,
    },
    NonFiniteJacobian {
        bin: usize,
        parameter: usize,
    },
    InsufficientBins {
        included: usize,
        free: usize,
    },
    NoCounts,
    SingularInformation,
    NumericalRange,
    NoProgress(PoissonFit),
    IterationLimit(PoissonFit),
}

impl std::fmt::Display for PoissonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(e) => e.fmt(f),
            Self::InvalidDimensions => f.write_str("incompatible model or parameter dimensions"),
            Self::InvalidParameter(i) => write!(f, "invalid start or bounds for parameter {i}"),
            Self::InvalidExpected(i) => write!(f, "invalid expected count in bin {i}"),
            Self::NonFiniteJacobian { bin, parameter } => write!(
                f,
                "non-finite derivative for bin {bin}, parameter {parameter}"
            ),
            Self::Overflow {
                bin,
                parameter,
                quantity,
                value,
            } => write!(
                f,
                "{quantity} for parameter {parameter} reached {value} at bin {bin}"
            ),
            Self::InsufficientBins { included, free } => {
                write!(f, "{included} bins for {free} free parameters")
            }
            Self::NoCounts => f.write_str("no positive observation in the included bins"),
            Self::SingularInformation => f.write_str("singular Fisher information"),
            Self::NumericalRange => f.write_str("value outside floating-point range"),
            Self::NoProgress(fit) => {
                write!(f, "No feasible descent after {} steps.", fit.iterations)
            }
            Self::IterationLimit(fit) => {
                write!(f, "iteration limit reached after {} steps", fit.iterations)
            }
        }
    }
}

impl std::error::Error for PoissonError {}

pub(crate) fn bin_deviance(y: f64, mu: f64) -> f64 {
    if y == 0.0 {
        return mu;
    }
    let t = (mu - y) / y;
    if t.abs() < 1e-4 {
        y * t * t * (0.5 + t * (-1.0 / 3.0 + t * (0.25 - t / 5.0)))
    } else if t > -0.5 {
        y * (t - t.ln_1p())
    } else {
        mu - y + y * (y.ln() - mu.ln())
    }
}

/// Sums the Poisson half deviance over the included bins.
///
/// Each absent observation excludes its bin. Zero counts contribute the expected count.
pub(crate) fn half_deviance(
    observed: &[Option<u64>],
    expected: &[f64],
) -> Result<f64, PoissonError> {
    if expected.len() != observed.len() {
        return Err(PoissonError::InvalidDimensions);
    }
    let mut total = 0.0;
    for (i, (&y, &mu)) in observed.iter().zip(expected).enumerate() {
        if let Some(y) = y {
            if !mu.is_finite() || mu < 0.0 || (mu == 0.0 && y > 0) {
                return Err(PoissonError::InvalidExpected(i));
            }
            total += bin_deviance(y as f64, mu);
        }
    }
    if total.is_finite() {
        Ok(total)
    } else {
        Err(PoissonError::NumericalRange)
    }
}

type Bounds = [(f64, f64)];

const SCORE_TOLERANCE: f64 = 1e-4;
const GAIN_ROUNDOFF: f64 = 64. * f64::EPSILON;

fn bound_at(value: f64, (lower, upper): (f64, f64)) -> Option<ActiveBound> {
    match (value == lower, value == upper) {
        (true, true) => Some(ActiveBound::Both),
        (true, false) => Some(ActiveBound::Lower),
        (false, true) => Some(ActiveBound::Upper),
        _ => None,
    }
}

const BISECTIONS: usize = 12;

fn feasible_trial(
    model: &impl PoissonModel,
    p: &[f64],
    trial: &mut [f64],
) -> Result<(Vec<f64>, Option<ResolutionError>), PoissonError> {
    let mut reason = match model.expected(trial) {
        Err(PoissonError::Model(CountsError::Resolution(
            e @ ResolutionError::PreOrigin { .. },
        ))) => e,
        result => return result.map(|mu| (mu, None)),
    };
    let end = trial.to_vec();
    let length = p
        .iter()
        .zip(&end)
        .map(|(x, y)| (y - x).abs() / x.abs().max(1.))
        .fold(0., f64::max);
    let mut high = 1.;
    let mut low = f64::EPSILON.sqrt() / length;
    if low >= high {
        return Err(PoissonError::Model(CountsError::PreOriginLimit(reason)));
    }
    let point = |trial: &mut [f64], fraction: f64| {
        for ((x, start), finish) in trial.iter_mut().zip(p).zip(&end) {
            *x = start + fraction * (finish - start);
        }
    };
    point(trial, low);
    let mut feasible = match model.expected(trial) {
        Err(PoissonError::Model(CountsError::Resolution(
            e @ ResolutionError::PreOrigin { .. },
        ))) => return Err(PoissonError::Model(CountsError::PreOriginLimit(e))),
        other => other?,
    };
    // Bisect log length to resolve boundaries many orders below the proposed step.
    for _ in 1..BISECTIONS {
        let fraction = (low * high).sqrt();
        point(trial, fraction);
        match model.expected(trial) {
            Ok(mu) => {
                low = fraction;
                feasible = mu;
            }
            Err(PoissonError::Model(CountsError::Resolution(
                e @ ResolutionError::PreOrigin { .. },
            ))) => {
                high = fraction;
                reason = e;
            }
            Err(e) => return Err(e),
        }
    }
    point(trial, low);
    Ok((feasible, Some(reason)))
}

fn negligible_gain(gain: f64, deviance: f64) -> bool {
    gain <= (GAIN_ROUNDOFF * deviance).max(0.5 * SCORE_TOLERANCE.powi(2))
}

enum Step {
    NoDescent {
        invalid: Option<Box<crate::CountsError>>,
        size: Option<Box<nereids_physics::resolution::ResolutionError>>,
    },
    Stationary,
    Accepted {
        constrained: bool,
        parameters: Vec<f64>,
        deviance: f64,
        scoring: Scoring,
    },
}

fn active_bounds(parameters: &[f64], bounds: &Bounds) -> Vec<Option<ActiveBound>> {
    parameters
        .iter()
        .zip(bounds)
        .map(|(&p, &b)| bound_at(p, b))
        .collect()
}

struct Scoring {
    jacobian: Vec<Vec<f64>>,
    means: Vec<f64>,
    fitted_deviance: f64,
    free: Vec<usize>,
    score: Vec<f64>,
    information: Vec<Vec<f64>>,
    irregular: bool,
    insensitive: Vec<usize>,
}

impl Scoring {
    fn evaluate(
        counts: &[Option<u64>],
        expected: Vec<f64>,
        jacobian: Vec<Vec<f64>>,
        active: &[Option<ActiveBound>],
        included: usize,
    ) -> Result<Self, PoissonError> {
        let n = active.len();
        if jacobian.len() != counts.len() {
            return Err(PoissonError::InvalidDimensions);
        }
        let mut score = vec![0.0; n];
        for (bin, (&y, row)) in counts.iter().zip(&jacobian).enumerate() {
            let Some(y) = y else { continue };
            if row.len() != n {
                return Err(PoissonError::InvalidDimensions);
            }
            let mu = expected[bin];
            for (parameter, &derivative) in row.iter().enumerate() {
                if !derivative.is_finite() {
                    return Err(PoissonError::NonFiniteJacobian { bin, parameter });
                }
                score[parameter] += if y == 0 {
                    -derivative
                } else {
                    (derivative / mu.sqrt()) * ((y as f64 - mu) / mu.sqrt())
                };
                if !score[parameter].is_finite() {
                    return Err(PoissonError::Overflow {
                        bin,
                        parameter,
                        quantity: "score",
                        value: score[parameter],
                    });
                }
            }
        }
        let free: Vec<_> = (0..n)
            .filter(|&i| match active[i] {
                None => true,
                Some(ActiveBound::Lower) => score[i] > 0.0,
                Some(ActiveBound::Upper) => score[i] < 0.0,
                Some(ActiveBound::Both) => false,
            })
            .collect();
        if included < free.len() {
            return Err(PoissonError::InsufficientBins {
                included,
                free: free.len(),
            });
        }
        let mut fitted_deviance = 0.;
        let mut irregular = false;
        let mut information = vec![vec![0.0; free.len()]; free.len()];
        for (bin, row) in jacobian.iter().enumerate() {
            let Some(y) = counts[bin] else {
                continue;
            };
            if free.iter().any(|&i| row[i] != 0.) {
                fitted_deviance += bin_deviance(y as f64, expected[bin]);
            }
            let root = expected[bin].sqrt();
            if root == 0.0 {
                irregular |= free.iter().any(|&i| row[i] != 0.0);
                continue;
            }
            let weighted: Vec<_> = free.iter().map(|&i| row[i] / root).collect();
            for (i, &left) in weighted.iter().enumerate() {
                for (j, &right) in weighted.iter().enumerate() {
                    information[i][j] += left * right;
                }
                if !information[i][i].is_finite() {
                    return Err(PoissonError::Overflow {
                        bin,
                        parameter: free[i],
                        quantity: "Fisher information",
                        value: information[i][i],
                    });
                }
            }
        }
        if information.iter().flatten().any(|v| !v.is_finite()) {
            return Err(PoissonError::NumericalRange);
        }
        let insensitive = (0..n)
            .filter(|&j| {
                active[j] != Some(ActiveBound::Both)
                    && counts
                        .iter()
                        .zip(&jacobian)
                        .all(|(y, row)| y.is_none() || row[j] == 0.)
            })
            .collect();
        let score = free.iter().map(|&i| score[i]).collect();
        Ok(Self {
            jacobian,
            means: expected,
            fitted_deviance,
            free,
            score,
            information,
            irregular,
            insensitive,
        })
    }

    fn fill_covariance(
        &self,
        model: &impl PoissonModel,
        fit: &mut PoissonFit,
    ) -> Result<(), PoissonError> {
        let interior: Vec<_> = self
            .free
            .iter()
            .enumerate()
            .filter_map(|(k, &i)| fit.active_bounds[i].is_none().then_some(k))
            .collect();
        let matrix: Vec<Vec<_>> = interior
            .iter()
            .map(|&i| interior.iter().map(|&j| self.information[i][j]).collect())
            .collect();
        let inverse = Cholesky::factor(&matrix, 0.0)
            .map_err(|indices| {
                let columns: Vec<_> = indices.iter().map(|&i| self.free[interior[i]]).collect();
                model.singular_information(&columns)
            })?
            .inverse()?;
        for (i, &k) in interior.iter().enumerate() {
            for (j, &l) in interior.iter().enumerate() {
                fit.covariance[self.free[k]][self.free[l]] = Some(inverse[i][j]);
            }
        }
        Ok(())
    }

    fn reduction(&self, counts: &[Option<u64>], means: &[f64]) -> (f64, f64) {
        Self::gain(counts, &self.means, means)
    }
    fn gain(counts: &[Option<u64>], base: &[f64], means: &[f64]) -> (f64, f64) {
        let mut total = 0.;
        let mut magnitude = 0.;
        for ((&y, &a), &b) in counts.iter().zip(base).zip(means) {
            let Some(y) = y else {
                continue;
            };
            if a == b {
                continue;
            }
            let y = y as f64;
            let change = if y == 0. {
                a - b
            } else {
                let t = (b - a) / a;
                if t.abs() < 1e-4 {
                    // y ln(1+t) − a t, retaining the quadratic term near a stationary mean.
                    (y - a) * t - y * t * t * (0.5 + t * (-1. / 3. + t * (0.25 - t / 5.)))
                } else {
                    bin_deviance(y, a) - bin_deviance(y, b)
                }
            };
            total += change;
            magnitude += change.abs();
        }
        (total, magnitude)
    }

    /// Tests the gain and relative size of a full projected quadratic step.
    ///
    /// For half deviance D in sensitive bins, the model bounds the projected score norm by √(128 ε D).
    fn roundoff_gain(&self, point: &[f64], step: &[f64], h: &[Vec<f64>]) -> Option<f64> {
        let gain = trust::predicted(&self.score, h, step);
        let mut scaled_step = 0_f64;
        let mut scaled_point = 0_f64;
        for (i, row) in self.information.iter().enumerate() {
            let scale = row[i].sqrt();
            scaled_step = scaled_step.hypot(scale * step[i]);
            scaled_point = scaled_point.hypot(scale * point[i]);
        }
        (scaled_point.is_finite()
            && scaled_step <= f64::EPSILON.sqrt() * scaled_point
            && gain.abs() <= GAIN_ROUNDOFF * self.fitted_deviance)
            .then_some(gain)
    }

    fn direction(
        &self,
        curvature: &[Vec<f64>],
        local: &[f64],
        limits: &Bounds,
        indices: &[usize],
        damping: f64,
    ) -> Result<Vec<f64>, PoissonError> {
        use nereids_core::solver::{bounded_quadratic_step, project_step};
        let score: Vec<_> = indices.iter().map(|&i| self.score[i]).collect();
        let restricted;
        let matrix = if indices.len() == local.len() {
            curvature
        } else {
            restricted = indices
                .iter()
                .map(|&i| indices.iter().map(|&j| curvature[i][j]).collect())
                .collect::<Vec<Vec<_>>>();
            &restricted
        };
        let mut step = Cholesky::factor(matrix, damping)
            .map_err(|_| PoissonError::SingularInformation)?
            .solve(&score)?;
        if indices
            .iter()
            .zip(&step)
            .any(|(&i, &d)| d < limits[i].0 - local[i] || d > limits[i].1 - local[i])
        {
            let bounds: Vec<_> = indices
                .iter()
                .map(|&i| (limits[i].0 - local[i], limits[i].1 - local[i]))
                .collect();
            let mut h = matrix.to_vec();
            for (i, row) in h.iter_mut().enumerate() {
                row[i] += if row[i] == 0. {
                    damping
                } else {
                    damping * row[i]
                };
            }
            step = bounded_quadratic_step(&score, &h, &bounds)
                .ok_or(PoissonError::SingularInformation)?
                .0;
        }
        let mut result = vec![0.; local.len()];
        for (&j, d) in indices.iter().zip(step) {
            result[j] = project_step(local[j], d, limits[j]) - local[j];
        }
        Ok(result)
    }
}

/// Fits expected counts on a box by projected Fisher scoring.
///
/// Supply one observation per model bin and one inclusive bound pair per parameter. Absent observations are excluded. Finite starting values are projected into the box.
pub(crate) fn fit_poisson(
    model: &impl PoissonModel,
    counts: &[Option<u64>],
    start: &[f64],
    bounds: &[(f64, f64)],
    control: &FitControl,
    offset: usize,
    report_roundoff: bool,
) -> Result<PoissonFit, PoissonError> {
    if start.len() != bounds.len() {
        return Err(PoissonError::InvalidDimensions);
    }
    if !model.has_background() && !counts.iter().flatten().any(|&y| y > 0) {
        return Err(PoissonError::NoCounts);
    }
    let included = model.bins(counts);
    let mut parameters = Vec::with_capacity(start.len());
    for (i, (&x, &(lo, hi))) in start.iter().zip(bounds).enumerate() {
        if !x.is_finite()
            || lo.is_nan()
            || hi.is_nan()
            || lo > hi
            || lo == f64::INFINITY
            || hi == f64::NEG_INFINITY
        {
            return Err(PoissonError::InvalidParameter(i));
        }
        parameters.push(x.clamp(lo, hi));
    }
    let max_iterations = control.max_iterations;
    let mut previous = parameters.clone();
    let initial = model.expected(&parameters)?;
    let mut deviance = half_deviance(counts, &initial)?;
    let mut initial = Some(initial);
    let mut next_scoring = None;
    let mut region = trust::Region::new();
    let mut truncated = false;
    for iterations in offset..=max_iterations {
        let active = active_bounds(&parameters, bounds);
        let cancelled = control.report(iterations, 2. * deviance, &previous, &parameters);
        let moving = previous
            .iter()
            .zip(&parameters)
            .enumerate()
            .filter_map(|(i, (a, b))| (a != b).then_some(i))
            .collect();
        previous.clone_from(&parameters);
        if cancelled {
            return Err(PoissonError::IterationLimit(PoissonFit {
                remaining_se: None,
                releases: vec![],
                termination: None,
                response_error: None,
                last_invalid: None,
                parameters,
                half_deviance: deviance,
                degrees_of_freedom: included,
                covariance: vec![],
                iterations,
                moving,
                insensitive: vec![],
                cancelled,
                active_bounds: active,
            }));
        }
        let scoring = match next_scoring.take() {
            Some(scoring) => scoring,
            None => Scoring::evaluate(
                counts,
                initial.take().unwrap(),
                model.jacobian(&parameters)?,
                &active,
                included,
            )?,
        };
        let factor = Cholesky::factor(&scoring.information, 0.0);
        let stationary = !scoring.irregular
            && factor
                .as_ref()
                .is_ok_and(|f| f.score_norm(&scoring.score) <= SCORE_TOLERANCE);
        let mut termination = stationary.then_some(crate::CountsTermination::Stationary);
        let mut no_progress = false;
        let mut response_error = None;
        let mut last_invalid = None;
        if iterations < max_iterations {
            let trust =
                if model.trust_region() && !stationary && !scoring.irregular && factor.is_ok() {
                    region
                        .step(&scoring, model, counts, &parameters, bounds, truncated)
                        .transpose()?
                } else {
                    None
                };
            let step = match trust {
                Some(step @ Step::Accepted { .. }) | Some(step @ Step::Stationary) => step,
                rejected => {
                    region = trust::Region::new();
                    let mut fallback = scoring.step(
                        model,
                        counts,
                        &parameters,
                        bounds,
                        stationary,
                        included,
                        truncated,
                    )?;
                    if let (
                        Some(Step::NoDescent { invalid, size }),
                        Step::NoDescent {
                            invalid: last,
                            size: refused,
                        },
                    ) = (rejected, &mut fallback)
                    {
                        *last = last.take().or(invalid);
                        *refused = refused.take().or(size);
                    }
                    fallback
                }
            };
            match step {
                Step::NoDescent { invalid, size } => {
                    response_error = size;
                    last_invalid = invalid;
                    if let Err(indices) = &factor {
                        let columns: Vec<_> = indices.iter().map(|&i| scoring.free[i]).collect();
                        return Err(model.singular_information(&columns));
                    }
                    no_progress = !stationary;
                }
                Step::Stationary => {
                    let score_bound = (2. * GAIN_ROUNDOFF * scoring.fitted_deviance).sqrt();
                    if report_roundoff && !stationary && score_bound > SCORE_TOLERANCE {
                        log::warn!(
                            score_bound = score_bound, score_tolerance = SCORE_TOLERANCE;
                            "Poisson fit stopped at deviance round-off. The local quadratic model gives a projected score bound of {score_bound:.3e} (score tolerance {SCORE_TOLERANCE:.1e})."
                        );
                    }
                    termination.get_or_insert(crate::CountsTermination::Roundoff);
                }
                Step::Accepted {
                    constrained,
                    parameters: trial,
                    deviance: value,
                    scoring,
                } => {
                    truncated = constrained;
                    parameters = trial;
                    deviance = value;
                    next_scoring = Some(scoring);
                    continue;
                }
            }
        }
        let degrees_of_freedom =
            included.saturating_sub(bounds.iter().filter(|(l, h)| l < h).count());
        let mut fit = PoissonFit {
            remaining_se: None,
            releases: vec![],
            termination,
            response_error,
            last_invalid,
            covariance: vec![vec![None; parameters.len()]; parameters.len()],
            parameters,
            moving,
            insensitive: scoring.insensitive.clone(),
            cancelled,
            active_bounds: active,
            half_deviance: deviance,
            degrees_of_freedom,
            iterations,
        };
        if termination.is_some() {
            scoring.fill_covariance(model, &mut fit)?;
            fit.releases = scoring.releases(counts, &fit);
            return Ok(fit);
        }
        if factor.is_ok()
            && scoring.fill_covariance(model, &mut fit).is_ok()
            && no_progress
            && !truncated
            && !scoring.irregular
            && fit.response_error.is_none()
            && fit.last_invalid.is_none()
            && let Some(distance) = remaining(model, counts, bounds, &fit, &scoring.means)
        {
            fit.releases = scoring.releases(counts, &fit);
            fit.remaining_se = Some(distance);
            fit.termination = Some(crate::CountsTermination::Roundoff);
            return Ok(fit);
        }
        return if no_progress {
            Err(PoissonError::NoProgress(fit))
        } else {
            Err(PoissonError::IterationLimit(fit))
        };
    }
    unreachable!()
}

fn remaining(
    model: &impl PoissonModel,
    counts: &[Option<u64>],
    bounds: &Bounds,
    fit: &PoissonFit,
    means: &[f64],
) -> Option<f64> {
    let p = &fit.parameters;
    // An outward score can turn inward when a correlated component moves.
    let active: Vec<_> = fit
        .active_bounds
        .iter()
        .map(|&b| b.filter(|v| *v == ActiveBound::Both))
        .collect();
    let full = |x: &[f64], mu| {
        let jac = model.jacobian(x).ok()?;
        let s = Scoring::evaluate(counts, mu, jac, &active, model.bins(counts)).ok()?;
        (!s.irregular && s.insensitive.is_empty()).then_some(s)
    };
    let s = full(p, means.to_vec())?;
    let limits: Vec<_> = s
        .free
        .iter()
        .map(|&j| (bounds[j].0 - p[j], bounds[j].1 - p[j]))
        .collect();
    let (step, distance) = nereids_core::solver::remaining_step(&s.score, &s.information, &limits)?;
    let mut trial = p.clone();
    for (&j, d) in s.free.iter().zip(step) {
        trial[j] = (p[j] + d).clamp(bounds[j].0, bounds[j].1);
        if !trial[j].is_finite() {
            return None;
        }
    }
    let evaluate = |x: &[f64]| {
        let mu = model.expected(x).ok()?;
        let value = half_deviance(counts, &mu).ok()?;
        let gain = s.reduction(counts, &mu).0;
        let endpoint = full(x, mu)?;
        // An error of ε μ in a mean perturbs half deviance by about ε |y − μ|.
        let roundoff = counts
            .iter()
            .zip(means)
            .zip(&endpoint.means)
            .filter_map(|((&y, &a), &b)| {
                let y = y? as f64;
                (a != b).then_some(f64::EPSILON * ((y - a).abs() + (y - b).abs()))
            })
            .sum();
        Some((2. * value, gain, roundoff, endpoint))
    };
    let (value, gain, roundoff, endpoint) = evaluate(&trial)?;
    let slope = |state: &Scoring| {
        state
            .free
            .iter()
            .zip(&state.score)
            .map(|(&j, score)| (trial[j] - p[j]) * score)
            .sum()
    };
    nereids_core::solver::retained_distance(
        2. * fit.half_deviance,
        value,
        gain,
        roundoff,
        distance,
        (slope(&s), slope(&endpoint)),
        |t| {
            let short: Vec<_> = p
                .iter()
                .zip(&trial)
                .map(|(&x, &y)| (y - x).mul_add(t, x))
                .collect();
            if short == *p {
                return None;
            }
            let (cost, gain, error, _) = evaluate(&short)?;
            Some((cost, gain, error))
        },
    )
}

#[cfg(test)]
mod tests;
