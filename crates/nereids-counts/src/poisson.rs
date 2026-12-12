use nereids_core::solver::FitControl;
mod linear;

use linear::Cholesky;

pub(crate) trait PoissonModel {
    fn log_intensities(&self) -> std::ops::Range<usize> {
        0..0
    }
    fn integrated_beam_only(&self) -> bool {
        false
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

fn bin_deviance(y: f64, mu: f64) -> f64 {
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

const MAX_LOG_INTENSITY_STEP: f64 = 10.;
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

enum Step {
    NoDescent(Option<Box<crate::CountsError>>),
    Stationary,
    Accepted {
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
        jacobian: &[Vec<f64>],
        active: &[Option<ActiveBound>],
        included: usize,
    ) -> Result<Self, PoissonError> {
        let n = active.len();
        if jacobian.len() != counts.len() {
            return Err(PoissonError::InvalidDimensions);
        }
        let mut score = vec![0.0; n];
        for (bin, (&y, row)) in counts.iter().zip(jacobian).enumerate() {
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
                        .zip(jacobian)
                        .all(|(y, row)| y.is_none() || row[j] == 0.)
            })
            .collect();
        let score = free.iter().map(|&i| score[i]).collect();
        Ok(Self {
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
        let mut total = 0.;
        let mut magnitude = 0.;
        for ((&y, &a), &b) in counts.iter().zip(&self.means).zip(means) {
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

    fn interpolate_step(
        &self,
        p: &[f64],
        trial: &[f64],
        bounds: &Bounds,
        reduction: f64,
        max_multiplier: f64,
    ) -> Option<Vec<f64>> {
        let slope = self
            .free
            .iter()
            .zip(&self.score)
            .map(|(&i, g)| g * (trial[i] - p[i]))
            .sum::<f64>();
        let curvature = 2. * (slope - reduction);
        if !(slope > 0. && curvature > 0.) {
            return None;
        }
        let multiplier = (slope / curvature).min(32.).min(max_multiplier);
        let mut candidate = p.to_vec();
        for &i in &self.free {
            candidate[i] =
                nereids_core::solver::project_step(p[i], multiplier * (trial[i] - p[i]), bounds[i]);
        }
        Some(candidate)
    }

    /// Tests the gain and relative size of the full projected Fisher step.
    ///
    /// For half deviance D in bins sensitive to the free parameters, the projected score bound is √(128 ε D) Fisher standard errors.
    fn roundoff_gain(&self, point: &[f64], step: &[f64], deviance: f64) -> Option<f64> {
        let mut gain = 0.;
        let mut scaled_step = 0_f64;
        let mut scaled_point = 0_f64;
        for (i, row) in self.information.iter().enumerate() {
            let curvature = row.iter().zip(step).map(|(h, d)| h * d).sum::<f64>();
            gain += step[i] * (self.score[i] - 0.5 * curvature);
            let scale = row[i].sqrt();
            scaled_step = scaled_step.hypot(scale * step[i]);
            scaled_point = scaled_point.hypot(scale * point[i]);
        }
        (scaled_point.is_finite()
            && scaled_step <= f64::EPSILON.sqrt() * scaled_point
            && gain.abs() <= GAIN_ROUNDOFF * deviance)
            .then_some(gain)
    }

    fn step(
        &self,
        model: &impl PoissonModel,
        counts: &[Option<u64>],
        parameters: &[f64],
        bounds: &Bounds,
        stationary: bool,
        included: usize,
    ) -> Result<Step, PoissonError> {
        let deviance = self.fitted_deviance;
        const HALVINGS: usize = 15;
        const MAX_DAMPING: f64 = 1e4;
        let mut crossing = None;
        let mut last_invalid = None;
        let mut size = None;
        let mut remember = |error| match error {
            PoissonError::Model(
                e @ crate::CountsError::Resolution(
                    nereids_physics::resolution::ResolutionError::ResponseSize { .. },
                ),
            ) => size = Some(Box::new(e)),
            e => last_invalid = Some(e),
        };
        let mut valid_trial = false;
        let mut search = |direction: &[f64],
                          small_gain: Option<f64>,
                          local: bool|
         -> Result<Option<Step>, PoissonError> {
            let logs = model.log_intensities();
            let largest = self
                .free
                .iter()
                .zip(direction)
                .filter(|(i, _)| logs.contains(i))
                .map(|(_, d)| d.abs())
                .fold(0., f64::max);
            let limit = MAX_LOG_INTENSITY_STEP / largest;
            let mut fraction = limit.min(1.);
            for halved in 0..=HALVINGS {
                let mut trial = parameters.to_vec();
                for (&i, &delta) in self.free.iter().zip(direction) {
                    trial[i] = nereids_core::solver::project_step(
                        parameters[i],
                        fraction * delta,
                        bounds[i],
                    );
                }
                if trial == parameters {
                    if stationary || fraction == 1. && small_gain.is_some() {
                        return Ok(Some(Step::Stationary));
                    }
                    break;
                }
                if trial.iter().all(|x| x.is_finite()) {
                    let evaluate = |p: &[f64]| {
                        let mu = model.expected(p)?;
                        let value = half_deviance(counts, &mu)?;
                        let (gain, scale) = self.reduction(counts, &mu);
                        Ok((value, mu, gain, scale))
                    };
                    match evaluate(&trial) {
                        Ok((_, _, gain, scale))
                            if stationary && gain <= 4. * f64::EPSILON * deviance
                                || fraction == 1.
                                    && gain <= GAIN_ROUNDOFF * scale.max(deviance)
                                    && small_gain.is_some_and(|predicted| {
                                        (gain - predicted).abs() <= GAIN_ROUNDOFF * deviance
                                    }) =>
                        {
                            return Ok(Some(Step::Stationary));
                        }
                        Ok((mut value, mut mu, gain, _)) if gain > 0. => {
                            if model.integrated_beam_only()
                                && let Some(candidate) = self.interpolate_step(
                                    parameters,
                                    &trial,
                                    bounds,
                                    gain,
                                    limit / fraction,
                                )
                                && let Ok((v, m, improved, _)) = evaluate(&candidate)
                                && improved > gain
                            {
                                (trial, value, mu) = (candidate, v, m);
                            }
                            let linear = model.jacobian(&trial).and_then(|jac| {
                                Self::evaluate(
                                    counts,
                                    mu,
                                    &jac,
                                    &active_bounds(&trial, bounds),
                                    included,
                                )
                            });
                            match linear {
                                Ok(scoring) => {
                                    return Ok(Some(Step::Accepted {
                                        parameters: trial,
                                        deviance: value,
                                        scoring,
                                    }));
                                }
                                Err(
                                    e @ (PoissonError::Model(_)
                                    | PoissonError::Overflow { .. }
                                    | PoissonError::NumericalRange
                                    | PoissonError::NonFiniteJacobian { .. }),
                                ) => remember(e),
                                Err(e) => return Err(e),
                            }
                        }
                        Err(PoissonError::Model(crate::CountsError::Resolution(
                            e @ nereids_physics::resolution::ResolutionError::PreOrigin { .. },
                        ))) => {
                            if local && halved == HALVINGS {
                                crossing = Some(PoissonError::Model(
                                    crate::CountsError::PreOriginLimit(e),
                                ));
                            }
                        }
                        Ok(_) => valid_trial = true,
                        Err(
                            e @ (PoissonError::InvalidExpected(_)
                            | PoissonError::NumericalRange
                            | PoissonError::Model(_)),
                        ) => remember(e),
                        Err(e) => return Err(e),
                    }
                }
                fraction *= 0.5;
            }
            Ok(None)
        };
        let finish = |step: Option<Step>,
                      crossing: Option<PoissonError>,
                      valid: bool,
                      invalid: Option<PoissonError>,
                      size: Option<Box<crate::CountsError>>| {
            if let Some(step) = step {
                return Ok(step);
            }
            if !stationary {
                if let Some(error) = crossing {
                    return Err(error);
                }
                if size.is_some() {
                    return Ok(Step::NoDescent(size));
                }
                if !valid && let Some(error) = invalid {
                    return match error {
                        PoissonError::Model(e @ crate::CountsError::InvalidBin { .. }) => {
                            Ok(Step::NoDescent(Some(Box::new(e))))
                        }
                        _ => Err(error),
                    };
                }
            }
            Ok(Step::NoDescent(None))
        };
        if self.irregular {
            // At zero mean the likelihood has a one-sided score but no finite Fisher weight.
            let direction: Vec<_> = self
                .score
                .iter()
                .zip(&self.free)
                .map(|(&s, &i)| {
                    if s == 0.0 {
                        0.0
                    } else {
                        s.signum() * parameters[i].abs().max(1.0)
                    }
                })
                .collect();
            return finish(
                search(&direction, None, true)?,
                crossing,
                valid_trial,
                last_invalid,
                size,
            );
        }
        let local: Vec<_> = self.free.iter().map(|&j| parameters[j]).collect();
        let limits: Vec<_> = self.free.iter().map(|&j| bounds[j]).collect();
        let indices: Vec<_> = (0..local.len()).collect();
        for damping in [0.0, 1e-4, 1e-2, 1.0, 100.0, MAX_DAMPING] {
            let trial = nereids_core::solver::bounded_quadratic_step(
                &local,
                &limits,
                &indices,
                |p, remaining| {
                    if remaining.len() == local.len() {
                        return Cholesky::factor(&self.information, damping)
                            .map_err(|_| PoissonError::SingularInformation)?
                            .solve(&self.score);
                    }
                    let mut rhs = Vec::new();
                    let mut matrix = Vec::new();
                    for &j in remaining {
                        let row = &self.information[j];
                        let h_step: f64 = row
                            .iter()
                            .zip(p.iter().zip(&local))
                            .map(|(h, (x, x0))| h * (x - x0))
                            .sum();
                        rhs.push(self.score[j] - h_step - damping * row[j] * (p[j] - local[j]));
                        matrix.push(remaining.iter().map(|&k| row[k]).collect());
                    }
                    Cholesky::factor(&matrix, damping)
                        .map_err(|_| PoissonError::SingularInformation)?
                        .solve(&rhs)
                },
            );
            if let Ok(trial) = trial {
                let direction: Vec<_> = trial.iter().zip(&local).map(|(x, x0)| x - x0).collect();
                let small_gain = if damping == 0. {
                    self.roundoff_gain(&local, &direction, deviance)
                } else {
                    None
                };
                if let Some(step) = search(&direction, small_gain, damping == MAX_DAMPING)? {
                    return Ok(step);
                }
            }
        }
        let diagonal: Vec<_> = self
            .score
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                if s == 0.0 {
                    0.0
                } else {
                    s / self.information[i][i]
                }
            })
            .collect();
        if diagonal.iter().all(|v| v.is_finite()) {
            return finish(
                search(&diagonal, None, false)?,
                crossing,
                valid_trial,
                last_invalid,
                size,
            );
        }
        Err(PoissonError::NumericalRange)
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
) -> Result<PoissonFit, PoissonError> {
    if start.len() != bounds.len() {
        return Err(PoissonError::InvalidDimensions);
    }
    if !counts.iter().flatten().any(|&y| y > 0) {
        return Err(PoissonError::NoCounts);
    }
    let included = counts.iter().flatten().count();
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
                &model.jacobian(&parameters)?,
                &active,
                included,
            )?,
        };
        let factor = Cholesky::factor(&scoring.information, 0.0);
        let stationary = !scoring.irregular
            && factor
                .as_ref()
                .is_ok_and(|f| f.score_norm(&scoring.score) <= SCORE_TOLERANCE);
        let mut converged = stationary;
        let mut no_progress = false;
        let mut last_invalid = None;
        if iterations < max_iterations {
            let step = scoring.step(model, counts, &parameters, bounds, stationary, included);
            match step {
                Ok(Step::NoDescent(invalid)) => {
                    last_invalid = invalid;
                    if let Err(indices) = &factor {
                        let columns: Vec<_> = indices.iter().map(|&i| scoring.free[i]).collect();
                        return Err(model.singular_information(&columns));
                    }
                    no_progress = !stationary;
                }
                Err(error) => return Err(error),
                Ok(Step::Stationary) => {
                    let score_bound = (2. * GAIN_ROUNDOFF * scoring.fitted_deviance).sqrt();
                    if !stationary && score_bound > SCORE_TOLERANCE {
                        log::warn!(
                            "Poisson fit stopped at deviance round-off. The projected score bound is {score_bound:.3e} Fisher standard errors (score tolerance {SCORE_TOLERANCE:.1e})."
                        );
                    }
                    converged = true;
                }
                Ok(Step::Accepted {
                    parameters: trial,
                    deviance: value,
                    scoring,
                }) => {
                    parameters = trial;
                    deviance = value;
                    next_scoring = Some(scoring);
                    continue;
                }
            }
        }
        let degrees_of_freedom = included - active.iter().filter(|b| b.is_none()).count();
        let mut fit = PoissonFit {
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
        if converged {
            scoring.fill_covariance(model, &mut fit)?;
        } else if factor.is_ok() {
            let _ = scoring.fill_covariance(model, &mut fit);
        }
        return if converged {
            Ok(fit)
        } else if no_progress {
            Err(PoissonError::NoProgress(fit))
        } else {
            Err(PoissonError::IterationLimit(fit))
        };
    }
    unreachable!()
}

#[cfg(test)]
mod tests;
