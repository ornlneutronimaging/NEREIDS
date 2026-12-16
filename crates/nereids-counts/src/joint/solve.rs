mod damping;
use super::faces::TOL;
use super::score::Terms;
use super::step::{Step, dot};
use super::*;
use crate::{CountsTermination, FitControl};
use nereids_core::records::{JointAcceptance, JointOptimum};

#[derive(Debug)]
pub(super) enum Reason {
    NotMaximum,
    MissedGain(String),
    Limit,
    NoProgress,
    NoProgressAtResolution,
    Cancelled,
    Model(CountsError),
}
#[derive(Debug)]
pub(super) struct Stop {
    pub(super) reason: Reason,
    pub(super) x: Matrix,
    pub(super) iterations: usize,
    pub(super) deviance: Option<f64>,
    pub(super) pixel: Option<usize>,
    pub(super) excluded: Vec<(usize, String)>,
}

impl From<CountsError> for Stop {
    fn from(error: CountsError) -> Self {
        Self {
            reason: Reason::Model(error),
            x: vec![],
            iterations: 0,
            deviance: None,
            pixel: None,
            excluded: vec![],
        }
    }
}

pub(super) struct Solution {
    pub(super) verified: bool,
    pub(super) optimum: JointOptimum,
    pub(super) x: Matrix,
    pub(super) step: Step,
    pub(super) termination: CountsTermination,
    pub(super) iterations: usize,
    pub(super) deviance: f64,
    pub(super) accepted_steps: Vec<JointAcceptance>,
    pub(super) damped_pixels: usize,
    pub(super) max_damping: f64,
    pub(super) unresolved: super::faces::Evidence,
    pub(super) damping: Vec<f64>,
    pub(super) losses: Vec<f64>,
}

fn change_resolution(t: &[Terms], trial: &[Terms]) -> f64 {
    let sensitivity = |y: f64, mu: f64| {
        if mu > 0. {
            (1. - y / mu).abs() * (mu.next_up() - mu)
        } else {
            0.
        }
    };
    let mut norm = 0_f64;
    for (p, q) in t.iter().zip(trial) {
        for (&(y, a), &(_, b)) in p.observations.iter().zip(&q.observations) {
            norm = norm.hypot(sensitivity(y, a) + sensitivity(y, b));
        }
    }
    4. * norm
}

fn resolution(t: &[Terms]) -> f64 {
    let mut norm = 0_f64;
    for &(y, mu) in t.iter().flat_map(|p| &p.observations) {
        if mu > 0. {
            norm = norm.hypot((1. - y / mu) * (mu.next_up() - mu));
        }
    }
    4. * norm
}

pub(super) fn ordered<T: Send>(
    control: &FitControl<'_>,
    iteration: usize,
    count: usize,
    eval: impl Fn(usize) -> Result<T, CountsError> + Sync,
) -> Result<Vec<T>, (Option<usize>, Reason)> {
    let mut values = Vec::with_capacity(count);
    control.visit_pixels(
        count,
        |_| (control.progress)(iteration, f64::NAN, 0.),
        |i, _: &mut (), _| eval(i),
        |i, value| values.push(value.map_err(|e| (i, e))),
    );
    if let Some(k) = values
        .iter()
        .position(|v| matches!(v, Err((_, CountsError::WorkerStopped(_)))))
    {
        let Err((i, e)) = values.swap_remove(k) else {
            unreachable!()
        };
        return Err((Some(i), Reason::Model(e)));
    }
    if values.len() != count {
        return Err((None, Reason::Cancelled));
    }
    values
        .into_iter()
        .map(|v| v.map_err(|(i, e)| (Some(i), Reason::Model(e))))
        .collect()
}

pub(super) type Means<'a> = dyn Fn(usize, &[f64]) -> Result<Terms, CountsError> + Sync + 'a;
impl Terms {
    fn separate(mut self, cache: bool) -> (Self, Box<[f64]>) {
        let means = if cache {
            std::mem::take(&mut self.observations)
                .into_iter()
                .map(|(_, mu)| mu)
                .collect()
        } else {
            Box::default()
        };
        (self.summary(), means)
    }

    fn summary(mut self) -> Self {
        self.observations = Vec::new();
        self
    }
}
impl Layout {
    pub(super) fn solve(
        &self,
        x: Matrix,
        control: &FitControl<'_>,
        evaluate: impl Fn(usize, &[f64]) -> Result<Terms, CountsError> + Sync,
    ) -> Result<Solution, Stop> {
        let n = x.len();
        let mut solution = self.solve_with(x, control, &evaluate, vec![0.; n], None)?;
        self.verify(&mut solution, control, evaluate, |j| {
            format!("term {}", j + 1)
        })?;
        Ok(solution)
    }

    pub(super) fn verify(
        &self,
        fit: &mut Solution,
        control: &FitControl<'_>,
        evaluate: impl Fn(usize, &[f64]) -> Result<Terms, CountsError> + Sync,
        name: impl Fn(usize) -> String,
    ) -> Result<(), Stop> {
        fit.verified = false;
        fit.optimum = JointOptimum::Unverified;
        if fit.termination == CountsTermination::Stationary {
            let failed = |(pixel, reason)| Stop {
                reason,
                x: vec![],
                deviance: Some(fit.deviance),
                pixel,
                iterations: fit.iterations,
                excluded: vec![],
            };
            let iter = fit.iterations;
            let phase = FitControl {
                progress: &|_, d, s| (control.progress)(iter, d, s),
                ..*control
            };
            let t = ordered(&phase, 0, fit.x.len(), |i| match evaluate(i, &fit.x[i]) {
                Ok(t) => Ok(Some(t.summary())),
                Err(CountsError::InvalidBin { .. } | CountsError::NumericalRange) => Ok(None),
                Err(e) => Err(e),
            })
            .map_err(failed)?;
            fit.verified = self
                .maximum(&fit.x, |i| t[i].as_ref(), &fit.step, &phase, evaluate)
                .map_err(failed)?;
            if let Some(terms) = t.into_iter().collect::<Option<Vec<_>>>() {
                fit.optimum = self
                    .optimum(&fit.x, &terms, &phase, name)
                    .map_err(|reason| failed((None, reason)))?;
            }
        }
        Ok(())
    }
    pub(super) fn solve_with(
        &self,
        mut x: Matrix,
        control: &FitControl<'_>,
        evaluate: impl Fn(usize, &[f64]) -> Result<Terms, CountsError> + Sync,
        mut damping: Vec<f64>,
        means: Option<&Means>,
    ) -> Result<Solution, Stop> {
        if x.is_empty()
            || x.iter().any(|row| {
                row.len() != self.parameters.len()
                    || self.parameters.iter().enumerate().any(|(i, p)| {
                        !row[i].is_finite()
                            || row[i] < p.lower
                            || row[i] > p.upper
                            || (self.shared.contains(&i) && row[i] != x[0][i])
                    })
            })
        {
            return Err(CountsError::InvalidInput("Inconsistent map starts.").into());
        }
        let profile = |v: &Matrix, cache, iteration| {
            ordered(control, iteration, v.len(), |i| {
                evaluate(i, &v[i]).map(|t| t.separate(cache))
            })
        };
        let (mut t, mut cached): (Vec<_>, Vec<_>) = profile(&x, means.is_none(), 0)
            .map_err(|(pixel, reason)| Stop {
                x: x.clone(),
                pixel,
                reason,
                iterations: 0,
                deviance: None,
                excluded: vec![],
            })?
            .into_iter()
            .unzip();
        let mut accepted_steps = Vec::new();
        let (mut damped_pixels, mut max_damping) = (0, 0.);
        for iterations in 0..=control.max_iterations {
            let deviance = 2. * t.iter().map(|r| r.loss).sum::<f64>();
            let fail = |reason, pixel| Stop {
                reason,
                pixel,
                x: x.clone(),
                iterations,
                deviance: Some(deviance),
                excluded: vec![],
            };
            if !deviance.is_finite() {
                return Err(fail(Reason::Model(CountsError::NumericalRange), None));
            }
            let mut step = self
                .step(&x, &t)
                .map_err(|(i, e)| fail(Reason::Model(e), i))?;
            if (control.progress)(iterations, deviance, step.lambda) {
                return Err(fail(Reason::Cancelled, None));
            }
            let done = step.lambda <= TOL;
            let full = self.trial(&x, &step, 1.);
            let mut finish = full == x;
            let endpoint = if done && !finish {
                match profile(&full, false, iterations) {
                    Ok(rows) => Some(rows),
                    Err((
                        _,
                        Reason::Model(CountsError::InvalidBin { .. } | CountsError::NumericalRange),
                    )) => None,
                    Err((pixel, reason)) => return Err(fail(reason, pixel)),
                }
            } else {
                None
            };
            if let Some(rows) = endpoint {
                let at: Vec<_> = rows.into_iter().map(|v| v.0).collect();
                let check = self
                    .step(&full, &at)
                    .map_err(|(i, e)| fail(Reason::Model(e), i))?;
                if check.lambda <= TOL {
                    let faces = super::step::Faces {
                        shared: step.active.clone(),
                        local: step.local.iter().map(|v| v.active.clone()).collect(),
                    };
                    if !check.domain.is_empty() {
                        step = check;
                    } else {
                        step = self
                            .restricted(&at, &faces)
                            .map_err(|(i, e)| fail(Reason::Model(e), i))?;
                        step.lambda = check.lambda;
                    }
                    t = at;
                    finish = true;
                }
            }
            if finish {
                self.conditional_errors(&mut step, &t)
                    .map_err(|(i, e)| fail(Reason::Model(e), i))?;
                let unresolved = self
                    .unresolved(&full, &t)
                    .map_err(|(i, e)| fail(Reason::Model(e), i))?;
                let deviance = 2. * t.iter().map(|a| a.loss).sum::<f64>();
                if !deviance.is_finite() {
                    return Err(fail(Reason::Model(CountsError::NumericalRange), None));
                }
                return Ok(Solution {
                    verified: false,
                    optimum: JointOptimum::Unverified,
                    unresolved,
                    accepted_steps,
                    x: full,
                    step,
                    iterations,
                    deviance,
                    damped_pixels,
                    max_damping,
                    damping,
                    losses: t.iter().map(|a| a.loss).collect(),
                    termination: if done {
                        CountsTermination::Stationary
                    } else {
                        CountsTermination::Roundoff
                    },
                });
            }
            if iterations == control.max_iterations {
                return Err(fail(Reason::Limit, None));
            }
            let near = step.lambda <= 1e-3;
            (damped_pixels, max_damping) = (0, 0.);
            if damping.iter().any(|&x| x > 0.) {
                let damped = self
                    .direction(&x, &mut t, &step, &damping)
                    .map_err(|(i, e)| fail(Reason::Model(e), i))?;
                if self.trial(&x, &damped, 1.) != x {
                    let lambda = step.lambda;
                    step = damped;
                    step.lambda = lambda;
                    for (i, l) in step.local.iter().enumerate() {
                        if damping[i] > 0.
                            && self
                                .local
                                .iter()
                                .enumerate()
                                .any(|(k, &j)| !l.missing[k] && step.delta[i][j] != 0.)
                        {
                            damped_pixels += 1;
                            max_damping = f64::max(max_damping, damping[i]);
                        }
                    }
                }
            }
            let mut accepted = None;
            let mut invalid = None;
            for k in 0..40 {
                let v = self.trial(&x, &step, 0.5_f64.powi(k));
                let displacement: Matrix = v
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a.iter().zip(b).map(|(u, v)| u - v).collect())
                    .collect();
                let derivative = |terms: &[Terms]| {
                    terms
                        .iter()
                        .zip(&displacement)
                        .map(|(p, d)| dot(&p.score, d))
                        .sum::<f64>()
                };
                let slope = derivative(&t);
                if slope <= 0. || !slope.is_finite() {
                    break;
                }
                let candidates = ordered(control, iterations, v.len(), |i| {
                    let trial = evaluate(i, &v[i])?;
                    let old = if let Some(means) = means {
                        means(i, &x[i])?
                    } else {
                        let mut before = Terms::zero(0);
                        before.loss = t[i].loss;
                        if cached[i].len() != trial.observations.len() {
                            return Err(CountsError::InvalidInput(
                                "Inconsistent trial bin selection.",
                            ));
                        }
                        before.observations = trial
                            .observations
                            .iter()
                            .zip(&cached[i])
                            .map(|(&(y, _), &mu)| (y, mu))
                            .collect();
                        before
                    };
                    let gain = old.improvement(&trial);
                    let noise = if near {
                        change_resolution(std::slice::from_ref(&old), std::slice::from_ref(&trial))
                    } else {
                        0.
                    };
                    let adapt = || {
                        let mu = damping[i];
                        let mut center = x[i].clone();
                        for &j in &self.shared {
                            center[j] = v[i][j];
                        }
                        let d: Vec<_> = v[i].iter().zip(&center).map(|(a, b)| a - b).collect();
                        if center == v[i] {
                            return Ok(mu);
                        }
                        if center == x[i] {
                            return Ok(damping::update_at(mu, &t[i], &old, &trial, &d));
                        }
                        match evaluate(i, &center) {
                            Ok(mid) => Ok(damping::update(mu, &mid, &trial, &d)),
                            Err(CountsError::InvalidBin { .. } | CountsError::NumericalRange) => {
                                Ok(mu)
                            }
                            Err(e) => Err(e),
                        }
                    };
                    let mu = adapt().map_err(|e| (i, e));
                    let (t, keep) = trial.separate(means.is_none());
                    Ok((t, (gain, noise, mu, keep)))
                });
                let (next, changes): (Vec<_>, Vec<_>) = match candidates {
                    Ok(next) => next.into_iter().unzip(),
                    Err((
                        i,
                        Reason::Model(CountsError::InvalidBin { .. } | CountsError::NumericalRange),
                    )) => {
                        invalid = i;
                        continue;
                    }
                    Err((pixel, reason)) => return Err(fail(reason, pixel)),
                };
                let threshold = 1e-4 * slope;
                let by_score = near && {
                    let gain = 0.5 * (slope + derivative(&next));
                    gain.is_finite()
                        && gain >= threshold
                        && self
                            .step(&v, &next)
                            .map_err(|(i, e)| fail(Reason::Model(e), i))?
                            .lambda
                            < step.lambda
                };
                let unresolved = near && !by_score && {
                    let cost = t
                        .iter()
                        .zip(&displacement)
                        .map(|(p, d)| {
                            p.rows
                                .iter()
                                .map(|row| dot(&row[..d.len()], d).powi(2))
                                .sum::<f64>()
                        })
                        .sum::<f64>();
                    let predicted = slope - 0.5 * cost;
                    !predicted.is_finite()
                        || predicted <= changes.iter().fold(0f64, |n, c| n.hypot(c.1))
                };
                if unresolved && derivative(&next) == slope {
                    return Err(fail(Reason::NoProgressAtResolution, None));
                }
                let by_likelihood = || {
                    let gain: f64 = changes.iter().map(|c| c.0).sum();
                    gain.is_finite() && gain >= threshold
                };
                if by_score || (!unresolved && by_likelihood()) {
                    accepted_steps.push(if by_score {
                        JointAcceptance::Score
                    } else {
                        JointAcceptance::Likelihood
                    });
                    let updates: Result<Vec<_>, _> = changes
                        .into_iter()
                        .map(|(_, _, mu, keep)| mu.map(|value| (value, keep)))
                        .collect();
                    (damping, cached) = updates
                        .map_err(|(i, e)| fail(Reason::Model(e), Some(i)))?
                        .into_iter()
                        .unzip();
                    accepted = Some((v, next));
                    break;
                }
            }
            (x, t) = accepted.ok_or_else(|| fail(Reason::NoProgress, invalid))?;
        }
        unreachable!()
    }
}

pub(crate) fn check_solve() {
    use Role::*;
    super::curvature::check();
    super::verify::check();
    let two = FitControl {
        threads: Some(2),
        ..FitControl::new(10)
    };
    let threads = ordered(&two, 0, 11, |i| Ok((i, std::thread::current().id()))).unwrap();
    assert!(threads.iter().enumerate().all(|(i, p)| p.0 == i));
    assert_eq!(
        threads
            .iter()
            .map(|p| p.1)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        two.pixel_workers(11)
    );
    let failed = ordered(&two, 0, 11, |i| {
        if i == 3 || i == 5 {
            Err(CountsError::NoCounts)
        } else {
            Ok(i)
        }
    });
    assert!(matches!(
        failed,
        Err((Some(3), Reason::Model(CountsError::NoCounts)))
    ));
    let calls = std::cell::Cell::new(0usize);
    let cancelled = FitControl {
        progress: &|n, _, _| {
            assert_eq!(n, 7);
            calls.set(calls.get() + 1);
            calls.get() == 4
        },
        ..two
    };
    let result = ordered(&cancelled, 7, 100, Ok);
    assert!(matches!(result, Err((None, Reason::Cancelled))));
    assert_eq!(calls.get(), 4);
    let failed = ordered(&two, 0, 11, |i| match i {
        0 => Err(CountsError::NumericalRange),
        5 => Err(nereids_core::solver::PixelWorkerStopped { pixel: i }.into()),
        _ => Ok(i),
    });
    assert!(matches!(
        failed,
        Err((Some(5), Reason::Model(CountsError::WorkerStopped(_))))
    ));
    let p = Parameter {
        initial: 0.,
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
    };
    let l = Layout::new(&[p], 1, &[Pixel]).unwrap();
    damping::check(&l);
    let quadratic = |_: usize, x: &[f64]| {
        Ok(Terms {
            score: vec![-x[0]],
            rows: vec![vec![1., -x[0]]],
            loss: x[0] * x[0] / 2.,
            ..Terms::zero(1)
        })
    };
    let mut stationary = l.solve(vec![vec![0.]; 12], &two, quadratic).unwrap();
    assert!(stationary.verified);
    assert_eq!(stationary.optimum, JointOptimum::Verified(0.));
    calls.set(0);
    let during_curvature = FitControl {
        progress: &|_, _, _| {
            calls.set(calls.get() + 1);
            calls.get() == 16
        },
        ..two
    };
    let stop = l
        .verify(
            &mut stationary,
            &during_curvature,
            quadratic,
            |_| unreachable!(),
        )
        .unwrap_err();
    assert!(matches!(stop.reason, Reason::Cancelled) && !stationary.verified);
    let half = l
        .solve(vec![vec![0.]], &two, |_, x| {
            if x[0] >= 4e-7 {
                return Err(CountsError::NumericalRange);
            }
            let r = 5e-7 - 2. * x[0];
            Ok(Terms {
                score: vec![r],
                rows: vec![vec![1., r]],
                loss: r * r / 4.,
                ..Terms::zero(1)
            })
        })
        .unwrap();
    assert_eq!(half.x[0], [2.5e-7]);
    assert_eq!(half.accepted_steps, [JointAcceptance::Score]);
    let weak = Parameter {
        initial: -0.01,
        lower: -0.05,
        upper: 0.05,
    };
    let weak = Layout::new(&[weak], 0, &[Pixel]).unwrap();
    for scale in [1e-5, 5e-6] {
        let f = weak
            .solve(vec![vec![-0.01]], &FitControl::new(10), |_, x| {
                let r = scale * (0.06 - x[0]);
                Ok(Terms {
                    rows: vec![vec![scale, r]],
                    score: vec![scale * r],
                    loss: 0.5 * r * r,
                    linear: vec![],
                    reduction: None,
                    sensitivity: vec![],
                    observations: vec![],
                })
            })
            .unwrap();
        assert_eq!(f.x[0], [0.05]);
        assert_eq!(f.step.local[0].active, [Some(crate::ActiveBound::Upper)]);
        assert_eq!(f.step.lambda, 0.);
        assert!(f.step.conditional());
        assert!((f.deviance - (scale * 0.01).powi(2)).abs() < 1e-26);
        assert_eq!(f.termination, CountsTermination::Stationary);
    }
    let f = l
        .solve(vec![vec![0.]], &FitControl::new(10), |_, x| {
            let r = 5e-7 - x[0];
            Ok(Terms {
                rows: vec![vec![1. + x[0], r]],
                score: vec![(1. + x[0]) * r],
                loss: 0.5 * r * r,
                linear: vec![],
                reduction: None,
                sensitivity: vec![],
                observations: vec![],
            })
        })
        .unwrap();
    assert_eq!(f.x[0], [5e-7]);
    assert_eq!(f.deviance, 0.);
    assert!((f.step.local[0].cov[0][0] - (1. + 5e-7_f64).powi(-2)).abs() < 1e-14);

    let ctl = FitControl::new(10);
    let solve = |slope: f64| {
        l.solve(vec![vec![0.]], &ctl, |_, x| {
            let r = 2e-6 - slope * x[0];
            Ok(Terms {
                rows: vec![vec![1., r]],
                score: vec![r],
                loss: 1.,
                linear: vec![],
                reduction: None,
                sensitivity: vec![],
                observations: vec![(0., 1e6)],
            })
        })
    };
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let stagnant = l
        .solve(vec![vec![0.]], &ctl, |_, _| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Terms {
                rows: vec![vec![1., 2e-6]],
                score: vec![2e-6],
                loss: 1.,
                linear: vec![],
                reduction: None,
                sensitivity: vec![],
                observations: vec![(0., 1e6)],
            })
        })
        .err()
        .unwrap();
    assert_eq!(calls.into_inner(), 2);
    assert_eq!(stagnant.x[0], [0.]);
    assert!(matches!(stagnant.reason, Reason::NoProgressAtResolution));
    let slow = solve(0.35).unwrap();
    assert_eq!(slow.accepted_steps, [JointAcceptance::Score; 2]);
    assert!((slow.step.lambda - 0.65 * 8.45e-7).abs() < 1e-18);
    let pair = |x: f64| {
        let mut a = Terms::zero(1);
        let offset = 16777216.;
        let mu = (offset + 10000. + 1.000003 * x) - offset;
        a.observe(10100., mu, &[1.000003], &[p]).unwrap();
        a.observe(10100., 10000. - x, &[-1.], &[p]).unwrap();
        a
    };
    let initial = pair(0.);
    let d = 0.00014999955;
    assert!(initial.improvement(&pair(d)) < 0.);
    let first = std::sync::OnceLock::new();
    let answer = l
        .solve(vec![vec![0.]], &FitControl::new(1), |_, x| {
            if x[0] != 0. {
                first.get_or_init(|| x[0]);
            }
            Ok(pair(x[0]))
        })
        .unwrap();
    assert!((first.get().unwrap() - d).abs() < 1e-12);
    assert!((answer.x[0][0] - 0.0001484995545006851).abs() < 2_f64.powi(-28));
    assert_eq!(answer.accepted_steps, [JointAcceptance::Score]);
    let adverse = l.solve(vec![vec![0.]], &ctl, |_, x| {
        let (a, r) = if x[0] == 0. {
            (1., 2e-6)
        } else {
            (8., -0.75e-6)
        };
        Ok(Terms {
            rows: vec![vec![a, r]],
            score: vec![a * r],
            loss: 1.,
            linear: vec![],
            reduction: None,
            sensitivity: vec![],
            observations: vec![(0., 1e6)],
        })
    });
    let stopped = adverse.err().unwrap();
    assert_eq!(stopped.x[0], [0.]);
    assert_eq!(stopped.deviance, Some(2.));
    assert!(stopped.excluded.is_empty() && stopped.pixel.is_none());
    assert!(matches!(
        stopped,
        Stop {
            reason: Reason::NoProgress,
            iterations: 0,
            ..
        }
    ));
    let armijo = l
        .solve(vec![vec![0.]], &ctl, |_, x| {
            let r = 2e-6 - 0.25 * x[0];
            let scale = if x[0] == 0. { 1. } else { 0.5 };
            Ok(Terms {
                rows: vec![vec![scale, r / scale]],
                score: vec![r],
                loss: 1. - 2e-6 * x[0] + 0.125 * x[0] * x[0],
                linear: vec![],
                reduction: None,
                sensitivity: vec![],
                observations: vec![],
            })
        })
        .unwrap();
    assert_eq!(
        armijo.accepted_steps,
        [JointAcceptance::Likelihood, JointAcceptance::Score]
    );
    let fit = solve(1.).unwrap();
    assert_eq!(fit.iterations, 1);
    assert_eq!(fit.termination, CountsTermination::Stationary);
    assert!(fit.verified);
    assert_eq!(fit.x[0], [2e-6]);
    let shorter = solve(2.).unwrap();
    assert_eq!(shorter.x[0], [1e-6]);
    assert_eq!(shorter.accepted_steps, [JointAcceptance::Score]);
    let stuck = l
        .solve(vec![vec![1e20]], &ctl, |_, _| {
            Ok(Terms {
                rows: vec![vec![1., 1.]],
                score: vec![1.],
                ..Terms::zero(1)
            })
        })
        .unwrap();
    assert!(!stuck.verified);
    assert_eq!(stuck.termination, CountsTermination::Roundoff);
    let layout = Layout::new(&[p, p], 1, &[Pixel, Pixel]).unwrap();
    let valley = layout.solve(vec![vec![100.; 2]], &ctl, |_, x| {
        let r = 1. - 1e-12_f64;
        let a = 1e6 * ((1. - r) * (1. + r)).sqrt();
        Ok(Terms {
            rows: vec![vec![1e6, 1e6 * r, 1e-9], vec![0., a, -(1. + r) * 1e-3 / a]],
            score: vec![0.001, -0.001],
            loss: 1. + 1e18 * ((x[0] - 100.).powi(2) + (x[1] - 100.).powi(2))
                - 1e-3 * (x[0] - x[1]),
            linear: vec![],
            reduction: None,
            sensitivity: vec![],
            observations: vec![],
        })
    });
    assert!(matches!(
        valley,
        Err(Stop {
            reason: Reason::NoProgress,
            ..
        })
    ));
    let failure = l.solve(vec![vec![0.]; 2], &ctl, |i, _| {
        if i == 1 {
            Err(CountsError::NoCounts)
        } else {
            Ok(Terms::zero(1))
        }
    });
    assert!(matches!(
        failure,
        Err(Stop {
            pixel: Some(1),
            reason: Reason::Model(CountsError::NoCounts),
            ..
        })
    ));
    assert!(
        matches!(solve(0.9),Ok(Solution{deviance:2., step:Step{lambda,..},losses,..}) if lambda<TOL && losses==[1.])
    );
}
