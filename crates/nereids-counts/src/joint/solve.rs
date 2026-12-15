mod damping;
use super::faces::TOL;
use super::score::Terms;
use super::step::{Step, dot};
use super::*;
use crate::{CountsTermination, FitControl};

#[derive(Debug)]
pub(super) enum Reason {
    Limit,
    NoProgress,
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
    pub(super) x: Matrix,
    pub(super) step: Step,
    pub(super) termination: CountsTermination,
    pub(super) iterations: usize,
    pub(super) deviance: f64,
    pub(super) damped_pixels: usize,
    pub(super) max_damping: f64,
    pub(super) unresolved: Vec<(Option<usize>, usize)>,
    pub(super) damping: Vec<f64>,
    pub(super) losses: Vec<f64>,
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

impl Layout {
    pub(super) fn solve(
        &self,
        x: Matrix,
        control: &FitControl<'_>,
        evaluate: impl Fn(usize, &[f64]) -> Result<Terms, CountsError>,
    ) -> Result<Solution, Stop> {
        let n = x.len();
        self.solve_with(x, control, evaluate, vec![0.; n])
    }
    pub(super) fn solve_with(
        &self,
        mut x: Matrix,
        control: &FitControl<'_>,
        evaluate: impl Fn(usize, &[f64]) -> Result<Terms, CountsError>,
        mut damping: Vec<f64>,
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
        let profile = |v: &Matrix| {
            v.iter()
                .enumerate()
                .map(|(i, r)| evaluate(i, r).map_err(|e| (i, e)))
                .collect::<Result<Vec<_>, _>>()
        };
        let mut t = profile(&x).map_err(|(i, e)| Stop {
            x: x.clone(),
            pixel: Some(i),
            ..e.into()
        })?;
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
            let full = self.trial(&x, &step, if done { 0. } else { 1. });
            if full == x {
                let unresolved = self
                    .unresolved(&t)
                    .map_err(|(i, e)| fail(Reason::Model(e), i))?;
                return Ok(Solution {
                    unresolved,
                    x,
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
            if done {
                (damped_pixels, max_damping) = (0, 0.);
                t = profile(&full).map_err(|(i, e)| fail(Reason::Model(e), Some(i)))?;
                x = full;
                continue;
            }
            let near = 0.5 * step.lambda.powi(2) <= resolution(&t);
            (damped_pixels, max_damping) = (0, 0.);
            if damping.iter().any(|&x| x > 0.) {
                let delta = self
                    .direction(&mut t, &step, &damping)
                    .map_err(|(i, e)| fail(Reason::Model(e), i))?;
                let raw = std::mem::replace(&mut step.delta, delta);
                if self.trial(&x, &step, 1.) == x {
                    step.delta = raw;
                } else {
                    for (i, l) in step.local.iter().enumerate() {
                        if damping[i] > 0.
                            && l.active
                                .iter()
                                .zip(&l.missing)
                                .any(|(a, m)| a.is_none() && !m)
                        {
                            damped_pixels += 1;
                            max_damping = f64::max(max_damping, damping[i]);
                        }
                    }
                }
            }
            let mut accepted = None;
            let mut invalid = None;
            for k in 0..if near { 1 } else { 40 } {
                let v = self.trial(&x, &step, 0.5_f64.powi(k));
                let slope = t
                    .iter()
                    .zip(&v)
                    .zip(&x)
                    .map(|((p, a), b)| {
                        let d: Vec<_> = a.iter().zip(b).map(|(u, v)| u - v).collect();
                        dot(&p.score, &d)
                    })
                    .sum::<f64>();
                if slope <= 0. || !slope.is_finite() {
                    break;
                }
                let next = match profile(&v) {
                    Ok(next) => next,
                    Err((i, CountsError::InvalidBin { .. } | CountsError::NumericalRange)) => {
                        invalid = Some(i);
                        continue;
                    }
                    Err((i, e)) => return Err(fail(Reason::Model(e), Some(i))),
                };
                let accept = if near {
                    self.step(&v, &next)
                        .map_err(|(i, e)| fail(Reason::Model(e), i))?
                        .lambda
                        <= 0.5 * step.lambda
                } else {
                    let gain: f64 = t.iter().zip(&next).map(|(a, b)| a.improvement(b)).sum();
                    gain.is_finite() && gain >= 1e-4 * slope
                };
                if accept {
                    if !self.local.is_empty() {
                        for (i, mu) in damping.iter_mut().enumerate() {
                            let mut center = x[i].clone();
                            for &j in &self.shared {
                                center[j] = v[i][j];
                            }
                            let d: Vec<_> = v[i].iter().zip(&center).map(|(a, b)| a - b).collect();
                            if center == x[i] {
                                *mu = damping::update(*mu, &t[i], &next[i], &d);
                            } else {
                                match evaluate(i, &center) {
                                    Ok(mid) => *mu = damping::update(*mu, &mid, &next[i], &d),
                                    Err(
                                        CountsError::InvalidBin { .. }
                                        | CountsError::NumericalRange,
                                    ) => (),
                                    Err(e) => return Err(fail(Reason::Model(e), Some(i))),
                                }
                            }
                        }
                    }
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
    let p = Parameter {
        initial: 0.,
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
    };
    let l = Layout::new(&[p], 1, &[Pixel]).unwrap();
    damping::check(&l);
    let ctl = FitControl::new(10);
    let solve = |slope: f64| {
        l.solve(vec![vec![0.]], &ctl, |_, x| {
            let r = 2e-6 - slope * x[0];
            Ok(Terms {
                rows: vec![vec![1., r]],
                score: vec![r],
                loss: 1.,
                observations: vec![(0., 1e6)],
            })
        })
    };
    let fit = solve(1.).unwrap();
    assert_eq!(fit.iterations, 1);
    assert_eq!(fit.termination, CountsTermination::Stationary);
    assert_eq!(fit.x[0], [2e-6]);
    let stop = solve(2.).err().unwrap();
    assert!(matches!(stop.reason, Reason::NoProgress));
    assert_eq!(stop.x[0], [0.]);
    assert_eq!(stop.iterations, 0);
    assert!(stop.excluded.is_empty() && stop.pixel.is_none());
    assert_eq!(stop.deviance, Some(2.));
    let stuck = l
        .solve(vec![vec![1e20]], &ctl, |_, _| {
            Ok(Terms {
                rows: vec![vec![1., 1.]],
                score: vec![1.],
                ..Terms::zero(1)
            })
        })
        .unwrap();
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
