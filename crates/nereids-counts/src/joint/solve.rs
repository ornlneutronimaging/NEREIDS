use super::local::dot;
use super::score::Terms;
use super::step::Step;
use super::*;
use crate::{ActiveBound, CountsTermination, FitControl};

#[derive(Debug)]
pub(super) enum Reason {
    Cancelled,
    Limit,
    NoProgress,
    Model(CountsError),
}
#[derive(Debug)]
pub(super) struct Stop {
    pub(super) reason: Reason,
    pub(super) x: Matrix,
    pub(super) iterations: usize,
    pub(super) deviance: Option<f64>,
    pub(super) last_invalid: Option<CountsError>,
}
impl From<CountsError> for Stop {
    fn from(error: CountsError) -> Self {
        Self {
            reason: Reason::Model(error),
            x: vec![],
            iterations: 0,
            deviance: None,
            last_invalid: None,
        }
    }
}
pub(super) struct Solution {
    pub(super) x: Matrix,
    pub(super) step: Step,
    pub(super) termination: CountsTermination,
    pub(super) iterations: usize,
    pub(super) deviance: f64,
    pub(super) score_norm: f64,
    pub(super) losses: Vec<f64>,
    pub(super) local_score: f64,
    pub(super) shared_score: f64,
}

impl Layout {
    fn gradient(&self, t: &[Terms]) -> Matrix {
        let mut d = vec![vec![0.; self.parameters.len()]; t.len()];
        for (row, terms) in d.iter_mut().zip(t) {
            for &i in &self.local {
                if terms.info[i][i] > 0. {
                    row[i] = terms.score[i] / terms.info[i][i];
                }
            }
        }
        for &i in &self.shared {
            let s = t.iter().map(|p| p.score[i]).sum::<f64>();
            let a = t.iter().map(|p| p.info[i][i]).sum::<f64>();
            for row in &mut d {
                row[i] = if a > 0. { s / a } else { 0. };
            }
        }
        d
    }

    pub(super) fn solve(
        &self,
        mut x: Matrix,
        control: &FitControl<'_>,
        evaluate: impl Fn(usize, &[f64]) -> Result<Terms, CountsError>,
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
            return Err(CountsError::InvalidInput(
                "Invalid map starts or inconsistent shared terms.",
            )
            .into());
        }
        for row in &mut x {
            *row = self.trial(row, &vec![0.; row.len()], 1.);
        }
        let profile = |v: &Matrix| {
            v.iter()
                .enumerate()
                .map(|(i, r)| evaluate(i, r))
                .collect::<Result<Vec<_>, _>>()
        };
        let mut t = profile(&x).map_err(|e| Stop {
            x: x.clone(),
            ..e.into()
        })?;
        let mut change = 0.;
        for iterations in 0..=control.max_iterations {
            let deviance = 2. * t.iter().map(|p| p.loss).sum::<f64>();
            let fail = |reason| Stop {
                reason,
                x: x.clone(),
                iterations,
                deviance: Some(deviance),
                last_invalid: None,
            };
            if (control.progress)(iterations, deviance, change) {
                return Err(fail(Reason::Cancelled));
            }
            if !deviance.is_finite() {
                return Err(fail(Reason::Model(CountsError::NumericalRange)));
            }
            let step = self.step(&x, &t).map_err(|e| fail(Reason::Model(e)))?;
            let score_norm = step.gain.sqrt();
            let local_score = step.local_score;
            let shared_score = step.shared_score;
            let stationary = score_norm < 1e-4 && local_score < 2e-9 && shared_score < 2e-9;
            if !stationary && iterations == control.max_iterations {
                return Err(fail(Reason::Limit));
            }
            let mut roundoff = false;
            let mut last_invalid = None;
            let mut accepted = None;
            if !stationary {
                'search: for fallback in [false, true] {
                    let gradient;
                    let direction = if fallback {
                        gradient = self.gradient(&t);
                        &gradient
                    } else {
                        &step.delta
                    };
                    for k in 0..40 {
                        let trial: Matrix = x
                            .iter()
                            .zip(direction)
                            .map(|(r, d)| self.trial(r, d, 0.5_f64.powi(k)))
                            .collect();
                        let diff: Matrix = trial
                            .iter()
                            .zip(&x)
                            .map(|(a, b)| a.iter().zip(b).map(|(u, v)| u - v).collect())
                            .collect();
                        let slope: f64 = t.iter().zip(&diff).map(|(p, d)| dot(&p.score, d)).sum();
                        if slope <= 0. {
                            roundoff |=
                                k == 0 && diff.iter().flatten().all(|&d| d == 0.) && fallback;
                            break;
                        }
                        let next = match profile(&trial) {
                            Ok(next) => next,
                            Err(
                                e @ (CountsError::InvalidBin { .. } | CountsError::NumericalRange),
                            ) => {
                                last_invalid = Some(e);
                                continue;
                            }
                            Err(error) => return Err(fail(Reason::Model(error))),
                        };
                        let improvement: f64 =
                            t.iter().zip(&next).map(|(p, q)| p.improvement(q)).sum();
                        if improvement >= 1e-4 * slope {
                            change = diff
                                .iter()
                                .flatten()
                                .zip(x.iter().flatten())
                                .map(|(d, v)| d.abs() / (1. + v.abs()))
                                .fold(0., f64::max);
                            accepted = Some((trial, next));
                            break 'search;
                        }
                        let resolution = 4. * f64::EPSILON * deviance;
                        roundoff |= improvement.abs() <= resolution && step.gain <= resolution;
                    }
                }
            }
            if let Some((trial, next)) = accepted {
                x = trial;
                t = next;
                continue;
            }
            if !stationary && !roundoff {
                return Err(Stop {
                    last_invalid,
                    ..fail(Reason::NoProgress)
                });
            }
            return Ok(Solution {
                losses: t.iter().map(|p| p.loss).collect(),
                x,
                step,
                iterations,
                deviance,
                termination: if stationary {
                    CountsTermination::Stationary
                } else {
                    CountsTermination::Roundoff
                },
                score_norm,
                local_score,
                shared_score,
            });
        }
        unreachable!()
    }
}
pub(crate) fn check_solve() {
    use super::local::{line_layout, line_terms};
    let mut layout = line_layout(Role::Shared);
    let y = [[80., 50.], [120., 25.]];
    let start = vec![vec![3., 0.2]; 2];
    let control = FitControl::new(80);
    let f = |i: usize, x: &[f64]| Ok(line_terms(y[i], x));
    let fit = layout.solve(start.clone(), &control, f).unwrap();
    assert!(fit.iterations > 0 && fit.deviance.is_finite());
    assert_eq!(fit.step.active, [None]);
    let exact = layout
        .solve(
            vec![vec![2_f64.ln(), 0.5], vec![4_f64.ln(), 0.5]],
            &control,
            f,
        )
        .unwrap();
    assert_eq!(exact.termination, CountsTermination::Stationary);
    assert_eq!(exact.iterations, 0);
    assert!(exact.score_norm < 1e-4 && exact.local_score < 2e-9 && exact.shared_score < 2e-6);
    let stalled = layout.solve(start.clone(), &control, |_, _| {
        Ok(Terms {
            observations: vec![],
            score: vec![1., 1.],
            info: vec![vec![1., 0.], vec![0., 1.]],
            loss: 1.,
        })
    });
    assert!(matches!(
        stalled,
        Err(Stop {
            reason: Reason::NoProgress,
            ..
        })
    ));
    let independent = line_layout(Role::Pixel)
        .solve(start.clone(), &control, f)
        .unwrap();
    assert!((independent.x[0][0] - 1.6_f64.ln()).abs() < 1e-7);
    assert!((independent.x[1][0] - 4.8_f64.ln()).abs() < 1e-7);
    assert_eq!(fit.step.local.len(), 2);
    assert!((fit.step.common[0][0] - 0.0025).abs() < 1e-8);
    let reverse = layout
        .solve(start.clone(), &control, |i, x| f(1 - i, x))
        .unwrap();
    for (i, v) in [2_f64.ln(), 4_f64.ln()].iter().enumerate() {
        assert!((fit.x[i][0] - v).abs() < 1e-7);
        assert!((reverse.x[1 - i][0] - v).abs() < 1e-7);
        assert!((fit.x[i][1] - 0.5).abs() < 1e-7);
    }
    assert!(matches!(
        layout.solve(start.clone(), &FitControl::new(0), f),
        Err(Stop {
            reason: Reason::Limit,
            ..
        })
    ));
    let cancelled = FitControl {
        progress: &|_, _, _| true,
        ..control
    };
    assert!(matches!(
        layout.solve(start.clone(), &cancelled, f),
        Err(Stop {
            reason: Reason::Cancelled,
            ..
        })
    ));
    assert!(matches!(
        layout.solve(start.clone(), &control, |_, _| Ok(Terms::zero(2))),
        Err(Stop {
            reason: Reason::Model(CountsError::UnidentifiableParameters(_)),
            ..
        })
    ));
    let rounded = layout
        .solve(start.clone(), &control, |_, _| {
            Ok(Terms {
                observations: vec![],
                score: vec![1., 1.],
                info: vec![vec![1., 0.], vec![0., 1.]],
                loss: 1e20,
            })
        })
        .unwrap();
    assert_eq!(rounded.termination, CountsTermination::Roundoff);
    let tiny = layout
        .solve(vec![vec![1e16, 1.]], &control, |_, _| {
            let mut t = Terms::zero(2);
            t.info = vec![vec![1., 0.], vec![0., 1.]];
            t.score[0] = 1.;
            Ok(t)
        })
        .unwrap();
    assert_eq!(tiny.termination, CountsTermination::Roundoff);
    assert_eq!(tiny.x[0][0], 1e16);
    let fallback = line_layout(Role::Pixel)
        .solve(vec![vec![1., 2. - 1e-10]], &control, |_, x| {
            let mut u = Terms::zero(2);
            u.info = vec![vec![1., 0.9], vec![0.9, 1.]];
            if x[0] == 1. {
                u.loss = 1.;
                u.score = vec![0.1, 1.];
            }
            Ok(u)
        })
        .unwrap();
    assert_eq!(fallback.x[0], [1.1, 2.]);
    let bad = layout.solve(start.clone(), &control, |i, x| {
        if x == start[i] {
            f(i, x)
        } else {
            Err(CountsError::NumericalRange)
        }
    });
    assert!(
        matches!(bad,Err(Stop{reason:Reason::NoProgress,iterations:0,deviance:Some(_),x,last_invalid:Some(CountsError::NumericalRange)}) if x==start)
    );
    assert_eq!(fit.termination, CountsTermination::Stationary);
    layout.parameters[0].lower = 1.;
    let bounded = layout.solve(start, &control, f).unwrap();
    assert_eq!(bounded.x[0][0], 1.);
    assert_eq!(bounded.step.local[0].active[0], Some(ActiveBound::Lower));
    assert!(f(0, &bounded.x[0]).unwrap().score[0] < 0.);
}
