use super::local::{Local, block, dot};
use super::score::Terms;
use super::*;
use crate::{ActiveBound, CountsTermination, FitControl};

pub(super) struct Step {
    pub local: Vec<Local>,
    pub common: Matrix,
    pub active: Vec<Option<ActiveBound>>,
    pub delta: Matrix,
}

#[derive(Debug)]
pub(super) enum Stop {
    Model(CountsError),
    Cancelled,
    Limit,
    NoProgress,
}

impl From<CountsError> for Stop {
    fn from(error: CountsError) -> Self {
        Self::Model(error)
    }
}

pub(super) struct Solution {
    pub x: Matrix,
    pub step: Step,
    pub termination: CountsTermination,
    pub iterations: usize,
    pub deviance: f64,
    pub score_norm: f64,
    pub local_score: f64,
    pub shared_score: f64,
}

impl Layout {
    pub(super) fn step(&self, x: &Matrix, t: &[Terms]) -> Result<Step, CountsError> {
        let m = self.shared.len();
        let mut local = Vec::new();
        let mut score = vec![0.; self.parameters.len()];
        let mut info = vec![vec![0.; m]; m];
        let mut rhs = vec![0.; m];
        let mut scale = vec![0.; m];
        for (row, pixel) in x.iter().zip(t) {
            let l = self.local_step(row, pixel)?;
            for (a, &i) in self.shared.iter().enumerate() {
                score[i] += pixel.score[i];
                scale[a] += pixel.info[i][i];
                rhs[a] += pixel.score[i];
                for (b, &j) in self.shared.iter().enumerate() {
                    info[a][b] += pixel.info[i][j];
                }
                for (k, &j) in self.local.iter().enumerate() {
                    rhs[a] += l.loading[k][a] * pixel.score[j];
                    for (cell, v) in info[a].iter_mut().zip(&l.loading[k]) {
                        *cell += pixel.info[i][j] * v;
                    }
                }
            }
            local.push(l);
        }
        for i in 0..m {
            if info[i][i] <= scale[i] * f64::EPSILON * (m + self.local.len()) as f64 {
                info[i][i] = 0.;
            }
        }
        let (common, active) = block(&info, &self.shared, &self.parameters, &x[0], &score)?;
        let shared: Vec<_> = common.iter().map(|c| dot(c, &rhs)).collect();
        let mut delta = vec![vec![0.; self.parameters.len()]; x.len()];
        for (d, l) in delta.iter_mut().zip(&local) {
            for (k, &i) in self.local.iter().enumerate() {
                d[i] = l.shift[k] + dot(&l.loading[k], &shared);
            }
            for (&i, &s) in self.shared.iter().zip(&shared) {
                d[i] = s;
            }
        }
        Ok(Step {
            local,
            common,
            active,
            delta,
        })
    }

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
        let profile = |v: &Matrix| {
            v.iter()
                .enumerate()
                .map(|(i, r)| evaluate(i, r))
                .collect::<Result<Vec<_>, _>>()
        };
        let mut t = profile(&x)?;
        let mut change = 0.;
        for iterations in 0..=control.max_iterations {
            let deviance = 2. * t.iter().map(|p| p.loss).sum::<f64>();
            if (control.progress)(iterations, deviance, change) {
                return Err(Stop::Cancelled);
            }
            let step = self.step(&x, &t)?;
            let gain: f64 = t
                .iter()
                .zip(&step.delta)
                .map(|(p, d)| dot(&p.score, d))
                .sum();
            if !deviance.is_finite() || !gain.is_finite() || gain < 0. {
                return Err(CountsError::NumericalRange.into());
            }
            let mut local_score = 0_f64;
            for (p, l) in t.iter().zip(&step.local) {
                for (&i, state) in self.local.iter().zip(&l.active) {
                    if state.is_none() {
                        local_score = local_score.max(p.score[i].abs() / p.info[i][i].sqrt());
                    }
                }
            }
            let mut shared_score = 0_f64;
            for (&i, state) in self.shared.iter().zip(&step.active) {
                if state.is_none() {
                    let sum = t.iter().map(|p| p.score[i]).sum::<f64>();
                    let info = t.iter().map(|p| p.info[i][i]).sum::<f64>();
                    shared_score = shared_score.max(sum.abs() / info.sqrt());
                }
            }
            let score_norm = gain.sqrt();
            if score_norm < 1e-4 && local_score < 2e-9 && shared_score < 2e-6 {
                return Ok(Solution {
                    x,
                    step,
                    iterations,
                    deviance,
                    termination: CountsTermination::Stationary,
                    score_norm,
                    local_score,
                    shared_score,
                });
            }
            if iterations == control.max_iterations {
                return Err(Stop::Limit);
            }
            let mut direction = step.delta.clone();
            let mut roundoff = false;
            let mut accepted = false;
            for k in 0..40 {
                let trial: Matrix = x
                    .iter()
                    .zip(&direction)
                    .map(|(r, d)| self.trial(r, d, 0.5_f64.powi(k)))
                    .collect();
                let diff: Matrix = trial
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a.iter().zip(b).map(|(u, v)| u - v).collect())
                    .collect();
                let slope: f64 = t.iter().zip(&diff).map(|(p, d)| dot(&p.score, d)).sum();
                if slope <= 0. {
                    direction = self.gradient(&t);
                    continue;
                }
                let next = match profile(&trial) {
                    Ok(next) => next,
                    Err(CountsError::InvalidBin { .. } | CountsError::NumericalRange) => continue,
                    Err(error) => return Err(error.into()),
                };
                let improvement: f64 = t.iter().zip(&next).map(|(p, q)| p.loss - q.loss).sum();
                if improvement >= 1e-4 * slope {
                    change = diff
                        .iter()
                        .flatten()
                        .zip(x.iter().flatten())
                        .map(|(d, v)| d.abs() / (1. + v.abs()))
                        .fold(0., f64::max);
                    x = trial;
                    t = next;
                    accepted = true;
                    break;
                }
                let resolution = 4. * f64::EPSILON * deviance;
                roundoff |= improvement.abs() <= resolution && gain <= resolution;
            }
            if !accepted {
                if roundoff {
                    return Ok(Solution {
                        x,
                        step,
                        iterations,
                        deviance,
                        termination: CountsTermination::Roundoff,
                        score_norm,
                        local_score,
                        shared_score,
                    });
                }
                return Err(Stop::NoProgress);
            }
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
            score: vec![1., 1.],
            info: vec![vec![1., 0.], vec![0., 1.]],
            loss: 1.,
        })
    });
    assert!(matches!(stalled, Err(Stop::NoProgress)));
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
        Err(Stop::Limit)
    ));
    let cancelled = FitControl {
        progress: &|_, _, _| true,
        ..control
    };
    assert!(matches!(
        layout.solve(start.clone(), &cancelled, f),
        Err(Stop::Cancelled)
    ));
    assert!(matches!(
        layout.solve(start.clone(), &control, |_, _| Ok(Terms::zero(2))),
        Err(Stop::Model(CountsError::Unidentifiable(_)))
    ));
    let rounded = layout
        .solve(start.clone(), &control, |_, _| {
            Ok(Terms {
                score: vec![1., 1.],
                info: vec![vec![1., 0.], vec![0., 1.]],
                loss: 1e20,
            })
        })
        .unwrap();
    assert_eq!(rounded.termination, CountsTermination::Roundoff);
    layout.parameters[0].lower = 1.;
    let bounded = layout.solve(start, &control, f).unwrap();
    assert_eq!(bounded.x[0][0], 1.);
    assert_eq!(bounded.step.local[0].active[0], Some(ActiveBound::Lower));
    assert!(f(0, &bounded.x[0]).unwrap().score[0] < 0.);
}
