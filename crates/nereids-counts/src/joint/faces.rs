use super::score::Terms;
use super::step::{Faces, Step};
use super::*;
use crate::ActiveBound;

pub(super) const TOL: f64 = 1e-6;

#[derive(Clone, Copy)]
struct Column {
    pixel: Option<usize>,
    term: usize,
    index: usize,
}

impl Column {
    fn flag(self, f: &mut Faces) -> &mut Option<ActiveBound> {
        match self.pixel {
            Some(i) => &mut f.local[i][self.term],
            None => &mut f.shared[self.term],
        }
    }
    fn error(self, s: &Step) -> Option<f64> {
        let var = match self.pixel {
            Some(i) => {
                let l = &s.local[i];
                if l.missing[self.term] {
                    return None;
                }
                l.cov[self.term][self.term]
                    + super::covariance::quadratic(&s.common, &l.loading[self.term])
            }
            None => s.common[self.term][self.term],
        };
        Some(var.sqrt())
    }
    fn face(self, p: Parameter, x: &Matrix, s: &Step) -> Option<ActiveBound> {
        let i = self.pixel.unwrap_or(0);
        let v = x[i][self.index];
        let d = s.delta[i][self.index];
        let e = TOL * self.error(s)?;
        let a = v - p.lower;
        let b = p.upper - v;
        if a <= b && a <= e && d <= e {
            Some(ActiveBound::Lower)
        } else if b <= a && b <= e && d >= -e {
            Some(ActiveBound::Upper)
        } else {
            None
        }
    }
}

impl Layout {
    fn columns(&self, n: usize) -> impl Iterator<Item = Column> + '_ {
        let shared = self.shared.iter().enumerate().map(|(term, &index)| Column {
            pixel: None,
            term,
            index,
        });
        shared.chain((0..n).flat_map(|i| {
            self.local
                .iter()
                .enumerate()
                .map(move |(term, &index)| Column {
                    pixel: Some(i),
                    term,
                    index,
                })
        }))
    }

    pub(super) fn unresolved(
        &self,
        t: &[Terms],
    ) -> Result<Vec<(Option<usize>, usize)>, (Option<usize>, CountsError)> {
        let free = self.restricted(t, &self.interior(t.len()))?;
        Ok(self
            .columns(t.len())
            .filter_map(|c| {
                let p = self.parameters[c.index];
                (c.error(&free)? > p.upper - p.lower).then_some((c.pixel, c.index))
            })
            .collect())
    }

    pub(super) fn step(
        &self,
        x: &Matrix,
        t: &[Terms],
    ) -> Result<Step, (Option<usize>, CountsError)> {
        let mut faces = self.interior(t.len());
        let mut s = self.restricted(t, &faces)?;
        let count = self.shared.len() + t.len() * self.local.len();
        for _ in 0..=2 * count {
            let mut added = false;
            for c in self.columns(t.len()) {
                if c.flag(&mut faces).is_none()
                    && let Some(face) = c.face(self.parameters[c.index], x, &s)
                {
                    *c.flag(&mut faces) = Some(face);
                    added = true;
                }
            }
            if added {
                s = self.restricted(t, &faces)?;
                continue;
            }
            let mut released = false;
            for c in self.columns(t.len()) {
                let Some(face) = c.flag(&mut faces).take() else {
                    continue;
                };
                let trial = self.restricted(t, &faces)?;
                if c.face(self.parameters[c.index], x, &trial) != Some(face) {
                    s = trial;
                    released = true;
                    break;
                }
                *c.flag(&mut faces) = Some(face);
            }
            if !released {
                return Ok(s);
            }
        }
        Err((
            None,
            CountsError::Unidentifiable("a stable set of active bounds"),
        ))
    }

    pub(super) fn trial(&self, x: &Matrix, step: &Step, scale: f64) -> Matrix {
        let mut trial = x.clone();
        for (i, row) in trial.iter_mut().enumerate() {
            let mut set = |j: usize, active| {
                let p = self.parameters[j];
                row[j] = match active {
                    Some(ActiveBound::Lower) => p.lower,
                    Some(ActiveBound::Upper) => p.upper,
                    _ => (x[i][j] + scale * step.delta[i][j]).clamp(p.lower, p.upper),
                };
            };
            for (&j, &state) in self.shared.iter().zip(&step.active) {
                set(j, state);
            }
            for (&j, &state) in self.local.iter().zip(&step.local[i].active) {
                set(j, state);
            }
        }
        trial
    }
}

pub(crate) fn check_faces() {
    use Role::*;
    let p = Parameter {
        initial: 0.,
        lower: 0.,
        upper: f64::INFINITY,
    };
    let q = Parameter {
        lower: f64::NEG_INFINITY,
        ..p
    };
    let l = Layout::new(&[q, p], 1, &[Pixel, Shared]).unwrap();
    let n = 10000;
    let t: Vec<_> = (0..n)
        .map(|_| Terms {
            rows: vec![vec![1., 1., -1.9e-9], vec![0., 1e-5, 1.9e-4]],
            ..Terms::zero(2)
        })
        .collect();
    let s = l.step(&vec![vec![0.; 2]; n], &t).unwrap();
    assert_eq!(s.active, [None]);
    let z = s.delta[0][1] / s.shared_variance(0).unwrap().value.sqrt();
    assert!((z - 0.019).abs() < 1e-10);
    let l = Layout::new(&[p, q], 1, &[Pixel, Pixel]).unwrap();
    let near = vec![vec![0_f64.next_up(), 1.]];
    let mut t = Terms {
        rows: vec![vec![1., 0., -1e-10], vec![0., 1., 0.]],
        ..Terms::zero(2)
    };
    let s = l.step(&near, std::slice::from_ref(&t)).unwrap();
    assert_eq!(s.local[0].active[0], Some(ActiveBound::Lower));
    assert!(s.local_variance(0, 0).is_none());
    assert!(s.local_variance(0, 1).unwrap().conditional);
    assert_eq!(l.trial(&near, &s, 0.)[0][0], 0.);
    let r = 1. - 1e-15_f64;
    let u = ((1. - r) * (1. + r)).sqrt();
    t.rows = vec![vec![r, 1., 0.], vec![u, 0., 1.9e-9 / u]];
    let s = l.step(&near, &[t]).unwrap();
    assert_eq!(s.local[0].active, [None, None]);
    assert!((s.lambda - 1.9e-9 / u).abs() < 1e-9);
}
