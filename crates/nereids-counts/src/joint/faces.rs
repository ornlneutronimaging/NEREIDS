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
    fn set(self, rows: &mut Matrix, v: f64) {
        if let Some(i) = self.pixel {
            rows[i][self.index] = v;
        } else {
            for r in rows {
                r[self.index] = v;
            }
        }
    }

    fn inward(
        self,
        t: &[Terms],
        d: &Matrix,
        side: ActiveBound,
        edges: &[super::domain::Edge],
        prices: &[f64],
    ) -> Result<bool, (Option<usize>, CountsError)> {
        let mut sum = 0.;
        let mut bound = 0.;
        let mut count = 0;
        let ids = self.pixel.map_or(0..t.len(), |i| i..i + 1);
        for i in ids {
            let n = d[i].len();
            if let Some(r) = &t[i].reduction
                && r.norms[self.index] > 0.
            {
                // Orthogonal rotations can cancel opposite contributions to a multiplier.
                let scale = r
                    .norms
                    .iter()
                    .zip(&d[i])
                    .map(|(u, v)| u * v.abs())
                    .sum::<f64>();
                bound += r.scale[self.index] + r.norms[self.index] * scale;
                count += r.removed;
            }
            for row in &t[i].rows {
                let v = row[self.index];
                if v == 0. {
                    continue;
                }
                let r = row[n] - super::step::dot(&row[..n], &d[i]);
                let size = row[..n]
                    .iter()
                    .zip(&d[i])
                    .fold(row[n].abs(), |a, (b, c)| a + (b * c).abs());
                sum += v * r;
                bound += v.abs() * size;
                count += 1;
            }
            for a in &t[i].linear {
                sum -= a[self.index];
                bound += a[self.index].abs();
                count += 1;
            }
            for (&(pixel, j), &price) in edges.iter().zip(prices) {
                if i == pixel {
                    let v = price * t[i].linear[j][self.index];
                    sum += v;
                    bound += v.abs();
                    count += 1;
                }
            }
            if !bound.is_finite() || !sum.is_finite() {
                return Err((Some(i), CountsError::NumericalRange));
            }
        }
        let inward = if side == ActiveBound::Lower {
            sum
        } else {
            -sum
        };
        Ok(inward > bound * f64::EPSILON * (count + d[0].len() + 2) as f64)
    }
}

use nereids_core::records::JointRank;

pub(super) struct Evidence {
    pub(super) terms: Vec<(Option<usize>, usize)>,
    pub(super) shared: JointRank,
    pub(super) local: Vec<JointRank>,
}

fn evidence(noise: &[f64], covariance: &Matrix) -> JointRank {
    // Each inverse row norm is the conditional standard error of its column.
    let ratio = noise
        .iter()
        .enumerate()
        .map(|(k, e)| e * covariance[k][k].sqrt())
        .sum::<f64>();
    JointRank {
        certificate_ratio: ratio.is_finite().then_some(ratio),
        minimum_false_error: noise
            .iter()
            .map(|e| {
                let floor = e.recip();
                (floor.is_finite() && floor > 0.).then_some(floor)
            })
            .collect(),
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
        x: &Matrix,
        t: &[Terms],
    ) -> Result<Evidence, (Option<usize>, CountsError)> {
        let free = self.restricted(t, &self.linear_faces(x, t))?;
        let shared = evidence(&free.uncertainty, &free.common);
        let local: Vec<_> = t
            .iter()
            .zip(&free.local)
            .map(|(rows, block)| {
                let norms = rows
                    .reduction
                    .as_ref()
                    .map(|r| r.norms.clone())
                    .unwrap_or_else(|| super::qr::norms(&rows.rows, self.parameters.len()));
                let noise: Vec<_> = self
                    .local
                    .iter()
                    .map(|&j| 8. * f64::EPSILON * rows.row_count() as f64 * norms[j])
                    .collect();
                evidence(&noise, &block.cov)
            })
            .collect();
        let certified = |e: &JointRank| e.certificate_ratio.is_some_and(|v| v < 1.);
        let terms = self
            .columns(t.len())
            .filter_map(|c| {
                let p = self.parameters[c.index];
                let mut width = p.upper - p.lower;
                let supported = match c.pixel {
                    Some(i) => {
                        if !width.is_finite()
                            && let Some(&s) = t[i].sensitivity.get(c.index)
                        {
                            width = if s > 0. { 10. / s } else { 0. };
                        }
                        certified(&local[i])
                            && (certified(&shared)
                                || free.local[i].loading[c.term].iter().all(|&v| v == 0.))
                    }
                    None => certified(&shared),
                };
                let determined =
                    supported && c.error(&free).is_some_and(|v| v.is_finite() && v <= width);
                (!determined).then_some((c.pixel, c.index))
            })
            .collect();
        Ok(Evidence {
            terms,
            shared,
            local,
        })
    }

    pub(super) fn step(
        &self,
        x: &Matrix,
        t: &[Terms],
    ) -> Result<Step, (Option<usize>, CountsError)> {
        let n = self.shared.len() + t.len() * self.local.len();
        self.bounded(x, t, 10 * n + 1)
    }

    fn bounded(
        &self,
        x: &Matrix,
        t: &[Terms],
        limit: usize,
    ) -> Result<Step, (Option<usize>, CountsError)> {
        let mut faces = self.linear_faces(x, t);
        let mut current = vec![vec![0.; self.parameters.len()]; t.len()];
        let mut offset = current.clone();
        let mut edges = vec![];
        for iteration in 0..limit {
            let s = if iteration == 0 {
                self.restricted(t, &faces)?
            } else {
                self.restricted_at(t, &faces, &offset)?
            };
            let mut s = self.linear_step(s, t)?;
            let prices = self.domain_step(&mut s, t, &edges)?;
            let mut alpha = 1.;
            let mut hits = vec![];
            for c in self.columns(x.len()) {
                if c.flag(&mut faces).is_some() {
                    continue;
                }
                let i = c.pixel.unwrap_or(0);
                let j = c.index;
                let p = self.parameters[j];
                let end = s.delta[i][j];
                let start = current[i][j];
                let (bound, side) = if end <= p.lower - x[i][j] {
                    (p.lower, ActiveBound::Lower)
                } else if end >= p.upper - x[i][j] {
                    (p.upper, ActiveBound::Upper)
                } else {
                    continue;
                };
                if end == 0. && c.error(&s).is_none() {
                    continue;
                }
                let d = bound - x[i][j];
                let fraction = if start == end {
                    1.
                } else {
                    ((d - start) / (end - start)).clamp(0., 1.)
                };
                if fraction < alpha {
                    hits.clear();
                    alpha = fraction;
                }
                if fraction == alpha {
                    hits.push((c, side, d));
                }
            }
            let blocked = super::domain::blocker(&s, t, &current, &mut alpha);
            if !hits.is_empty() || blocked.is_some() {
                for (a, b) in current.iter_mut().flatten().zip(s.delta.iter().flatten()) {
                    *a += alpha * (*b - *a);
                }
                if let Some(edge) = blocked {
                    edges.push(edge);
                    continue;
                }
                for (c, side, d) in hits {
                    *c.flag(&mut faces) = Some(side);
                    c.set(&mut offset, d);
                    c.set(&mut current, d);
                }
                continue;
            }
            if let Some(k) = prices.iter().position(|&mu| mu < 0.) {
                edges.remove(k);
                current = s.delta;
                continue;
            }
            let mut release = None;
            for c in self.columns(x.len()) {
                if let Some(side) = *c.flag(&mut faces)
                    && c.inward(t, &s.delta, side, &edges, &prices)?
                {
                    release = Some(c);
                    break;
                }
            }
            let Some(c) = release else {
                super::linear::validate(&s, t)?;
                if t.iter().any(|p| !p.linear.is_empty()) {
                    for c in self.columns(t.len()) {
                        let i = c.pixel.unwrap_or(0);
                        let j = c.index;
                        let p = self.parameters[j];
                        if c.flag(&mut faces).is_some()
                            && s.delta[i][j] == 0.
                            && x[i][j] != p.lower
                            && x[i][j] != p.upper
                        {
                            let ids = c.pixel.map_or(0..t.len(), |k| k..k + 1);
                            if let Some(edge) = ids.into_iter().find_map(|k| {
                                t[k].linear
                                    .iter()
                                    .position(|a| {
                                        a[j] != 0. && a.iter().filter(|&&v| v != 0.).count() == 1
                                    })
                                    .map(|r| (k, r))
                            }) {
                                s.domain.push(edge);
                                match c.pixel {
                                    Some(k) => s.local[k].active[c.term] = None,
                                    None => s.active[c.term] = None,
                                }
                            }
                        }
                    }
                }
                return Ok(s);
            };
            *c.flag(&mut faces) = None;
            c.set(&mut offset, 0.);
            current = s.delta;
        }
        Err((
            None,
            CountsError::Unidentifiable("bounded scoring step iteration limit"),
        ))
    }
    pub(super) fn trial(&self, x: &Matrix, step: &Step, scale: f64) -> Matrix {
        let mut trial = x.clone();
        for (i, row) in trial.iter_mut().enumerate() {
            let mut set = |j: usize, active: Option<ActiveBound>| {
                let p = self.parameters[j];
                row[j] = match active.filter(|_| scale == 1.) {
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
    super::domain::check();
    check_blocking();
    enumerate_boxes();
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
    assert_eq!(l.trial(&near, &s, 0.), near);
    assert_eq!(l.trial(&near, &s, 1.)[0][0], 0.);
    let r = 1. - 1e-15_f64;
    let u = ((1. - r) * (1. + r)).sqrt();
    t.rows = vec![vec![r, 1., 0.], vec![u, 0., 1.9e-9 / u]];
    let s = l.step(&near, &[t]).unwrap();
    assert_eq!(s.local[0].active, [None, None]);
    assert!((s.lambda - 1.9e-9 / u).abs() < 1e-9);
}

fn check_blocking() {
    let p = Parameter {
        initial: 0.,
        lower: 0.,
        upper: 1e9,
    };
    let layout = Layout::new(&[p; 3], 0, &[Role::Pixel; 3]).unwrap();
    let h = 0.5_f64.sqrt();
    let w = (1. - 5e-13_f64).sqrt();
    let t = Terms {
        rows: vec![
            vec![h, 0., 0., -9.1 / h],
            vec![-h, h * 1e-6, h * 1e-6, 0.9 / h],
            vec![0., w, -w, 0.],
        ],
        ..Terms::zero(3)
    };
    let x = vec![vec![0.; 3]];
    assert!(layout.bounded(&x, std::slice::from_ref(&t), 1).is_err());
    let s = layout.step(&x, &[t]).unwrap();
    assert_eq!(s.local[0].active, [Some(ActiveBound::Lower), None, None]);
    assert!((s.lambda.powi(2) - 1.62).abs() < 1e-8);
    assert!((s.delta[0][1] / 9e5 - 1.).abs() < 1e-8);
    let l = Layout::new(&[p; 2], 0, &[Role::Pixel; 2]).unwrap();
    for x in [vec![0., 5.], vec![5., 0.]] {
        let x = vec![x];
        let t = Terms {
            rows: vec![vec![1., 1., -10.]],
            ..Terms::zero(2)
        };
        let s = l.step(&x, &[t]).unwrap();
        assert_eq!(s.local[0].active, [Some(ActiveBound::Lower); 2]);
        assert!((s.lambda.powi(2) - 75.).abs() < 1e-12);
        assert_eq!(l.trial(&x, &s, 1.)[0], [0., 0.]);
        assert_eq!(l.trial(&x, &s, 0.5)[0].iter().sum::<f64>(), 2.5);
    }
    let p = Parameter {
        lower: -0.05,
        upper: 0.05,
        ..p
    };
    let l = Layout::new(&[p], 0, &[Role::Pixel]).unwrap();
    let x = vec![vec![-0.01]];
    let s = l
        .step(
            &x,
            &[Terms {
                rows: vec![vec![5e-6, 3.1e-7]],
                ..Terms::zero(1)
            }],
        )
        .unwrap();
    assert_eq!(l.trial(&x, &s, 1.)[0][0], 0.05);
    let near = vec![vec![-0.05 + 1e-8]];
    let s = l
        .step(
            &near,
            &[Terms {
                rows: vec![vec![1., 1e-8]],
                ..Terms::zero(1)
            }],
        )
        .unwrap();
    assert_eq!(s.local[0].active, [None]);
    assert!(l.trial(&near, &s, 0.5)[0][0] > near[0][0]);
}

fn enumerate_boxes() {
    use super::step::dot;
    let p = Parameter {
        lower: -1.,
        upper: 1.,
        initial: 0.,
    };
    let l = Layout::new(&[p; 3], 0, &[Role::Pixel, Role::Shared, Role::Shared]).unwrap();
    let mut state = 97_u64;
    let mut draw = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / 4503599627370496. - 1.
    };
    for _ in 0..64 {
        let rows: Matrix = (0..7)
            .map(|_| {
                let a = draw();
                vec![a, a + 1e-4 * draw(), draw(), 3. * draw()]
            })
            .collect();
        let value = |x: &[f64]| {
            rows.iter()
                .map(|r| (r[3] - dot(&r[..3], x)).powi(2))
                .sum::<f64>()
        };
        let mut info = vec![vec![0.; 3]; 3];
        for r in &rows {
            for i in 0..3 {
                for j in 0..3 {
                    info[i][j] += r[i] * r[j];
                }
            }
        }
        let mut best = value(&[0.; 3]);
        for mut code in 0..27 {
            let mut x = vec![0.; 3];
            let mut free = vec![];
            for (i, v) in x.iter_mut().enumerate() {
                match code % 3 {
                    0 => free.push(i),
                    1 => *v = -1.,
                    _ => *v = 1.,
                }
                code /= 3;
            }
            if !free.is_empty() {
                let cov = super::inverse(&info, &free).unwrap();
                let rhs: Vec<_> = free
                    .iter()
                    .map(|&i| {
                        rows.iter()
                            .map(|r| r[i] * (r[3] - dot(&r[..3], &x)))
                            .sum::<f64>()
                    })
                    .collect();
                for (&i, v) in free.iter().zip(cov) {
                    x[i] = dot(&v, &rhs);
                }
            }
            if x.iter().all(|v| v.abs() <= 1.) {
                best = best.min(value(&x));
            }
        }
        let t = Terms {
            rows: rows.clone(),
            ..Terms::zero(3)
        };
        let s = l.step(&vec![vec![0.; 3]], &[t]).unwrap();
        assert!((value(&s.delta[0]) - best).abs() < 1e-8);
        assert!((value(&[0.; 3]) - best - s.lambda.powi(2)).abs() < 1e-8);
    }
}
