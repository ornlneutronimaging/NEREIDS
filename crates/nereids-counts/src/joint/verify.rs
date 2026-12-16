use super::score::Terms;
use super::solve::Reason;
use super::step::{Faces, dot};
use super::*;
use nereids_core::records::JointOptimum;

pub(super) struct Gain {
    pub(super) lambda: f64,
    pub(super) delta: Matrix,
}
#[derive(Clone)]
struct Bound {
    pixel: usize,
    row: Vec<f64>,
    margin: f64,
    weight: f64,
    s: f64,
    y: f64,
}
impl Bound {
    fn residual(&self, d: &Matrix) -> f64 {
        self.margin + dot(&self.row, &d[self.pixel]) - self.s
    }
}
struct Direction {
    d: Matrix,
    change: Vec<(f64, f64)>,
    primal: f64,
    dual: f64,
}
impl Layout {
    pub(super) fn optimum(
        &self,
        x: &Matrix,
        t: &[Terms],
        control: &crate::FitControl<'_>,
        name: impl Fn(usize) -> String,
    ) -> Result<JointOptimum, Reason> {
        let cancelled = std::cell::Cell::new(false);
        let result = self.verify_gain(x, t, || {
            cancelled.set((control.progress)(0, f64::NAN, 0.));
            cancelled.get()
        });
        if cancelled.get() {
            return Err(Reason::Cancelled);
        }
        let Some(g) = result else {
            return Ok(JointOptimum::Unverified);
        };
        if g.lambda < JointOptimum::LIMIT {
            return Ok(JointOptimum::Verified(g.lambda));
        }
        let names = self
            .local
            .iter()
            .chain(&self.shared)
            .filter(|&&j| g.delta.iter().any(|r| r[j] != 0.))
            .map(|&j| name(j))
            .collect::<Vec<_>>()
            .join(", ");
        Err(Reason::MissedGain(format!(
            "The fit stopped with a predicted gain of {:.8e} standard errors in {names}.",
            g.lambda
        )))
    }

    fn inequalities(&self, x: &Matrix, t: &[Terms]) -> Vec<Bound> {
        let n = self.parameters.len();
        let mut scale: Matrix = t.iter().map(|v| super::qr::norms(&v.rows, n)).collect();
        for &j in &self.shared {
            let norm = scale.iter().fold(0_f64, |s, r| s.hypot(r[j]));
            for r in &mut scale {
                r[j] = norm;
            }
        }
        let mut bounds = vec![];
        for (i, r) in scale.iter_mut().enumerate() {
            for v in r.iter_mut() {
                if *v == 0. {
                    *v = 1.;
                }
            }
            for &j in self
                .local
                .iter()
                .chain(self.shared.iter().filter(|_| i == 0))
            {
                let p = self.parameters[j];
                for (v, sign) in [(p.lower, 1.), (p.upper, -1.)] {
                    if !v.is_finite() {
                        continue;
                    }
                    let mut row = vec![0.; n];
                    row[j] = sign * r[j];
                    let margin = (x[i][j] - v) * row[j];
                    bounds.push(Bound {
                        pixel: i,
                        row,
                        margin,
                        s: margin.max(1.),
                        y: 1. / margin.max(1.),
                        weight: 0.,
                    });
                }
            }
            for a in &t[i].linear {
                let weight = a.iter().zip(&*r).fold(0_f64, |s, (u, v)| s.hypot(u / v));
                bounds.push(Bound {
                    pixel: i,
                    row: a.iter().map(|v| v / weight).collect(),
                    margin: 0.,
                    s: 1.,
                    y: 1.,
                    weight,
                });
            }
        }
        bounds
    }
    fn newton(
        &self,
        t: &[Terms],
        d: &Matrix,
        bounds: &[Bound],
        center: &[f64],
        free: &Faces,
    ) -> Option<Direction> {
        let n = self.parameters.len();
        // Eliminate slack and price changes as additional weighted rows.
        let mut rows: Vec<_> = t
            .iter()
            .zip(d)
            .map(|(p, v)| {
                let mut a = Terms::zero(n);
                a.rows = p.rows.clone();
                for r in &mut a.rows {
                    r[n] -= dot(&r[..n], v);
                }
                a
            })
            .collect();
        for (b, &g) in bounds.iter().zip(center) {
            let w = (b.y / b.s).sqrt();
            let mut row: Vec<_> = b.row.iter().map(|a| a * w).collect();
            row.push(((g - b.y * b.residual(d)) / b.s - b.weight) / w);
            rows[b.pixel].rows.push(row);
        }
        let direction = self.restricted(&rows, free).ok()?.delta;
        let (mut primal, mut dual) = (f64::INFINITY, f64::INFINITY);
        let mut change = vec![];
        for (b, &g) in bounds.iter().zip(center) {
            let ds = dot(&b.row, &direction[b.pixel]) + b.residual(d);
            let dy = (g - b.y * ds) / b.s - b.y;
            if ds < 0. {
                primal = primal.min(-b.s / ds);
            }
            if dy < 0. {
                dual = dual.min(-b.y / dy);
            }
            change.push((ds, dy));
        }
        Some(Direction {
            d: direction,
            change,
            primal,
            dual,
        })
    }
    fn dual_error(&self, t: &[Terms], d: &Matrix, bounds: &[Bound]) -> f64 {
        let n = self.parameters.len();
        let mut score: Matrix = t.iter().map(|p| p.score.clone()).collect();
        let mut scale: Matrix = t.iter().map(|p| super::qr::norms(&p.rows, n)).collect();
        for (i, p) in t.iter().enumerate() {
            for row in &p.rows {
                let v = dot(&row[..n], &d[i]);
                for (g, a) in score[i].iter_mut().zip(row) {
                    *g -= a * v;
                }
            }
        }
        for b in bounds {
            for (g, a) in score[b.pixel].iter_mut().zip(&b.row) {
                *g += a * b.y;
            }
        }
        let mut norm = 0_f64;
        for j in &self.shared {
            for i in 1..t.len() {
                score[0][*j] += score[i][*j];
                scale[0][*j] = scale[0][*j].hypot(scale[i][*j]);
            }
            let z = scale[0][*j];
            norm = norm.hypot(score[0][*j] / if z > 0. { z } else { 1. });
        }
        for i in 0..t.len() {
            for j in &self.local {
                let z = scale[i][*j];
                norm = norm.hypot(score[i][*j] / if z > 0. { z } else { 1. });
            }
        }
        norm
    }
    // Nocedal and Wright, Numerical Optimization, algorithm 16.4.
    pub(super) fn verify_gain(
        &self,
        x: &Matrix,
        t: &[Terms],
        cancel: impl Fn() -> bool,
    ) -> Option<Gain> {
        let n = self.parameters.len();
        let faces = self.interior(t.len());
        let mut bounds = self.inequalities(x, t);
        if bounds.is_empty() {
            let s = self.restricted(t, &faces).ok()?;
            let residual = self.dual_error(t, &s.delta, &bounds);
            if s.local.iter().any(|l| l.missing.contains(&true))
                || !residual.is_finite()
                || residual > 1e-8
            {
                return None;
            }
            return self.gain(t, s.delta);
        }
        let mut d = vec![vec![0.; n]; t.len()];
        let mut center = vec![0.; bounds.len()];
        let gap_limit = 1e-14;
        let assess = |d: &Matrix, bounds: &[Bound]| {
            let gap = bounds.iter().map(|b| b.s * b.y).sum::<f64>();
            let primal = bounds
                .iter()
                .map(|b| b.residual(d).abs() / (b.margin.abs() + b.s + 1.))
                .fold(0_f64, f64::max);
            let dual = self.dual_error(t, d, bounds);
            (gap, primal, dual)
        };
        let (initial, primal, dual) = assess(&d, &bounds);
        let cp = (primal / initial).max(1e-12 / gap_limit);
        let cd = (dual / initial).max(1e-8 / gap_limit);
        let mut stats = (initial, primal, dual);
        for _ in 0..80 {
            if cancel() {
                return None;
            }
            let (gap, primal, dual) = stats;
            if gap <= gap_limit && primal <= 1e-12 && dual <= 1e-8 {
                if bounds.iter().any(|b| {
                    let slack = b.margin + dot(&b.row, &d[b.pixel]);
                    !slack.is_finite() || slack <= 0.
                }) {
                    return None;
                }
                return self.gain(t, d);
            }
            if !gap.is_finite() {
                return None;
            }
            center.fill(0.);
            let a = self.newton(t, &d, &bounds, &center, &faces)?;
            let aff = bounds
                .iter()
                .zip(&a.change)
                .map(|(b, &(ds, dy))| (b.s + ds * a.primal.min(1.)) * (b.y + dy * a.dual.min(1.)))
                .sum::<f64>();
            let mu = gap / bounds.len() as f64;
            let mut accepted = false;
            for correct in [true, false] {
                let sigma = if correct {
                    (aff / gap).powi(3).clamp(0.05, 0.95)
                } else {
                    0.5
                };
                let target = (sigma * mu).max(0.5 * gap_limit / bounds.len() as f64);
                for (c, (ds, dy)) in center.iter_mut().zip(&a.change) {
                    *c = target - if correct { ds * dy } else { 0. };
                }
                let step = self.newton(t, &d, &bounds, &center, &faces)?;
                let mut alpha = (0.995 * step.primal.min(step.dual)).min(1.);
                for _ in 0..28 {
                    let mut next = bounds.clone();
                    for (b, &(ds, dy)) in next.iter_mut().zip(&step.change) {
                        b.s = alpha.mul_add(ds, b.s);
                        b.y = alpha.mul_add(dy, b.y);
                    }
                    let lower = next.iter().map(|b| b.s * b.y).fold(f64::INFINITY, f64::min);
                    let new_gap = next.iter().map(|b| b.s * b.y).sum::<f64>();
                    if lower >= 0.001 * new_gap / next.len() as f64
                        && new_gap <= gap * (1. - 0.001 * alpha)
                    {
                        let mut candidate = d.clone();
                        for (r, &v) in candidate.iter_mut().flatten().zip(step.d.iter().flatten()) {
                            *r = alpha.mul_add(v, *r);
                        }
                        let next_stats = assess(&candidate, &next);
                        let guard = new_gap.max(0.5 * gap_limit);
                        let good = |old: f64, new: f64, limit: f64| {
                            new <= (old * (1. - 0.001 * alpha)).max(limit)
                        };
                        if next_stats.1 <= cp * guard
                            && next_stats.2 <= cd * guard
                            && good(primal, next_stats.1, 1e-12)
                            && good(dual, next_stats.2, 1e-8)
                        {
                            bounds = next;
                            d = candidate;
                            stats = next_stats;
                            accepted = true;
                            break;
                        }
                    }
                    alpha *= 0.5;
                }
                if accepted {
                    break;
                }
            }
            if !accepted {
                return None;
            }
        }
        None
    }
    fn gain(&self, t: &[Terms], delta: Matrix) -> Option<Gain> {
        let mut twice = 0.;
        for (p, d) in t.iter().zip(&delta) {
            twice += 2. * dot(&p.score, d);
            for row in &p.rows {
                twice -= dot(&row[..d.len()], d).powi(2);
            }
        }
        if !twice.is_finite() || twice < -1e-12 {
            return None;
        }
        Some(Gain {
            lambda: twice.max(0.).sqrt(),
            delta,
        })
    }
}
pub(super) fn check() {
    let p = Parameter {
        initial: 0.,
        lower: 0.,
        upper: 10.,
    };
    let l = Layout::new(&[p, p], 0, &[Role::Pixel; 2]).unwrap();
    let x = vec![vec![0.; 2]];
    let t = [Terms {
        rows: vec![vec![1., 1., 4.]],
        linear: vec![vec![1., -1.]],
        score: vec![3., 5.],
        ..Terms::zero(2)
    }];
    let control = crate::FitControl::new(10);
    let names = |j: usize| ["density", "amplitude"][j].to_string();
    let Err(Reason::MissedGain(message)) = l.optimum(&x, &t, &control, names) else {
        panic!()
    };
    assert!(message.contains("4.00000000e0 standard errors in density, amplitude"));
    let stop = l
        .solve(x.clone(), &control, |_, _| {
            Ok(Terms {
                rows: t[0].rows.clone(),
                linear: t[0].linear.clone(),
                score: t[0].score.clone(),
                ..Terms::zero(2)
            })
        })
        .err()
        .unwrap();
    assert!(stop.x.is_empty() && matches!(stop.reason, Reason::MissedGain(_)));
    let v = l.verify_gain(&x, &t, || false).unwrap();
    assert!((v.lambda - 4.).abs() < 1e-10 && v.delta[0].iter().all(|d| (d - 2.).abs() < 1e-10));
    assert!(l.verify_gain(&x, &t, || true).is_none());
    let t = [Terms {
        rows: vec![vec![1., 0., 1e-4], vec![0., 1., 0.]],
        score: vec![1e-4, 0.],
        ..Terms::zero(2)
    }];
    assert!((l.verify_gain(&x, &t, || false).unwrap().lambda - 1e-4).abs() < 1e-9);
    let p = Parameter { lower: -1., ..p };
    let l = Layout::new(&[p], 0, &[Role::Shared]).unwrap();
    let x = vec![vec![0.]];
    let t = [Terms {
        rows: vec![vec![1., 1.]],
        linear: vec![vec![1.], vec![-1.]],
        score: vec![1.],
        ..Terms::zero(1)
    }];
    assert_eq!(
        l.optimum(&x, &t, &control, names).unwrap(),
        JointOptimum::Unverified
    );
    let p = Parameter {
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
        ..p
    };
    let l = Layout::new(&[p], 0, &[Role::Shared]).unwrap();
    for gain in [1e-4, 1e-3] {
        let t = [Terms {
            rows: vec![vec![1., gain]],
            score: vec![gain],
            ..Terms::zero(1)
        }];
        let check = l.optimum(&x, &t, &control, names);
        if gain == 1e-4 {
            assert_eq!(check.unwrap(), JointOptimum::Verified(gain));
        } else {
            assert!(matches!(check, Err(Reason::MissedGain(_))));
        }
    }
}
