use super::score::Terms;
use super::solve::{Reason, ordered};
use super::step::Step;
use super::*;
use crate::ActiveBound;

#[derive(Clone, Copy, Default)]
struct Entry {
    value: f64,
    error: f64,
}

type Block = Vec<Vec<Entry>>;

impl Entry {
    fn add(&mut self, b: Self) {
        self.value += b.value;
        self.error += b.error + f64::EPSILON * self.value.abs();
    }
    fn quotient(a: Self, b: Self, p: Self) -> Self {
        let value = a.value * b.value / p.value;
        let error = (a.value.abs() * b.error
            + b.value.abs() * a.error
            + a.error * b.error
            + value.abs() * p.error)
            / (p.value - p.error);
        Self {
            value: -value,
            error: error + 2. * f64::EPSILON * value.abs(),
        }
    }
}

fn reduce(h: &mut Block, n: usize) -> Result<bool, ()> {
    let mut clear = true;
    for k in 0..n {
        let p = h[k][k];
        if p.value < -p.error {
            return Err(());
        }
        if !p.value.is_finite() || !p.error.is_finite() || p.value <= p.error {
            clear = false;
            for j in k + 1..n {
                let c = h[j][k];
                let q = h[j][j];
                if c.value.abs() - c.error > (p.value + p.error).sqrt() * (q.value + q.error).sqrt()
                {
                    return Err(());
                }
            }
            continue;
        }
        for i in k + 1..h.len() {
            for j in k + 1..=i {
                let adjustment = Entry::quotient(h[i][k], h[j][k], p);
                h[i][j].add(adjustment);
            }
        }
    }
    Ok(clear)
}

fn score(t: &Terms, j: usize) -> Entry {
    let value = t.score[j];
    let n = t.score.len();
    let scale = t.reduction.as_ref().map_or_else(
        || t.rows.iter().map(|r| (r[j] * r[n]).abs()).sum(),
        |r| r.scale[j],
    ) + t.linear.iter().map(|a| a[j].abs()).sum::<f64>();
    let error = f64::EPSILON * ((t.row_count() + t.linear.len()) as f64 * scale + value.abs());
    Entry { value, error }
}

fn column(
    x: &[f64],
    j: usize,
    p: Parameter,
    scale: f64,
    t: &Terms,
    eval: &impl Fn(&[f64]) -> Result<Terms, CountsError>,
) -> Option<Vec<Entry>> {
    let mut h = f64::EPSILON.cbrt() * x[j].abs().max(scale);
    let sign = if x[j] == p.lower {
        1.
    } else if x[j] == p.upper {
        -1.
    } else {
        0.
    };
    if sign <= 0. {
        h = h.min(x[j] - p.lower);
    }
    if sign >= 0. {
        h = h.min(p.upper - x[j]);
    }
    let diff = |step: f64| {
        let mut a = x.to_vec();
        let mut b = x.to_vec();
        if sign <= 0. {
            a[j] -= step;
        }
        if sign >= 0. {
            b[j] += step;
        }
        let width = b[j] - a[j];
        if width <= 0. || !width.is_finite() {
            return None;
        }
        let left = if sign > 0. {
            None
        } else {
            Some(eval(&a).ok()?)
        };
        let right = if sign < 0. {
            None
        } else {
            Some(eval(&b).ok()?)
        };
        Some(
            (0..x.len())
                .map(|k| {
                    let l = score(left.as_ref().unwrap_or(t), k);
                    let r = score(right.as_ref().unwrap_or(t), k);
                    let value = (l.value - r.value) / width;
                    Entry {
                        value,
                        error: (l.error + r.error) / width + 2. * f64::EPSILON * value.abs(),
                    }
                })
                .collect::<Vec<_>>(),
        )
    };
    let a = diff(h)?;
    let mut b = diff(h / 2.)?;
    for (u, v) in b.iter_mut().zip(a) {
        u.error +=
            ((u.value - v.value).abs() + u.error + v.error) / if sign == 0. { 3. } else { 1. };
        if !u.value.is_finite() || !u.error.is_finite() {
            return None;
        }
    }
    Some(b)
}

fn strict(a: ActiveBound, g: Entry) -> bool {
    match a {
        ActiveBound::Lower => g.value < -g.error,
        ActiveBound::Upper => g.value > g.error,
        ActiveBound::Both => false,
    }
}

impl Layout {
    pub(super) fn maximum(
        &self,
        x: &Matrix,
        t: &[Terms],
        s: &Step,
        control: &crate::FitControl<'_>,
        evaluate: impl Fn(usize, &[f64]) -> Result<Terms, CountsError> + Sync,
    ) -> Result<bool, (Option<usize>, Reason)> {
        let mut clear = s.domain.is_empty();
        let mut weak = vec![];
        let mut common = vec![];
        for (k, &j) in self.shared.iter().enumerate() {
            if s.domain.iter().any(|&(i, a)| t[i].linear[a][j] != 0.) {
                continue;
            }
            if let Some(side) = s.active[k] {
                let mut g = Entry::default();
                for p in t {
                    g.add(score(p, j));
                }
                if strict(side, g) {
                    continue;
                }
                weak.push((None, j));
            }
            common.push(j);
        }
        let parts = ordered(control, s.local.len(), |i| {
            let l = &s.local[i];
            let mut weak = vec![];
            let mut clear = true;
            let eval = |p: &[f64]| evaluate(i, p);
            let mut terms = vec![];
            for (k, &j) in self.local.iter().enumerate() {
                if s.domain
                    .iter()
                    .any(|&(r, a)| r == i && t[i].linear[a][j] != 0.)
                {
                    continue;
                }
                if let Some(side) = l.active[k] {
                    if strict(side, score(&t[i], j)) {
                        continue;
                    }
                    weak.push((Some(i), j));
                } else if l.missing[k] {
                    // Zero first derivative does not imply zero second derivative.
                    clear = false;
                }
                terms.push(j);
            }
            let n = terms.len();
            terms.extend(&common);
            let mut h = vec![vec![Entry::default(); terms.len()]; terms.len()];
            for (k, &j) in terms.iter().enumerate() {
                let scale = t[i].rows.iter().fold(0_f64, |v, r| v.hypot(r[j]));
                let unit = if scale > 0. { 1. / scale } else { 1. };
                let Some(d) = column(&x[i], j, self.parameters[j], unit, &t[i], &eval) else {
                    for v in &mut h[k] {
                        v.error = f64::INFINITY;
                    }
                    clear = false;
                    continue;
                };
                for (b, &idx) in h[k].iter_mut().zip(&terms) {
                    *b = d[idx];
                }
            }
            for k in 0..h.len() {
                for j in 0..k {
                    let a = h[k][j];
                    let b = h[j][k];
                    h[k][j] = Entry {
                        value: a.value.midpoint(b.value),
                        error: a.error.max(b.error) + (a.value - b.value).abs() / 2.,
                    };
                }
            }
            Ok((terms, n, h, clear, weak))
        })
        .map_err(|(i, e)| (Some(i), Reason::Model(e)))?;
        let mut blocks = vec![];
        for (i, (terms, n, h, resolved, limits)) in parts.into_iter().enumerate() {
            clear &= resolved;
            weak.extend(limits);
            for k in 0..n {
                let inward = |a: usize| {
                    let j = terms[a];
                    weak.contains(&(Some(i), j))
                        .then_some(if x[i][j] == self.parameters[j].lower {
                            1.
                        } else {
                            -1.
                        })
                };
                let Some(u) = inward(k) else { continue };
                for j in 0..k {
                    let Some(v) = inward(j) else { continue };
                    let upper = |p: Entry| (p.value + p.error).sqrt();
                    let c = h[k][j];
                    if u * v * c.value + c.error < -upper(h[k][k]) * upper(h[j][j]) {
                        return Err((Some(i), Reason::NotMaximum));
                    }
                }
            }
            blocks.push((terms, n, h));
        }
        let test = |only: Option<(Option<usize>, usize)>| {
            let keep = |id| only.is_none() || only == Some(id) || !weak.contains(&id);
            let m = common.iter().filter(|&&j| keep((None, j))).count();
            let mut reduced = vec![vec![Entry::default(); m]; m];
            let mut positive = true;
            for (i, (terms, n, h)) in blocks.iter().enumerate() {
                let ids: Vec<_> = terms
                    .iter()
                    .enumerate()
                    .filter_map(|(k, &j)| keep(((k < *n).then_some(i), j)).then_some(k))
                    .collect();
                let mut h: Block = ids
                    .iter()
                    .map(|&k| ids.iter().map(|&j| h[k][j]).collect())
                    .collect();
                let n = ids.len() - m;
                positive &= reduce(&mut h, n).map_err(|_| Some(i))?;
                for (row, b) in reduced.iter_mut().zip(&h[n..]) {
                    for (c, v) in row.iter_mut().zip(&b[n..]) {
                        c.add(*v);
                    }
                }
            }
            positive &= reduce(&mut reduced, m).map_err(|_| None)?;
            Ok(positive)
        };
        match test(None) {
            Ok(v) => clear &= v,
            Err(pixel) if weak.len() <= 1 => return Err((pixel, Reason::NotMaximum)),
            Err(_) => {
                // With one weak limit either a direction or its negative points inward.
                for id in weak.iter().copied() {
                    test(Some(id)).map_err(|i| (i, Reason::NotMaximum))?;
                }
                clear = false;
            }
        }
        Ok(clear)
    }
}

pub(super) fn check() {
    let control = crate::FitControl::new(1);
    let rejected = |(pixel, reason)| {
        assert!(matches!(reason, Reason::NotMaximum));
        pixel
    };
    let p = Parameter {
        initial: 0.,
        lower: -1.,
        upper: 1.,
    };
    let fit = Layout::new(&[p], 0, &[Role::Pixel])
        .unwrap()
        .solve(vec![vec![1e-4]], &crate::FitControl::new(10), |_, x| {
            let mut t = Terms::zero(1);
            t.observe(1., 2. + 0.8 * x[0] * x[0], &[1.6 * x[0]], &[p])?;
            t.observe(1., 1. + x[0], &[1.], &[p])?;
            Ok(t)
        })
        .unwrap();
    assert!(fit.verified && fit.x[0][0].abs() < 1e-6);
    assert!(
        fit.accepted_steps
            .contains(&nereids_core::records::JointAcceptance::Score)
    );
    assert!(fit.damped_pixels > 0);
    let local = Layout::new(&[p], 0, &[Role::Pixel]).unwrap();
    for (y, negative) in [(4., true), (2., false)] {
        let result = local.solve(vec![vec![0.]], &crate::FitControl::new(1), |_, x| {
            let mut t = Terms::zero(1);
            t.observe(y, 2. + x[0] * x[0], &[2. * x[0]], &[p])?;
            Ok(t)
        });
        if negative {
            let stop = result
                .err()
                .expect("zero sensitivity hides negative curvature");
            assert!(matches!(stop.reason, super::solve::Reason::NotMaximum));
            assert!(stop.x.is_empty());
        } else {
            assert!(!result.unwrap().verified);
        }
    }
    let two = vec![vec![0.]; 2];
    let eval = |i: usize, x: &[f64]| {
        if i == 0 && x[0] != 0. {
            return Err(CountsError::NumericalRange);
        }
        let mut t = Terms::zero(1);
        t.observe(4., 2. + x[0] * x[0], &[2. * x[0]], &[p])?;
        Ok(t)
    };
    let both = [eval(0, &two[0]).unwrap(), eval(1, &two[1]).unwrap()];
    let step = local.step(&two, &both).unwrap();
    assert_eq!(
        local
            .maximum(&two, &both, &step, &control, eval)
            .map_err(rejected),
        Err(Some(1))
    );
    let corner = Layout::new(&[Parameter { lower: 0., ..p }; 2], 0, &[Role::Pixel; 2]).unwrap();
    for c in [-2., 2.] {
        let eval = |_: usize, x: &[f64]| {
            let mut t = Terms::zero(2);
            t.score = vec![-x[0] - c * x[1], -c * x[0] - x[1]];
            t.rows = vec![vec![1., 0., 0.], vec![0., 1., 0.]];
            Ok(t)
        };
        let x = vec![vec![0.; 2]];
        let t = [eval(0, &x[0]).unwrap()];
        let step = corner.step(&x, &t).unwrap();
        assert_eq!(
            corner
                .maximum(&x, &t, &step, &control, eval)
                .map_err(rejected),
            if c < 0. { Err(Some(0)) } else { Ok(false) }
        );
    }
    let x = vec![vec![0.; 2]; 2];
    for cross in [0., 1., 2.] {
        let layout = Layout::new(&[p, p], 0, &[Role::Pixel, Role::Shared]).unwrap();
        let eval = |_: usize, x: &[f64]| {
            let mut t = Terms::zero(2);
            t.score = vec![-x[0] - cross * x[1], -cross * x[0] - x[1]];
            t.rows = vec![vec![1., 0., 0.], vec![0., 1., 0.]];
            Ok(t)
        };
        let t = [eval(0, &x[0]).unwrap(), eval(1, &x[1]).unwrap()];
        let wall = Layout::new(
            &[p, Parameter { lower: 0., ..p }],
            0,
            &[Role::Pixel, Role::Shared],
        )
        .unwrap();
        let step = wall.step(&x, &t).unwrap();
        assert_eq!(
            wall.maximum(&x, &t, &step, &control, eval)
                .map_err(rejected),
            if cross > 1. {
                Err(None)
            } else {
                Ok(cross < 1.)
            }
        );
        let s = layout.step(&x, &t).unwrap();
        assert_eq!(
            layout.maximum(&x, &t, &s, &control, eval).map_err(rejected),
            if cross > 1. {
                Err(None)
            } else {
                Ok(cross < 1.)
            }
        );
    }
    for lower in [-1., 0.] {
        let p = Parameter { lower, ..p };
        for role in [Role::Shared, Role::Pixel] {
            let layout = Layout::new(&[p], 0, &[role]).unwrap();
            let eval = |_: usize, x: &[f64]| {
                let mut t = Terms::zero(1);
                t.observe(4., 2. + x[0] * x[0], &[2. * x[0]], &[p])?;
                t.observe(1., 1. + x[0], &[1.], &[p])?;
                Ok(t)
            };
            let t = [eval(0, &[0.]).unwrap()];
            let x = vec![vec![0.]];
            let s = layout.step(&x, &t).unwrap();
            assert_eq!(s.lambda, 0.);
            let source = (role == Role::Pixel).then_some(0);
            assert_eq!(
                layout.maximum(&x, &t, &s, &control, eval).map_err(rejected),
                Err(source)
            );
            let stop = layout
                .solve(x, &crate::FitControl::new(2), eval)
                .err()
                .unwrap();
            assert!(stop.x.is_empty());
            assert_eq!(stop.pixel, source);
            assert!(matches!(stop.reason, super::solve::Reason::NotMaximum));
        }
    }
}
