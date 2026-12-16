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

fn entry(h: &Block, i: usize, j: usize) -> Entry {
    h[i.max(j)][i.min(j)]
}

fn project(h: &mut Block, inward: &[f64], n: usize) -> Result<Vec<usize>, ()> {
    let mut keep = vec![];
    for k in 0..n {
        let p = h[k][k];
        if p.value < -p.error {
            return Err(());
        }
        if inward[k] != 0. || !p.value.is_finite() || !p.error.is_finite() || p.value <= p.error {
            keep.push(k);
            continue;
        }
        // Retain uncertain pivots through elimination of the other free terms.
        let ids: Vec<_> = keep.iter().copied().chain(k + 1..h.len()).collect();
        for (r, &i) in ids.iter().enumerate() {
            for &j in &ids[..=r] {
                let adjustment = Entry::quotient(entry(h, i, k), entry(h, j, k), p);
                h[i][j].add(adjustment);
            }
        }
    }
    keep.extend(n..h.len());
    Ok(keep)
}

fn pairs(h: &Block, keep: &[usize], inward: &[f64]) -> Result<(), ()> {
    let upper = |i: usize| (h[i][i].value + h[i][i].error).sqrt();
    for (r, &i) in keep.iter().enumerate() {
        if h[i][i].value < -h[i][i].error {
            return Err(());
        }
        for &j in &keep[..r] {
            let c = entry(h, i, j);
            let sign = inward[i] * inward[j];
            let cross = if sign == 0. {
                -c.value.abs()
            } else {
                sign * c.value
            };
            if cross + c.error < -upper(i) * upper(j) {
                return Err(());
            }
        }
    }
    Ok(())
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

fn side_sign(side: ActiveBound) -> f64 {
    if side == ActiveBound::Lower { 1. } else { -1. }
}

fn strict(a: ActiveBound, g: Entry) -> bool {
    match a {
        ActiveBound::Lower => g.value < -g.error,
        ActiveBound::Upper => g.value > g.error,
        ActiveBound::Both => false,
    }
}

impl Layout {
    pub(super) fn maximum<'a>(
        &self,
        x: &Matrix,
        current: impl Fn(usize) -> Option<&'a Terms> + Sync,
        s: &Step,
        control: &crate::FitControl<'_>,
        evaluate: impl Fn(usize, &[f64]) -> Result<Terms, CountsError> + Sync,
    ) -> Result<bool, (Option<usize>, Reason)> {
        let complete = (0..x.len()).all(|i| current(i).is_some());
        let mut clear = complete && s.domain.is_empty();
        let mut weak = vec![];
        let mut common = vec![];
        for (k, &j) in self.shared.iter().enumerate() {
            if !complete
                || s.domain
                    .iter()
                    .any(|&(i, a)| current(i).unwrap().linear[a][j] != 0.)
            {
                continue;
            }
            if let Some(side) = s.active[k] {
                let mut g = Entry::default();
                for i in 0..x.len() {
                    g.add(score(current(i).unwrap(), j));
                }
                if strict(side, g) {
                    continue;
                }
                weak.push(side_sign(side));
            } else {
                weak.push(0.);
            }
            common.push(j);
        }
        let parts = ordered(control, 0, s.local.len(), |i| {
            let Some(t) = current(i) else {
                return Ok((vec![], false, vec![]));
            };
            let l = &s.local[i];
            let mut weak = vec![];
            let mut clear = true;
            let eval = |p: &[f64]| evaluate(i, p);
            let mut terms = vec![];
            for (k, &j) in self.local.iter().enumerate() {
                if s.domain
                    .iter()
                    .any(|&(r, a)| r == i && t.linear[a][j] != 0.)
                {
                    continue;
                }
                if let Some(side) = l.active[k] {
                    if strict(side, score(t, j)) {
                        continue;
                    }
                    weak.push(side_sign(side));
                } else {
                    weak.push(0.);
                }
                if l.active[k].is_none() && l.missing[k] {
                    // Zero first derivative does not imply zero second derivative.
                    clear = false;
                }
                terms.push(j);
            }
            terms.extend(&common);
            let mut h = vec![vec![Entry::default(); terms.len()]; terms.len()];
            for (k, &j) in terms.iter().enumerate() {
                let scale = t.rows.iter().fold(0_f64, |v, r| v.hypot(r[j]));
                let unit = if scale > 0. { 1. / scale } else { 1. };
                let Some(d) = column(&x[i], j, self.parameters[j], unit, t, &eval) else {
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
            Ok((h, clear, weak))
        })?;
        let m = common.len();
        let test = |restrict: bool| {
            let mut reduced = vec![vec![Entry::default(); m]; m];
            let mut pending = vec![];
            let mut positive = true;
            for (i, (h, resolved, local)) in parts.iter().enumerate() {
                positive &= resolved;
                let n = local.len();
                let mut h = h.clone();
                let mut signs = local.clone();
                if !restrict {
                    signs.fill(0.);
                }
                let ids = project(&mut h, &signs, n).map_err(|_| Some(i))?;
                let saved = &ids[..ids.len() - m];
                if !saved.is_empty() {
                    pairs(&h, saved, &signs).map_err(|_| Some(i))?;
                    positive = false;
                    pending.push((h.clone(), saved.to_vec(), signs));
                }
                for (row, b) in reduced.iter_mut().zip(&h[n..]) {
                    for (c, v) in row.iter_mut().zip(&b[n..]) {
                        c.add(*v);
                    }
                }
            }
            let mut signs = weak.clone();
            if !restrict {
                signs.fill(0.);
            }
            let mut global = reduced.clone();
            let ids = project(&mut global, &signs, m).map_err(|_| None)?;
            pairs(&global, &ids, &signs).map_err(|_| None)?;
            if m != 0 {
                for (h, saved, local) in pending {
                    let n = local.len();
                    let mut block = reduced.clone();
                    let mut sides = signs.clone();
                    for (k, &i) in saved.iter().enumerate() {
                        let mut row = h[n..].iter().map(|r| r[i]).collect::<Vec<_>>();
                        row.extend(saved[..=k].iter().map(|&j| entry(&h, i, j)));
                        block.push(row);
                        sides.push(local[i]);
                    }
                    let ids = project(&mut block, &sides, m).map_err(|_| None)?;
                    pairs(&block, &ids, &sides).map_err(|_| None)?;
                }
            }
            Ok(positive && ids.is_empty())
        };
        match test(false) {
            Ok(true) => (),
            _ => {
                test(true).map_err(|pixel| (pixel, Reason::NotMaximum))?;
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
            .maximum(&two, |i| Some(&both[i]), &step, &control, eval)
            .map_err(rejected),
        Err(Some(1))
    );
    assert_eq!(
        local
            .maximum(
                &two,
                |i| (i == 1).then_some(&both[i]),
                &step,
                &control,
                eval
            )
            .map_err(rejected),
        Err(Some(1))
    );
    let bound = Parameter { lower: 0., ..p };
    let check = |roles: &[Role], parameters: &[Parameter], h: Matrix| {
        let layout = Layout::new(parameters, 0, roles).unwrap();
        let eval = |_: usize, x: &[f64]| {
            let mut t = Terms::zero(x.len());
            t.score = h.iter().map(|row| -super::step::dot(row, x)).collect();
            for i in 0..x.len() {
                let mut row = vec![0.; x.len() + 1];
                row[i] = 1.;
                t.rows.push(row);
            }
            Ok(t)
        };
        let x = vec![vec![0.; roles.len()]];
        let t = [eval(0, &x[0]).unwrap()];
        let step = layout.step(&x, &t).unwrap();
        layout
            .maximum(&x, |i| Some(&t[i]), &step, &control, eval)
            .map_err(rejected)
    };
    let mixed = [Role::Pixel, Role::Shared];
    assert_eq!(
        check(&mixed, &[p, p], vec![vec![0., 2.], vec![2., 1.]]),
        Err(None)
    );
    for roles in [[Role::Pixel; 2], mixed, [Role::Shared; 2]] {
        for c in [-2., 2.] {
            let saddle = Err((roles[1] == Role::Pixel).then_some(0));
            assert_eq!(
                check(&roles, &[bound; 2], vec![vec![1., c], vec![c, 1.]]),
                if c < 0. { saddle } else { Ok(false) }
            );
            assert_eq!(
                check(
                    &roles,
                    &[bound, Parameter { upper: 0., ..p }],
                    vec![vec![1., c], vec![c, 1.]]
                ),
                if c > 0. { saddle } else { Ok(false) }
            );
        }
    }
    assert_eq!(
        check(
            &[Role::Pixel, Role::Shared, Role::Shared],
            &[p, bound, bound],
            vec![vec![1., 1., 1.], vec![1., 1.5, 0.], vec![1., 0., 1.5]]
        ),
        Err(None)
    );
    let x = vec![vec![0.; 2]; 2];
    let layout = Layout::new(&[bound; 2], 0, &mixed).unwrap();
    let eval = |i: usize, x: &[f64]| {
        let mut t = Terms::zero(2);
        let c = if i == 0 { -2. } else { 0. };
        let q = if i == 0 { 1. } else { 9. };
        t.score = vec![-x[0] - c * x[1], -c * x[0] - q * x[1]];
        t.rows = vec![vec![1., 0., 0.], vec![0., 1., 0.]];
        Ok(t)
    };
    let t = [eval(0, &x[0]).unwrap(), eval(1, &x[1]).unwrap()];
    let step = layout.step(&x, &t).unwrap();
    assert!(
        layout
            .maximum(&x, |i| Some(&t[i]), &step, &control, eval)
            .unwrap()
    );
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
            wall.maximum(&x, |i| Some(&t[i]), &step, &control, eval)
                .map_err(rejected),
            if cross > 1. {
                Err(None)
            } else {
                Ok(cross < 1.)
            }
        );
        let s = layout.step(&x, &t).unwrap();
        assert_eq!(
            layout
                .maximum(&x, |i| Some(&t[i]), &s, &control, eval)
                .map_err(rejected),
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
                layout
                    .maximum(&x, |i| Some(&t[i]), &s, &control, eval)
                    .map_err(rejected),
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
