use super::score::Terms;
use super::step::{Step, dot};
use super::*;

pub(super) type Edge = (usize, usize);

pub(super) fn product(a: &[f64], d: &[f64]) -> (f64, f64) {
    let bound = a.iter().zip(d).map(|(a, b)| (a * b).abs()).sum::<f64>()
        * (a.len() + 1) as f64
        * f64::EPSILON;
    (dot(a, d), bound)
}

pub(super) fn blocker(s: &Step, t: &[Terms], current: &Matrix, alpha: &mut f64) -> Option<Edge> {
    let mut edge = None;
    for (i, p) in t.iter().enumerate() {
        for (j, a) in p.linear.iter().enumerate() {
            let (end, noise) = product(a, &s.delta[i]);
            if end >= -noise || s.domain.contains(&(i, j)) {
                continue;
            }
            let start = dot(a, &current[i]).max(0.);
            let fraction = start / (start - end);
            if fraction < *alpha {
                *alpha = fraction;
                edge = Some((i, j));
            }
        }
    }
    edge
}

fn apply(matrix: &Matrix, x: &[f64]) -> Vec<f64> {
    matrix.iter().map(|r| dot(r, x)).collect()
}

fn remove(matrix: &mut Matrix, u: &[f64], v: &[f64], denom: f64) {
    for (r, x) in matrix.iter_mut().zip(u) {
        for (a, y) in r.iter_mut().zip(v) {
            *a -= x * y / denom;
        }
    }
}

impl Layout {
    pub(super) fn conditional_errors(
        &self,
        s: &mut Step,
        t: &[Terms],
    ) -> Result<(), (Option<usize>, CountsError)> {
        if t.iter().all(|p| p.linear.is_empty()) {
            return Ok(());
        }
        let mut faces = super::step::Faces {
            shared: s.active.clone(),
            local: s.local.iter().map(|l| l.active.clone()).collect(),
        };
        s.domain.clear();
        for (i, p) in t.iter().enumerate() {
            for (r, a) in p.linear.iter().enumerate() {
                s.domain.push((i, r));
                for (k, &j) in self.local.iter().enumerate() {
                    if a[j] != 0. {
                        faces.local[i][k] = Some(crate::ActiveBound::Both);
                        s.zero.insert((Some(i), k));
                    }
                }
                for (k, &j) in self.shared.iter().enumerate() {
                    if a[j] != 0. {
                        faces.shared[k] = Some(crate::ActiveBound::Both);
                        s.zero.insert((None, k));
                    }
                }
            }
        }
        // Conditional QR avoids cancellation in a projected covariance.
        let c = self.restricted(t, &faces)?;
        s.common = c.common;
        for (block, clean) in s.local.iter_mut().zip(c.local) {
            block.missing = clean.missing;
            block.cov = clean.cov;
            block.loading = clean.loading;
            for row in &mut block.loading {
                for (v, hold) in row.iter_mut().zip(&faces.shared) {
                    if hold.is_some() {
                        *v = 0.;
                    }
                }
            }
        }
        Ok(())
    }

    fn project_mean(&self, s: &mut Step, i: usize, a: &[f64]) -> Option<(f64, Matrix)> {
        let p = &s.local[i];
        let local: Vec<_> = self.local.iter().map(|&j| a[j]).collect();
        let mut h: Vec<_> = self.shared.iter().map(|&j| a[j]).collect();
        for (&v, row) in local.iter().zip(&p.loading) {
            for (b, u) in h.iter_mut().zip(row) {
                *b += v * u;
            }
        }
        let u = apply(&p.cov, &local);
        let r = dot(&local, &u);
        let v = apply(&s.common, &h);
        let var = r + dot(&h, &v);
        if !var.is_finite() || var <= 0. || r < 0. {
            return None;
        }
        let shift = -dot(a, &s.delta[i]);
        let mut response = vec![vec![0.; a.len()]; s.local.len()];
        for (k, (l, d)) in s.local.iter().zip(&mut response).enumerate() {
            for (&j, w) in self.shared.iter().zip(&v) {
                d[j] = w / var;
            }
            for (n, (&j, row)) in self.local.iter().zip(&l.loading).enumerate() {
                d[j] = (dot(row, &v) + if i == k { u[n] } else { 0. }) / var;
            }
        }
        for (x, y) in s.delta.iter_mut().flatten().zip(response.iter().flatten()) {
            *x += shift * y;
        }
        remove(&mut s.common, &v, &v, var);
        if r > 0. {
            remove(&mut s.local[i].cov, &u, &u, r);
            remove(&mut s.local[i].loading, &u, &h, r);
        }
        Some((shift / var, response))
    }

    pub(super) fn domain_step(
        &self,
        s: &mut Step,
        t: &[Terms],
        edges: &[Edge],
    ) -> Result<Vec<f64>, (Option<usize>, CountsError)> {
        let mut basis = Vec::new();
        let mut price = vec![];
        for &(i, j) in edges {
            let a = &t[i].linear[j];
            let Some((mu, v)) = self.project_mean(s, i, a) else {
                return Err((
                    Some(i),
                    CountsError::Unidentifiable("singular zero-mean constraint"),
                ));
            };
            basis.push(v);
            price.push(mu);
        }
        for k in (0..edges.len()).rev() {
            let (i, j) = edges[k];
            for h in 0..k {
                price[h] -= price[k] * dot(&basis[h][i], &t[i].linear[j]);
            }
        }
        if !edges.is_empty() {
            let mut gain = 0.;
            for (i, (d, p)) in s.delta.iter().zip(t).enumerate() {
                for r in &p.rows {
                    let v = dot(&r[..d.len()], d);
                    gain += v * (2. * r[d.len()] - v);
                }
                for a in &p.linear {
                    gain -= 2. * dot(a, d);
                }
                if !gain.is_finite() {
                    return Err((Some(i), CountsError::NumericalRange));
                }
            }
            s.lambda = gain.max(0.).sqrt();
            s.domain = edges.to_vec();
        }
        Ok(price)
    }
}

pub(super) fn check() {
    let p = Parameter {
        initial: 0.,
        lower: -10.,
        upper: 10.,
    };
    for (roles, cols, normal) in [
        (vec![Role::Pixel], vec![0.7278], vec![0.8914]),
        (vec![Role::Pixel, Role::Shared], vec![1e8, 1.], vec![1., 1.]),
        (vec![Role::Shared; 2], vec![1., 1e-3], vec![2., 1.]),
    ] {
        let n = roles.len();
        let layout = Layout::new(&vec![p; n], 0, &roles).unwrap();
        let mut t = Terms::zero(n);
        t.observe(0., 0., &normal, &vec![p; n]).unwrap();
        for (i, v) in cols.into_iter().enumerate() {
            let mut row = vec![0.; n + 1];
            row[i] = v;
            row[n] = -1.;
            t.rows.push(row);
        }
        let mut s = layout
            .step(&vec![vec![0.; n]], std::slice::from_ref(&t))
            .unwrap();
        let before = (s.delta.clone(), s.lambda);
        layout.conditional_errors(&mut s, &[t]).unwrap();
        assert_eq!((&s.delta, s.lambda), (&before.0, before.1));
        assert_eq!(s.zero.len(), n);
        assert!(
            s.common
                .iter()
                .chain(&s.local[0].cov)
                .flatten()
                .all(|&x| x == 0.)
        );
        assert!(s.shared_variance(0).is_none());
        assert!(s.local_variance(0, 0).is_none());
    }
    let layout = Layout::new(&[p; 3], 0, &[Role::Pixel, Role::Shared, Role::Shared]).unwrap();
    let mut t = Terms::zero(3);
    t.observe(0., 0., &[1., 1., 0.], &[p; 3]).unwrap();
    t.observe(0., 0., &[0., 1., 1.], &[p; 3]).unwrap();
    t.rows = vec![
        vec![1., 0., 0., -1.],
        vec![0., 1., 0., 1.],
        vec![0., 0., 1., 0.],
    ];
    for role in [Role::Pixel, Role::Shared] {
        let layout = Layout::new(&[p], 0, &[role]).unwrap();
        let mut t = Terms::zero(1);
        t.observe(0., 0., &[1.], &[p]).unwrap();
        let x = vec![vec![0.]];
        let s = layout.step(&x, &[t]).unwrap();
        assert_eq!(s.domain, [(0, 0)]);
        assert_eq!(s.lambda, 0.);
        assert_eq!(layout.trial(&x, &s, 1.), x);
    }
    let x = vec![vec![0.; 3]];
    let s = layout.step(&x, std::slice::from_ref(&t)).unwrap();
    assert!(s.conditional());
    for (u, v) in s.delta[0].iter().zip([-2. / 3., 2. / 3., -2. / 3.]) {
        assert!((u - v).abs() < 1e-13);
    }
    assert!((s.lambda.powi(2) - 4. / 3.).abs() < 1e-13);
    assert!((s.common[0][0] - 1. / 3.).abs() < 1e-13);
    assert!((s.local_variance(0, 0).unwrap().value - 1. / 3.).abs() < 1e-13);
    let both = Layout::new(&[p; 2], 0, &[Role::Pixel, Role::Shared]).unwrap();
    let mut left = Terms::zero(2);
    left.rows = vec![vec![1., 0., 0.], vec![0., 1., 0.]];
    left.observe(0., 0., &[1., 1.], &[p; 2]).unwrap();
    let mut right = Terms::zero(2);
    right.rows = vec![vec![2., 3., 0.]];
    let terms = [left, right];
    let mut pair = both.step(&vec![vec![0.; 2]; 2], &terms).unwrap();
    both.conditional_errors(&mut pair, &terms).unwrap();
    assert!(pair.local_variance(0, 0).is_none());
    let remaining = pair.local_variance(1, 0).unwrap();
    assert!(remaining.conditional && remaining.value == 0.25);
    assert_eq!(pair.local[1].loading[0], [0.]);
    let mut t2 = Terms::zero(3);
    t2.rows = vec![
        vec![1., 0., 1., 0.],
        vec![0., 1., 0., 0.],
        vec![0., 0., 2., 0.],
    ];
    t2.observe(0., 0., &[1., 1., 0.], &[p; 3]).unwrap();
    let mut s = layout.step(&x, std::slice::from_ref(&t2)).unwrap();
    layout.conditional_errors(&mut s, &[t2]).unwrap();
    let v = s.shared_variance(1).unwrap();
    assert!(v.conditional && (v.value - 0.2).abs() < 1e-13);
    assert!(s.variance(&vec![vec![1.]], &[0., 1.]).unwrap().is_none());
    assert!(s.variance(&vec![vec![0.]], &[1., 1.]).unwrap().is_none());
    t.rows[1][3] = 4.;
    let s = layout.step(&x, &[t]).unwrap();
    assert!(s.domain.is_empty());
    assert_eq!(s.delta[0], [-2., 2., -1.]);
}
