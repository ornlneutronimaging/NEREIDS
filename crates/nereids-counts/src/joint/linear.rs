use super::score::Terms;
use super::step::{Faces, Step, dot};
use super::*;
use crate::ActiveBound;

impl Layout {
    pub(super) fn linear_faces(&self, x: &Matrix, t: &[Terms]) -> Faces {
        let mut faces = self.interior(t.len());
        if t.iter().all(|p| p.linear.is_empty()) {
            return faces;
        }
        let side = |start: f64, j: usize, slice: &[Terms]| {
            let p = self.parameters[j];
            if slice.iter().flat_map(|p| &p.rows).any(|r| r[j] != 0.) {
                return None;
            }
            let g = slice
                .iter()
                .flat_map(|p| &p.linear)
                .map(|a| a[j])
                .sum::<f64>();
            let axial = || {
                slice
                    .iter()
                    .flat_map(|p| &p.linear)
                    .any(|a| a[j] * g > 0. && a.iter().filter(|&&v| v != 0.).count() == 1)
            };
            if g > 0. && (p.lower == start || axial()) {
                Some(ActiveBound::Lower)
            } else if g < 0. && (p.upper == start || axial()) {
                Some(ActiveBound::Upper)
            } else {
                None
            }
        };
        for (k, &j) in self.shared.iter().enumerate() {
            faces.shared[k] = side(x[0][j], j, t);
        }
        for (i, p) in t.iter().enumerate() {
            for (k, &j) in self.local.iter().enumerate() {
                faces.local[i][k] = side(x[i][j], j, std::slice::from_ref(p));
            }
        }
        faces
    }

    pub(super) fn linear_step(
        &self,
        mut s: Step,
        t: &[Terms],
    ) -> Result<Step, (Option<usize>, CountsError)> {
        if t.iter().all(|p| p.linear.is_empty()) {
            return Ok(s);
        }
        let mut common = vec![0.; self.shared.len()];
        for ((p, l), d) in t.iter().zip(&s.local).zip(&mut s.delta) {
            for a in &p.linear {
                let g: Vec<_> = self.local.iter().map(|&j| a[j]).collect();
                for (&j, row) in self.local.iter().zip(&l.cov) {
                    d[j] -= dot(row, &g);
                }
                for (k, &j) in self.shared.iter().enumerate() {
                    common[k] += a[j]
                        + l.loading
                            .iter()
                            .zip(&g)
                            .map(|(row, v)| row[k] * v)
                            .sum::<f64>();
                }
            }
        }
        let ds: Vec<_> = s.common.iter().map(|row| dot(row, &common)).collect();
        let mut gain = 0.;
        for (i, ((p, l), d)) in t.iter().zip(&s.local).zip(&mut s.delta).enumerate() {
            for (&j, v) in self.shared.iter().zip(&ds) {
                d[j] -= v;
            }
            for (&j, row) in self.local.iter().zip(&l.loading) {
                d[j] -= dot(row, &ds);
            }
            for r in &p.rows {
                let v = dot(&r[..d.len()], d);
                gain += v * (2. * r[d.len()] - v);
            }
            for a in &p.linear {
                gain -= 2. * dot(a, d);
            }
            if !gain.is_finite() || d.iter().any(|x| !x.is_finite()) {
                return Err((Some(i), CountsError::NumericalRange));
            }
        }
        s.lambda = gain.max(0.).sqrt();
        Ok(s)
    }
}

pub(super) fn validate(s: &Step, t: &[Terms]) -> Result<(), (Option<usize>, CountsError)> {
    for (i, (p, d)) in t.iter().zip(&s.delta).enumerate() {
        if p.linear.iter().any(|a| {
            let (end, noise) = super::domain::product(a, d);
            end < -noise
        }) {
            return Err((
                Some(i),
                CountsError::Unidentifiable("step outside the zero-mean domain"),
            ));
        }
    }
    Ok(())
}

pub(super) fn check() {
    let p = Parameter {
        initial: 0.,
        lower: 0.,
        upper: 100.,
    };
    let layout = Layout::new(&[p, p], 0, &[Role::Pixel, Role::Shared]).unwrap();
    let x = vec![vec![0.; 2]; 2];
    let mut terms = vec![Terms::zero(2), Terms::zero(2)];
    terms[0].observe(0., 0., &[1., 1.], &[p, p]).unwrap();
    let s = layout.step(&x, &terms).unwrap();
    assert_eq!(s.active, [Some(ActiveBound::Lower)]);
    assert_eq!(s.local[0].active, s.active);
    assert_eq!(s.lambda, 0.);
    terms[0].observe(6., 1., &[1., 1.], &[p, p]).unwrap();
    terms[0].observe(1., 1., &[1., 0.], &[p, p]).unwrap();
    terms[1].observe(1., 1., &[0., 1.], &[p, p]).unwrap();
    let s = layout.step(&x, &terms).unwrap();
    for v in s.delta[0].iter().chain(&s.delta[1][1..]) {
        assert!((v - 4. / 3.).abs() < 1e-13);
    }
    assert!((s.lambda.powi(2) - 32. / 3.).abs() < 1e-13);
    for j in 0..2 {
        let a = if j == 0 { [1., 0.] } else { [0., 1.] };
        terms[0]
            .observe(0., 0., &a.map(|x| x * 5.), &[p, p])
            .unwrap();
    }
    let s = layout.step(&x, &terms).unwrap();
    assert_eq!(s.lambda, 0.);
    assert_eq!(s.active, [Some(ActiveBound::Lower)]);
    assert_eq!(s.local[0].active, s.active);
}
