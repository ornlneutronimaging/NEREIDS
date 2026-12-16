use super::step::Step;
use super::step::dot;
use super::*;

pub(super) fn quadratic(cov: &Matrix, w: &[f64]) -> f64 {
    cov.iter().zip(w).map(|(row, a)| a * dot(row, w)).sum()
}

#[derive(Debug, PartialEq)]
pub(super) struct Variance {
    pub(super) value: f64,
    pub(super) conditional: bool,
}

impl Step {
    fn estimate(&self, value: f64) -> Option<Variance> {
        (value.is_finite() && value >= 0. && (self.domain.is_empty() || value > 0.)).then(|| {
            Variance {
                value,
                conditional: self.conditional(),
            }
        })
    }

    pub(super) fn conditional(&self) -> bool {
        !self.domain.is_empty()
            || self
                .active
                .iter()
                .chain(self.local.iter().flat_map(|l| &l.active))
                .any(Option::is_some)
    }

    pub(super) fn local_variance(&self, pixel: usize, term: usize) -> Option<Variance> {
        let l = self.local.get(pixel)?;
        if self.zero.contains(&(Some(pixel), term))
            || *l.missing.get(term)?
            || l.active.get(term)?.is_some()
        {
            return None;
        }
        self.estimate(l.cov[term][term] + quadratic(&self.common, &l.loading[term]))
    }

    pub(super) fn shared_variance(&self, term: usize) -> Option<Variance> {
        if self.zero.contains(&(None, term)) || self.active.get(term)?.is_some() {
            return None;
        }
        self.estimate(self.common[term][term])
    }

    pub(super) fn variance(
        &self,
        weights: &Matrix,
        shared: &[f64],
    ) -> Result<Option<Variance>, CountsError> {
        if weights.len() != self.local.len()
            || shared.len() != self.common.len()
            || weights
                .iter()
                .zip(&self.local)
                .any(|(w, l)| w.len() != l.cov.len())
            || weights
                .iter()
                .flatten()
                .chain(shared)
                .any(|v| !v.is_finite())
        {
            return Err(CountsError::InvalidInput(
                "Specify finite weights for every pixel and shared term.",
            ));
        }
        if self
            .zero
            .iter()
            .any(|&(pixel, k)| pixel.map_or_else(|| shared[k], |i| weights[i][k]) != 0.)
        {
            return Ok(None);
        }
        let mut response = shared.to_vec();
        if self
            .active
            .iter()
            .zip(shared)
            .any(|(state, &w)| state.is_some() && w != 0.)
        {
            return Ok(None);
        }
        let mut var = 0.;
        for (w, l) in weights.iter().zip(&self.local) {
            var += quadratic(&l.cov, w);
            for (i, &a) in w.iter().enumerate() {
                if (l.missing[i] || l.active[i].is_some()) && a != 0. {
                    return Ok(None);
                }
                for (r, b) in response.iter_mut().zip(&l.loading[i]) {
                    *r += a * b;
                }
            }
        }
        var += quadratic(&self.common, &response);
        if !var.is_finite() || var < 0. {
            return Err(CountsError::NumericalRange);
        }
        Ok(self.estimate(var))
    }
}

pub(crate) fn check_covariance() {
    use super::score::Terms;
    use Role::*;
    let p = Parameter {
        initial: 1.,
        lower: 0.,
        upper: 10.,
    };
    check_offset(p);
    let layout = Layout::new(&[p; 3], 2, &[Pixel, Pixel, Shared]).unwrap();
    let pixel = || Terms {
        rows: vec![
            vec![2., 0., 1., 3.],
            vec![0., 3., -1., 2.],
            vec![0., 0., 2_f64.sqrt(), 2_f64.sqrt()],
        ],
        ..Terms::zero(3)
    };
    let t = [pixel(), pixel()];
    let mut faces = layout.interior(2);
    let s = layout.restricted(&t, &faces).unwrap();
    for row in &s.delta {
        assert!(row.iter().all(|x| (x - 1.).abs() < 1e-13));
    }
    assert!((s.lambda - 30_f64.sqrt()).abs() < 1e-13);
    assert!(!s.conditional());
    assert!(s.estimate(f64::INFINITY).is_none());
    assert!(s.estimate(-1.).is_none());
    assert!(s.local_variance(2, 0).is_none());
    let dense = [
        [45., -6., 9., -6., -18.],
        [-6., 20., -6., 4., 12.],
        [9., -6., 45., -6., -18.],
        [-6., 4., -6., 20., 12.],
        [-18., 12., -18., 12., 36.],
    ];
    let full = [
        [4., 0., 0., 0., 2.],
        [0., 9., 0., 0., -3.],
        [0., 0., 4., 0., 2.],
        [0., 0., 0., 9., -3.],
        [2., -3., 2., -3., 8.],
    ];
    for (i, row) in dense.iter().enumerate() {
        for (j, col) in full.iter().enumerate() {
            assert_eq!(dot(row, col), if i == j { 144. } else { 0. });
        }
    }
    let variance = |w: [f64; 5]| {
        s.variance(&vec![w[..2].to_vec(), w[2..4].to_vec()], &w[4..])
            .unwrap()
            .unwrap()
            .value
    };
    for w in [
        [0.5, 0., 0.5, 0., 0.],
        [1., 0., -1., 0., 0.],
        [1., 2., 3., 4., 5.],
    ] {
        let target: f64 = dense.iter().zip(w).map(|(row, v)| v * dot(row, &w)).sum();
        assert!((variance(w) - target / 144.).abs() < 1e-12);
    }
    assert!((s.local_variance(0, 0).unwrap().value - 45. / 144.).abs() < 1e-14);
    assert!((s.shared_variance(0).unwrap().value - 0.25).abs() < 1e-14);
    assert!((variance([1., 0., 0., 0., 1.]) - 5. / 16.).abs() < 1e-13);
    assert!((variance([1., 0., 0., 0., -1.]) - 13. / 16.).abs() < 1e-13);
    assert!(s.variance(&vec![], &[0.]).is_err());
    faces.local[0][0] = Some(crate::ActiveBound::Lower);
    let bound = layout.restricted(&t, &faces).unwrap();
    assert!(bound.conditional());
    assert_eq!(bound.local_variance(0, 0), None);
    assert!((bound.shared_variance(0).unwrap().value - 0.2).abs() < 1e-14);
    assert_eq!(
        bound
            .variance(&vec![vec![1., 0.], vec![1., 0.]], &[0.])
            .unwrap(),
        None
    );
    assert!(
        bound
            .variance(&vec![vec![0., 0.], vec![1., 0.]], &[0.])
            .unwrap()
            .unwrap()
            .conditional
    );
    faces.shared[0] = Some(crate::ActiveBound::Upper);
    let fixed = layout.restricted(&t, &faces).unwrap();
    assert_eq!(fixed.shared_variance(0), None);
    assert_eq!(
        fixed.local_variance(1, 0),
        Some(Variance {
            value: 0.25,
            conditional: true
        })
    );
    assert_eq!(fixed.variance(&vec![vec![0.; 2]; 2], &[1.]).unwrap(), None);
}

fn check_offset(p: Parameter) {
    use super::score::Terms;
    use crate::ActiveBound;
    let l = Layout::new(&[p; 3], 1, &[Role::Pixel, Role::Shared, Role::Shared]).unwrap();
    let pixel = || Terms {
        rows: vec![
            vec![1., 1., -2., 5.],
            vec![0., 2., 1., 2.],
            vec![0., 0., 1., 4.],
        ],
        ..Terms::zero(3)
    };
    let mut faces = l.interior(2);
    faces.shared[0] = Some(ActiveBound::Upper);
    let s = l
        .restricted_at(
            &[pixel(), pixel()],
            &faces,
            &[vec![0., 1., 0.], vec![0., 1., 0.]],
        )
        .unwrap();
    assert!(s.shared_variance(0).is_none());
    let v = s.shared_variance(1).unwrap();
    assert!(v.conditional && (v.value - 0.25).abs() < 1e-14);
    for d in s.delta.iter() {
        assert!((d[0] - 8.).abs() < 1e-13 && d[1] == 1. && (d[2] - 2.).abs() < 1e-13);
    }
    assert!((s.lambda.powi(2) - 74.).abs() < 1e-12);
    let v = s
        .variance(&vec![vec![1.], vec![0.]], &[0., -2.])
        .unwrap()
        .unwrap();
    assert!((v.value - 1.).abs() < 1e-13);
}
