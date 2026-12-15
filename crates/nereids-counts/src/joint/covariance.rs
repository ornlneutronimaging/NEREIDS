use super::local::dot;
use super::solve::Step;
use super::*;

fn quadratic(cov: &Matrix, w: &[f64]) -> f64 {
    cov.iter().zip(w).map(|(row, a)| a * dot(row, w)).sum()
}

impl Step {
    pub(super) fn conditional(&self) -> bool {
        self.active
            .iter()
            .chain(self.local.iter().flat_map(|l| &l.active))
            .any(Option::is_some)
    }

    pub(super) fn local_variance(&self, pixel: usize, term: usize) -> Option<f64> {
        let l = &self.local[pixel];
        l.active[term]
            .is_none()
            .then(|| l.cov[term][term] + quadratic(&self.common, &l.loading[term]))
    }

    pub(super) fn shared_variance(&self, term: usize) -> Option<f64> {
        self.active[term].is_none().then(|| self.common[term][term])
    }

    pub(super) fn variance(
        &self,
        weights: &Matrix,
        shared: &[f64],
    ) -> Result<Option<f64>, CountsError> {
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
                if l.active[i].is_some() && a != 0. {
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
        Ok(Some(var))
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
    let layout = Layout::new(&[p; 3], 2, &[Pixel, Pixel, Shared]).unwrap();
    let pixel = || Terms {
        loss: 0.,
        score: vec![0.; 3],
        info: vec![vec![4., 0., 2.], vec![0., 9., -3.], vec![2., -3., 4.]],
    };
    let mut x = vec![vec![1.; 3]; 2];
    let mut t = [pixel(), pixel()];
    let s = layout.step(&x, &t).unwrap();
    assert!(!s.conditional());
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
    };
    for w in [
        [0.5, 0., 0.5, 0., 0.],
        [1., 0., -1., 0., 0.],
        [1., 2., 3., 4., 5.],
    ] {
        let target: f64 = dense.iter().zip(w).map(|(row, v)| v * dot(row, &w)).sum();
        assert!((variance(w) - target / 144.).abs() < 1e-12);
    }
    assert_eq!(s.local_variance(0, 0), Some(45. / 144.));
    assert_eq!(s.shared_variance(0), Some(0.25));
    assert!(s.variance(&vec![], &[0.]).is_err());
    x[0][0] = 0.;
    t[0].score[0] = -1.;
    let bound = layout.step(&x, &t).unwrap();
    assert!(bound.conditional());
    assert_eq!(bound.local_variance(0, 0), None);
    assert!((bound.shared_variance(0).unwrap() - 0.2).abs() < 1e-14);
    assert_eq!(
        bound
            .variance(&vec![vec![1., 0.], vec![1., 0.]], &[0.])
            .unwrap(),
        None
    );
    for row in &mut x {
        row[2] = 10.;
    }
    t[1].score[2] = 1.;
    let fixed = layout.step(&x, &t).unwrap();
    assert_eq!(fixed.shared_variance(0), None);
    assert_eq!(fixed.local_variance(1, 0), Some(0.25));
    assert_eq!(fixed.variance(&vec![vec![0.; 2]; 2], &[1.]).unwrap(), None);
}
