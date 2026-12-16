use super::*;
use nereids_core::records::BoundEffect;

impl Scoring {
    pub(super) fn releases(
        &self,
        counts: &[Option<u64>],
        fit: &PoissonFit,
    ) -> Vec<(usize, Option<Vec<Vec<f64>>>)> {
        let mut columns: Vec<_> = fit
            .active_bounds
            .iter()
            .enumerate()
            .filter_map(|(j, b)| b.is_none().then_some(j))
            .collect();
        if columns.is_empty() {
            return vec![];
        }
        let mut releases = Vec::new();
        for (j, bound) in fit.active_bounds.iter().enumerate() {
            if !matches!(bound, Some(ActiveBound::Lower | ActiveBound::Upper)) {
                continue;
            }
            if counts
                .iter()
                .zip(&self.jacobian)
                .all(|(y, row)| y.is_none() || row[j] == 0.)
            {
                continue;
            }
            columns.push(j);
            let mut h = vec![vec![0.; columns.len()]; columns.len()];
            let mut regular = true;
            for ((y, row), mu) in counts.iter().zip(&self.jacobian).zip(&self.means) {
                if y.is_none() {
                    continue;
                }
                if *mu == 0. {
                    regular &= columns.iter().all(|&i| row[i] == 0.);
                    continue;
                }
                let root = mu.sqrt();
                for (a, &i) in columns.iter().enumerate() {
                    for (b, &k) in columns.iter().enumerate() {
                        h[a][b] += (row[i] / root) * (row[k] / root);
                    }
                }
            }
            let inverse = if regular {
                Cholesky::factor(&h, 0.).ok().and_then(|f| f.inverse().ok())
            } else {
                None
            };
            releases.push((j, inverse));
            columns.pop();
        }
        releases
    }
}

impl PoissonFit {
    pub(crate) fn effects(&self, bounds: &Bounds, names: &[String]) -> Vec<BoundEffect> {
        let targets: Vec<_> = self
            .covariance
            .iter()
            .enumerate()
            .filter_map(|(i, row)| row[i].map(|v| (i, v)))
            .collect();
        self.releases
            .iter()
            .flat_map(|(j, c)| {
                let (lo, hi) = bounds[*j];
                BoundEffect::check(&names[*j], hi - lo, Some(1.), &targets, c.as_deref())
            })
            .collect()
    }
}

#[cfg(test)]
pub(super) fn check_releases() {
    use nereids_core::records::ReleaseFailure::*;
    struct Means;
    impl PoissonModel for Means {
        fn expected(&self, _: &[f64]) -> Result<Vec<f64>, PoissonError> {
            Ok(vec![1., 4., 9., 16.])
        }
        fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![
                vec![1., 1., 1., 2.],
                vec![0., 2., 0., 0.],
                vec![0., 0., 3., 0.],
                vec![0.; 4],
            ])
        }
    }
    let names = ["a", "b", "c", "d"].map(String::from);
    for width in [0.48, 0.4841, 0.485, f64::INFINITY] {
        let bounds = [(0., 2.), (0., width), (-1., 0.), (0., 3.)];
        let fit = fit_poisson(
            &Means,
            &[Some(1), Some(4), Some(9), Some(16)],
            &[1., 0., 0., 0.],
            &bounds,
            &FitControl::new(1),
            0,
            true,
        )
        .unwrap();
        assert_eq!(fit.covariance[0][0], Some(1.));
        let seen = [Some(1), Some(4), Some(9), None];
        let mut jacobian = Means.jacobian(&[]).unwrap();
        jacobian[0][3] = 0.;
        jacobian[3][3] = 1.;
        let scored = Scoring::evaluate(
            &seen,
            Means.expected(&[]).unwrap(),
            jacobian,
            &fit.active_bounds,
            3,
        )
        .unwrap();
        assert_eq!(
            scored
                .releases(&seen, &fit)
                .iter()
                .map(|x| x.0)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        let effects = fit.effects(&bounds, &names);
        let expected = if width < 0.4843 {
            vec![("c", Sensitive), ("d", Indeterminate)]
        } else {
            vec![("b", Sensitive), ("c", Sensitive), ("d", Indeterminate)]
        };
        assert_eq!(
            effects
                .into_iter()
                .map(|e| (e.term, e.reason))
                .collect::<Vec<_>>(),
            expected
                .into_iter()
                .map(|(s, r)| (s.to_owned(), r))
                .collect::<Vec<_>>()
        );
    }
}
