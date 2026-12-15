use super::*;

struct Curved;

impl PoissonModel for Curved {
    fn trust_region(&self) -> bool {
        true
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        let t = p[0] - 1.;
        let m = 1e6 + 100. * t;
        Ok(vec![m + 1e8 * t * t, m])
    }
    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![100. + 2e8 * (p[0] - 1.)], vec![100.]])
    }
}

pub(super) fn observed_curvature() {
    let counts = [Some(500_000), Some(1_500_000)];
    let optimum = 5e5 * 0.5_f64.ln() + 1.5e6 * 1.5_f64.ln();
    for start in [0.999, 1.000001, 1.001] {
        let fit = fit_poisson(&Curved, &counts, &[start], &[(0.999, 1.001)]).unwrap();
        close(fit.parameters[0], 1., 1e-8);
        close(fit.half_deviance, optimum, 1e-8);
    }
}

struct Offset(bool);

impl PoissonModel for Offset {
    fn trust_region(&self) -> bool {
        self.0
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok(vec![100. + p[0]; 2])
    }
    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![1.]; 2])
    }
}

pub(super) fn offset() {
    for trust in [false, true] {
        let start = -5e-8;
        let fit = |lower| {
            fit_poisson(
                &Offset(trust),
                &[Some(99), Some(101)],
                &[start],
                &[(lower, 1.)],
            )
            .unwrap()
        };
        let interior = fit(-1.);
        assert_eq!(interior.iterations, 0);
        assert_eq!(interior.parameters, [start]);
        close(
            interior.covariance[0][0].unwrap(),
            (100. + start) / 2.,
            1e-12,
        );
        let bound = fit(start);
        assert!(bound.iterations > 0);
        close(bound.parameters[0], 0., 2e-13);
    }
}
