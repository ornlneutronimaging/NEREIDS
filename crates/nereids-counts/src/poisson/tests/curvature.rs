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
