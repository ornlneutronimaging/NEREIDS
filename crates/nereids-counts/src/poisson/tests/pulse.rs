use super::*;

struct Pulse {
    trust: bool,
    limit: f64,
    check_jacobian: bool,
}

impl Pulse {
    fn check(&self, x: f64, jacobian: bool) -> Result<(), PoissonError> {
        if jacobian == self.check_jacobian && x > self.limit {
            return Err(PoissonError::Model(CountsError::Resolution(
                ResolutionError::InvalidRate,
            )));
        }
        Ok(())
    }
}

impl PoissonModel for Pulse {
    fn trust_region(&self) -> bool {
        self.trust
    }

    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        self.check(p[0], false)?;
        Ok(vec![p[0].powi(2)])
    }

    fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        self.check(p[0], true)?;
        Ok(vec![vec![2. * p[0]]])
    }
}

#[test]
fn pulse_domain_trials() {
    for trust in [false, true] {
        for check_jacobian in [false, true] {
            let fit = |limit| {
                let model = Pulse {
                    trust,
                    limit,
                    check_jacobian,
                };
                fit_poisson(&model, &[Some(4)], &[1.], &[(0.1, 3.)])
            };
            assert!(matches!(
                fit(0.9),
                Err(PoissonError::Model(CountsError::Resolution(
                    ResolutionError::InvalidRate
                )))
            ));
            let Err(PoissonError::NoProgress(last)) = fit(1.) else {
                panic!("infeasible descent, trust={trust}, jacobian={check_jacobian}")
            };
            assert_eq!(last.parameters, [1.]);
            assert!(last.last_invalid.is_none() && last.response_error.is_none());
            close(fit(2.4).unwrap().parameters[0], 2., 1e-7);
        }
    }
}
