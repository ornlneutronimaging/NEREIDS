use super::*;
use std::cell::Cell;

struct Pulse {
    trust: bool,
    limit: f64,
    check_jacobian: bool,
    cancelled: Option<Cell<bool>>,
}

impl Pulse {
    fn check(&self, x: f64, jacobian: bool) -> Result<(), PoissonError> {
        assert!(
            !self.cancelled.as_ref().is_some_and(Cell::get),
            "evaluation after cancellation"
        );
        if jacobian == self.check_jacobian && x > self.limit {
            if let Some(stop) = &self.cancelled {
                stop.set(true);
                return Err(CANCELLED);
            }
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
            let run = |limit, cancelled| {
                let model = Pulse {
                    trust,
                    limit,
                    check_jacobian,
                    cancelled,
                };
                fit_poisson(&model, &[Some(4)], &[1.], &[(0.1, 3.)])
            };
            assert_eq!(
                run(1., Some(Cell::new(false))),
                Err(PoissonError::Model(CountsError::Resolution(
                    ResolutionError::Cancelled
                )))
            );
            let fit = |limit| run(limit, None);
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
