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

// At the start both empty-bin means round down, hiding descent to rate one.
pub(super) fn constant_loss() {
    struct RateWithOffset(bool);
    impl PoissonModel for RateWithOffset {
        fn trust_region(&self) -> bool {
            self.0
        }
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            let t = 16777216. * (p[0] - 1.);
            Ok(vec![1e14 * p[0], 1e16 + t, 1e16 + (2. - t)])
        }
        fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![vec![1e14], vec![16777216.], vec![-16777216.]])
        }
    }
    let counts = [Some(100_000_000_000_000), Some(0), Some(0)];
    for trust in [false, true] {
        bounded_offset(trust);
        let fit = fit_poisson(
            &RateWithOffset(trust),
            &counts,
            &[1. + 2_f64.powi(-24)],
            &[(0.5, 2.)],
        );
        assert!(matches!(fit, Err(PoissonError::NoProgress(_))));
    }
}

fn bounded_offset(trust: bool) {
    struct Offset {
        trust: bool,
        sign: f64,
        jump: f64,
    }
    impl PoissonModel for Offset {
        fn trust_region(&self) -> bool {
            self.trust
        }
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            let u = p[0];
            Ok(vec![
                1e8 - self.sign * u + self.jump * u * u * (3. - 2. * u),
                1e16 + u,
                1e16 - u,
                1. + p.get(1).copied().unwrap_or(0.),
            ])
        }
        fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            let mut rows = vec![vec![0.; p.len()]; 4];
            rows[0][0] = -self.sign + 6. * self.jump * p[0] * (1. - p[0]);
            rows[1][0] = 1.;
            rows[2][0] = -1.;
            if p.len() == 2 {
                rows[3][1] = 1.;
            }
            Ok(rows)
        }
    }
    let counts = [Some(0), Some(0), Some(0), Some(2)];
    for sign in [1., -1.] {
        let bounds = if sign > 0. { (0., 1.) } else { (-1., 0.) };
        let model = Offset {
            trust,
            sign,
            jump: 0.,
        };
        let fit = fit_poisson(&model, &counts, &[0.], &[bounds]).unwrap();
        assert_eq!(fit.parameters, [sign]);
        let fit = fit_poisson(&model, &counts, &[0.; 2], &[bounds, (0., 2.)]).unwrap();
        assert_eq!(fit.parameters, [sign, 1.]);
    }
    for jump in [3., 1024.] {
        let model = Offset {
            trust,
            sign: 1.,
            jump,
        };
        let result = super::super::fit_poisson(
            &model,
            &counts,
            &[0.],
            &[(0., 1.)],
            &FitControl::new(1),
            0,
            true,
        );
        let Err(PoissonError::IterationLimit(state)) = result else {
            panic!("{result:?}")
        };
        assert!(state.parameters[0] < 1.);
    }
}

struct ProductRate(bool);
impl PoissonModel for ProductRate {
    fn trust_region(&self) -> bool {
        self.0
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok([1e-4, -1e-4]
            .map(|v| 1e15 * (1. + v + 1e-11 * p[0]))
            .to_vec())
    }
    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![vec![1e4]; 2])
    }
}

struct Correlated(bool, f64);
impl PoissonModel for Correlated {
    fn trust_region(&self) -> bool {
        self.0
    }
    fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
        Ok(vec![
            1e6 + 1e4 * p[0] + 990. * (p[1] - self.1),
            1e6 + 0.0199_f64.sqrt() * 1e3 * (p[1] - self.1),
            5e5 + 1e-4 * p[0],
            5e5 - 1e-4 * p[0],
        ])
    }
    fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
        Ok(vec![
            vec![1e4, 990.],
            vec![0., 0.0199_f64.sqrt() * 1e3],
            vec![1e-4, 0.],
            vec![-1e-4, 0.],
        ])
    }
}

pub(super) fn stalled() {
    vanished_column();
    for trust in [false, true] {
        endpoint_scores(trust);
        bracketed_width(trust);
    }
    for trust in [false, true] {
        let start = [1000.4248412871387];
        let fit = fit_poisson(
            &ProductRate(trust),
            &[Some(1_000_000_000_000_000); 2],
            &start,
            &[(-1e9, 1e9)],
        )
        .unwrap();
        assert_eq!(fit.termination, Some(crate::CountsTermination::Roundoff));
        assert_eq!(fit.parameters, start);
        close(fit.remaining_se.unwrap(), 1.9e-4, 1e-8);
        close(fit.covariance[0][0].unwrap(), 5e6, 1.);
        for top in [0., 1.] {
            let fit = fit_poisson(
                &Correlated(trust, top),
                &[Some(1_010_000), Some(1_007_798), Some(0), Some(0)],
                &[0., top - 1e-10],
                &[(0., 10.), (top - 1., top)],
            )
            .unwrap();
            close(fit.parameters[0], 1., 1e-8);
            assert_eq!(fit.parameters[1], top);
            assert_eq!(fit.termination, Some(crate::CountsTermination::Stationary));
        }
    }

    struct Cycle;
    impl PoissonModel for Cycle {
        fn trust_region(&self) -> bool {
            false
        }
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            let x = p[0];
            let base = 0.5 / (64. * f64::EPSILON);
            let k = (1e6_f64 * (1.8 - 1.8 * 1.8 / 100.)).sqrt();
            Ok(vec![
                100. + x * (-1.8 + x * (3.6 - 1.3 * x)),
                base + 1e-4 * x,
                base - 1e-4 * x,
                1e6 + x * (1. - x) * (k * (1. - x)),
            ])
        }
        fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            let x = p[0];
            let k = (1e6_f64 * (1.8 - 1.8 * 1.8 / 100.)).sqrt();
            Ok(vec![
                vec![-1.8 + x * (7.2 - 3.9 * x)],
                vec![1e-4],
                vec![-1e-4],
                vec![k * (1. - x) * (1. - 3. * x)],
            ])
        }
    }
    let fit = fit_poisson(
        &Cycle,
        &[Some(0), Some(0), Some(0), Some(1_000_000)],
        &[0.],
        &[(0., 10.)],
    )
    .unwrap();
    assert_eq!(fit.iterations, 11);
    close(fit.parameters[0], 0.2937, 1e-4);
    struct Steep;
    impl PoissonModel for Steep {
        fn trust_region(&self) -> bool {
            true
        }
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            let x = p[0];
            Ok(vec![
                1e6 + 1e3 * x - 666.6666666667 * (-1.5e6 * x).exp(),
                5e5 + 1e-4 * x,
                5e5 - 1e-4 * x,
            ])
        }
        fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![
                vec![1e3 + 1.5e6 * 666.6666666667 * (-1.5e6 * p[0]).exp()],
                vec![1e-4],
                vec![-1e-4],
            ])
        }
    }
    let fit = fit_poisson(
        &Steep,
        &[Some(1_010_000), Some(0), Some(0)],
        &[0.],
        &[(0., 100.)],
    )
    .unwrap();
    close(fit.parameters[0], 10., 1e-7);
    assert_eq!(fit.termination, Some(crate::CountsTermination::Stationary));
}

fn endpoint_scores(trust: bool) {
    const X: f64 = 1000.4248412871387;
    struct Peak(bool);
    impl PoissonModel for Peak {
        fn trust_region(&self) -> bool {
            self.0
        }
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            let mut mu = ProductRate(self.0).expected(p)?;
            let t = p[0] - X;
            mu.push(1e6 * (-0.5e-11 * t * t).exp() + 1.);
            Ok(mu)
        }
        fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            let t = p[0] - X;
            Ok(vec![
                vec![1e4],
                vec![1e4],
                vec![-1e-5 * t * (-0.5e-11 * t * t).exp()],
            ])
        }
    }
    let y = Some(1_000_000_000_000_000);
    let fit = fit_poisson(&Peak(trust), &[y, y, Some(0)], &[X], &[(-1e9, 1e9)]);
    assert!(matches!(fit, Err(PoissonError::NoProgress(_))), "{fit:?}");
    struct Jump(bool);
    impl PoissonModel for Jump {
        fn trust_region(&self) -> bool {
            self.0
        }
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            let x = p[0];
            Ok(vec![
                100. - 2e-4 * x + if x > 0. { 4e-5 } else { 0. },
                1e6 + 1e3 * x,
            ])
        }
        fn jacobian(&self, _: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![vec![-2e-4], vec![1e3]])
        }
    }
    let fit = fit_poisson(
        &Jump(trust),
        &[Some(0), Some(1_000_000)],
        &[0.],
        &[(-10., 10.)],
    );
    assert!(matches!(fit, Err(PoissonError::NoProgress(_))), "{fit:?}");
}

fn bracketed_width(trust: bool) {
    struct Width(bool);
    impl PoissonModel for Width {
        fn trust_region(&self) -> bool {
            self.0
        }
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            let t = 2_f64.powi(-20) + 0.01 * (p[1] - 1.);
            Ok(vec![
                1e8 + 1e4 * (p[0] + p[1] * p[1] - 1.),
                1e8 + 10. * p[1],
                1e10 + t,
                1e10 + (2_f64.powi(-19) - t),
            ])
        }
        fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            Ok(vec![
                vec![1e4, 2e4 * p[1]],
                vec![0., 10.],
                vec![0., 0.01],
                vec![0., -0.01],
            ])
        }
    }
    let fit = fit_poisson(
        &Width(trust),
        &[Some(100_000_000), Some(100_000_000), Some(0), Some(0)],
        &[0., 1.],
        &[(-3., 3.), (0., 2.)],
    )
    .unwrap();
    assert_eq!(fit.termination, Some(crate::CountsTermination::Roundoff));
    assert_eq!(fit.parameters, [0., 1.]);
    close(fit.remaining_se.unwrap(), 0.001, 1e-8);
}

fn vanished_column() {
    struct Wedge;
    impl PoissonModel for Wedge {
        fn expected(&self, p: &[f64]) -> Result<Vec<f64>, PoissonError> {
            let s = p[1] + p[2];
            let d = p[1] - p[2];
            Ok(vec![
                1e6 + 1e5 * s,
                1e-9 + d + 10. * s * s,
                1e6 + 1e5 * d,
                1e6 + 1e4 * p[3],
                1e6 + 1e5 * p[0] * p[1],
            ])
        }
        fn jacobian(&self, p: &[f64]) -> Result<Vec<Vec<f64>>, PoissonError> {
            let t = 20. * (p[1] + p[2]);
            Ok(vec![
                vec![0., 1e5, 1e5, 0.],
                vec![0., 1. + t, -1. + t, 0.],
                vec![0., 1e5, -1e5, 0.],
                vec![0., 0., 0., 1e4],
                vec![1e5 * p[1], 1e5 * p[0], 0., 0.],
            ])
        }
    }
    let y = [2_000_000, 0, 500_000, 1_100_000, 1_100_000].map(Some);
    let mut bounds = [(-10., 10.); 4];
    bounds[3].1 = 1e-10;
    let fit = fit_poisson(&Wedge, &y, &[0.; 4], &bounds).unwrap();
    assert_eq!(fit.termination, Some(crate::CountsTermination::Stationary));
    assert_eq!(fit.iterations, 4);
    assert_eq!(fit.parameters[3], bounds[3].1);
    assert!(fit.half_deviance < 5833.);
}

pub(super) fn empty_bin_shift() {
    let model = Rate(vec![1., 0.]);
    let counts = [Some(1), Some(0)];
    let fit = fit_poisson(&model, &counts, &[1.], &[(0., 2.)]).unwrap();
    let change = |x| {
        crate::fit::grid_shift(&model, &Rate(vec![1., x]), &counts, &fit, 1.)
            .unwrap()
            .unwrap()
    };
    assert!(change(1e-300) < 0.1);
    close(change(0.01), 0.2, 1e-14);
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

pub(super) fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected} (tol {tolerance})"
    );
}
