mod curve;
use super::*;

use curve::Curve;

const OPEN: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

fn line(x: f64, p: &[f64]) -> (f64, Vec<f64>) {
    (p[0] + p[1] * x, vec![1.0, x])
}

fn weighted_line(slope: (f64, f64)) -> LmFit {
    let model = Curve {
        x: vec![0.0, 1.0, 2.0, f64::NAN],
        equation: line,
    };
    least_squares(
        &model,
        &[Some(1.0), Some(2.0), Some(5.0), None],
        &[1.0, 2.0, 1.0, 0.0],
        &[0.0, 0.0],
        &[OPEN, slope],
    )
    .unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-7 * expected.abs().max(1.0),
        "{actual} vs {expected}"
    );
}

#[test]
fn weighted_normal_equations() {
    let fit = weighted_line(OPEN);
    close(fit.state.parameters[0], 8.0 / 9.0);
    close(fit.state.parameters[1], 2.0);
    close(fit.state.chi_square, 2.0 / 9.0);
    assert_eq!(fit.degrees_of_freedom, 1);
    close(fit.covariance[0][0], 17.0 / 18.0);
    close(fit.covariance[0][1], -0.5);
    close(fit.covariance[1][0], -0.5);
    close(fit.covariance[1][1], 0.5);
}

#[test]
fn upper_bound_covariance() {
    let fit = weighted_line((0.0, 1.0));
    close(fit.state.parameters[0], 17.0 / 9.0);
    assert_eq!(fit.state.parameters[1], 1.0);
    close(fit.state.chi_square, 20.0 / 9.0);
    assert_eq!(
        fit.state.active_bounds,
        [ActiveBound::Free, ActiveBound::Upper]
    );
    assert_eq!(fit.degrees_of_freedom, 1);
    assert_eq!(fit.covariance.len(), 1);
    assert_eq!(fit.covariance[0].len(), 1);
    close(fit.covariance[0][0], 4.0 / 9.0);
    let (j, c) = &fit.releases[0];
    assert_eq!(*j, 1);
    let c = c.as_deref().unwrap();
    close(c[0][0], 17. / 18.);
    close(c[1][1], 0.5);
    use nereids_core::records::{BoundEffect, ReleaseFailure};
    let check = |scale| BoundEffect::check("slope", 0.4, scale, &[(0, 4. / 9.)], Some(c));
    assert_eq!(check(Some(1.))[0].reason, ReleaseFailure::Sensitive);
    assert!(check(Some(2.)).is_empty());
    assert_eq!(check(None)[0].reason, ReleaseFailure::Indeterminate);
    let flat = Linearization {
        columns: vec![vec![1.], vec![0.]],
        scales: vec![1., 0.],
        gradient: vec![0., 0.],
    };
    assert!(flat.releases(&[0], &fit.state.active_bounds).is_empty());
}

#[test]
fn insufficient_points_and_fixed_parameter() {
    let model = Curve {
        x: vec![0.0],
        equation: line,
    };
    let fit = |bounds: &[_]| least_squares(&model, &[Some(2.0)], &[1.0], &[2.0, 0.0], bounds);
    let unidentified = fit(&[OPEN, OPEN]).unwrap();
    assert_eq!(unidentified.undetermined, [1]);
    assert_eq!(unidentified.degrees_of_freedom, 0);
    let sloped = Curve {
        x: vec![1.],
        equation: line,
    };
    assert!(matches!(
        least_squares(&sloped, &[Some(2.)], &[1.], &[2., 0.], &[OPEN; 2]),
        Err(LmError::InsufficientPoints {
            included: 1,
            free: 2
        })
    ));
    let result = fit(&[OPEN, (0.0, 0.0)]).unwrap();
    assert_eq!(
        result.state.active_bounds,
        [ActiveBound::Free, ActiveBound::Fixed]
    );
    assert_eq!(result.degrees_of_freedom, 0);
    close(result.covariance[0][0], 1.0);
}

#[test]
fn invalid_standard_deviations() {
    let model = Curve {
        x: vec![0.0],
        equation: line,
    };
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            least_squares(&model, &[Some(0.0)], &[sigma], &[1.0, 1.0], &[OPEN; 2]),
            Err(LmError::InvalidSigma { point: 0 })
        ));
    }
}

#[test]
fn invalid_inputs_and_overflow() {
    let model = Curve {
        x: vec![0.0],
        equation: line,
    };
    let run = |y, sigma: &[_], bounds: &[_]| {
        least_squares(&model, &[Some(y)], sigma, &[1.0, 2.0], bounds)
    };
    assert!(matches!(
        run(f64::NAN, &[1.0], &[OPEN; 2]),
        Err(LmError::InvalidInput)
    ));
    assert!(matches!(
        run(0.0, &[], &[OPEN; 2]),
        Err(LmError::InvalidInput)
    ));
    assert!(matches!(
        run(0.0, &[1.0], &[OPEN, (0.0, 1.0)]),
        Err(LmError::InvalidInput)
    ));
    assert!(matches!(
        run(1e300, &[1.0], &[OPEN; 2]),
        Err(LmError::ArithmeticOverflow)
    ));
}

#[test]
fn nonfinite_model_outputs() {
    struct Width(f64);
    impl Model for Width {
        fn predict(&self, p: &[f64], values: &mut [f64]) -> Result<(), ModelError> {
            if p[0] < 0. {
                return Err(ResolutionError::InvalidRate.into());
            }
            if p[0] > self.0 {
                return Err(ModelError::InvalidTimes);
            }
            values[0] = p[0].powi(2);
            Ok(())
        }
        fn jacobian(&self, p: &[f64], values: &mut [f64]) -> Result<(), ModelError> {
            values[0] = 2. * p[0];
            Ok(())
        }
    }
    struct Oversized;
    impl Model for Oversized {
        fn predict(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
            if p[0] > 1.5 {
                return Err(ModelError::Resolution(ResolutionError::ResponseSize {
                    needed: 2,
                    limit: 1,
                }));
            }
            out[0] = p[0] * p[0];
            Ok(())
        }
        fn jacobian(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
            if p[0] > 1.1 {
                return Err(ModelError::Resolution(ResolutionError::ResponseSize {
                    needed: 2,
                    limit: 1,
                }));
            }
            out[0] = 2. * p[0];
            Ok(())
        }
    }
    let limited = |p| least_squares(&Oversized, &[Some(1.)], &[1.], &[p], &[OPEN]);
    close(limited(0.1).unwrap().state.parameters[0], 1.);
    let Err(LmError::IterationLimit(last)) =
        solve(&Oversized, &[Some(1.)], &[1.], &[0.1], &[OPEN], 1)
    else {
        panic!()
    };
    assert!(matches!(
        last.response_error.as_deref(),
        Some(ResolutionError::ResponseSize { .. })
    ));
    assert!(matches!(
        limited(2.),
        Err(LmError::Model(ModelError::Resolution(
            ResolutionError::ResponseSize { .. }
        )))
    ));
    let fit = |maximum| least_squares(&Width(maximum), &[Some(1.)], &[1.], &[0.1], &[OPEN]);
    let rate = |p| least_squares(&Width(2.), &[Some(-1.)], &[1.], &[p], &[OPEN]);
    assert!(matches!(
        rate(-1.),
        Err(LmError::Model(ModelError::Resolution(
            ResolutionError::InvalidRate
        )))
    ));
    assert!(matches!(rate(0.1), Err(LmError::NoProgress(..))));
    close(fit(1.5).unwrap().state.parameters[0], 1.);
    assert!(matches!(
        fit(0.1),
        Err(LmError::Model(ModelError::InvalidTimes))
    ));
    let Err(LmError::IterationLimit(last)) =
        solve(&Width(0.1), &[Some(1.)], &[1.], &[0.1], &[OPEN], 1)
    else {
        panic!("expected iteration limit after a rejected trial");
    };
    let width = least_squares(&Width(2.), &[Some(1.)], &[1.], &[0.], &[(0., 2.)]).unwrap();
    close(width.state.parameters[0], 1.);
    for datum in [-1., 0.] {
        let fit = least_squares(
            &Width(2.),
            &[Some(datum)],
            &[1.],
            &[if datum == 0. { 0. } else { 1. }],
            &[(0., 2.)],
        )
        .unwrap();
        assert_eq!(fit.state.active_bounds, [ActiveBound::Lower]);
        assert!(fit.undetermined.is_empty() && fit.covariance.is_empty());
    }
    let domain = least_squares(&Width(0.), &[Some(-1.)], &[1.], &[0.], &[(0., 2.)]).unwrap();
    assert_eq!(domain.state.active_bounds, [ActiveBound::Lower]);
    let nonfinite = Curve {
        x: vec![0.],
        equation: |_, p: &[f64]| (if p[0] > 0. { f64::NAN } else { 0. }, vec![0.]),
    };
    let domain = least_squares(&nonfinite, &[Some(-1.)], &[1.], &[0.], &[(0., 2.)]).unwrap();
    assert_eq!(domain.state.active_bounds, [ActiveBound::Lower]);
    let Err(LmError::IterationLimit(stopped)) =
        solve(&Width(0.55), &[Some(1.)], &[1.], &[0.5], &[OPEN], 9)
    else {
        panic!()
    };
    assert!(stopped.parameters[0] > 0.5);
    assert_eq!(stopped.moving, [0]);
    assert_eq!(last.parameters, [0.1]);
    assert_eq!(last.iterations, 1);
    let run = |value, derivative| {
        let model = Curve {
            x: vec![0.0],
            equation: |_, _: &[f64]| (value, vec![derivative]),
        };
        least_squares(&model, &[Some(0.0)], &[1.0], &[0.0], &[OPEN])
    };
    assert!(matches!(
        run(f64::NAN, 1.0),
        Err(LmError::NonFinitePrediction { point: 0 })
    ));
    assert!(matches!(
        run(0.0, f64::INFINITY),
        Err(LmError::NonFiniteJacobian {
            point: 0,
            parameter: 0
        })
    ));
}

#[test]
fn singular_design() {
    let model = Curve {
        x: vec![1.0, 1.0],
        equation: line,
    };
    assert!(matches!(
        least_squares(&model, &[Some(2.0); 2], &[1.0; 2], &[1.0; 2], &[OPEN; 2]),
        Err(LmError::SingularNormalMatrix)
    ));
}

#[test]
fn iteration_limit_state() {
    let model = Curve {
        x: vec![0.0],
        equation: |_, p: &[f64]| (p[0], vec![1.0]),
    };
    let Err(LmError::IterationLimit(last)) =
        solve(&model, &[Some(2.0)], &[1.0], &[0.0], &[OPEN], 1)
    else {
        panic!()
    };
    assert_eq!(last.iterations, 1);
    close(last.parameters[0], 2.0 / 1.001);
    close(last.chi_square, (2.0 - 2.0 / 1.001_f64).powi(2));
    assert_eq!(last.active_bounds, [ActiveBound::Free]);
    let fit = solve(&model, &[Some(5.0)], &[1.0], &[0.0], &[(0.0, 1.0)], 1).unwrap();
    assert_eq!(fit.state.active_bounds, [ActiveBound::Upper]);
    assert_eq!(fit.state.chi_square, 16.0);
    assert!(fit.covariance.is_empty());
}

#[test]
fn scipy_bounded_regressions() {
    let text = include_str!("../../tests/data/scipy_reference.txt");
    for row in text.lines().skip(1) {
        let (name, numbers) = row.split_once(' ').unwrap();
        let reference: Vec<f64> = numbers
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let (data, bounds, active) = match name {
            "decay" => (
                [5.3, 3.5, 2.7, 1.7, 1.3, 0.85],
                [(1.0, 4.0), (0.1, 2.0)],
                [ActiveBound::Upper, ActiveBound::Free],
            ),
            "saturation" => (
                [0.1, 1.5, 2.3, 2.8, 3.1, 3.5],
                [(2.0, 8.0), (0.2, 6.0)],
                [ActiveBound::Free; 2],
            ),
            _ => unreachable!(),
        };
        let model = Curve {
            x: (0..6).map(f64::from).collect(),
            equation: |x: f64, p: &[f64]| {
                if name == "decay" {
                    let e = (-p[1] * x).exp();
                    (p[0] * e, vec![e, -x * p[0] * e])
                } else {
                    let d = p[1] + x;
                    (p[0] * x / d, vec![x / d, -p[0] * x / d.powi(2)])
                }
            },
        };
        let fit = least_squares(
            &model,
            &data.map(Some),
            &[1.0, 0.75, 1.25, 0.5, 1.0, 1.5],
            &[3.0, 1.0],
            &bounds,
        )
        .unwrap();
        assert_eq!(fit.state.active_bounds, active);
        let actual: Vec<_> = fit
            .state
            .parameters
            .into_iter()
            .chain([fit.state.chi_square])
            .chain(fit.covariance.into_iter().flatten())
            .collect();
        assert_eq!(actual.len(), reference.len());
        for (a, b) in actual.into_iter().zip(reference) {
            close(a, b);
        }
    }
}

#[test]
fn rounded_linear_solution() {
    let model = Curve {
        x: vec![7.0],
        equation: |x, p: &[f64]| (x * p[0], vec![x]),
    };
    let fit = least_squares(&model, &[Some(29.0)], &[1.0], &[0.0], &[OPEN]).unwrap();
    assert!((fit.state.parameters[0] - 29.0 / 7.0).abs() <= f64::EPSILON * 29.0 / 7.0);
    close(fit.covariance[0][0], 1.0 / 49.0);
}

#[test]
fn nearly_parallel_columns() {
    let offset = Curve {
        x: vec![1., 0.],
        equation: |x, p: &[f64]| (x * p[0], vec![x]),
    };
    let data = [Some(1e8), Some(2e11)];
    for sign in [1., -1.] {
        let bounds = if sign > 0. { (0., 1.) } else { (-1., 0.) };
        let y = [Some(sign * 1e8), data[1]];
        let fit = least_squares(&offset, &y, &[1.; 2], &[0.], &[bounds]).unwrap();
        assert_eq!(fit.state.parameters, [sign]);
    }
    let pair = Curve {
        x: vec![1., 0., 2.],
        equation: |x, p: &[f64]| match x {
            1. => (p[0], vec![1., 0.]),
            2. => (p[1], vec![0., 1.]),
            _ => (0., vec![0., 0.]),
        },
    };
    let fit = least_squares(
        &pair,
        &[data[0], data[1], Some(0.5)],
        &[1.; 3],
        &[0.; 2],
        &[(0., 1.), OPEN],
    )
    .unwrap();
    assert_eq!(fit.state.parameters[0], 1.);
    assert!((fit.state.parameters[1] - 0.5).abs() <= 1e-4);

    for jump in [2., 1024.] {
        let loss = Curve {
            x: vec![1., 0.],
            equation: |x, p: &[f64]| {
                let u = p[0];
                (
                    x * (u - jump * u * u * (3. - 2. * u)),
                    vec![x * (1. - 6. * jump * u * (1. - u))],
                )
            },
        };
        let fit = solve(&loss, &data, &[1.; 2], &[0.], &[(0., 1.)], 1).unwrap();
        assert_eq!(fit.state.parameters, [0.]);
        assert_eq!(fit.termination, Termination::Statistical);
        assert_eq!(fit.state.iterations, 0);
    }

    let cliff = Curve {
        x: vec![1., 0.],
        equation: |x, p: &[f64]| (x * if p[0] > 0. { p[0] - 2. } else { p[0] }, vec![x]),
    };
    assert!(matches!(
        least_squares(&cliff, &data, &[1.; 2], &[0.], &[(0., 1.)]),
        Err(LmError::NoProgress(..))
    ));

    let ridge = Curve {
        x: vec![0., 1., 2.],
        equation: |x, p: &[f64]| {
            let (a, b) = if x == 0. {
                (1., 1.)
            } else if x == 1. {
                (2e-7, -2e-7)
            } else {
                (0., 0.)
            };
            (a * p[0] + b * p[1], vec![a, b])
        },
    };
    let optimum = solve(
        &ridge,
        &[Some(0.), Some(0.3), Some(1000.)],
        &[1.; 3],
        &[0.; 2],
        &[OPEN; 2],
        30,
    )
    .unwrap();
    assert!((optimum.state.chi_square - 1e6).abs() < 1e-6);
    assert!(optimum.state.iterations < 20);
    let model = Curve {
        x: vec![-1.0, 0.0, 1.0],
        equation: |x, p: &[f64]| {
            let d = 1.0 + 1e-6 * x;
            (p[0] + p[1] * d, vec![1.0, d])
        },
    };
    let fit = least_squares(
        &model,
        &[Some(0.99), Some(-2.0), Some(1.01)],
        &[1.0; 3],
        &[0.0; 2],
        &[OPEN; 2],
    )
    .unwrap();
    assert!(
        (fit.state.parameters[1] / 1e4 - 1.0).abs() < 1e-4,
        "{fit:?}"
    );
    close(fit.state.chi_square, 6.0);
    let model = Curve {
        x: vec![-1., 0., 1.],
        equation: |x, p: &[f64]| {
            let d = -3.5 + 1e-6 * x;
            (p[0] + d * p[1], vec![1., d])
        },
    };
    let data = [Some(0.99), Some(-2.), Some(1.01)];
    let problem = Problem {
        model: &model,
        count: 3,
        points: data
            .iter()
            .enumerate()
            .map(|(index, y)| Observation {
                index,
                value: y.unwrap(),
                sigma: 1.,
            })
            .collect(),
    };
    let start = [0., 4.8e-9];
    let residual = problem.residuals(&start).unwrap();
    let linear = problem.linearize(&start, &residual).unwrap();
    let (trial, predicted) = linear
        .trial(&start, &[(0., 4.); 2], &[0, 1], 0., &residual)
        .unwrap();
    assert!(predicted > 0.);
    assert_eq!(trial[0], 4.);
    assert!((trial[1] - 4. / 3.5).abs() < 1e-8);
    let fit = solve(&model, &data, &[1.; 3], &[0., 4.8e-9], &[(0., 4.); 2], 40).unwrap();
    assert_eq!(
        fit.state.active_bounds,
        [ActiveBound::Upper, ActiveBound::Free]
    );
    let expected_width = (42. + 2e-8) / (3. * 3.5_f64.powi(2) + 2e-12);
    assert!((fit.state.parameters[1] - expected_width).abs() < 1e-10);
    assert!(fit.state.iterations < 30);
}

#[test]
fn logarithm_domain() {
    let model = Curve {
        x: vec![0.0],
        equation: |_, p: &[f64]| (p[0].ln(), vec![1.0 / p[0]]),
    };
    let fit = least_squares(&model, &[Some(-10.0)], &[1.0], &[1.0], &[OPEN]).unwrap();
    close(fit.state.parameters[0], (-10.0_f64).exp());
    close(fit.state.chi_square, 0.0);
}

#[test]
fn discontinuous_prediction_at_the_mean() {
    let model = Curve {
        x: vec![0.; 2],
        equation: |_, p: &[f64]| {
            let factor = if p[0] < 1.0 { 1.0 - 1e-12 } else { 1.0 + 1e-12 };
            (p[0] * factor, vec![factor])
        },
    };
    let standard_error = 1e-5;
    let data = [Some(1.0 - standard_error), Some(1.0 + standard_error)];
    let fit = least_squares(&model, &data, &[1.; 2], &[0.8], &[OPEN]).unwrap();
    assert!(fit.state.iterations < 500);
    assert!((fit.state.parameters[0] - 1.0).abs() <= 1e-6 * standard_error);
}

#[test]
fn uphill_jump_rejects_small_predicted_gain() {
    struct Weak;
    impl Model for Weak {
        fn predict(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
            out[0] = p[0] * 0.01;
            Ok(())
        }
        fn jacobian(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
            assert_eq!(p, [0.]);
            out[0] = 1.;
            Ok(())
        }
    }
    assert!(matches!(
        solve(&Weak, &[Some(1.)], &[1.], &[0.], &[OPEN], 1),
        Err(LmError::IterationLimit(_))
    ));
    let model = Curve {
        x: vec![0.; 2],
        equation: |_, p: &[f64]| {
            let factor = if p[0] > 1.0 { 1.001 } else { 1.0 };
            (factor * p[0] - p[1], vec![factor, -1., 0.])
        },
    };
    let data = [Some(0.875001), Some(1.125001)];
    let result = solve(
        &model,
        &data,
        &[1.; 2],
        &[1., 0., 0.],
        &[OPEN, (0., 2.), OPEN],
        40,
    );
    let Err(LmError::NoProgress(last, insensitive)) = result else {
        panic!("{result:?}")
    };
    assert_eq!(last.parameters, [1., 0., 0.]);
    assert_eq!(last.active_bounds[1], ActiveBound::Lower);
    assert_eq!(insensitive, [2]);
    assert!(last.iterations < 20);
    struct Barrier {
        crossing: f64,
        binding: bool,
    }
    impl Model for Barrier {
        fn predict(&self, p: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
            if p[0] > self.crossing {
                return Err(ModelError::Resolution(
                    nereids_physics::resolution::ResolutionError::PreOrigin {
                        low: 100.,
                        high: 101.,
                        energy: 50.,
                        fraction: p[0],
                        limit: self.crossing,
                        cutoff: 101.,
                        remedy: "Narrow the pulse",
                        boundary: "the light transit time L/c".into(),
                    },
                ));
            }
            out[0] = if p[0] == 1. { 1. } else { 5. };
            Ok(())
        }
        fn pre_origin_binding(&self, _: &[f64], _: f64) -> Result<bool, ModelError> {
            Ok(self.binding)
        }
        fn jacobian(&self, _: &[f64], out: &mut [f64]) -> Result<(), ModelError> {
            out[0] = 1.;
            Ok(())
        }
    }
    for (crossing, binding) in [(1., false), (1.1, true), (1., true)] {
        let result = least_squares(
            &Barrier { crossing, binding },
            &[Some(2.)],
            &[1.],
            &[1.],
            &[OPEN],
        );
        if binding && crossing == 1. {
            assert!(
                matches!(result, Err(LmError::PreOriginLimit(_))),
                "{result:?}"
            );
        } else {
            assert!(matches!(result, Err(LmError::NoProgress(..))), "{result:?}");
        }
    }
}

#[test]
fn exact_exponential_amplitudes() {
    let model = Curve {
        x: (0..8).map(f64::from).collect(),
        equation: |x: f64, p: &[f64]| {
            let a = (-x * 2.0_f64.ln()).exp();
            let b = (-x * 1.25_f64.ln()).exp();
            (p[0] * a + p[1] * b, vec![a, b])
        },
    };
    let data: [Option<f64>; 8] =
        std::array::from_fn(|i| Some(2.0 * 0.5_f64.powi(i as i32) + 3.0 * 0.8_f64.powi(i as i32)));
    for (bound, active) in [(OPEN, ActiveBound::Free), ((0.0, 3.0), ActiveBound::Upper)] {
        let fit = least_squares(&model, &data, &[1.0; 8], &[1.0, 1.0], &[OPEN, bound]).unwrap();
        assert_eq!(fit.state.active_bounds, [ActiveBound::Free, active]);
        for (p, truth) in fit.state.parameters.iter().zip([2.0, 3.0]) {
            assert!((p / truth - 1.0).abs() < 1e-12);
        }
        assert!(fit.state.chi_square < 1e-28);
        eprintln!("{active:?} exponential amplitudes: {:?}", fit.state);
    }
}

#[test]
fn exact_straight_line() {
    let model = Curve {
        x: vec![-1.0, 0.0, 1.0],
        equation: line,
    };
    let fit = least_squares(
        &model,
        &[Some(2.0), Some(4.0), Some(6.0)],
        &[1.0; 3],
        &[0.0; 2],
        &[OPEN; 2],
    )
    .unwrap();
    assert_eq!(fit.state.chi_square, 0.0);
    assert_eq!(fit.state.parameters, [4.0, 2.0]);
    assert!(fit.state.iterations <= 8);
    eprintln!("exact line: {:?}", fit.state);
}

#[test]
fn relative_step_uphill_bound() {
    retained_cases();
    curvature::component_steps();
    for jump in [2e-9, 1e-3] {
        let model = Curve {
            x: vec![0.; 2],
            equation: |_, p: &[f64]| (if p[0] > 1. { p[0] + jump } else { p[0] }, vec![1.]),
        };
        let fit = least_squares(&model, &[Some(1. + 1e-9); 2], &[1.; 2], &[1.], &[OPEN]);
        if jump == 2e-9 {
            let stopped = fit.unwrap();
            assert_eq!(stopped.termination, Termination::Roundoff);
            assert_eq!(stopped.state.parameters, [1.]);
        } else {
            assert!(matches!(fit, Err(LmError::NoProgress(..))));
        }
    }
}

mod bounds;
mod curvature;

fn retained_cases() {
    bounds::random_boxes();
    curvature::cycle();
    let rounded = Curve {
        x: vec![0.],
        equation: |_, p: &[f64]| ((1e16 + p[0]) - 1e16, vec![1.]),
    };
    let rate = |value| least_squares(&rounded, &[Some(value)], &[1.], &[0.], &[OPEN]);
    assert!(matches!(rate(0.002), Err(LmError::NoProgress(..))));
    let offset = Curve {
        x: vec![0., 1.],
        equation: |x, p: &[f64]| {
            if x == 0. {
                (1e11_f64.sqrt(), vec![0.])
            } else {
                (p[0], vec![1.])
            }
        },
    };
    let fit = least_squares(&offset, &[Some(0.), Some(0.002)], &[1.; 2], &[0.], &[OPEN]).unwrap();
    assert_eq!(fit.termination, Termination::Roundoff);
    assert!((fit.remaining_se.unwrap() - 0.002).abs() < 1e-15);
    assert_eq!(fit.state.parameters, [0.]);
    assert_eq!(fit.covariance, [vec![1.]]);
    assert!(matches!(rate(0.1), Err(LmError::NoProgress(..))));

    use nereids_core::solver::{remaining_step, retained_distance};
    let a = 0.0199_f64.sqrt();
    let correlated = Curve {
        x: vec![0., 1.],
        equation: |x, p: &[f64]| {
            if x == 0. {
                (10. * p[0] + 0.99 * p[1], vec![10., 0.99])
            } else {
                (a * p[1], vec![0., a])
            }
        },
    };
    let fit = least_squares(
        &correlated,
        &[Some(10.), Some(1.1 / a)],
        &[1.; 2],
        &[0., -1e-18],
        &[(0., 10.), (-1., 0.)],
    )
    .unwrap();
    close(fit.state.parameters[0], 1.);
    assert_eq!(fit.state.parameters[1], 0.);
    close(fit.state.chi_square, 1.21 / 0.0199);
    let h = [vec![100., 9.9], vec![9.9, 1.]];
    let bounds = [(0., 10.), (-1., 1e-10)];
    assert!(remaining_step(&[100., 11.], &h, &bounds).is_none());
    let (step, _) = remaining_step(&[0.01, 0.0011], &h, &bounds).unwrap();
    assert!((step[0] - (0.01 - 9.9e-10) / 100.).abs() < 1e-18);
    assert_eq!(step[1], 1e-10);
    assert!(remaining_step(&[0., 0.], &[vec![1.; 2], vec![1.; 2]], &bounds).is_none());
    let checked = |a, b, r| retained_distance(a, b, r, 0., 0.001, (1e-6, 0.), |_| None);
    assert!(checked(1e12, 1e12, 0.).is_none());
    assert!(checked(1., 1.001, 0.).is_none());
    assert!(checked(1., 1., -0.001).is_none());
    curvature::endpoint_scores();

    let steep = Curve {
        x: vec![0., 1.],
        equation: |x, p: &[f64]| {
            let t = p[0] - 1e6;
            let u = t / 1e-2;
            if x == 0. {
                (1e14 - 1e-2 + t, vec![1.])
            } else {
                (1e7 - 2.5e-8 * u * u, vec![-5e-6 * u])
            }
        },
    };
    let run = |limit| {
        solve(
            &steep,
            &[Some(1e14), Some(0.)],
            &[1.; 2],
            &[1e6],
            &[(-1e9, 1e9)],
            limit,
        )
    };
    assert!(matches!(run(0), Err(LmError::IterationLimit(_))));
    let fit = run(500).unwrap();
    assert!(fit.state.chi_square < 4.01e10);
    assert_eq!(fit.state.iterations, 11);
}
