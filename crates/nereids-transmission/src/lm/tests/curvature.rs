use super::*;

pub(super) fn endpoint_scores() {
    bracketed_width();
    use nereids_core::solver::retained_distance;
    let estimate = |a, b| retained_distance(1., 1., 0., 0., 0.001, (a, b), |_| None);
    assert!(estimate(0., 0.).is_none());
    assert!(estimate(1e-6, 1e-6).is_none());
    assert!(estimate(1e-6, 1.1e-6).is_none());
    assert!(estimate(1e-6, 0.9999e-6).is_none());
    close(estimate(1e-6, 0.75e-6).unwrap(), 0.002);
    close(estimate(1e-6, -0.55e-6).unwrap(), 0.001);
    let ordinary = retained_distance(1., 1. - 6.4e-5, 3.2e-5, 0., 0.008, (6.4e-5, -1e-20), |_| {
        panic!("the full trial improves the fit")
    });
    close(ordinary.unwrap(), 0.008);
    assert!(
        retained_distance(1., 1.2, -0.1, 0., 0.008, (6.4e-5, -1.), |_| {
            panic!("initial slope exceeds the overshoot limit")
        })
        .is_none()
    );
    assert!(
        retained_distance(1., 1.2, -0.1, 0., 0.001, (1e-6, -0.01), |_| {
            panic!("loss exceeds the endpoint tangent")
        })
        .is_none()
    );

    let r = 1e11_f64.sqrt();
    let run = |first: &dyn Fn(f64) -> (f64, f64), scale: f64| {
        let model = Curve {
            x: vec![0., 1.],
            equation: |i, p: &[f64]| {
                let (value, slope) = if i == 0. {
                    first(p[0])
                } else {
                    (scale * (p[0] - 0.001 / scale), scale)
                };
                (value, vec![slope])
            },
        };
        least_squares(&model, &[Some(0.); 2], &[1.; 2], &[0.], &[(-5000., 5000.)])
    };
    for curvature in [1e-4, -1.] {
        let k = (100. - curvature) / (r * r);
        let fit = run(&|x| (r * (1. - 0.5 * k * x * x), -r * k * x), 10.);
        assert!(matches!(fit, Err(LmError::NoProgress(..))), "{fit:?}");
    }
    let k = (1e4 - 1e-4) / (r * r);
    let weak = run(
        &|x| {
            let s = (1. - k * x * x).max(1e-30).sqrt();
            (r * s, -r * k * x / s)
        },
        100.,
    );
    assert!(matches!(weak, Err(LmError::NoProgress(..))), "{weak:?}");
    let plateau = run(&|x| (r - 1e-3 * x * x * x, -3e-3 * x * x), 10.).unwrap();
    assert_eq!(plateau.termination, Termination::Roundoff);
    close(
        plateau.remaining_se.unwrap(),
        0.001 / (1. - 3e-3 * r * 1e-4 / 100.).sqrt(),
    );
}

pub(super) fn cycle() {
    let cycle = Curve {
        x: vec![0., 1.],
        equation: |i, p: &[f64]| {
            let x = p[0];
            let k = 1e-3_f64.sqrt();
            if i == 0. {
                (
                    1e14 + x * (1. - x) * (k * (1. - x)),
                    vec![k * (1. - x) * (1. - 3. * x)],
                )
            } else {
                let a = -1e-11;
                let b = 3e-7 - 2. * a - 5e-17;
                let c = -2e-7 + a + 5e-17;
                (
                    1e8 + x * (a + x * (b + x * c)),
                    vec![a + x * (2. * b + x * 3. * c)],
                )
            }
        },
    };
    let fit = least_squares(
        &cycle,
        &[Some(1e14), Some(0.)],
        &[1.; 2],
        &[0.],
        &[(0., 10.)],
    )
    .unwrap();
    assert_eq!(fit.state.iterations, 0);
}

fn bracketed_width() {
    let confounded = Curve {
        x: vec![0., 1., 2.],
        equation: |i, p: &[f64]| match i {
            0. => (1e11_f64.sqrt(), vec![0., 0.]),
            1. => (64. * (p[0] + p[1] * p[1] - 1.), vec![64., 128. * p[1]]),
            _ => (1e-3 * p[1], vec![0., 1e-3]),
        },
    };
    let fit = least_squares(
        &confounded,
        &[Some(0.); 3],
        &[1.; 3],
        &[0., 1.],
        &[OPEN, (0., 2.)],
    )
    .unwrap();
    assert_eq!(fit.termination, Termination::Roundoff);
    assert_eq!(fit.state.parameters, [0., 1.]);
    close(fit.remaining_se.unwrap(), 0.001);
    // The end slope covers the jump at the full step, but the short trial still loses.
    let jump = Curve {
        x: vec![0.],
        equation: |_, p: &[f64]| {
            if p[0] > 0. {
                (0.003 + 10. * p[0], vec![10.])
            } else {
                (p[0] - 0.001, vec![1.])
            }
        },
    };
    let fit = least_squares(&jump, &[Some(0.)], &[1.], &[0.], &[OPEN]);
    assert!(matches!(fit, Err(LmError::NoProgress(..))), "{fit:?}");
}

pub(super) fn component_steps() {
    let overlap = |offset: f64, height: f64| Curve {
        x: vec![0., 1., 2.],
        equation: move |i, p: &[f64]| match i {
            0. => (p[0], vec![1.]),
            1. => (offset, vec![0.]),
            _ => {
                let d = p[0].powi(2) + 1e-32;
                (
                    height * p[0].powi(2) / d,
                    vec![2e-32 * height * p[0] / d.powi(2)],
                )
            }
        },
    };
    for (offset, height, reason) in [
        (1e7, 3e-4, Termination::StepSize),
        (0., 3e-5, Termination::Statistical),
    ] {
        let y = [Some(1e-8), Some(offset + 1.), Some(0.)];
        let model = overlap(offset, height);
        let fit = least_squares(&model, &y, &[1.; 3], &[0.], &[OPEN]).unwrap();
        assert_eq!(fit.termination, reason);
        assert_eq!(fit.state.parameters, [0.]);
    }
    let linear = Linearization {
        columns: vec![vec![1.]],
        scales: vec![1.],
        gradient: vec![0.],
    };
    let check =
        |delta: f64| linear.convergence_bounds(&[0], &[0.], &[delta], -delta * delta, &[0.], 0.);
    assert_eq!(check(f64::EPSILON), (None, true));
    assert_eq!(check(1.), (None, false));
    let model = Curve {
        x: vec![0., 1.],
        equation: |x: f64, p: &[f64]| {
            if x == 0. {
                ((p[0] - 5000.) * 3e5, vec![3e5, 0.])
            } else {
                let y = 10. * (-p[1] / 2.5).exp();
                (y, vec![0., -y / 2.5])
            }
        },
    };
    let y = [Some(0.), Some(10. * (-0.4_f64).exp())];
    let fit = least_squares(&model, &y, &[1.; 2], &[5000., 4.], &[OPEN; 2]).unwrap();
    close(fit.state.parameters[1], 1.);
    assert!(fit.state.chi_square < 1e-12);
    let flat = Curve {
        x: vec![0.],
        equation: |_, _: &[f64]| (1., vec![1.]),
    };
    let fit = least_squares(&flat, &[Some(1. + 1e-9)], &[1e-9], &[1.], &[OPEN]);
    assert!(matches!(fit, Err(LmError::NoProgress(..))));
}
