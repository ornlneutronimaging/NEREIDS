use super::*;

pub(super) fn local_interpolation() {
    narrow_cusp(2);
    narrow_cusp(1);
    narrow_local_law();
    narrow_power_law();
    narrow_discontinuity();
    narrow_offset_jump();
}

fn narrow_cusp(mt: u32) {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    let h = 2f64.powi(-17);
    let flat = Tab1 {
        boundaries: vec![3],
        interp_codes: vec![2],
        points: vec![(1. - h, 1024.), (1., 1024.), (1. + h, 1024.)],
    };
    data.smooth.insert(2, flat.clone());
    let mut cusp = flat;
    cusp.points[0].1 += 2f64.powi(-42);
    cusp.points[2].1 += 2f64.powi(-42);
    data.smooth.insert(mt, cusp);
    let plan = CrossSectionPlan::new(&data).unwrap();
    let t = 3e-8;
    let u = (BOLTZMANN_EV_PER_K * t / data.awr).sqrt();
    let extra = 2f64.powi(-25) * (u + 6. * u.powi(3)) / (t * PI.sqrt());
    let constant = 512. * BOLTZMANN_EV_PER_K / data.awr;
    let result = broaden(&plan, &[1.], t).unwrap();
    let slope = result.dsigma_dt[0];
    let check = |value: f64, expected: f64| {
        assert!(
            (value - expected).abs() <= 1e-12 + 1e-8 * expected.abs(),
            "{value:e} vs {expected:e}"
        );
    };
    if mt == 1 {
        check(slope.reaction, extra);
        check(slope.other_reactions, extra);
        check(slope.elastic, constant);
    }
    check(slope.total, constant + extra);
}

fn narrow_local_law() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    for law in [2, 1] {
        data.smooth.insert(
            2,
            Tab1 {
                boundaries: vec![2, 3],
                interp_codes: vec![2, law],
                points: vec![(0.1, 1.), (10., 1.), (20., 1.)],
            },
        );
        let plan = CrossSectionPlan::new(&data).unwrap();
        let result = broaden(&plan, &[0.10001], 1e-20).unwrap();
        assert!((result.sigma[0].total - 1.).abs() < 1e-12);
        assert!((result.dsigma_dt[0].total - 1.8254772367733268e-6).abs() < 1e-16);
    }
}

fn narrow_power_law() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    data.smooth.insert(
        2,
        Tab1 {
            boundaries: vec![3],
            interp_codes: vec![5],
            points: vec![(0.5, 0.25), (1.001, 1.001_f64.powi(2)), (2., 4.)],
        },
    );
    let plan = CrossSectionPlan::new(&data).unwrap();
    let t = 0.02;
    let k = BOLTZMANN_EV_PER_K / data.awr;
    let u = (k * t).sqrt();
    assert!(
        narrow_kernel(
            &plan,
            1.,
            t,
            u,
            plan.evaluate_one(1.).unwrap(),
            &integration_knots(&plan)
        )
        .unwrap()
        .is_none()
    );
    let slope = broaden(&plan, &[1.], t).unwrap().dsigma_dt[0].total;
    let exact = k * (7.5 + 22.5 * k * t + 45. / 8. * (k * t).powi(2));
    assert!((slope - exact).abs() < 1e-12, "{slope:e} vs {exact:e}");
}

fn narrow_discontinuity() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    for law in [1, 2] {
        let mut points = vec![(0.5, 0.), (1., 1.), (2., 1.)];
        if law == 2 {
            points.insert(1, (1., 0.));
        }
        data.smooth.insert(
            2,
            Tab1 {
                boundaries: vec![points.len()],
                interp_codes: vec![law],
                points,
            },
        );
        let plan = CrossSectionPlan::new(&data).unwrap();
        let t = 0.02;
        let u = (BOLTZMANN_EV_PER_K * t / data.awr).sqrt();
        let expected = (u / (2. * PI.sqrt()) + u * u / 4.) / t;
        let slope = broaden(&plan, &[1.], t).unwrap().dsigma_dt[0].total;
        assert!(
            (slope - expected).abs() < 1e-12,
            "{slope:e} vs {expected:e}"
        );
        let Some(LocalBackground::Piecewise(change)) = plan.linear_increments(0.9999, 0.99, 1.01)
        else {
            panic!("missing jump")
        };
        assert_eq!(change(0.001).total, 1.);
        assert_eq!(change(-0.001).total, 0.);
    }
}

fn narrow_offset_jump() {
    let mut data = u238_single_resonance();
    data.ranges.clear();
    let u = 2f64.powi(-16);
    let t = u * u * data.awr / BOLTZMANN_EV_PER_K;
    assert!(u <= 1. / NARROW_WIDTH_DIVISOR as f64);
    assert!((1e-5..1.).contains(&(32. * f64::EPSILON / (u * u))));
    for a in [-0.5, 0.5] {
        let knot = (1. + a * u).powi(2);
        // Gaussian moments above x = (√E_knot − 1)/u.
        let tail = 0.5 * libm::erfc(a);
        let edge = 0.5 * (-a * a).exp() / PI.sqrt();
        let rising =
            (edge * (a + u * (2. * a * a + 1.) + u * u * a * (a * a + 1.)) + u * u * tail / 2.) / t;
        for (left, right, expected) in [(0., 1., rising), (1., 0., u * u / (2. * t) - rising)] {
            data.smooth.insert(
                2,
                Tab1 {
                    boundaries: vec![4],
                    interp_codes: vec![2],
                    points: vec![(0.5, left), (knot, left), (knot, right), (2., right)],
                },
            );
            let plan = CrossSectionPlan::new(&data).unwrap();
            assert!(
                narrow_kernel(
                    &plan,
                    1.,
                    t,
                    u,
                    plan.evaluate_one(1.).unwrap(),
                    &integration_knots(&plan)
                )
                .unwrap()
                .is_none()
            );
            assert!(matches!(
                plan.linear_increments(1., (1. - 12. * u).powi(2), (1. + 12. * u).powi(2)),
                Some(LocalBackground::Piecewise(_))
            ));
            let slope = broaden(&plan, &[1.], t).unwrap().dsigma_dt[0].total;
            assert!(
                (slope - expected).abs() <= 1e-12 + 1e-8 * expected.abs(),
                "{slope:e} vs {expected:e}"
            );
        }
    }
}
