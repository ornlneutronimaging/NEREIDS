use super::*;

pub(super) fn check(mut d: CountsData, mut cfg: CountsConfig, cal: &Calibration) {
    use crate::poisson::bin_deviance;
    use Role::*;
    cfg.uniform_flux = true;
    let mut opaque = d.clone();
    opaque.sample.fill(0);
    let zero = Parameter {
        initial: 0.,
        lower: 0.,
        upper: 1.,
    };
    let mut floor = cfg.clone();
    floor.background[0] = zero;
    let mut roles = [Fixed; 10];
    roles[0] = Pixel;
    roles[5] = Shared;
    let m = CountsModel::new(&opaque, cal, &floor).unwrap();
    let f = Empty::Sample.profile(&m, &m.fit_start()).unwrap();
    assert!((f.score[5] + 400.).abs() < 1e-10);
    let s = refine(
        &[Some(opaque.clone())],
        &floor,
        cal,
        &roles,
        &FitControl::new(100),
    )
    .unwrap()
    .solution;
    assert_eq!(s.step.lambda, 0.);
    assert_eq!(s.step.active, [Some(crate::ActiveBound::Lower)]);
    assert!(s.step.shared_variance(0).is_none());
    use nereids_core::records::{JointErrorCheck, JointReport};
    let unavailable = JointErrorCheck::Unavailable(JointReport::ZERO_MEAN.into());
    let (report, errors) = report::sensitivity::fit_errors(
        &[Some(opaque.clone())],
        &floor,
        cal,
        &roles,
        &FitControl::new(100),
        &[crate::joint::influence::Target {
            term: 0,
            weights: vec![(0, 1.)],
        }],
    )
    .unwrap();
    assert_eq!(errors.summaries[0].reason, Some(JointReport::ZERO_MEAN));
    assert_eq!(errors.shared[0].reason, Some(JointReport::ZERO_MEAN));
    assert_eq!(report.shared, [0.]);
    assert_eq!(report.shared_error_checks[&report.names[5]], unavailable);
    assert!(report.shared_error(0).is_none());
    assert!(report.active_zero_means.contains(&0));
    opaque.background[1] = Some([3., 7.].into());
    let mut detector = cfg.clone();
    detector.background_scales[1] = zero;
    let m = CountsModel::new(&opaque, cal, &detector).unwrap();
    let f = Empty::Sample.profile(&m, &m.fit_start()).unwrap();
    assert_eq!(f.score[10], -10.);
    let mut roles = [Fixed; 11];
    roles[0] = Pixel;
    roles[10] = Pixel;
    let (report, errors) = report::sensitivity::fit_errors(
        &[Some(opaque.clone())],
        &detector,
        cal,
        &roles,
        &FitControl::new(100),
        &[],
    )
    .unwrap();
    assert_eq!(errors.local[0][1].reason, Some(JointReport::ZERO_MEAN));
    assert_eq!(
        report.pixels[0].error_checks[&report.names[10]],
        unavailable
    );
    assert_eq!(report.spatial_estimate(1, &[(0, 1.)]), Some((0., None)));
    let s = refine(
        &[Some(opaque)],
        &detector,
        cal,
        &roles,
        &FitControl::new(100),
    )
    .unwrap()
    .solution;
    assert_eq!(s.step.local[0].active[1], Some(crate::ActiveBound::Lower));
    assert_eq!(s.step.lambda, 0.);
    d.background[1] = Some([0., 10.].into());
    d.sample = vec![80, 100];
    cfg.background_scales[1] = Parameter {
        initial: 1.,
        lower: 0.,
        upper: 10.,
    };
    let mut roles = vec![Fixed; 11];
    roles[0] = Pixel;
    for role in [Pixel, Shared] {
        roles[10] = role;
        let r = refine(
            &[Some(d.clone()), Some(d.clone())],
            &cfg,
            cal,
            &roles,
            &FitControl::new(100),
        )
        .unwrap();
        assert!(r.solution.deviance < 1e-12);
        for x in r.solution.x {
            assert!((x[0] + 0.4_f64.ln() / 2.).abs() < 1e-8);
            assert!((x[10] - 2.).abs() < 1e-7);
        }
    }
    d.open.fill(0);
    d.background[1] = Some([100., 0.].into());
    let model = CountsModel::new(&d, cal, &cfg).unwrap();
    let fit = Empty::Open.profile(&model, &model.fit_start()).unwrap();
    assert_eq!(fit.loss, bin_deviance(80., 100.));
    assert!((fit.score[10] + 20.).abs() < 1e-12);
    d.background[1] = Some([10., 10.].into());
    d.open[1] = 100;
    d.sample[1] = 0;
    let model = CountsModel::new(&d, cal, &cfg).unwrap();
    let terms = Terms::counts(&model, &model.fit_start()).unwrap();
    let r = 2. * (-0.2_f64).exp();
    let b0 = 80. / (1. + r) - 10. / r;
    let b1 = 100. / (1. + r);
    let loss = bin_deviance(80., b0 * r + 10.) + b0 + bin_deviance(100., b1) + b1 * r + 10.;
    assert!((terms.loss - loss).abs() < 1e-10);
    assert!((terms.score[10] - 10. * (1. / r - 1.)).abs() < 1e-9);
}
