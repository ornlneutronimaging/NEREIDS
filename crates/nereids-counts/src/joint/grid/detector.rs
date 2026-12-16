use super::*;

pub(super) fn check(mut d: CountsData, mut cfg: CountsConfig, cal: &Calibration) {
    use crate::poisson::bin_deviance;
    use Role::*;
    cfg.uniform_flux = true;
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
