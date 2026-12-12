use super::*;
pub(super) fn faint_fixed_beam() {
    use crate::{
        Beam, BeamShape, Calibration, CountsConfig, CountsData, EnergyScale, GaussianParams,
        Resolution,
    };
    let data = CountsData {
        bin_edges_us: vec![100., 101., 102.].into(),
        open: vec![100; 2],
        sample: vec![100; 2],
        exposure_ratio: 1.,
        ..Default::default()
    };
    let calibration = Calibration::new(
        EnergyScale::nominal(10.),
        Resolution::Gaussian(GaussianParams::new(10., 0., 0., 0.).unwrap()),
    );
    let config = CountsConfig {
        beam: Beam::FixedShape(BeamShape {
            knots_us: vec![100., 102.],
            coefficients: vec![-30.; 4],
        }),
        ..Default::default()
    };
    let fit = crate::fit_counts(&data, &calibration, &config).unwrap();
    assert!(fit.iterations <= 1);
    close(fit.half_deviance, 0., 1e-18);
    let model = crate::model::CountsModel::new(&data, &calibration, &config).unwrap();
    let mut start = model.fit_start();
    start[model.beam_start] = 0.;
    let bounds: Vec<_> = model
        .parameters
        .iter()
        .map(|p| (p.lower, p.upper))
        .collect();
    let observed = data.observed();
    let Err(PoissonError::IterationLimit(first)) =
        crate::poisson::fit_poisson(&model, &observed, &start, &bounds, &FitControl::new(1), 0)
    else {
        panic!("expected one gain step")
    };
    close(first.parameters[model.beam_start], 10., 1e-12);
    let fit = fit_poisson(&model, &observed, &start, &bounds).unwrap();
    close(fit.parameters[model.beam_start], 30. + 100_f64.ln(), 1e-8);
    close(
        fit.covariance[model.beam_start][model.beam_start].unwrap(),
        1. / 400.,
        1e-10,
    );

    let masked = CountsData {
        open: vec![100, 1000],
        sample: vec![80, 1],
        excluded: Some(vec![false, true].into()),
        exposure_ratio: 2.,
        ..data
    };
    let mut config = config;
    config.normalization[0] = crate::Parameter {
        initial: 1.,
        lower: 0.1,
        upper: 2.,
    };
    let model = crate::model::CountsModel::new(&masked, &calibration, &config).unwrap();
    let start = model.fit_start();
    assert_eq!(start[model.norm_start], 1.);
    close(start[model.beam_start], 30. + 100_f64.ln(), 1e-12);
    config.normalization[0].initial = 0.4;
    let fit = crate::fit_counts(&masked, &calibration, &config).unwrap();
    assert!(fit.iterations <= 1);
    close(fit.normalization[0], 0.4, 1e-12);
}
