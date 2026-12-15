use super::*;

pub(super) fn background() {
    let mut d = data(2);
    d.open = vec![0, 1];
    d.sample = vec![0, 1];
    d.exposure_ratio = 0.6;
    d.background = [None, Some(vec![1., 6.].into())];
    let mut c = CountsConfig::new(Parameter::fixed(0.));
    c.uniform_flux = true;
    c.background_scales[1] = Parameter {
        initial: 1e-16,
        lower: 0.,
        upper: 1.,
    };
    let fit = fit_counts(&d, &calibration(), &c).unwrap();
    let x = 2. / 63.;
    let variance = 1. / (1. / x + 36. / (6. / 7. + 0.36 * 10. / 9.));
    close(fit.fitted_background[1].unwrap(), x, 1e-8);
    close(
        fit.covariance.last().unwrap().last().unwrap().unwrap(),
        variance,
        1e-8,
    );
}
