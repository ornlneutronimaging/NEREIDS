use super::*;

pub(super) fn point_response() {
    let mut l = layout();
    let free = Free {
        start: 0.05,
        lower: 0.,
        upper: 1.,
    };
    l.normalization.coefficients[1] = free;
    l.background[1] = free;
    l.instrument = Instrument::Gaussian([Fixed(12.), Fixed(0.), Fixed(0.)]);
    let m = material(vec![(1., 1.), (20., 20.)]);
    let model = TransmissionModel::new(&times(&[10.]), &[vec![(&m, 1.)]], l).unwrap();
    let p = [0.1, 0.05, 0.05];
    let mut actual = model.predict(&p).unwrap();
    actual.extend(model.jacobian(&p).unwrap());
    let mut expected = [0.; 4];
    // At 10 eV the nonrelativistic velocity approximation costs less than 0.02 ppm.
    let flight = 25e6 / (2. * 10. * 1.602176634e-19_f64 / 1.6749275e-27).sqrt();
    let width = 12. * 20. / flight;
    for i in 0..8192 {
        let z = (i as f64 + 0.5) / 512. - 8.;
        let e = 10. + width * z;
        let w = (-z * z).exp() / (512. * std::f64::consts::PI.sqrt());
        let t = (-0.1 * e).exp();
        let log = (e / 8.).ln();
        let direct = (1. + 0.05 * log) * t;
        expected[0] += w * (direct + 0.05 / e.sqrt());
        expected[1] -= w * e * direct;
        expected[2] += w * log * t;
        expected[3] += w / e.sqrt();
    }
    for (x, y) in actual.iter().zip(expected) {
        assert!((x - y).abs() < 1e-6, "{x} vs {y}");
    }
}
