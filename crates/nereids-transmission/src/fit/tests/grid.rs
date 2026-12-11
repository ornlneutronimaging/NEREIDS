use super::*;

fn isotope(z: u32, a: u32, awr: f64, centre: f64) -> ResonanceData {
    let mut m = resonance();
    m.isotope = Isotope::new(z, a).unwrap();
    m.za = z * 1000 + a;
    m.awr = awr;
    m.smooth.clear();
    let range = &mut m.ranges[0];
    range.scattering_radius = 1e-5;
    range.l_groups[0].awr = awr;
    let line = &mut range.l_groups[0].resonances[0];
    line.energy = centre;
    line.gn = 0.15;
    line.gg = 0.8;
    m
}

fn joint(dt: f64, sigma: f64) -> Result<TransmissionFit, TransmissionError> {
    let fe = isotope(26, 56, 55., 48.);
    let fluorine = isotope(9, 19, 19., 58.);
    let mut l = thermometry();
    l.densities = [0.00022, 0.00040].map(Parameter::density).to_vec();
    l.time_zero_us = Fixed(2.);
    l.instrument = Instrument::Gaussian([Fixed(1.), Fixed(0.01), Fixed(0.)]);
    let cfg = TransmissionConfig {
        groups: &[vec![(&fe, 1.)], vec![(&fluorine, 1.)]],
        layout: l,
    };
    let (t, y): (Vec<_>, Vec<_>) = include_str!("../../../tests/data/grid_points.csv")
        .lines()
        .map(|line| {
            line.split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        })
        .filter(|row| row[0] == dt)
        .map(|row| (row[1], row[2]))
        .unzip();
    fit_transmission(&spectrum(&t, &y, &vec![sigma; t.len()]), &cfg)
}

#[test]
#[ignore = "slow: free-gas quadrature across three detector widths"]
fn joint_grid_recovery() {
    for dt in [0.125, 0.25, 2.] {
        let fit = joint(dt, 0.001).unwrap();
        for (p, n) in fit.parameters.iter().zip([0.00025, 0.00045]) {
            assert!((p.value / n - 1.).abs() < 1e-5);
        }
        assert!((fit.parameters[2].value - 296.).abs() < 0.05);
        assert!(fit.max_grid_shift < 0.1 && fit.refinement_level <= 5);
    }
}

#[test]
#[ignore = "slow: successive refinements of the joint thermometry fit"]
fn grid_limit_returns_shift() {
    let fit = joint(2., 1e-8).unwrap();
    assert!(fit.refinement_level > 0 && fit.max_grid_shift <= 0.1);
    assert!(matches!(joint(2., 1e-12),
        Err(TransmissionError::GridNotConverged { max_grid_shift }) if max_grid_shift > 0.1
    ));
}
