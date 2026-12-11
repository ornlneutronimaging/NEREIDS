use super::*;

#[test]
fn reference_geometry_termination() {
    let mut iron = resonance();
    iron.awr = 55.;
    iron.smooth.clear();
    let range = &mut iron.ranges[0];
    range.energy_low = 1e-5;
    range.energy_high = 1e6;
    range.scattering_radius = 1e-5;
    let group = &mut range.l_groups[0];
    group.awr = iron.awr;
    let level = &mut group.resonances[0];
    level.energy = 50.;
    level.gn = 0.15;
    level.gg = 0.8;

    let times: [f64; 41] = std::array::from_fn(|i| 97. + 0.25 * i as f64);
    let exact = times.map(|t| {
        let e = 0.5 * 1.67492749804e-27 * (1e7 / t).powi(2) / 1.602176634e-19;
        let k2 = 2. * 939565420.52 * (55.0_f64 / 56.).powi(2) * e / 197326980.4_f64.powi(2);
        let neutron = 0.15 * (e / 50.).sqrt();
        let width = neutron + 0.8;
        let cross_section = std::f64::consts::PI / (100. * k2) * neutron * width
            / ((e - 50.).powi(2) + (width / 2.).powi(2));
        (-0.00015 * cross_section).exp()
    });
    let mut l = layout();
    l.densities = vec![Fixed(0.00015)];
    l.time_zero_us = Free {
        start: 0.01,
        lower: -0.2,
        upper: 0.2,
    };
    l.path_m = Free {
        start: 10.001,
        lower: 9.9,
        upper: 10.1,
    };
    let mut cfg = TransmissionConfig {
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&iron, 1.)]],
        layout: l,
    };
    let rounded = exact.map(|x| (x * 1e8).round() / 1e8);
    let free_path = cfg.layout.path_m;
    for (path, y) in [
        (free_path, exact),
        (free_path, rounded),
        (Fixed(10.), exact),
        (Fixed(10.), rounded),
    ] {
        cfg.layout.path_m = path;
        let fit = fit_transmission(&spectrum(&times, &y, &[0.001; 41]), &cfg).unwrap();
        let value = |role| {
            fit.parameters
                .iter()
                .find(|p| p.role == role)
                .unwrap()
                .value
        };
        let time = value(Role::TimeZero);
        let path = value(Role::FlightPath);
        eprintln!(
            "geometry {time} us, {path} m, chi-square {}, {} iterations, {:?}",
            fit.chi_square, fit.iterations, fit.termination
        );
        assert!(fit.chi_square < 2e-9);
        assert!(time.abs() < 0.002);
        assert!((path - 10.).abs() < 0.0002);
        assert_eq!(fit.termination, Termination::StepSize);
    }
}
