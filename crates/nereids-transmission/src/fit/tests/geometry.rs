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
    edge_temperature(iron.clone());

    let times: [f64; 41] = std::array::from_fn(|i| 97. + 0.25 * i as f64);
    let exact = times.map(|t| {
        let e = reference_energy(10., t);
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
        extend_flux_nearest: false,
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
        if matches!(cfg.layout.path_m, Fixed(_)) {
            assert!(time.abs() < 3e-8);
            let original = cfg.layout.time_zero_us;
            cfg.layout.time_zero_us = Free {
                start: 2.01,
                lower: 1.8,
                upper: 2.2,
            };
            let shifted = times.map(|t| t + 2.);
            let translated = fit_transmission(&spectrum(&shifted, &y, &[0.001; 41]), &cfg).unwrap();
            cfg.layout.time_zero_us = original;
            let t = translated
                .parameters
                .iter()
                .find(|p| p.role == Role::TimeZero)
                .unwrap();
            assert!((t.value - 2. - time).abs() < 1e-12);
            assert!((translated.chi_square - fit.chi_square).abs() < 1e-15);
            assert_eq!(translated.termination, Termination::StepSize);
        } else {
            assert_eq!(fit.termination, Termination::StepSize);
        }
    }
    cfg.layout.path_m = Fixed(10.);
    for (start, y, expected) in [
        (0.01, exact, 2.0684794e-8),
        (0.01, rounded, 1.8960508e-8),
        (0.0088, rounded, 1.8960508e-8),
        (0.0088, exact, 2.0684794e-8),
    ] {
        cfg.layout.time_zero_us = Free {
            start,
            lower: -0.2,
            upper: 0.2,
        };
        let fit = fit_transmission(&spectrum(&times, &y, &[0.001; 41]), &cfg).unwrap();
        let time = fit
            .parameters
            .iter()
            .find(|p| p.role == Role::TimeZero)
            .unwrap()
            .value;
        assert!((time - expected).abs() < 2e-12, "{time}");
        assert!(fit.chi_square < 2e-9);
        assert!(matches!(
            fit.termination,
            Termination::StepSize | Termination::Statistical
        ));
    }
}

pub(super) fn refinement_budget() {
    let m = material(vec![(0.01, 0.01), (500., 500.)]);
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    let edges = [200., 250., 320., 450.];
    let times = [225., 285., 385.];
    let fine = Prepared::at_level(&times, &cfg, 2, Some(&edges), None, None, None).unwrap();
    let y = fine.evaluate(&[0.05], false).unwrap();
    let mut data = spectrum(&times, &y, &[1e-12; 3]);
    data.bin_edges_us = Some(&edges);
    let seen = std::cell::Cell::new(None);
    let budget = std::cell::Cell::new(None);
    let control = FitControl {
        relative_weights: false,
        threads: None,
        max_iterations: 60,
        progress: &|i, _, _| {
            if seen.replace(Some(i)) == Some(i) {
                budget.set(Some(i));
                return true;
            }
            false
        },
    };
    assert!(matches!(
        fit_transmission_with_control(&data, &cfg, &control),
        Err(TransmissionError::IterationLimit(_))
    ));
    let budget = budget.get().unwrap();
    assert!(budget > 0);
    assert!(
        matches!(fit_transmission_with_control(&data,&cfg,&FitControl::new(budget)),
        Err(TransmissionError::IterationLimit(state)) if state.iterations == budget)
    );
}

pub(super) fn reference_energy(path: f64, time: f64) -> f64 {
    let beta = path * 1e6 / 299_792_458. / time;
    939_565_420.520_388_7 * (-0.5 * (-beta * beta).ln_1p()).exp_m1()
}

fn edge_temperature(mut iron: ResonanceData) {
    use nereids_physics::{
        doppler::EvaluationEnd,
        resolution::{GaussianParams, Moderator, ikeda_carpenter::SynthesisGrid},
        xs::CrossSectionPlan,
    };
    iron.ranges[0].energy_high = 52.;
    let plan = CrossSectionPlan::new(&iron).unwrap();
    let end = EvaluationEnd::common([&plan].into_iter(), 300.).unwrap();
    let first = Resolution::Gaussian(GaussianParams::new(10., 1., 0., 0.).unwrap())
        .sample_window(&[102., 106.], 0.5, end)
        .unwrap()
        .bounds
        .0;
    let edges: [f64; 5] = std::array::from_fn(|i| first + 0.5 * i as f64);
    let times: [f64; 4] = std::array::from_fn(|i| edges[i].midpoint(edges[i + 1]));
    let shape = [0., 50., 1., 0.002, 0., 0.];
    let grid = SynthesisGrid {
        e_min_ev: 5.,
        e_max_ev: 300.,
        n_energies: 3,
        n_tau: 32,
    };
    let moderator = Moderator::new(grid, shape).resolution(&shape, 10.).unwrap();
    let gaussian = Resolution::Gaussian(GaussianParams::new(10., 0.08, 0., 0.).unwrap());
    let groups = [vec![(&iron, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    cfg.layout.path_m = Fixed(10.);
    cfg.layout.densities[0] = Fixed(0.00015);
    cfg.pre_origin_limit = 0.15;
    for resolution in [gaussian, moderator] {
        cfg.layout.instrument = Instrument::Fixed(resolution);
        cfg.layout.temperature_k = Fixed(290.);
        let y = predict_transmission_at_level(&times, Some(&edges), None, &cfg, 1).unwrap();
        let mut data = spectrum(&times, &y, &[0.001; 4]);
        data.bin_edges_us = Some(&edges);
        cfg.layout.temperature_k = Free {
            start: 300.,
            lower: 100.,
            upper: 600.,
        };
        let fit = fit_transmission(&data, &cfg).unwrap();
        let temperature = &fit.parameters[1];
        assert!((temperature.value - 290.).abs() < 0.1 * temperature.standard_error.unwrap());
        assert!(
            fit.max_pre_origin_fraction > 0. && fit.max_pre_origin_fraction <= cfg.pre_origin_limit
        );
    }
}

pub(super) fn zero_point_width() {
    let scale = EnergyScale::nominal(25.);
    let width = 0.4;
    let line = |e: f64, blur: f64| {
        let combined = f64::hypot(0.06, blur);
        1. - 0.6 * 0.06 / combined * (-((e - 10.) / combined).powi(2)).exp()
    };
    let m = material(
        (0..=2000)
            .map(|i| {
                let e = 9. + f64::from(i) * 0.001;
                (e, -line(e, 0.).ln())
            })
            .collect(),
    );
    let groups = [vec![(&m, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    cfg.layout.densities[0] = Fixed(1.);
    cfg.layout.instrument = Instrument::Gaussian([
        Free {
            start: 0.,
            lower: 0.,
            upper: 3.,
        },
        Fixed(0.),
        Fixed(0.),
    ]);
    let (t, y): (Vec<_>, Vec<_>) = (0..400)
        .map(|i| {
            let e = 9.6 + 0.002 * f64::from(i);
            (scale.tof_us(e), line(e, scale.energy_slope(e) * width))
        })
        .unzip();
    let fit =
        fit_transmission_with_control(&spectrum(&t, &y, &[0.001; 400]), &cfg, &FitControl::new(20))
            .unwrap();
    let timing = fit
        .parameters
        .iter()
        .find(|p| p.role == Role::Resolution(0))
        .unwrap();
    let information = t
        .iter()
        .zip(y)
        .map(|(&time, value)| {
            let e = scale.energy_ev(time);
            let slope = scale.energy_slope(e);
            let variance = 0.06_f64.powi(2) + (slope * width).powi(2);
            let gradient =
                (1. - value) * (1. - 2. * (e - 10.).powi(2) / variance) * slope.powi(2) * width
                    / variance;
            (gradient / 0.001).powi(2)
        })
        .sum::<f64>();
    assert!((timing.value - width).abs() < 1. / information.sqrt());
    assert!((timing.standard_error.unwrap() * information.sqrt() - 1.).abs() < 0.01);
}
