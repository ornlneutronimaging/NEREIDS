use super::*;

fn nonnegative_density(mut layout: Layout) -> Layout {
    let Free { lower, .. } = &mut layout.densities[0] else {
        panic!()
    };
    *lower = 0.;
    layout
}

pub(in super::super) fn unidentified_exponent_keeps_initial_value() {
    let m = flat(1.);
    let mut cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    cfg.layout.background[4] = Free {
        start: 3.,
        lower: 0.,
        upper: 8.,
    };
    let y = [(-0.1_f64).exp(); 3];
    let data = spectrum(&[400., 410., 420.], &y, &[0.1; 3]);
    let fit = fit_transmission(&data, &cfg).unwrap();
    let exponent = fit
        .parameters
        .iter()
        .find(|p| p.role == Role::Background(4))
        .unwrap();
    assert_eq!(fit.undetermined, [Role::Background(4)]);
    assert_eq!(exponent.value, 3.);
    assert_eq!(exponent.standard_error, None);
    assert_eq!(fit.iterations, 0);
    assert_eq!(fit.degrees_of_freedom, 1);
    assert_eq!(fit.covariance.len(), 1);
    let one = fit_transmission(&spectrum(&[400.], &y[..1], &[0.1]), &cfg).unwrap();
    assert_eq!(one.undetermined, [Role::Background(4)]);
    assert_eq!(one.degrees_of_freedom, 0);
    let m = resonance();
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: nonnegative_density(thermometry()),
    };
    let times = [10.35, 10.07, 10., 9.95, 9.7].map(|e| EnergyScale::nominal(25.).tof_us(e));
    let cube = TransmissionCube {
        rows: 1,
        columns: 1,
        times_us: &times,
        bin_edges_us: None,
        incident_flux: None,
        transmission: &[1.01; 5],
        sigma: &[0.01; 5],
        excluded: None,
    };
    let pixel = map_transmission(
        &cube,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap()
    .pixels
    .pop()
    .unwrap()
    .unwrap();
    assert_eq!(pixel.parameters[0].value, 0.);
    assert_eq!(pixel.parameters[0].bound, ActiveBound::Lower);
    assert!(pixel.undetermined.is_empty());
    assert!(matches!(
        pixel.parameters[1].bound,
        ActiveBound::Upper | ActiveBound::Lower
    ));
    assert_eq!(pixel.parameters[1].standard_error, None);
}

pub(in super::super) fn zero_trace_and_pinned_grid_shift() {
    let matrix = resonance();
    let mut trace = resonance();
    trace.ranges[0].l_groups[0].resonances[0].energy = 9.7;
    let resolution = Resolution::Gaussian(
        nereids_physics::resolution::GaussianParams::new(25., 2., 0., 0.).unwrap(),
    );
    let window = TraceWindow {
        matrix: &[(&matrix, 0.0001)],
        energies: &[9.4, 9.7, 9.9, 10., 10.3],
        temperature_k: 0.,
        resolution: Some(&resolution),
        i0: 1e6,
        snr_threshold: 1.,
    };
    let r = trace_detectability(&TraceConfig {
        window: &window,
        trace: &trace,
        trace_ppm: 0.,
    })
    .unwrap();
    assert!(r.delta_t_spectrum.iter().all(|&v| v == 0.));
    let m = flat(1.);
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: nonnegative_density(layout()),
    };
    let fit = fit_transmission(&spectrum(&[400., 410.], &[1.2; 2], &[0.1; 2]), &cfg).unwrap();
    assert_eq!(fit.max_grid_shift, None);
    assert_eq!(fit.refinement_level, 1);
    let scale = EnergyScale::nominal(25.);
    let foil = material(vec![
        (0.01, 2.),
        (scale.energy_ev(400.005), 2.),
        (scale.energy_ev(400.), 202.),
        (scale.energy_ev(399.995), 2.),
        (2000., 2.),
    ]);
    let groups = [vec![(&foil, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    cfg.layout.densities[0] = Fixed(0.01);
    let prediction =
        predict_sampled_transmission(&[400.], Some(&[399.5, 400.5]), None, &cfg).unwrap();
    // Integrate the two linear ramps in time. Energy curvature changes each ramp by less than 4e-5.
    let expected = (-0.02_f64).exp() * (0.99 + 0.005 * (1. - (-2_f64).exp()));
    assert!((prediction[0] - expected).abs() < 1e-6);

    let m = flat(1.);
    let groups = [vec![(&m, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    cfg.layout.normalization.coefficients[1] = Fixed(0.1);
    let edges = [100., 500., 600., 700., 800.];
    let times = [300., 550., 650., 750.];
    let mut values = [0.; 4];
    for (i, cell) in edges.windows(2).enumerate() {
        let mean = (0..4096)
            .map(|j| {
                let t = cell[0] + (j as f64 + 0.5) * (cell[1] - cell[0]) / 4096.;
                1. + 0.1 * (geometry::reference_energy(25., t) / 10.).ln()
            })
            .sum::<f64>()
            / 4096.;
        values[i] = mean * (-0.1f64).exp() + [0., 1e-5, -1e-5, 0.][i];
    }
    let mut data = spectrum(&times, &values, &[1.; 4]);
    data.bin_edges_us = Some(&edges);
    let unweighted = FitControl {
        relative_weights: true,
        ..FitControl::new(500)
    };
    let fit = fit_transmission_with_control(&data, &cfg, &unweighted).unwrap();
    assert!(fit.refinement_level > 0);
    assert!((fit.parameters[0].value - 0.1).abs() < 1e-5);
}
