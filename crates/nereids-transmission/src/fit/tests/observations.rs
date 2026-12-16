mod shape;
use super::*;

pub(super) fn excluded_times_and_bin_edges() {
    let m = flat(1.);
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    let mut data = spectrum(&[0., 400., 410., 420.], &[0., 0.8, 0., 0.8], &[0.01; 4]);
    for edges in [None, Some(&[-1., 200., 405., 415., 425.][..])] {
        data.bin_edges_us = edges;
        data.excluded = None;
        assert!(matches!(
            fit_transmission(&data, &cfg),
            Err(TransmissionError::Model(ModelError::InvalidTimes))
        ));
        data.excluded = Some(&[true, false, true, false]);
        let fit = fit_transmission(&data, &cfg).unwrap();
        assert!((fit.parameters[0].value + 0.8_f64.ln()).abs() < 1e-10);
        assert!(fit.predicted[0].is_nan() && fit.predicted[2].is_nan());
    }
    data.bin_edges_us = Some(&[1.]);
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::InvalidInput)
    ));
    data.times_us = &[400., 415., 410., 420.];
    data.excluded = Some(&[false, true, true, false]);
    data.bin_edges_us = None;
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::Model(ModelError::InvalidTimes))
    ));
}

pub(super) fn infinite_sigma_per_pixel() {
    let m = material(vec![(0.01, 1.), (1e9, 1.)]);
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    let inf = f64::INFINITY;
    let cube = TransmissionCube {
        rows: 1,
        columns: 3,
        times_us: &[400., 410.],
        bin_edges_us: None,
        incident_flux: None,
        excluded: None,
        transmission: &[f64::NAN, 0.8, 0.6, 0., 0., 0.],
        sigma: &[inf, 0.1, 0.1, inf, inf, inf],
    };
    let builds = PREPARED_BUILDS.get();
    let map = map_transmission_with_control(
        &cube,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
        None,
        &FitControl {
            threads: Some(1),
            ..FitControl::new(500)
        },
    )
    .unwrap();
    for (i, transmission) in [0.8_f64, 0.6].into_iter().enumerate() {
        let fit = map.pixels[i].as_ref().unwrap();
        assert_eq!(fit.dropped_infinite_sigma, 1);
        assert!((fit.parameters[0].value + transmission.ln()).abs() < 1e-10);
    }
    assert!(matches!(
        map.pixels[2],
        Err(TransmissionError::InsufficientPoints { included: 0, .. })
    ));
    assert_eq!(PREPARED_BUILDS.get() - builds, 2);
    let builds = PREPARED_BUILDS.get();
    let ranged = TransmissionCube {
        columns: 4,
        times_us: &[390., 400., 410., 420.],
        bin_edges_us: Some(&[385., 395., 405., 415., 425.]),
        transmission: &[0.8; 16],
        sigma: &[
            0.1, 0.1, 0.1, inf, inf, inf, 0.1, 0.1, 0.1, inf, 0.1, inf, 0.1, 0.1, 0.1, 0.1,
        ],
        excluded: Some(&[
            true, false, false, false, false, false, false, true, true, false, false, false, true,
            false, false, true,
        ]),
        ..cube
    };
    let ranged = map_transmission_with_control(
        &ranged,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
        None,
        &FitControl {
            threads: Some(1),
            ..FitControl::new(500)
        },
    )
    .unwrap();
    assert_eq!(PREPARED_BUILDS.get() - builds, 4);
    for (i, p) in ranged.pixels.iter().enumerate() {
        let v = &p.as_ref().unwrap().predicted;
        assert!(v[0].is_nan() && v[3].is_nan());
        assert_eq!(v[1].is_nan(), i == 1 || i == 2);
        assert!((v[2] - 0.8).abs() < 1e-10);
    }
    let second = map.pixels[1].as_ref().unwrap();
    assert_eq!(second.degrees_of_freedom, 0);
    assert!(second.predicted[1].is_nan());
    assert!(matches!(
        map_transmission(
            &TransmissionCube {
                bin_edges_us: Some(&[1.]),
                ..cube
            },
            &cfg,
            &Progress {
                cancel: &|_, _| false
            }
        ),
        Err(TransmissionError::InvalidInput)
    ));
    let mut cfg = cfg;
    cfg.layout.instrument = Instrument::Gaussian([Fixed(0.), Fixed(0.), Fixed(3.)]);
    cfg.pre_origin_limit = 1.6e-9;
    let mixed = TransmissionCube {
        times_us: &[60.5, 61.5],
        bin_edges_us: Some(&[60., 61., 62.]),
        columns: 2,
        transmission: &[0., 0.8, 0.6, 0.6],
        sigma: &[inf, 0.1, 0.1, 0.1],
        ..cube
    };
    let single = fit_transmission(
        &TransmissionData {
            bin_edges_us: mixed.bin_edges_us,
            ..spectrum(mixed.times_us, &mixed.transmission[..2], &mixed.sigma[..2])
        },
        &cfg,
    )
    .unwrap();
    let result = map_transmission(
        &mixed,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap();
    let first = result.pixels[0].as_ref().unwrap();
    assert_eq!(first.parameters[0].value, single.parameters[0].value);
    assert_eq!(
        first.max_pre_origin_fraction,
        single.max_pre_origin_fraction
    );
    assert!(matches!(
        &result.pixels[1],
        Err(TransmissionError::Model(ModelError::Resolution(
            nereids_physics::resolution::ResolutionError::PreOrigin { .. }
        )))
    ));
    cfg.pre_origin_limit = nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT;
    let cube = TransmissionCube {
        times_us: &[54.5, 57.5, 60.5],
        bin_edges_us: Some(&[54., 55., 60., 61.]),
        columns: 2,
        transmission: &[0., 0.8, 0.8, 0., 0.6, 0.6],
        sigma: &[inf, 0.1, 0.1, inf, 0.1, 0.1],
        ..cube
    };
    let map = map_transmission(
        &cube,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap();
    for (i, pixel) in map.pixels.iter().enumerate() {
        let range = i * 3..i * 3 + 3;
        let single = fit_transmission(
            &TransmissionData {
                bin_edges_us: cube.bin_edges_us,
                ..spectrum(
                    cube.times_us,
                    &cube.transmission[range.clone()],
                    &cube.sigma[range],
                )
            },
            &cfg,
        )
        .unwrap();
        let fit = pixel.as_ref().unwrap();
        assert_eq!(fit.parameters[0].value, single.parameters[0].value);
        assert_eq!(fit.dropped_infinite_sigma, 1);
        assert_eq!(fit.degrees_of_freedom, single.degrees_of_freedom);
    }
}

pub(super) fn difference_failure_keeps_its_role() {
    let m = flat(1.);
    let mut cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    cfg.layout.time_zero_us = Free {
        start: 1.,
        lower: 1.,
        upper: 1_f64.next_up(),
    };
    let data = spectrum(&[400., 410.], &[0.9; 2], &[0.1; 2]);
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::Model(ModelError::DifferenceStep(name))) if name == "time origin"
    ));
}

fn nonnegative_density(mut layout: Layout) -> Layout {
    let Free { lower, .. } = &mut layout.densities[0] else {
        panic!()
    };
    *lower = 0.;
    layout
}

pub(super) fn unidentified_exponent_keeps_initial_value() {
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

pub(super) fn zero_trace_and_pinned_grid_shift() {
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
}

pub(super) fn resolved_bin_jacobian() {
    let m = resonance();
    let mut l = thermometry();
    let free = |x| Free {
        start: x,
        lower: -10.,
        upper: 10.,
    };
    l.normalization.coefficients = [free(1.), free(0.07), free(0.01)];
    l.normalization.reference_ev = 7.;
    l.background = [free(0.01), free(0.02), free(0.03), free(0.04), free(0.5)];
    l.instrument = Instrument::Gaussian([Fixed(1.2), Fixed(0.), Fixed(0.)]);
    let edges = [10.3, 10.09, 10.01, 9.97, 9.7].map(|e| EnergyScale::nominal(25.).tof_us(e));
    let times = edges
        .windows(2)
        .map(|w| w[0].midpoint(w[1]))
        .collect::<Vec<_>>();
    let p = l.free_parameters().iter().map(|e| e.1).collect::<Vec<_>>();
    let mut fixed = l.clone();
    fixed.temperature_k = Fixed(p[1]);
    let fixed =
        TransmissionModel::at_level(&times, &[vec![(&m, 1.)]], fixed, 0, Some(&edges), None)
            .unwrap();
    let model =
        TransmissionModel::at_level(&times, &[vec![(&m, 1.)]], l, 0, Some(&edges), None).unwrap();
    let jac = model.jacobian(&p).unwrap();
    for (j, &v) in p.iter().enumerate() {
        let h = 1e-4 * v.abs().max(1e-4);
        let mut probe = p.clone();
        probe[j] += h;
        let predict = |probe: &[f64]| {
            if j == 1 {
                return model.predict(probe).unwrap();
            }
            let mut q = probe.to_vec();
            q.remove(1);
            fixed.predict(&q).unwrap()
        };
        let hi = predict(&probe);
        probe[j] -= 2. * h;
        let lo = predict(&probe);
        for (i, (a, b)) in hi.iter().zip(lo).enumerate() {
            let expected = (a - b) / (2. * h);
            assert!(
                (jac[i * p.len() + j] - expected).abs() < 2e-5 * expected.abs() + 1e-9,
                "bin {i}, column {j}, analytic {} vs {expected}",
                jac[i * p.len() + j]
            );
        }
    }
}

pub(super) fn region_mean_normalization() {
    let m = flat(1.);
    let mut cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: layout(),
    };
    cfg.layout.densities[0] = Fixed(0.);
    cfg.layout.normalization.coefficients[0] = Parameter::density(1.);
    cfg.layout.background[4] = Parameter::density(1.);
    let cube = TransmissionCube {
        rows: 1,
        columns: 3,
        times_us: &[400., 410., 420., 430.],
        bin_edges_us: None,
        incident_flux: None,
        transmission: &[0.5, 0.25, 0., 0., 1., f64::NAN, 0., 0., 9., 9., 9., 9.],
        sigma: &[
            3.,
            2.5,
            f64::INFINITY,
            1.,
            4.,
            f64::INFINITY,
            f64::INFINITY,
            1.,
            1.,
            1.,
            1.,
            1.,
        ],
        excluded: Some(&[
            false, false, false, true, false, false, false, true, false, false, false, false,
        ]),
    };
    let run = |cfg: &TransmissionConfig<'_>| {
        map_transmission_with_region(
            &cube,
            cfg,
            &Progress {
                cancel: &|_, _| false,
            },
            Some(&RegionNuisance {
                pixels: &[true, true, false],
                normalization: true,
                background: true,
                temperature: false,
            }),
        )
        .unwrap()
    };
    let map = run(&cfg);
    assert_eq!(
        map.held_nuisance,
        [
            (Role::Normalization(0), ActiveBound::Free, true),
            (Role::Background(4), ActiveBound::Free, false)
        ]
    );
    let region = map.region_fit.unwrap();
    let norm = region
        .parameters
        .iter()
        .find(|p| p.role == Role::Normalization(0))
        .unwrap();
    // The two bin means (0.75 and 0.25) each have standard uncertainty 2.5.
    assert!((norm.value - 0.5).abs() < 1e-12);
    assert!((norm.standard_error.unwrap() - 2.5 / 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((region.chi_square - 0.02).abs() < 1e-12);
    assert_eq!(region.dropped_infinite_sigma, 1);
    assert!(region.predicted[2].is_nan());
    assert_eq!(norm.bound, ActiveBound::Free);
    for (i, fit) in map.pixels.into_iter().enumerate() {
        let fit = fit.unwrap();
        for (j, &value) in fit.predicted.iter().enumerate() {
            if cube.sigma[4 * i + j].is_finite() && !cube.excluded.unwrap()[4 * i + j] {
                assert_eq!(value, norm.value);
            } else {
                assert!(value.is_nan());
            }
        }
        assert!(fit.parameters.iter().all(|p| p.bound == ActiveBound::Fixed));
    }
    cfg.layout.normalization.coefficients[0] = Free {
        start: 0.3,
        lower: 0.1,
        upper: 0.4,
    };
    let map = run(&cfg);
    assert_eq!(
        map.held_nuisance[0],
        (Role::Normalization(0), ActiveBound::Upper, false)
    );
}

pub(super) fn solver_error_roles(config: &TransmissionConfig, times: &[f64]) {
    let p = Prepared::new(times, config).unwrap();
    assert!(matches!(
        p.error(
            LmError::NonFiniteJacobian {
                point: 2,
                parameter: 1
            },
            0
        ),
        TransmissionError::NonFiniteJacobian {
            point: 2,
            role
        } if role == "flight path"
    ));
    let failure = LmError::IterationLimit(LmState {
        response_error: None,
        parameters: vec![0.3, 26.],
        chi_square: 12.,
        iterations: 500,
        moving: vec![1],
        cancelled: false,
        active_bounds: vec![ActiveBound::Free, ActiveBound::Upper],
    });
    let TransmissionError::IterationLimit(last) = p.error(failure, 2) else {
        panic!()
    };
    assert_eq!(last.refinement_level, 2);
    assert_eq!(last.parameters[0].bound, ActiveBound::Fixed);
    let path = last
        .parameters
        .iter()
        .find(|p| p.role == Role::FlightPath)
        .unwrap();
    assert_eq!(
        (path.value, path.bound, path.standard_error),
        (26., ActiveBound::Upper, None)
    );
}

pub(super) fn worker_failure() {
    use nereids_core::solver::PixelWorkerStopped;
    let control = FitControl {
        threads: Some(2),
        ..FitControl::new(10)
    };
    let mut results = Vec::new();
    control.visit_pixels(
        12,
        |_| false,
        |i, _: &mut (), _| {
            assert_ne!(i, 1, "synthetic worker panic");
            Ok::<_, PixelWorkerStopped>(i)
        },
        |i, result| {
            assert_eq!(i, results.len());
            results.push(result);
        },
    );
    assert_eq!(results.len(), 12);
    let parallel = std::thread::available_parallelism().is_ok_and(|n| n.get() > 1);
    for (i, result) in results.into_iter().enumerate() {
        if i == 0 || (parallel && (4..8).contains(&i)) {
            assert_eq!(result, Ok(i));
        } else {
            assert_eq!(result, Err(PixelWorkerStopped { pixel: i }));
        }
    }
}

pub(super) fn conditional_density() {
    retry_temperature();
    shape::check();
    let m = flat(1.);
    let groups = [vec![(&m, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    cfg.layout.normalization.coefficients[1] = Free {
        start: 0.,
        lower: 0.,
        upper: 10.,
    };
    cfg.layout.densities[0] = Parameter::density(2_f64.ln());
    let cube = TransmissionCube {
        rows: 1,
        columns: 1,
        times_us: &[400., 410., 420., 430.],
        bin_edges_us: None,
        incident_flux: None,
        transmission: &[0.4, 20., 0.5, 0.6],
        sigma: &[0.02, f64::INFINITY, 0.02, 0.02],
        excluded: None,
    };
    let map = map_transmission(
        &cube,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap();
    let f = map.pixels[0].as_ref().unwrap();
    assert!((f.parameters[0].value - 2_f64.ln()).abs() < 1e-9);
    assert!((f.conditional_covariance()[0][0] - 0.02_f64.powi(2) / 0.75).abs() < 1e-10);
    assert_eq!(f.parameters[0].standard_error, None);
    let e = &f.bound_effects.as_ref().unwrap()[0];
    assert_eq!(e.target, 0);
    assert_eq!(e.term, f.parameters[3].name);
    cfg.layout.normalization.coefficients[1] = Free {
        start: 0.,
        lower: 0.,
        upper: 0.001,
    };
    let narrow = map_transmission(
        &cube,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap();
    let pixel = narrow.pixels[0].as_ref().unwrap();
    let nereids_core::records::ShapeSide::Rise(r) = pixel.shape.as_ref().unwrap()[0].upper else {
        panic!()
    };
    let mut expected = 0.;
    for (t, y) in [(400_f64, 0.4), (420., 0.5), (430., 0.6)] {
        let speed = 25e6 / t;
        let root = (1. - (speed / 299792458.).powi(2)).sqrt();
        let energy = 1.67492749804e-27 * speed.powi(2) / (1.602176634e-19 * root * (1. + root));
        let predicted = 0.5 * (-0.04 / 0.75_f64.sqrt()).exp() * (1. + 0.001 * (energy / 10.).ln());
        expected += ((y - predicted).powi(2) - (y - 0.5).powi(2)) / 0.02_f64.powi(2);
    }
    assert!((expected - r).abs() < 1e-8, "{expected} {r}");
    use nereids_physics::resolution::{Moderator, ikeda_carpenter::SynthesisGrid};
    let mut l = layout();
    l.densities[0] = Fixed(1.);
    l.instrument = Instrument::Moderator(Moderator::new(
        SynthesisGrid {
            e_min_ev: 1.,
            e_max_ev: 10.,
            n_energies: 2,
            n_tau: 32,
        },
        [
            Fixed(0.),
            Fixed(1.),
            Fixed(0.2),
            Fixed(0.),
            Free {
                start: 2.,
                lower: 0.,
                upper: 5.,
            },
            Free {
                start: 1.,
                lower: 0.9,
                upper: 1.1,
            },
        ],
    ));
    let mut trial = map.pixels.into_iter().next().unwrap().unwrap();
    trial.degrees_of_freedom = 2;
    trial.chi_square = 8.;
    trial.parameters = vec![
        Estimate {
            role: Role::Resolution(4),
            name: "burst".into(),
            value: 2.,
            bound: ActiveBound::Free,
            standard_error: Some(1.),
        },
        Estimate {
            role: Role::Resolution(5),
            name: "channel".into(),
            value: 0.9,
            bound: ActiveBound::Lower,
            standard_error: None,
        },
    ];
    for unweighted in [true, false] {
        // In width coordinates the release shifts the target by 1.5 × (1.1² − 0.9²) / scale.
        trial.releases = vec![(1, Some(vec![vec![52., 6.], vec![6., 1.]]))];
        trial.screen(&l, unweighted);
        assert_eq!(trial.parameters[0].standard_error, unweighted.then_some(1.));
        assert_eq!(trial.bound_effects.as_ref().unwrap().is_empty(), unweighted);
    }
}

fn retry_temperature() {
    let m = resonance();
    let groups = [vec![(&m, 1.)]];
    let l = thermometry();
    let cfg = TransmissionConfig::new(&groups, l);
    let times: Vec<_> = (0..9)
        .map(|i| EnergyScale::nominal(25.).tof_us(9.8 + 0.05 * f64::from(i)))
        .collect();
    let cube = TransmissionCube {
        rows: 1,
        columns: 1,
        times_us: &times,
        bin_edges_us: None,
        incident_flux: None,
        transmission: &[0.9, 0.8, 0.6, 0.5, 0.4, 0.5, 0.6, 0.8, 0.9],
        sigma: &[0.01; 9],
        excluded: None,
    };
    let mut scaled = None;
    visit_transmission_pixels_scaled(
        PixelAxis {
            times: &times,
            edges: None,
            flux: None,
            count: 1,
            global: &[false; 9],
        },
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
        None,
        &FitControl::new(500),
        true,
        |_| Ok((cube.transmission, &[1.; 9][..], None::<&[bool]>)),
        |_, _, result| scaled = Some(result.unwrap()),
    )
    .unwrap();
    let scaled = scaled.unwrap();
    let trial = scaled.temperature_retry.as_ref().unwrap();
    let first = trial.first.as_ref().unwrap().loss;
    assert!(first > 0.);
    assert_eq!(trial.variance, Some(first / 7.));
    assert_eq!(
        trial.replaced,
        first - trial.second.as_ref().unwrap().loss > 1e-5 * first / 7.
    );
    for hold in [false, true] {
        let region = RegionNuisance {
            pixels: &[true],
            normalization: false,
            background: false,
            temperature: hold,
        };
        let calls = std::cell::RefCell::new(vec![]);
        let map = map_transmission_with_region(
            &cube,
            &cfg,
            &Progress {
                cancel: &|i, n| {
                    calls.borrow_mut().push((i, n));
                    false
                },
            },
            hold.then_some(&region),
        )
        .unwrap();
        let f = map.pixels[0].as_ref().unwrap();
        if hold {
            assert!(f.temperature_retry.is_none());
            assert_eq!(*calls.borrow(), [(0, 1), (1, 1)]);
        } else {
            assert_eq!(*calls.borrow(), [(0, 1), (0, 1), (1, 1)]);
            let retry = f.temperature_retry.as_ref().unwrap();
            let loss: f64 = f
                .predicted
                .iter()
                .zip(cube.transmission)
                .map(|(p, y)| ((p - y) / 0.01).powi(2))
                .sum();
            let chosen = if retry.replaced {
                retry.second.as_ref().unwrap()
            } else {
                retry.first.as_ref().unwrap()
            };
            assert!((loss - chosen.loss).abs() < 1e-9);
            let grid = Prepared::new(&times, &cfg).unwrap();
            assert_eq!(
                grid.start_at(Free {
                    start: retry.effective_k,
                    lower: 100.,
                    upper: 600.
                }),
                [0.00009, retry.effective_k]
            );
            assert_eq!(retry.variance, Some(1.));
            assert!(matches!(retry.effective_k, 100. | 600.));
            let events = std::cell::Cell::new(0);
            let stopped = map_transmission(
                &cube,
                &cfg,
                &Progress {
                    cancel: &|i, _| {
                        assert_eq!(i, 0);
                        events.set(events.get() + 1);
                        events.get() == 2
                    },
                },
            )
            .unwrap();
            assert!(!stopped.complete && stopped.pixels.is_empty());
        }
    }
}
