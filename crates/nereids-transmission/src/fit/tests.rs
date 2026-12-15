mod geometry;

use super::*;
use crate::{Instrument, Normalization, detectability::*};
use Parameter::{Fixed, Free};
use nereids_core::types::Isotope;
use nereids_endf::resonance::{LGroup, Resonance, ResonanceFormalism, ResonanceRange, Tab1};

fn material(points: Vec<(f64, f64)>) -> ResonanceData {
    ResonanceData {
        evaluation: Default::default(),
        isotope: Isotope::new(26, 56).unwrap(),
        za: 26056,
        awr: 55.42,
        ranges: vec![],
        smooth: [(
            1,
            Tab1 {
                boundaries: vec![points.len()],
                interp_codes: vec![2],
                points,
            },
        )]
        .into_iter()
        .collect(),
    }
}

fn flat(s: f64) -> ResonanceData {
    material(vec![(0.01, s), (2000., s)])
}

fn layout() -> Layout {
    Layout {
        density_scales: vec![],
        densities: vec![Parameter::density(0.1)],
        temperature_k: Fixed(0.),
        normalization: Normalization {
            reference_ev: 10.,
            coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
        },
        background: [Fixed(0.); 5],
        time_zero_us: Fixed(0.),
        path_m: Fixed(25.),
        instrument: Instrument::Gaussian([Fixed(0.); 3]),
    }
}

fn spectrum<'a>(times: &'a [f64], y: &'a [f64], s: &'a [f64]) -> TransmissionData<'a> {
    TransmissionData {
        bin_edges_us: None,
        incident_flux: None,
        times_us: times,
        transmission: y,
        sigma: s,
        excluded: None,
    }
}

#[test]
fn density_variance_and_weighted_normalization() {
    geometry::refinement_budget();
    observations::unidentified_exponent_keeps_initial_value();
    let m = flat(2.5);
    let groups = [vec![(&m, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    let t = [400., 410., 420., 430.];
    assert!(matches!(
        fit_transmission(
            &spectrum(&t, &[0., 0., 0., 1.], &[1., 1., 1., f64::INFINITY]),
            &cfg
        ),
        Err(TransmissionError::NoPositiveTransmission)
    ));
    let attenuation = (-2.5_f64 * 0.4).exp();
    let s = [0.02, 0.04, 0.01, 0.];
    let y = [attenuation, attenuation, attenuation, f64::NAN];
    let mut data = spectrum(&t, &y, &s);
    data.excluded = Some(&[false, false, false, true]);
    let fit = fit_transmission(&data, &cfg).unwrap();
    let variance = 1. / ((2.5 * attenuation).powi(2) * (2500. + 625. + 10000.));
    assert!((fit.parameters[0].value - 0.4).abs() < 1e-12);
    assert_eq!(fit.parameters[0].role, Role::Density(0));
    assert!((fit.covariance[0][0] / variance - 1.).abs() < 1e-12);
    assert!((fit.parameters[0].standard_error.unwrap() / variance.sqrt() - 1.).abs() < 1e-12);
    assert_eq!(fit.degrees_of_freedom, 2);
    assert!(fit.chi_square < 1e-19);
    assert_eq!(fit.parameters[1].bound, ActiveBound::Fixed);
    assert_eq!(fit.parameters[1].standard_error, None);

    cfg.layout.densities[0] = Fixed(0.);
    cfg.layout.normalization.coefficients[0] = Parameter::density(1.);
    data.transmission = &[1., 2., 3., f64::NAN];
    let fit = fit_transmission(&data, &cfg).unwrap();
    let expected = (2500. + 1250. + 30000.) / 13125.;
    let p = fit
        .parameters
        .iter()
        .find(|p| p.role == Role::Normalization(0))
        .unwrap();
    assert!(
        (p.value - expected).abs() < f64::EPSILON.sqrt() * expected,
        "{} vs {expected}",
        p.value
    );
    assert!((fit.covariance[0][0] * 13125. - 1.).abs() < 1e-12);
    eprintln!("density variance {variance}, normalization {}", p.value);
}

#[test]
fn mapped_spectra_and_cancellation() {
    observations::infinite_sigma_per_pixel();
    observations::region_mean_normalization();
    let m = flat(1.);
    let groups = [vec![(&m, 1.)]];
    let cfg = TransmissionConfig::new(&groups, layout());
    let t = [400., 410., 420.];
    let y = [0.8, 0.8, 0.8, 0.7, 0.7, 0.7, 0.5, 0.5, 0.5, 1.2, 1.2, 1.2];
    let mut s = [0.03; 12];
    s[4] = 0.;
    let cube = TransmissionCube {
        bin_edges_us: None,
        incident_flux: None,
        rows: 2,
        columns: 2,
        times_us: &t,
        transmission: &y,
        sigma: &s,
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
    assert!(map.complete);
    assert_eq!(map.pixels.len(), 4);
    assert!(matches!(
        map.pixels[1],
        Err(TransmissionError::InvalidSigma { point: 1 })
    ));
    for i in [0, 2, 3] {
        let each = fit_transmission(
            &spectrum(&t, &y[i * 3..i * 3 + 3], &s[i * 3..i * 3 + 3]),
            &cfg,
        )
        .unwrap();
        let fit = map.pixels[i].as_ref().unwrap();
        assert_eq!(fit.parameters[0].value, each.parameters[0].value);
        assert!((fit.parameters[0].value + y[i * 3].ln()).abs() < 1e-12);
        assert_eq!(fit.covariance, each.covariance);
    }
    let signed = &map.pixels[3].as_ref().unwrap().parameters[0];
    assert_eq!(signed.bound, ActiveBound::Free);
    assert!(signed.standard_error.unwrap() > 0.);
    let partial = map_transmission(
        &cube,
        &cfg,
        &Progress {
            cancel: &|done, total| {
                assert_eq!(total, 4);
                done == 2
            },
        },
    )
    .unwrap();
    assert!(!partial.complete);
    assert_eq!(partial.pixels.len(), 2);
    let control = FitControl {
        relative_weights: false,
        threads: Some(3),
        max_iterations: 500,
        progress: &|_, _, _| panic!("unexpected pixel iteration"),
    };
    let partial = map_transmission_with_control(
        &cube,
        &cfg,
        &Progress {
            cancel: &|done, _| done == 2,
        },
        None,
        &control,
    )
    .unwrap();
    assert!(!partial.complete);
    assert_eq!(partial.pixels.len(), 2);
    assert!(partial.pixels.last().is_some_and(Result::is_err));
    observations::worker_failure();
}

#[test]
fn configuration_and_observation_errors() {
    observations::excluded_times_and_bin_edges();
    let m = flat(1.);
    let groups = [vec![(&m, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    let mut data = spectrum(&[400., 410.], &[1., 0.9], &[0.1, 0.1]);
    let reference = Reference {
        densities: &[1.],
        temperature_k: 290.,
    };
    assert!(matches!(
        calibrate_transmission(&data, &reference, &cfg),
        Err(TransmissionError::InvalidReference)
    ));
    cfg.layout.temperature_k = Free {
        start: 300.,
        lower: 1.,
        upper: 1000.,
    };
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::NoResonance)
    ));
    data.excluded = Some(&[true, false]);
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::NoResonance)
    ));
    data.sigma = &[0.1];
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::InvalidInput)
    ));
    data.excluded = None;
    data.sigma = &[0.1; 2];
    data.times_us = &[410., 410.];
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::Model(ModelError::InvalidTimes))
    ));
    let cube = TransmissionCube {
        bin_edges_us: None,
        incident_flux: None,
        times_us: &[400., 410.],
        transmission: &[],
        sigma: &[],
        excluded: None,
        rows: usize::MAX,
        columns: 2,
    };
    assert!(matches!(
        map_transmission(
            &cube,
            &cfg,
            &Progress {
                cancel: &|_, _| panic!()
            }
        ),
        Err(TransmissionError::InvalidInput)
    ));
}
#[test]
fn gaussian_calibration() {
    let scale = EnergyScale {
        flight_path_m: 25.05,
        t0_us: 0.7,
    };
    let width = 1.7_f64;
    let peaks = [(6.4, 0.06, 0.6), (10.3, 0.08, 0.55)];
    let gaussian =
        |e: f64, center: f64, w: f64, depth: f64| depth * (-((e - center) / w).powi(2)).exp();
    let signal = |e: f64, k: f64| {
        1. - peaks
            .iter()
            .map(|&(center, w, depth)| {
                let combined = f64::hypot(w, k);
                gaussian(e, center, combined, depth * w / combined)
            })
            .sum::<f64>()
    };
    let m = material(
        (0..=5700)
            .map(|i| {
                let e = 5.8 + f64::from(i) * 0.001;
                let deficit: f64 = peaks.iter().map(|&(c, w, d)| gaussian(e, c, w, d)).sum();
                (e, -(-deficit).ln_1p())
            })
            .collect(),
    );
    let t: Vec<_> = (0..=340)
        .map(|i| EnergyScale::nominal(25.).tof_us(6. + 0.014 * f64::from(i)))
        .collect();
    let y: Vec<_> = t
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let e = scale.energy_ev(t);
            signal(e, -scale.energy_slope(e) * width) + 1e-4 * (1.2 * i as f64).sin()
        })
        .collect();
    let groups = [vec![(&m, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    cfg.layout.time_zero_us = Free {
        start: 0.5,
        lower: -10.,
        upper: 10.,
    };
    cfg.layout.path_m = Free {
        start: 25.04,
        lower: 24.,
        upper: 26.,
    };
    cfg.layout.instrument = Instrument::Gaussian([
        Free {
            start: 1.5,
            lower: 0.1,
            upper: 3.,
        },
        Fixed(0.),
        Fixed(0.),
    ]);
    let (c, quality) = calibrate_transmission(
        &spectrum(&t, &y, &vec![1e-4; t.len()]),
        &Reference {
            densities: &[1.],
            temperature_k: 0.,
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(quality.degrees_of_freedom, t.len() - 3);
    assert!(
        matches!(quality.statistic, nereids_physics::calibration::FitStatistic::ChiSquare(x) if x > 0. && x.is_finite())
    );
    assert!(quality.max_grid_shift.is_some_and(|x| x <= 0.1));
    let Resolution::Gaussian(g) = c.resolution else {
        panic!()
    };
    eprintln!("calibration {:?}, width {}", c.energy_scale, g.delta_t_us());
    assert!((c.energy_scale.t0_us - scale.t0_us).abs() < 0.1);
    assert!((c.energy_scale.flight_path_m - scale.flight_path_m).abs() < 0.005);
    assert!((g.delta_t_us() - width).abs() < 0.15);
    assert_eq!(
        c.covariance_roles,
        [
            CalibrationRole::TimeZero,
            CalibrationRole::FlightPath,
            CalibrationRole::TimingWidth
        ]
    );
    for (i, row) in c.covariance.iter().enumerate() {
        assert_eq!(row.len(), 3);
        assert!(row[i].unwrap() > 0.);
    }
    cfg.layout.densities[0] = Fixed(1.);
    cfg.layout.time_zero_us = Fixed(scale.t0_us);
    cfg.layout.path_m = Fixed(scale.flight_path_m);
    cfg.layout.instrument = Instrument::Gaussian([
        Free {
            start: 0.,
            lower: 0.,
            upper: 3.,
        },
        Fixed(0.),
        Fixed(0.),
    ]);
    observations::recover_width(&t, &y, &cfg, width);
    let sharp = predict_transmission(&t, &cfg).unwrap();
    let fit = fit_transmission(&spectrum(&t, &sharp, &vec![1e-4; t.len()]), &cfg).unwrap();
    let timing = fit
        .parameters
        .iter()
        .find(|p| p.role == Role::Resolution(0))
        .unwrap();
    assert_eq!(
        (timing.name.as_str(), timing.bound, timing.standard_error),
        ("timing width", ActiveBound::Lower, None)
    );
    assert!(!fit.undetermined.contains(&timing.role));
}

#[test]
fn poisson_trace_contrast_and_survey() {
    observations::zero_trace_and_pinned_grid_shift();
    let matrix = flat(1.);
    let mut trace = flat(4.);
    trace.isotope = Isotope::new(28, 58).unwrap();
    let w = TraceWindow {
        matrix: &[(&matrix, 0.2), (&trace, 0.1)],
        energies: &[10., 11., 12.],
        temperature_k: 0.,
        resolution: None,
        i0: 1e6,
        snr_threshold: 3.,
    };
    let config = TraceConfig {
        window: &w,
        trace: &trace,
        trace_ppm: 10000.,
    };
    let r = trace_detectability(&config).unwrap();
    let tm = (-0.6_f64).exp();
    let delta = tm * (1. - (-0.012_f64).exp());
    let snr = delta / (tm / 1e6).sqrt();
    assert!((r.peak_snr - snr).abs() < 1e-12);
    assert!(r.detectable);
    assert!((r.peak_delta_t_per_ppm * 10000. - delta).abs() < 1e-15);
    assert_eq!(r.opaque_fraction, 0.);
    assert_eq!(r.peak_energy_ev, 12.);
    for x in r.delta_t_spectrum {
        assert!((x - delta).abs() < 1e-15);
    }
    let survey = trace_detectability_survey(&w, &[&matrix, &trace], 10000.).unwrap();
    assert_eq!(survey[0].0, "Ni-58");
    assert_eq!(survey[0].1.peak_snr, r.peak_snr);
    assert!(!survey[1].1.detectable);
    let strict = TraceWindow {
        snr_threshold: r.peak_snr,
        ..w
    };
    assert!(
        !trace_detectability(&TraceConfig {
            window: &strict,
            ..config
        })
        .unwrap()
        .detectable
    );
    assert!(matches!(
        trace_detectability(&TraceConfig {
            trace_ppm: -1.,
            ..config
        }),
        Err(TransmissionError::InvalidInput)
    ));
    eprintln!("trace contrast {delta}, SNR {snr}");
}

fn resonance() -> ResonanceData {
    let mut m = flat(0.);
    m.ranges = vec![ResonanceRange {
        energy_low: 1.,
        energy_high: 100.,
        resolved: true,
        formalism: ResonanceFormalism::SLBW,
        target_spin: 0.,
        scattering_radius: 5.,
        naps: 1,
        ap_table: None,
        l_groups: vec![LGroup {
            l: 0,
            awr: m.awr,
            apl: 0.,
            qx: 0.,
            lrx: 0,
            resonances: vec![Resonance {
                energy: 10.,
                j: 0.5,
                gn: 0.01,
                gg: 0.05,
                gfa: 0.,
                gfb: 0.,
            }],
        }],
        rml: None,
        urr: None,
        r_external: vec![],
    }];
    m
}

fn thermometry() -> Layout {
    let mut l = layout();
    l.temperature_k = Free {
        start: 280.,
        lower: 100.,
        upper: 600.,
    };
    l.densities[0] = Parameter::density(0.00009);
    l
}

#[test]
fn excluded_resonance_is_unidentifiable() {
    let m = resonance();
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: thermometry(),
    };
    let times: Vec<_> = [9., 9.5, 10., 10.5, 11.]
        .map(|e| EnergyScale::nominal(25.).tof_us(e))
        .to_vec();
    let mut data = spectrum(&times, &[0.9; 5], &[0.02; 5]);
    data.excluded = Some(&[false, false, true, false, false]);
    assert!(matches!(
        fit_transmission(&data, &cfg),
        Err(TransmissionError::NoResonance)
    ));
}

fn sample_thermometry(draws: usize, mut check: impl FnMut(TransmissionFit, [f64; 2])) {
    let m = resonance();
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout: thermometry(),
    };
    let times: Vec<_> = (0..31)
        .map(|i| EnergyScale::nominal(25.).tof_us(9.7 + 0.02 * f64::from(i)))
        .collect();
    let truth = [0.0001, 300.];
    let mean = TransmissionModel::new(&times, cfg.groups, cfg.layout.clone())
        .unwrap()
        .predict(&truth)
        .unwrap();
    let sigma = vec![0.0002; times.len()];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut uniform = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    };
    for _ in 0..draws {
        let y: Vec<_> = mean
            .iter()
            .zip(&sigma)
            .map(|(t, s)| {
                t + s * (-2. * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()
            })
            .collect();
        let fit = fit_transmission(&spectrum(&times, &y, &sigma), &cfg).unwrap();
        check(fit, truth);
    }
}

#[test]
fn noisy_thermometry_termination() {
    observations::resolved_bin_jacobian();
    sample_thermometry(1, |fit, _| {
        assert_eq!(fit.termination, Termination::Statistical);
    });
}

#[test]
#[ignore = "slow: repeated joint thermometry fits"]
fn density_temperature_coverage() {
    let mut inside = [0; 2];
    let draws = 160;
    sample_thermometry(draws, |fit, truth| {
        for (j, &x) in truth.iter().enumerate() {
            let p = &fit.parameters[j];
            inside[j] += i32::from((p.value - x).abs() <= p.standard_error.unwrap());
        }
    });
    let p = 0.682689492_f64;
    for count in inside {
        assert!(
            (f64::from(count) - draws as f64 * p).abs()
                <= 3.5 * (draws as f64 * p * (1. - p)).sqrt(),
            "{count}/{draws}"
        );
    }
}

#[test]
fn errors_identify_physical_inputs() {
    observations::difference_failure_keeps_its_role();
    let m = flat(1.);
    let groups = [vec![(&m, 1.)]];
    let mut cfg = TransmissionConfig::new(&groups, layout());
    cfg.layout.densities[0] = Fixed(1.);
    cfg.layout.path_m = Free {
        start: 25.,
        lower: 24.,
        upper: 26.,
    };
    cfg.layout.time_zero_us = Free {
        start: 0.,
        lower: -1.,
        upper: 1.,
    };
    let t = [400., 410., 420.];
    let data = spectrum(&t, &[0.5; 3], &[0.1; 3]);
    assert!(matches!(
        calibrate_transmission(
            &data,
            &Reference {
                densities: &[0.],
                temperature_k: 0.
            },
            &cfg
        ),
        Err(TransmissionError::InvalidReference)
    ));
    observations::solver_error_roles(&cfg, &t);
    let w = TraceWindow {
        matrix: &[(&m, 1.)],
        energies: &[10.],
        temperature_k: 0.,
        resolution: None,
        i0: 100.,
        snr_threshold: 3.,
    };
    for energies in [&[0.][..], &[-1.], &[f64::NAN], &[10., f64::INFINITY]] {
        let window = TraceWindow { energies, ..w };
        assert!(matches!(
            trace_detectability(&TraceConfig {
                window: &window,
                trace: &m,
                trace_ppm: 1.
            }),
            Err(TransmissionError::InvalidInput)
        ));
    }
    let window = TraceWindow {
        matrix: &[(&m, f64::MAX)],
        ..w
    };
    assert!(matches!(
        trace_detectability(&TraceConfig {
            window: &window,
            trace: &m,
            trace_ppm: f64::MAX
        }),
        Err(TransmissionError::InvalidInput)
    ));
}

#[test]
fn prompt_moderator_reference() {
    observations::replay_widths();
    let scale = EnergyScale::nominal(25.);
    let foil = material(
        (0..2801)
            .rev()
            .map(|i| {
                let t = 70. + f64::from(i) * 0.03;
                let deficit = 0.6 * (-((t - 106.) / 1.7).powi(2)).exp()
                    + 0.4 * (-((t - 123.) / 2.2).powi(2)).exp();
                (scale.energy_ev(t), -(-deficit).ln_1p())
            })
            .collect(),
    );
    let (t, y): (Vec<f64>, Vec<f64>) = include_str!("../../tests/data/zero_storage.csv")
        .lines()
        .map(|s| {
            let (t, y) = s.split_once(',').unwrap();
            (t.parse::<f64>().unwrap(), y.parse::<f64>().unwrap())
        })
        .unzip();
    let mut l = layout();
    l.time_zero_us = Free {
        start: 0.05,
        lower: -2.,
        upper: 2.,
    };
    l.path_m = Free {
        start: 25.,
        lower: 24.,
        upper: 26.,
    };
    l.instrument = Instrument::Moderator(nereids_physics::resolution::Moderator::new(
        nereids_physics::resolution::ikeda_carpenter::SynthesisGrid {
            e_min_ev: scale.energy_ev(160.),
            e_max_ev: scale.energy_ev(65.),
            n_energies: 2,
            n_tau: 32,
        },
        [
            Fixed(0.),
            Fixed(1.5),
            Fixed(0.35),
            Free {
                start: 0.08,
                lower: 0.,
                upper: 1.,
            },
            Fixed(0.),
            Fixed(0.),
        ],
    ));
    let reference = Reference {
        densities: &[1.],
        temperature_k: 0.,
    };
    let sigma = vec![0.002; t.len()];
    let observed = spectrum(&t, &y, &sigma);
    let mut config = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&foil, 1.)]],
        layout: l,
    };
    let Instrument::Moderator(m) = &mut config.layout.instrument else {
        unreachable!()
    };
    m.coverage = nereids_physics::resolution::KernelCoverage::nearest();
    let mut fixed = m.clone();
    fixed.shape[3] = Fixed(0.);
    let free = config.layout.instrument.clone();
    config.layout.instrument = Instrument::Moderator(fixed.clone());
    let (_, stats) = calibrate_transmission(&observed, &reference, &config).unwrap();
    assert!(stats.iterations > 0);
    assert_eq!(fixed.synthesis_count(), 1);
    config.layout.instrument = free;
    let (cal, _) = calibrate_transmission(&observed, &reference, &config).unwrap();
    let i = cal
        .covariance_roles
        .iter()
        .position(|&r| r == CalibrationRole::StorageFraction)
        .unwrap();
    let fraction = cal.values[i];
    let error = cal.covariance[i][i].map(f64::sqrt);
    eprintln!(
        "zero storage: {fraction}, error {error:?}, bound {:?}",
        cal.active_bounds[i]
    );
    if fraction == 0. {
        assert_eq!(cal.active_bounds[i], Some(CalibrationBound::Lower));
    } else {
        assert_eq!(cal.active_bounds[i], None);
        assert!(fraction <= error.unwrap());
    }
}

#[test]
fn independent_geometry_calibration() {
    let m = material(vec![(0.01, 0.01), (100., 100.)]);
    let t: Vec<f64> = (0..30).map(|i| 400. + 7. * f64::from(i)).collect();
    let y: Vec<_> = t
        .iter()
        .map(|&time| {
            let transmission = (-0.1 * geometry::reference_energy(25., time - 2.)).exp();
            (transmission * 1e8).round() / 1e8
        })
        .collect();
    for (t0, path, role) in [
        (
            Free {
                start: 1.,
                lower: -5.,
                upper: 5.,
            },
            Fixed(25.),
            CalibrationRole::TimeZero,
        ),
        (
            Fixed(2.),
            Free {
                start: 24.9,
                lower: 24.,
                upper: 26.,
            },
            CalibrationRole::FlightPath,
        ),
    ] {
        let mut layout = layout();
        layout.time_zero_us = t0;
        layout.path_m = path;
        let (result, _) = calibrate_transmission(
            &spectrum(&t, &y, &[0.001; 30]),
            &Reference {
                densities: &[0.1],
                temperature_k: 0.,
            },
            &TransmissionConfig::new(&[vec![(&m, 1.)]], layout),
        )
        .unwrap();
        assert_eq!(result.covariance_roles, [role]);
        assert!((result.energy_scale.t0_us - 2.).abs() < 1e-5);
        assert!((result.energy_scale.flight_path_m - 25.).abs() < 1e-6);
    }
}

#[test]
fn exact_two_group_densities() {
    let uniform = flat(2500.);
    let ramp = material(vec![(1., 1000.), (20., 20000.)]);
    let mut l = layout();
    l.densities = vec![Parameter::density(0.00008), Parameter::density(0.00006)];
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&uniform, 1.)], vec![(&ramp, 1.)]],
        layout: l,
    };
    let energies: [f64; 33] = std::array::from_fn(|i| 2. + 0.5 * i as f64);
    let times = energies.map(|e| EnergyScale::nominal(25.).tof_us(e));
    let truth = [0.00012_f64, 0.00003];
    let y = energies.map(|e| (-0.3 - 0.03 * e).exp());
    let fit = fit_transmission(&spectrum(&times, &y, &[1.; 33]), &cfg).unwrap();
    for (p, n) in fit.parameters.iter().zip(truth) {
        assert!((p.value / n - 1.).abs() < 1e-12);
    }
    assert!(fit.chi_square < 1e-28);
    eprintln!(
        "exact densities: {} iterations, chi-square {}",
        fit.iterations, fit.chi_square
    );
}
mod grid;
mod observations;
