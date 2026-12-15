use super::*;
use crate::model::CountsModel;
use nereids_core::{types::Isotope, units::EnergyScale};
use nereids_endf::resonance::{ResonanceData, Tab1};
use nereids_physics::resolution::{GaussianParams, Resolution};
use std::sync::Arc;

fn group(sigma: f64) -> CountsGroup {
    let mut s = ResonanceData {
        isotope: Isotope::new(26, 56).unwrap(),
        za: 26056,
        awr: 55.0,
        ranges: vec![],
        smooth: Default::default(),
    };
    s.smooth.insert(
        1,
        Tab1 {
            boundaries: vec![2],
            interp_codes: vec![2],
            points: vec![(1e-6, sigma), (1e8, sigma)],
        },
    );
    CountsGroup::new(vec![(Arc::new(s), 1.0)], 0.1)
}
fn calibration() -> Calibration {
    Calibration::new(
        EnergyScale::nominal(10.0),
        Resolution::Gaussian(GaussianParams::new(10.0, 0.0, 0.0, 0.0).unwrap()),
    )
}
fn data(n: usize) -> CountsData {
    CountsData {
        bin_edges_us: (0..=n).map(|k| 100.0 + k as f64).collect(),
        open: vec![100; n],
        sample: vec![80; n],
        exposure_ratio: 2.0,
        ..CountsData::default()
    }
}
fn config() -> CountsConfig {
    CountsConfig {
        groups: vec![group(2.0)],
        ..CountsConfig::new(Parameter::fixed(0.0))
    }
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} vs {b}");
}

#[test]
fn density_gain_and_log_transmission_variance() {
    let f = fit_counts(&data(1), &calibration(), &config()).unwrap();
    close(f.densities[0], -(0.4_f64).ln() / 2.0, 1e-8);
    close(
        f.covariance[0][0].unwrap() * 4.0,
        1.0 / 80.0 + 1.0 / 100.0,
        1e-9,
    );
    close(f.expected_open[0], 100., 1e-5);
    assert_eq!(f.degrees_of_freedom, 0);
    let mut weak = data(1);
    weak.sample[0] = 240;
    let signed = fit_counts(&weak, &calibration(), &config()).unwrap();
    close(signed.densities[0], -1.2_f64.ln() / 2., 1e-8);
    grid::empty_arm_density();
    let mut sparse = data(5);
    sparse.open.fill(0);
    sparse.sample[1] = 0;
    let mut cfg = config();
    cfg.groups[0].density = Parameter::fixed(0.);
    let f = fit_counts(&sparse, &calibration(), &cfg).unwrap();
    assert_eq!(f.uniform_fallback_bins, 5);
    assert_eq!(f.degrees_of_freedom, 4);
    assert_eq!(f.residuals[1], 0.);
    sparse.background[0] = Some(vec![1.; 5].into());
    assert_eq!(
        fit_counts(&sparse, &calibration(), &cfg)
            .unwrap()
            .degrees_of_freedom,
        5
    );
    let d = data(4);
    let mut c = calibration();
    c.resolution = Resolution::Gaussian(GaussianParams::new(10., 14.27, 0.01, 0.).unwrap());
    let mut cfg = config();
    cfg.groups = vec![resonance()];
    let model = CountsModel::new(&d, &c, &cfg).unwrap();
    let p: Vec<_> = model.parameters.iter().map(|v| v.initial).collect();
    let (open, sample) = model.predict(&p).unwrap();
    assert!(
        open.iter()
            .chain(&sample)
            .all(|&mu| mu.is_finite() && mu > 0.)
    );

    let mut d = data(20);
    d.bin_edges_us = (0..=20).map(f64::from).collect();
    let mut c = calibration();
    c.resolution = Resolution::Gaussian(GaussianParams::new(10., 0.5, 0., 0.).unwrap());
    let cfg = config();
    for start in [0, 1] {
        d.excluded = Some((0..20).map(|i| i < start).collect());
        assert!(fit_counts(&d, &c, &cfg).is_err());
    }
    d.excluded = Some((0..20).map(|i| !(8..12).contains(&i) && i < 17).collect());
    let fit = fit_counts(&d, &c, &cfg).unwrap();
    close(fit.densities[0], -0.4_f64.ln() / 2., 1e-7);
    for (i, &mu) in fit.expected_open.iter().enumerate() {
        close(mu, if d.included(i) { 100. } else { 0. }, 1e-5);
    }
}

#[test]
fn sample_normalization_and_group_density() {
    grid::paired_map();
    crate::joint::check_report(data(3), config(), calibration());
    crate::joint::boundary(data(2), config(), calibration());
    crate::joint::check_qr();
    crate::joint::check_projection(data(3), config(), calibration());
    crate::joint::check_covariance();
    crate::joint::check_faces();
    crate::joint::check_solve();
    crate::joint::check_support(data(3), config(), calibration());
    crate::joint::check_grid(data(3), config(), calibration());
    crate::joint::check_score(data(3), config(), calibration());
    crate::joint::check_layout(data(3), config(), calibration());
    let d = data(1);
    let c = calibration();
    let mut cfg = config();
    cfg.groups[0].members[0].1 = 0.25;
    cfg.groups[0]
        .members
        .push((group(6.0).members.remove(0).0, 0.75));
    let f = fit_counts(&d, &c, &cfg).unwrap();
    close(f.densities[0], -(0.4_f64).ln() / 5.0, 1e-8);
    cfg.groups[0].density = Parameter::fixed((2.0_f64).ln() / 5.0);
    cfg.normalization[0] = Parameter {
        initial: 1.0,
        lower: 0.01,
        upper: 3.0,
    };
    let f = fit_counts(&d, &c, &cfg).unwrap();
    close(f.normalization[0], 0.8, 1e-8);
    close(
        f.reference_energy_ev,
        c.energy_scale.energy_ev(100.5),
        1e-12,
    );
    cfg.nodes_per_bin = 1;
    cfg.reference_energy_ev = Some(c.energy_scale.energy_ev(100.5) / std::f64::consts::E);
    cfg.normalization[1] = Parameter::fixed(0.12);
    cfg.normalization[2] = Parameter::fixed(-0.02);
    let curved = fit_counts(&d, &c, &cfg).unwrap();
    close(curved.normalization[0], 0.7, 1e-8);
    assert_eq!(curved.reference_energy_ev, cfg.reference_energy_ev.unwrap());
    cfg.normalization[1..].fill(Parameter::fixed(0.));
    let m = CountsModel::new(&d, &c, &cfg).unwrap();
    let mut p: Vec<_> = m.parameters.iter().map(|p| p.initial).collect();
    let (o, s) = m.predict(&p).unwrap();
    p[m.norm_start] = 1.5;
    let (o2, s2) = m.predict(&p).unwrap();
    close(s2[0] / o2[0], 1.5 * s[0] / o[0], 1e-13);

    let mut d = data(200);
    d.excluded = Some((0..200).map(|i| !(110..130).contains(&i)).collect());
    let mut cfg = config();
    cfg.reference_energy_ev = Some(c.energy_scale.energy_ev(220.));
    cfg.normalization[2] = Parameter::fixed(-1.);
    let f = fit_counts(&d, &c, &cfg).unwrap();
    assert_eq!(f.degrees_of_freedom, 19);
}

#[test]
fn delta_bins_and_analytic_jacobian() {
    grid::moderator_zero_weight_nodes();
    let mut d = data(5);
    d.background = [
        Some(vec![0.0, 1.0, 2.0, 3.0, 1.0].into()),
        Some(vec![1.0, 2.0, 3.0, 2.0, 1.0].into()),
    ];
    let c = calibration();
    let mut cfg = config();
    cfg.background = [Parameter {
        initial: 0.,
        lower: -1.,
        upper: 1.,
    }; 5];
    let m = CountsModel::new(&d, &c, &cfg).unwrap();
    let mut p = m.fit_start();
    p[m.norm_start + 3..m.detector_start()].copy_from_slice(&[0.01, 0.02, 0.003, 0.04, 0.8]);
    let means = predict_counts_at_level(&d, &c, &cfg, &[100.; 5], 0).unwrap();
    let (o, s) = means.split_at(5);
    for k in 0..5 {
        close(o[k], 100.0 + d.background[0].as_ref().unwrap()[k], 1e-10);
        close(
            s[k],
            200.0 * (-0.2_f64).exp() + d.background[1].as_ref().unwrap()[k],
            1e-10,
        );
    }
    let jac = m.jacobian(&p).unwrap();
    let (o, s) = m.predict(&p).unwrap();
    let loss = |v: &[f64]| {
        let (mut open, sample) = m.predict(v).unwrap();
        open.extend(sample);
        crate::poisson::half_deviance(&d.observed(), &open).unwrap()
    };
    for i in (0..p.len()).filter(|&i| i != cfg.groups.len()) {
        let mut a = p.clone();
        let mut b = p.clone();
        let h = 1e-6;
        a[i] -= h;
        b[i] += h;
        let gradient = jac
            .iter()
            .zip(o.iter().chain(&s))
            .zip(d.observed())
            .map(|((row, mu), y)| row[i] * (1. - y.unwrap() as f64 / mu))
            .sum();
        close(gradient, (loss(&b) - loss(&a)) / (2. * h), 1e-6);
    }
}

#[test]
fn map_and_invalid_acquisitions() {
    let good = data(1);
    let mut zero = good.clone();
    zero.open.fill(0);
    zero.sample.fill(0);
    let c = calibration();
    let mut cfg = config();
    let cube = CountsCube {
        regions: vec![good.clone(), zero.clone()],
    };
    let calls = std::cell::RefCell::new(Vec::new());
    let out = map_counts(&cube, &c, &cfg, &|done, total| {
        calls.borrow_mut().push((done, total));
        done == total
    })
    .unwrap();
    assert_eq!(calls.into_inner(), [(0, 2), (1, 2), (2, 2)]);
    assert!(out.complete);
    assert!(out.fits[0].is_ok());
    assert_eq!(out.fits[1].as_ref().unwrap_err(), &CountsError::NoCounts);
    let mut bad = good.clone();
    bad.excluded = Some(vec![].into());
    assert!(matches!(
        fit_counts(&bad, &c, &cfg),
        Err(CountsError::InvalidInput(_))
    ));
    bad.bin_edges_us = Default::default();
    assert_eq!(
        fit_counts(&bad, &c, &cfg).unwrap_err(),
        CountsError::EdgesRequired
    );
    assert!(
        map_counts(
            &CountsCube {
                regions: vec![good.clone(), bad]
            },
            &c,
            &cfg,
            &|_, _| panic!()
        )
        .is_err()
    );
    let mut masked = data(8);
    masked.excluded = Some(vec![true; 8].into());
    let cube = CountsCube {
        regions: vec![masked, data(8), data(8)],
    };
    let map = map_counts(&cube, &c, &cfg, &|_, _| false).unwrap();
    assert_eq!(map.fits[0].as_ref().unwrap_err(), &CountsError::NoCounts);
    assert!(map.fits[1].as_ref().unwrap().expected_open.is_empty());
    let mut pixels = vec![data(8); 8];
    pixels[2].sample[1] = 1000;
    pixels[2].excluded = Some((0..8).map(|i| i == 1).collect());
    pixels[4].sample.fill(0);
    pixels[4].open.fill(0);
    let selected = [0, 2, 3, 4, 5, 6, 7];
    let visitor = CountsConfig {
        uniform_flux: true,
        ..cfg.clone()
    };
    let run = |threads, stop| {
        let mut results = Vec::new();
        visit_counts_pixels(
            selected.len(),
            &c,
            &visitor,
            &FitControl {
                threads: Some(threads),
                ..FitControl::new(cfg.max_iterations)
            },
            &|done, _| done == stop,
            |i| Ok::<_, CountsError>(&pixels[selected[i]]),
            |i, result| {
                results.push((
                    selected[i],
                    result.and_then(|(_, fit)| fit).map(|f| {
                        (
                            f.densities[0].to_bits(),
                            f.density_errors[0].map(f64::to_bits),
                            f.half_deviance.to_bits(),
                            f.degrees_of_freedom,
                            f.iterations,
                        )
                    }),
                ));
            },
        )
        .unwrap();
        results
    };
    for stop in [selected.len(), 5] {
        let serial = run(1, stop);
        assert_eq!(serial, run(3, stop));
        assert_eq!(serial.len(), stop);
        assert!(serial.iter().all(|(pixel, _)| *pixel != 1));
        assert_eq!(serial[3], (4, Err(CountsError::NoCounts)));
        assert_eq!(
            serial[1].1.as_ref().unwrap().3 + 1,
            serial[0].1.as_ref().unwrap().3
        );
    }
    let calls = std::cell::RefCell::new(vec![]);
    cfg.keep_map_spectra = true;
    let partial = map_counts(&cube, &c, &cfg, &|done, total| {
        calls.borrow_mut().push((done, total));
        done == 2
    })
    .unwrap();
    assert_eq!(calls.into_inner(), [(0, 3), (1, 3), (2, 3)]);
    assert!(!partial.complete);
    assert_eq!(partial.fits.len(), 2);
    assert_eq!(partial.fits[1].as_ref().unwrap().expected_sample.len(), 8);
    let cancelled = map_counts(&cube, &c, &cfg, &|_, _| true).unwrap();
    assert!(cancelled.fits.is_empty() && !cancelled.complete);

    let mut unident = config();
    unident.temperature = Parameter {
        initial: 300.0,
        lower: 1.0,
        upper: 600.0,
    };
    assert!(matches!(
        fit_counts(&good, &c, &unident),
        Err(CountsError::Unidentifiable(_))
    ));
}

fn resonance() -> CountsGroup {
    use nereids_endf::resonance::{LGroup, Resonance, ResonanceFormalism, ResonanceRange};
    let mut group = group(0.0);
    let isotope = Arc::make_mut(&mut group.members[0].0);
    isotope.smooth.clear();
    isotope.ranges.push(ResonanceRange {
        energy_low: 0.0001,
        energy_high: 1e6,
        resolved: true,
        formalism: ResonanceFormalism::SLBW,
        target_spin: 0.0,
        scattering_radius: 0.0,
        naps: 0,
        ap_table: None,
        rml: None,
        urr: None,
        r_external: vec![],
        l_groups: vec![LGroup {
            l: 0,
            awr: 55.0,
            apl: 0.0,
            qx: 0.0,
            lrx: 0,
            resonances: vec![Resonance {
                energy: 50.0,
                j: 0.5,
                gn: 0.15,
                gg: 0.8,
                gfa: 0.0,
                gfb: 0.0,
            }],
        }],
    });
    group.density.initial = 0.00015;
    group
}

#[test]
fn scipy_sloped_beam_and_reference_calibration() {
    let mut d = data(10);
    d.bin_edges_us = (97..=107).map(f64::from).collect();
    d.exposure_ratio = 1.3;
    let mut c = calibration();
    c.resolution = Resolution::Gaussian(GaussianParams::new(10.0, 0.6, 0.0, 0.7).unwrap());
    let mut cfg = config();
    cfg.groups = vec![resonance()];
    cfg.incident_flux = Some(
        (0..=680)
            .map(|i| {
                let t = 55. + 0.1 * f64::from(i);
                (t, (0.32 * (t - 102.)).exp())
            })
            .collect(),
    );
    cfg.nodes_per_bin = 4;
    let reference: Vec<(f64, f64)> = include_str!("model_tests/detector_counts.csv")
        .lines()
        .map(|line| {
            let (a, b) = line.split_once(',').unwrap();
            (a.parse().unwrap(), b.parse().unwrap())
        })
        .collect();
    let open: Vec<_> = reference.iter().map(|x| x.0).collect();
    let means = predict_counts_at_level(&d, &c, &cfg, &open, 0).unwrap();
    for (k, &(o, s)) in reference.iter().enumerate() {
        close(means[k], o, 2e-7);
        close(means[k + 10], s, 2e-7);
        d.open[k] = (o * 1e7).round() as u64;
        d.sample[k] = (s * 1e7).round() as u64;
    }
    let mut reference_group = cfg.groups[0].clone();
    reference_group.density = Parameter::fixed(0.00015);
    let r = Reference {
        composition: vec![reference_group],
        temperature_k: 0.0,
        t0_us: Parameter {
            initial: 0.04,
            lower: -0.3,
            upper: 0.3,
        },
        flight_path_m: Parameter::fixed(10.0),
        kernel: CalibrationKernel::Gaussian([
            Parameter::fixed(0.6),
            Parameter::fixed(0.0),
            Parameter::fixed(0.7),
        ]),
    };
    let (fitted, quality) = calibrate_counts(&d, &r, &cfg).unwrap();
    assert!(
        matches!(quality.statistic, nereids_physics::calibration::FitStatistic::Deviance(x) if x >= 0. && x.is_finite())
    );
    assert!(quality.degrees_of_freedom > 0 && quality.max_grid_shift.is_some());
    close(fitted.energy_scale.t0_us, 0.0, 2e-6);
    assert!(fitted.covariance[0][0].unwrap() > 0.0);
}

#[test]
fn thermal_jacobian_and_resonance_window() {
    grid::moderator_columns(255.64, 0.16, 12);
    let mut d = data(8);
    d.bin_edges_us = (98..=106).map(f64::from).collect();
    let mut cfg = config();
    cfg.groups = vec![resonance()];
    cfg.temperature = Parameter {
        initial: 400.0,
        lower: 10.0,
        upper: 1000.0,
    };
    let mut c = calibration();
    let model = CountsModel::new(&d, &c, &cfg).unwrap();
    let mut p: Vec<_> = model.parameters.iter().map(|p| p.initial).collect();
    let built = crate::model::SPECTRUM_BUILDS.get();
    let jac = model.jacobian(&p).unwrap();
    model.predict(&p).unwrap();
    assert_eq!(crate::model::SPECTRUM_BUILDS.get(), built + 1);
    p[1] -= 0.01;
    let (_, a) = model.predict(&p).unwrap();
    p[1] += 0.02;
    let (_, b) = model.predict(&p).unwrap();
    for ((&a, &b), row) in a.iter().zip(&b).zip(&jac[a.len()..]) {
        close(row[1], (b - a) / 0.02, 1e-10);
    }
    let time = c.energy_scale.tof_us(50.0);
    d.excluded = Some(
        d.bin_edges_us
            .windows(2)
            .map(|w| !(w[0]..w[1]).contains(&time))
            .collect(),
    );
    cfg.temperature = Parameter::fixed(0.0);
    cfg.groups[0].density = Parameter::fixed(0.00015);
    cfg.normalization[0] = Parameter {
        initial: 1.0,
        lower: 0.1,
        upper: 2.0,
    };
    assert!(matches!(
        fit_counts(&d, &c, &cfg),
        Err(CountsError::Unidentifiable(
            "normalization without an off-resonance bin"
        ))
    ));

    let mut d = data(1);
    d.bin_edges_us = [102., 102.5].into();
    d.exposure_ratio = 1.;
    let (o, s) = include_str!("model_tests/thermal_bin.csv")
        .trim()
        .split_once(',')
        .unwrap();
    d.open[0] = o.parse().unwrap();
    d.sample[0] = s.parse().unwrap();
    cfg.normalization[0] = Parameter::fixed(1.);
    cfg.temperature = Parameter {
        initial: 390.,
        lower: 250.,
        upper: 500.,
    };
    c.resolution = Resolution::Gaussian(GaussianParams::new(10., 0.04, 0., 0.).unwrap());
    let fit = fit_counts(&d, &c, &cfg).unwrap();
    close(fit.temperature_k, 400., 0.1);
    assert!(fit.temperature_error.unwrap() > 0.);
}

#[test]
fn pooled_rates_and_model_domains() {
    let mut cfg = config();
    let c = calibration();
    let mut isotope = group(0.);
    let table = Arc::make_mut(&mut isotope.members[0].0)
        .smooth
        .get_mut(&1)
        .unwrap();
    table.points = vec![(1., 0.1), (100., 10.)];
    cfg.groups = vec![isotope];
    let truth = [(1e6_f64, 0.03), (2e6, 0.55)];
    let mut regions = Vec::new();
    for (gain, density) in truth {
        let mut d = data(40);
        for i in 0..40 {
            let mut open = 0.;
            let mut sample = 0.;
            for j in 0..256 {
                let t = 100. + i as f64 + (j as f64 + 0.5) / 256.;
                let flux = gain * (0.02 * (t - 100.)).exp();
                open += flux / 256.;
                sample +=
                    d.exposure_ratio * flux * (-density * 0.1 * c.energy_scale.energy_ev(t)).exp()
                        / 256.;
            }
            d.open[i] = open.round() as u64;
            d.sample[i] = sample.round() as u64;
        }
        regions.push(d);
    }
    let first = regions[0].clone();
    regions[1].excluded = Some((0..40).map(|i| i == 0 || i == 17).collect());
    let map = map_counts(&CountsCube { regions }, &c, &cfg, &|_, _| false).unwrap();
    for (fit, (_, density)) in map.fits.into_iter().zip(truth) {
        let fit = fit.unwrap();
        close(fit.densities[0], density, fit.density_errors[0].unwrap());
    }
    cfg.nodes_per_bin = 0;
    assert!(matches!(
        fit_counts(&first, &c, &cfg),
        Err(CountsError::Grid(GridError::ZeroNodes))
    ));
    cfg.nodes_per_bin = 1;
    cfg.normalization[0] = Parameter::fixed(-1.0);
    assert!(matches!(
        fit_counts(&first, &c, &cfg),
        Err(CountsError::InvalidBin {
            arm: "sample",
            value: -1.0,
            ..
        })
    ));
    cfg.normalization[0] = Parameter::fixed(1.0);
    cfg.max_iterations = 0;
    assert!(matches!(
        fit_counts(&first, &c, &cfg),
        Err(CountsError::IterationLimit(stop)) if stop.iterations == 0
    ));
    let rd = Arc::make_mut(&mut cfg.groups[0].members[0].0);
    rd.awr = -1.0;
    assert!(matches!(
        fit_counts(&first, &c, &cfg),
        Err(CountsError::Physics(_))
    ));
}

mod grid;

#[test]
#[ignore = "slow: joint Doppler fit of 240 two-arm bins"]
fn pooled_temperature_region() {
    let (open, sample) = include_str!("model_tests/temperature_region.csv")
        .lines()
        .map(|line| {
            let (o, s) = line.split_once(',').unwrap();
            (o.parse::<u64>().unwrap(), s.parse::<u64>().unwrap())
        })
        .unzip();
    let data = CountsData {
        bin_edges_us: (0..=240).map(|i| 221.0 + 0.25 * f64::from(i)).collect(),
        open,
        sample,
        exposure_ratio: 1.0,
        ..Default::default()
    };
    let calibration = Calibration::new(
        EnergyScale {
            t0_us: 2.,
            flight_path_m: 25.,
        },
        Resolution::Gaussian(GaussianParams::new(25., 1., 0.01, 0.).unwrap()),
    );
    let groups = [(26, 56, 55., 48.), (9, 19, 19., 58.)]
        .into_iter()
        .map(|(z, a, awr, energy)| {
            let mut group = resonance();
            let iso = Arc::make_mut(&mut group.members[0].0);
            iso.isotope = Isotope::new(z, a).unwrap();
            iso.za = 1000 * z + a;
            iso.awr = awr;
            let range = &mut iso.ranges[0];
            range.energy_low = 1e-5;
            range.scattering_radius = 1e-5;
            range.naps = 1;
            range.l_groups[0].awr = awr;
            range.l_groups[0].resonances[0].energy = energy;
            group.density.initial = 0.001;
            group
        })
        .collect();
    let config = CountsConfig {
        groups,
        ..CountsConfig::new(Parameter {
            initial: 296.,
            lower: 1.,
            upper: f64::INFINITY,
        })
    };
    let fit = fit_counts(&data, &calibration, &config).unwrap();
    for ((n, error), truth) in fit
        .densities
        .iter()
        .zip(fit.density_errors)
        .zip([0.00025, 0.00045])
    {
        close(*n, truth, 3. * error.unwrap());
    }
    close(fit.temperature_k, 296., 3. * fit.temperature_error.unwrap());
}

#[test]
fn indistinguishable_densities_are_named() {
    let mut cfg = config();
    cfg.groups.push(cfg.groups[0].clone());
    let err = fit_counts(&data(5), &calibration(), &cfg).unwrap_err();
    let CountsError::UnidentifiableParameters(names) = err else {
        panic!("{err}")
    };
    for name in [
        "density group 1 (Z=26, A=56)",
        "density group 2 (Z=26, A=56)",
    ] {
        assert!(names.contains(name), "{names}");
    }
    assert!(!names.contains("beam"), "{names}");
}

#[test]
fn poisson_joint_geometry_calibration() {
    grid::translated_moderator_stencil();
    grid::moderator_columns(127.8, 0.5, 40);
    let mut d = data(30);
    d.bin_edges_us = (0..=30).map(|i| 50. + 4. * f64::from(i)).collect();
    d.exposure_ratio = 1.;
    let mut fixture = include_str!("model_tests/geometry_counts.csv").lines();
    let (se_t0, se_path) = fixture
        .next()
        .unwrap()
        .strip_prefix("# se_t0_us,se_flight_path_m=")
        .unwrap()
        .split_once(',')
        .unwrap();
    let se_t0: f64 = se_t0.parse().unwrap();
    let se_path: f64 = se_path.parse().unwrap();
    for (i, row) in fixture.enumerate() {
        let (o, s) = row.split_once(',').unwrap();
        d.open[i] = o.parse().unwrap();
        d.sample[i] = s.parse().unwrap();
    }
    let mut material = group(0.);
    Arc::make_mut(&mut material.members[0].0)
        .smooth
        .get_mut(&1)
        .unwrap()
        .points = vec![(1., 1.), (1000., 1000.)];
    material.density = Parameter::fixed(0.02);
    let r = Reference {
        composition: vec![material],
        temperature_k: 0.,
        t0_us: Parameter {
            initial: -1.,
            lower: -10.,
            upper: 10.,
        },
        flight_path_m: Parameter {
            initial: 10.,
            lower: 9.,
            upper: 11.,
        },
        kernel: CalibrationKernel::Gaussian([Parameter::fixed(0.); 3]),
    };
    let mut cfg = config();
    cfg.groups = r.composition.clone();
    cfg.groups[0].density = Parameter {
        initial: 0.017,
        lower: 0.,
        upper: 1.,
    };
    let known = Calibration::new(
        EnergyScale {
            t0_us: 1.7,
            flight_path_m: 9.75,
        },
        Resolution::Gaussian(GaussianParams::new(9.75, 0., 0., 0.).unwrap()),
    );
    let fit = fit_counts(&d, &known, &cfg).unwrap();
    let dof = fit.degrees_of_freedom as f64;
    close(fit.densities[0], 0.02, fit.density_errors[0].unwrap());
    close(2. * fit.half_deviance, dof, 3. * (2. * dof).sqrt());
    let built = crate::model::SPECTRUM_BUILDS.get();
    let (fitted, stats) = calibrate_counts(&d, &r, &config()).unwrap();
    assert_eq!(stats.threads_used, 1);
    use crate::calibrate::calibration_workers;
    for (limit, bins, columns, used) in [
        (4, 1023, 4, 1),
        (2, 1024, 4, 2),
        (4, 1024, 3, 3),
        (9, 1024, 5, 4),
    ] {
        assert_eq!(calibration_workers(Some(limit), bins, columns), used);
    }
    assert_eq!(
        crate::model::SPECTRUM_BUILDS.get() - built,
        stats.refinement_level + 2
    );
    assert_eq!(
        fitted.covariance_roles,
        [CalibrationRole::TimeZero, CalibrationRole::FlightPath]
    );
    let cov = &fitted.covariance;
    let (st, sl) = (cov[0][0].unwrap().sqrt(), cov[1][1].unwrap().sqrt());
    close(st, se_t0, 0.2 * se_t0);
    close(sl, se_path, 0.2 * se_path);
    close(fitted.energy_scale.t0_us, 1.7, 3. * st);
    close(fitted.energy_scale.flight_path_m, 9.75, 3. * sl);
    close(cov[0][1].unwrap() / (st * sl), -0.97, 0.04);
}

#[test]
fn sparse_pixel_density() {
    let pmf = |mean: f64, k: u64| (1..=k).fold((-mean).exp(), |mass, i| mass * mean / i as f64);
    let mut open = Vec::new();
    let mut sample = Vec::new();
    let (mut total, mut weight) = (0., 0.);
    for o in 0..=12 {
        for s in 0..=9 {
            let n = (512. * pmf(3., o) * pmf(1.5, s)).round() as usize;
            open.extend(std::iter::repeat_n(o, n));
            sample.extend(std::iter::repeat_n(s, n));
            if o * s > 0 {
                let t = s as f64 / o as f64;
                let w = n as f64 / (t * t * (1. / s as f64 + 1. / o as f64));
                total += w * t;
                weight += w;
            }
        }
    }
    let variance = |v: &[u64]| 0.25 / v.iter().sum::<u64>() as f64;
    let expected_se = (variance(&sample) + variance(&open)).sqrt();
    let d = CountsData {
        exposure_ratio: 1.,
        bin_edges_us: (0..=open.len()).map(|k| 100. + k as f64).collect(),
        open,
        sample,
        ..Default::default()
    };
    let map = map_counts(
        &CountsCube { regions: vec![d] },
        &calibration(),
        &config(),
        &|_, _| false,
    )
    .unwrap();
    let fit = map.fits[0].as_ref().unwrap();
    let truth = 0.5 * 2_f64.ln();
    let se = fit.density_errors[0].unwrap();
    close(fit.densities[0], truth, se);
    close(se, expected_se, 1e-8);
    assert!(-0.5 * (total / weight).ln() - truth > 5. * se);
}
