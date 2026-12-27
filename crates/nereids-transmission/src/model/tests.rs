mod baseline;
mod moderator;
use super::*;
use Parameter::{Fixed, Free};
use nereids_endf::resonance::{ResonanceData, Tab1};

fn material(points: Vec<(f64, f64)>) -> ResonanceData {
    crate::fixture::iron(55.419792158976, points)
}
fn layout() -> Layout {
    crate::fixture::layout(1., 8.)
}

fn times(e: &[f64]) -> Vec<f64> {
    e.iter()
        .map(|&e| EnergyScale::nominal(25.).tof_us(e))
        .collect()
}

#[test]
fn beer_lambert_group_and_baseline() {
    baseline::point_response();
    baseline::stop_shared_spectrum();
    let make = |s| material(vec![(0.1, s), (100., s)]);
    let a = make(2.);
    let b = make(6.);
    let avg = make(5.);
    let mut config = layout();
    config.normalization.coefficients = [Fixed(1.1), Fixed(0.1), Fixed(0.02)];
    config.background = [
        Fixed(0.03),
        Fixed(0.04),
        Fixed(-0.005),
        Fixed(0.01),
        Fixed(0.3),
    ];
    config.densities = vec![Free {
        start: 0.0,
        lower: -0.1,
        upper: 1.0,
    }];
    let e = [10., 8., 6.];
    let t = times(&e);
    let group =
        TransmissionModel::new(&t, &[vec![(&a, 0.25), (&b, 0.75)]], config.clone()).unwrap();
    let single = TransmissionModel::new(&t, &[vec![(&avg, 1.0)]], config).unwrap();
    for density in [-0.02, 0.2] {
        let y = group.predict(&[density]).unwrap();
        let other = single.predict(&[density]).unwrap();
        let jac = group.jacobian(&[density]).unwrap();
        for (i, &energy) in e.iter().enumerate() {
            let z = (energy / 8.).ln();
            let norm = 1.1 + 0.1 * z + 0.02 * z * z;
            let bg = 0.03 + 0.04 / energy.sqrt() - 0.005 * energy.sqrt()
                + 0.01 * (-0.3 / energy.sqrt()).exp();
            let direct = norm * (-5.0 * density).exp();
            assert!((y[i] - other[i]).abs() < 1e-14);
            assert!((y[i] - direct - bg).abs() < 1e-14);
            assert!((jac[i] + 5.0 * direct).abs() < 1e-14);
        }
    }
}

fn dip(energy: f64, center: f64, width: f64, depth: f64) -> f64 {
    depth * (-((energy - center) / width).powi(2)).exp()
}

#[test]
fn gaussian_line_quadrature() {
    let center = 10.;
    let timing = 0.02;
    let width = -timing * EnergyScale::nominal(25.).energy_slope(center);
    let energy: Vec<_> = (-160..=160)
        .map(|i| center + width * f64::from(i) / 40.)
        .collect();
    let m = material(
        (-400..=400)
            .map(|i| {
                let e = center + width * f64::from(i) / 40.;
                (e, -(-dip(e, center, width, 0.5)).ln_1p())
            })
            .collect(),
    );
    let mut l = layout();
    l.instrument = Instrument::Gaussian([Fixed(timing), Fixed(0.), Fixed(0.)]);
    let model = TransmissionModel::new(&times(&energy), &[vec![(&m, 1.)]], l).unwrap();
    let y = model.predict(&[1.]).unwrap();
    for (i, &e) in energy.iter().enumerate() {
        let kernel = -timing * EnergyScale::nominal(25.).energy_slope(e);
        let combined = width.hypot(kernel);
        let expected = 1. - dip(e, center, combined, 0.5 * width / combined);
        assert!((y[i] - expected).abs() < 5e-5);
    }
}

#[test]
fn derivative_consistency() {
    moderator::storage_objective();
    let m = material(vec![
        (0.01, 0.1),
        (6.8, 0.2),
        (7.04, 4.0),
        (7.2, 0.4),
        (9.0, 0.2),
        (100.0, 0.1),
    ]);
    let signed = |v| Free {
        start: v,
        lower: -100.,
        upper: 100.,
    };
    let positive = |v| Free {
        start: v,
        lower: 0.,
        upper: 1000.,
    };
    let mut l = layout();
    l.temperature_k = positive(300.);
    l.normalization.coefficients = [signed(1.), signed(0.1), signed(0.01)];
    l.background = [
        signed(0.01),
        signed(0.02),
        signed(0.03),
        signed(0.04),
        signed(0.5),
    ];
    l.instrument = Instrument::Gaussian([Fixed(0.5), Fixed(0.001), Fixed(0.05)]);
    let p: Vec<_> = l.free_parameters().iter().map(|e| e.1).collect();
    let t = times(&[7.22, 7.13, 7.08, 7.04, 7.01, 6.98, 6.9, 6.8]);
    let model = TransmissionModel::new(&t, &[vec![(&m, 1.)]], l).unwrap();
    let jac = model.jacobian(&p).unwrap();
    for (j, &v) in p.iter().enumerate() {
        let h = 2e-5 * v.abs().max(1e-2);
        let mut q = p.clone();
        q[j] += h;
        let hi = model.predict(&q).unwrap();
        q[j] -= 2. * h;
        let lo = model.predict(&q).unwrap();
        let mut amplitude = 0.0_f64;
        let mut max_error = 0.0_f64;
        for i in 0..t.len() {
            let expected = (hi[i] - lo[i]) / (2. * h);
            amplitude = amplitude.max(expected.abs());
            max_error = max_error.max((expected - jac[i * p.len() + j]).abs());
        }
        assert!(amplitude > 1e-7, "insensitive column {j}: {amplitude}");
        assert!(
            max_error < 5e-5 * amplitude,
            "column {j}: {max_error} for signal {amplitude}"
        );
    }
}

fn check_flight_times_and_width(direct_log: bool) {
    let scale = EnergyScale {
        flight_path_m: 25.05,
        t0_us: 0.7,
    };
    let timing = 1.7;
    let peaks = [(6.4, 0.06, 0.6), (10.3, 0.08, 0.55)];
    let transmission = |e: f64, kernel: f64| {
        let deficit: f64 = peaks
            .iter()
            .map(|&(c, w, a)| {
                let combined = f64::hypot(w, kernel);
                dip(e, c, combined, a * w / combined)
            })
            .sum();
        1.0 - deficit
    };
    let m = material(
        (0..=5700)
            .map(|i| {
                let e = 5.8 + f64::from(i) * 0.001;
                let depth = if direct_log {
                    -transmission(e, 0.).ln()
                } else {
                    let deficit: f64 = peaks.iter().map(|&(c, w, a)| dip(e, c, w, a)).sum();
                    -(-deficit).ln_1p()
                };
                (e, depth)
            })
            .collect(),
    );
    let energy: Vec<_> = (0..=340).map(|i| 6. + 0.014 * f64::from(i)).collect();
    let t = times(&energy);
    let y: Vec<_> = t
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let e = scale.energy_ev(t);
            let kernel = -timing * scale.energy_slope(e);
            Some(transmission(e, kernel) + 1e-4 * (1.2 * i as f64).sin())
        })
        .collect();
    let mut l = layout();
    l.densities = vec![Fixed(1.)];
    l.time_zero_us = Free {
        start: 0.5,
        lower: -10.,
        upper: 10.,
    };
    l.path_m = Free {
        start: 25.04,
        lower: 24.,
        upper: 26.,
    };
    l.instrument = Instrument::Gaussian([
        Free {
            start: 1.5,
            lower: 0.1,
            upper: 3.,
        },
        Fixed(0.),
        Fixed(0.),
    ]);
    let model = TransmissionModel::new(&t, &[vec![(&m, 1.)]], l).unwrap();
    assert!(matches!(
        model.predict(&[0.5, 26.1, 1.5]),
        Err(ModelError::OutsideBounds(name)) if name == "flight path"
    ));
    let fit = crate::lm::least_squares(
        &model,
        &y,
        &vec![1e-4; t.len()],
        &[0.5, 25.04, 1.5],
        &[(-10., 10.), (24., 26.), (0.1, 3.)],
    )
    .unwrap();
    eprintln!(
        "time fit {:?} chi-square {} iterations {}",
        fit.state.parameters, fit.state.chi_square, fit.state.iterations
    );
    for ((actual, expected), budget) in fit
        .state
        .parameters
        .iter()
        .zip([scale.t0_us, scale.flight_path_m, timing])
        .zip([0.1, 0.005, 0.15])
    {
        assert!((actual - expected).abs() < budget);
    }
}

#[test]
fn fitted_flight_times_and_width() {
    check_flight_times_and_width(false);
}

#[test]
fn fitted_flight_times_and_width_direct_log() {
    check_flight_times_and_width(true);
}

#[test]
fn rebound_kernel_delay() {
    use nereids_physics::resolution::TabulatedResolution;
    use std::sync::Arc;
    let path = 30.0;
    let scale = EnergyScale::nominal(path);
    let times: Vec<_> = (0..=40).map(|i| 100.0 + f64::from(i) * 0.1).collect();
    let points = (-501..=1001)
        .rev()
        .map(|i| {
            let t = 100. + 0.01 * f64::from(i);
            (scale.energy_ev(t), -(0.6 + 0.01 * (t - 100.)).ln())
        })
        .collect();
    let m = material(points);
    let mut l = layout();
    l.path_m = Free {
        start: 25.,
        lower: 20.,
        upper: 40.,
    };
    l.time_zero_us = Fixed(1.);
    l.densities = vec![Fixed(1.)];
    l.instrument = Instrument::Tabulated {
        base: Arc::new(
            TabulatedResolution::from_text("delay\n----\n1 0\n-1 0\n1 1\n3 0", 25.).unwrap(),
        ),
        reference_ev: 8.,
        width: [Fixed(1.), Fixed(0.)],
    };
    let model = TransmissionModel::new(&times, &[vec![(&m, 1.)]], l).unwrap();
    for (t, value) in times.iter().zip(model.predict(&[path]).unwrap()) {
        let expected = 0.6 + 0.01 * (t - 1. - 1. - 100.);
        assert!((value - expected).abs() < 1e-5, "{value} vs {expected}");
    }
}

#[test]
fn time_origin_stencil_at_bounds() {
    let m = material(vec![(0.01, 0.0), (20.0, 0.0)]);
    let mut l = layout();
    l.densities = vec![Fixed(1.)];
    l.background[2] = Fixed(1.);
    let (lower, upper) = (-1e-6, 2e-8);
    l.time_zero_us = Free {
        start: lower,
        lower,
        upper,
    };
    let t = times(&[5., 9.]);
    let model = TransmissionModel::new(&t, &[vec![(&m, 1.0)]], l).unwrap();
    for origin in [lower, upper] {
        let scale = EnergyScale {
            t0_us: origin,
            flight_path_m: 25.,
        };
        for (&time, d) in t.iter().zip(model.jacobian(&[origin]).unwrap()) {
            let e = scale.energy_ev(time);
            let expected = -scale.energy_slope(e) / (2. * e.sqrt());
            assert!((d / expected - 1.0).abs() < 5e-6);
        }
    }
    let ramp = material(vec![(1., 1.), (20., 20.)]);
    for index in [0, 1] {
        let mut l = layout();
        l.densities[0] = Fixed(0.1);
        let mut widths = [Fixed(0.); 3];
        widths[index] = Free {
            start: 0.,
            lower: 0.,
            upper: 2.,
        };
        l.instrument = Instrument::Gaussian(widths);
        let m =
            TransmissionModel::new(&times(&[9.99, 10., 10.01]), &[vec![(&ramp, 1.)]], l).unwrap();
        assert_eq!(m.jacobian(&[0.]).unwrap(), [0.; 3]);
    }
}

#[test]
fn moderator_rates_and_physical_path() {
    use crate::fit::{
        FitControl, Progress, TransmissionConfig, TransmissionCube, map_transmission_with_control,
    };
    use nereids_physics::resolution::ikeda_carpenter::SynthesisGrid;
    moderator::storage_column();
    let shape = [0.5, 1.0, 0.25, 0.4, 0., 0.];
    let instrument = Instrument::Moderator(nereids_physics::resolution::Moderator::new(
        SynthesisGrid {
            e_min_ev: 1.,
            e_max_ev: 9.,
            n_energies: 2,
            n_tau: 601,
        },
        shape.map(Fixed),
    ));
    let Resolution::IkedaCarpenter(kernel) = instrument.build(&shape, 30.).unwrap() else {
        panic!()
    };
    assert_eq!(kernel.flight_path_m(), 30.);
    assert_eq!(kernel.params().alpha.eval(4.), 2.);
    assert_eq!(kernel.params().r.eval(4.), 0.4);
    assert_eq!(kernel.params().beta, 0.25);
    let m = material(vec![(0.01, 2.0), (100.0, 2.0)]);
    let mut l = layout();
    l.instrument = instrument;
    let model =
        TransmissionModel::new(&times(&[4., 5., 6.]), &[vec![(&m, 1.0)]], l.clone()).unwrap();
    for y in model.predict(&[0.5]).unwrap() {
        assert!((y - (-1.0_f64).exp()).abs() < 1e-12);
    }
    let sigma = [0.1, f64::INFINITY, 0.1, 0.1, 0.1, 0.1, f64::INFINITY, 0.1];
    let cube = TransmissionCube {
        rows: 1,
        columns: 2,
        times_us: &[800., 802., 804., 806.],
        bin_edges_us: Some(&[799., 801., 803., 805., 807.]),
        incident_flux: None,
        excluded: None,
        transmission: &[0.8; 8],
        sigma: &sigma,
    };
    let builds = SPECTRUM_BUILDS.get();
    let map = map_transmission_with_control(
        &cube,
        &TransmissionConfig::new(&[vec![(&m, 1.)]], l.clone()),
        &Progress {
            cancel: &|_, _| false,
        },
        None,
        &FitControl {
            threads: Some(1),
            ..FitControl::new(50)
        },
    )
    .unwrap();
    assert_eq!(SPECTRUM_BUILDS.get() - builds, 2);
    for (fit, errors) in map.pixels.iter().zip(sigma.chunks(4)) {
        for (&value, &error) in fit.as_ref().unwrap().predicted.iter().zip(errors) {
            assert_eq!(value.is_nan(), error.is_infinite());
            assert!(value.is_nan() || (value - 0.8).abs() < 1e-10);
        }
    }
    let intercept = -0.5 + 1e-6;
    for upper in [1., intercept] {
        let Instrument::Moderator(pulse) = &mut l.instrument else {
            panic!()
        };
        pulse.shape[1] = Free {
            start: intercept,
            lower: -1.,
            upper,
        };
        let binned = TransmissionModel::at_level(
            &[800., 802.],
            &[vec![(&m, 1.)]],
            l.clone(),
            0,
            Some(&[799., 801., 803.]),
            None,
        )
        .unwrap();
        for row in binned
            .jacobian(&[0.5, intercept])
            .unwrap()
            .as_chunks::<2>()
            .0
        {
            assert!(row[1].abs() < 1e-8);
        }
    }
    l.path_m = Fixed(0.);
    for width in [
        Fixed(1.),
        Free {
            start: 1.,
            lower: 0.,
            upper: 2.,
        },
    ] {
        l.instrument = Instrument::Gaussian([width, Fixed(0.), Fixed(0.)]);
        assert!(matches!(
            TransmissionModel::new(&times(&[4., 5.]), &[vec![(&m, 1.0)]], l.clone()),
            Err(ModelError::OutsideBounds(name)) if name == "flight path"
        ));
    }
}

fn storage_fixture(mut limited: ResonanceData) -> (ResonanceData, Vec<f64>, Vec<f64>) {
    limited.smooth.clear();
    limited.ranges[0].energy_high = 2500.;
    limited.ranges[0].l_groups[0].resonances.truncate(1);
    limited.ranges[0].l_groups[0].resonances[0].energy = 195.;
    let early: Vec<_> = (0..=12).map(|i| 127.8 + f64::from(i) * 0.16).collect();
    let mid: Vec<_> = early.windows(2).map(|w| w[0].midpoint(w[1])).collect();
    (limited, mid, early)
}

#[test]
fn gaussian_geometry_columns() {
    use nereids_physics::resolution::TabulatedResolution;
    let mut tungsten = nereids_endf::parser::parse_endf(include_str!(
        "../../../../tests/data/rml/W-182-lrf3.endf"
    ))
    .unwrap();
    let remote: Vec<_> = (0..2000).map(|i| (100_000. + f64::from(i), 0.01)).collect();
    tungsten.smooth.insert(
        1,
        Tab1 {
            boundaries: vec![remote.len()],
            interp_codes: vec![2],
            points: remote,
        },
    );
    let mut remote_level = tungsten.ranges[0].l_groups[0].resonances[0].clone();
    remote_level.energy = 80000.;
    tungsten.ranges[0].l_groups[0].resonances.push(remote_level);
    let centre = EnergyScale::nominal(25.).tof_us(21.05962);
    let edges: Vec<_> = (0..=12)
        .map(|i| centre + (f64::from(i) - 6.) * 0.16)
        .collect();
    let centres: Vec<_> = edges.windows(2).map(|p| p[0].midpoint(p[1])).collect();
    let mut layout_w = layout();
    layout_w.densities[0] = Fixed(0.0001);
    layout_w.time_zero_us = Free {
        start: 0.,
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
    };
    layout_w.path_m = Free {
        start: 25.,
        lower: 0.,
        upper: f64::INFINITY,
    };
    layout_w.instrument = Instrument::Gaussian([
        Free {
            start: 0.1,
            lower: 0.05,
            upper: 0.2,
        },
        Fixed(0.),
        Fixed(0.),
    ]);
    layout_w.temperature_k = Free {
        start: 300.,
        lower: 77.,
        upper: 1000.,
    };
    let tabulated =
        TabulatedResolution::from_text("delay\n----\n1 0\n-1 0\n1 1\n3 0", 25.).unwrap();
    let moderator = Instrument::Moderator(nereids_physics::resolution::Moderator::new(
        nereids_physics::resolution::ikeda_carpenter::SynthesisGrid {
            e_min_ev: 1.,
            e_max_ev: 100.,
            n_energies: 2,
            n_tau: 32,
        },
        [0., 1.5, 0.35, 0.1, 0., 0.].map(Fixed),
    ));
    let decay = Instrument::Gaussian([
        Fixed(0.),
        Fixed(0.),
        Free {
            start: 0.12,
            lower: 0.,
            upper: 20.,
        },
    ]);
    let compare_direct = |model: &TransmissionModel<'_>,
                          p: &[f64],
                          material: &ResonanceData,
                          times: &[f64],
                          edges: Option<&[f64]>| {
        let full = model.expand(p).unwrap();
        let v = Values::new(&full, 1);
        let mut direct = model.layout.clone();
        direct.path_m = Fixed(v.scale.flight_path_m);
        direct.time_zero_us = Fixed(v.scale.t0_us);
        direct.instrument = Instrument::Fixed(
            direct
                .instrument
                .build(v.widths, v.scale.flight_path_m)
                .unwrap(),
        );
        let fixed =
            TransmissionModel::at_level(times, &[vec![(material, 1.)]], direct, 0, edges, None)
                .unwrap();
        let expected = fixed.predict(&[v.temperature]).unwrap();
        let actual = model.predict(p).unwrap();
        assert_eq!(expected.len(), actual.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() <= 1e-6, "lazy {a} vs direct {b}");
        }
    };
    for (instrument, binned) in [
        (
            Instrument::Fixed(Resolution::Tabulated(Arc::new(tabulated.clone()))),
            false,
        ),
        (
            Instrument::Tabulated {
                base: Arc::new(tabulated),
                reference_ev: 20.,
                width: [Fixed(1.), Fixed(0.)],
            },
            true,
        ),
        (moderator, true),
        (decay, true),
    ] {
        let mut config = layout_w.clone();
        config.instrument = instrument;
        let model = TransmissionModel::at_level(
            &centres,
            &[vec![(&tungsten, 1.)]],
            config,
            0,
            binned.then_some(edges.as_slice()),
            None,
        )
        .unwrap();
        let p = model
            .columns
            .iter()
            .map(|c| model.start[c.index])
            .collect::<Vec<_>>();
        compare_direct(
            &model,
            &p,
            &tungsten,
            &centres,
            binned.then_some(edges.as_slice()),
        );
    }
    let (limited, mid, early) = storage_fixture(tungsten.clone());
    let mut decaying = layout_w.clone();
    decaying.instrument = Instrument::Gaussian([
        Fixed(0.12),
        Fixed(0.),
        Free {
            start: 2.4,
            lower: 2.,
            upper: 3.,
        },
    ]);
    let model = TransmissionModel::at_level(
        &mid,
        &[vec![(&limited, 1.)]],
        decaying,
        0,
        Some(&early),
        None,
    )
    .unwrap();
    let Sampling::Bins(bins) = model
        .geometry(&Values::new(&model.start, 1), None, &[])
        .unwrap()
        .sampling
    else {
        unreachable!()
    };
    assert!(bins.source_energies.iter().any(|&e| e > 2514.));
    compare_direct(&model, &[300., 0., 25., 2.4], &limited, &mid, Some(&early));
    let built = SPECTRUM_BUILDS.get();
    let warm = TransmissionModel::at_level(
        &centres,
        &[vec![(&tungsten, 1.)]],
        layout_w,
        0,
        Some(&edges),
        None,
    )
    .unwrap();
    let original = [300., 0.01, 25.01, 0.11];
    let first = warm.predict(&original).unwrap();
    warm.predict(&[300., 0.01, 29., 0.11]).unwrap();
    assert_eq!(warm.predict(&original).unwrap(), first);
    warm.jacobian(&[300., 0.01, 25.01, 0.11]).unwrap();
    assert_eq!(SPECTRUM_BUILDS.get(), built + 1);
    warm.predict(&[301., 0.01, 25.01, 0.11]).unwrap();
    assert_eq!(SPECTRUM_BUILDS.get(), built + 2);
    assert_eq!(warm.predict(&original).unwrap(), first);
    assert_eq!(SPECTRUM_BUILDS.get(), built + 3);
    let center = 10.;
    let width = 0.025;

    let path = 25.;
    let scale = EnergyScale::nominal(path);
    let low = center - 0.5 * width;
    let timing = 70. * (width / 20.) * scale.tof_us(low) / (14. * low);
    let length_width = 0.6 * timing * path / scale.tof_us(low);
    let timing = timing * 0.8;
    let m = material(
        (-1500..=1500)
            .map(|i| {
                let e = center + f64::from(i) * width / 100.;
                (e, -(-dip(e, center, width, 0.5)).ln_1p())
            })
            .collect(),
    );
    let free = |x| Free {
        start: x,
        lower: x - 0.5,
        upper: x + 0.5,
    };
    let mut l = layout();
    l.densities[0] = Fixed(1.);
    l.time_zero_us = free(0.);
    l.path_m = free(path);
    l.instrument = Instrument::Gaussian([
        free(timing),
        Parameter::density(length_width),
        Parameter::density(0.),
    ]);
    let t = times(
        &(-10..=60)
            .map(|i| center + width * f64::from(i) / 20.)
            .collect::<Vec<_>>(),
    );
    let model = TransmissionModel::new(&t, &[vec![(&m, 1.)]], l).unwrap();
    let p = [0., path, timing, length_width, 0.];
    let jac = model.jacobian(&p).unwrap();
    for (i, &t) in t.iter().enumerate() {
        let e = scale.energy_ev(t);
        let path_time = t * length_width / path;
        let time_width = timing.hypot(path_time);
        let path_fraction = (path_time / time_width).powi(2);
        let gamma_sq = 1. / (1. - (path * 1e6 / (299_792_458. * t)).powi(2));
        let rate = -scale.energy_slope(e);
        let k = rate * time_width;
        let variance = width * width + k * k;
        let deficit = dip(e, center, variance.sqrt(), 0.5 * width / variance.sqrt());
        let slope = 2. * (e - center) / variance;
        let broadening = k / variance * (1. - 2. * (e - center).powi(2) / variance);
        let expected = [
            deficit * (slope * rate + broadening * (3. * gamma_sq - path_fraction) * k / t),
            deficit
                * (slope * rate * t / path
                    + broadening * (3. * gamma_sq - 1. - path_fraction) * k / path),
            deficit * broadening * k * timing / time_width.powi(2),
            deficit * broadening * k * path_fraction / length_width,
            0.,
        ];
        for (j, reference) in expected.into_iter().enumerate() {
            let tolerance = [0.001, 0.02, 0.001, 0.02, 0.001][j];
            assert!(
                (jac[p.len() * i + j] - reference).abs() < tolerance,
                "{i} {j}: {} vs {reference}",
                jac[p.len() * i + j]
            );
        }
    }
    let m = material(vec![(0.01, 0.0001), (1e5, 1000.)]);
    let mut layout = layout();
    let parameters = [0., 25., 0.45, 0.18, 0.4];
    layout.densities[0] = Fixed(1.);
    layout.time_zero_us = free(parameters[0]);
    layout.path_m = free(parameters[1]);
    layout.instrument =
        Instrument::Gaussian([parameters[2], parameters[3], parameters[4]].map(Parameter::density));
    let edges = [102., 103., 104.5];
    let bins = [102.5, 103.75];
    let models = [1, 2].map(|level| {
        TransmissionModel::at_level(
            &bins,
            &[vec![(&m, 1.)]],
            layout.clone(),
            level,
            Some(&edges),
            None,
        )
        .unwrap()
    });
    let prepared = SPECTRUM_BUILDS.get();
    models[1].predict(&parameters).unwrap();
    let jac = models[1].jacobian(&parameters).unwrap();
    assert_eq!(SPECTRUM_BUILDS.get(), prepared);
    for j in 0..5 {
        let h = 1e-4 * parameters[j].abs().max(1.);
        let mut left = parameters;
        let mut right = parameters;
        left[j] -= h;
        right[j] += h;
        let differences = models.each_ref().map(|model| {
            let lo = model.predict(&left).unwrap();
            let hi = model.predict(&right).unwrap();
            lo.iter()
                .zip(hi)
                .map(|(a, b)| (b - a) / (2. * h))
                .collect::<Vec<_>>()
        });
        for i in 0..bins.len() {
            let reference = differences[1][i];
            assert!(
                (reference - differences[0][i]).abs() < 1e-6 * reference.abs(),
                "grid {i} {j} {differences:?}"
            );
            assert!(
                (jac[i * 5 + j] - reference).abs() < 1e-4 * reference.abs(),
                "bin {i} column {j}: {} vs {reference}",
                jac[i * 5 + j]
            );
        }
    }
    use crate::fit::{
        Reference, TransmissionConfig, TransmissionData, calibrate_transmission,
        predict_sampled_transmission,
    };
    layout.instrument = Instrument::Gaussian([Fixed(1.), Fixed(0.), Fixed(3.)]);
    let edges = [83., 84., 85., 86., 87.];
    let times = [83.5, 84.5, 85.5, 86.5];
    let cfg = TransmissionConfig {
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&m, 1.)]],
        layout,
    };
    let y = predict_sampled_transmission(&times, Some(&edges), None, &cfg).unwrap();
    let data = TransmissionData {
        times_us: &times,
        bin_edges_us: Some(&edges),
        transmission: &y,
        sigma: &[1e-3; 4],
        incident_flux: None,
        excluded: None,
    };
    let (cal, _) = calibrate_transmission(
        &data,
        &Reference {
            densities: &[1.],
            temperature_k: 0.,
        },
        &cfg,
    )
    .unwrap();
    assert!(cal.energy_scale.t0_us.abs() < 1e-8);
    assert!((cal.energy_scale.flight_path_m - 25.).abs() < 1e-8);
}
