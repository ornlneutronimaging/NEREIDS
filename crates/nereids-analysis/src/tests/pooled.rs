use super::*;
use ndarray::Array3;
use nereids_core::records::RegionNuisance;

pub(super) fn check(isotopes: &Isotopes, mut settings: FitSettings, counts: FitSettings) {
    projection_warnings(isotopes, counts);
    let cube = |bins: [[f64; 4]; 6]| {
        Arc::new(Array3::from_shape_fn((6, 2, 2), |(i, y, x)| {
            bins[i][2 * y + x]
        }))
    };
    let mut data = Dataset {
        axis: Axis {
            values: vec![400., 410., 420., 430., 440., 450., 460.],
            unit: TofMicroseconds,
            kind: BinEdges,
        },
        geometry: Geometry {
            time_zero_us: Some(0.),
            flight_path_m: Some(10.),
        },
        measurement: Measurement::Counts {
            sample: cube([
                [3., 5., 4., 100.],
                [6., 9., 2., 100.],
                [7., 7., 7., 100.],
                [1., 0., 2., 100.],
                [0., 0., 0., 100.],
                [5., 5., 5., 100.],
            ]),
            open_beam: cube([
                [4., 6., 0., 1.],
                [5., 7., 3., 1.],
                [9., 9., 9., 1.],
                [0., 0., 0., 1.],
                [2., 3., 4., 1.],
                [8., 8., 8., 1.],
            ]),
            exposure: Exposure::Override(2.),
        },
        incident_flux: None,
        endf_library: None,
        detected_count: 0,
        pixel_mask: None,
    };
    settings.spectrum.groups[0].density = Param::Fixed(0.);
    settings.spectrum.temperature = Some(Param::Fixed(0.));
    settings.spectrum.normalization[0] = Param::Free {
        bound_source: crate::BoundSource::User,
        start: 1.,
        lower: Some(1e-6),
        upper: Some(100.),
    };
    settings.spectrum.excluded = vec![false, false, true, false, false, false];
    settings.region_nuisance = Some(RegionNuisance {
        included: ndarray::arr2(&[[true, true], [true, false]]),
        normalization: true,
        background: false,
        temperature: false,
    });
    let mut omitted = Array3::from_elem((6, 2, 2), false);
    omitted[(1, 0, 1)] = true;
    for (y, x) in [(0, 0), (0, 1), (1, 0)] {
        omitted[(5, y, x)] = true;
    }
    let mask = Array2::from_elem((2, 2), true);
    assert!(matches!(
        map_with_region(&data, &mask, isotopes, &settings, None, &|_, _, _| false, Some(&omitted)),
        Err(AnalysisError::Input(message)) if message.to_string().contains("counts likelihood")
    ));
    let t0: f64 = (3. + 5. + 4.) / (2. * (4. + 6. + 0.));
    let t1: f64 = (6. + 2.) / (2. * (5. + 3.));
    let w0 = 1. / (t0 * t0 * (1. / 12. + 1. / 10.));
    let w1 = 1. / (t1 * t1 * (1. / 8. + 1. / 8.));
    let w4 = (2_f64 * (2. + 3. + 4.)).powi(2) / 0.5;
    data.measurement = Measurement::Transmission {
        values: cube([[t0; 4], [t1; 4], [1.; 4], [1.; 4], [0.; 4], [1.; 4]]),
        uncertainty: Uncertainty::Supplied(cube([
            [(3. / w0).sqrt(); 4],
            [(2. / w1).sqrt(); 4],
            [1.; 4],
            [f64::INFINITY; 4],
            [(3. / w4).sqrt(); 4],
            [1.; 4],
        ])),
    };
    let (_, regional) = map_with_region(
        &data,
        &mask,
        isotopes,
        &settings,
        None,
        &|_, _, _| false,
        Some(&omitted),
    )
    .unwrap();
    let fit = regional.fit.unwrap();
    let norm = fit
        .estimates
        .iter()
        .find(|e| e.name == "normalization coefficient 1")
        .unwrap();

    let weight = w0 + w1 + w4;
    let mean = (t0 * w0 + t1 * w1) / weight;
    let error = 1. / weight.sqrt();
    assert!((mean - 0.025165090130287344).abs() < 1e-15);
    assert!((error - 0.038372196788125125).abs() < 1e-15);
    assert!((norm.value - mean).abs() < 1e-12, "{}", norm.value);
    assert!((norm.standard_error.unwrap() - error).abs() < 1e-12);
    for (bin, expected) in [Some(t0), Some(t1), None, None, Some(0.), None]
        .into_iter()
        .enumerate()
    {
        let observed = fit.residuals.values[bin].map(|r| fit.predicted[bin] + r);
        assert_eq!(observed, expected);
    }

    data.measurement = Measurement::Transmission {
        values: cube([[0.6; 4]; 6]),
        uncertainty: Uncertainty::Supplied(cube([[0.2; 4]; 6])),
    };
    for two in [false, true] {
        let included = ndarray::arr2(&[[true, two], [false, false]]);
        let spec = spectrum(&data, &Selection::Map(included.clone())).unwrap();
        assert_eq!(spec.region_warning.is_some(), two);
        settings.region_nuisance.as_mut().unwrap().included = included;
        let (map, regional) = map_with_region(
            &data,
            &mask,
            isotopes,
            &settings,
            None,
            &|_, _, _| false,
            None,
        )
        .unwrap();
        assert_eq!(regional.fit.unwrap().region_warning.is_some(), two);
        assert_eq!(map.region_warning.is_some(), two);
    }
}

pub(super) fn light_time(d: &Dataset, isotopes: &Isotopes, t: &FitSettings, c: &FitSettings) {
    let measured = |first| {
        let mut values = Array3::from_elem((16, 1, 1), 0.5);
        values[[0, 0, 0]] = first;
        Measurement::Transmission {
            values: Arc::new(values),
            uncertainty: Uncertainty::Supplied(Arc::new(Array3::from_elem((16, 1, 1), 0.01))),
        }
    };
    let mut shifted = d.clone();
    shifted.measurement = measured(0.5);
    shifted.geometry = Geometry {
        time_zero_us: Some(0.),
        flight_path_m: Some(25.),
    };
    shifted.axis.values[0] = 0.086;
    let mut cal = nereids_physics::calibration::Calibration::new(
        nereids_core::units::EnergyScale::nominal(25.),
        calibration::gaussian(25., 0., 0.).unwrap(),
    );
    cal.energy_scale.t0_us = 0.005;
    let mut settings = t.clone();
    settings.instrument = None;
    let result = fit(
        &shifted,
        &Selection::Pixel(0, 0),
        isotopes,
        &settings,
        Some(&cal),
        &|_, _, _| false,
    )
    .unwrap();
    let p = &result.provenance;
    let plotted = result_energies(p).unwrap();
    assert!(plotted[0].is_nan() && result.residuals.values[0].is_none());
    let time = p.axis.values[1].midpoint(p.axis.values[2]);
    assert_eq!(plotted[1], cal.energy_scale.energy_ev(time));

    let mut d = d.clone();
    let limit =
        d.geometry.time_zero_us.unwrap() + d.geometry.flight_path_m.unwrap() * 1e6 / 299_792_458.;
    d.axis.values[..3].copy_from_slice(&[-1., 0., limit]);
    let energies = display_energies(&d.axis, energy_scale(d.geometry, true).unwrap()).unwrap();
    assert!(energies[..3].iter().all(|x| x.is_nan()) && energies[3].is_finite());
    let Measurement::Counts { sample, .. } = &mut d.measurement else {
        unreachable!()
    };
    Arc::make_mut(sample)[[0, 0, 0]] = f64::NAN;
    let mut transmission = d.clone();
    transmission.measurement = measured(f64::NAN);
    for (d, settings) in [(&transmission, t), (&d, c)] {
        let mut s = settings.clone();
        let run = |s: &FitSettings| {
            fit(d, &Selection::Pixel(0, 0), isotopes, s, None, &|_, _, _| {
                false
            })
            .unwrap()
        };
        for window in [None, Some((0.01, 100.))] {
            s.spectrum.energy_range_ev = window;
            s.spectrum.excluded.clear();
            let result = run(&s);
            assert!(
                result
                    .provenance
                    .light_time_note
                    .as_deref()
                    .unwrap()
                    .contains("3 detector bins")
            );
            if window.is_none() {
                let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../apps/gui/tests/data/single-pixel.h5");
                let mut project = load_project(&fixture).unwrap();
                project.measured_edges_us = Some(d.axis.values.clone());
                project.reports.fit = Some(Arc::new(result.clone()));
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("early.h5");
                nereids_io::project::save_project(&path, &project).unwrap();
                let saved = load_project(&path).unwrap().reports.fit.unwrap();
                if let Some(arms) = &saved.counts {
                    assert!(arms.sample.is_empty() && arms.open.is_empty());
                }
                assert_eq!(
                    saved.provenance.light_time_note,
                    result.provenance.light_time_note
                );
            }
            assert!(result.residuals.values[..3].iter().all(Option::is_none));
            assert!(result.residuals.values[3].is_some());
            assert!((result.estimates[0].value - 2_f64.ln()).abs() < 1e-10);
            s.spectrum.excluded = (0..16).map(|i| i < 3).collect();
            let masked = run(&s);
            assert!(masked.provenance.light_time_note.is_none());
            s.spectrum.excluded[..3].copy_from_slice(&[false, true, false]);
            let partial = run(&s);
            assert!(
                partial
                    .provenance
                    .light_time_note
                    .as_deref()
                    .unwrap()
                    .ends_with("indices 0, 2.")
            );
            assert_eq!(result.estimates[0].value, masked.estimates[0].value);
        }
    }
}

pub(super) fn pixel_reference(d: &Dataset, isotopes: &Isotopes, t: &FitSettings, c: &FitSettings) {
    let progress = |_: usize, _: usize, _: Option<f64>| false;
    let mut s = c.clone();
    s.spectrum.reference_ev = None;
    s.spectrum.normalization[1] = Param::Fixed(0.05);
    let counts = map(
        d,
        &Array2::from_elem((1, 1), true),
        isotopes,
        &s,
        None,
        &progress,
    )
    .unwrap();
    let mut mask = [false; 16];
    mask[0] = true;
    let a = predict_pixel(d, isotopes, &counts, 0, 0).unwrap();
    let b =
        predict_pixel_with_exclusions(Some(d), isotopes, &counts, 0, 0, Some(&mask), None).unwrap();
    assert!(b.residuals.values[0].is_none());
    assert_eq!(&a.predicted[1..], &b.predicted[1..]);
    let mut data = d.clone();
    let mut sigma = Array3::from_elem((16, 1, 2), 0.01);
    sigma[[0, 0, 0]] = f64::INFINITY;
    data.measurement = Measurement::Transmission {
        values: Arc::new(Array3::from_elem((16, 1, 2), 0.5)),
        uncertainty: Uncertainty::Supplied(Arc::new(sigma)),
    };
    let mut s = t.clone();
    s.spectrum.reference_ev = None;
    s.spectrum.normalization[1] = Param::Fixed(0.05);
    let mapped = map(
        &data,
        &Array2::from_elem((1, 2), true),
        isotopes,
        &s,
        None,
        &progress,
    )
    .unwrap();
    let pixel = predict_pixel(&data, isotopes, &mapped, 0, 0).unwrap();
    let single = fit(
        &data,
        &Selection::Pixel(0, 0),
        isotopes,
        &s,
        None,
        &progress,
    )
    .unwrap();
    let energy = |time: f64| {
        let beta = 10e6 / (299792458. * time);
        let gamma_inv = (1. - beta * beta).sqrt();
        939565420.52 * beta * beta / (gamma_inv * (1. + gamma_inv))
    };
    let midpoint = (energy(405.) * energy(555.)).sqrt();
    assert!((single.reference_energy_ev / midpoint - 1.).abs() < 1e-8);
    assert_eq!(single.reference_energy_ev, mapped.reference_ev[[0, 1]]);
    assert_eq!(single.reference_energy_ev, pixel.reference_energy_ev);
    assert!(single.predicted[0].is_nan() && pixel.predicted[0].is_nan());
    assert_eq!(&single.predicted[1..], &pixel.predicted[1..]);
}

fn projection_warnings(isotopes: &Isotopes, mut settings: FitSettings) {
    use std::cell::Cell;
    thread_local! {
        static EVENTS: Cell<(usize, f64)> = const { Cell::new((0, 0.)) };
    }
    struct Warnings;
    impl log::Log for Warnings {
        fn enabled(&self, meta: &log::Metadata) -> bool {
            meta.level() == log::Level::Warn
        }
        fn log(&self, record: &log::Record) {
            let message = record.args().to_string();
            if let Some((_, end)) = message.split_once("projected score bound of ") {
                let bound = end.split_whitespace().next().unwrap().parse().unwrap();
                let (n, max) = EVENTS.get();
                EVENTS.set((n + 1, max.max(bound)));
            }
        }
        fn flush(&self) {}
    }
    log::set_logger(&Warnings).unwrap();
    log::set_max_level(log::LevelFilter::Warn);
    settings.threads = Some(1);
    settings.spectrum.groups[0].density = Param::Fixed(0.);
    settings.spectrum.temperature = Some(Param::Fixed(0.));
    settings.spectrum.normalization[0] = Param::Free {
        bound_source: crate::BoundSource::User,
        start: 1.,
        lower: Some(1e-6),
        upper: Some(100.),
    };
    let counts = |bins: [f64; 2]| {
        Arc::new(Array3::from_shape_fn((2, 5, 5), |(i, y, x)| {
            bins[i] * if (y, x) == (0, 0) { 2. } else { 1. }
        }))
    };
    let data = Dataset {
        axis: Axis {
            values: vec![100., 101., 102.],
            unit: TofMicroseconds,
            kind: BinEdges,
        },
        geometry: Geometry {
            time_zero_us: Some(0.),
            flight_path_m: Some(10.),
        },
        measurement: Measurement::Counts {
            sample: counts([500_000_000., 1_500_000_016.]),
            open_beam: counts([1_000_000_000.; 2]),
            exposure: Exposure::Override(1.),
        },
        ..transmission()
    };
    let mask = Array2::from_elem((5, 5), true);
    let mapped = map(&data, &mask, isotopes, &settings, None, &|_, _, _| false).unwrap();
    assert_eq!(mapped.provenance.thickness.pixels, 25);
    assert!(mapped.termination.iter().all(|&code| code == ROUNDOFF_CODE));
    let (n, maximum) = EVENTS.get();
    assert_eq!(n, 25);
    let open = 2e9_f64;
    let half_deviance: f64 = [1e9, 3_000_000_032.]
        .map(|sample| {
            let expected = (sample + open) / 2.;
            sample * (sample / expected).ln() + open * (open / expected).ln()
        })
        .iter()
        .sum();
    let bound = (128. * f64::EPSILON * half_deviance).sqrt();
    assert!((maximum / bound - 1.).abs() < 5e-4);
    fit(
        &data,
        &Selection::Map(mask),
        isotopes,
        &settings,
        None,
        &|_, _, _| false,
    )
    .unwrap();
    let (n, pooled) = EVENTS.get();
    assert_eq!(n, 26);
    assert!((pooled / (bound * 13_f64.sqrt()) - 1.).abs() < 5e-4);
}

pub(super) fn saved_scores(fixture: &std::path::Path, fit: &FitReport, dir: &std::path::Path) {
    use nereids_io::project::{read_project_review, save_project};
    let mut data = load_project(fixture).unwrap();
    let file = dir.join("score.h5");
    data.reports.fit = Some(Arc::new(fit.clone()));
    save_project(&file, &data).unwrap();
    let mut bad = fit.clone();
    let s = Arc::make_mut(bad.counts.as_mut().unwrap())
        .sensitivity
        .as_mut()
        .unwrap();
    assert!(s.consistent(&fit.estimates, &fit.covariance_names, fit.predicted.len()));
    let mut broken = s.clone();
    broken.pairs[1] = s.bins;
    assert!(!broken.consistent(&fit.estimates, &fit.covariance_names, fit.predicted.len()));
    broken = s.clone();
    broken.targets.pop();
    assert!(!broken.consistent(&fit.estimates, &fit.covariance_names, fit.predicted.len()));
    s.targets[0].robust_se = Some(-1.);
    data.reports.fit = Some(Arc::new(bad));
    assert!(save_project(&dir.join("invalid.h5"), &data).is_err());
    {
        let h = hdf5::File::open_rw(&file).unwrap();
        let group = h.group("results/fit_report/counts/sensitivity").unwrap();
        for field in ["excluded", "software", "method", "cautions"] {
            group.unlink(field).unwrap();
        }
    }
    let old = load_project(&file).unwrap().reports.fit.unwrap();
    let scores = old.counts.as_ref().unwrap().sensitivity.as_ref().unwrap();
    assert!(scores.excluded.is_none());
    assert!(scores.cautions.iter().any(|s| s.contains("Short spectrum")));
    hdf5::File::open_rw(&file)
        .unwrap()
        .group("results/fit_report/counts/sensitivity/version")
        .unwrap()
        .attr("value")
        .unwrap()
        .write_scalar(&999u64)
        .unwrap();
    let full = load_project(&file).unwrap();
    let review = read_project_review(&file, |p| defaults::fit(vec![], p)).unwrap();
    for (notice, reports) in [
        (full.load_notice, full.reports),
        (review.notice, review.reports),
    ] {
        let saved = reports.fit.unwrap();
        assert!(notice.unwrap().contains("diagnostic"));
        assert_eq!(saved.predicted, fit.predicted);
        assert!(saved.counts.as_ref().unwrap().sensitivity.is_none());
    }
}

pub(super) fn saved_support() {
    use nereids_io::project::save_project;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../apps/gui/tests/data/single-pixel.h5");
    let mut p = load_project(&path).unwrap();
    let isotopes = Isotopes::from([((26, 56), Arc::new(p.endf_cache[0].1.clone()))]);
    let mut d = transmission();
    d.geometry = Geometry {
        time_zero_us: Some(0.),
        flight_path_m: Some(10.),
    };
    d.axis = Axis {
        values: (0..=32).map(|i| 405. + 5. * i as f64).collect(),
        unit: TofMicroseconds,
        kind: BinEdges,
    };
    d.measurement = Measurement::Counts {
        sample: Arc::new(Array3::from_shape_fn((32, 1, 1), |(i, _, _)| {
            50. + (i % 2) as f64
        })),
        open_beam: Arc::new(Array3::from_elem((32, 1, 1), 100.)),
        exposure: Exposure::Override(1.),
    };
    p.counts.instrument = Some(TransmissionInstrument::NoBroadening);
    p.measured_edges_us = Some(d.axis.values.clone());
    p.sample_data = None;
    p.open_beam_data = None;
    p.counts.spectrum.excluded = (0..32).map(|i| i == 4).collect();
    let mut result = fit(
        &d,
        &Selection::Pixel(0, 0),
        &isotopes,
        &p.counts,
        None,
        &|_, _, _| false,
    )
    .unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("support.h5");
    p.reports.fit = Some(Arc::new(result.clone()));
    save_project(&file, &p).unwrap();
    let s = Arc::make_mut(result.counts.as_mut().unwrap())
        .sensitivity
        .as_mut()
        .unwrap();
    assert_eq!(s.pairs, [29, 28]);
    assert_eq!(s.excluded.as_deref(), Some([4].as_slice()));
    s.excluded = Some(vec![5]);
    assert!(s.consistent(&result.estimates, &result.covariance_names, 32));
    p.reports.fit = Some(Arc::new(result.clone()));
    assert!(save_project(&tmp.path().join("shifted.h5"), &p).is_err());
    let key = "results/fit_report/counts/sensitivity/excluded/values";
    hdf5::File::open_rw(&file)
        .unwrap()
        .dataset(key)
        .unwrap()
        .write_raw(&[5u64])
        .unwrap();
    withheld(&file, &result);
    hdf5::File::open_rw(&file)
        .unwrap()
        .dataset(key)
        .unwrap()
        .write_raw(&[4u64])
        .unwrap();
    hdf5::File::open_rw(&file)
        .unwrap()
        .unlink("results/fit_report/counts/sensitivity/excluded")
        .unwrap();
    let s = Arc::make_mut(result.counts.as_mut().unwrap())
        .sensitivity
        .as_mut()
        .unwrap();
    s.excluded = None;
    s.pairs[0] = 30;
    assert!(s.consistent(&result.estimates, &result.covariance_names, 32));
    p.reports.fit = Some(Arc::new(result.clone()));
    assert!(save_project(&tmp.path().join("inconsistent.h5"), &p).is_err());
    let dataset = "results/fit_report/counts/sensitivity/pairs/values";
    hdf5::File::open_rw(&file)
        .unwrap()
        .dataset(dataset)
        .unwrap()
        .write_raw(&[30u64, 28])
        .unwrap();
    withheld(&file, &result);
}

fn withheld(file: &std::path::Path, result: &FitReport) {
    use nereids_io::project::read_project_review;
    let full = load_project(file).unwrap();
    let review = read_project_review(file, |p| defaults::fit(vec![], p)).unwrap();
    for (notice, reports) in [
        (full.load_notice, full.reports),
        (review.notice, review.reports),
    ] {
        let saved = reports.fit.unwrap();
        assert!(notice.unwrap().contains("diagnostic"));
        assert_eq!(saved.predicted, result.predicted);
        assert_eq!(saved.residuals.values, result.residuals.values);
        assert!(saved.counts.as_ref().unwrap().sensitivity.is_none());
    }
}
