use super::*;
use ndarray::Array3;
use nereids_core::records::RegionNuisance;

pub(super) fn invalid_sigma(corrupt: &Dataset) -> Dataset {
    let mut bad_ratio = ratios(corrupt);
    let Measurement::Transmission {
        uncertainty: Uncertainty::Supplied(sigma),
        ..
    } = &mut bad_ratio.measurement
    else {
        unreachable!()
    };
    Arc::make_mut(sigma)[[0, 0, 4]] = 0.;
    bad_ratio
}

pub(super) fn ratios(d: &Dataset) -> Dataset {
    let Measurement::Counts {
        sample,
        open_beam,
        exposure,
    } = &d.measurement
    else {
        unreachable!()
    };
    let pair = normalize(sample, open_beam, *exposure, false).unwrap().data;
    Dataset {
        measurement: Measurement::Transmission {
            values: Arc::new(pair.transmission),
            uncertainty: Uncertainty::Supplied(Arc::new(pair.uncertainty)),
        },
        ..d.clone()
    }
}

pub(super) fn check(isotopes: &Isotopes, mut settings: FitSettings) {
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
    let (legacy, regional) = map_with_region(
        &data,
        &mask,
        isotopes,
        &settings,
        None,
        &|_, _, _| false,
        Some(&omitted),
    )
    .unwrap();
    let err = predict_pixel(&data, isotopes, &legacy, 0, 0, &|| false).unwrap_err();
    assert!(err.to_string().contains("original inputs"));
    let skip_bins = omitted.slice(ndarray::s![.., 0, 0]).to_vec();
    let replay =
        predict_pixel_with_exclusions(Some(&data), isotopes, &legacy, 0, 0, Some(&skip_bins), None)
            .unwrap();
    assert!(replay.predicted[5].is_nan());
    assert!(replay.predicted[2].is_nan());
    let fit = regional.fit.unwrap();
    let norm = fit
        .estimates
        .iter()
        .find(|e| e.name == "normalization coefficient 1")
        .unwrap();

    let t0 = (3. + 5. + 4.) / (2. * (4. + 6. + 0.));
    let t1 = (6. + 2.) / (2. * (5. + 3.));
    let w0 = 1. / (t0 * t0 * (1. / 12. + 1. / 10.));
    let w1 = 1. / (t1 * t1 * (1. / 8. + 1. / 8.));
    let w4 = (2_f64 * (2. + 3. + 4.)).powi(2) / 0.5;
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
    background_mask(data);
}

fn background_mask(mut data: Dataset) {
    data.axis.values = (100..=108).map(f64::from).collect();
    data.geometry.time_zero_us = Some(2.);
    let empty = ndarray::arr2(&[[true, true, false]]);
    let region = !&empty;
    for middle in [996., 1004.] {
        let open = Array3::from_elem((8, 1, 3), 1000.);
        let mut sample = open.clone();
        sample[[4, 0, 0]] = 998.;
        sample[[4, 0, 1]] = middle;
        sample[[4, 0, 2]] = 500.;
        data.measurement = Measurement::Counts {
            sample: sample.into(),
            open_beam: open.into(),
            exposure: Exposure::Override(1.),
        };
        let fit = |d: &Dataset| detector_background(&[d], &empty, &region, 1., 4., 0.25, (0, 0));
        data.pixel_mask = None;
        assert_eq!(fit(&data).unwrap().empty_pixels, 2);
        data.pixel_mask = Some(ndarray::arr2(&[[false, true, false]]));
        assert!(
            matches!(fit(&data), Err(AnalysisError::Input(e)) if e.to_string().contains("1 masked"))
        );
    }
}

pub(super) fn light_time(d: &Dataset, isotopes: &Isotopes, t: &FitSettings, c: &FitSettings) {
    let mut shifted = ratios(d);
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
    let span = Some((*plotted.last().unwrap(), plotted[1]));
    assert_eq!(crate::defaults::full_window(&plotted), span);
    assert_eq!(crate::defaults::full_window(&[f64::NAN]), None);
    let time = p.axis.values[1].midpoint(p.axis.values[2]);
    assert_eq!(plotted[1], cal.energy_scale.energy_ev(time));
    let nominal = energy_scale(shifted.geometry, true).unwrap();
    for bad in [
        nereids_core::units::EnergyScale::nominal(0.),
        nereids_core::units::EnergyScale {
            t0_us: f64::NAN,
            ..nominal
        },
    ] {
        assert!(crate::calibrated_energies(&shifted.axis, nominal, bad).is_err());
        assert!(crate::calibrated_energies(&shifted.axis, bad, nominal).is_err());
    }
    shifted.axis.kind = nereids_io::spectrum::SpectrumValueKind::BinCenters;
    shifted.axis.values.pop();
    for unit in [
        nereids_io::spectrum::SpectrumUnit::TofMicroseconds,
        nereids_io::spectrum::SpectrumUnit::EnergyEv,
    ] {
        shifted.axis.unit = unit;
        if unit == nereids_io::spectrum::SpectrumUnit::EnergyEv {
            for t in &mut shifted.axis.values {
                *t = nominal.energy_ev(*t);
            }
        }
        let fit = fit(
            &shifted,
            &Selection::Pixel(0, 0),
            isotopes,
            &settings,
            Some(&cal),
            &|_, _, _| false,
        )
        .unwrap();
        assert!(fit.residuals.values[0].is_none());
        assert_eq!(fit.provenance.light_time_note, p.light_time_note);
    }

    let mut d = d.clone();
    let limit =
        d.geometry.time_zero_us.unwrap() + d.geometry.flight_path_m.unwrap() * 1e6 / 299_792_458.;
    d.axis.values[..3].copy_from_slice(&[-1., 0., limit]);
    let energies = display_energies(&d.axis, energy_scale(d.geometry, true).unwrap()).unwrap();
    assert!(energies[..3].iter().all(|x| x.is_nan()) && energies[3].is_finite());
    let mut ratios = ratios(&d);
    let Measurement::Transmission { values, .. } = &mut ratios.measurement else {
        unreachable!()
    };
    Arc::make_mut(values)[[0, 0, 0]] = f64::NAN;
    let Measurement::Counts { sample, .. } = &mut d.measurement else {
        unreachable!()
    };
    Arc::make_mut(sample)[[0, 0, 0]] = f64::NAN;
    for settings in [t, c] {
        let mut s = settings.clone();
        let run = |s: &FitSettings| {
            fit(
                if s.path == FitPath::Counts {
                    &d
                } else {
                    &ratios
                },
                &Selection::Pixel(0, 0),
                isotopes,
                s,
                None,
                &|_, _, _| false,
            )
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
    let a = predict_pixel(d, isotopes, &counts, 0, 0, &|| false).unwrap();
    let replay =
        |data| predict_pixel_with_exclusions(data, isotopes, &counts, 0, 0, Some(&mask), None);
    assert!(
        replay(Some(d))
            .unwrap_err()
            .to_string()
            .contains("original inputs")
    );
    let b = replay(None).unwrap();
    assert!(b.predicted[0].is_nan());
    assert_eq!(&a.predicted[1..], &b.predicted[1..]);
    let mut data = d.clone();
    let run = |input: &Dataset, settings: &FitSettings| {
        fit(
            input,
            &Selection::Pixel(0, 0),
            isotopes,
            settings,
            None,
            &progress,
        )
    };
    data.axis.unit = EnergyEv;
    data.axis.values = (1..=17).map(f64::from).collect();
    run(&data, t).unwrap();
    assert!(run(&data, c).is_err());
    data.axis.values.reverse();
    run(&data, c).unwrap();
    assert!(
        run(&data, t)
            .unwrap_err()
            .to_string()
            .contains("counts fit")
    );
    data.axis = d.axis.clone();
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
    let pixel = predict_pixel(&data, isotopes, &mapped, 0, 0, &|| false).unwrap();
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

pub(super) fn saved_errors(
    path: &std::path::Path,
    copy: &std::path::Path,
    mut data: Dataset,
    isotopes: &Isotopes,
    settings: &FitSettings,
) {
    use nereids_io::project::save_project;
    let path = &path.join("errors.h5");
    // Break the fixture's perfect fit so the score variance is nonzero.
    let Measurement::Counts { sample, .. } = &mut data.measurement else {
        unreachable!()
    };
    Arc::make_mut(sample)[[5, 0, 0]] += 1.;
    let mut fit = fit(
        &data,
        &Selection::Pixel(0, 0),
        isotopes,
        settings,
        None,
        &|_, _, _| false,
    )
    .unwrap();
    let project = &mut load_project(copy).unwrap();
    let errors = |f: &FitReport| {
        let s = f.counts.as_ref().unwrap().sensitivity.as_ref().unwrap();
        s.targets
            .iter()
            .map(|t| (t.robust_se, t.reason.clone(), t.effective_bins))
            .collect::<Vec<_>>()
    };
    let expected = errors(&fit);
    assert!(expected[0].0.is_some());
    assert!(expected[1].1.is_some());
    project.reports.fit = Some(Arc::new(fit.clone()));
    save_project(path, project).unwrap();
    let saved = load_project(path).unwrap().reports.fit.unwrap();
    assert_eq!(errors(&saved), expected);
    let counts = Arc::make_mut(fit.counts.as_mut().unwrap());
    counts.sensitivity.as_mut().unwrap().targets.pop();
    project.reports.fit = Some(Arc::new(fit.clone()));
    assert!(save_project(path, project).is_err());
    Arc::make_mut(fit.counts.as_mut().unwrap()).sensitivity = None;
    project.reports.fit = Some(Arc::new(fit));
    save_project(path, project).unwrap();
    let saved = load_project(path).unwrap().reports.fit.unwrap();
    assert!(saved.counts.as_ref().unwrap().sensitivity.is_none());
}

pub(super) fn round_trip(
    path: &std::path::Path,
    project: &nereids_io::project::ProjectSnapshot,
    data: &Dataset,
    isotopes: &Isotopes,
) {
    let path = path.with_file_name("perfect.h5");
    nereids_io::project::save_project(&path, project).unwrap();
    let mut saved = load_project(&path).unwrap().reports.map.unwrap();
    let map = Arc::make_mut(&mut saved);
    changed_observations(data, isotopes, &map.provenance.settings);
    let replay = |m: &MapReport| predict_pixel(data, isotopes, m, 0, 0, &|| false);
    assert!(map.statistic[[0, 0]] < 1e-10, "{:?}", map.statistic);
    replay(map).unwrap();
    map.statistic[[0, 0]] += 1e-15;
    replay(map).unwrap();
    map.statistic[[0, 0]] += 0.01;
    assert!(replay(map).is_err());
}

fn changed_observations(data: &Dataset, isotopes: &Isotopes, settings: &FitSettings) {
    let counts = settings.path == FitPath::Counts;
    let n = if counts { 64 } else { 3 };
    let mut d = data.clone();
    d.axis.values = (0..=n).map(|i| 400. + 10. * i as f64).collect();
    if !counts {
        d.axis.values.pop();
        d.axis.kind = nereids_io::spectrum::SpectrumValueKind::BinCenters;
    }
    let pair = |x| {
        Arc::new(Array3::from_shape_fn((n, 1, 1), |(i, _, _)| {
            if i == 0 { x } else { 0. }
        }))
    };
    let observations = |changed| {
        if counts {
            Measurement::Counts {
                sample: pair(if changed { 1_000_001. } else { 100. }),
                open_beam: pair(if changed { 1_000_000. } else { 100. }),
                exposure: Exposure::Override(1.),
            }
        } else {
            Measurement::Transmission {
                values: Arc::new(Array3::from_elem(
                    (n, 1, 1),
                    if changed { 0.99995 } else { 1. - 1e-9 },
                )),
                uncertainty: Uncertainty::Unweighted,
            }
        }
    };
    d.measurement = observations(false);
    let mut cfg = settings.clone();
    cfg.spectrum.groups[0].density = defaults::free(0., Some(0.), Some(2.));
    let m = map(
        &d,
        &ndarray::arr2(&[[true]]),
        isotopes,
        &cfg,
        None,
        &|_, _, _| false,
    )
    .unwrap();
    let replay = |d: &Dataset| predict_pixel(d, isotopes, &m, 0, 0, &|| false);
    replay(&d).unwrap();
    d.measurement = observations(true);
    assert!(
        replay(&d)
            .unwrap_err()
            .to_string()
            .contains("original inputs")
    );
}
