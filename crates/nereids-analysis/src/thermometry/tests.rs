use super::*;
use crate::{
    Axis, Dataset, Exposure, FitStop, Geometry, Measurement, SpectrumUnit, SpectrumValueKind,
    Statistic,
};
use ndarray::{Array3, arr2, s};

fn series() -> Vec<Spectrum> {
    let geometry = GeometrySettings {
        pixel_pitch_mm: 1.,
        depth_mm: 4.,
        energy_exponent: 0.25,
        margin: (1, 2),
        flight_path_m: Param::Fixed(10.),
        t0_us: defaults::free(2., Some(1.), Some(3.)),
        window_ev: (38., 62.),
    };
    let pair = |col| {
        let foil = arr2(&[[col == 0, true, col == 1]]);
        let cube = |sample: bool| {
            Arc::new(Array3::from_shape_fn((12, 1, 3), |(i, y, x)| {
                if !sample {
                    1000000.
                } else if foil[[y, x]] {
                    (500000 + 100 * i + x + 200000 * (i % 3)) as f64
                } else {
                    (995000 + 1000 * (i % 3)) as f64
                }
            }))
        };
        let data = Dataset {
            measurement: Measurement::Counts {
                sample: cube(true),
                open_beam: cube(false),
                exposure: Exposure::Override(1.),
            },
            axis: Axis {
                values: (0..=12).map(|i| 98. + i as f64).collect(),
                unit: SpectrumUnit::TofMicroseconds,
                kind: SpectrumValueKind::BinEdges,
            },
            geometry: Geometry::default(),
            incident_flux: None,
            detected_count: 0,
            endf_library: None,
            pixel_mask: None,
        };
        Pair {
            data,
            empty: !&foil,
            foil,
        }
    };
    let pairs = [pair(0), pair(1)];
    let runs = spectra(&pairs, &geometry).unwrap();
    let run = &runs[0];
    let (left, right) = {
        let project = run.projector(&pairs[0]).unwrap();
        (project(&[(0, 0)]), project(&[(0, 1)]))
    };
    let original = run.templates(&pairs[0], &pairs[0].foil).unwrap();
    assert_eq!(original, run.shapes);
    let mut swapped = pair(0);
    if let Measurement::Counts { open_beam, .. } = &mut swapped.data.measurement {
        Arc::make_mut(open_beam)[[0, 0, 1]] += 1.;
    }
    assert!(run.projector(&swapped).is_err());
    let mut shifted = pair(0);
    shifted.data.axis.values[0] -= 1.;
    assert!(run.projector(&shifted).is_err());
    let error = spectra(&[pair(0), shifted], &geometry).err().unwrap();
    assert!(
        error
            .explanation()
            .contains("Pair 2 has different time edges from pair 1")
    );
    for arm in 0..2 {
        for (i, value) in run.shapes[arm].iter().enumerate() {
            assert!((left[arm][i] + right[arm][i] - value).abs() < 1e-12 * value);
        }
    }
    runs
}

pub(crate) fn chunk_and_mask_sums() {
    let raw = Array3::from_shape_fn((3, 2, 4), |(i, y, x)| (8 * i + 4 * y + x) as f64);
    let mut sums = Array3::zeros((3, 1, 2));
    for chunk in [0..1, 1..3] {
        block_sums(
            raw.slice(s![chunk.clone(), .., ..]),
            2,
            sums.slice_mut(s![chunk, .., ..]),
        )
        .unwrap();
    }
    assert_eq!(sums.as_slice().unwrap(), &[10., 18., 42., 50., 74., 82.]);
    for v in [-1., 0.5, f64::INFINITY, f64::NAN, 2_f64.powi(53)] {
        assert!(block_sums(Array3::from_elem(raw.dim(), v).view(), 2, sums.view_mut()).is_err());
    }
    let runs = series();
    assert!(Arc::ptr_eq(&runs[0].background, &runs[1].background));
    for (i, r) in runs.iter().enumerate() {
        let Measurement::Counts {
            sample, open_beam, ..
        } = &r.data.measurement
        else {
            panic!()
        };
        assert_eq!(sample[[0, 0, 0]], 1000001. + 2. * i as f64);
        assert_eq!(open_beam[[0, 0, 0]], 2000000.);
        assert_eq!(r.shapes[0][0], 2. * r.background.background_shapes[i][0][0]);
    }
}

pub(crate) fn failed_refits() {
    let fixed = TransmissionInstrument::NoBroadening;
    let pulse = TransmissionInstrument::Moderator {
        energy_bounds: [1., 100.],
        grid_shape: [16, 64],
        shape: [defaults::free(0.5, Some(0.1), Some(1.)); 6],
    };
    for (error, reason) in [
        (
            AnalysisError::Convergence {
                message: String::new(),
                last: Box::<FitStop>::default(),
            },
            "did not converge",
        ),
        (
            AnalysisError::Model {
                message: "limit".into(),
                context: Box::new(crate::ModelContext {
                    pre_origin_stop: Some(FitPath::Counts),
                    ..Default::default()
                }),
            },
            "reached the pre-origin limit",
        ),
    ] {
        assert_eq!(
            calibration_error(error.clone(), &fixed, None).to_string(),
            format!("Calibration {reason}. Check the masks.")
        );
        assert_eq!(
            calibration_error(error.clone(), &pulse, None).to_string(),
            format!("Calibration {reason}. Check the masks first, then the starting pulse.")
        );
        let note = failure(calibration_error(error, &fixed, Some("reference"))).unwrap();
        assert_eq!(
            note,
            format!("Error estimate failed. No combined interval. The reference refit {reason}.")
        );
    }
    assert!(matches!(
        failure(AnalysisError::Cancelled.into()),
        Err(Error::Analysis(AnalysisError::Cancelled))
    ));
}

fn probe_starts(mut data: Dataset, mut report: CalibrationReport, fit: &FitReport) {
    let path = |x| defaults::free(x, Some(8.), Some(12.));
    let free = |x| defaults::free(x, Some(0.), Some(1.));
    let fixed = Param::Fixed(0.6);
    let pinned = defaults::free(0., Some(0.), Some(0.));
    let pulse = |rate, fraction| TransmissionInstrument::Moderator {
        energy_bounds: [1., 100.],
        grid_shape: [16, 64],
        shape: [fixed, pinned, free(rate), free(fraction), pinned, pinned],
    };
    let mut settings = fit.provenance.settings.clone();
    settings.time_zero_us = Some(defaults::free(1., None, None));
    settings.flight_path_m = Some(path(9.));
    settings.spectrum.groups[0].density = free(0.1);
    settings.instrument = Some(pulse(0.3, 0.4));
    let saved = &mut report.calibration;
    saved
        .roles
        .extend(["Beta".into(), "StorageFraction".into()]);
    saved.values.extend([0.2, 0.999]);
    report.reference_densities = vec![fit.estimates[0].clone()];
    report.reference_densities[0].value = 0.05;
    start_probes(&mut data, &mut settings, &report);
    assert_eq!(data.geometry.time_zero_us, Some(2.));
    assert_eq!(data.geometry.flight_path_m, Some(10.));
    assert_eq!(settings.time_zero_us, Some(defaults::free(2., None, None)));
    assert_eq!(settings.flight_path_m, Some(path(10.)));
    assert_eq!(settings.instrument, Some(pulse(0.2, 0.999)));
    assert_eq!(settings.spectrum.groups[0].density, free(0.05));
}

pub(crate) fn probes_and_interval(reports: &nereids_io::project::ProjectReports, fit: &FitReport) {
    let mut report = reports.calibration.clone().unwrap();
    let mut fit = fit.clone();
    report.statistic = Statistic::Deviance(8.);
    report.degrees_of_freedom = 2;
    report.termination = "roundoff".into();
    let saved = &mut report.calibration;
    saved.roles = vec!["TimeZero".into(), "FlightPath".into()];
    saved.values = vec![2., 10.];
    saved.time_zero_us = 2.;
    saved.flight_path_m = 10.;
    saved.bounds = vec![None; 2];
    saved.covariance = vec![vec![Some(1.), Some(0.5)], vec![Some(0.5), Some(2.5)]];
    assert_eq!(directions(&report).unwrap(), [vec![2., 1.], vec![0., 3.]]);
    let runs = series();
    probe_starts(runs[0].data.clone(), report.clone(), &fit);
    let bg = &runs[0].background;
    let err = probes(&report, bg, 300., 2., |_, _, _| Ok(report.clone())).unwrap_err();
    let note = failure(err).unwrap();
    assert!(
        note.contains("The reference calibration probe was not stationary (roundoff)."),
        "{note}"
    );
    let mut cal = Calibration {
        report,
        reference: runs[0].clone(),
        group: fit.provenance.settings.spectrum.groups[0].clone(),
        isotopes: Isotopes::new(),
        debye_k: 300.,
        lines: vec![(50., 0.95, 55.)],
        probes: vec![],
        note,
    };
    fit.estimates[0].name = "temperature".into();
    fit.estimates[0].value = 550.;
    fit.termination = crate::STATIONARY.into();
    Arc::make_mut(fit.counts.as_mut().unwrap())
        .sensitivity
        .as_mut()
        .unwrap()
        .temperature_error_with_scatter = Some(3.);
    let r = reading(&cal, |_, _| Ok(fit.clone())).unwrap();
    assert!(
        r.note
            .contains("Calibration was not stationary (roundoff).")
    );
    assert!(r.interval_k.is_none());
    assert_eq!(r.effective_errors_k, [("scatter", Some(3.))]);
    cal.report.termination = "stationary".into();
    cal.note.clear();
    cal.probes = probes(&cal.report, bg, 300., 2., |_, _, _| Ok(cal.report.clone())).unwrap();
    fit.termination = crate::ROUNDOFF.into();
    let r = reading(&cal, |_, _| Ok(fit.clone())).unwrap();
    assert!(
        r.note
            .contains("The calibration reading probe was not stationary (roundoff).")
    );
    assert!(r.note.contains("Sample fit was not stationary (roundoff)."));
    assert!(r.interval_k.is_none());
    assert_eq!(r.effective_errors_k, [("scatter", Some(3.))]);
    cal.report.calibration.covariance[0][0] = None;
    assert_eq!(
        directions(&cal.report).unwrap_err().to_string(),
        "Missing calibration covariance"
    );
}
