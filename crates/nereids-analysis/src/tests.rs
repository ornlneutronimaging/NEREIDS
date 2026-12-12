use super::*;
mod adapters;
use ndarray::{Array2, arr3};
use nereids_core::units::EnergyScale;
use nereids_io::spectrum::{SpectrumUnit::*, SpectrumValueKind::*};
use std::sync::Arc;

fn transmission() -> Dataset {
    Dataset {
        axis: Axis {
            values: vec![3., 4.],
            unit: EnergyEv,
            kind: BinCenters,
        },
        geometry: Geometry::default(),
        incident_flux: None,
        measurement: Measurement::Transmission {
            values: Arc::new(arr3(&[[[1., 3.]], [[2., 4.]]])),
            uncertainty: Uncertainty::Supplied(Arc::new(arr3(&[[[3., 4.]], [[4., 3.]]]))),
        },
        endf_library: None,
        detected_count: 0,
        pixel_mask: None,
    }
}

#[test]
fn detector_clock_and_selection() {
    let scale = EnergyScale {
        t0_us: 3.,
        flight_path_m: 12.,
    };
    for unit in [TofMicroseconds, EnergyEv] {
        for kind in [BinEdges, BinCenters] {
            let values = match unit {
                TofMicroseconds => vec![40., 60., 100.],
                EnergyEv => vec![1., 4., 9.],
            };
            let raw = match unit {
                TofMicroseconds => values.clone(),
                EnergyEv => values.iter().map(|&e| scale.tof_us(e)).collect(),
            };
            let times = match kind {
                BinEdges => raw.windows(2).map(|w| (w[0] + w[1]) / 2.).collect(),
                BinCenters => raw.clone(),
            };
            let axis = Axis { values, unit, kind };
            assert_eq!(axis.detector_times(scale).unwrap(), times);
            assert_eq!(
                axis.bin_edges_us(scale).unwrap(),
                (kind == BinEdges).then_some(raw)
            );
            for (actual, expected) in axis
                .energies(scale)
                .unwrap()
                .iter()
                .zip(times.into_iter().map(|t| scale.energy_ev(t)))
            {
                assert!((actual / expected - 1.).abs() < 4. * f64::EPSILON);
            }
        }
    }
    assert_eq!(
        crate::axis::exclusion_mask(
            &[1., 2., 3., 4.],
            &[false, true, false, false],
            Some((2., 3.))
        )
        .unwrap(),
        [true, true, false, true]
    );
    let mut d = transmission();
    let selection = Selection::Region(vec![
        Rect {
            y_start: 0,
            y_end: 1,
            x_start: 0,
            x_end: 2
        };
        2
    ]);
    let t = spectrum(&d, &selection).unwrap();
    assert_eq!(t.values, [2., 3.]);
    assert_eq!(t.uncertainty, [2.5, 2.5]);
    d.measurement = Measurement::Counts {
        sample: Arc::new(arr3(&[[[1., 9.]], [[3., 1.]]])),
        open_beam: Arc::new(arr3(&[[[2., 10.]], [[8., 2.]]])),
        exposure: Exposure::Override(2.),
    };
    let pooled = spectrum(&d, &selection).unwrap();
    assert_eq!(pooled.values, [5. / 12., 0.2]);
    assert!((pooled.uncertainty[0] - (5. / 12.) * (1_f64 / 10. + 1. / 12.).sqrt()).abs() < 1e-14);
    let a = ndarray::arr2(&[[false, true]]);
    let b = ndarray::arr2(&[[true, false]]);
    assert_eq!(
        nereids_io::reduce::combine_masks(Some(&a), Some(&b))
            .unwrap()
            .unwrap(),
        ndarray::arr2(&[[true, true]])
    );
    for invalid in [0., -1., f64::NAN, 0.0009, 1_000_001.] {
        assert!(resolve_exposure(Some((12., invalid)), None).is_err());
    }
    for (charges, over, expected) in [
        (Some((12., 2.)), None, 6.),
        (None, None, 1.),
        (Some((12., 2.)), Some(0.5), 0.5),
        (Some((1., 0.)), Some(2.), 2.),
    ] {
        assert_eq!(resolve_exposure(charges, over).unwrap().ratio(), expected);
    }
}

#[test]
fn defaults_and_quality() {
    assert_eq!(
        defaults::markdown(),
        include_str!("../../../docs/guide/src/defaults.md")
    );
    for path in [FitPath::Transmission, FitPath::Counts] {
        let s = defaults::fit(
            vec![FitGroup {
                name: "Fe".into(),
                members: vec![(26, 56, 1.)],
                density: Param::Fixed(1.),
            }],
            path,
        );
        assert_eq!(s.spectrum.temperature, Param::Fixed(293.6));
        assert_eq!(
            s.spectrum.normalization,
            [
                Param::Free {
                    start: 1.,
                    lower: Some(0.5),
                    upper: Some(1.5)
                },
                Param::Fixed(0.),
                Param::Fixed(0.)
            ]
        );
        assert_eq!(
            s.spectrum.groups[0].density,
            Param::Free {
                start: 0.001,
                lower: Some(0.),
                upper: None
            }
        );
        assert_eq!(s.background, [Param::Fixed(0.); 5]);
        assert!(s.instrument.is_none());
    }
    assert_eq!(Quality::from_reduced(Some(0.01), true), Quality::Unweighted);
    for statistic in [
        Statistic::ChiSquare as fn(f64) -> Statistic,
        Statistic::Deviance,
    ] {
        for (v, dof, expected) in [
            (1., 0, Quality::Unknown),
            (3.9, 2, Quality::Good),
            (4., 2, Quality::Caution),
            (10., 2, Quality::Poor),
        ] {
            assert_eq!(
                Quality::from_reduced(statistic(v).reduced(dof), false),
                expected
            );
        }
    }
}

#[test]
fn actionable_messages() {
    adapters::error_details();
    let mut cases = vec![
        AnalysisError::Input("Supply an uncertainty for every observation.".into()),
        energy_scale(Geometry::default(), true).unwrap_err(),
        crate::run::cancelled(),
        AnalysisError::Model {
            message: "Check the bounds for temperature at bin 2.".into(),
            bin: Some(1),
            time_us: None,
            energy_ev: None,
            parameter: Some("temperature".into()),
        },
        AnalysisError::from(nereids_io::error::IoError::ShapeMismatch(
            "detector dimensions differ".into(),
        )),
    ];
    use nereids_counts::{CountsError as C, GridError, SplineError};
    use nereids_physics::resolution::ResolutionError as R;
    use nereids_transmission::{
        Role,
        fit::{LastIterate, ModelError as M, TransmissionError as T},
    };
    let role = Role::Temperature;
    let res_errors = [
        R::FlightGrid(GridError::ZeroNodes),
        R::UnsortedEnergies,
        R::LengthMismatch,
        R::InvalidFlightPath,
        R::InvalidWidth("decay time"),
        R::InvalidRate,
        R::InvalidTime,
        R::GridRange,
        R::GridNotConverged { level: 3 },
        R::InvalidFormat("missing columns".into()),
    ];
    for r in res_errors {
        assert_eq!(
            AnalysisError::from(r.clone()),
            crate::transmission::analysis_error(T::Model(M::Resolution(r.clone())), &[])
        );
        cases.push(r.into());
    }
    cases.extend(
        [
            T::InvalidInput,
            T::NoResonance,
            T::InvalidReference,
            T::InvalidSigma { point: 0 },
            T::NonFinitePrediction { point: 1 },
            T::NonFiniteJacobian { point: 1, role },
            T::InsufficientPoints {
                included: 3,
                free: 4,
            },
            T::LostSensitivity { role },
            T::SingularNormalMatrix,
            T::ArithmeticOverflow,
            T::IterationLimit(LastIterate {
                parameters: vec![],
                chi_square: 1.,
                iterations: 2,
            }),
            T::GridNotConverged {
                level: 3,
                max_grid_shift: Some(0.2),
            },
            T::Model(M::InvalidConfiguration("normalization reference energy")),
            T::Model(M::OutsideBounds(role)),
            T::Model(M::InvalidTimes),
            T::Model(M::NonFiniteOutput),
            T::Model(M::DifferenceStep(role)),
            T::Model(M::CrossSection(
                nereids_physics::xs::CrossSectionError::InvalidEnergy(-1.),
            )),
        ]
        .into_iter()
        .map(|e| crate::transmission::analysis_error(e, &[])),
    );
    cases.extend(
        [
            C::EdgesRequired,
            C::InvalidInput("missing time bins"),
            C::Unidentifiable("density"),
            C::UnidentifiableParameters("density and amplitude".into()),
            C::NoCounts,
            C::InvalidPrediction,
            C::GridNotConverged {
                max_grid_shift: 0.2,
            },
            C::NoDescent,
            C::IterationLimit {
                parameters: vec![],
                half_deviance: 1.,
                iterations: 2,
            },
            C::Physics("invalid neutron energy".into()),
            C::Grid(GridError::TooFewEdges),
            C::Spline(SplineError::TooFewKnots),
        ]
        .into_iter()
        .map(crate::counts::error),
    );
    use nereids_io::error::IoError as I;
    cases.extend(
        [
            I::FileNotFound("sample.h5".into(), std::io::ErrorKind::NotFound.into()),
            I::NotADirectory("sample".into()),
            I::TiffDecode("missing header".into()),
            I::DimensionMismatch {
                expected: (4, 4),
                got: (3, 2),
                frame: 0,
            },
            I::ShapeMismatch("invalid detector plane".into()),
            I::NoMatchingFiles {
                directory: "sample".into(),
                pattern: "*.tif".into(),
            },
            I::EdgeMismatch {
                index: 2,
                sample: None,
                open_beam: Some(1.),
            },
            I::InvalidParameter("invalid axis".into()),
            I::TiffEncode("unwritable frame".into()),
            I::WriteError("unwritable path".into()),
            I::Hdf5Error("missing group".into()),
            I::ChunkMismatch {
                directory: "data".into(),
                details: "missing frame".into(),
            },
            I::BadPixelValue {
                file: "sample".into(),
                frame: 1,
                index: 2,
                value: -3.,
            },
        ]
        .into_iter()
        .map(AnalysisError::from),
    );
    for e in cases {
        let message = e.to_string();
        assert!(
            [
                "Supply", "Enter", "Run", "Check", "Include", "Free", "Choose", "Reduce", "Widen",
                "Fix", "Adjust", "Narrow", "Mask", "Select", "Increase"
            ]
            .iter()
            .any(|v| message.contains(v)),
            "{message}"
        );
        assert!(message.trim_end_matches('.').split(". ").count() <= 2);
        for token in ["{", "}", "Some(", "Err(", "AnalysisError", "IoError"] {
            assert!(!message.contains(token));
        }
    }
}

#[test]
fn embedded_project_matches_library_calls() {
    use nereids_counts::{Beam, CountsConfig, CountsData, CountsGroup, Parameter as C, fit_counts};
    use nereids_io::project::save_project;
    use nereids_physics::{
        calibration::Calibration,
        resolution::{GaussianParams, Resolution},
    };
    use nereids_transmission::fit::{TransmissionConfig, TransmissionData, fit_transmission};
    use nereids_transmission::{Instrument, Layout, Normalization, Parameter as T, Role};
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../apps/gui/tests/data/single-pixel.h5");
    let dir = tempfile::tempdir().unwrap();
    let copy = dir.path().join("single-pixel.h5");
    std::fs::copy(fixture, &copy).unwrap();
    let mut project = load_project(&copy).unwrap();
    let sample = Arc::new(project.sample_data.clone().unwrap());
    let open = Arc::new(project.open_beam_data.clone().unwrap());
    let edges = project.measured_edges_us.clone().unwrap();
    let times = edges
        .windows(2)
        .map(|w| w[0].midpoint(w[1]))
        .collect::<Vec<_>>();
    let d = Dataset {
        axis: Axis {
            values: edges.clone(),
            unit: TofMicroseconds,
            kind: BinEdges,
        },
        geometry: Geometry {
            time_zero_us: Some(project.delay_us),
            flight_path_m: Some(project.flight_path_m),
        },
        incident_flux: None,
        measurement: Measurement::Counts {
            sample,
            open_beam: open,
            exposure: Exposure::Override(1.),
        },
        endf_library: None,
        detected_count: 0,
        pixel_mask: None,
    };
    let rd = Arc::new(project.endf_cache[0].1.clone());
    let isotopes = Isotopes::from([((26, 56), rd.clone())]);
    let t = &project.transmission;
    let c = &project.counts;
    adapters::configurations(&d, &isotopes, t, c);
    adapters::descending_spectra(&d, &isotopes, t, &times);
    let selection = Selection::Pixel(0, 0);
    let no_progress = |_: usize, _: usize, _: Option<f64>| false;
    let tf = fit(&d, &selection, &isotopes, t, None, &no_progress).unwrap();
    let cf = fit(&d, &selection, &isotopes, c, None, &no_progress).unwrap();
    let Measurement::Counts {
        sample, open_beam, ..
    } = &d.measurement
    else {
        unreachable!()
    };
    let pixels: Vec<_> = match &selection {
        Selection::Pixel(y, x) => vec![(*y, *x)],
        Selection::Region(rects) => (0..sample.dim().1)
            .flat_map(|y| (0..sample.dim().2).map(move |x| (y, x)))
            .filter(|&(y, x)| {
                rects
                    .iter()
                    .any(|r| (r.y_start..r.y_end).contains(&y) && (r.x_start..r.x_end).contains(&x))
            })
            .collect(),
        Selection::Map(_) => unreachable!(),
    };
    let [sample, open] = [sample, open_beam].map(|arm| {
        (0..arm.dim().0)
            .map(|k| {
                pixels
                    .iter()
                    .map(|&(y, x)| arm[[k, y, x]] as u64)
                    .sum::<u64>()
            })
            .collect::<Vec<_>>()
    });
    let (values, sigma): (Vec<_>, Vec<_>) = sample
        .iter()
        .zip(&open)
        .map(|(&s, &o)| {
            if o == 0 {
                return (0., f64::INFINITY);
            }
            let ratio = s as f64 / o as f64;
            let variance = if s == 0 { 0.5 } else { s as f64 };
            (
                ratio,
                ((1. / o as f64).powi(2) * (variance + ratio.powi(2) * o as f64)).sqrt(),
            )
        })
        .unzip();
    let scale = energy_scale(d.geometry, true).unwrap();
    let layout = Layout {
        densities: vec![T::Free {
            start: 0.4,
            lower: 0.,
            upper: 2.,
        }],
        temperature_k: T::Fixed(0.),
        normalization: Normalization::new(
            [T::Fixed(1.), T::Fixed(0.), T::Fixed(0.)],
            t.spectrum.reference_ev,
            &times,
            scale,
            None,
        )
        .unwrap(),
        background: [T::Fixed(0.); 5],
        time_zero_us: T::Fixed(scale.t0_us),
        path_m: T::Fixed(scale.flight_path_m),
        instrument: Instrument::Gaussian([T::Fixed(0.); 3]),
    };
    let groups = vec![vec![(rd.as_ref(), 1.)]];
    let td = TransmissionData {
        times_us: &times,
        bin_edges_us: Some(&edges),
        incident_flux: None,
        transmission: &values,
        sigma: &sigma,
        excluded: None,
    };
    let trans_config = TransmissionConfig {
        groups: &groups,
        layout,
    };
    let direct = fit_transmission(&td, &trans_config).unwrap();
    use nereids_transmission::fit::{Progress, TransmissionCube, map_transmission};
    let direct_map = map_transmission(
        &TransmissionCube {
            rows: 1,
            columns: 1,
            times_us: &times,
            bin_edges_us: Some(&edges),
            incident_flux: None,
            transmission: &values,
            sigma: &sigma,
            excluded: None,
        },
        &trans_config,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap();
    let direct_t_pixel = direct_map.pixels.into_iter().next().unwrap().unwrap();
    for (r, e) in tf.estimates.iter().zip(&direct.parameters) {
        assert_eq!(r.value.to_bits(), e.value.to_bits());
        assert_eq!(
            r.standard_error.map(f64::to_bits),
            e.standard_error.map(f64::to_bits)
        );
    }
    assert!(matches!(direct.parameters[0].role, Role::Density(0)));
    assert_eq!(tf.predicted, direct.predicted);
    let points = &tf.standardized_residuals.as_ref().unwrap().values;
    for (i, v) in points.iter().enumerate() {
        assert_eq!(*v, tf.residuals.values[i].map(|r| r / sigma[i]));
    }
    let spectra = cf.counts.as_ref().unwrap();
    let points = &cf.standardized_residuals.as_ref().unwrap().values;
    for (i, v) in points.iter().enumerate() {
        assert_eq!(
            *v,
            spectra.sample_residuals.values[i].map(|r| r / spectra.expected_sample[i].sqrt())
        );
    }
    assert!(
        matches!(tf.statistic,Statistic::ChiSquare(v) if v.to_bits()==direct.chi_square.to_bits())
    );
    let observed = Arc::new(ndarray::Array3::from_shape_fn(
        (times.len(), 1, 1),
        |(i, _, _)| 0.4 + 0.01 * i as f64,
    ));
    let mut unit = d.clone();
    unit.measurement = Measurement::Transmission {
        values: observed.clone(),
        uncertainty: Uncertainty::Supplied(Arc::new(ndarray::Array3::ones((times.len(), 1, 1)))),
    };
    let weighted = fit(&unit, &selection, &isotopes, t, None, &no_progress).unwrap();
    unit.measurement = Measurement::Transmission {
        values: observed.clone(),
        uncertainty: Uncertainty::Unweighted,
    };
    let unweighted = fit(&unit, &selection, &isotopes, t, None, &no_progress).unwrap();
    assert!(unweighted.errors_scaled_by_residual_variance);
    assert_eq!(unweighted.predicted, weighted.predicted);
    let variance = weighted
        .statistic
        .reduced(weighted.degrees_of_freedom)
        .unwrap();
    let points = &unweighted.standardized_residuals.as_ref().unwrap().values;
    for (i, v) in points.iter().enumerate() {
        assert_eq!(
            *v,
            weighted.residuals.values[i].map(|r| r / variance.sqrt())
        );
    }
    for (a, b) in weighted.estimates.iter().zip(&unweighted.estimates) {
        assert_eq!(a.value, b.value);
        assert_eq!(
            a.standard_error.map(|s| s * variance.sqrt()),
            b.standard_error
        );
    }
    for (a, b) in weighted
        .covariance
        .iter()
        .flatten()
        .zip(unweighted.covariance.iter().flatten())
    {
        assert_eq!(a.map(|v| v * variance), *b);
    }

    let cd = CountsData {
        sample,
        open,
        bin_edges_us: edges.into(),
        exposure_ratio: 1.,
        ..Default::default()
    };
    let cal = Calibration::new(
        scale,
        Resolution::Gaussian(GaussianParams::new(scale.flight_path_m, 0., 0., 0.).unwrap()),
    );
    let cfg = CountsConfig {
        groups: vec![CountsGroup {
            members: vec![(rd, 1.)],
            density: C {
                initial: 0.4,
                lower: 0.,
                upper: 2.,
            },
        }],
        temperature: C::fixed(0.),
        beam: Beam::FixedShape(vec![0.; 4]),
        reference_energy_ev: c.spectrum.reference_ev,
        ..Default::default()
    };
    let mut map_cfg = cfg.clone();
    map_cfg.keep_map_spectra = true;
    let direct_counts_map = nereids_counts::map_counts(
        &nereids_counts::CountsCube {
            regions: vec![cd.clone()],
        },
        &cal,
        &map_cfg,
        &|_, _| false,
    )
    .unwrap();
    let direct_c_pixel = direct_counts_map.fits.into_iter().next().unwrap().unwrap();
    let direct = fit_counts(&cd, &cal, &cfg).unwrap();
    assert_eq!(
        cf.estimates[0].value.to_bits(),
        direct.densities[0].to_bits()
    );
    assert_eq!(cf.estimates[0].standard_error, direct.density_errors[0]);
    assert_eq!(cf.covariance, direct.covariance);
    assert_eq!(cf.degrees_of_freedom, direct.degrees_of_freedom);
    assert!(matches!(cf.statistic,Statistic::Deviance(v) if v==2.*direct.half_deviance));
    let arms = cf.counts.as_ref().unwrap();
    assert_eq!(arms.expected_open, direct.expected_open);
    assert_eq!(arms.expected_sample, direct.expected_sample);
    let mask = Array2::from_elem((1, 1), true);
    let unweighted_map = map(&unit, &mask, &isotopes, t, None, &no_progress).unwrap();
    let replay = |data: &Dataset| {
        predict_pixel(data, &isotopes, &unweighted_map, 0, 0)
            .unwrap()
            .standardized_residuals
            .unwrap()
            .values
    };
    let reference = replay(&unit);
    let sigma = ndarray::Array3::from_elem(observed.dim(), 2.);
    unit.measurement = Measurement::Transmission {
        values: observed,
        uncertainty: Uncertainty::Supplied(Arc::new(sigma)),
    };
    assert_eq!(replay(&unit), reference);
    for (config, single) in [(t, &tf), (c, &cf)] {
        let m = map(&d, &mask, &isotopes, config, None, &no_progress).unwrap();
        let pixel = predict_pixel(&d, &isotopes, &m, 0, 0).unwrap();
        match config.path {
            FitPath::Transmission => {
                assert_eq!(pixel.predicted, direct_t_pixel.predicted);
                assert_eq!(m.statistic[(0, 0)], direct_t_pixel.chi_square);
                for (actual, reference) in pixel.estimates.iter().zip(&direct_t_pixel.parameters) {
                    assert_eq!(actual.value, reference.value);
                    assert_eq!(actual.standard_error, reference.standard_error);
                }
            }
            FitPath::Counts => {
                let arms = pixel.counts.as_ref().unwrap();
                assert_eq!(arms.expected_sample, direct_c_pixel.expected_sample);
                assert_eq!(arms.expected_open, direct_c_pixel.expected_open);
                assert_eq!(pixel.estimates[0].value, direct_c_pixel.densities[0]);
                assert_eq!(
                    pixel.estimates[0].standard_error,
                    direct_c_pixel.density_errors[0]
                );
                assert_eq!(m.statistic[(0, 0)], 2. * direct_c_pixel.half_deviance);
            }
        }
        assert_eq!(pixel.predicted, single.predicted);
        assert_eq!(
            pixel.estimates[0].standard_error,
            single.estimates[0].standard_error
        );
        assert_eq!(pixel.estimates[0].value, single.estimates[0].value);
        project.reports.map = Some(Arc::new(m));
    }
    let mut saved_cal = cal.clone();
    saved_cal.covariance_roles = vec![nereids_physics::calibration::CalibrationRole::FlightPath];
    saved_cal.values = vec![scale.flight_path_m];
    saved_cal.active_bounds = vec![None];
    saved_cal.covariance = vec![vec![Some(0.25)]];
    project.reports.calibration = Some(CalibrationReport {
        calibration: crate::calibration::save(&saved_cal),
        standard_errors: crate::calibration::standard_errors(&saved_cal),
        statistic: Statistic::ChiSquare(12.),
        degrees_of_freedom: 15,
        termination: "Statistical convergence".into(),
        iterations: 8,
        grid: tf.grid,
        reference_energy_ev: tf.reference_energy_ev,
        errors_scaled_by_residual_variance: false,
    });
    let mut tiled = d.clone();
    let Measurement::Counts {
        sample, open_beam, ..
    } = &mut tiled.measurement
    else {
        unreachable!()
    };
    *sample = Arc::new(sample.broadcast((times.len(), 1, 9)).unwrap().to_owned());
    *open_beam = Arc::new(open_beam.broadcast((times.len(), 1, 9)).unwrap().to_owned());
    let tile_mask = Array2::from_elem((1, 9), true);
    let mut map_config = c.clone();
    map_config.beam_shape = None;
    map_config.spectrum.groups[0].density = Param::Fixed(0.4);
    for shared in [false, true] {
        map_config.shared_beam_shape = shared;
        let calls = std::cell::RefCell::new(Vec::new());
        let map = map(
            &tiled,
            &tile_mask,
            &isotopes,
            &map_config,
            None,
            &|d, n, _| {
                calls.borrow_mut().push((d, n));
                false
            },
        )
        .unwrap();
        assert_eq!(map.status_counts["fitted"], 9);
        assert_eq!(
            calls.into_inner(),
            shared
                .then_some((0, 9))
                .into_iter()
                .chain((0..=9).map(|i| (i, 9)))
                .collect::<Vec<_>>()
        );
    }
    let mut corrupt = tiled.clone();
    let Measurement::Counts { sample, .. } = &mut corrupt.measurement else {
        unreachable!()
    };
    Arc::make_mut(sample)[[0, 0, 4]] = -1.;
    let corrupt_map = |settings| {
        map(
            &corrupt,
            &tile_mask,
            &isotopes,
            settings,
            None,
            &no_progress,
        )
        .unwrap()
    };
    let partial = corrupt_map(&map_config);
    assert_eq!(partial.status_counts["fitted"], 8);
    assert!(map_failure(&partial).unwrap().contains("total 1,"));
    assert!(partial.pixel(0, 4).unwrap().is_err());
    let masked = Array2::from_elem((1, 1), false);
    for settings in [t, c] {
        let stopped = map(&tiled, &tile_mask, &isotopes, settings, None, &|i, _, _| {
            i == 2
        })
        .unwrap();
        assert!(!stopped.complete);
        assert_eq!(stopped.status_counts["fitted"], 2);
        let bad = corrupt_map(settings);
        assert!(bad.complete);
        assert!(bad.pixel(0, 4).unwrap().is_err());
        assert_eq!(bad.status_counts["fitted"], 8);
        let empty = map(&d, &masked, &isotopes, settings, None, &no_progress).unwrap();
        assert_eq!(empty.status_counts["masked"], 1);
        assert!(empty.pixel(0, 0).is_none());
    }
    let Measurement::Counts { sample, .. } = &mut corrupt.measurement else {
        unreachable!()
    };
    Arc::make_mut(sample)[[0, 0, 4]] = 1.5;
    let pixel = Selection::Pixel(0, 4);
    assert!(fit(&corrupt, &pixel, &isotopes, c, None, &no_progress).is_err());
    assert!(fit(&corrupt, &pixel, &isotopes, t, None, &no_progress).is_ok());
    project.reports.fit = Some(Arc::new(tf));
    let path = dir.path().join("fit.h5");
    let failed = predict_pixel(&tiled, &isotopes, &partial, 0, 4).unwrap_err();
    assert!(
        matches!(&failed, AnalysisError::Io(message) if message.to_string().contains("nonnegative integer counts"))
    );
    let fitted = project.reports.map.replace(Arc::new(partial));
    save_project(&path, &project).unwrap();
    project.reports.map = fitted;
    let reopened = load_project(&path).unwrap().reports.map.unwrap();
    assert_eq!(
        predict_pixel(&tiled, &isotopes, &reopened, 0, 4).unwrap_err(),
        failed
    );
    save_project(&path, &project).unwrap();
    if let Some(output) = std::env::var_os("NEREIDS_SCHEMA_FIXTURE") {
        std::fs::copy(&path, output).unwrap();
    }
    let saved = load_project(&path).unwrap();
    assert_eq!(
        saved.reports.fit.unwrap().predicted,
        project.reports.fit.unwrap().predicted
    );
    let calibration = saved.reports.calibration.unwrap();
    assert_eq!(
        calibration.calibration,
        crate::calibration::save(&saved_cal)
    );
    assert_eq!(calibration.standard_errors, [Some(0.5)]);
    assert_eq!(calibration.degrees_of_freedom, 15);
    assert!(matches!(calibration.statistic, Statistic::ChiSquare(12.)));
    let restored = saved.reports.map.unwrap();
    let pixel = predict_pixel(&d, &isotopes, &restored, 0, 0).unwrap();
    assert_eq!(pixel.predicted, cf.predicted);
    assert_eq!(
        pixel.estimates[0].standard_error,
        cf.estimates[0].standard_error
    );
    assert_eq!(pixel.provenance.settings, cf.provenance.settings);
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        file.group("results/map_report")
            .unwrap()
            .unlink("iterations")
            .unwrap();
    }
    let partial = load_project(&path).unwrap();
    assert!(
        partial
            .load_notice
            .as_deref()
            .unwrap()
            .contains("results could not be read")
    );
    assert!(partial.sample_data.is_some());
}
