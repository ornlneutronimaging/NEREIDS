use super::*;
use crate::run::Inputs;
use nereids_core::units::EnergyScale;
use nereids_transmission::{Instrument, Parameter as T};

pub(super) fn saved_reports(path: &std::path::Path, saved: &nereids_io::project::ProjectSnapshot) {
    use hdf5::types::VarLenUnicode;
    let fit = saved.reports.fit.as_ref().unwrap();
    let inventory = fit.provenance.first_collision.as_ref().unwrap();
    assert!(inventory.bins.is_empty());
    assert!(
        inventory
            .scope
            .contains("no confirmed elastic contribution")
    );
    assert!(!fit.provenance.residual_screen.status.is_empty());
    let transfer = &fit.provenance.calibration_transfer;
    assert!(transfer.status.contains("not included"));
    let mut sample = load_project(path).unwrap();
    let report = Arc::make_mut(sample.reports.fit.as_mut().unwrap());
    Arc::make_mut(&mut report.provenance).first_collision = Some(FirstCollision {
        bins: vec![0, 1],
        energy_ev: vec![25., 24.],
        direct: vec![1., 0.5],
        removed: vec![0., 0.5],
        elastic_share: vec![None, Some(0.25)],
        incident_fraction: vec![0., 0.125],
        relative_to_direct: vec![Some(0.), Some(0.25)],
        ..Default::default()
    });
    let map = Arc::make_mut(sample.reports.map.as_mut().unwrap());
    Arc::make_mut(&mut map.provenance).thickness.density_sd = vec![DensitySpread {
        name: "Fe-54/57".into(),
        sd: 0.02,
    }];
    let alternate = path.with_file_name("nonuniform.h5");
    nereids_io::project::save_project(&alternate, &sample).unwrap();
    let reports = load_project(&alternate).unwrap().reports;
    let fit = reports.fit.unwrap();
    let stored = fit.provenance.first_collision.as_ref().unwrap();
    assert_eq!(stored.elastic_share, [None, Some(0.25)]);
    assert_eq!(stored.incident_fraction, [0., 0.125]);
    let restored = reports.map.unwrap();
    let spread = &restored.provenance.thickness.density_sd[0];
    assert_eq!((spread.name.as_str(), spread.sd), ("Fe-54/57", 0.02));
    let copy = path.with_file_name("reports.h5");
    std::fs::copy(path, &copy).unwrap();
    super::parsed::parsed_evaluation_reports_round_trip();
    hdf5::File::open_rw(&copy)
        .unwrap()
        .unlink("results/map_report/status_counts")
        .unwrap();
    let recovered = load_project(&copy).unwrap();
    assert_eq!(
        recovered.reports.map.unwrap().status_counts,
        saved.reports.map.as_ref().unwrap().status_counts
    );
    let read_fit = |record: &str| {
        let file = hdf5::File::open_rw(&copy).unwrap();
        file.unlink("results/fit_report").unwrap();
        file.new_dataset_builder()
            .with_data(record.as_bytes())
            .deflate(4)
            .create("results/fit_report")
            .unwrap();
        drop(file);
        let loaded = load_project(&copy).unwrap();
        assert_eq!(loaded.load_notice, None);
        assert!(loaded.reports.map.is_some() && loaded.reports.calibration.is_some());
        loaded.reports.fit.unwrap()
    };
    let record = include_str!("fit-report.ron");
    let fit = read_fit(record);
    assert_eq!(
        fit.provenance.temperature_model,
        "free-gas effective temperature"
    );
    assert_eq!(
        fit.provenance.settings.spectrum.temperature,
        Some(Param::Fixed(0.))
    );
    let free = "temperature:Free(start:321.5,lower:Some(1.0),upper:None),";
    let replaced = |field| {
        read_fit(&record.replace("temperature:Fixed(0.0),", field))
            .provenance
            .settings
            .spectrum
            .temperature
    };
    assert_eq!(
        replaced(free),
        Some(Param::Free {
            start: 321.5,
            lower: Some(1.),
            upper: None,
            bound_source: crate::BoundSource::Unknown
        })
    );
    assert_eq!(
        replaced("temperature:Fixed(293.6),"),
        Some(Param::Fixed(293.6))
    );
    assert_eq!(replaced(""), None);
    assert_eq!(fit.predicted, [0.4999999999999999; 16]);
    assert_eq!(fit.estimates[0].bound, nereids_core::records::Bound::Free);
    assert_eq!(fit.estimates[0].standard_error, Some(0.043301270189221946));

    let file = hdf5::File::open_rw(&copy).unwrap();
    file.unlink("results/map_report").unwrap();
    file.new_dataset_builder()
        .with_data(b"(pixels:[])".as_slice())
        .create("results/map_report")
        .unwrap();
    drop(file);
    let loaded = load_project(&copy).unwrap();
    let notice = loaded.load_notice.unwrap();
    assert!(notice.contains("text map"), "{notice}");
    assert!(loaded.reports.map.is_none());
    assert!(loaded.reports.fit.is_some() && loaded.reports.calibration.is_some());

    std::fs::copy(path, &copy).unwrap();
    {
        let file = hdf5::File::open_rw(&copy).unwrap();
        let group = file.group("results/fit_report/provenance").unwrap();
        group.unlink("exposure").unwrap();
        let exposure = group.create_group("exposure").unwrap();
        for (name, text) in [("kind", "string"), ("value", "UnrecognizedExposure")] {
            let attr = exposure.new_attr::<VarLenUnicode>().create(name).unwrap();
            attr.write_scalar(&text.parse::<VarLenUnicode>().unwrap())
                .unwrap();
        }
    }
    let loaded = load_project(&copy).unwrap();
    let notice = loaded.load_notice.unwrap_or_default();
    assert!(
        notice.contains("Saved analysis results could not be read"),
        "{notice}"
    );
    assert!(notice.contains("UnrecognizedExposure"), "{notice}");
    let reports = loaded.reports;
    assert!(reports.fit.is_none() && reports.map.is_some() && reports.calibration.is_some());
    assert_eq!(loaded.sample_data, saved.sample_data);
    assert_eq!(loaded.open_beam_data, saved.open_beam_data);
    assert_eq!(loaded.counts, saved.counts);
    assert_eq!(loaded.transmission, saved.transmission);
}

pub(super) fn configurations(d: &Dataset, isotopes: &Isotopes, t: &FitSettings, c: &FitSettings) {
    for path in [FitPath::Transmission, FitPath::Counts] {
        let mut base = defaults::fit(vec![], path);
        let missing = Inputs::new(d, isotopes, &base, None);
        assert!(
            matches!(missing, Err(AnalysisError::Input(m)) if m.to_string().contains("instrument response"))
        );
        let mut settings = if path == FitPath::Counts { c } else { t }.clone();
        settings.instrument = None;
        let error = predict_bins(
            d,
            &Selection::Pixel(0, 0),
            isotopes,
            &settings,
            None,
            &[100.; 16],
            0,
        )
        .unwrap_err();
        assert!(error.to_string().contains("instrument response"));
        let mut settings = if path == FitPath::Counts { c } else { t }.clone();
        settings.spectrum.temperature = base.spectrum.temperature;
        let error = Inputs::new(d, isotopes, &settings, None).err().unwrap();
        assert!(error.to_string().contains("temperature"));
        let mut settings = if path == FitPath::Counts { c } else { t }.clone();
        settings.spectrum.calibrate_time_zero = true;
        let error = calibrate(
            &super::with_path(d, &settings),
            &Selection::Pixel(0, 0),
            isotopes,
            &settings,
            None,
            &|_, _, _| false,
        )
        .unwrap_err();
        assert!(error.to_string().contains("reference temperature"));
        calibration::select_instrument(&mut base, None, || {
            calibration::gaussian(d.geometry.flight_path_m.unwrap(), 1., 0.01).map(Some)
        })
        .unwrap();
        let params = defaults::reference(base.clone(), d.geometry).unwrap();
        assert_eq!(
            params.instrument,
            Some(TransmissionInstrument::Gaussian([
                defaults::free(1., Some(0.), Some(20.)),
                Param::Fixed(0.01),
                Param::Fixed(0.)
            ]))
        );
        base.instrument = Some(TransmissionInstrument::Tabulated {
            energies: vec![],
            kernels: vec![],
            reference_ev: 1.,
            width: [Param::Fixed(1.2), Param::Fixed(-0.4)],
        });
        let params = defaults::reference(base.clone(), d.geometry).unwrap();
        let Some(TransmissionInstrument::Tabulated { width, .. }) = params.instrument else {
            panic!()
        };
        assert_eq!(
            width,
            [
                defaults::free(1.2, Some(0.1), Some(10.)),
                defaults::free(-0.4, Some(-1.), Some(1.))
            ]
        );
        base.instrument = Some(TransmissionInstrument::Moderator {
            energy_bounds: [1., 100.],
            grid_shape: [2, 400],
            shape: [0.48, 0.27, 0.1, 0.13, 0.2, 0.3].map(Param::Fixed),
        });
        let params = defaults::reference(base.clone(), d.geometry).unwrap();
        let Some(TransmissionInstrument::Moderator { shape, .. }) = params.instrument else {
            panic!()
        };
        assert_eq!(
            shape,
            [
                defaults::free(0.48, Some(f64::MIN_POSITIVE), None),
                defaults::free(0.27, Some(0.), None),
                defaults::free(0.1, Some(f64::MIN_POSITIVE), None),
                defaults::free(0.13, Some(0.), Some(1.)),
                defaults::free(0.2, Some(0.), None),
                defaults::free(0.3, Some(0.), None),
            ]
        );
        for (a, b) in [(-0.01, 0.2), (0.3, -0.2), (0., 0.2), (0.3, 0.)] {
            base.instrument = Some(TransmissionInstrument::Moderator {
                energy_bounds: [1., 100.],
                grid_shape: [2, 400],
                shape: [a, b, 0.1, 0.13, 0., 0.].map(Param::Fixed),
            });
            let params = defaults::reference(base.clone(), d.geometry).unwrap();
            let Some(TransmissionInstrument::Moderator { shape, .. }) = params.instrument else {
                panic!()
            };
            let [lo_a, lo_b, ..] = shape.map(|p| match p {
                Param::Free {
                    lower: Some(lo),
                    start,
                    ..
                } if start >= lo => lo,
                _ => panic!(),
            });
            assert!(lo_a + lo_b > 0. && lo_a * 10. + lo_b > 0.);
        }
        let mut shape = [Param::Fixed(1.); 6];
        shape[0] = defaults::free(1., Some(0.), Some(2.));
        base.instrument = Some(TransmissionInstrument::Moderator {
            energy_bounds: [1., 100.],
            grid_shape: [2, 400],
            shape,
        });
        let result = defaults::reference(base, d.geometry);
        {
            let result = result.unwrap();
            assert_eq!(
                result.time_zero_us,
                d.geometry.time_zero_us.map(Param::Fixed)
            );
            assert_eq!(
                result.flight_path_m,
                d.geometry.flight_path_m.map(Param::Fixed)
            );
        }
    }
    let mut data = d.clone();
    let mut settings = t.clone();
    settings.spectrum.groups[0].density = Param::Free {
        bound_source: crate::BoundSource::User,
        start: 0.015,
        lower: Some(0.),
        upper: None,
    };
    settings.spectrum.temperature = Some(Param::Free {
        bound_source: crate::BoundSource::User,
        start: 310.,
        lower: Some(1.),
        upper: None,
    });
    settings.spectrum.reference_ev = Some(4.);
    settings.background[3] = Param::Free {
        bound_source: crate::BoundSource::User,
        start: 0.2,
        lower: None,
        upper: None,
    };
    settings.spectrum.energy_range_ev = Some((3., 17.));
    settings.instrument = Some(TransmissionInstrument::Gaussian([
        Param::Fixed(1.5),
        Param::Fixed(0.03),
        Param::Fixed(0.),
    ]));
    data.axis = Axis {
        values: vec![1., 4., 9., 16., 25.],
        unit: EnergyEv,
        kind: BinCenters,
    };
    data.measurement = Measurement::Transmission {
        values: Arc::new(ndarray::Array3::ones((5, 1, 1))),
        uncertainty: Uncertainty::Unweighted,
    };
    for (path, time, path_bounds, time_bounds) in [
        (20., 2., [19., 21.], [-8., 12.]),
        (30., 3., [28.5, 31.5], [-7., 13.]),
    ] {
        data.geometry = Geometry {
            time_zero_us: Some(time),
            flight_path_m: Some(path),
        };
        defaults::sync_geometry(&mut settings, true, time, path);
        let input = Inputs::new(&data, isotopes, &settings, None).unwrap();
        assert_eq!(input.excluded, [true, false, false, false, true]);
        let layout = crate::transmission::layout(&input, &[]).unwrap();
        assert!(matches!(
            layout.densities[0],
            T::Free {
                start: 0.015,
                lower: 0.,
                upper: f64::INFINITY
            }
        ));
        assert!(matches!(
            layout.temperature_k,
            T::Free {
                start: 310.,
                lower: 1.,
                upper: f64::INFINITY
            }
        ));
        assert!(matches!(
            layout.background[3],
            T::Free {
                start: 0.2,
                lower: f64::NEG_INFINITY,
                upper: f64::INFINITY
            }
        ));
        assert_eq!(layout.normalization.reference_ev, 4.);
        assert!(matches!(
            layout.instrument,
            Instrument::Gaussian([T::Fixed(1.5), T::Fixed(0.03), T::Fixed(0.)])
        ));
        for (param, expected, bounds) in [
            (layout.path_m, path, path_bounds),
            (layout.time_zero_us, time, time_bounds),
        ] {
            let T::Free {
                start,
                lower,
                upper,
            } = param
            else {
                panic!("free geometry")
            };
            assert_eq!(start, expected);
            assert_eq!([lower, upper], bounds);
        }
    }
    let mut data = d.clone();
    data.geometry = Geometry {
        time_zero_us: Some(4.),
        flight_path_m: Some(17.),
    };
    let mut settings = c.clone();
    settings.spectrum.groups[0].density = Param::Fixed(0.125);
    settings.spectrum.temperature = Some(Param::Free {
        bound_source: crate::BoundSource::User,
        start: 350.,
        lower: Some(200.),
        upper: Some(500.),
    });
    settings.spectrum.reference_ev = Some(5.);
    settings.spectrum.excluded = vec![false; data.shape().0];
    settings.spectrum.excluded[0] = true;
    settings.background_scales = [Param::Fixed(1.5), Param::Fixed(2.)];
    settings.background_shapes = [
        Some(vec![1.; data.shape().0]),
        Some(vec![2.; data.shape().0]),
    ];
    settings.nodes_per_bin = 8;
    settings.uniform_flux = true;
    let input = Inputs::new(&data, isotopes, &settings, None).unwrap();
    assert!(input.excluded[0] && input.excluded[1..].iter().all(|v| !*v));
    let cal = input.counts_calibration().unwrap();
    assert_eq!(
        (cal.energy_scale.flight_path_m, cal.energy_scale.t0_us),
        (17., 4.)
    );
    let config = crate::counts::config(&input).unwrap();
    let t = config.temperature;
    assert_eq!((t.initial, t.lower, t.upper), (350., 200., 500.));
    let density = config.groups[0].density;
    assert_eq!(
        (density.initial, density.lower, density.upper),
        (0.125, 0.125, 0.125)
    );
    assert_eq!(config.nodes_per_bin, 8);
    assert_eq!(config.reference_energy_ev, Some(5.));
    assert_eq!(config.background_scales.map(|p| p.initial), [1.5, 2.]);
    assert!(config.uniform_flux);
}

pub(super) fn descending_spectra(
    d: &Dataset,
    isotopes: &Isotopes,
    base: &FitSettings,
    clock_times: &[f64],
) {
    use nereids_physics::{
        calibration::Calibration,
        resolution::{GaussianParams, Resolution},
    };
    use nereids_transmission::{
        Layout, Normalization,
        fit::{TransmissionConfig, TransmissionData, fit_transmission},
    };
    let raw_scale = EnergyScale {
        flight_path_m: d.geometry.flight_path_m.unwrap(),
        t0_us: d.geometry.time_zero_us.unwrap(),
    };
    let cal_scale = EnergyScale {
        flight_path_m: raw_scale.flight_path_m + 1.,
        t0_us: raw_scale.t0_us + 0.5,
    };
    let cal = Calibration::new(
        cal_scale,
        Resolution::Gaussian(GaussianParams::new(cal_scale.flight_path_m, 0., 0., 0.).unwrap()),
    );
    let rd = &isotopes[&(26, 56)];
    let materials = vec![vec![(rd.as_ref(), 0.25), (rd.as_ref(), 0.75)]];
    for unit in [TofMicroseconds, EnergyEv] {
        let values: Vec<_> = clock_times
            .iter()
            .rev()
            .map(|&t| match unit {
                TofMicroseconds => t,
                EnergyEv => raw_scale.energy_ev(t),
            })
            .collect();
        let times: Vec<_> = values
            .iter()
            .map(|&v| match unit {
                TofMicroseconds => v,
                EnergyEv => raw_scale.tof_us(v),
            })
            .collect();
        let y: Vec<_> = (0..times.len()).map(|i| 0.45 + 0.002 * i as f64).collect();
        let sigma = vec![0.02; times.len()];
        let mut data = d.clone();
        data.axis = Axis {
            unit,
            kind: BinCenters,
            values,
        };
        let cube =
            |v: Vec<_>| Arc::new(ndarray::Array3::from_shape_vec((times.len(), 1, 1), v).unwrap());
        data.measurement = Measurement::Transmission {
            values: cube(y.clone()),
            uncertainty: Uncertainty::Supplied(cube(sigma.clone())),
        };
        let mut s = base.clone();
        let last = times.len() - 1;
        let (lo, hi) = (
            cal_scale.energy_ev(times[1]),
            cal_scale.energy_ev(times[last - 1]),
        );
        s.spectrum.energy_range_ev = Some((lo, hi));
        s.spectrum.excluded = vec![false; times.len()];
        s.spectrum.excluded[4] = true;
        s.spectrum.reference_ev = Some(4.);
        s.background[0] = Param::Fixed(0.01);
        s.spectrum.groups[0].members = vec![(26, 56, 0.25), (26, 56, 0.75)];
        let excluded: Vec<_> = (0..times.len())
            .map(|i| i == 0 || i == 4 || i == last)
            .collect();
        let mut layout = Layout {
            density_scales: vec![],
            densities: vec![T::Free {
                start: 0.4,
                lower: 0.,
                upper: 2.,
            }],
            temperature_k: T::Fixed(0.),
            normalization: Normalization {
                reference_ev: 4.,
                coefficients: [T::Fixed(1.), T::Fixed(0.), T::Fixed(0.)],
            },
            background: [
                T::Fixed(0.01),
                T::Fixed(0.),
                T::Fixed(0.),
                T::Fixed(0.),
                T::Fixed(0.),
            ],
            time_zero_us: T::Fixed(raw_scale.t0_us),
            path_m: T::Fixed(raw_scale.flight_path_m),
            instrument: Instrument::Gaussian([T::Fixed(0.); 3]),
        };
        layout.apply_calibration(&cal);
        let expected = fit_transmission(
            &TransmissionData {
                times_us: &times,
                bin_edges_us: None,
                incident_flux: None,
                transmission: &y,
                sigma: &sigma,
                excluded: Some(&excluded),
            },
            &TransmissionConfig {
                extend_flux_nearest: false,
                pre_origin_limit: defaults::PRE_ORIGIN_LIMIT,
                groups: &materials,
                layout,
            },
        )
        .unwrap();
        let actual = fit(
            &data,
            &Selection::Pixel(0, 0),
            isotopes,
            &s,
            Some(&cal),
            &|_, _, _| false,
        )
        .unwrap();
        assert!(
            actual
                .predicted
                .iter()
                .map(|v| v.to_bits())
                .eq(expected.predicted.iter().map(|v| v.to_bits()))
        );
        assert!(matches!(actual.statistic,Statistic::ChiSquare(v) if v==expected.chi_square));
        for (a, e) in actual.estimates.iter().zip(expected.parameters) {
            assert_eq!(a.value, e.value);
            assert_eq!(a.standard_error, e.standard_error);
        }
    }
}

pub(super) fn exposure() {
    for invalid in [0., -1., f64::NAN] {
        assert!(resolve_exposure(Some((12., invalid)), None).is_err());
    }
    assert!(
        resolve_exposure(None, None)
            .unwrap_err()
            .to_string()
            .contains("exposure ratio")
    );
    for (charges, over, expected) in [
        (Some((12., 2.)), None, 6.),
        (None, Some(1.), 1.),
        (Some((12., 2.)), Some(0.5), 0.5),
        (Some((1., 0.)), Some(2.), 2.),
    ] {
        assert_eq!(resolve_exposure(charges, over).unwrap().ratio(), expected);
    }
}

pub(super) fn error_details() {
    for (sample, beam) in [(0.0009, 1_000_001.), (2e12, 3e12)] {
        let exposure = resolve_exposure(Some((sample, beam)), None).unwrap();
        assert_eq!(exposure.ratio(), sample / beam);
    }
    for charges in [(f64::MAX, 0.1), (f64::MIN_POSITIVE, f64::MAX)] {
        let error = resolve_exposure(Some(charges), None).unwrap_err();
        assert!(error.to_string().contains("proton charge ratio"));
    }
    for spacing in [Spacing::Linear, Spacing::Log] {
        for n in [0, 1, 2, 10, 99, 100, 50_000, 50_001] {
            assert_eq!(energy_grid(1., 2., n, spacing).is_ok(), n >= 2);
        }
    }
    use nereids_counts::CountsError;
    use nereids_physics::resolution::ResolutionError;
    for (error, summary, detail) in [
        (
            crate::counts::error(CountsError::InvalidInput("invalid bin: 12")),
            "Check the counts and fit settings.",
            "invalid bin: 12",
        ),
        (
            crate::counts::error(CountsError::Physics("cross section at 34 eV".into())),
            "The count prediction is invalid. Check the fit range and pulse settings.",
            "cross section at 34 eV",
        ),
        (
            AnalysisError::from(ResolutionError::InvalidFormat("missing column 3".into())),
            "Check the pulse shape and resolution grid.",
            "missing column 3",
        ),
        (
            AnalysisError::from(ResolutionError::FlightGrid(
                nereids_counts::GridError::ZeroNodes,
            )),
            "Check the detector times and bin edges.",
            "each cell requires at least one quadrature node",
        ),
    ] {
        assert_eq!(error.summary(), summary);
        assert!(error.detail().contains(detail), "{error}");
    }
}

pub(super) fn solver_errors(cases: &mut Vec<AnalysisError>) {
    use nereids_counts::{CountsError as C, GridError};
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
            crate::transmission::analysis_error(T::Model(M::Resolution(r.clone())))
        );
        cases.push(r.into());
    }
    let last = |iterations| LastIterate {
        response_error: None,
        parameters: vec![],
        refinement_level: 0,
        cancelled: false,
        moving: vec![],
        insensitive: vec![],
        chi_square: 1.,
        iterations,
    };
    cases.extend(
        [
            T::InvalidInput,
            T::NoResonance,
            T::InvalidReference,
            T::InvalidSigma { point: 0 },
            T::NonFinitePrediction { point: 1 },
            T::NonFiniteJacobian {
                point: 1,
                role: role.to_string(),
            },
            T::InsufficientPoints {
                included: 3,
                free: 4,
            },
            T::LostSensitivity {
                role: role.to_string(),
            },
            T::SingularNormalMatrix,
            T::ArithmeticOverflow,
            T::IterationLimit(last(2)),
            T::IterationLimit(last(1)),
            T::IterationLimit(last(0)),
            T::NoProgress(last(2)),
            T::GridNotConverged {
                level: 3,
                max_grid_shift: Some(0.2),
            },
            T::Model(M::InvalidConfiguration("normalization reference energy")),
            T::Model(M::OutsideBounds(role.to_string())),
            T::Model(M::InvalidTimes),
            T::Model(M::NonFiniteOutput),
            T::Model(M::DifferenceStep(role.to_string())),
            T::Model(M::CrossSection(
                nereids_physics::xs::CrossSectionError::InvalidEnergy(-1.),
            )),
        ]
        .into_iter()
        .map(|e| {
            let input = matches!(
                e,
                T::InsufficientPoints { .. } | T::Model(M::OutsideBounds(_))
            );
            let result = crate::transmission::analysis_error(e);
            if input {
                assert!(matches!(&result, AnalysisError::Input(d) if d.context.is_some()));
            }
            result
        }),
    );
    let last = |iterations| nereids_counts::CountsStop {
        response_error: None,
        last_invalid: None,
        omission: None,
        refinement_level: 0,
        parameter_names: vec![],
        moving: vec![],
        insensitive: vec![],
        active_bounds: vec![],
        cancelled: false,
        parameters: vec![],
        deviance: 2.,
        iterations,
    };
    cases.extend(
        [
            C::EdgesRequired,
            C::InvalidInput("missing time bins"),
            C::Unidentifiable("density"),
            C::UnidentifiableParameters("density and amplitude".into()),
            C::NoCounts,
            C::NumericalRange,
            C::DerivativeWorker {
                parameter: role.to_string(),
                reason: "panicked",
            },
            C::GridNotConverged {
                max_grid_shift: 0.2,
            },
            C::IterationLimit(last(2)),
            C::IterationLimit(last(1)),
            C::IterationLimit(last(0)),
            C::NoProgress(last(2)),
            C::Physics("invalid neutron energy".into()),
            C::Grid(GridError::TooFewEdges),
        ]
        .into_iter()
        .map(crate::counts::error),
    );
}

pub(super) fn parallel_maps(
    d: &Dataset,
    mask: &Array2<bool>,
    isotopes: &Isotopes,
    settings: &FitSettings,
) {
    let mut selected = mask.clone();
    selected[[0, 1]] = false;
    let mut exclusions = ndarray::Array3::from_elem(d.shape(), false);
    exclusions[[1, 0, 2]] = true;
    let excluded = (settings.path == FitPath::Transmission).then_some(&exclusions);
    let run = |threads, stop| {
        let mut settings = settings.clone();
        settings.threads = Some(threads);
        let last = std::cell::Cell::new(0);
        let (report, _) = map_with_region(
            d,
            &selected,
            isotopes,
            &settings,
            None,
            &|done, total, _| {
                assert_eq!(total, 8);
                assert!(last.replace(done) <= done);
                done == stop
            },
            excluded,
        )
        .unwrap();
        report
    };
    for stop in [usize::MAX, 5] {
        let serial = run(1, stop);
        let parallel = run(3, stop);
        assert_eq!(serial.complete, stop == usize::MAX);
        assert_eq!(serial.status_counts["masked"], 1);
        assert!(serial.pixel(0, 1).is_none());
        assert!(serial.pixel(0, 4).unwrap().is_err());
        assert_eq!(
            serial.status_counts["fitted"],
            if serial.complete { 7 } else { 4 }
        );
        if !serial.complete {
            assert!(serial.status.row(0).iter().skip(6).all(|&v| v == UNVISITED));
        }
        if excluded.is_some() {
            assert_eq!(
                serial.degrees_of_freedom[[0, 2]] + 1,
                serial.degrees_of_freedom[[0, 0]]
            );
        }
        same_map(&serial, &parallel);
    }
}

fn same_map(serial: &MapReport, parallel: &MapReport) {
    let bits = |plane: &Array2<f64>| plane.mapv(f64::to_bits);
    assert_eq!(serial.complete, parallel.complete);
    assert_eq!(serial.status, parallel.status);
    assert_eq!(serial.failure_messages, parallel.failure_messages);
    assert_eq!(serial.solver_failures, parallel.solver_failures);
    assert_eq!(serial.status_counts, parallel.status_counts);
    assert_eq!(serial.degrees_of_freedom, parallel.degrees_of_freedom);
    assert_eq!(serial.iterations, parallel.iterations);
    assert_eq!(serial.termination, parallel.termination);
    assert_eq!(serial.refinement_level, parallel.refinement_level);
    assert_eq!(serial.dropped_bins, parallel.dropped_bins);
    assert_eq!(serial.domain_excluded, parallel.domain_excluded);
    assert_eq!(bits(&serial.statistic), bits(&parallel.statistic));
    assert_eq!(bits(&serial.max_shift), bits(&parallel.max_shift));
    assert_eq!(bits(&serial.reference_ev), bits(&parallel.reference_ev));
    assert_eq!(
        serial.max_pre_origin_fraction.as_ref().map(bits),
        parallel.max_pre_origin_fraction.as_ref().map(bits)
    );
    assert_eq!(
        serial.provenance.incident_flux,
        parallel.provenance.incident_flux
    );
    assert_eq!(serial.uniform_fallback_bins, parallel.uniform_fallback_bins);
    assert_eq!(serial.names, parallel.names);
    assert_eq!(serial.parameter_names, parallel.parameter_names);
    assert_eq!(serial.estimates.len(), parallel.estimates.len());
    for (name, a) in &serial.estimates {
        let b = &parallel.estimates[name];
        assert_eq!(bits(&a.value), bits(&b.value));
        assert_eq!(bits(&a.standard_error), bits(&b.standard_error));
        assert_eq!(a.bound, b.bound);
        assert_eq!(a.determined, b.determined);
    }
}

pub(super) fn ratio_plot(fit: &FitReport) {
    let mut fit = fit.clone();
    std::sync::Arc::make_mut(&mut fit.provenance).exposure = Some(RecordedExposure::Override(2.));
    let arms = std::sync::Arc::make_mut(fit.counts.as_mut().unwrap());
    arms.sample = vec![6, 12, 14, 0];
    arms.open = vec![0, 8, 7, 4];
    arms.expected_sample = vec![4., 10., 9., 2.];
    arms.expected_open = vec![2., 8., 6., 0.];
    fit.residuals.values = vec![Some(1.), Some(0.), None, Some(-1.)];
    let saved = (
        fit.estimates[0].value.to_bits(),
        arms.half_deviance.to_bits(),
    );
    let view = count_ratios(&fit).unwrap();
    assert_eq!(view.observed, [None, Some(0.75), Some(1.), Some(0.)]);
    assert_eq!(view.predicted, [Some(1.), Some(0.625), Some(0.75), None]);
    assert_eq!(view.differences.values, [None, Some(0.125), None, None]);
    assert_eq!(view.differences.rms, Some(0.125));
    assert_eq!(fit.estimates[0].value.to_bits(), saved.0);
    assert_eq!(
        fit.counts.as_ref().unwrap().half_deviance.to_bits(),
        saved.1
    );
}
