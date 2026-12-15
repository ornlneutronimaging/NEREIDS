use super::*;

pub(in crate::tests) fn error_details() {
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

pub(in crate::tests) fn solver_errors(cases: &mut Vec<AnalysisError>) {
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

pub(in crate::tests) fn file_errors(cases: &mut Vec<AnalysisError>) {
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
}
