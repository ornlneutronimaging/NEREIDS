#[expect(
    dead_code,
    reason = "The shared fixture also prepares inputs used only in the desktop walkthrough"
)]
#[path = "../apps/gui/src/walkthrough/fixture.rs"]
mod fixture;
use nereids_analysis::{
    Axis, Dataset, FitGroup, FitPath, FitSettings, Geometry, Isotopes, Measurement, Param, Rect,
    Selection, Statistic, fit,
};
use nereids_core::units::EnergyScale;
use nereids_counts as counts;
use nereids_io::settings::TransmissionInstrument;
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
use nereids_transmission::{
    Instrument, Layout, Normalization, Parameter as T,
    fit::{TransmissionConfig, TransmissionData, fit_transmission},
};
use std::{path::Path, sync::Arc};

fn dataset(dir: &Path, reference: bool) -> Dataset {
    let load = |name: &str| {
        Arc::new(
            nereids_io::tiff::load(&dir.join(name), None, &Default::default())
                .unwrap()
                .0,
        )
    };
    let (sample, open) = if reference {
        ("reference.tif", "reference-open.tif")
    } else {
        ("sample.tif", "open.tif")
    };
    Dataset {
        axis: Axis {
            values: (0..=fixture::BINS).map(fixture::edge).collect(),
            unit: SpectrumUnit::TofMicroseconds,
            kind: SpectrumValueKind::BinEdges,
        },
        geometry: Geometry {
            time_zero_us: Some(fixture::T0_US),
            flight_path_m: Some(fixture::PATH_M),
        },
        incident_flux: None,
        measurement: Measurement::Counts {
            sample: load(sample),
            open_beam: load(open),
            exposure: nereids_analysis::Exposure::Override(1.),
        },
        pixel_mask: None,
        endf_library: None,
        detected_count: 0,
    }
}

fn compare(
    dataset: &Dataset,
    selection: &Selection,
    isotopes: &Isotopes,
    config: &FitSettings,
    reference: bool,
) {
    let scale = EnergyScale {
        t0_us: fixture::T0_US,
        flight_path_m: fixture::PATH_M,
    };
    let resolution = nereids_physics::resolution::Resolution::Gaussian(
        nereids_physics::resolution::GaussianParams::new(fixture::PATH_M, 1., 0.01, 0.).unwrap(),
    );
    let edges = &dataset.axis.values;
    let times = edges
        .windows(2)
        .map(|e| e[0].midpoint(e[1]))
        .collect::<Vec<_>>();
    let Measurement::Counts {
        sample, open_beam, ..
    } = &dataset.measurement
    else {
        unreachable!()
    };
    let pixels: Vec<_> = match selection {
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
    match config.path {
        FitPath::Transmission => {
            let pair = nereids_analysis::normalize(
                sample,
                open_beam,
                nereids_analysis::Exposure::Override(1.),
                false,
            )
            .unwrap()
            .data;
            let data = Dataset {
                measurement: Measurement::Transmission {
                    values: pair.transmission.into(),
                    uncertainty: nereids_analysis::Uncertainty::Supplied(pair.uncertainty.into()),
                },
                ..dataset.clone()
            };
            let actual = fit(&data, selection, isotopes, config, None, &|_, _, _| false).unwrap();
            let (values, sigma): (Vec<_>, Vec<_>) = (0..sample.dim().0)
                .map(|k| {
                    let (mut sum, mut error, mut n) = (0., 0_f64, 0.);
                    for &(y, x) in &pixels {
                        let o = open_beam[[k, y, x]];
                        if o > 0. {
                            let s = sample[[k, y, x]];
                            let ratio = s / o;
                            sum += ratio;
                            error = error.hypot(
                                ((1. / o).powi(2)
                                    * (if s == 0. { 0.5 } else { s } + ratio.powi(2) * o))
                                    .sqrt(),
                            );
                            n += 1.;
                        }
                    }
                    if n == 0. {
                        (0., f64::INFINITY)
                    } else {
                        (sum / n, error / n)
                    }
                })
                .unzip();
            let groups = [
                vec![(isotopes[&(26, 56)].as_ref(), 1.)],
                vec![(isotopes[&(9, 19)].as_ref(), 1.)],
            ];
            let layout = Layout {
                density_scales: vec![],
                densities: config
                    .spectrum
                    .groups
                    .iter()
                    .map(|g| T::density(g.density.start()))
                    .collect(),
                temperature_k: if matches!(config.spectrum.temperature, Some(Param::Free { .. })) {
                    T::Free {
                        start: fixture::TEMPERATURE_K,
                        lower: 1.,
                        upper: f64::INFINITY,
                    }
                } else {
                    T::Fixed(fixture::TEMPERATURE_K)
                },
                normalization: Normalization::new(
                    [
                        T::Free {
                            start: 1.,
                            lower: 0.5,
                            upper: 1.5,
                        },
                        T::Fixed(0.),
                        T::Fixed(0.),
                    ],
                    None,
                    &times,
                    scale,
                    None,
                )
                .unwrap(),
                background: [T::Fixed(0.); 5],
                time_zero_us: T::Fixed(fixture::T0_US),
                path_m: T::Fixed(fixture::PATH_M),
                instrument: Instrument::Gaussian([1., 0.01, 0.].map(T::Fixed)),
            };
            let input = TransmissionData {
                times_us: &times,
                bin_edges_us: Some(edges),
                incident_flux: None,
                transmission: &values,
                sigma: &sigma,
                excluded: None,
            };
            let mut direct = TransmissionConfig {
                pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
                groups: &groups,
                layout,
            };
            let expected = fit_transmission(&input, &direct).unwrap();
            if reference {
                direct.layout.time_zero_us = T::Free {
                    start: fixture::T0_US,
                    lower: fixture::T0_US - 10.,
                    upper: fixture::T0_US + 10.,
                };
                direct.layout.instrument = Instrument::Gaussian([
                    T::Free {
                        start: 1.,
                        lower: 0.,
                        upper: 20.,
                    },
                    T::Fixed(0.01),
                    T::Fixed(0.),
                ]);
                let expected = nereids_transmission::fit::calibrate_transmission(
                    &input,
                    &nereids_transmission::fit::Reference {
                        densities: &fixture::REFERENCE,
                        temperature_k: fixture::TEMPERATURE_K,
                    },
                    &direct,
                )
                .unwrap();
                compare_calibration(&data, selection, isotopes, config, expected);
            }
            assert_eq!(actual.estimates.len(), expected.parameters.len());
            for (report, parameter) in actual.estimates.iter().zip(expected.parameters) {
                assert_eq!(report.value, parameter.value);
                assert_eq!(report.standard_error, parameter.standard_error);
            }
            assert!(matches!(actual.statistic,Statistic::ChiSquare(v) if v==expected.chi_square));
            assert_eq!(actual.degrees_of_freedom, expected.degrees_of_freedom);
            assert_eq!(actual.predicted, expected.predicted);
        }
        FitPath::Counts => {
            let actual = fit(dataset, selection, isotopes, config, None, &|_, _, _| false).unwrap();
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
            let input = counts::CountsData {
                bin_edges_us: edges.clone().into(),
                sample,
                open,
                exposure_ratio: 1.,
                ..Default::default()
            };
            let groups = config
                .spectrum
                .groups
                .iter()
                .map(|g| {
                    let (z, a, _) = g.members[0];
                    counts::CountsGroup {
                        density_scale: 1.,
                        members: vec![(isotopes[&(z, a)].clone(), 1.)],
                        density: counts::Parameter {
                            initial: g.density.start(),
                            lower: 0.,
                            upper: f64::INFINITY,
                        },
                    }
                })
                .collect();
            let temperature = if matches!(config.spectrum.temperature, Some(Param::Free { .. })) {
                counts::Parameter {
                    initial: fixture::TEMPERATURE_K,
                    lower: 1.,
                    upper: f64::INFINITY,
                }
            } else {
                counts::Parameter::fixed(fixture::TEMPERATURE_K)
            };
            let direct = counts::CountsConfig {
                groups,
                normalization: [
                    counts::Parameter {
                        initial: 1.,
                        lower: 0.5,
                        upper: 1.5,
                    },
                    counts::Parameter::fixed(0.),
                    counts::Parameter::fixed(0.),
                ],
                ..counts::CountsConfig::new(temperature)
            };
            let expected = counts::fit_counts(
                &input,
                &counts::Calibration::new(scale, resolution),
                &direct,
            )
            .unwrap();
            if reference {
                use counts::Parameter as P;
                let mut composition = direct.groups.clone();
                for g in &mut composition {
                    g.density = P::fixed(g.density.initial);
                }
                let reference = counts::Reference {
                    composition,
                    temperature_k: fixture::TEMPERATURE_K,
                    t0_us: P::fixed(fixture::T0_US),
                    flight_path_m: P {
                        initial: fixture::PATH_M,
                        lower: fixture::PATH_M * 0.95,
                        upper: fixture::PATH_M * 1.05,
                    },
                    kernel: counts::CalibrationKernel::Gaussian([
                        P {
                            initial: 1.,
                            lower: 0.,
                            upper: 20.,
                        },
                        P::fixed(0.01),
                        P::fixed(0.),
                    ]),
                };
                compare_calibration(
                    dataset,
                    selection,
                    isotopes,
                    config,
                    counts::calibrate_counts(&input, &reference, &direct).unwrap(),
                );
            }
            let report = actual.counts.as_ref().unwrap();
            assert_eq!(report.densities, expected.densities);
            assert_eq!(report.expected_open, expected.expected_open);
            assert_eq!(report.expected_sample, expected.expected_sample);
            assert_eq!(actual.covariance, expected.covariance);
            assert_eq!(actual.degrees_of_freedom, expected.degrees_of_freedom);
            assert!(
                matches!(actual.statistic,Statistic::Deviance(v) if v==2.*expected.half_deviance)
            );
        }
    }
}

fn compare_calibration(
    dataset: &Dataset,
    selection: &Selection,
    isotopes: &Isotopes,
    settings: &FitSettings,
    (expected, stats): (
        nereids_physics::calibration::Calibration,
        nereids_physics::calibration::CalibrationStatistics,
    ),
) {
    let mut settings = settings.clone();
    settings.reference = Some(nereids_analysis::ReferenceValues {
        temperature_k: Some(fixture::TEMPERATURE_K),
        densities: fixture::REFERENCE.map(Some).to_vec(),
    });
    let r =
        nereids_analysis::calibrate(dataset, selection, isotopes, &settings, None, &|_, _, _| {
            false
        })
        .unwrap();
    assert_eq!(
        r.calibration,
        nereids_analysis::calibration::save(&expected)
    );
    assert_eq!(
        r.standard_errors,
        nereids_analysis::calibration::standard_errors(&expected)
    );
    assert_eq!(r.degrees_of_freedom, stats.degrees_of_freedom);
    assert_eq!(r.iterations, stats.iterations);
    assert_eq!(r.termination, stats.termination);
    use nereids_physics::calibration::FitStatistic;
    match (r.statistic, stats.statistic) {
        (Statistic::ChiSquare(a), FitStatistic::ChiSquare(b))
        | (Statistic::Deviance(a), FitStatistic::Deviance(b)) => assert_eq!(a, b),
        _ => panic!("statistic kind differs"),
    }
}

#[test]
#[ignore = "slow: fit generated two-isotope TIFF measurements with both analysis and direct library calls"]
fn seeded_walkthrough_fits() {
    let dir = tempfile::tempdir().unwrap();
    fixture::generate(dir.path());
    let isotopes = Isotopes::from([
        ((26, 56), Arc::new(fixture::material(26, 56))),
        ((9, 19), Arc::new(fixture::material(9, 19))),
    ]);
    for reference in [false, true] {
        let d = dataset(dir.path(), reference);
        for path in [FitPath::Transmission, FitPath::Counts] {
            let mut config = nereids_analysis::defaults::fit(vec![], path);
            config.spectrum.calibrate_time_zero = path == FitPath::Transmission;
            config.spectrum.calibrate_flight_path = path == FitPath::Counts;
            config.spectrum.temperature = Some(Param::Fixed(fixture::TEMPERATURE_K));
            config.instrument = Some(TransmissionInstrument::Gaussian(
                [1., 0.01, 0.].map(Param::Fixed),
            ));
            for (selection, truth) in [
                (Selection::Pixel(0, 0), fixture::THIN),
                (
                    Selection::Region(vec![Rect {
                        y_start: 0,
                        y_end: fixture::SIDE,
                        x_start: fixture::SIDE / 2,
                        x_end: fixture::SIDE,
                    }]),
                    fixture::THICK,
                ),
            ] {
                if !reference && matches!(selection, Selection::Region(_)) {
                    config.spectrum.temperature = Some(Param::Free {
                        start: fixture::TEMPERATURE_K,
                        lower: Some(1.),
                        upper: None,
                    });
                }
                let densities = if reference { fixture::REFERENCE } else { truth };
                config.spectrum.groups = [(26, 56, "Fe-56"), (9, 19, "F")]
                    .into_iter()
                    .zip(densities)
                    .map(|((z, a, name), v)| FitGroup {
                        subset: None,
                        name: name.into(),
                        members: vec![(z, a, 1.)],
                        density: nereids_analysis::defaults::density(v),
                    })
                    .collect();
                compare(
                    &d,
                    &selection,
                    &isotopes,
                    &config,
                    reference && matches!(selection, Selection::Pixel(..)),
                );
            }
        }
    }
}
