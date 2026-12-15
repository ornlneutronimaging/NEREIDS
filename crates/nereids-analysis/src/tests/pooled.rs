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
