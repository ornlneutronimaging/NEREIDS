use super::*;

fn isotope(z: u32, a: u32, awr: f64, centre: f64) -> ResonanceData {
    let mut m = resonance();
    m.isotope = Isotope::new(z, a).unwrap();
    m.za = z * 1000 + a;
    m.awr = awr;
    m.smooth.clear();
    let range = &mut m.ranges[0];
    range.scattering_radius = 1e-5;
    range.l_groups[0].awr = awr;
    let line = &mut range.l_groups[0].resonances[0];
    line.energy = centre;
    line.gn = 0.15;
    line.gg = 0.8;
    m
}

fn joint(dt: f64, sigma: f64) -> Result<TransmissionFit, TransmissionError> {
    grid_fit(dt, sigma, false)
}

fn grid_fit(
    dt: f64,
    sigma: f64,
    amplitude_only: bool,
) -> Result<TransmissionFit, TransmissionError> {
    let fe = isotope(26, 56, 55., 48.);
    let fluorine = isotope(9, 19, 19., 58.);
    let mut l = thermometry();
    l.densities = [0.00022, 0.00040].map(Parameter::density).to_vec();
    if amplitude_only {
        l.densities = vec![Fixed(0.00025), Fixed(0.00045)];
        l.temperature_k = Fixed(296.);
        l.normalization.coefficients[0] = Free {
            start: 1.,
            lower: 0.,
            upper: 2.,
        };
    }
    l.time_zero_us = Fixed(2.);
    l.instrument = Instrument::Gaussian([Fixed(1.), Fixed(0.01), Fixed(0.)]);
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&fe, 1.)], vec![(&fluorine, 1.)]],
        layout: l,
    };
    let (t, y): (Vec<_>, Vec<_>) = include_str!("../../../tests/data/grid_points.csv")
        .lines()
        .map(|line| {
            line.split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        })
        .filter(|row| row[0] == dt)
        .map(|row| (row[1], row[2]))
        .unzip();
    fit_transmission(&spectrum(&t, &y, &vec![sigma; t.len()]), &cfg)
}

#[test]
#[ignore = "slow: free-gas quadrature across three detector widths"]
fn joint_grid_recovery() {
    for dt in [0.125, 0.25, 2.] {
        let fit = joint(dt, 0.001).unwrap();
        for (p, n) in fit.parameters.iter().zip([0.00025, 0.00045]) {
            assert!((p.value / n - 1.).abs() < 1e-5);
        }
        assert!((fit.parameters[2].value - 296.).abs() < 0.05);
        assert!(fit.max_grid_shift.unwrap() < 0.1 && fit.refinement_level <= 5);
    }
}

#[test]
#[ignore = "slow: successive refinements of the joint thermometry fit"]
fn grid_limit_returns_shift() {
    let fit = joint(2., 1e-8).unwrap();
    assert!(fit.refinement_level > 0 && fit.max_grid_shift.unwrap() <= 0.1);
    // A nonlinear search may exhaust precision before reaching the grid limit.
    match joint(2., 1e-12) {
        Err(TransmissionError::NoProgress(s)) => {
            assert!(!s.cancelled && s.response_error.is_none() && s.insensitive.is_empty());
            assert!(!s.moving.is_empty() && s.chi_square.is_finite());
        }
        Err(TransmissionError::GridNotConverged {
            max_grid_shift: Some(shift),
            ..
        }) => assert!(shift > 0.1),
        other => panic!("expected an unresolved fit, got {other:?}"),
    }
    let result = grid_fit(2., 1e-12, true);
    assert!(matches!(result,
        Err(TransmissionError::GridNotConverged { level:5, max_grid_shift: Some(max_grid_shift) }) if max_grid_shift > 0.1
    ));
}

#[test]
fn poisson_ratio_weight_bias() {
    let mut rows = include_str!("../../../tests/data/weight_bias.csv")
        .lines()
        .map(|line| {
            line.split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        });
    let analytic = rows.next().unwrap();
    let beam = rows.next().unwrap();
    let expected = rows.next().unwrap();
    assert!((expected[10] - 0.5421745991000926).abs() < 1e-9);
    let mut values = Vec::new();
    let mut observed_sigma = Vec::new();
    let mut expected_sigma = Vec::new();
    for pixel in rows {
        assert_eq!(pixel.len(), 2 * beam.len());
        for ((pair, &b), &t) in pixel.as_chunks::<2>().0.iter().zip(&beam).zip(&expected) {
            let y = pair[0] / pair[1];
            values.push(y);
            observed_sigma.push((y * (1. + y) / pair[1]).sqrt());
            expected_sigma.push((t * (1. + t) / b).sqrt());
        }
    }
    let fe = isotope(26, 56, 55., 48.);
    let fluorine = isotope(9, 19, 19., 58.);
    let cfg = TransmissionConfig {
        extend_flux_nearest: false,
        pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
        groups: &[vec![(&fe, 1.)], vec![(&fluorine, 1.)]],
        layout: Layout {
            densities: [0.00022, 0.00040].map(Parameter::density).to_vec(),
            temperature_k: Fixed(296.),
            time_zero_us: Fixed(2.),
            instrument: Instrument::Gaussian([Fixed(1.), Fixed(0.01), Fixed(0.)]),
            ..layout()
        },
    };
    let edges: Vec<_> = (0..=beam.len()).map(|i| 221. + 2. * i as f64).collect();
    let times: Vec<_> = edges.windows(2).map(|e| e[0].midpoint(e[1])).collect();
    let pixels = values.len() / beam.len();
    values.extend_from_within(..);
    let mut sigma = expected_sigma;
    sigma.extend(observed_sigma);
    let cube = TransmissionCube {
        times_us: &times,
        bin_edges_us: Some(&edges),
        incident_flux: None,
        rows: 2,
        columns: pixels,
        transmission: &values,
        sigma: &sigma,
        excluded: None,
    };
    let map = map_transmission(
        &cube,
        &cfg,
        &Progress {
            cancel: &|_, _| false,
        },
    )
    .unwrap();
    assert!(map.complete);
    let mean_pull = |row: &[Result<TransmissionFit, TransmissionError>]| {
        let mut sum = [0.; 2];
        for result in row {
            let f = result.as_ref().unwrap();
            for ((s, p), truth) in sum.iter_mut().zip(&f.parameters).zip([0.00025, 0.00045]) {
                *s += (p.value - truth) / p.standard_error.unwrap();
            }
        }
        sum.map(|x| x / row.len() as f64)
    };
    let mean_limit = 3. / (pixels as f64).sqrt();
    let (fixed, observed) = map.pixels.split_at(pixels);
    let fixed = mean_pull(fixed);
    let observed = mean_pull(observed);
    for k in 0..2 {
        assert!(fixed[k].abs() < mean_limit, "fixed mean pull {}", fixed[k]);
        assert!(observed[k] > fixed[k]);
        assert!(
            (0.5 * analytic[k]..=2. * analytic[k]).contains(&observed[k]),
            "observed mean pull {} vs {}",
            observed[k],
            analytic[k]
        );
    }
}

#[test]
fn saturated_detector_bins() {
    let mut m = isotope(26, 56, 55., 48.);
    m.ranges[0].energy_high = 1e6;
    m.ranges[0].energy_low = 0.0001;
    m.ranges[0].l_groups[0].resonances[0].gn = 0.015;
    m.ranges[0].l_groups[0].resonances[0].gg = 0.08;

    let rows: Vec<[f64; 7]> = include_str!("../../../tests/data/saturated.csv")
        .lines()
        .map(|line| {
            line.split(',')
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
        .collect();
    doppler_detector_bins(&rows);
    let rows = &rows[..rows.partition_point(|r| r[5] == 0.)];
    let mut worst = 0_f64;
    let mut minimum = 1_f64;
    for case in rows.chunk_by(|a, b| a[..2] == b[..2]) {
        let mut edges: Vec<_> = case.iter().map(|r| r[2]).collect();
        edges.push(case.last().unwrap()[3]);
        let timing = case[0][0];
        let density = case[0][1];

        let times: Vec<_> = edges.windows(2).map(|w| w[0].midpoint(w[1])).collect();
        let cfg = TransmissionConfig {
            extend_flux_nearest: false,
            pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
            groups: &[vec![(&m, 1.)]],
            layout: Layout {
                densities: vec![Fixed(density)],
                instrument: Instrument::Gaussian([Fixed(timing), Fixed(0.), Fixed(0.)]),
                ..layout()
            },
        };
        let values = predict_sampled_transmission(&times, Some(&edges), None, &cfg).unwrap();

        for (value, row) in values.iter().zip(case) {
            minimum = minimum.min(*value);
            worst = worst.max((value - row[4]).abs());
        }
    }
    assert!(
        minimum >= 0. && worst < 1e-6,
        "minimum {minimum:e}, maximum absolute error {worst:e}"
    );
}

fn doppler_detector_bins(rows: &[[f64; 7]]) {
    use nereids_physics::resolution::GaussianParams;
    let scale = EnergyScale::nominal(25.);
    let mut maximum = 0_f64;
    for case in rows[rows.partition_point(|r| r[5] == 0.)..].chunk_by(|a, b| a[5..] == b[5..]) {
        let ratio = case[0][5];
        let decay = case[0][6];
        let resolution =
            Resolution::Gaussian(GaussianParams::new(25., case[0][0], 0., decay).unwrap());
        let mut edges: Vec<_> = case.chunks_exact(6).map(|r| r[0][2]).collect();
        edges.push(case.last().unwrap()[3]);
        let q = resolution
            .detector_quadrature(&edges, &[], &[(6.67, 0.054)], 0, 4)
            .unwrap();
        let profile = |x: f64| {
            // Fourier inversion of exp(-k²/4 - Γ|k|/2) for a unit Doppler width.
            (0..=1536)
                .map(|i| {
                    let k = f64::from(i) / 128.;
                    let weight = if i == 0 || i == 1536 {
                        1.
                    } else if i % 2 == 0 {
                        2.
                    } else {
                        4.
                    };
                    weight * (-k * k / 4. - ratio * k / 2.).exp() * (k * x).cos()
                })
                .sum::<f64>()
        };
        let peak = profile(0.);
        let sigma = q
            .interpolate(
                q.source_nodes()
                    .iter()
                    .map(|&t| profile((scale.energy_ev(t) - 6.67) / 0.054) / peak)
                    .collect(),
            )
            .unwrap();
        let mut worst = [0_f64; 6];
        for (d, error) in worst.iter_mut().enumerate() {
            let mut sum = vec![0.; edges.len() - 1];
            let mut mass = vec![0.; sum.len()];
            for (s, row) in sigma.iter().zip(&q.response) {
                let transmission = (-case[d][1] * s).exp();
                for &(bin, w) in row {
                    sum[bin] += w * transmission;
                    mass[bin] += w;
                }
            }
            for (i, bin) in case.chunks_exact(6).enumerate() {
                for value in [sum[i] / mass[i], sum[i] / (edges[i + 1] - edges[i])] {
                    *error = error.max((value - bin[d][4]).abs());
                }
            }
            maximum = maximum.max(*error);
        }
        eprintln!("ratio {ratio} decay {decay} errors {worst:?}");
    }
    assert!(maximum < 1e-6, "{maximum:e}");
}
