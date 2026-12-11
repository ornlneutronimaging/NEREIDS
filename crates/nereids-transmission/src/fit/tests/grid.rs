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
    let fe = isotope(26, 56, 55., 48.);
    let fluorine = isotope(9, 19, 19., 58.);
    let mut l = thermometry();
    l.densities = [0.00022, 0.00040].map(Parameter::density).to_vec();
    l.time_zero_us = Fixed(2.);
    l.instrument = Instrument::Gaussian([Fixed(1.), Fixed(0.01), Fixed(0.)]);
    let cfg = TransmissionConfig {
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
    assert!(matches!(joint(2., 1e-12),
        Err(TransmissionError::GridNotConverged { max_grid_shift: Some(max_grid_shift), .. }) if max_grid_shift > 0.1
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
    let cube = TransmissionCube {
        times_us: &times,
        bin_edges_us: Some(&edges),
        incident_flux: None,
        rows: 8,
        columns: 16,
        transmission: &values,
        sigma: &expected_sigma,
        excluded: None,
    };
    let mean_pull = |cube: &TransmissionCube<'_>| {
        let map = map_transmission(
            cube,
            &cfg,
            &Progress {
                cancel: &|_, _| false,
            },
        )
        .unwrap();
        assert!(map.complete);
        let n = map.pixels.len() as f64;
        let mut sum = [0.; 2];
        for result in map.pixels {
            let f = result.unwrap();
            for ((s, p), truth) in sum.iter_mut().zip(&f.parameters).zip([0.00025, 0.00045]) {
                *s += (p.value - truth) / p.standard_error.unwrap();
            }
        }
        sum.map(|x| x / n)
    };
    let mean_limit = 3. / ((cube.rows * cube.columns) as f64).sqrt();
    let fixed = mean_pull(&cube);
    let observed = mean_pull(&TransmissionCube {
        sigma: &observed_sigma,
        ..cube
    });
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

    let rows: Vec<[f64; 5]> = include_str!("../../../tests/data/saturated.csv")
        .lines()
        .map(|line| {
            line.split(',')
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
        .collect();
    let mut worst = 0_f64;
    let mut minimum = 1_f64;
    for case in rows.chunk_by(|a, b| a[..2] == b[..2]) {
        let mut edges: Vec<_> = case.iter().map(|r| r[2]).collect();
        edges.push(case.last().unwrap()[3]);
        let timing = case[0][0];
        let density = case[0][1];

        let times: Vec<_> = edges.windows(2).map(|w| w[0].midpoint(w[1])).collect();
        let cfg = TransmissionConfig {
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
