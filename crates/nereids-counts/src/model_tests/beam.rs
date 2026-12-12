use super::*;

pub(super) fn edges_and_mask() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../../../../tests/support/beam_edges.json")).unwrap();
    let vector = |name: &str| -> Vec<f64> { serde_json::from_value(oracle[name].clone()).unwrap() };
    let edges = vector("edges");
    let mut d = data(edges.len() - 1);
    d.bin_edges_us = edges.into();
    let mut mask = vec![false; d.open.len()];
    for i in oracle["mask"].as_array().unwrap() {
        mask[i.as_u64().unwrap() as usize] = true;
    }
    d.open = d
        .bin_edges_us
        .windows(2)
        .map(|w| ((w[1] - w[0]) * 1e5).round() as u64)
        .collect();
    d.excluded = Some(mask.into());
    let c = calibration();
    let mut cfg = config();
    cfg.interior_knots = 3;
    cfg.nodes_per_bin = 12;
    cfg.beam = Beam::Free;
    let fitted = fit_open_beam_shape(d.clone(), &c, &cfg).unwrap();
    assert_eq!(fitted.knots_us, vector("knots"));
    let shape = BeamShape {
        coefficients: vector("coefficients"),
        ..fitted
    };
    cfg.beam = Beam::FixedShape(shape);
    d.excluded = None;
    let m = CountsModel::new(&d, &c, &cfg).unwrap();
    let p: Vec<_> = m.parameters.iter().map(|p| p.initial).collect();
    let (open, sample) = m.predict(&p).unwrap();
    for (actual, expected) in open
        .iter()
        .zip(vector("open"))
        .chain(sample.iter().zip(vector("sample")))
    {
        close(*actual, expected, 1e-10);
    }

    let mut gaps = data(12);
    gaps.bin_edges_us = (0..=12).map(|i| 2_f64.powi(i)).collect();
    gaps.open = (0..12).map(|i| 100 << i).collect();
    gaps.excluded = Some((0..12).map(|i| (4..7).contains(&i)).collect());
    cfg.beam = Beam::Free;
    cfg.interior_knots = 2;
    let shape = fit_open_beam_shape(gaps, &c, &cfg).unwrap();
    for (k, expected) in shape.knots_us.iter().zip([1., 8., 512., 4096.]) {
        close(*k, expected, 1e-10);
    }

    let edges = vector("delayed_edges");
    let mut d = data(edges.len() - 1);
    d.bin_edges_us = edges.clone().into();
    let mut c = calibration();
    c.resolution = Resolution::Gaussian(GaussianParams::new(10., 0., 0., 1.8).unwrap());
    for knots in [
        vec![edges[0], edges[30]],
        vec![edges[0], edges[15], edges[30]],
    ] {
        let mut repeated = vec![knots[0]; 3];
        repeated.extend(&knots);
        repeated.extend([edges[30]; 3]);
        let coefficients = (0..knots.len() + 2)
            .map(|i| {
                let greville = repeated[i + 1..i + 4].iter().sum::<f64>() / 3.;
                -(greville - 128.) / 128.
            })
            .collect();
        cfg.beam = Beam::FixedShape(BeamShape {
            knots_us: knots,
            coefficients,
        });
        let mut m = CountsModel::new(&d, &c, &cfg).unwrap();
        let p: Vec<_> = m.parameters.iter().map(|p| p.initial).collect();
        let (open, _) = m.predict(&p).unwrap();
        let prepared = Arc::get_mut(&mut m.prepared).unwrap();
        // An unused source node may lie outside the representable range of the incident flux.
        let j = prepared
            .first_bins
            .iter()
            .position(Option::is_none)
            .unwrap();
        prepared.basis[j].fill(f64::NAN);
        assert_eq!(m.predict(&p).unwrap().0, open);
        m.jacobian(&p).unwrap();
        let expected = vector("delayed");
        for i in (0..10).chain(20..30) {
            close(open[i], expected[i], 1e-9);
        }
    }
}

pub(super) fn refinement_budget() {
    let mut d = data(8);
    let c = calibration();
    let mut cfg = CountsConfig {
        nodes_per_bin: 1,
        ..CountsConfig::default()
    };
    cfg.beam = Beam::FixedShape(BeamShape {
        knots_us: vec![100., 108.],
        coefficients: (0..4).map(|i| (1e4_f64).ln() + f64::from(i)).collect(),
    });
    for i in 0..8 {
        d.open[i] = (2e4 * (0.375 * (i as f64 + 0.5)).exp()).round() as u64;
        // Unequal arm rates require a gain update before grid refinement.
        d.sample[i] = 3 * d.open[i];
    }
    let seen = std::cell::Cell::new(None);
    let budget = std::cell::Cell::new(None);
    let control = FitControl {
        threads: None,
        max_iterations: 40,
        progress: &|i, _, _| {
            if seen.replace(Some(i)) == Some(i) {
                budget.set(Some(i));
                return true;
            }
            false
        },
    };
    assert!(matches!(
        fit_counts_with_control(&d, &c, &cfg, &control),
        Err(CountsError::IterationLimit(_))
    ));
    let budget = budget.get().unwrap();
    assert!(budget > 0);
    assert!(
        matches!(fit_counts_with_control(&d,&c,&cfg,&FitControl::new(budget)), Err(CountsError::IterationLimit(stop)) if stop.iterations == budget)
    );
}
