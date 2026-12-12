use super::*;

fn material(z: u32, a: u32, awr: f64, centre: f64, start: f64) -> CountsGroup {
    let mut group = resonance();
    group.density.initial = start;
    let m = Arc::make_mut(&mut group.members[0].0);
    m.awr = awr;
    m.isotope = Isotope::new(z, a).unwrap();
    m.za = z * 1000 + a;
    let range = &mut m.ranges[0];
    range.naps = 1;
    range.scattering_radius = 1e-5;
    range.l_groups[0].awr = awr;
    range.l_groups[0].resonances[0].energy = centre;
    group
}

fn joint(dt: f64, noisy: bool) -> CountsFit {
    let mut cfg = config();
    cfg.groups = vec![
        material(26, 56, 55., 48., 0.00022),
        material(9, 19, 19., 58., 0.00040),
    ];
    cfg.temperature = Parameter {
        initial: 290.,
        lower: 100.,
        upper: 600.,
    };
    cfg.nodes_per_bin = 1;
    cfg.beam = Beam::FixedShape(vec![if noisy { 2e6_f64 } else { 1e10_f64 }.ln(); 4]);
    let mut d = CountsData {
        exposure_ratio: 1.,
        ..Default::default()
    };
    let mut edges = Vec::<f64>::new();
    for l in include_str!("grid_counts.csv").lines() {
        let mut cols = l.split(',');
        if cols.next().unwrap().parse::<f64>().unwrap() != dt {
            continue;
        }
        edges.push(cols.next().unwrap().parse().unwrap());
        if noisy {
            cols.next();
            cols.next();
        }
        d.open.push(cols.next().unwrap().parse().unwrap());
        d.sample.push(cols.next().unwrap().parse().unwrap());
    }
    edges.push(edges.last().unwrap() + dt);
    d.bin_edges_us = edges.into();
    let cal = Calibration::new(
        EnergyScale {
            t0_us: 2.,
            flight_path_m: 25.,
        },
        Resolution::Gaussian(GaussianParams::new(25., 1., 0.01, 0.).unwrap()),
    );
    fit_counts(&d, &cal, &cfg).unwrap()
}

#[test]
#[ignore = "slow: free-gas quadrature across three detector widths"]
fn joint_grid_recovery() {
    for dt in [0.125, 0.25, 2.] {
        let f = joint(dt, false);
        for (n, truth) in f.densities.iter().zip([0.00025, 0.00045]) {
            assert!((n / truth - 1.).abs() < 1e-5);
        }
        assert!((f.temperature_k - 296.).abs() < 0.05);
        assert!(f.max_grid_shift.unwrap() < 0.1 && f.refinement_level <= 3);
    }
}

#[test]
#[ignore = "slow: joint thermometry with free-gas quadrature"]
fn poisson_grid_recovery() {
    let f = joint(2., true);
    for ((n, se), truth) in f
        .densities
        .iter()
        .zip(f.density_errors)
        .zip([0.00025, 0.00045])
    {
        assert!((n - truth).abs() < 3. * se.unwrap());
    }
    assert!((f.temperature_k - 296.).abs() < 3. * f.temperature_error.unwrap());
    assert!(f.max_grid_shift.unwrap() < 0.1 && f.refinement_level <= 3);
}

#[test]
fn saturated_detector_bins() {
    moderator_zero_weight_nodes();
    let mut group = material(26, 56, 55., 48., 1.);
    let m = Arc::make_mut(&mut group.members[0].0);
    m.ranges[0].l_groups[0].resonances[0].gn = 0.015;
    m.ranges[0].l_groups[0].resonances[0].gg = 0.08;

    let rows: Vec<[f64; 7]> =
        include_str!("../../../nereids-transmission/tests/data/saturated.csv")
            .lines()
            .map(|line| {
                line.split(',')
                    .map(|s| s.parse().unwrap())
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            })
            .collect();
    let rows = &rows[..rows.partition_point(|r| r[5] == 0.)];
    let mut worst = 0_f64;
    let mut minimum = 1_f64;
    for case in rows.chunk_by(|a, b| a[..2] == b[..2]) {
        let mut edges: Vec<_> = case.iter().map(|r| r[2]).collect();
        edges.push(case.last().unwrap()[3]);
        let timing = case[0][0];
        let density = case[0][1];

        let d = CountsData {
            bin_edges_us: edges.into(),
            exposure_ratio: 1.,
            ..data(case.len())
        };
        let mut cfg = config();
        cfg.nodes_per_bin = 4;
        cfg.groups = vec![group.clone()];
        cfg.groups[0].density = Parameter::fixed(density);
        let c = Calibration::new(
            EnergyScale::nominal(25.),
            Resolution::Gaussian(GaussianParams::new(25., timing, 0., 0.).unwrap()),
        );
        let model = CountsModel::new(&d, &c, &cfg).unwrap();
        let p = model
            .parameters
            .iter()
            .map(|p| p.initial)
            .collect::<Vec<_>>();
        let (open, sample) = model.predict(&p).unwrap();
        let values = sample
            .iter()
            .zip(open)
            .map(|(s, o)| s / o)
            .collect::<Vec<_>>();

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

fn moderator_zero_weight_nodes() {
    use nereids_physics::resolution::{Moderator, ikeda_carpenter::SynthesisGrid};
    let grid = SynthesisGrid {
        e_min_ev: 5.,
        e_max_ev: 300.,
        n_energies: 32,
        n_tau: 129,
    };
    let mut shape = [0.48, 0.27, 0.1, 0., 0., 0.];
    let moderator = Moderator::new(grid, shape);
    let scale = EnergyScale::nominal(25.);
    let base = Calibration::new(scale, moderator.resolution(&shape, 25.).unwrap());
    shape[3] = f64::EPSILON.cbrt();
    let probe = Calibration::new(scale, moderator.resolution(&shape, 25.).unwrap());
    let n = 2773;
    let mut d = data(n);
    d.bin_edges_us = (0..=n).map(|i| 127.8 + 0.16 * i as f64).collect();
    let mut cfg = config();
    cfg.beam = Beam::Free;
    cfg.interior_knots = 2;
    cfg.reference_energy_ev = Some(200.);
    cfg.normalization = [
        Parameter::fixed(1.),
        Parameter::fixed(-1.5),
        Parameter::fixed(0.),
    ];
    let receives = |c: &Calibration| {
        c.resolution
            .detector_bin_probabilities(&[63.495354], &d.bin_edges_us)
            .unwrap()[0][0]
    };
    assert_eq!(receives(&base), 0.);
    assert!(receives(&probe) > 0.);
    let inputs = |cal: &Calibration| {
        let prepared = crate::model::Prepared::with_stencil(
            &d,
            cal,
            &cfg,
            0,
            None,
            None,
            &base.resolution,
            std::slice::from_ref(&probe.resolution),
        )
        .unwrap();
        let model = CountsModel::for_region(&d, &cfg, Arc::new(prepared)).unwrap();
        let p: Vec<_> = model.parameters.iter().map(|x| x.initial).collect();
        model.predict(&p)
    };
    let (o, s) = inputs(&base).unwrap();
    assert!(o.iter().chain(&s).all(|x| x.is_finite() && *x > 0.));
    let error = inputs(&probe).unwrap_err().to_string();
    assert!(error.contains("sample bin 0 at 127.880000") && error.contains("normalization"));
    let mut short = data(12);
    short.bin_edges_us = d.bin_edges_us[..13].into();
    cfg.normalization = [
        Parameter::fixed(1.),
        Parameter::fixed(0.),
        Parameter::fixed(0.),
    ];
    let model = CountsModel::new(&short, &probe, &cfg).unwrap();
    let mut p: Vec<_> = model.parameters.iter().map(|x| x.initial).collect();
    p[model.beam_start] = -1000.;
    let (open, sample) = model.predict(&p).unwrap();
    assert!(open.iter().chain(&sample).all(|&x| x.is_finite() && x > 0.));
    let low_limit = CountsConfig {
        pre_origin_limit: 5e-11,
        ..cfg.clone()
    };
    let prepared = crate::model::Prepared::new(&short, &probe, &cfg, 0).unwrap();
    let strict = CountsModel::for_region(&short, &low_limit, Arc::new(prepared)).unwrap();
    let error = strict.predict(&p).unwrap_err().to_string();
    assert!(error.contains("of the bin response"), "{error}");
    let rounded = open;
    p[model.beam_start] = -700.;
    let positive = model.predict(&p).unwrap().0;
    assert!(
        rounded
            .iter()
            .zip(positive)
            .all(|(a, b)| (a - b).abs() < 1e-6 * b)
    );
    p[model.beam_start..model.norm_start].fill(-1000.);
    let error = model.predict(&p).unwrap_err().to_string();
    assert!(error.contains("open bin") && error.contains("of the bin response"));
    short.bin_edges_us = (0..=12).map(|i| 255.64 + 0.16 * f64::from(i)).collect();
    cfg.beam = Beam::FixedShape(vec![2., 3., 3.7, 4., 3.4, 3.]);
    shape[3] = 0.13;
    let at = |r| {
        let mut values = shape;
        values[3] = r;
        Calibration::new(scale, moderator.resolution(&values, 25.).unwrap())
    };
    let base = at(shape[3]);
    let h = 1e-5;
    let (lo, hi) = (at(shape[3] - h), at(shape[3] + h));
    let probes = [lo.resolution.clone(), hi.resolution.clone()];
    let predict = |c: &Calibration, shared: bool| {
        let grid = if shared {
            &base.resolution
        } else {
            &c.resolution
        };
        let shapes = if shared { &probes[..] } else { &[][..] };
        let prepared =
            crate::model::Prepared::with_stencil(&short, c, &cfg, 0, None, None, grid, shapes)
                .unwrap();
        let m = CountsModel::for_region(&short, &cfg, Arc::new(prepared)).unwrap();
        m.predict(&m.parameters.iter().map(|p| p.initial).collect::<Vec<_>>())
            .unwrap()
            .0
    };
    let slopes = |shared| {
        predict(&hi, shared)
            .into_iter()
            .zip(predict(&lo, shared))
            .map(|(a, b)| (a - b) / (2. * h))
            .collect::<Vec<_>>()
    };
    let common = slopes(true);
    let direct = slopes(false);
    let error = common
        .iter()
        .zip(&direct)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!(error < 1e-4, "nonflat beam R derivative error {error:e}");
}
