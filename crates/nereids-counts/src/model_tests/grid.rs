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
