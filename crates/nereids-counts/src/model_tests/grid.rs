use super::*;
use nereids_physics::resolution::{Moderator, ikeda_carpenter::SynthesisGrid};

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
    let field = |data: &str, row, column| {
        let line = data.lines().nth(row).unwrap();
        line.split(',').nth(column).unwrap().parse::<f64>().unwrap()
    };
    assert_eq!(
        field(include_str!("grid_counts.csv"), 730, 3),
        10_843_492_849.
    );
    let thermal = field(include_str!("thermal_counts.csv"), 14, 1);
    assert!((thermal / 291_691.946_673_83 - 1.).abs() < 1e-9);
    let points = include_str!("../../../nereids-transmission/tests/data/grid_points.csv");
    assert!((field(points, 130, 2) - 0.4215465646317222).abs() < 1e-9);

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

fn nearest<T>(grid: SynthesisGrid, shape: [T; 6]) -> Moderator<T> {
    let mut m = Moderator::new(grid, shape);
    m.coverage = nereids_physics::resolution::KernelCoverage::nearest();
    m
}
pub(super) fn moderator_zero_weight_nodes() {
    let grid = SynthesisGrid {
        e_min_ev: 5.,
        e_max_ev: 300.,
        n_energies: 32,
        n_tau: 129,
    };
    let prompt = [0., 1., 0.1, 0., 0., 0.];
    let edges = [100., 100.25, 100.5, 100.75, 101.];
    let pulse = nearest(grid.clone(), prompt)
        .resolution(&prompt, 25.)
        .unwrap();
    let q = pulse.stencil_response(&edges, &[], &[], 0, 4, 0.5).unwrap();
    let retained: Vec<_> = (0..q.grid.nodes().len())
        .map(|i| f64::from(q.first_receiving_bin(i).is_some()))
        .collect();
    for y in q.integrate(&retained).unwrap() {
        assert!(y >= 0.125);
    }
    let initial = pulse
        .stencil_response(&edges, &[], &[], 0, 4, 1e-6)
        .unwrap();
    let slow = [0., 0.25, 0.1, 0., 0., 0.];
    let slower = nearest(grid.clone(), slow).resolution(&slow, 25.).unwrap();
    let held = initial.translated_response(&slower, &edges, 0.).unwrap();
    let kept: Vec<_> = (0..held.grid.nodes().len())
        .map(|i| f64::from(held.first_receiving_bin(i).is_some()))
        .collect();
    let predicted = held.integrate(&kept).unwrap();
    let lost = held.final_omission(&slower, &edges).unwrap();
    assert!(lost > 1e-3);
    close(lost, 1. - predicted[0] / 0.25, 1e-10);
    let fresh = slower
        .stencil_response(&edges, &[], &[], 0, 4, 1e-6)
        .unwrap();
    assert!(fresh.max_pre_origin_fraction <= 0.5e-6);
    let mut shape = [0.48, 0.27, 0.1, 0., 0., 0.];
    let moderator = nearest(grid.clone(), shape);
    let scale = EnergyScale::nominal(25.);
    let base = Calibration::new(scale, moderator.resolution(&shape, 25.).unwrap());
    shape[3] = f64::EPSILON.cbrt();
    let probe = Calibration::new(scale, moderator.resolution(&shape, 25.).unwrap());
    let n = 2773;
    let mut d = data(n);
    d.bin_edges_us = (0..=n).map(|i| 127.8 + 0.16 * i as f64).collect();
    let mut cfg = config();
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
    let mass = probe
        .resolution
        .detector_bin_probabilities(&[63.495354], &d.bin_edges_us)
        .unwrap()[0]
        .iter()
        .sum::<f64>();
    assert!(receives(&probe) > 0. && mass < cfg.pre_origin_limit);
    let layout = crate::model::Prepared::new(&d, &base, &cfg, 0).unwrap();
    let inputs = |cal: &Calibration| {
        let prepared =
            crate::model::Prepared::with_stencil(&d, cal, &cfg, 0, None, None, Some(&layout))
                .unwrap();
        assert_eq!(layout.first_bins, prepared.first_bins);
        let model = CountsModel::for_region(&d, &cfg, Arc::new(prepared)).unwrap();
        let p: Vec<_> = model.parameters.iter().map(|x| x.initial).collect();
        model.predict(&p)
    };
    let (o, s) = inputs(&base).unwrap();
    assert!(o.iter().chain(&s).all(|x| x.is_finite() && *x > 0.));
    let (o, s) = inputs(&probe).unwrap();
    assert!(o.iter().chain(&s).all(|x| x.is_finite() && *x > 0.));
    let mut short = data(12);
    short.bin_edges_us = d.bin_edges_us[..13].into();
    cfg.normalization = [
        Parameter::fixed(1.),
        Parameter::fixed(0.),
        Parameter::fixed(0.),
    ];
    let fit = fit_counts(&short, &probe, &cfg).unwrap();
    assert!(fit.expected_open.iter().all(|&x| x > 0.));
}

fn moderator_grid() -> SynthesisGrid {
    SynthesisGrid {
        e_min_ev: 5.,
        e_max_ev: 300.,
        n_energies: 3,
        n_tau: 32,
    }
}

pub(super) fn translated_moderator_stencil() {
    let tail = nearest(moderator_grid(), [0.48, 0.27, 0.1, 0.13, 0., 0.]);
    let high = tail.resolution(&tail.shape, 25.).unwrap();
    let mut lower = tail.shape;
    lower[3] -= f64::EPSILON.cbrt();
    let low = tail.resolution(&lower, 25.).unwrap();
    for bins in [1, 11] {
        let edges: Vec<_> = (0..=bins).map(|i| 127.8 + 0.16 * f64::from(i)).collect();
        let build = |pulse: &Resolution, limit| {
            pulse
                .stencil_response(&edges, &[], &[], 0, 4, limit)
                .unwrap()
        };
        let nominal = build(&high, config().pre_origin_limit);
        let limit = 2. * nominal.max_pre_origin_fraction * (1. - 1e-6);
        let base = build(&high, limit);
        let probe = base.translated_response(&low, &edges, 0.).unwrap();
        let fresh = build(&low, limit);
        let mut crossed = false;
        let mut missing = Vec::new();
        let mut weights = Vec::new();
        for (i, &t) in base.grid.nodes().iter().enumerate() {
            let kept = base.first_receiving_bin(i);
            assert_eq!(kept, probe.first_receiving_bin(i));
            crossed |= kept.is_some() && fresh.first_receiving_bin(i).is_none();
            if kept.is_none() {
                missing.push(t);
                weights.push(base.grid.weights()[i]);
            }
        }
        assert!(crossed);
        for (q, res) in [(&base, &high), (&probe, &low)] {
            let p = res.detector_bin_probabilities(&missing, &edges).unwrap();
            let mut worst = 0_f64;
            for (i, e) in edges.windows(2).enumerate() {
                let origin = res
                    .detector_window(e, limit)
                    .unwrap()
                    .max_pre_origin_fraction;
                let lost =
                    p.iter().zip(&weights).map(|(v, w)| v[i] * w).sum::<f64>() / (e[1] - e[0]);
                assert!(lost > 0. && origin + lost <= 0.5 * limit);
                worst = worst.max(origin + lost);
            }
            close(q.final_omission(res, &edges).unwrap(), worst, 1e-14);
        }
        assert!(probe.final_omission(&low, &edges).unwrap() < base.max_pre_origin_fraction);
        let shift = -0.25;
        let shifted: Vec<_> = edges.iter().map(|e| e + shift).collect();
        let moved = base.translated_response(&high, &shifted, shift).unwrap();
        let light = 25e6 / 299_792_458.;
        let ratio = (shifted[0] - light) / (edges[0] - light);
        assert!(base.grid.nodes()[0] > light && moved.grid.nodes()[0] > light);
        for (i, &t) in base.grid.nodes().iter().enumerate() {
            let before = t < edges[0];
            close(
                moved.grid.nodes()[i],
                if before {
                    t + shift * (t - light) / (edges[0] - light)
                } else {
                    t + shift
                },
                1e-12,
            );
            close(
                moved.grid.weights()[i],
                base.grid.weights()[i] * if before { ratio } else { 1. },
                1e-14,
            );
            assert_eq!(base.first_receiving_bin(i), moved.first_receiving_bin(i));
        }
        assert!(moved.final_omission(&high, &shifted).unwrap() > base.max_pre_origin_fraction);
    }
}

pub(super) fn moderator_columns(start: f64, width: f64, bins: usize) {
    let scale = EnergyScale::nominal(25.);
    let mut cfg = config();
    cfg.nodes_per_bin = 6;
    cfg.normalization[1] = Parameter::fixed(0.05);
    cfg.normalization[2] = Parameter::fixed(0.01);
    let shape = [0.48, 0.27, 0.8, 0.13, 0.3, 0.];
    let mut params = shape.map(Parameter::fixed);
    for p in &mut params[2..=4] {
        p.lower = 0.;
        p.upper = 1.;
    }
    let kernel = CalibrationKernel::Moderator(nearest(moderator_grid(), params));
    let mut d = data(bins);
    d.bin_edges_us = (0..=bins).map(|j| start + width * j as f64).collect();
    let peak = scale.energy_ev(start + width * bins as f64 / 2.);
    cfg.groups[0] = material(26, 56, 55., peak, 0.00015);
    cfg.groups[0].density = Parameter::fixed(0.00015);
    let reference = Reference {
        composition: cfg.groups.clone(),
        temperature_k: 0.,
        t0_us: Parameter::fixed(0.),
        flight_path_m: Parameter::fixed(25.),
        kernel,
    };
    let observed = d.observed();
    let level = 1;
    let (columns, coarse) = crate::calibrate::moderator_columns(&d, &cfg, &reference, level, true);
    let (_, fine) = crate::calibrate::moderator_columns(&d, &cfg, &reference, level + 1, false);
    for (([l, r], [a, b]), j) in coarse.iter().zip(fine).zip([3, 2, 4]) {
        let factor = if j == 4 { 2. * shape[j] } else { 1. };
        let objective = |v: &[f64]| crate::poisson::half_deviance(&observed, v).unwrap();
        let direct = (objective(r) - objective(l)) / 2e-5;
        let mut score = 0.;
        let mut error = 0_f64;
        let mut refinement = 0_f64;
        for (i, row) in columns.iter().enumerate() {
            let mu = l[i].midpoint(r[i]);
            let slope = row[2 + j] * factor;
            score += slope * (1. - observed[i].unwrap() as f64 / mu);
            let exact = (b[i] - a[i]) / 2e-5;
            error = error.max((slope - exact).abs() / mu);
            refinement = refinement.max(((r[i] - l[i]) / 2e-5 - exact).abs() / mu);
        }
        assert!(error < 1e-6 && refinement < 1e-6, "{error} {refinement}");
        assert!((direct - score).abs() < 1e-6 * direct.abs());
    }
}

pub(super) fn empty_arm_density() {
    let mut empty = data(2);
    empty.exposure_ratio = 1.;
    empty.open = vec![0, 0];
    empty.sample = vec![2, 1];
    for group in [group(2.), resonance()] {
        let cfg = CountsConfig {
            groups: vec![group],
            ..config()
        };
        assert_eq!(
            fit_counts(&empty, &calibration(), &cfg).unwrap_err(),
            CountsError::EmptyDensityArm("open-beam")
        );
    }
    empty.open[1] = 1;
    let mixed = fit_counts(&empty, &calibration(), &config()).unwrap();
    close(mixed.densities[0], -3_f64.ln() / 2., 1e-8);
    empty.excluded = Some(vec![false, true].into());
    assert_eq!(
        fit_counts(&empty, &calibration(), &config()).unwrap_err(),
        CountsError::EmptyDensityArm("open-beam")
    );
    let mut bounded = config();
    bounded.groups[0].density.lower = 0.;
    assert_eq!(
        fit_counts(&empty, &calibration(), &bounded)
            .unwrap()
            .densities[0],
        0.
    );
}

pub(super) fn masked_beam() {
    let mut cfg = config();
    cfg.groups = vec![material(26, 56, 55., 48., 0.0001)];
    let mut first = data(13);
    first.bin_edges_us = (0..=13).map(|i| 254. + i as f64).collect();
    first.exposure_ratio = 1.;
    first.open.fill(100000);
    first.sample.fill(98000);
    first.sample[6] = 70000;
    let mut second = first.clone();
    second.exposure_ratio = 2.;
    second.sample.iter_mut().for_each(|s| *s *= 2);
    second.excluded = Some((0..13).map(|i| i == 6).collect());
    let cal = Calibration::new(
        EnergyScale::nominal(25.),
        Resolution::Gaussian(GaussianParams::new(25., 0.8, 0., 0.).unwrap()),
    );
    let cube = CountsCube {
        regions: vec![first, second],
    };
    let mapped = map_counts(&cube, &cal, &cfg, &|_, _| false).unwrap();
    cfg.incident_flux = Some(vec![(254., 100000.), (267., 100000.)].into());
    for (d, fit) in cube.regions.iter().zip(mapped.fits) {
        let uniform = fit_counts(d, &cal, &cfg).unwrap();
        close(fit.unwrap().densities[0], uniform.densities[0], 1e-12);
    }
}

pub(super) fn width_bounds() {
    let mut d = data(3);
    d.bin_edges_us = vec![255.85, 255.95, 256.05, 256.15].into();
    d.exposure_ratio = 1.;
    d.open.fill(10000);
    let mut cfg = config();
    cfg.groups = vec![material(
        26,
        56,
        55.,
        EnergyScale::nominal(25.).energy_ev(256.),
        0.00015,
    )];
    cfg.groups[0].density = Parameter::fixed(0.00015);
    for index in [4, 5] {
        let free = Parameter {
            initial: 0.,
            lower: 0.,
            upper: 0.5,
        };
        let zero = Parameter::fixed(0.);
        let mut shape = [0.48, 0.27, 0.8, 0.13, 0., 0.].map(Parameter::fixed);
        shape[index] = free;
        let kernel = CalibrationKernel::Moderator(Moderator::new(moderator_grid(), shape));
        let reference = Reference {
            composition: cfg.groups.clone(),
            temperature_k: 0.,
            t0_us: zero,
            flight_path_m: Parameter::fixed(25.),
            kernel,
        };
        for (sample, bound) in [
            (0, CalibrationBound::Lower),
            (10000, CalibrationBound::Upper),
        ] {
            d.sample.fill(sample);
            let (fit, stats) = calibrate_counts(&d, &reference, &cfg).unwrap();
            assert_eq!(
                fit.active_bounds,
                [Some(bound)],
                "{index} {sample} {:?}",
                fit.values
            );
            assert_eq!(stats.bound_parameters.len(), 1);
            assert_eq!(fit.covariance[0][0], None);
        }
    }
}

pub(super) fn edge_temperature() {
    use nereids_physics::{doppler::EvaluationEnd, xs::CrossSectionPlan};
    let mut g = resonance();
    let m = Arc::make_mut(&mut g.members[0].0);
    m.ranges[0].energy_high = 52.;
    let plan = CrossSectionPlan::new(m).unwrap();
    let floor = |t| {
        let end = EvaluationEnd::common([&plan].into_iter(), t).unwrap();
        Resolution::Gaussian(GaussianParams::new(10., 1., 0., 0.).unwrap())
            .sample_window(&[102., 106.], 0.5, end)
            .unwrap()
            .bounds
            .0
    };
    let first = floor(300.);
    let h = f64::EPSILON.cbrt() * 300.;
    assert!(floor(300. - h) < first && first < floor(300. + h));
    let mut d = data(4);
    d.exposure_ratio = 1.;
    d.bin_edges_us = (0..=4).map(|i| first + 0.5 * f64::from(i)).collect();
    d.open.fill(1_000_000);
    let mut cfg = config();
    g.density = Parameter::fixed(0.00015);
    cfg.groups = vec![g];
    cfg.pre_origin_limit = 0.15;
    let shape = [0., 50., 1., 0.002, 0., 0.];
    let moderator = Moderator::new(moderator_grid(), shape)
        .resolution(&shape, 10.)
        .unwrap();
    let gaussian = Resolution::Gaussian(GaussianParams::new(10., 0.08, 0., 0.).unwrap());
    for resolution in [gaussian, moderator] {
        let c = Calibration::new(EnergyScale::nominal(10.), resolution);
        cfg.temperature = Parameter::fixed(290.);
        let y = predict_counts_at_level(&d, &c, &cfg, &[1e6; 4], 1).unwrap();
        d.sample = y[4..].iter().map(|s| s.round() as u64).collect();
        cfg.temperature = Parameter {
            initial: 300.,
            lower: 100.,
            upper: 600.,
        };
        let fit = fit_counts(&d, &c, &cfg).unwrap();
        assert!((fit.temperature_k - 290.).abs() < 0.1 * fit.temperature_error.unwrap());
        assert!(
            fit.max_pre_origin_fraction > 0. && fit.max_pre_origin_fraction <= cfg.pre_origin_limit
        );
    }
}

pub(super) fn conditional_density() {
    shape();
    let mut d = data(2);
    d.sample = vec![70, 90];
    let mut cfg = config();
    cfg.reference_energy_ev = Some(10.);
    cfg.groups[0].density.initial = -0.4_f64.ln() / 2.;
    cfg.normalization[1] = Parameter {
        initial: 0.,
        lower: 0.,
        upper: 1.,
    };
    let cube = CountsCube { regions: vec![d] };
    let map = map_counts(&cube, &calibration(), &cfg, &|_, _| false).unwrap();
    let f = map.fits[0].as_ref().unwrap();
    close(f.densities[0], -0.4_f64.ln() / 2., 1e-8);
    close(
        f.conditional_covariance()[0][0].unwrap(),
        (1. / 160. + 1. / 200.) / 4.,
        1e-9,
    );
    assert_eq!(f.density_errors, [None]);
    let effects = f.bound_effects.as_ref().unwrap();
    assert_eq!(effects.len(), 1);
    assert_eq!(effects[0].term, "normalization coefficient 2");
    assert_eq!(
        effects[0].reason,
        nereids_core::records::ReleaseFailure::Sensitive
    );
    cfg.normalization[1].upper = 0.001;
    let map = map_counts(&cube, &calibration(), &cfg, &|_, _| false).unwrap();
    let f = map.fits[0].as_ref().unwrap();
    let nereids_core::records::ShapeSide::Rise(r) = f.shape.as_ref().unwrap()[0].upper else {
        panic!()
    };
    // Both detector bins lie between 50 and 53 eV. The slope step reaches its upper bound.
    let rise = |energy: f64| {
        let ratio = 0.8
            * (-2. * (1. / 160_f64 + 1. / 200.).sqrt()).exp()
            * (1. + 0.001 * (energy / 10.).ln());
        2. * (360. * ((1. + ratio) / 1.8).ln() - 160. * (ratio / 0.8).ln())
    };
    assert!(rise(53.) < r && r < rise(50.), "{r}");
}

pub(super) fn temperature_retry() {
    use nereids_core::records::{StartResult, TemperatureRetry};
    let describe = |&(level, loss): &(usize, f64)| StartResult {
        level,
        loss,
        status: "stationary".into(),
    };
    for (start, bounds, expected) in [
        (200., (200., 1000.), 1000.),
        (100., (4., 100.), 4.),
        (300., (0., 900.), 0.),
        (100., (100., f64::INFINITY), 400.),
    ] {
        assert_eq!(TemperatureRetry::start(start, bounds), Some(expected));
    }
    assert_eq!(
        TemperatureRetry::start(300., (300., 300_f64.next_up())),
        None
    );
    let (_, skipped) = TemperatureRetry::choose(
        Ok::<_, &str>((0, 1.)),
        None,
        300.,
        Some(1.),
        describe,
        |_, _| None,
    )
    .unwrap();
    assert!(skipped.skipped);
    for (status, variance, delta) in [
        ("Stationary", Some(1.), 0.),
        ("Statistical", Some(1.), 1e-6),
        ("StepSize", None, 0.),
        ("Stationary", Some(1.), 1e-4),
    ] {
        let (_, tie) = TemperatureRetry::choose(
            Ok::<_, &str>((0, 1.)),
            Some((800., Ok((1, 1. + delta)))),
            2.,
            variance,
            |&(level, loss)| StartResult {
                level,
                loss,
                status: if level == 0 { "Roundoff" } else { status }.into(),
            },
            |&(_, v), _| Some(v),
        )
        .unwrap();
        assert_eq!(tie.replaced, delta <= 1e-5);
    }
    {
        for (first, second, variance, replaced) in [
            (Ok((0, 1.)), Ok((0, 0.)), Some(1.), true),
            (Ok((0, 1.)), Ok((1, 0.)), Some(1.), true),
            (Ok((1, 1.)), Ok((0, 2.)), Some(1.), true),
            (Ok((0, 1.)), Ok((0, 1.)), Some(1.), false),
            (Ok((0, 1.)), Ok((0, 0.999999)), Some(1.), false),
            (Ok((0, 1.)), Ok((0, 0.99998)), Some(4.), false),
            (Ok((0, 1.)), Ok((0, 0.)), None, false),
            (Ok((0, 1.)), Err("iteration limit"), Some(1.), false),
            (Err("first failed"), Ok((0, 0.)), Some(1.), true),
        ] {
            let (winner, r) = TemperatureRetry::choose(
                first,
                Some((800., second)),
                2.,
                variance,
                describe,
                |&(_, loss), level| {
                    assert_eq!(level, 1);
                    Some(if loss == 2. { 0. } else { loss })
                },
            )
            .unwrap();
            assert_eq!(r.replaced, replaced);
            assert_eq!(
                winner,
                if replaced {
                    second.unwrap()
                } else {
                    first.unwrap()
                }
            );
            assert_eq!(r.first.is_err(), first.is_err());
            assert_eq!(r.second.is_err(), second.is_err());
            if let (Ok(a), Ok(b)) = (&r.first, &r.second)
                && a.level != b.level
            {
                assert_eq!(r.compared_losses, Some([1., 0.]));
            }
        }
    }
    let mut workers = FitControl::new(1);
    workers.threads = Some(2);
    let calls = std::cell::RefCell::new(vec![]);
    let mut seen = vec![];
    workers.visit_starts(
        6,
        true,
        |i| {
            calls.borrow_mut().push(i);
            false
        },
        |i, _: &mut (), _, checkpoint| {
            assert!(!checkpoint());
            Ok::<_, nereids_core::solver::PixelWorkerStopped>(i)
        },
        |i, x| {
            assert_eq!(x.unwrap(), i);
            seen.push(i)
        },
    );
    assert_eq!(seen, [0, 1, 2, 3, 4, 5]);
    assert_eq!(*calls.borrow(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
    let mut cfg = config();
    cfg.groups = vec![material(26, 56, 55., 50., 0.0002)];
    cfg.groups[0].density = Parameter::fixed(0.0002);
    cfg.temperature = Parameter {
        initial: 300.,
        lower: 100.,
        upper: 500.,
    };
    cfg.uniform_flux = true;
    let mut d = data(8);
    d.bin_edges_us = (0..=8).map(|i| 100. + 0.5 * f64::from(i)).collect();
    let cube = CountsCube { regions: vec![d] };
    let c = calibration();
    for stop in [1, 2] {
        let calls = std::cell::RefCell::new(vec![]);
        let map = map_counts(&cube, &c, &cfg, &|i, n| {
            calls.borrow_mut().push((i, n));
            calls.borrow().len() == stop + 1
        })
        .unwrap();
        assert_eq!(map.complete, stop == 2);
        let expected = (0..=stop).map(|i| (i / 2, 1)).collect::<Vec<_>>();
        assert_eq!(*calls.borrow(), expected);
        if map.complete {
            assert!(map.fits[0].as_ref().unwrap().temperature_retry.is_some());
        }
    }
}

fn shape() {
    use nereids_core::records::{ShapeCheck, ShapeSide};
    let mut d = data(1);
    d.sample[0] = 1;
    d.open[0] = 4;
    let mut cfg = config();
    cfg.groups[0].density.initial = 8_f64.ln() / 2.;
    let cube = CountsCube { regions: vec![d] };
    let map = map_counts(&cube, &calibration(), &cfg, &|_, _| false).unwrap();
    let f = map.fits[0].as_ref().unwrap();
    close(f.density_errors[0].unwrap(), 5_f64.sqrt() / 4., 1e-10);
    let check = &f.shape.as_ref().unwrap()[0];
    let (ShapeSide::Rise(a), ShapeSide::Rise(b)) = (&check.lower, &check.upper) else {
        panic!()
    };
    close(*a, 5.353493300777345, 1e-8);
    close(*b, 2.5043879411676127, 1e-8);
    assert_eq!(check.lower.warning(), None);
    assert_eq!(check.upper.warning(), Some("small rise"));
    let bounded = ShapeCheck::probe(
        0,
        Some(1.),
        &[0., 0.],
        &[(-1., 3.), (0., 1.)],
        &[vec![Some(1.), None], vec![None, None]],
        |_| Some((vec![0., 2.], vec![vec![1., 0.], vec![0., 1.]])),
        |x| Some(7. + (x[1] - 1.).powi(2)),
    );
    assert_eq!(bounded.lower, ShapeSide::Outside);
    assert_eq!(bounded.upper, ShapeSide::Rise(7.));
    assert_eq!(bounded.upper.warning(), Some("large rise"));
    let release = ShapeCheck::probe(
        0,
        Some(1.),
        &[0.; 3],
        &[(-3., 3.), (0., 1.), (0., 1.)],
        &[vec![Some(1.), None, None], vec![None; 3], vec![None; 3]],
        |_| {
            Some((
                vec![0., 0.2, -1.],
                vec![vec![1., 0., 0.], vec![0., 1., -0.9], vec![0., -0.9, 1.]],
            ))
        },
        |x| Some(4. + (x[1] - 0.2).powi(2) + x[2].powi(2)),
    );
    assert_eq!(release.upper, ShapeSide::Rise(4.));
    for (score, curvature) in [(1e-17, 1.), (0., 0.)] {
        let quiet = ShapeCheck::probe(
            0,
            Some(1.),
            &[0., 1.],
            &[(-3., 3.), (1., 2.)],
            &[vec![Some(1.), None], vec![None, None]],
            |_| Some((vec![0., score], vec![vec![1., 0.], vec![0., curvature]])),
            |x| Some(x[0].powi(2) + (x[1] - 1.).powi(2)),
        );
        assert_eq!(quiet.lower, ShapeSide::Rise(4.));
        assert_eq!(quiet.upper, ShapeSide::Rise(4.));
    }
}
