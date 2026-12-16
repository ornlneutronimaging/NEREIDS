use super::*;
use crate::CountsGroup;
use serde_json::{Value, from_value};

pub(crate) fn check_reference(
    group: CountsGroup,
    cal: Calibration,
    cases: &str,
    nodes: usize,
    tolerance: f64,
    min_level: usize,
) {
    for (index, row) in cases.lines().enumerate() {
        let record: Value = serde_json::from_str(row).unwrap();
        let mut group = group.clone();
        if record["saturated"] == true {
            Arc::make_mut(&mut group.members[0].0).ranges[0].l_groups[0].resonances[0].gg = 0.45;
        }
        let input: Vec<Vec<u64>> = from_value(record["sample"].clone()).unwrap();
        let beam: Vec<Vec<u64>> = from_value(record["beam"].clone()).unwrap();
        let pixels: Vec<_> = input
            .into_iter()
            .zip(beam)
            .map(|(sample, open)| {
                Some(CountsData {
                    bin_edges_us: (0..=64).map(|i| 99.05 + 0.1 * i as f64).collect(),
                    exposure_ratio: 6.,
                    sample,
                    open,
                    ..Default::default()
                })
            })
            .collect();
        let start: [f64; 6] = from_value(record["start"].clone()).unwrap();
        let expected: [[f64; 6]; 2] = from_value(record["optimum"].clone()).unwrap();
        let errors: [[f64; 6]; 2] = from_value(record["error"].clone()).unwrap();
        let mut roles = [Role::Fixed; 10];
        let mut parameters = [Parameter::fixed(0.); 6];
        let order = [0, 2, 3, 4, 5, 1];
        let name = record["roles"].as_str().unwrap();
        for (k, r) in name.bytes().enumerate() {
            let j = order[k];
            roles[j] = match r {
                b'P' => Role::Pixel,
                b'S' => Role::Shared,
                b'F' => Role::Fixed,
                _ => panic!(),
            };
            parameters[j] = if roles[j] == Role::Fixed {
                Parameter::fixed(start[k])
            } else {
                Parameter {
                    initial: start[k],
                    lower: [0., 0.5, -0.05, -0.05, 0., 1.][k],
                    upper: [1., 1.5, 0.05, 0.05, 1., 1000.][k],
                }
            };
        }
        let mut cfg = CountsConfig::new(parameters[1]);
        group.density = parameters[0];
        cfg.groups = vec![group];
        cfg.normalization.copy_from_slice(&parameters[2..5]);
        cfg.background[0] = parameters[5];
        cfg.reference_energy_ev = Some(50.);
        cfg.uniform_flux = true;
        cfg.nodes_per_bin = nodes;
        let mut roles = roles.to_vec();
        let mut pixels = pixels;
        if index == 0 {
            roles.extend([Role::Fixed; 2]);
            for d in pixels.iter_mut().flatten() {
                d.background = [Some([0.; 64].into()), Some([0.; 64].into())];
            }
            let mut extra = pixels[0].clone().unwrap();
            extra.background = [Some([1000.; 64].into()), Some([1000.; 64].into())];
            extra.open.fill(100);
            extra.sample.fill(80);
            pixels.push(Some(extra));
        }
        if index == 1 && roles[1] == Role::Shared {
            let report =
                super::report::fit(&pixels, &cfg, &cal, &roles, &FitControl::new(100)).unwrap();
            let p = report.parameters(0).unwrap();
            assert!(
                (p[1] - expected[0][5]).abs() < 0.05 && (p[1] - cfg.temperature.initial).abs() > 1.
            );
            let d = pixels[0].as_ref().unwrap();
            let prediction = super::report::replay(&report, 0, d, &cfg, &cal).unwrap();
            let dev = prediction.residuals.iter().map(|r| r * r).sum::<f64>();
            assert!((dev - report.pixels[0].deviance).abs() < 1e-10 * (dev + 1.));
            let mut other = cfg.clone();
            other.temperature.initial = p[1];
            assert!(super::report::replay(&report, 0, d, &other, &cal).is_err());
        }
        let f = refine_to(
            tolerance,
            MEAN_LIMIT,
            &pixels,
            &cfg,
            &cal,
            &roles,
            &FitControl::new(100),
        )
        .unwrap();
        if index == 0 {
            assert_eq!(f.roster.included, [0, 1, 2]);
            assert!(f.solution.step.local[2].missing.iter().all(|&x| x));
            assert!(f.solution.step.local_variance(2, 0).is_none());
        } else {
            assert_eq!(f.roster.included, [0, 1]);
        }
        assert!(f.level >= min_level);
        assert!(
            matches!(f.status, GridStatus::Compared { .. }),
            "{name} {:?}",
            f.status
        );
        let s = &f.solution;
        assert!(!s.step.conditional());
        for (field, weights) in [("mean", [0.5, 0.5]), ("contrast", [1., -1.])] {
            let mut local = vec![vec![0.; s.step.local[0].cov.len()]; pixels.len()];
            local[0][0] = weights[0];
            local[1][0] = weights[1];
            let variance = s
                .step
                .variance(&local, &vec![0.; s.step.common.len()])
                .unwrap()
                .unwrap();
            assert!(!variance.conditional);
            assert!((variance.value / record[field].as_f64().unwrap() - 1.).abs() < 0.002);
        }
        for i in 0..2 {
            for (k, j) in order.into_iter().enumerate() {
                let role = roles[j];
                let column = roles[..j].iter().filter(|&&r| r == role).count();
                let variance = match role {
                    Role::Pixel => s.step.local_variance(i, column),
                    Role::Shared => s.step.shared_variance(column),
                    Role::Fixed => {
                        assert_eq!(s.x[i][j], expected[i][k]);
                        continue;
                    }
                }
                .unwrap();
                let z = (s.x[i][j] - expected[i][k]) / errors[i][k];
                let ratio = variance.value.sqrt() / errors[i][k];
                assert!(
                    z.abs() < 0.01 && (ratio - 1.).abs() < 0.001,
                    "{name} pixel {i}, column {j}, shift {z}, ratio {ratio}"
                );
            }
        }
    }
}

pub(crate) fn boundary(mut d: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    super::detector::check(d.clone(), cfg.clone(), &cal);
    use Role::*;
    let mut roles = [Fixed; 10];
    roles[0] = Pixel;
    cfg.uniform_flux = true;
    d.background = [Some([10.; 2].into()), Some([20.; 2].into())];
    let mut detector = roles.to_vec();
    detector.extend([Fixed, Fixed]);
    let fit = refine(
        &[Some(d.clone())],
        &cfg,
        &cal,
        &detector,
        &FitControl::new(100),
    )
    .unwrap();
    let target = 3_f64.ln() / 2.;
    assert!((fit.solution.x[0][0] - target).abs() < 1e-7);
    let variance = (100. / 90_f64.powi(2) + 80. / 60_f64.powi(2)) / 8.;
    assert!((fit.solution.step.local_variance(0, 0).unwrap().value / variance - 1.).abs() < 1e-6);

    d.background = [None, None];
    let mut empty = d.clone();
    empty.sample.fill(0);
    let mut reverse = d.clone();
    reverse.open.fill(0);
    let sample = [Some(empty.clone()), Some(reverse.clone()), Some(d.clone())];
    let fit = refine(&sample, &cfg, &cal, &roles, &FitControl::new(100)).unwrap();
    let step = &fit.solution.step;
    for i in 0..2 {
        assert_eq!(step.local[i].missing, [true]);
        assert!(step.local_variance(i, 0).is_none());
        assert_eq!(fit.solution.losses[i], 0.);
    }
    assert!(
        step.variance(&vec![vec![1. / 3.]; 3], &[])
            .unwrap()
            .is_none()
    );
    assert!(step.local_variance(2, 0).is_some());
    let mut boxed = cfg.clone();
    boxed.groups[0].density.upper = 1.;
    boxed.groups[0].density.lower = 0.;
    check_flat(boxed.clone(), d.clone(), &cal);
    let f = refine(&sample, &boxed, &cal, &roles, &FitControl::new(100)).unwrap();
    assert!(f.solution.verified);
    assert_eq!(f.solution.x[0][0], 1.);
    assert_eq!(f.solution.x[1][0], 0.);
    assert_eq!(
        f.solution.step.local[0].active,
        [Some(crate::ActiveBound::Upper)]
    );
    assert_eq!(
        f.solution.step.local[1].active,
        [Some(crate::ActiveBound::Lower)]
    );
    assert!(f.solution.step.local_variance(2, 0).unwrap().conditional);
    reverse.background = [Some([3.; 2].into()), Some([7.; 2].into())];
    let model = CountsModel::new(&reverse, &cal, &cfg).unwrap();
    let r = Empty::Open.profile(&model, &model.fit_start()).unwrap();
    assert_eq!(r.loss, 6.);
    d.sample[0] = 100;
    let threshold = cal.energy_scale.energy_ev(101.);
    let table = Arc::make_mut(&mut cfg.groups[0].members[0].0)
        .smooth
        .get_mut(&1)
        .unwrap();
    table.boundaries = vec![4];
    table.points = vec![
        (1e-6, 2.),
        (threshold - 1e-5, 2.),
        (threshold + 1e-5, 0.),
        (1e8, 0.),
    ];
    let mut with_floor = cfg.clone();
    with_floor.background[0] = Parameter {
        initial: 0.1,
        lower: 0.,
        upper: 1.,
    };
    let mut edge = empty.clone();
    edge.open = vec![0, 30];
    let mut bright = d.clone();
    bright.sample = vec![425, 150];
    let mut start = with_floor.clone();
    start.background[0].initial = 0.;
    roles[5] = Shared;
    let released = refine(
        &[Some(edge), Some(bright)],
        &start,
        &cal,
        &roles,
        &FitControl::new(100),
    )
    .unwrap()
    .solution;
    assert_eq!(released.step.active, [None]);
    assert!((released.x[0][5] - 0.25).abs() < 1e-6, "{:?}", released.x);
    assert!((released.x[1][0] - 2_f64.ln() / 2.).abs() < 1e-6);
    assert!(released.step.lambda <= 1e-6);
    roles[5] = Fixed;
    empty.background[1] = Some([7.; 2].into());
    let model = CountsModel::new(&empty, &cal, &with_floor).unwrap();
    let limit = Empty::Sample.profile(&model, &model.fit_start()).unwrap();
    let expected = 14. + 100. * (1.2_f64.ln() + 3.2_f64.ln());
    assert!((limit.loss - expected).abs() < 1e-8);
    assert!((limit.score[5] + 200. / 1.2 + 200. / 3.2).abs() < 1e-8);
    assert_eq!(limit.score[0], 0.);
    empty.background[0] = Some([10., 100.].into());
    let model = CountsModel::new(&empty, &cal, &with_floor).unwrap();
    let limit = Empty::Sample.profile(&model, &model.fit_start()).unwrap();
    let b = 100. / 3.2 - 10.;
    assert!((limit.observations[0].1 - (b + 10.)).abs() < 1e-10);
    assert!((limit.observations[1].1 - (2.2 * b + 7.)).abs() < 1e-10);
    assert_eq!(limit.observations[2..], [(100., 100.), (0., 7.)]);
    assert!((limit.score[5] + 2. * b).abs() < 1e-9);
    let model = CountsModel::new(&reverse, &cal, &cfg).unwrap();
    let reverse_limit = Empty::Open.profile(&model, &model.fit_start()).unwrap();
    let beam = 80. / 3. - 7. / 2.;
    assert!((reverse_limit.observations[0].1 - (beam + 3.)).abs() < 1e-9);
    assert_eq!(reverse_limit.observations[2..], [(0., 3.), (80., 80.)]);
    let mut no_floor = empty.clone();
    no_floor.background[0] = None;
    let model = CountsModel::new(&no_floor, &cal, &cfg).unwrap();
    let at_zero = Empty::Sample.profile(&model, &model.fit_start()).unwrap();
    assert_eq!(at_zero.observations[2..], [(100., 100.), (0., 7.)]);
    assert!((at_zero.score[10] + 14.).abs() < 1e-9);
    cfg.groups[0].density.lower = 0.;
    cfg.normalization[0] = Parameter {
        initial: 0.65,
        lower: 0.1,
        upper: 1.5,
    };
    roles[2] = Shared;
    let mut dim = d.clone();
    dim.open.fill(0);
    dim.sample.fill(10);
    for (edge, a) in [(None, 0.5), (Some(dim), 0.6)] {
        let both = edge.is_some();
        let fit = refine(
            &[Some(d.clone()), edge],
            &cfg,
            &cal,
            &roles,
            &FitControl::new(100),
        )
        .unwrap();
        let s = fit.solution;
        assert_eq!(s.termination, CountsTermination::Stationary);
        assert!((s.x[0][2] - a).abs() < 1e-6);
        assert!((s.x[0][0] - (a / 0.4).ln() / 2.).abs() < 1e-6);
        assert_eq!(s.step.shared_variance(0).unwrap().conditional, both);
        if both {
            assert_eq!(s.x[1][0], 0.);
            assert_eq!(s.step.local[1].active, [Some(crate::ActiveBound::Lower)]);
            assert!(s.step.local_variance(1, 0).is_none());
        }
    }
}

pub(crate) fn masked(mut data: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    let rate = vec![1, 4, 2, 8, 1, 4, 1, 6];
    data.open = rate.into_iter().map(|x| x * 1000000).collect();
    data.sample = vec![
        1251171, 4971961, 2466530, 9807088, 1218164, 4827517, 1195379, 7115798,
    ];
    let mut other = data.clone();
    other.sample = vec![
        1066177, 4236826, 2101839, 8357049, 1038051, 4113739, 1018634, 6063683,
    ];
    data.excluded = Some([false, true, true, false, false, false, false, false].into());
    other.excluded = Some([false, false, false, false, true, true, false, false].into());
    let pixels = [Some(data), Some(other)];
    cfg.reference_energy_ev = Some(50.);
    cfg.normalization[1] = Parameter::fixed(0.4);
    let mut roles = [Role::Fixed; 10];
    roles[0] = Role::Pixel;
    let f = refine(&pixels, &cfg, &cal, &roles, &FitControl::new(100)).unwrap();
    assert_eq!(f.solution.termination, CountsTermination::Stationary);
    for (row, n) in f.solution.x.iter().zip([0.24, 0.32]) {
        assert!((row[0] - n).abs() < 2e-7, "{} vs {n}", row[0]);
    }
}

pub(crate) fn strip(group: CountsGroup, cal: Calibration) {
    use Role::*;
    for (row, expected) in include_str!("edge.jsonl")
        .lines()
        .zip([&[49][..], &[48, 49, 53, 56][..]])
    {
        let (_, s, b): (usize, Vec<Vec<u64>>, Vec<Vec<u64>>) = serde_json::from_str(row).unwrap();
        let pixels: Vec<_> = s
            .into_iter()
            .zip(b)
            .map(|(sample, open)| {
                Some(CountsData {
                    bin_edges_us: (0..=64).map(|i| 99.05 + 0.1 * i as f64).collect(),
                    exposure_ratio: 6.,
                    sample,
                    open,
                    ..Default::default()
                })
            })
            .collect();
        let free = |initial, lower, upper| Parameter {
            initial,
            lower,
            upper,
        };
        let mut cfg = CountsConfig::new(free(293.6, 1., f64::INFINITY));
        cfg.groups = vec![group.clone()];
        cfg.groups[0].density = free(0.00035, 0., f64::INFINITY);
        cfg.reference_energy_ev = Some(50.);
        cfg.uniform_flux = true;
        cfg.normalization = [
            free(1.02, 0.5, 1.5),
            free(0.02, -0.05, 0.05),
            free(-0.02, -0.05, 0.05),
        ];
        let roles = [
            Pixel, Shared, Shared, Shared, Shared, Fixed, Fixed, Fixed, Fixed, Fixed,
        ];
        let f = refine(
            &pixels,
            &cfg,
            &cal,
            &roles,
            &FitControl::new(cfg.max_iterations),
        )
        .unwrap();
        let s = &f.solution;
        assert_eq!(s.termination, CountsTermination::Stationary);
        assert!(matches!(f.status, GridStatus::Compared { .. }));
        let mut missing = vec![];
        for (i, &j) in f.roster.included.iter().enumerate() {
            let d = pixels[j].as_ref().unwrap();
            if s.step.local[i].missing[0] {
                assert!(d.sample.iter().all(|&x| x == 0));
                assert_eq!(s.losses[i], 0.);
                assert!(s.step.local_variance(i, 0).is_none());
                missing.push(j);
            }
            if d.open.iter().all(|&x| x == 0) {
                assert_eq!(s.x[i][0], 0.);
                assert_eq!(s.step.local[i].active[0], Some(crate::ActiveBound::Lower));
            }
        }
        assert_eq!(missing, expected);
        assert!(s.step.conditional());
    }
}

fn check_flat(mut cfg: CountsConfig, mut d: CountsData, cal: &Calibration) {
    use nereids_core::records::{Bound, JointValue};
    let run = |cfg: &CountsConfig, d: CountsData| {
        let mut roles = vec![Role::Fixed; 10 + d.background.iter().flatten().count()];
        roles[0] = Role::Pixel;
        report::fit(&[Some(d)], cfg, cal, &roles, &FitControl::new(20)).unwrap()
    };
    let mut flat = cfg.clone();
    let table = Arc::make_mut(&mut flat.groups[0].members[0].0)
        .smooth
        .get_mut(&1)
        .unwrap();
    for p in &mut table.points {
        p.1 = 0.;
    }
    for arm in [0, 1] {
        let mut blank = d.clone();
        if arm == 0 {
            blank.sample.fill(0)
        } else {
            blank.open.fill(0)
        }
        let mut dark = blank.clone();
        dark.background[arm] = Some([200.; 2].into());
        for m in [run(&flat, blank), run(&cfg, dark)] {
            assert!(matches!(m.pixels[0].local[0], JointValue::Unidentified));
            assert!(!m.conditional());
            assert!(m.local_error(0, 0).is_none());
            assert!(m.spatial_estimate(0, &[(0, 1.)]).is_none());
            m.validate().unwrap();
        }
    }
    d.sample.fill(0);
    d.background[0] = Some([125., 10.].into());
    let m = run(&cfg, d.clone());
    assert_eq!(m.pixels[0].bound, [Bound::Upper]);
    let r = 2. * (-2_f64).exp();
    let a = crate::poisson::bin_deviance(100., 125.);
    let b = 100. / (1. + r) - 10.;
    let expected = a + crate::poisson::bin_deviance(100., b + 10.) + r * b;
    assert!((m.deviance - 2. * expected).abs() < 1e-10);
    cfg.groups[0].density.upper = f64::INFINITY;
    let m = run(&cfg, d);
    assert!(matches!(m.pixels[0].local[0], JointValue::NoSampleCounts));
    assert!((m.deviance - 2. * a).abs() < 1e-10);
}
