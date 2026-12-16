mod inputs;
use super::*;
use crate::CountPrediction;
use crate::{ActiveBound, CountsTermination};
use nereids_core::records::JointArchive;
use nereids_core::records::{
    Bound, GridDiagnostics, JointMaximum, JointPixel, JointReport, JointStop, JointValue,
};

fn bounds(active: &[Option<ActiveBound>]) -> Vec<Bound> {
    active
        .iter()
        .map(|b| match b {
            None => Bound::Free,
            Some(ActiveBound::Upper) => Bound::Upper,
            Some(ActiveBound::Lower) => Bound::Lower,
            Some(ActiveBound::Both) => Bound::Fixed,
        })
        .collect()
}

fn exclusions(d: &CountsData) -> Vec<usize> {
    (0..d.open.len()).filter(|&i| !d.included(i)).collect()
}

pub(in crate::joint) fn fit(
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
) -> Result<JointReport, Stop> {
    if roles.get(cfg.groups.len()) == Some(&Role::Pixel) {
        return Err(
            CountsError::InvalidInput("A joint map requires fixed or shared temperature.").into(),
        );
    }
    assemble(pixels, cfg, cal, roles, control)
}

pub(in crate::joint) fn assemble(
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
) -> Result<JointReport, Stop> {
    with_cache(pixels, cfg, cal, roles, control, MEAN_LIMIT)
}

fn with_cache(
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
    limit: u64,
) -> Result<JointReport, Stop> {
    let r = refine_to(GRID_TOLERANCE, limit, pixels, cfg, cal, roles, control)?;
    let source = inputs::inputs(&r, pixels, cfg, cal, control)?;
    let first = pixels[r.roster.included[0]].as_ref().unwrap();
    let (max_shift, bounds_changed) = match r.status {
        GridStatus::Compared {
            shift,
            bounds_changed,
        } => (shift, Some(bounds_changed)),
        GridStatus::Roundoff => (None, None),
    };
    let resolved = crate::fit::initial_moderator(cfg, cal)?;
    let cal = resolved.as_ref().unwrap_or(cal);
    let s = r.solution;
    let values = |row: &[f64], kind: Role| {
        row.iter()
            .zip(roles)
            .filter_map(|(&x, &k)| (k == kind).then_some(x))
            .collect::<Vec<_>>()
    };
    let shared = values(&s.x[0], Role::Shared);
    let names = crate::fit::counts_parameter_names(cfg, first);
    let mut unresolved = vec![vec![]; s.x.len()];
    let mut shared_unresolved = vec![];
    for (pixel, j) in s.unresolved.terms {
        if let Some(i) = pixel {
            unresolved[i].push(names[j].clone());
        } else {
            shared_unresolved.push(names[j].clone());
        }
    }
    let mut local_rank = s.unresolved.local.into_iter();
    let withheld = |pixel, role| {
        names
            .iter()
            .zip(roles)
            .filter(|(_, r)| **r == role)
            .enumerate()
            .filter(|(k, _)| s.step.zero.contains(&(pixel, *k)))
            .map(|(_, (n, _))| {
                (
                    n.clone(),
                    nereids_core::records::JointErrorCheck::Unavailable(
                        JointReport::ZERO_MEAN.into(),
                    ),
                )
            })
            .collect()
    };
    let mut rows = Vec::new();
    let mut remaining = 0;
    for ((&index, x), mut block) in r.roster.included.iter().zip(&s.x).zip(s.step.local) {
        let d = pixels[index].as_ref().unwrap();
        let deviance = 2. * s.losses[rows.len()];
        let local: Vec<_> = roles
            .iter()
            .enumerate()
            .filter(|(_, r)| **r == Role::Pixel)
            .enumerate()
            .map(|(k, (j, _))| {
                if !block.missing[k] {
                    return JointValue::Estimate(x[j]);
                }
                if j < cfg.groups.len() {
                    let density = cfg.groups[j].density;
                    match Empty::arm(d).filter(|arm| !arm.bound(density).0.is_finite()) {
                        Some(Empty::Sample) => return JointValue::NoSampleCounts,
                        Some(Empty::Open) => return JointValue::NoOpenCounts,
                        None => (),
                    }
                }
                JointValue::Unidentified
            })
            .collect();
        for (k, &missing) in block.missing.iter().enumerate() {
            if missing || block.active[k].is_some() {
                block.cov[k].fill(0.);
                for row in &mut block.cov {
                    row[k] = 0.;
                }
                block.loading[k].fill(0.);
            }
            for (v, bound) in block.loading[k].iter_mut().zip(&s.step.active) {
                if bound.is_some() {
                    *v = 0.;
                }
            }
        }
        let observations = d.informative_bins();
        remaining += observations as i64 - local.len() as i64;
        rows.push(JointPixel {
            rank_evidence: local_rank.next(),
            error_checks: withheld(Some(rows.len()), Role::Pixel),
            index,
            local,
            data_do_not_determine: std::mem::take(&mut unresolved[rows.len()]),
            observations,
            bound: bounds(&block.active),
            covariance: block.cov,
            loading: block.loading,
            excluded_bins: exclusions(d),
            deviance,
        });
    }
    let report = JointReport {
        rank_evidence: Some(s.unresolved.shared),
        inputs: Some(source),
        optimum: s.optimum,
        maximum: if s.verified {
            JointMaximum::Local
        } else {
            JointMaximum::Unverified
        },
        shared_error_checks: withheld(None, Role::Shared),
        names,
        data_do_not_determine: shared_unresolved,
        no_counts: pixels
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                let d = d.as_ref()?;
                (0..d.open.len())
                    .all(|j| !d.included(j) || (d.open[j] == 0 && d.sample[j] == 0))
                    .then_some(i)
            })
            .collect(),
        shared_pixel_count: if shared.is_empty() { 0 } else { rows.len() },
        bounds_changed,
        roles: roles.to_vec(),
        fixed: values(&s.x[0], Role::Fixed),
        degrees_of_freedom: remaining - shared.len() as i64,
        shared,
        active_zero_means: s
            .step
            .domain
            .iter()
            .map(|&(i, _)| r.roster.included[i])
            .collect(),
        shared_bounds: bounds(&s.step.active),
        shared_covariance: s.step.common,
        pixels: rows,
        pixel_count: pixels.len(),
        excluded: r
            .roster
            .excluded
            .iter()
            .map(|(i, e)| (*i, e.to_string()))
            .collect(),
        flight_path_m: cal.energy_scale.flight_path_m,
        time_zero_us: cal.energy_scale.t0_us,
        nodes_per_bin: cfg.nodes_per_bin,
        pre_origin_limit: cfg.pre_origin_limit,
        exposure_ratio: first.exposure_ratio,
        edges_us: first.bin_edges_us.to_vec(),
        excluded_bins: (0..first.open.len())
            .filter(|&b| {
                r.roster
                    .included
                    .iter()
                    .all(|&i| !pixels[i].as_ref().unwrap().included(b))
            })
            .collect(),
        incident_flux: r.incident_flux.as_deref().map(<[_]>::to_vec),
        inferred_flux: !cfg.uniform_flux && cfg.incident_flux.is_none(),
        reference_ev: r.reference_ev,
        grid: GridDiagnostics {
            uniform_fallback_bins: r.fallback,
            bin_averaged: true,
            level: r.level,
            max_shift,
            max_pre_origin_fraction: Some(r.omission),
        },
        termination: match s.termination {
            CountsTermination::Stationary => JointStop::Stationary,
            CountsTermination::Roundoff => JointStop::Roundoff,
        },
        iterations: s.iterations,
        accepted_steps: Some(s.accepted_steps),
        score_norm: s.step.lambda,
        damped_pixels: s.damped_pixels,
        max_damping: s.max_damping,
        deviance: s.deviance,
    };
    report.validate().map_err(CountsError::InvalidInput)?;
    Ok(report)
}

pub(super) fn replay(
    report: &JointReport,
    index: usize,
    data: &CountsData,
    cfg: &CountsConfig,
    cal: &Calibration,
) -> Result<CountPrediction, CountsError> {
    report.validate().map_err(CountsError::InvalidInput)?;
    if report.roles.get(cfg.groups.len()) == Some(&Role::Pixel) {
        return Err(CountsError::InvalidInput(
            "A joint map requires fixed or shared temperature.",
        ));
    }
    let p = report.parameters(index).ok_or(CountsError::NoCounts)?;
    data.validate()?;
    if !inputs::matches_input(report, index, data, cfg, cal)?
        || data.bin_edges_us.as_ref() != report.edges_us
        || report.exposure_ratio != data.exposure_ratio
        || report.flight_path_m != cal.energy_scale.flight_path_m
        || report.time_zero_us != cal.energy_scale.t0_us
        || report.names != crate::fit::counts_parameter_names(cfg, data)
        || report.grid.level > 3
    {
        return Err(CountsError::InvalidInput(
            "Restore the recorded map inputs to replay this pixel.",
        ));
    }
    let config = CountsConfig {
        nodes_per_bin: report.nodes_per_bin,
        pre_origin_limit: report.pre_origin_limit,
        reference_energy_ev: Some(report.reference_ev),
        uniform_flux: report.incident_flux.is_none(),
        incident_flux: report.incident_flux.clone().map(Into::into),
        ..cfg.clone()
    };
    let resolved = crate::fit::initial_moderator(cfg, cal)?;
    let grid = Prepared::new(
        data,
        resolved.as_ref().unwrap_or(cal),
        &config,
        report.grid.level,
    )?;
    if grid.fallback
        != report.inputs.as_ref().unwrap().pixels[report
            .pixels
            .binary_search_by_key(&index, |p| p.index)
            .unwrap()]
        .1
    {
        return Err(CountsError::InvalidInput(
            "The flat flux fallback differs from the stored map.",
        ));
    }
    let model = CountsModel::with_support(data, &config, Arc::new(grid), [false; 2])?;
    model.spectra(&p)
}

pub(crate) fn check_report(mut d: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    sensitivity::check(d.clone(), cfg.clone(), &cal);
    cfg.max_iterations = 100;
    let mut roles = vec![Role::Fixed; 10];
    roles[0] = Role::Pixel;
    roles[3] = Role::Shared;
    cfg.normalization[1] = Parameter {
        initial: 0.,
        lower: -1.,
        upper: 1.,
    };
    let mut e = d.clone();
    e.open.fill(0);
    let mut f = d.clone();
    f.sample.fill(0);
    let mut blank = e.clone();
    blank.sample.fill(0);
    d.excluded = Some([false, true, false].into());
    let pixels = [Some(d.clone()), None, Some(e), Some(f), Some(blank)];
    let mut thermal = cfg.clone();
    thermal.temperature = Parameter {
        initial: 300.,
        lower: 1.,
        upper: 1000.,
    };
    let mut per_pixel = roles.clone();
    per_pixel[1] = Role::Pixel;
    let err = fit(&pixels, &thermal, &cal, &per_pixel, &FitControl::new(100)).unwrap_err();
    assert!(matches!(
        err.reason,
        Reason::Model(CountsError::InvalidInput(
            "A joint map requires fixed or shared temperature."
        ))
    ));
    let m = fit(&pixels, &cfg, &cal, &roles, &FitControl::new(100)).unwrap();
    let shorter = fit(&pixels, &cfg, &cal, &roles, &FitControl::new(90)).unwrap();
    assert_eq!(shorter.inputs.as_ref().unwrap().max_iterations, 90);
    let saved = replay(&shorter, 0, &d, &cfg, &cal).unwrap();
    assert_eq!(saved.open, replay(&m, 0, &d, &cfg, &cal).unwrap().open);
    let mut flux = cfg.clone();
    flux.incident_flux = Some([(100., 0.), (101., 0.), (102., 0.), (103., 1.)].into());
    let other = CountsData {
        excluded: None,
        ..d.clone()
    };
    let mut simple = roles.clone();
    simple[3] = Role::Fixed;
    flux.normalization[1] = Parameter::fixed(0.);
    let pair = [Some(d.clone()), Some(other.clone())];
    let a = fit(&pair, &flux, &cal, &simple, &FitControl::new(100)).unwrap();
    let provenance = a.inputs.as_ref().unwrap().mean_cache.as_ref().unwrap();
    assert!(provenance.cached);
    assert_eq!(
        (provenance.required_bytes, provenance.limit_bytes),
        (160, 8 << 30)
    );
    for limit in [159, 160] {
        let mut test =
            with_cache(&pair, &flux, &cal, &simple, &FitControl::new(100), limit).unwrap();
        let cache = test.inputs.as_mut().unwrap().mean_cache.as_mut().unwrap();
        assert_eq!(cache.cached, limit == 160);
        *cache = provenance.clone();
        assert_eq!(
            serde_json::to_vec(&a).unwrap(),
            serde_json::to_vec(&test).unwrap()
        );
        test.inputs
            .as_mut()
            .unwrap()
            .mean_cache
            .as_mut()
            .unwrap()
            .required_bytes += 32;
        assert!(test.validate().is_err());
    }
    let run = |threads| {
        fit(
            &pair,
            &flux,
            &cal,
            &simple,
            &FitControl {
                threads: Some(threads),
                ..FitControl::new(100)
            },
        )
        .unwrap()
    };
    assert_eq!(
        serde_json::to_vec(&run(1)).unwrap(),
        serde_json::to_vec(&run(2)).unwrap()
    );
    assert_eq!(a.grid.uniform_fallback_bins, 2);
    assert_eq!(
        a.inputs
            .as_ref()
            .unwrap()
            .pixels
            .iter()
            .map(|x| x.1)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    replay(&a, 0, &d, &flux, &cal).unwrap();
    assert!(replay(&a, 0, &other, &flux, &cal).is_err());
    let mut bad = a.clone();
    bad.inputs.as_mut().unwrap().pixels[0].1 = 2;
    assert!(replay(&bad, 0, &d, &flux, &cal).is_err());
    let bytes = serde_json::to_vec(&JointArchive::V1(m)).unwrap();
    let JointArchive::V1(m) = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(m.maximum, JointMaximum::Unverified);
    assert_eq!(m.accepted_steps.as_ref().unwrap().len(), m.iterations);
    let mut invalid = m.clone();
    invalid.accepted_steps = Some(vec![]);
    assert!(invalid.iterations > 0 && invalid.validate().is_err());
    let mut invalid = m.clone();
    invalid.damped_pixels = invalid.pixel_count + 1;
    assert!(invalid.validate().is_err());
    invalid = m.clone();
    invalid.pixels[1].bound[0] = Bound::Lower;
    assert!(invalid.validate().is_err());
    let reject = |bad: &JointReport| {
        let bytes = serde_json::to_vec(bad).unwrap();
        assert!(serde_json::from_slice::<JointReport>(&bytes).is_err());
        let bytes = serde_json::to_vec(&JointArchive::V1(bad.clone())).unwrap();
        assert!(serde_json::from_slice::<JointArchive>(&bytes).is_err());
    };
    reject(&invalid);
    let mut bad = m.clone();
    bad.rank_evidence
        .as_mut()
        .unwrap()
        .minimum_false_error
        .push(None);
    reject(&bad);
    let mut bad = m.clone();
    bad.pixels[0]
        .rank_evidence
        .as_mut()
        .unwrap()
        .minimum_false_error[0] = Some(-1.);
    reject(&bad);
    let mut bad = m.clone();
    bad.pixels[0].rank_evidence = None;
    reject(&bad);
    let mut bad = m.clone();
    bad.pixels[0]
        .rank_evidence
        .as_mut()
        .unwrap()
        .certificate_ratio = Some(1.);
    bad.pixels[0].data_do_not_determine.clear();
    reject(&bad);
    assert!(bad.local_error(bad.pixels[0].index, 0).is_none());
    use nereids_core::records::JointOptimum;
    let mut record = serde_json::to_value(&m).unwrap();
    record.as_object_mut().unwrap().remove("optimum");
    record.as_object_mut().unwrap().remove("rank_evidence");
    for p in record["pixels"].as_array_mut().unwrap() {
        p.as_object_mut().unwrap().remove("rank_evidence");
    }
    let old: JointReport = serde_json::from_value(record).unwrap();
    assert_eq!(old.optimum, JointOptimum::Unverified);
    for v in [1e-3, -1., f64::NAN] {
        let mut bad = m.clone();
        bad.optimum = JointOptimum::Verified(v);
        reject(&bad);
    }
    let mut bad = m.clone();
    bad.shared_bounds[0] = Bound::Fixed;
    reject(&bad);
    bad.shared_bounds[0] = Bound::Upper;
    reject(&bad);
    let mut bad = m.clone();
    bad.pixels[1].loading[0][0] = 1.;
    reject(&bad);
    let mut bad = m.clone();
    bad.pixels[1].covariance[0][0] = 1.;
    reject(&bad);
    let mut bad = m.clone();
    bad.names[3] = "density group 2 (X)".into();
    reject(&bad);
    let mut bad = old;
    bad.inputs = None;
    bad.roles[4] = Role::Shared;
    bad.fixed.remove(1);
    bad.shared.push(1.);
    bad.shared_bounds.push(Bound::Free);
    for p in &mut bad.pixels {
        p.loading[0].push(0.);
    }
    bad.degrees_of_freedom -= 1;
    bad.shared_covariance = vec![vec![1., 1.], vec![1., 1.]];
    bad.validate().unwrap();
    let mut indefinite = bad.clone();
    indefinite.roles[5] = Role::Shared;
    indefinite.fixed.remove(2);
    indefinite.shared.push(1.);
    indefinite.shared_bounds.push(Bound::Free);
    for p in &mut indefinite.pixels {
        p.loading[0].push(0.);
    }
    indefinite.degrees_of_freedom -= 1;
    indefinite.shared_covariance = vec![
        vec![1., -0.75, -0.75],
        vec![-0.75, 1., -0.75],
        vec![-0.75, -0.75, 1.],
    ];
    reject(&indefinite);
    bad.shared_covariance[0][1] = 0.;
    reject(&bad);
    bad.shared_covariance[0][1] = 2.;
    bad.shared_covariance[1][0] = 2.;
    reject(&bad);
    let mut false_box = m.clone();
    false_box.inputs.as_mut().unwrap().settings[0].2 = Some(0.2);
    reject(&false_box);
    let mut false_start = m.clone();
    false_start.inputs.as_mut().unwrap().settings[1].0 += 1.;
    reject(&false_start);
    let inputs = m.inputs.as_ref().unwrap();
    assert_eq!(inputs.pixels.len(), 3);
    assert_eq!(inputs.max_iterations, 100);
    assert_eq!(inputs.grid_tolerance, 0.1);
    assert_eq!(inputs.settings[0].1, None);
    let rejected = |other: &CountsConfig| assert!(replay(&m, 0, &d, other, &cal).is_err());
    let mut changed = cfg.clone();
    changed.temperature = Parameter::fixed(cfg.temperature.initial + 1.);
    rejected(&changed);
    changed = cfg.clone();
    changed.groups[0].members[0].1 *= 0.75;
    rejected(&changed);
    changed = cfg.clone();
    Arc::make_mut(&mut changed.groups[0].members[0].0).awr += 1.;
    rejected(&changed);
    changed = cfg.clone();
    changed.groups[0].density.initial += 0.01;
    rejected(&changed);
    changed = cfg.clone();
    changed.normalization[1].lower = -2.;
    rejected(&changed);
    let mut counts = d.clone();
    counts.open[0] += 1;
    assert!(replay(&m, 0, &counts, &cfg, &cal).is_err());
    let mut geometry = cal.clone();
    use nereids_physics::resolution::{
        GaussianParams, Moderator, Resolution, ikeda_carpenter::SynthesisGrid,
    };
    geometry.resolution = Resolution::Gaussian(
        GaussianParams::new(cal.energy_scale.flight_path_m, 1., 0., 0.).unwrap(),
    );
    assert!(replay(&m, 0, &d, &cfg, &geometry).is_err());
    changed = cfg.clone();
    let grid = SynthesisGrid {
        e_min_ev: 5.,
        e_max_ev: 300.,
        n_energies: 3,
        n_tau: 129,
    };
    changed.moderator = Some(Moderator::new(
        grid,
        [0., 1., 0.1, 0., 0., 0.].map(Parameter::fixed),
    ));
    rejected(&changed);
    let mut detector = d.clone();
    detector.background[0] = Some([1., 1., 1.].into());
    let mut terms = roles.clone();
    terms.push(Role::Fixed);
    let c = fit(
        &[Some(detector.clone())],
        &cfg,
        &cal,
        &terms,
        &FitControl::new(100),
    )
    .unwrap();
    replay(&c, 0, &detector, &cfg, &cal).unwrap();
    detector.background[0] = Some([2., 1., 1.].into());
    assert!(replay(&c, 0, &detector, &cfg, &cal).is_err());
    let mut no_inputs = m.clone();
    no_inputs.inputs = None;
    assert!(replay(&no_inputs, 0, &d, &cfg, &cal).is_err());
    let mut different = m.clone();
    different.inputs.as_mut().unwrap().grid_tolerance = 0.2;
    assert!(replay(&different, 0, &d, &cfg, &cal).is_err());
    changed = cfg.clone();
    changed.max_iterations = 0;
    rejected(&changed);
    let stored = replay(&m, 0, &d, &cfg, &cal).unwrap();
    assert!((stored.open[0] - 100.).abs() < 1e-5 && stored.open[1] == 0.);
    assert!(replay(&m, 3, &d, &cfg, &cal).is_err());
    let mut other = d.clone();
    other.exposure_ratio = 5.;
    assert!(replay(&m, 0, &other, &cfg, &cal).is_err());
    assert_eq!(m.degrees_of_freedom, 4);
    assert_eq!(m.shared_pixel_count, 3);
    assert_eq!(m.indices().no_counts, (1, vec![4]));
    assert_eq!(m.indices().no_sample_counts, (1, vec![3]));
    assert_eq!(m.indices().no_open_counts, (1, vec![2]));
    assert!(m.spatial_estimate(0, &[(0, 0.5), (3, 0.5)]).is_none());
    assert!(m.spatial_estimate(0, &[(0, 1.), (2, -1.)]).is_none());
    assert!(m.spatial_estimate(0, &[(0, 1.)]).unwrap().1.unwrap().0 > 0.);
    assert_eq!(m.data_do_not_determine, [m.names[3].clone()]);
    assert!(m.local_error(3, 0).is_none());
    assert_eq!(m.excluded.len(), 2);
    assert!(matches!(m.pixels[1].local[0], JointValue::NoOpenCounts));
    assert!(matches!(m.pixels[2].local[0], JointValue::NoSampleCounts));
    for i in 1..5 {
        assert!(m.parameters(i).is_none());
    }
    assert_eq!(m.termination, JointStop::Stationary);
    assert!(m.score_norm <= 1e-6 && m.bounds_changed == Some(false));
    assert!((m.parameters(0).unwrap()[0] + 0.4_f64.ln() / 2.).abs() < 1e-7);
    assert_eq!(m.deviance, m.pixels.iter().map(|p| p.deviance).sum::<f64>());
    assert!(!m.conditional());
    cfg.groups[0].density.upper = 1.;
    let b = fit(&pixels, &cfg, &cal, &roles, &FitControl::new(100)).unwrap();
    assert_eq!(b.pixels[2].bound, [Bound::Upper]);
    assert!(b.conditional());
    assert_eq!(b.indices().on_bound.1, [3]);
    assert!(b.local_error(0, 0).unwrap().1);
    assert!(b.shared_error(0).unwrap().1);
    assert_eq!(b.parameters(3).unwrap()[0], 1.);

    let mut weak = cfg.clone();
    weak.groups[0].density.upper = f64::INFINITY;
    weak.normalization[1] = Parameter {
        initial: 0.01,
        lower: 0.01,
        upper: 0.02,
    };
    let w = fit(&pixels, &weak, &cal, &roles, &FitControl::new(100)).unwrap();
    assert_eq!(w.shared_bounds, [Bound::Lower]);
    assert!(w.shared_error(0).is_none());
    assert_eq!(w.data_do_not_determine, [w.names[3].clone()]);
    assert!(w.local_error(0, 0).unwrap().1);
    let mut dense = m.clone();
    let mut second = dense.pixels[0].clone();
    second.index = 2;
    dense.pixels[1] = second;
    dense.shared_covariance[0][0] = 4.;
    for (p, loading) in dense.pixels.iter_mut().zip([2., -1.]) {
        p.loading[0][0] = loading;
        p.covariance[0][0] = 2.;
    }
    let spread = |a, b| {
        dense
            .spatial_estimate(0, &[(0, a), (2, b)])
            .unwrap()
            .1
            .unwrap()
            .0
    };
    assert_eq!(spread(0.5, 0.5), 2_f64.sqrt());
    assert_eq!(spread(1., -1.), 40_f64.sqrt());
    crate::joint::influence::check(dense);
}

pub(in crate::joint) mod sensitivity;
