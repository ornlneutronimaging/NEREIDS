use super::*;
use crate::{ActiveBound, CountsTermination};
use nereids_core::records::{
    Bound, GridDiagnostics, JointPixel, JointReport, JointStop, JointValue,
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
    let r = refine(pixels, cfg, cal, roles, control)?;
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
    let mut rows = Vec::new();
    let mut remaining = 0;
    for ((&index, x), block) in r.roster.included.iter().zip(&s.x).zip(s.step.local) {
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
                    match Empty::arm(d) {
                        Some(Empty::Sample) => return JointValue::NoSampleCounts,
                        Some(Empty::Open) => return JointValue::NoOpenCounts,
                        None => (),
                    }
                }
                JointValue::Unidentified
            })
            .collect();
        let observations = d.informative_bins();
        remaining += observations as i64 - local.len() as i64;
        rows.push(JointPixel {
            index,
            local,
            observations,
            bound: bounds(&block.active),
            covariance: block.cov,
            loading: block.loading,
            excluded_bins: exclusions(d),
            deviance,
        });
    }
    Ok(JointReport {
        names: crate::fit::counts_parameter_names(cfg, first),
        shared_pixel_count: if shared.is_empty() { 0 } else { rows.len() },
        bounds_changed,
        roles: roles.to_vec(),
        fixed: values(&s.x[0], Role::Fixed),
        degrees_of_freedom: remaining - shared.len() as i64,
        shared,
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
        score_norm: s.step.lambda,
        damped_pixels: s.damped_pixels,
        max_damping: s.max_damping,
        deviance: s.deviance,
    })
}

pub(crate) fn check_report(mut d: CountsData, mut cfg: CountsConfig, cal: Calibration) {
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
    let m = fit(&pixels, &cfg, &cal, &roles, &FitControl::new(100)).unwrap();
    let bytes = serde_json::to_vec(&m).unwrap();
    let m: JointReport = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(m.degrees_of_freedom, 4);
    assert_eq!(m.shared_pixel_count, 3);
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
    assert_eq!(b.parameters(3).unwrap()[0], 1.);
}
