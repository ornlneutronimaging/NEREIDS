use super::*;
use crate::{ActiveBound, CountPrediction, CountsTermination};
use nereids_core::records::{Bound, GridDiagnostics, JointPixel, JointReport, JointStop};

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
        let local = values(x, Role::Pixel);
        let observations = d.informative_bins();
        remaining += observations - local.len();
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
        degrees_of_freedom: remaining - shared.len(),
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
        score_norm: s.score_norm,
        local_score: s.local_score,
        shared_score: s.shared_score,
        deviance: s.deviance,
    })
}

fn replay(
    report: &JointReport,
    index: usize,
    data: &CountsData,
    cfg: &CountsConfig,
    cal: &Calibration,
) -> Result<CountPrediction, CountsError> {
    let p = report.parameters(index).ok_or(CountsError::NoCounts)?;
    data.validate()?;
    if data.bin_edges_us.as_ref() != report.edges_us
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
    let mut pixel = data.clone();
    let mask = |bins: &[usize]| -> Result<_, CountsError> {
        let mut excluded = vec![false; data.open.len()];
        for &i in bins {
            *excluded
                .get_mut(i)
                .ok_or(CountsError::InvalidInput("Invalid recorded bin mask."))? = true;
        }
        Ok(Some(excluded.into()))
    };
    let row = report
        .pixels
        .iter()
        .find(|r| r.index == index)
        .ok_or(CountsError::NoCounts)?;
    pixel.excluded = mask(&row.excluded_bins)?;
    pixel.validate()?;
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
        &pixel,
        resolved.as_ref().unwrap_or(cal),
        &config,
        report.grid.level,
    )?;
    let model = CountsModel::with_support(&pixel, &config, Arc::new(grid), [false; 2])?;
    model.spectra(&p)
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
    let mut empty = d.clone();
    empty.open.fill(0);
    d.excluded = Some([false, true, false].into());
    let mut other = d.clone();
    other.excluded = Some([true, false, false].into());
    let pixels = [Some(d.clone()), None, Some(empty), Some(other)];
    let m = fit(&pixels, &cfg, &cal, &roles, &FitControl::new(100)).unwrap();
    assert_eq!(m.degrees_of_freedom, 1);
    assert_eq!(m.shared_pixel_count, 2);
    assert!(m.excluded[&2].contains("open-beam"));
    assert_eq!(m.bounds_changed, Some(false));
    assert_eq!(m.excluded.keys().copied().collect::<Vec<_>>(), [2]);
    assert!(m.parameters(1).is_none() && m.parameters(2).is_none());
    assert!(m.inferred_flux && !m.conditional());
    assert_eq!(m.deviance, m.pixels.iter().map(|r| r.deviance).sum::<f64>());
    assert!(m.pixels[0].loading[0][0] != 0.);
    let local = m.pixels[0].covariance[0][0];
    let common = m.pixels[0].loading[0][0].powi(2) * m.shared_covariance[0][0];
    assert!((m.local_error(0, 0).unwrap().0.powi(2) - local - common).abs() < 1e-14);
    assert!(m.local_error(1, 0).is_none());
    let expected = -(0.4_f64).ln() / 2.;
    assert!((m.parameters(3).unwrap()[0] - expected).abs() < 1e-8);
    cfg.max_iterations = 0;
    d.excluded = None;
    let result = replay(&m, 0, &d, &cfg, &cal).unwrap();
    assert!((result.open[0] - 100.).abs() < 1e-5 && result.open[1] == 0.);
    assert!((result.sample[2] - 80.).abs() < 1e-5);
    d.exposure_ratio = 1.;
    assert!(replay(&m, 0, &d, &cfg, &cal).is_err());
    cfg.groups[0].density.upper = 0.2;
    let b = fit(&pixels, &cfg, &cal, &roles, &FitControl::new(100)).unwrap();
    assert_eq!(b.degrees_of_freedom, 1);
    assert!(b.conditional());
    assert!(b.local_error(0, 0).is_none());
    assert_eq!(b.pixels[1].bound, [Bound::Upper]);
    assert_eq!(b.pixels[0].covariance[0][0], 0.);
}
