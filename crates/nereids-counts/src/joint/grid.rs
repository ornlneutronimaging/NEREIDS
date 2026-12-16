use super::endpoint::Empty;
use super::score::Terms;
use super::solve::{Reason, Solution, Stop};
use super::*;
use crate::model::{CountsModel, Prepared};
use crate::{CountsTermination, FitControl};
use std::sync::Arc;

#[derive(Debug, PartialEq)]
enum GridStatus {
    Roundoff,
    Compared {
        shift: Option<f64>,
        bounds_changed: bool,
    },
}

use nereids_core::records::MeanCache;
const MEAN_LIMIT: u64 = 8 << 30;

struct GridFit {
    mean_cache: MeanCache,
    roster: Roster,
    solution: Solution,
    level: usize,
    status: GridStatus,
    fallback: usize,
    per_pixel: Vec<usize>,
    tolerance: f64,
    omission: f64,
    reference_ev: f64,
    incident_flux: Option<Arc<[(f64, f64)]>>,
}

impl Layout {
    fn decision(
        &self,
        tolerance: f64,
        level: usize,
        coarse: Option<&Solution>,
        fine: &Solution,
    ) -> Result<Option<GridStatus>, CountsError> {
        if fine.termination == CountsTermination::Roundoff {
            return Ok(Some(GridStatus::Roundoff));
        }
        let Some(a) = coarse else { return Ok(None) };
        if a.termination != CountsTermination::Stationary {
            return Ok(Some(GridStatus::Roundoff));
        }
        let mut shift = None;
        let mut bounds_changed = false;
        let mut compare = |i: usize,
                           j: usize,
                           left: Option<crate::ActiveBound>,
                           right: Option<crate::ActiveBound>,
                           var: Option<super::covariance::Variance>|
         -> Result<(), CountsError> {
            bounds_changed |= left != right;
            let distance = (a.x[i][j] - fine.x[i][j]).abs();
            if let Some(v) = var {
                let z = distance / v.value.sqrt();
                if !z.is_finite() {
                    return Err(CountsError::NumericalRange);
                }
                shift = Some(f64::max(shift.unwrap_or(0.), z));
            } else if left != right || distance != 0. {
                shift = Some(f64::INFINITY);
            } else if left.is_none() {
                return Err(CountsError::NumericalRange);
            }
            Ok(())
        };
        let limit = |s: &Solution, i: Option<usize>, k: usize| {
            if s.step.zero.contains(&(i, k)) {
                Some(crate::ActiveBound::Both)
            } else {
                i.map_or_else(|| s.step.active[k], |i| s.step.local[i].active[k])
            }
        };
        for (k, &j) in self.shared.iter().enumerate() {
            compare(
                0,
                j,
                limit(a, None, k),
                limit(fine, None, k),
                fine.step
                    .shared_variance(k)
                    .or_else(|| a.step.shared_variance(k)),
            )?;
        }
        for i in 0..fine.x.len() {
            for (k, &j) in self.local.iter().enumerate() {
                let missing = fine.step.local[i].missing[k];
                if missing != a.step.local[i].missing[k] {
                    if level == 3 {
                        return Err(CountsError::Unidentifiable("a stable local rank"));
                    }
                    return Ok(None);
                }
                if missing {
                    continue;
                }
                compare(
                    i,
                    j,
                    limit(a, Some(i), k),
                    limit(fine, Some(i), k),
                    fine.step
                        .local_variance(i, k)
                        .or_else(|| a.step.local_variance(i, k)),
                )?;
            }
        }
        if shift.is_some_and(|s| s > tolerance) {
            if level == 3 {
                return Err(CountsError::GridNotConverged {
                    max_grid_shift: shift.unwrap(),
                });
            }
            return Ok(None);
        }
        Ok(Some(GridStatus::Compared {
            shift,
            bounds_changed,
        }))
    }
}
const GRID_TOLERANCE: f64 = 0.1;
fn refine(
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
) -> Result<GridFit, Stop> {
    refine_to(GRID_TOLERANCE, MEAN_LIMIT, pixels, cfg, cal, roles, control)
}

fn refine_to(
    tolerance: f64,
    limit_bytes: u64,
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
) -> Result<GridFit, Stop> {
    let roster = Roster::new(pixels, cfg)?;
    let required_bytes = roster
        .included
        .iter()
        .try_fold(0u64, |sum, &i| {
            let d = pixels[i].as_ref().unwrap();
            let bins = (0..d.open.len()).filter(|&j| d.included(j)).count() as u64;
            sum.checked_add(bins.checked_mul(32)?)
        })
        .ok_or(CountsError::NumericalRange)?;
    let mean_cache = MeanCache {
        required_bytes,
        limit_bytes,
        cached: required_bytes <= limit_bytes,
    };
    let result = (|| {
        let poll = |iter| {
            if (control.progress)(iter, f64::NAN, 0.) {
                Err(Stop {
                    reason: Reason::Cancelled,
                    iterations: iter,
                    ..CountsError::NoCounts.into()
                })
            } else {
                Ok(())
            }
        };
        poll(0)?;

        if cfg
            .moderator
            .as_ref()
            .is_some_and(|m| m.shape.iter().any(|p| p.free()))
        {
            return Err(CountsError::FreeModeratorMap.into());
        }
        let resolved = crate::fit::initial_moderator(cfg, cal)?;
        let cal = resolved.as_ref().unwrap_or(cal);
        let first = pixels[roster.included[0]].as_ref().unwrap();
        let mut params: Vec<_> = cfg.groups.iter().map(|g| g.density).collect();
        let groups = params.len();
        params.push(cfg.temperature);
        params.extend(cfg.normalization);
        params.extend(cfg.background);
        for (arm, &p) in first.background.iter().zip(&cfg.background_scales) {
            if arm.is_some() {
                params.push(p);
            }
        }
        let layout = Layout::new(&params, groups, roles)?;

        let mut previous: Option<Solution> = None;
        let mut level = 0;
        let mut total = 0;
        loop {
            let (union, config) = roster.pool(pixels, cfg)?;
            let grid = Arc::new(Prepared::new(&union, cal, &config, level)?);
            let reference_ev = CountsModel::with_support(
                &union,
                &config,
                grid.clone(),
                [groups, groups + 1].map(|j| layout.shared.contains(&j)),
            )?
            .reference_energy;
            let config = CountsConfig {
                reference_energy_ev: Some(reference_ev),
                ..config.clone()
            };

            let mut grids = vec![(union.excluded.clone(), grid.clone())];
            let mut models = Vec::new();
            for &i in &roster.included {
                poll(total)?;
                let d = pixels[i].as_ref().unwrap();
                let failed = |e: CountsError| Stop {
                    pixel: Some(i),
                    iterations: total,
                    ..e.into()
                };
                let grid = match grids.iter().find(|(mask, _)| mask == &d.excluded) {
                    Some((_, g)) => g.clone(),
                    None => {
                        let g = Arc::new(Prepared::new(d, cal, &config, level).map_err(failed)?);
                        grids.push((d.excluded.clone(), g.clone()));
                        g
                    }
                };
                models.push(
                    CountsModel::with_support(d, &config, grid, [false, false]).map_err(failed)?,
                );
            }
            let start = previous.as_ref().map_or_else(
                || models.iter().map(CountsModel::fit_start).collect(),
                |f| f.x.clone(),
            );
            let budget = FitControl {
                max_iterations: control.max_iterations - total,
                threads: control.threads,
                progress: &|i, d, s| (control.progress)(total + i, d, s),
            };
            let damping = previous
                .as_ref()
                .map_or_else(|| vec![0.; models.len()], |s| s.damping.clone());
            let ends: Vec<_> = models.iter().map(|m| Empty::arm(m.data)).collect();
            let evaluate = |i: usize, x: &[f64]| {
                match ends[i] {
                    None => Terms::counts(&models[i], x),
                    Some(arm) => arm.profile(&models[i], x),
                }
                .map(Terms::compact)
            };
            let means = |i: usize, x: &[f64]| {
                if ends[i].is_some() {
                    return evaluate(i, x);
                }
                let mut out = Terms::zero(x.len());
                let (ratios, _) = models[i].evaluate(x, false)?;
                let d = models[i].data;
                for (j, pair) in models[i].pairs(x, &ratios, None)?.iter().enumerate() {
                    if d.included(j) {
                        let (u, v) = pair.means();
                        out.observations
                            .extend([(d.open[j] as f64, u), (d.sample[j] as f64, v)]);
                    }
                }
                Ok(out)
            };
            let mut fit = layout
                .solve_with(
                    start,
                    &budget,
                    evaluate,
                    damping,
                    if mean_cache.cached {
                        None
                    } else {
                        Some(&means)
                    },
                )
                .map_err(|mut stop| {
                    stop.iterations += total;
                    stop.pixel = stop.pixel.map(|k| roster.included[k]);
                    stop
                })?;
            if fit.iterations == 0
                && let Some(p) = &previous
            {
                fit.damped_pixels = p.damped_pixels;
                fit.max_damping = p.max_damping;
            }
            for (i, arm) in ends.iter().copied().enumerate() {
                if let Some(end) = arm {
                    end.mark(&models[i], &mut fit.x[i], &layout, &mut fit.step.local[i])
                        .map_err(|e| Stop {
                            pixel: Some(roster.included[i]),
                            iterations: total + fit.iterations,
                            ..e.into()
                        })?;
                }
            }
            if let Some(p) = &previous {
                fit.accepted_steps
                    .splice(..0, p.accepted_steps.iter().copied());
            }
            total += fit.iterations;
            fit.iterations = total;

            let decision = layout
                .decision(tolerance, level, previous.as_ref(), &fit)
                .map_err(|e| Stop {
                    x: fit.x.clone(),
                    iterations: total,
                    deviance: Some(fit.deviance),
                    ..e.into()
                })?;
            if let Some(status) = decision {
                let at_endpoint = |i: usize, x: &[f64]| {
                    if let Some(arm) = ends[i]
                        && cfg
                            .groups
                            .iter()
                            .any(|g| g.density.free() && !arm.bound(g.density).0.is_finite())
                    {
                        arm.profile(&models[i], x)
                    } else {
                        Terms::counts(&models[i], x)
                    }
                    .map(Terms::compact)
                };
                let names = crate::fit::counts_parameter_names(cfg, first);
                layout
                    .verify(&mut fit, control, at_endpoint, |j| names[j].clone())
                    .map_err(|mut stop| {
                        stop.pixel = stop.pixel.map(|i| roster.included[i]);
                        stop
                    })?;
                return Ok(GridFit {
                    mean_cache,
                    roster: Roster {
                        included: roster.included.clone(),
                        excluded: roster.excluded.clone(),
                    },
                    solution: fit,
                    level,
                    status,
                    fallback: grid.fallback,
                    tolerance,
                    per_pixel: models.iter().map(|m| m.prepared.fallback).collect(),
                    omission: models
                        .iter()
                        .map(CountsModel::max_pre_origin_fraction)
                        .fold(0., f64::max),
                    reference_ev,
                    incident_flux: config.incident_flux.clone(),
                });
            }
            previous = Some(fit);
            level += 1;
        }
    })();
    result.map_err(|mut e: Stop| {
        e.excluded = roster.excluded;
        e
    })
}

pub(crate) fn check_grid(mut d: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    use Role::*;
    let mut roles = [Fixed; 10];
    roles[0] = Pixel;
    let mut e = d.clone();
    d.excluded = Some([false, true, false].into());
    e.excluded = Some([true, false, false].into());
    e.sample.fill(240);
    let pixels = [Some(d.clone()), None, Some(e.clone())];
    let fit = refine(&pixels, &cfg, &cal, &roles, &FitControl::new(80)).unwrap();
    assert_eq!(fit.roster.included, [0, 2]);
    assert_eq!(fit.level, 1);
    assert_eq!(fit.fallback, 0);
    assert_eq!(fit.omission, 0.);
    assert!(
        matches!(fit.status,GridStatus::Compared{shift:Some(v),bounds_changed:false} if v<1e-5)
    );
    let energy = cal.energy_scale;
    assert!(
        (fit.reference_ev - (energy.energy_ev(100.5) * energy.energy_ev(102.5)).sqrt()).abs()
            < 1e-10
    );
    assert_eq!(fit.incident_flux.unwrap()[2].1, 100.);
    for (x, r) in fit.solution.x.iter().zip([0.4_f64, 1.2]) {
        assert!((x[0] + r.ln() / 2.).abs() < 1e-7);
    }
    let err = refine(&pixels, &cfg, &cal, &roles, &FitControl::new(0))
        .err()
        .unwrap();
    assert!(matches!(err.reason, Reason::Limit));
    assert_eq!(err.excluded, [(1, "Masked pixel".into())]);

    cfg.normalization[1] = Parameter {
        initial: 20.,
        lower: -50.,
        upper: 50.,
    };
    roles[3] = Pixel;
    cfg.reference_energy_ev = Some(energy.energy_ev(100.));
    d.excluded = Some([false, false, true].into());
    e.excluded = None;
    let fail = refine(
        &[Some(d), None, Some(e)],
        &cfg,
        &cal,
        &roles,
        &FitControl::new(20),
    )
    .err()
    .unwrap();
    assert_eq!(fail.pixel, Some(2));
    assert!(matches!(
        fail.reason,
        Reason::Model(CountsError::InvalidBin { bin: 2, .. })
    ));
    assert_eq!(fail.excluded[0].0, 1);
}

mod reference;
pub(crate) use reference::{boundary, check_reference, masked, strip};

mod detector;
pub(super) mod report;
