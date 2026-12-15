use super::score::Terms;
use super::solve::{Reason, Solution, Stop};
use super::support::{Screen, poll, pool};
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

struct GridFit {
    roster: Roster,
    solution: Solution,
    level: usize,
    status: GridStatus,
    fallback: usize,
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
        for (k, &j) in self.shared.iter().enumerate() {
            compare(
                0,
                j,
                a.step.active[k],
                fine.step.active[k],
                fine.step
                    .shared_variance(k)
                    .or_else(|| a.step.shared_variance(k)),
            )?;
        }
        for i in 0..fine.x.len() {
            for (k, &j) in self.local.iter().enumerate() {
                compare(
                    i,
                    j,
                    a.step.local[i].active[k],
                    fine.step.local[i].active[k],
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
fn refine(
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
) -> Result<GridFit, Stop> {
    refine_to(0.1, pixels, cfg, cal, roles, control)
}

fn refine_to(
    tolerance: f64,
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
) -> Result<GridFit, Stop> {
    poll(control, 0)?;
    if cfg
        .moderator
        .as_ref()
        .is_some_and(|m| m.shape.iter().any(|p| p.free()))
    {
        return Err(CountsError::FreeModeratorMap.into());
    }
    let resolved = crate::fit::initial_moderator(cfg, cal)?;
    let cal = resolved.as_ref().unwrap_or(cal);
    let first = pixels
        .iter()
        .flatten()
        .next()
        .ok_or(CountsError::NoCounts)?;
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
    let mut roster = Roster::new(pixels, cfg, &layout)?;
    let mut previous: Option<Solution> = None;
    let mut level = 0;
    let mut total = 0;
    loop {
        let (union, config) = pool(pixels, &roster, cfg)?;
        let grid = Arc::new(Prepared::new(&union, cal, &config, level)?);
        let reference_ev = CountsModel::for_region(&union, &config, grid.clone())?.reference_energy;
        let config = CountsConfig {
            reference_energy_ev: Some(reference_ev),
            ..config.clone()
        };

        let screen = Screen {
            pixels,
            cal,
            layout: &layout,
            control,
        };
        let Some(models) = screen.models(&mut roster, &config, level, total)? else {
            continue;
        };
        let start = previous.as_ref().map_or_else(
            || models.iter().map(CountsModel::fit_start).collect(),
            |f| f.x.clone(),
        );
        let budget = FitControl {
            max_iterations: control.max_iterations - total,
            threads: Some(1),
            progress: &|i, d, s| (control.progress)(total + i, d, s),
        };
        let mut fit = layout
            .solve(start, &budget, |i, x| Terms::counts(&models[i], x))
            .map_err(|mut stop| {
                stop.iterations += total;
                if let Reason::Model(CountsError::UnidentifiableParameters(message)) =
                    &mut stop.reason
                {
                    *message = format!("{message}, retained pixel order {:?}", roster.included);
                }
                stop
            })?;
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
            return Ok(GridFit {
                roster,
                solution: fit,
                level,
                status,
                fallback: grid.fallback,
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
}
pub(crate) fn check_grid(mut data: CountsData, mut cfg: CountsConfig, mut cal: Calibration) {
    use Role::*;
    let control = FitControl::new(80);
    let mut l = super::local::line_layout(Shared);
    l.parameters[0].lower = 0.;
    let solve = |x, a, s| {
        l.solve(vec![vec![x, a]], &control, |_, _| {
            let mut t = Terms::zero(2);
            t.score[0] = s;
            t.loss = 1e20;
            t.info = vec![vec![1., 0.], vec![0., 1.]];
            Ok(t)
        })
        .unwrap()
    };
    let stalled = solve(1., 1., 1.);
    assert_eq!(
        l.decision(0.1, 1, Some(&stalled), &stalled).unwrap(),
        Some(GridStatus::Roundoff)
    );
    let bound = solve(0., 0.05, 0.);
    let compare = |x| l.decision(0.1, 3, Some(&bound), &solve(x, 0.05, 0.));
    assert_eq!(
        compare(0.).unwrap(),
        Some(GridStatus::Compared {
            shift: None,
            bounds_changed: false
        })
    );
    assert_eq!(
        compare(1e-10).unwrap(),
        Some(GridStatus::Compared {
            shift: Some(1e-10),
            bounds_changed: true
        })
    );
    assert!(matches!(
        compare(0.2),
        Err(CountsError::GridNotConverged { .. })
    ));
    assert!(
        l.decision(0.1, 1, Some(&bound), &solve(0.2, 0.05, 0.))
            .unwrap()
            .is_none()
    );
    let mut roles = vec![Fixed; 10];
    roles[0] = Pixel;
    let mut second = data.clone();
    data.excluded = Some([false, true, false].into());
    data.open[1] = 900;
    second.excluded = Some([true, false, false].into());
    second.sample.fill(240);
    let mut empty = second.clone();
    empty.sample.fill(0);
    let pixels = [Some(data.clone()), None, Some(second), Some(empty)];
    cfg.normalization[1] = Parameter {
        initial: 0.1,
        lower: -1.,
        upper: 1.,
    };
    roles[3] = Shared;
    let map = refine(&pixels, &cfg, &cal, &roles, &control).unwrap();
    assert!(map.solution.x[0][3].abs() < 1e-7);
    assert_eq!(map.solution.x[0][3], map.solution.x[1][3]);
    roles[3] = Fixed;
    cfg.normalization[1] = Parameter::fixed(0.);
    assert_eq!(map.roster.included, [0, 2]);
    assert_eq!(map.roster.excluded[0].0, 3);
    assert_eq!(map.level, 1);
    assert_eq!(map.fallback, 0);
    assert!(
        matches!(map.status,GridStatus::Compared{shift:Some(s),bounds_changed:false} if s<1e-6)
            && map.omission == 0.
    );
    let energy = cal.energy_scale;
    assert!(
        (map.reference_ev - (energy.energy_ev(100.5) * energy.energy_ev(102.5)).sqrt()).abs()
            < 1e-10
    );
    assert!(matches!(
        refine(&pixels, &cfg, &cal, &roles, &FitControl::new(0)),
        Err(Stop {
            reason: Reason::Limit,
            ..
        })
    ));
    let rates = pool(&pixels, &map.roster, &cfg)
        .unwrap()
        .1
        .incident_flux
        .unwrap();
    assert_eq!(&*rates, &[(100.5, 100.), (101.5, 100.), (102.5, 200.)]);
    assert_eq!(map.incident_flux, Some(rates));
    for (x, r) in map.solution.x.iter().zip([0.4_f64, 1.2]) {
        assert!((x[0] + 0.5 * r.ln()).abs() < 1e-8);
    }

    data.background = [Some([5.; 3].into()), Some([4.; 3].into())];
    cfg.background_scales = [Parameter::fixed(2.), Parameter::fixed(5.)];
    roles.extend([Fixed; 2]);
    cal.resolution =
        crate::Resolution::Gaussian(crate::GaussianParams::new(10., 0.5, 0., 0.).unwrap());
    let mut singular = data.clone();
    singular.background = [Some([1000.; 3].into()), Some([1000.; 3].into())];
    let fit = refine(
        &[Some(data.clone()), Some(singular)],
        &cfg,
        &cal,
        &roles,
        &control,
    )
    .unwrap();
    assert_eq!(fit.roster.included, [0]);
    assert_eq!(fit.roster.excluded[0].0, 1);
    assert_eq!(fit.incident_flux.as_ref().unwrap()[0].1, 100.);
    assert!((fit.solution.x[0][0] - 0.5 * 3_f64.ln()).abs() < 1e-8);
    cal.energy_scale.t0_us = 99.99;
    assert!(refine(&[Some(data.clone())], &cfg, &cal, &roles, &control).is_err());

    cfg.uniform_flux = true;
    cfg.normalization[1] = Parameter::fixed(0.2);
    let cal = Calibration::new(
        crate::EnergyScale::nominal(10.),
        crate::Resolution::Gaussian(crate::GaussianParams::new(10., 0., 0., 0.).unwrap()),
    );
    cfg.reference_energy_ev = Some(cal.energy_scale.energy_ev(100.));
    let model = CountsModel::new(&data, &cal, &cfg).unwrap();
    let result = model.spectra(&model.fit_start()).unwrap();
    let mean_log = 1. - 101. * 1.01_f64.ln();
    let target = (-0.2_f64).exp() * (1. + 0.4 * mean_log);
    assert!((result.transmission[0] - target).abs() < 1e-11);
}

mod reference;
pub(crate) use reference::check_reference;

pub(super) mod report;
