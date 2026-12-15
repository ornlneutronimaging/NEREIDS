use super::score::Terms;
use super::solve::{Solution, Stop};
use super::*;
use crate::FitControl;
use crate::model::{CountsModel, Prepared};
use std::sync::Arc;

struct Refined {
    roster: Roster,
    solution: Solution,
    level: usize,
    shift: f64,
    fallback: usize,
    omission: f64,
    reference_ev: f64,
}

fn pool(
    pixels: &[Option<CountsData>],
    roster: &Roster,
    cfg: &CountsConfig,
) -> Result<(CountsData, CountsConfig), CountsError> {
    let mut union = pixels[roster.included[0]].as_ref().unwrap().clone();
    let n = union.open.len();
    let mut open = vec![0.; n];
    let mut excluded = vec![true; n];
    for &p in &roster.included {
        let d = pixels[p].as_ref().unwrap();
        for i in 0..n {
            if d.included(i) {
                open[i] += d.open[i] as f64;
                excluded[i] = false;
            }
        }
    }
    union.excluded = Some(excluded.into());
    for s in union.background.iter_mut().flatten() {
        *s = vec![0.; n].into();
    }
    let mut c = cfg.with_rates(&union)?;
    if !cfg.uniform_flux && cfg.incident_flux.is_none() {
        c.incident_flux = Some(crate::profile::rates(&union.bin_edges_us, &open, |i| {
            union.included(i)
        }));
    }
    Ok((union, c))
}

impl Layout {
    fn shift(&self, a: &Solution, b: &Solution) -> Result<f64, CountsError> {
        if a.step.active != b.step.active
            || a.step
                .local
                .iter()
                .zip(&b.step.local)
                .any(|(u, v)| u.active != v.active)
        {
            return Ok(f64::INFINITY);
        }
        let mut largest = 0_f64;
        let mut check = |i: usize, j: usize, v: Option<f64>| -> Result<(), CountsError> {
            if let Some(var) = v {
                let z = (a.x[i][j] - b.x[i][j]).abs() / var.sqrt();
                if !z.is_finite() {
                    return Err(CountsError::NumericalRange);
                }
                largest = largest.max(z);
            }
            Ok(())
        };
        for (k, &j) in self.shared.iter().enumerate() {
            check(0, j, b.step.shared_variance(k))?;
        }
        for i in 0..a.x.len() {
            for (k, &j) in self.local.iter().enumerate() {
                check(i, j, b.step.local_variance(i, k))?;
            }
        }
        Ok(largest)
    }
}

fn check_support(
    data: &CountsData,
    rows: &Matrix,
    densities: &[Parameter],
) -> Result<(), CountsError> {
    for (j, p) in densities.iter().enumerate() {
        if !p.free() {
            continue;
        }
        let any = |arm: &[u64]| {
            rows.iter()
                .enumerate()
                .any(|(i, r)| data.included(i) && r[j] != 0. && arm[i] > 0)
        };
        if (!p.lower.is_finite() && !any(&data.open))
            || (!p.upper.is_finite() && !any(&data.sample))
        {
            return Err(CountsError::Unidentifiable(
                "unbounded density without counts in its sensitive bins",
            ));
        }
    }
    Ok(())
}

fn advance(level: usize, shift: f64) -> Result<bool, CountsError> {
    if shift <= 0.1 {
        return Ok(false);
    }
    if level == 3 {
        return Err(CountsError::GridNotConverged {
            max_grid_shift: shift,
        });
    }
    Ok(true)
}

fn refine(
    pixels: &[Option<CountsData>],
    cfg: &CountsConfig,
    cal: &Calibration,
    roles: &[Role],
    control: &FitControl<'_>,
) -> Result<Refined, Stop> {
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
    let support = [groups, groups + 1].map(|i| roles[i] == Role::Pixel);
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
        let mut models = Vec::new();
        let mut retained = Vec::new();
        for &i in &roster.included {
            let d = pixels[i].as_ref().unwrap();
            let candidate =
                CountsModel::with_support(d, &config, grid.clone(), support).and_then(|model| {
                    if previous.is_none() {
                        let start = model.fit_start();
                        let (_, rows) = model.evaluate(&start, true)?;
                        check_support(d, &rows, &params[..groups])?;
                        let t = Terms::counts(&model, &start)?;
                        inverse(&t.info, &layout.local).map_err(|_| {
                            CountsError::UnidentifiableParameters(format!(
                                "Pixel {i} has singular information at the starting values"
                            ))
                        })?;
                    }
                    Ok(model)
                });
            match candidate {
                Ok(m) => {
                    models.push(m);
                    retained.push(i);
                }
                Err(e @ CountsError::Unidentifiable(_)) if previous.is_none() => {
                    roster.excluded.push((i, e))
                }
                Err(e) => return Err(e.into()),
            }
        }
        if retained.is_empty() {
            return Err(CountsError::NoCounts.into());
        }
        if retained != roster.included {
            let remaining: usize = retained
                .iter()
                .map(|&i| pixels[i].as_ref().unwrap().informative_bins() - layout.local.len())
                .sum();
            if remaining < layout.shared.len() {
                return Err(CountsError::Unidentifiable(
                    "shared map parameters after pixel exclusions",
                )
                .into());
            }
            roster.included = retained;
            continue;
        }
        let start = previous.as_ref().map_or_else(
            || models.iter().map(CountsModel::fit_start).collect(),
            |f| f.x.clone(),
        );
        let budget = FitControl {
            max_iterations: control.max_iterations - total,
            threads: Some(1),
            progress: &|i, d, s| (control.progress)(total + i, d, s),
        };
        let mut fit = layout.solve(start, &budget, |i, x| Terms::counts(&models[i], x))?;
        total += fit.iterations;
        fit.iterations = total;
        if let Some(coarse) = previous {
            let shift = layout.shift(&coarse, &fit)?;
            if !advance(level, shift)? {
                return Ok(Refined {
                    roster,
                    solution: fit,
                    level,
                    shift,
                    fallback: grid.fallback,
                    omission: models[0].max_pre_origin_fraction(),
                    reference_ev,
                });
            }
        }
        previous = Some(fit);
        level += 1;
    }
}

pub(crate) fn check_grid(mut data: CountsData, mut cfg: CountsConfig, mut cal: Calibration) {
    use Role::*;
    let control = FitControl::new(80);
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
    assert!(map.shift < 1e-6 && map.omission == 0.);
    let energy = cal.energy_scale;
    assert!(
        (map.reference_ev - (energy.energy_ev(100.5) * energy.energy_ev(102.5)).sqrt()).abs()
            < 1e-10
    );
    assert!(matches!(
        refine(&pixels, &cfg, &cal, &roles, &FitControl::new(0)),
        Err(Stop::Limit)
    ));
    let rates = pool(&pixels, &map.roster, &cfg)
        .unwrap()
        .1
        .incident_flux
        .unwrap();
    assert_eq!(&*rates, &[(100.5, 100.), (101.5, 100.), (102.5, 200.)]);
    for (x, r) in map.solution.x.iter().zip([0.4_f64, 1.2]) {
        assert!((x[0] + 0.5 * r.ln()).abs() < 1e-8);
    }

    let mut separated = data.clone();
    separated.sample[2] = 0;
    let rows = vec![vec![0.], vec![1.], vec![-1.]];
    assert!(check_support(&separated, &rows, &[cfg.groups[0].density]).is_err());
    data.background = [Some([5.; 3].into()), Some([4.; 3].into())];
    cfg.background_scales = [Parameter::fixed(2.), Parameter::fixed(5.)];
    roles.extend([Fixed; 2]);
    cal.resolution =
        crate::Resolution::Gaussian(crate::GaussianParams::new(10., 0.5, 0., 0.).unwrap());
    let fit = refine(&[Some(data.clone())], &cfg, &cal, &roles, &control).unwrap();
    assert!((fit.solution.x[0][0] - 0.5 * 3_f64.ln()).abs() < 1e-8);
    assert!(advance(1, 0.101).unwrap());
    assert!(matches!(
        advance(3, 0.101),
        Err(CountsError::GridNotConverged { .. })
    ));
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

pub(super) mod report;
