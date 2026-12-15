use super::score::Terms;
use super::solve::{Reason, Stop};
use super::*;
use crate::FitControl;
use crate::model::{CountsModel, Prepared};
use std::sync::Arc;

pub(super) fn pool(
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

fn supported(data: &CountsData, rows: &Matrix, densities: &[Parameter]) -> Result<(), CountsError> {
    for (j, p) in densities.iter().enumerate() {
        if !p.free() {
            continue;
        }
        let any = |arm: &[u64]| {
            rows.iter()
                .enumerate()
                .any(|(i, r)| data.included(i) && r[j] != 0. && arm[i] > 0)
        };
        if !any(&data.open) || !any(&data.sample) {
            return Err(CountsError::Unidentifiable(
                "density without counts in its sensitive bins",
            ));
        }
    }
    Ok(())
}

pub(super) fn poll(control: &FitControl<'_>, iterations: usize) -> Result<(), Stop> {
    if (control.progress)(iterations, f64::NAN, 0.) {
        return Err(Stop {
            reason: Reason::Cancelled,
            iterations,
            ..CountsError::NoCounts.into()
        });
    }
    Ok(())
}

pub(super) struct Screen<'a> {
    pub(super) pixels: &'a [Option<CountsData>],
    pub(super) cal: &'a Calibration,
    pub(super) layout: &'a Layout,
    pub(super) control: &'a FitControl<'a>,
}
impl Screen<'_> {
    pub(super) fn models<'a>(
        &'a self,
        roster: &mut Roster,
        config: &'a CountsConfig,
        level: usize,
        total: usize,
    ) -> Result<Option<Vec<CountsModel<'a>>>, Stop> {
        let groups = config.groups.len();
        let layout = self.layout;
        let support = [groups, groups + 1].map(|i| layout.local.contains(&i));
        let pixels = self.pixels;
        let params = &layout.parameters;
        let mut models = Vec::new();
        let mut retained = Vec::new();
        let mut grids = Vec::new();
        for &i in &roster.included {
            poll(self.control, total)?;
            let d = pixels[i].as_ref().unwrap();
            let grid = match grids.iter().find(|(mask, _)| mask == &d.excluded) {
                Some((_, prepared)) => Arc::clone(prepared),
                None => {
                    let prepared = Arc::new(Prepared::new(d, self.cal, config, level)?);
                    grids.push((d.excluded.clone(), prepared.clone()));
                    prepared
                }
            };
            let candidate = CountsModel::with_support(d, config, grid, support).and_then(|model| {
                if level == 0 {
                    let start = model.fit_start();
                    let (_, rows) = model.evaluate(&start, true)?;
                    supported(d, &rows, &params[..groups])?;
                    let t = Terms::counts(&model, &start)?;
                    inverse(&t.info, &layout.local).map_err(|cause| {
                        CountsError::UnidentifiableParameters(format!(
                            "Pixel {i} at the starting values, {cause}"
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
                Err(
                    e @ (CountsError::Unidentifiable(_) | CountsError::UnidentifiableParameters(_)),
                ) if level == 0 => roster.excluded.push((i, e)),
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
            return Ok(None);
        }

        Ok(Some(models))
    }
}

pub(crate) fn check_support(mut data: CountsData, mut cfg: CountsConfig, cal: Calibration) {
    let c = FitControl::new(80);
    let layout = Layout::new(&[cfg.groups[0].density], 1, &[Role::Pixel]).unwrap();
    data.background = [Some([1.; 3].into()), Some([1.; 3].into())];
    let mut bad = data.clone();
    bad.background = [Some([1000.; 3].into()), Some([1000.; 3].into())];
    let pixels = [Some(data.clone()), Some(bad)];
    let mut roster = Roster::new(&pixels, &cfg, &layout).unwrap();
    let screen = Screen {
        pixels: &pixels,
        cal: &cal,
        layout: &layout,
        control: &c,
    };
    let (_, before) = pool(&pixels, &roster, &cfg).unwrap();
    let cancel = FitControl {
        progress: &|_, _, _| true,
        ..c
    };
    assert!(matches!(
        Screen {
            control: &cancel,
            ..screen
        }
        .models(&mut roster, &before, 0, 0),
        Err(Stop {
            reason: Reason::Cancelled,
            ..
        })
    ));
    assert!(screen.models(&mut roster, &before, 0, 0).unwrap().is_none());
    assert_eq!(roster.included, [0]);
    let (pixel, why) = &roster.excluded[0];
    assert_eq!(*pixel, 1);
    assert!(matches!(why, CountsError::UnidentifiableParameters(s) if s.contains("columns [0]")));
    let (_, after) = pool(&pixels, &roster, &cfg).unwrap();
    assert_eq!(before.incident_flux.unwrap()[0].1, 200.);
    assert_eq!(after.incident_flux.as_ref().unwrap()[0].1, 100.);
    assert_eq!(
        screen
            .models(&mut roster, &after, 0, 0)
            .unwrap()
            .unwrap()
            .len(),
        1
    );
    let mut masked = data.clone();
    masked.excluded = Some([false, false, true].into());
    cfg.normalization[1] = Parameter {
        initial: 0.,
        lower: -50.,
        upper: 50.,
    };
    cfg.reference_energy_ev = Some(cal.energy_scale.energy_ev(100.));
    cfg.uniform_flux = true;
    let pixels = [Some(masked), Some(data)];
    let mut roster = Roster::new(&pixels, &cfg, &layout).unwrap();
    let m = CountsModel::new(pixels[0].as_ref().unwrap(), &cal, &cfg).unwrap();
    let mut roles = vec![Role::Fixed; m.parameters.len()];
    roles[0] = Role::Pixel;
    roles[3] = Role::Pixel;
    let both = Layout::new(&m.parameters, 1, &roles).unwrap();
    let models = Screen {
        pixels: &pixels,
        layout: &both,
        ..screen
    };
    let m = models.models(&mut roster, &cfg, 0, 0).unwrap().unwrap();
    let mut x = m[0].fit_start();
    x[3] = 20.;
    assert!(Terms::counts(&m[0], &x).is_ok());
    assert!(matches!(
        Terms::counts(&m[1], &x),
        Err(CountsError::InvalidBin { bin: 2, .. })
    ));
}
