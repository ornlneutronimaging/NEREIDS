use super::{AppState, Arc, Ordering, Settings, display_as_counts, mpsc};
use crate::state::FitFeedback;
use ndarray::Array2;
use nereids_io::reduce::NormalizedData;

#[derive(Clone, Copy)]
pub(crate) enum Selection {
    Pixel,
    Region,
    Map,
}

enum Panel {
    Transmission(Settings, Arc<NormalizedData>),
    Counts(crate::counts::Acquisition),
}

impl Panel {
    fn new(state: &AppState) -> Result<Self, String> {
        if display_as_counts(state) {
            return crate::counts::Acquisition::new(state).map(Self::Counts);
        }
        let norm = state.normalized.as_ref().ok_or("Load normalized data")?;
        let energies = state.energies.as_deref().ok_or("Load an energy axis")?;
        if norm.transmission.dim() != norm.uncertainty.dim()
            || norm.transmission.dim().0 != energies.len()
        {
            return Err("Transmission, uncertainty and energy axis dimensions differ".into());
        }
        let resolution =
            if state.calibration.is_some() || state.transmission_settings.instrument.is_some() {
                None
            } else {
                crate::widgets::design::build_resolution_function(
                    state.resolution_enabled,
                    &state.resolution_mode,
                    state.beamline.flight_path_m,
                )?
            };
        let edges = crate::transmission::measured_edges(state, energies.len())?;
        Ok(Self::Transmission(
            Settings::new(state, energies, edges, resolution)?,
            Arc::clone(norm),
        ))
    }

    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Transmission(_, norm) => {
                let (_, h, w) = norm.transmission.dim();
                (h, w)
            }
            Self::Counts(acq) => acq.shape(),
        }
    }
}

pub(super) fn calibrate_pixel(
    state: &AppState,
) -> Result<nereids_physics::calibration::Calibration, String> {
    let (y, x) = state.selected_pixel.ok_or("Select a reference pixel")?;
    let panel = Panel::new(state)?;
    let (h, w) = panel.shape();
    if y >= h || x >= w {
        return Err("Reference pixel outside detector".into());
    }
    match panel {
        Panel::Counts(a) => a.calibrate(y, x),
        Panel::Transmission(settings, norm) => {
            let t = norm.transmission.slice(ndarray::s![.., y, x]).to_vec();
            let sigma = norm.uncertainty.slice(ndarray::s![.., y, x]).to_vec();
            settings.calibrate(&t, &sigma, state)
        }
    }
}

pub(crate) fn run(state: &mut AppState, selection: Selection) {
    crate::panel_settings::initialize(state);
    if let Err(e) = execute(state, selection) {
        state.status_message = e.clone();
        state.last_fit_feedback = Some(FitFeedback {
            success: false,
            summary: e,
            densities: vec![],
            temperature_k: None,
            warnings: vec![],
        });
    }
}

fn execute(state: &mut AppState, selection: Selection) -> Result<(), String> {
    let panel = Panel::new(state)?;
    let (h, w) = panel.shape();
    if state
        .dead_pixels
        .as_ref()
        .is_some_and(|m| m.dim() != (h, w))
    {
        return Err("Dead-pixel mask dimensions differ from the detector".into());
    }
    let valid = |y, x| state.dead_pixels.as_ref().is_none_or(|m| !m[[y, x]]);
    let pixels = match selection {
        Selection::Pixel => {
            let (y, x) = state.selected_pixel.ok_or("Select a pixel")?;
            if y >= h || x >= w || !valid(y, x) {
                return Err("Select a usable detector pixel".into());
            }
            vec![(y, x)]
        }
        Selection::Region => {
            if state.rois.is_empty() {
                return Err("Select a region".into());
            }
            let pixels: Vec<_> = region_mask(state, h, w)
                .indexed_iter()
                .filter_map(|(p, &masked)| (!masked).then_some(p))
                .collect();
            if pixels.is_empty() {
                return Err("No usable pixels in the selected region".into());
            }
            pixels
        }
        Selection::Map => {
            let excluded = region_mask(state, h, w);
            launch(state, panel, excluded);
            return Ok(());
        }
    };
    match selection {
        Selection::Region => {
            state.selected_roi.get_or_insert(0);
        }
        Selection::Pixel => state.selected_roi = None,
        Selection::Map => unreachable!(),
    }
    match panel {
        Panel::Counts(a) => a.single(state, &pixels),
        Panel::Transmission(mut settings, norm) => {
            let (y, sigma, missing) = region(&norm, &pixels);
            settings.exclude(&missing)?;
            let result = settings.single(&y, &sigma)?;
            let suffix = if state.uncertainty_is_estimated {
                " (approx.)"
            } else {
                ""
            };
            let summary = format!(
                "{} pixels, reduced χ² = {:.4}{suffix}",
                pixels.len(),
                result.reduced_chi_squared
            );
            state.last_fit_feedback = Some(FitFeedback {
                success: result.converged,
                summary: summary.clone(),
                densities: settings
                    .names()
                    .iter()
                    .cloned()
                    .zip(result.densities.iter().copied())
                    .collect(),
                temperature_k: result.temperature_k,
                warnings: result.warnings.clone(),
            });
            state.status_message = summary;
            state.counts_pixel = None;
            state.counts_observed = None;
            state.pixel_fit_result = Some(result);
            state.fit_result_gen = state.fit_result_gen.wrapping_add(1);
        }
    }
    Ok(())
}

pub(super) fn region_mask(state: &AppState, height: usize, width: usize) -> Array2<bool> {
    Array2::from_shape_fn((height, width), |(y, x)| {
        state
            .dead_pixels
            .as_ref()
            .is_some_and(|m| m.get((y, x)) == Some(&true))
            || !state.rois.is_empty() && !state.rois.iter().any(|r| r.contains(y, x))
    })
}

pub(super) fn region(
    norm: &NormalizedData,
    pixels: &[(usize, usize)],
) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let bins = norm.transmission.dim().0;
    let mut t = vec![0.; bins];
    let mut sigma = vec![0.; bins];
    let mut excluded = vec![false; bins];
    for k in 0..bins {
        let sample = |&(y, x): &(usize, usize)| {
            let v = norm.transmission[[k, y, x]];
            let s = norm.uncertainty[[k, y, x]];
            (v.is_finite() && s.is_finite() && s > 0.).then_some((v, s))
        };
        let Some(scale) = pixels
            .iter()
            .filter_map(sample)
            .map(|(_, s)| s)
            .min_by(f64::total_cmp)
        else {
            excluded[k] = true;
            continue;
        };
        let mut sum = 0.;
        let mut weight = 0.;
        for (v, s) in pixels.iter().filter_map(sample) {
            let w = (scale / s).powi(2);
            sum += v * w;
            weight += w;
        }
        t[k] = sum / weight;
        sigma[k] = scale / weight.sqrt();
    }
    (t, sigma, excluded)
}

fn launch(state: &mut AppState, panel: Panel, mask: Array2<bool>) {
    state.cancel_spatial_map();
    let live = mask.iter().filter(|&&m| !m).count();
    let (fitting, progress) = crate::state::FittingProgress::new(live);
    let cancel = Arc::clone(&fitting.cancel);
    let (tx, rx) = mpsc::channel();
    state.pending_spatial = Some(rx);
    state.is_fitting = true;
    state.fitting_rois = state.rois.clone();
    state.fitting_progress = Some(fitting);
    state.last_fit_feedback = None;
    state.status_message = "Running spatial mapping…".into();
    let ctx = state.egui_ctx.clone();
    std::thread::spawn(move || {
        let update = |done, _| {
            progress.store(done, Ordering::Relaxed);
            if let Some(ctx) = &ctx {
                ctx.request_repaint();
            }
            cancel.load(Ordering::Relaxed)
        };
        let result = match panel {
            Panel::Transmission(s, norm) => s
                .map(
                    norm.transmission.view(),
                    norm.uncertainty.view(),
                    Some(&mask),
                    &update,
                )
                .map(|r| (r, None)),
            Panel::Counts(a) => a.map(Some(&mask), &update).map(|(r, f)| (r, Some(f))),
        };
        if !cancel.load(Ordering::Relaxed) {
            let _ = tx.send(result);
        }
        if let Some(ctx) = ctx {
            ctx.request_repaint();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{AppState, FittingProgress};
    use nereids_io::endf::EndfLibrary;

    #[test]
    fn map_tokens_and_library_defaults() {
        let (first, _) = FittingProgress::new(1);
        let (second, _) = FittingProgress::new(1);
        first.cancel.store(true, Ordering::Relaxed);
        assert!(!second.cancel.load(Ordering::Relaxed));
        let state = AppState::default();
        assert_eq!(
            [
                EndfLibrary::default(),
                state.endf_library,
                state.fm_endf_library,
                state.detect_endf_library
            ],
            [EndfLibrary::EndfB8_1; 4]
        );
    }

    #[test]
    fn region_excludes_empty_bins() {
        let norm = NormalizedData {
            transmission: ndarray::arr3(&[[[0., 1.]], [[1., 1.]]]),
            uncertainty: ndarray::arr3(&[[[1., 2.]], [[f64::INFINITY, 0.]]]),
        };
        let (t, s, missing) = region(&norm, &[(0, 0), (0, 1)]);
        let mut state = AppState::default();
        state.rois = [0..1, 0..2]
            .map(|x| crate::state::RoiSelection {
                x_start: x.start,
                x_end: x.end,
                y_start: 0,
                y_end: 1,
            })
            .to_vec();
        let plotted = super::super::spectrum::region_transmission(&state, &norm);
        assert_eq!(plotted[0], 0.2);
        assert!(plotted[1].is_nan());
        state.dead_pixels = Some(ndarray::arr2(&[[true, false]]));
        assert_eq!(
            super::super::spectrum::region_transmission(&state, &norm)[0],
            1.
        );
        assert_eq!(missing, [false, true]);
        assert_eq!(t[0], 0.2);
        assert!((s[0] - (4_f64 / 5.).sqrt()).abs() < 1e-14);
    }
}
