use super::{AppState, Arc, Ordering, display_as_counts, mpsc};
use crate::state::FitFeedback;
use ndarray::Array2;
use nereids_analysis::{Dataset, FitPath, FitSettings, Isotopes, Measurement, Selection as Target};
use nereids_io::reduce::NormalizedData;
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
use nereids_physics::calibration::Calibration;

#[derive(Clone, Copy)]
pub(crate) enum Selection {
    Pixel,
    Region,
    Map,
}

struct Panel {
    dataset: Dataset,
    settings: FitSettings,
    isotopes: Isotopes,
    calibration: Option<Calibration>,
}

fn dataset(state: &AppState, norm: Option<&NormalizedData>) -> Result<Dataset, String> {
    let measurement = if state.input_mode != crate::state::InputMode::TransmissionTiff
        && let (Some(sample), Some(open_beam)) = (&state.sample_data, &state.open_beam_data)
    {
        Measurement::Counts {
            sample: sample.clone(),
            open_beam: open_beam.clone(),
            exposure: state.exposure().map_err(|e| e.to_string())?,
        }
    } else {
        let norm =
            norm.ok_or_else(|| nereids_analysis::AnalysisError::missing_spectrum().to_string())?;
        let uncertainty = nereids_analysis::transmission_uncertainty(
            (!state.uncertainty_is_estimated).then(|| Arc::new(norm.uncertainty.clone())),
            state.unweighted,
        )
        .map_err(|e| e.to_string())?;
        Measurement::Transmission {
            values: state
                .sample_data
                .clone()
                .filter(|v| {
                    state.input_mode == crate::state::InputMode::TransmissionTiff
                        && v.dim() == norm.transmission.dim()
                })
                .unwrap_or_else(|| Arc::new(norm.transmission.clone())),
            uncertainty,
        }
    };
    let axis = measured_axis(state)?;
    Ok(Dataset {
        axis,
        geometry: state.geometry,
        incident_flux: None,
        measurement,
        detected_count: state
            .detected_dead_pixels
            .as_ref()
            .map_or(0, |m| m.iter().filter(|&&v| v).count()),
        pixel_mask: state.dead_pixels.clone(),
    })
}

pub(crate) fn map_pixel(
    state: &AppState,
    y: usize,
    x: usize,
) -> Option<Arc<nereids_analysis::FitReport>> {
    let map = state.spatial_result.as_ref()?.report.as_ref()?;
    let identity = Arc::downgrade(map);
    if let Some((cached, p, report)) = &*state.map_pixel_cache.borrow()
        && *p == (y, x)
        && cached.ptr_eq(&identity)
    {
        return Some(report.clone());
    }
    let data = dataset(state, state.normalized.as_deref()).ok()?;
    let isotopes = crate::panel_settings::isotopes(state, &map.provenance.settings).ok()?;
    let report = Arc::new(nereids_analysis::predict_pixel(&data, &isotopes, map, y, x).ok()?);
    *state.map_pixel_cache.borrow_mut() = Some((identity, (y, x), report.clone()));
    Some(report)
}

fn measured_axis(state: &AppState) -> Result<nereids_analysis::Axis, String> {
    Ok(if state.spectrum_values().is_some() {
        state.axis.clone()
    } else {
        nereids_analysis::Axis {
            values: state
                .energies
                .clone()
                .ok_or_else(|| nereids_analysis::AnalysisError::missing_axis().to_string())?,
            unit: SpectrumUnit::EnergyEv,
            kind: SpectrumValueKind::BinCenters,
        }
    })
}

impl Panel {
    fn new(state: &AppState) -> Result<Self, String> {
        if let Some(reason) = state.fit_path_requirement() {
            return Err(reason.into());
        }
        let path = if display_as_counts(state) {
            FitPath::Counts
        } else {
            FitPath::Transmission
        };
        let settings = crate::panel_settings::settings(state, path)?;
        let isotopes = crate::panel_settings::isotopes(state, &settings)?;
        let dataset = dataset(state, state.normalized.as_deref())?;
        Ok(Self {
            dataset,
            settings,
            isotopes,
            calibration: state.calibration.clone(),
        })
    }
}

pub(crate) fn calibrate_pixel(
    state: &AppState,
) -> Result<(Calibration, nereids_analysis::CalibrationReport), String> {
    if let Some(reason) = nereids_analysis::FlightPathReason::Calibration.missing(state.geometry) {
        return Err(format!(
            "{reason} Check Delay (μs) and Flight Path in Configure."
        ));
    }
    let (y, x) = state
        .selected_pixel
        .ok_or_else(|| nereids_analysis::AnalysisError::missing_reference_pixel().to_string())?;
    let p = Panel::new(state)?;
    let r = nereids_analysis::calibrate(
        &p.dataset,
        &Target::Pixel(y, x),
        &p.isotopes,
        &p.settings,
        p.calibration.as_ref(),
        &|_, _, _| false,
    )
    .map_err(|e| e.to_string())?;
    Ok((
        nereids_analysis::calibration::load(r.calibration.clone()).map_err(|e| e.to_string())?,
        r,
    ))
}

fn selected_region(state: &AppState) -> Target {
    Target::Region(
        state
            .rois
            .iter()
            .map(|r| nereids_analysis::Rect {
                y_start: r.y_start,
                y_end: r.y_end,
                x_start: r.x_start,
                x_end: r.x_end,
            })
            .collect(),
    )
}

pub(crate) fn region_data(
    state: &AppState,
    norm: &NormalizedData,
) -> Result<nereids_analysis::SpectrumData, String> {
    display_spectrum(state, norm, selected_region(state))
}

pub(crate) fn display_spectrum(
    state: &AppState,
    norm: &NormalizedData,
    selection: Target,
) -> Result<nereids_analysis::SpectrumData, String> {
    if state.input_mode == crate::state::InputMode::TransmissionTiff
        || state.sample_data.is_none()
        || state.open_beam_data.is_none()
    {
        if state.uncertainty_is_estimated {
            nereids_analysis::transmission_uncertainty(None, state.unweighted)
                .map_err(|e| e.to_string())?;
        }
        return nereids_analysis::normalized_spectrum(
            &measured_axis(state)?,
            state.dead_pixels.as_ref(),
            &selection,
            norm,
            state.uncertainty_is_estimated,
        )
        .map_err(|e| e.to_string());
    }
    let data = dataset(state, Some(norm))?;
    nereids_analysis::spectrum(&data, &selection).map_err(|e| e.to_string())
}

pub(crate) fn run(state: &mut AppState, selection: Selection) {
    state.discard_spatial_map();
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
    let target = match selection {
        Selection::Map => {
            let (_, h, w) = panel.dataset.shape();
            let mask = nereids_analysis::region_mask(
                (h, w),
                &selected_region(state),
                state.dead_pixels.as_ref(),
            )
            .map_err(|e| e.to_string())?;
            launch(state, panel, mask);
            return Ok(());
        }
        Selection::Pixel => {
            state.selected_roi = None;
            let (y, x) = state.selected_pixel.ok_or("Select a pixel")?;
            Target::Pixel(y, x)
        }
        Selection::Region => {
            state.selected_roi.get_or_insert(0);
            selected_region(state)
        }
    };
    let f = nereids_analysis::fit(
        &panel.dataset,
        &target,
        &panel.isotopes,
        &panel.settings,
        panel.calibration.as_ref(),
        &|_, _, _| false,
    )
    .map_err(|e| e.to_string())?;
    state.counts_pixel = f.counts.clone();
    let summary = if let Some(c) = &f.counts {
        format!(
            "Half deviance {:.4}, {} degrees of freedom",
            c.half_deviance, c.degrees_of_freedom
        )
    } else {
        format!(
            "Reduced χ² = {:.4}{}",
            f.statistic
                .reduced(f.degrees_of_freedom)
                .unwrap_or(f64::NAN),
            if f.errors_scaled_by_residual_variance {
                " (errors scaled by residual variance)"
            } else {
                ""
            }
        )
    };
    let result = crate::fit_display::SpectrumDisplay::from_report(Arc::new(f));
    state.last_fit_feedback = Some(FitFeedback {
        success: true,
        summary: summary.clone(),
        densities: panel
            .settings
            .spectrum
            .groups
            .iter()
            .map(|g| g.name.clone())
            .zip(result.densities.iter().copied())
            .collect(),
        temperature_k: result.temperature_k,
        warnings: result.warnings.clone(),
    });
    state.status_message = summary;
    state.pixel_fit_result = Some(result);
    state.fit_result_gen = state.fit_result_gen.wrapping_add(1);
    Ok(())
}
fn launch(state: &mut AppState, panel: Panel, mask: Array2<bool>) {
    let live = mask.iter().filter(|&&m| m).count();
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
        let update = |done, _, _| {
            progress.store(done, Ordering::Relaxed);
            if let Some(ctx) = &ctx {
                ctx.request_repaint();
            }
            cancel.load(Ordering::Relaxed)
        };
        let result = nereids_analysis::map(
            &panel.dataset,
            &mask,
            &panel.isotopes,
            &panel.settings,
            panel.calibration.as_ref(),
            &update,
        )
        .map(|report| crate::fit_display::MapDisplay::from_report(Arc::new(report)));
        let _ = tx.send(result);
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
        let mut state = AppState {
            energies: Some(vec![1., 2.]),
            ..Default::default()
        };
        state.rois = [0..1, 0..2]
            .map(|x| crate::state::RoiSelection {
                x_start: x.start,
                x_end: x.end,
                y_start: 0,
                y_end: 1,
            })
            .to_vec();
        let nereids_analysis::SpectrumData {
            values: t,
            uncertainty: s,
            missing,
            ..
        } = region_data(&state, &norm).unwrap();
        let plotted = super::super::spectrum::region_transmission(&state, &norm).unwrap();
        assert_eq!(plotted[0], 0.5);
        assert!(plotted[1].is_nan());
        state.dead_pixels = Some(ndarray::arr2(&[[true, false]]));
        assert_eq!(
            super::super::spectrum::region_transmission(&state, &norm).unwrap()[0],
            1.
        );
        assert_eq!(missing, [false, true]);
        assert_eq!(t[0], 0.5);
        assert!((s[0] - 5_f64.sqrt() / 2.).abs() < 1e-14);
        state.sample_data = Some(Arc::new(ndarray::arr3(&[[[1., 9.]], [[1., 2.]]])));
        state.open_beam_data = Some(Arc::new(ndarray::arr3(&[[[2., 10.]], [[0., 0.]]])));
        state.proton_charge_sample = 2.;
        state.dead_pixels = None;
        let nereids_analysis::SpectrumData {
            values: t,
            uncertainty: s,
            missing,
            ..
        } = region_data(&state, &norm).unwrap();
        assert_eq!(missing, [false, true]);
        assert!((t[0] - 5. / 12.).abs() < 1e-14);
        assert!((s[0] - t[0] * (1_f64 / 10. + 1. / 12.).sqrt()).abs() < 1e-14);
    }
}
