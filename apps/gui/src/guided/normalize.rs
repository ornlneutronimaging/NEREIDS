//! Step 3: Normalize — transmission computation and preview.

use crate::state::{
    AppState, EndfStatus, InputMode, ProvenanceEventKind, SpectrumAxis, SpectrumDataSource,
};
use crate::widgets::design::{self, NavAction};
use crate::widgets::image_view::show_preview;
use egui_plot::{Line, Plot, PlotPoints, VLine};
use ndarray::Axis;
use nereids_io::spectrum::SpectrumUnit;
use std::sync::Arc;

/// Draw the normalization controls within the guided scroll area.
pub(crate) fn normalize_step(ui: &mut egui::Ui, state: &mut AppState) {
    let subtitle = match state.input_mode {
        InputMode::TiffPair => "Normalize raw data and preview transmission",
        _ => "Preview transmission",
    };
    design::content_header(ui, "Normalize", subtitle);

    let has_data = state.normalized.is_some() && state.energies.is_some();

    normalization_controls_card(ui, state);

    if has_data {
        if let (Some(norm), Some(energies)) = (&state.normalized, &state.energies) {
            let shape = norm.transmission.shape();
            let bins = format!("{}", shape[0]);
            let pixels = format!("{}", shape[1] * shape[2]);
            let first = energies.first().copied().unwrap_or_default();
            let last = energies.last().copied().unwrap_or_default();
            let e_min = format!("{:.2}", first.min(last));
            let e_max = format!("{:.2}", first.max(last));
            design::stat_row(
                ui,
                &[
                    (&bins, "Energy Bins"),
                    (&pixels, "Pixels"),
                    (&e_min, "E_min (eV)"),
                    (&e_max, "E_max (eV)"),
                ],
            );
        }
    }

    let can_continue = has_data;
    match design::nav_buttons(
        ui,
        Some("\u{2190} Back"),
        "Continue \u{2192}",
        can_continue,
        "Normalize data to continue",
    ) {
        NavAction::Back => state.nav_prev(),
        NavAction::Continue => state.nav_next(),
        NavAction::None => {}
    }

    if has_data {
        ui.add_space(8.0);
        transmission_preview_card(ui, state);
    }
}

fn normalization_controls_card(ui: &mut egui::Ui, state: &mut AppState) {
    design::card_with_header(ui, "Normalization", None, |ui| match state.input_mode {
        InputMode::TransmissionTiff | InputMode::Hdf5Histogram | InputMode::Hdf5Event => {
            if state.input_mode == InputMode::TransmissionTiff
                && ui
                    .checkbox(
                        &mut state.unweighted,
                        "Fit unweighted (scale errors by residual variance)",
                    )
                    .changed()
            {
                state.normalized = None;
                state.preparation_error = None;
                state.clear_analyze_downstream();
            }
            if state.normalized.is_some() && state.energies.is_some() {
                let label = if state.open_beam_data.is_some() {
                    "Normalized (sample/OB). Counts-domain fitting available."
                } else {
                    "Transmission data ready (pre-normalized)."
                };
                ui.label(label);
            } else if state.sample_data.is_some() && state.spectrum_values().is_some() {
                prepare_transmission(state);
                ui.label(
                    state
                        .preparation_error
                        .as_ref()
                        .unwrap_or(&state.status_message),
                );
            } else {
                ui.label("Load data first (Step 1).");
            }
        }
        InputMode::TiffPair => {
            let previous_charges = (state.proton_charge_sample, state.proton_charge_ob);
            egui::Grid::new("norm_params")
                .num_columns(4)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    let label = ui.label("PC sample:");
                    ui.add(
                        egui::DragValue::new(&mut state.proton_charge_sample)
                            .range(0.001..=1e6)
                            .speed(0.01),
                    )
                    .labelled_by(label.id);
                    let label = ui.label("PC open beam:");
                    ui.add(
                        egui::DragValue::new(&mut state.proton_charge_ob)
                            .range(0.001..=1e6)
                            .speed(0.01),
                    )
                    .labelled_by(label.id);
                    ui.end_row();
                });
            if previous_charges != (state.proton_charge_sample, state.proton_charge_ob) {
                charges_changed(state);
            }
            ui.add_space(6.0);

            let can_normalize =
                state.sample_data.is_some() && state.open_beam_data.is_some() && !state.is_fitting;
            ui.add_enabled_ui(can_normalize, |ui| {
                if ui.button("Normalize").clicked() {
                    normalize_data(state);
                }
            });

            if state.normalized.is_some() {
                ui.label("Transmission computed.");
                if let Some(ref dead) = state.dead_pixels {
                    let n_dead = dead.iter().filter(|&&d| d).count();
                    ui.label(format!("Masked pixels (dead/hot): {}", n_dead));
                }
            } else if state.sample_data.is_some() && state.open_beam_data.is_some() {
                ui.label("Click Normalize to compute transmission.");
            } else {
                ui.label("Load sample and open beam data first (Step 1).");
            }
        }
    });
}

fn transmission_preview_card(ui: &mut egui::Ui, state: &mut AppState) {
    design::card_with_header(ui, "Transmission Preview", None, |ui| {
        let available_width = ui.available_width();
        let image_width = 220.0_f32.min(available_width * 0.35);

        ui.horizontal(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(image_width, ui.available_height()),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    preview_image_panel(ui, state);
                },
            );

            ui.separator();

            ui.vertical(|ui| {
                preview_spectrum_panel(ui, state);
            });
        });
    });
}

fn preview_image_panel(ui: &mut egui::Ui, state: &mut AppState) {
    let norm = match state.normalized {
        Some(ref n) => n,
        None => return,
    };

    let n_tof = norm.transmission.shape()[0];
    if n_tof == 0 {
        ui.label("(no data)");
        return;
    }

    if state.tof_slice_index >= n_tof {
        state.tof_slice_index = n_tof - 1;
    }

    let slice = norm
        .transmission
        .index_axis(Axis(0), state.tof_slice_index)
        .to_owned();
    show_preview(ui, &slice, "Transmission preview");

    ui.add(
        egui::Slider::new(&mut state.tof_slice_index, 0..=n_tof.saturating_sub(1)).text("TOF bin"),
    );
}

pub(crate) struct PreviewSpectrum {
    normalized: std::sync::Weak<nereids_io::reduce::NormalizedData>,
    sample: std::sync::Weak<ndarray::Array3<f64>>,
    open: std::sync::Weak<ndarray::Array3<f64>>,
    source: SpectrumDataSource,
    rois: Vec<crate::state::RoiSelection>,
    exposure: nereids_analysis::Exposure,
    mode: InputMode,
    unweighted: bool,
    estimated: bool,
    axis: nereids_analysis::Axis,
    energies: Option<Vec<f64>>,
    values: Result<Vec<f64>, String>,
}

fn preview_spectrum(state: &mut AppState) -> Result<&[f64], &str> {
    let norm = state.normalized.as_ref().ok_or("Load normalized data.")?;
    let sample = state
        .sample_data
        .as_ref()
        .map(Arc::downgrade)
        .unwrap_or_default();
    let open = state
        .open_beam_data
        .as_ref()
        .map(Arc::downgrade)
        .unwrap_or_default();
    let normalized = Arc::downgrade(norm);
    let source = state.normalize_spectrum_source;
    let rois = if source == SpectrumDataSource::RoiAverage {
        state.rois.as_slice()
    } else {
        &[]
    };
    let exposure = state.exposure();
    let fresh = state.preview_spectrum.as_ref().is_some_and(|c| {
        c.normalized.ptr_eq(&normalized)
            && c.sample.ptr_eq(&sample)
            && c.open.ptr_eq(&open)
            && c.source == source
            && c.rois == rois
            && c.exposure == exposure
            && c.mode == state.input_mode
            && c.unweighted == state.unweighted
            && c.estimated == state.uncertainty_is_estimated
            && c.axis == state.axis
            && (!state.axis.values.is_empty() || c.energies == state.energies)
    });
    if !fresh {
        let (_, h, w) = norm.transmission.dim();
        let data = if !rois.is_empty() {
            super::analyze::run::region_data(state, norm)
        } else {
            super::analyze::run::display_spectrum(
                state,
                norm,
                nereids_analysis::Selection::Region(vec![nereids_analysis::Rect {
                    y_start: 0,
                    y_end: h,
                    x_start: 0,
                    x_end: w,
                }]),
            )
        };
        state.preview_spectrum = Some(PreviewSpectrum {
            normalized,
            sample,
            open,
            source,
            rois: rois.to_vec(),
            exposure,
            mode: state.input_mode,
            unweighted: state.unweighted,
            estimated: state.uncertainty_is_estimated,
            axis: state.axis.clone(),
            energies: state
                .axis
                .values
                .is_empty()
                .then(|| state.energies.clone())
                .flatten(),
            values: data.map(|d| d.plot_values()),
        });
    }
    state
        .preview_spectrum
        .as_ref()
        .unwrap()
        .values
        .as_deref()
        .map_err(String::as_str)
}

fn preview_spectrum_panel(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        ui.label("Source:");
        ui.selectable_value(
            &mut state.normalize_spectrum_source,
            SpectrumDataSource::FullImage,
            "Full Image",
        );
        ui.selectable_value(
            &mut state.normalize_spectrum_source,
            SpectrumDataSource::RoiAverage,
            "ROI Average",
        );
    });

    ui.horizontal(|ui| {
        ui.label("Axis:");
        ui.selectable_value(
            &mut state.normalize_spectrum_axis,
            SpectrumAxis::EnergyEv,
            "Energy (eV)",
        );
        ui.selectable_value(
            &mut state.normalize_spectrum_axis,
            SpectrumAxis::TofMicroseconds,
            "TOF (\u{03bc}s)",
        );
        ui.separator();
        ui.checkbox(&mut state.show_resonance_dips, "Resonance dips");
    });

    let norm = match state.normalized {
        Some(ref n) => n,
        None => return,
    };

    let n_tof = norm.transmission.shape()[0];

    let Some((x_values, x_label)) = design::build_spectrum_x_axis(&design::SpectrumXAxisParams {
        axis: state.normalize_spectrum_axis,
        energies: state.energies.as_deref(),
        spectrum_values: state.spectrum_values().map(|v| v.as_slice()),
        spectrum_unit: state.axis.unit,
        spectrum_kind: state.axis.kind,
        flight_path_m: state.geometry.flight_path_m.unwrap_or_default(),
        delay_us: state.geometry.time_zero_us.unwrap_or(f64::NAN),
        n_tof,
    }) else {
        return;
    };

    let spectrum = match preview_spectrum(state) {
        Ok(s) => s,
        Err(e) => {
            ui.label(e);
            return;
        }
    };
    let n_plot = spectrum.len().min(x_values.len());
    if n_plot == 0 {
        return;
    }

    let points: PlotPoints = (0..n_plot)
        .filter_map(|i| nereids_analysis::plot_point(x_values[i], spectrum[i]))
        .collect();
    let line = Line::new("Transmission", points);

    let tof_marker_x = x_values
        .get(state.tof_slice_index.min(n_plot.saturating_sub(1)))
        .copied();

    Plot::new("normalize_spectrum_plot")
        .x_axis_label(x_label)
        .y_axis_label("Transmission")
        .legend(egui_plot::Legend::default())
        .show(ui, |plot_ui| {
            plot_ui.line(line);

            if let Some(x) = tof_marker_x {
                plot_ui.vline(
                    VLine::new("TOF position", x)
                        .color(egui::Color32::from_rgb(255, 165, 0))
                        .style(egui_plot::LineStyle::dashed_dense()),
                );
            }

            if state.show_resonance_dips && state.normalize_spectrum_axis == SpectrumAxis::EnergyEv
            {
                let mut all_rd: Vec<nereids_endf::resonance::ResonanceData> = state
                    .isotope_entries
                    .iter()
                    .filter(|e| e.enabled && e.resonance_data.is_some())
                    .filter_map(|e| e.resonance_data.clone())
                    .collect();
                for g in &state.isotope_groups {
                    if g.enabled && g.overall_status() == EndfStatus::Loaded {
                        for m in &g.members {
                            if let Some(rd) = &m.resonance_data {
                                all_rd.push(rd.clone());
                            }
                        }
                    }
                }
                design::draw_resonance_dips(plot_ui, &all_rd, &x_values);
            }
        });
}

/// Standard normalization: sample + open beam → transmission.
///
/// Public within the crate so the pipeline executor can call it for TiffPair
/// re-runs without going through the UI.
pub(crate) fn normalize_data(state: &mut AppState) {
    state.cancel_pending_tasks();
    state.pixel_fit_result = None;
    state.spatial_result = None;

    let sample = match state.sample_data {
        Some(ref d) => Arc::clone(d),
        None => return,
    };
    let open_beam = match state.open_beam_data {
        Some(ref d) => Arc::clone(d),
        None => return,
    };

    let params = nereids_io::reduce::NormalizationParams {
        proton_charge_sample: state.counts_charge_ratio(),
        proton_charge_ob: 1.,
    };

    match nereids_io::reduce::normalize(&sample, &open_beam, &params, None) {
        Ok(norm) => {
            let (mask_notice, mask_err) = match nereids_io::reduce::detect_bad_pixels(
                &sample,
                Some(open_beam.as_ref()),
                Some(nereids_io::reduce::HOT_PIXEL_K_MAD),
            ) {
                Ok(mask) => (state.set_detected_dead_pixels(Some(mask)), None),
                Err(e) => (state.set_detected_dead_pixels(None), Some(e)),
            };
            if let Some(notice) = mask_notice {
                state.log_provenance(ProvenanceEventKind::ConfigChanged, notice);
            }

            let n_tof = sample.shape()[0];
            match compute_energies(state, n_tof) {
                Ok(energies) => state.energies = Some(energies),
                Err(e) => {
                    state.normalized = None;
                    state.energies = None;
                    state.status_message = format!("Energy conversion: {}", e);
                    return;
                }
            }

            state.normalized = Some(Arc::new(norm));
            state.uncertainty_is_estimated = false;
            state.log_provenance(
                ProvenanceEventKind::Normalized,
                "Normalization complete (Method 2)",
            );
            state.status_message = match mask_err {
                None => "Normalization complete".into(),
                Some(e) => format!(
                    "Normalization complete — pixel-mask detection failed \
                     ({}), no pixel mask applied",
                    e
                ),
            };
        }
        Err(e) => {
            state.status_message = format!("Normalization error: {}", e);
        }
    }
}

pub(crate) fn prepare_transmission(state: &mut AppState) {
    if state.preparation_error.is_some() || (state.normalized.is_some() && state.energies.is_some())
    {
        return;
    }
    if let Err(message) = prepare(state) {
        state.status_message.clone_from(&message);
        state.preparation_error = Some(message);
    }
}

fn prepare(state: &mut AppState) -> Result<(), String> {
    if state.input_mode != InputMode::TransmissionTiff && state.open_beam_data.is_none() {
        return Err("An open beam is required to normalize and fit counts.".into());
    }
    let sample = state
        .sample_data
        .as_deref()
        .ok_or("Load sample data first.")?;
    let energies = compute_energies(state, sample.dim().0)?;
    if state.input_mode != InputMode::TransmissionTiff {
        return normalize_hdf5_with_ob(state, energies);
    }

    let uncertainty = nereids_analysis::Uncertainty::from_input(None, state.unweighted)
        .map_err(|e| e.to_string())?;
    state.normalized = Some(Arc::new(
        uncertainty.prepare(sample).map_err(|e| e.to_string())?,
    ));
    state.energies = Some(energies);
    if let Some(message) = state.set_detected_dead_pixels(None) {
        state.log_provenance(ProvenanceEventKind::ConfigChanged, message);
    }
    state.uncertainty_is_estimated = true;
    state.log_provenance(
        ProvenanceEventKind::Normalized,
        "Transmission prepared for an unweighted fit.",
    );
    state.status_message =
        "Unweighted transmission ready. Reported errors use the residual variance.".into();
    Ok(())
}

/// Normalize sample counts by open-beam counts with Poisson uncertainty.
fn normalize_hdf5_with_ob(state: &mut AppState, energies: Vec<f64>) -> Result<(), String> {
    state.cancel_pending_tasks();
    state.pixel_fit_result = None;
    state.spatial_result = None;

    let sample_arc = state
        .sample_data
        .as_ref()
        .ok_or("Load sample data first.")?
        .clone();
    let ob_arc = state
        .open_beam_data
        .as_ref()
        .ok_or("Load open beam data first.")?
        .clone();

    if sample_arc.shape() != ob_arc.shape() {
        let message = format!(
            "Sample dimensions {} differ from open-beam dimensions {}.",
            crate::fit_display::dimensions(sample_arc.shape()),
            crate::fit_display::dimensions(ob_arc.shape())
        );
        state.open_beam_data = None;
        state.open_beam_tof_axis = None;
        state.hdf5_ob_path = None;
        return Err(message);
    }

    let params = nereids_io::reduce::NormalizationParams {
        proton_charge_sample: state.counts_charge_ratio(),
        proton_charge_ob: 1.,
    };
    let normalized = nereids_io::reduce::normalize(&sample_arc, &ob_arc, &params, None)
        .map_err(|e| format!("Normalization failed: {e}"))?;
    let (mask_notice, mask_err) = match nereids_io::reduce::detect_bad_pixels(
        &sample_arc,
        Some(ob_arc.as_ref()),
        Some(nereids_io::reduce::HOT_PIXEL_K_MAD),
    ) {
        Ok(detected) => (state.set_detected_dead_pixels(Some(detected)), None),
        Err(e) => (state.set_detected_dead_pixels(None), Some(e)),
    };
    if let Some(notice) = mask_notice {
        state.log_provenance(ProvenanceEventKind::ConfigChanged, notice);
    }

    state.energies = Some(energies);
    state.normalized = Some(Arc::new(normalized));
    state.uncertainty_is_estimated = false;
    state.log_provenance(
        ProvenanceEventKind::Normalized,
        "HDF5 normalized with open beam (T = sample/OB)",
    );
    state.status_message = match mask_err {
        None => "Normalized with open beam — counts-domain fitting available".into(),
        Some(e) => format!(
            "Normalized with open beam — pixel-mask detection failed ({}), \
             detected mask not applied",
            e
        ),
    };
    Ok(())
}

pub(crate) fn charges_changed(state: &mut AppState) {
    state.preparation_error = None;
    if state.input_mode != InputMode::TransmissionTiff {
        state.normalized = None;
        state.clear_analyze_downstream();
        state.mark_dirty(crate::state::GuidedStep::Normalize);
    }
}

pub(crate) fn beamline_changed(state: &mut AppState) {
    state.fm_spectrum = None;
    state.fm_per_isotope_spectra.clear();
    state.detect_results.clear();
    state.clear_analyze_downstream();
    state.mark_dirty(crate::state::GuidedStep::Normalize);
    state.preparation_error = None;
    if let Some(norm) = &state.normalized {
        match compute_energies(state, norm.transmission.dim().0) {
            Ok(energies) => state.energies = Some(energies),
            Err(message) => {
                state.energies = None;
                state.status_message = message;
            }
        }
    } else {
        state.energies = None;
    }
}

/// Compute energy bin centers using the loaded spectrum and its units.
pub(crate) fn compute_energies(state: &AppState, n_tof: usize) -> Result<Vec<f64>, String> {
    state.spectrum_values().ok_or_else(|| {
        "No spectrum file loaded — a spectrum file is required to define \
         the energy axis. Load a spectrum file in the Load step before \
         proceeding to normalization."
            .to_string()
    })?;

    if state.axis.unit == SpectrumUnit::TofMicroseconds {
        state
            .require_flight_path()
            .map_err(|_| crate::state::MEASURED_TIME_PATH_REQUIRED)?;
    }
    let scale = nereids_analysis::energy_scale(
        state.geometry,
        state.axis.unit == SpectrumUnit::TofMicroseconds,
    )
    .map_err(|e| e.to_string())?;
    let energies = state.axis.energies(scale).map_err(|e| e.to_string())?;

    if energies.len() != n_tof {
        return Err(format!(
            "Energy grid has {} points but data has {} frames — check spectrum unit/kind settings",
            energies.len(),
            n_tof
        ));
    }

    Ok(energies)
}
