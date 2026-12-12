mod image;
pub(super) mod results;
pub(super) mod run;
mod spectrum;
mod ticks;

use crate::fit_display::SpectrumDisplay;
use crate::state::{AppState, EndfStatus, FitInput, InputMode, RoiSelection, SpectrumAxis};
use crate::widgets::design;
use crate::widgets::image_view::{
    RoiEditorResult, apply_colormap, data_range, show_image_with_roi_editor,
};
use egui_plot::{Corner, Line, Plot, PlotPoints, PlotTransform, Points, VLine};
use image::image_panel;
use ndarray::Axis;
use results::{fit_info_button, fit_info_drawer, isotope_track_picker};
use spectrum::{isotope_track_label, spectrum_panel};
use ticks::{draw_aligned_tick_row, draw_dragged_resonance_ruler};

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc;

pub(crate) use run::{Selection, run};
pub(crate) use run::{calibrate_pixel, map_pixel};

struct TickRow<'a> {
    z: u32,
    a: u32,
    label: String,
    color: egui::Color32,
    data: &'a nereids_endf::resonance::ResonanceData,
}

enum ImageToolStripCenter {
    None,
    Tof { n_bins: usize },
}

#[derive(Clone)]
struct DraggedResonanceRuler {
    label: String,
    color: egui::Color32,
    axis_x: f64,
    energy_ev: f64,
}

struct TickCandidate {
    axis_x: f64,
    energy_ev: f64,
    x_pos: f32,
}

pub(crate) fn analyze_step(ui: &mut egui::Ui, state: &mut AppState) {
    ensure_selected_pixel(state);
    design::content_header(
        ui,
        "Analyze",
        "Click a pixel or Shift-drag on the image to select a region.",
    );
    design::card(ui, |ui| {
        ui.horizontal(|ui| {
            let previous = state.target;
            egui::ComboBox::from_label("Fit target")
                .selected_text(target_name(state.target))
                .show_ui(ui, |ui| {
                    for target in [Selection::Pixel, Selection::Region, Selection::Map] {
                        ui.selectable_value(&mut state.target, target, target_name(target));
                    }
                });
            if state.target != previous {
                state.selected_roi = if state.target == Selection::Region && !state.rois.is_empty()
                {
                    Some(0)
                } else {
                    None
                };
            }
            fit_input_picker(ui, state);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_enabled_ui(!state.is_fitting && state.pending_spatial.is_none(), |ui| {
                    let label = match state.target {
                        Selection::Pixel => "Fit pixel",
                        Selection::Region => "Fit region",
                        Selection::Map => "Fit map",
                    };
                    if design::btn_primary(ui, label).clicked() {
                        run_selected(state);
                    }
                });
            });
        });
        if !counts_available(state) {
            ui.label("Fit transmission directly. Counts need raw sample and open beam data.");
        } else if display_as_counts(state) {
            ui.label(
                "Fit the sample and open beam counts together, including their counting noise.",
            );
        } else {
            ui.label("Fit the normalized transmission using its uncertainties.");
        }
        if state.target == Selection::Region && state.rois.is_empty() {
            ui.label("Shift-drag to draw a region first.");
        }
        if state.target == Selection::Map && !state.rois.is_empty() {
            ui.label("Map only the drawn regions.");
        }
        fit_controls(ui, state);
    });
    if let Some(message) = state.fit_path_requirement() {
        ui.label(message);
    }
    if ui.available_width() < 1100. {
        ui.allocate_ui(egui::vec2(ui.available_width(), 170.), |ui| {
            image_panel(ui, state)
        });
        spectrum_view(ui, state, 235.);
    } else {
        ui.horizontal_top(|ui| {
            let width = ui.available_width().min(1500.) * 0.35;
            ui.allocate_ui_with_layout(
                egui::vec2(width, 400.),
                egui::Layout::top_down(egui::Align::Min),
                |ui| image_panel(ui, state),
            );
            spectrum_view(ui, state, 460.);
        });
    }
}

pub(super) fn spectrum_view(ui: &mut egui::Ui, state: &mut AppState, height: f32) {
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), height),
        egui::Layout::top_down(egui::Align::Min),
        |ui| spectrum_panel(ui, state),
    );
    fit_info_drawer(ui.ctx(), state);
    isotope_track_picker(ui.ctx(), state);
}

fn target_name(target: Selection) -> &'static str {
    match target {
        Selection::Pixel => "Pixel",
        Selection::Region => "Region",
        Selection::Map => "Map",
    }
}

pub(super) fn run_selected(state: &mut AppState) {
    if state.pending_spatial.is_some() {
        return;
    }
    if let Some(message) = super::blocked(state, crate::state::GuidedStep::Analyze) {
        state.status_message = message.into();
    } else if state.target == Selection::Region && state.rois.is_empty() {
        state.status_message = "Shift-drag on the image to draw a region.".into();
    } else {
        run(state, state.target);
    }
}

fn ensure_selected_pixel(state: &mut AppState) {
    if state.selected_pixel.is_some() {
        return;
    }

    let Some(ref norm) = state.normalized else {
        return;
    };

    let shape = norm.transmission.shape();
    if shape.len() < 3 || shape[1] == 0 || shape[2] == 0 {
        return;
    }

    state.selected_pixel = Some((shape[1] / 2, shape[2] / 2));
}

pub(crate) fn fit_input_picker(ui: &mut egui::Ui, state: &mut AppState) {
    crate::panel_settings::initialize(state);
    let has_counts = counts_available(state);
    let selected = if has_counts {
        state.fit_input
    } else {
        FitInput::NormalizedTransmission
    };
    let mut choice = selected;
    ui.horizontal(|ui| {
        let label = ui.label("Fit path");
        egui::ComboBox::from_id_salt("fit_input")
            .selected_text(match selected {
                FitInput::NormalizedTransmission => "Normalized transmission",
                FitInput::RawCounts => "Raw counts",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut choice,
                    FitInput::NormalizedTransmission,
                    "Normalized transmission",
                );
                ui.add_enabled_ui(has_counts, |ui| {
                    ui.selectable_value(&mut choice, FitInput::RawCounts, "Raw counts")
                        .on_hover_text("Fit paired sample and open-beam counts for each pixel.");
                });
            })
            .response
            .labelled_by(label.id);
    });
    if choice != state.fit_input {
        state.set_fit_input(choice);
    }
}

fn fit_controls(ui: &mut egui::Ui, state: &mut AppState) {
    use nereids_analysis::{Param, defaults};
    let counts = display_as_counts(state);
    crate::panel_settings::capture(state);
    let settings = if counts {
        &mut state.counts_settings
    } else {
        &mut state.transmission_settings
    };
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        for group in &mut settings.spectrum.groups {
            let mut value = group.density.start();
            let mut free = matches!(group.density, Param::Free { .. });
            let label = ui.label(format!("{} (atoms/barn)", group.name));
            let edited = ui
                .add(
                    egui::DragValue::new(&mut value)
                        .speed(0.0001)
                        .range(0.0..=f64::INFINITY)
                        .max_decimals(8),
                )
                .labelled_by(label.id)
                .changed();
            if ui.checkbox(&mut free, "Free").changed() || edited {
                group.density =
                    defaults::edit_parameter(group.density, value, free, defaults::density(value));
                for e in &mut state.isotope_entries {
                    if e.symbol == group.name {
                        e.initial_density = value;
                    }
                }
                for e in &mut state.isotope_groups {
                    if e.name == group.name {
                        e.initial_density = value;
                    }
                }
                changed = true;
            }
            ui.separator();
        }
    });
    ui.horizontal_wrapped(|ui| {
        let label = ui.label("Temperature (K)");
        changed |= ui
            .add(egui::DragValue::new(&mut state.temperature_k).range(0.0..=f64::INFINITY))
            .labelled_by(label.id)
            .changed();
        changed |= ui
            .checkbox(&mut state.fit_temperature, "Fit temperature")
            .changed();
        ui.separator();
        let mut enabled = state.fit_energy_range.is_some();
        if ui.checkbox(&mut enabled, "Limit fit window").changed() {
            state.fit_energy_range = if enabled {
                state.energies.as_deref().and_then(defaults::full_window)
            } else {
                None
            };
            changed = true;
        }
        if let Some((low, high)) = &mut state.fit_energy_range {
            for (value, label) in [(low, "Min (eV)"), (high, "Max (eV)")] {
                let id = ui.label(label).id;
                changed |= ui
                    .add(egui::DragValue::new(value).speed(0.1))
                    .labelled_by(id)
                    .changed();
            }
        } else {
            ui.label("All energies");
        }
    });
    if state.expert {
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .checkbox(&mut state.baseline_enabled, "Fit baseline")
                .changed();
            let mut automatic = state.normalization_reference_ev.is_none();
            if ui
                .checkbox(&mut automatic, "Use fit-window midpoint for normalization")
                .changed()
            {
                state.normalization_reference_ev = if automatic {
                    None
                } else {
                    Some(defaults::REFERENCE_ENERGY_EV)
                };
                changed = true;
            }
            if let Some(e) = state.normalization_reference_ev.as_mut() {
                changed |= ui
                    .add(egui::DragValue::new(e).range(1e-12..=1e9).suffix(" eV"))
                    .changed();
            }
            if counts {
                changed |= ui
                    .checkbox(&mut settings.shared_beam_shape, "Share beam shape")
                    .changed();
                ui.label("Beam knots");
                changed |= ui
                    .add(egui::DragValue::new(&mut settings.interior_knots))
                    .changed();
            }
            ui.label("Iteration limit");
            let limit = if counts {
                &mut state.counts_max_iterations
            } else {
                &mut settings.max_iterations
            };
            changed |= ui
                .add(egui::DragValue::new(limit).range(1..=usize::MAX))
                .changed();
        });
        if counts {
            crate::counts::controls(ui, state);
        } else {
            crate::transmission::controls(ui, state);
        }
    }
    if changed {
        state.clear_analyze_downstream();
    }
}

pub(super) fn reference(ui: &mut egui::Ui, state: &mut AppState) {
    ui.label("Load a reference as the sample and enter its known composition. After calibration, load the measurement.");
    if let Some(sample) = &state.sample_data {
        let (_, height, width) = sample.dim();
        let (y, x) = state.selected_pixel.get_or_insert((height / 2, width / 2));
        ui.horizontal(|ui| {
            ui.label("Row");
            ui.add(egui::DragValue::new(y).range(0..=height.saturating_sub(1)));
            ui.label("Column");
            ui.add(egui::DragValue::new(x).range(0..=width.saturating_sub(1)));
        });
    }
    fit_input_picker(ui, state);
    let settings = if display_as_counts(state) {
        &mut state.counts_settings.spectrum
    } else {
        &mut state.transmission_settings.spectrum
    };
    ui.checkbox(&mut settings.calibrate_time_zero, "Calibrate time origin");
    ui.checkbox(&mut settings.calibrate_flight_path, "Calibrate flight path");
    if let Some(reason) = nereids_analysis::FlightPathReason::Calibration.missing(state.geometry) {
        ui.label(reason);
    }
    if ui.button("Calibrate reference pixel").clicked() {
        if state.input_mode == InputMode::TransmissionTiff {
            super::normalize::prepare_transmission(state);
        }
        match calibrate_pixel(state) {
            Ok((c, quality)) => {
                state.geometry.time_zero_us = Some(c.energy_scale.t0_us);
                state.geometry.flight_path_m = Some(c.energy_scale.flight_path_m);
                state.calibration = Some(c);
                super::normalize::beamline_changed(state);
                let (label, value) = match quality.statistic {
                    nereids_analysis::Statistic::ChiSquare(v) => ("chi-square", v),
                    nereids_analysis::Statistic::Deviance(v) => ("deviance", v),
                };
                state.status_message = format!(
                    "Reference calibration applied with {label} {value:.1} for {} degrees of freedom.",
                    quality.degrees_of_freedom
                );
                state.calibration_report = Some(quality);
            }
            Err(e) => state.status_message = e,
        }
    }
    if let Some(c) = &state.calibration {
        results::calibration_summary(ui, c);
        if ui.button("Clear reference calibration").clicked() {
            state.calibration = None;
            state.calibration_report = None;
            super::normalize::beamline_changed(state);
        }
    }
}

fn display_as_counts(state: &AppState) -> bool {
    state.fit_input == FitInput::RawCounts && counts_available(state)
}

fn counts_available(state: &AppState) -> bool {
    state.sample_data.is_some()
        && state.open_beam_data.is_some()
        && !matches!(state.input_mode, InputMode::TransmissionTiff)
}

pub(crate) fn selected_pixel_fit_result_for_overlay(
    state: &AppState,
    y: usize,
    x: usize,
) -> Option<SpectrumDisplay> {
    if !state.inspecting_map()
        && let Some(result) = state.pixel_fit_result.clone()
    {
        return Some(result);
    }

    let result = state.spatial_result.as_ref()?;
    if result.report.is_some() {
        return run::map_pixel(state, y, x).map(SpectrumDisplay::from_report);
    }
    let shape = result.converged_map.shape();
    if y >= shape[0] || x >= shape[1] || !result.converged_map[[y, x]] {
        return None;
    }

    let densities: Vec<f64> = result.density_maps.iter().map(|map| map[[y, x]]).collect();
    if densities.is_empty() || densities.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let uncertainties = if result.uncertainty_maps.len() == densities.len() {
        Some(
            result
                .uncertainty_maps
                .iter()
                .map(|map| map[[y, x]])
                .collect(),
        )
    } else {
        None
    };

    let background = result.background_maps.as_ref().map_or([0.0; 3], |maps| {
        [maps[0][[y, x]], maps[1][[y, x]], maps[2][[y, x]]]
    });

    let termination = result.termination_map.get((y, x)).copied().flatten();
    Some(SpectrumDisplay {
        report: None,
        densities,
        uncertainties,
        reduced_chi_squared: result.chi_squared_map[[y, x]],
        converged: true,
        iterations: termination.map_or(0, |(_, iterations)| iterations),
        grid: result.grid.get((y, x)).copied().flatten(),
        termination: termination.map(|(reason, _)| reason),
        temperature_k: result.temperature_map.as_ref().map(|map| map[[y, x]]),
        temperature_k_unc: result
            .temperature_uncertainty_map
            .as_ref()
            .map(|map| map[[y, x]]),
        anorm: result.anorm_map.as_ref().map_or(1.0, |map| map[[y, x]]),
        background,

        energy_scale_flight_path_m: result.energy_scale_flight_path_m,

        baseline: result
            .baseline_maps
            .as_ref()
            .map(|maps| [maps[0][[y, x]], maps[1][[y, x]], maps[2][[y, x]]])
            .or(result.baseline_global),
        baseline_e_ref_ev: result.baseline_e_ref_ev,
        warnings: result.warnings.clone(),
    })
}

#[cfg(test)]
mod fit_input_tests {
    use super::*;
    use crate::state::IsotopeEntry;

    #[test]
    fn saved_input_choice_selects_pair_or_normalized_data() {
        use crate::state::{DataType, FittingType, SessionCache};

        let mut state = AppState {
            fitting_type: Some(FittingType::Spatial),
            data_type: Some(DataType::Transmission),
            sample_data: Some(Arc::new(ndarray::arr3(&[[[50., 100.]]]))),
            open_beam_data: Some(Arc::new(ndarray::arr3(&[[[100., 200.]]]))),
            ..AppState::default()
        };
        assert!(display_as_counts(&state));

        let mut saved = serde_json::to_value(SessionCache::from_state(&state).unwrap()).unwrap();
        saved.as_object_mut().unwrap().remove("fit_input");
        for (method, counts) in [("LevenbergMarquardt", false), ("PoissonKL", true)] {
            saved["solver_method"] = method.into();
            let cache: SessionCache = serde_json::from_value(saved.clone()).unwrap();
            cache.apply_to(&mut state);
            assert_eq!(display_as_counts(&state), counts);
        }
        state.input_mode = InputMode::TransmissionTiff;
        assert!(!display_as_counts(&state));
    }

    #[test]
    fn counts_fit_uses_sample_to_open_beam_charge() {
        let mut state = AppState {
            axis: nereids_analysis::Axis {
                values: vec![100.0, 101.0, 102.0],
                unit: nereids_io::spectrum::SpectrumUnit::TofMicroseconds,
                kind: nereids_io::spectrum::SpectrumValueKind::BinEdges,
            },
            proton_charge_sample: 12.0,
            proton_charge_ob: 2.0,
            sample_data: Some(Arc::new(ndarray::Array3::ones((2, 1, 1)))),
            open_beam_data: Some(Arc::new(ndarray::Array3::ones((2, 1, 1)))),
            energies: Some(vec![1.0, 2.0]),
            isotope_entries: vec![IsotopeEntry {
                z: 73,
                a: 181,
                symbol: "Ta-181".into(),
                enabled: true,
                initial_density: 0.001,
                endf_status: EndfStatus::Loaded,
                resonance_data: Some(nereids_endf::resonance::ResonanceData {
                    isotope: nereids_core::types::Isotope::new(73, 181).unwrap(),
                    za: 73181,
                    awr: 179.4,
                    ranges: vec![],
                    smooth: Default::default(),
                }),
            }],
            ..AppState::default()
        };
        state.geometry.flight_path_m = Some(15.);
        assert_eq!(state.counts_charge_ratio(), 6.0);
        state.counts_charge_ratio_override = Some(1.0);
        state.proton_charge_sample = 20.0;
        assert_eq!(state.counts_charge_ratio(), 1.0);
        state.counts_charge_ratio_override = None;
        assert_eq!(state.counts_charge_ratio(), 10.0);
        state.input_mode = InputMode::Hdf5Histogram;
        assert_eq!(state.counts_charge_ratio(), 10.0);
    }

    #[test]
    fn invalidated_fit_discards_pending_spatial_map() {
        let edits: [fn(&mut AppState); 2] = [
            |state| state.set_fit_input(FitInput::NormalizedTransmission),
            |state| state.set_counts_charge_ratio_override(Some(2.0)),
        ];
        for edit in edits {
            let (tx, rx) = std::sync::mpsc::channel();
            let mut state = AppState {
                pending_spatial: Some(rx),
                is_fitting: true,
                fitting_progress: Some(crate::state::FittingProgress::new(2).0),
                ..AppState::default()
            };
            let cancel = Arc::clone(&state.fitting_progress.as_ref().unwrap().cancel);
            state.set_fit_input(FitInput::RawCounts);
            state.set_counts_charge_ratio_override(Some(1.0));
            assert!(state.pending_spatial.is_some());
            edit(&mut state);
            assert!(cancel.load(std::sync::atomic::Ordering::Relaxed));
            assert!(
                !state
                    .cancel_token
                    .load(std::sync::atomic::Ordering::Relaxed)
            );
            assert!(state.pending_spatial.is_none());
            assert!(!state.is_fitting);
            assert!(state.fitting_progress.is_none());
            assert!(
                tx.send(Err(nereids_analysis::AnalysisError::Cancelled))
                    .is_err()
            );
        }
    }
}
