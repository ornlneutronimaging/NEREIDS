mod image;
mod results;
mod run;
mod spectrum;
mod ticks;

use crate::fit_display::SpectrumDisplay;
use crate::state::{AppState, EndfStatus, FitInput, InputMode, RoiSelection, SpectrumAxis};
use crate::transmission::Settings;
use crate::widgets::design::{self, NavAction};
use crate::widgets::image_view::{
    RoiEditorResult, apply_colormap, data_range, show_colormapped_image_with_roi,
    show_image_with_roi_editor, show_preview,
};
use egui_plot::{Corner, Line, Plot, PlotPoints, PlotTransform, Points, VLine};
use image::image_panel;
use ndarray::Axis;
use results::{fit_info_button, fit_info_drawer, isotope_track_picker};
use spectrum::{compact_isotope_label_from_name, isotope_track_label, spectrum_panel};
use ticks::{draw_aligned_tick_row, draw_dragged_resonance_ruler};

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc;

pub(crate) use run::calibrate_pixel;
pub(crate) use run::{Selection, run};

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
    Isotope { labels: Vec<String> },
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

/// Display the image, fit controls and spectrum for the selection.
pub(crate) fn analyze_step(ui: &mut egui::Ui, state: &mut AppState) {
    if matches!(
        state.input_mode,
        InputMode::TransmissionTiff | InputMode::Hdf5Histogram | InputMode::Hdf5Event
    ) && state.normalized.is_none()
        && state.sample_data.is_some()
        && state.spectrum_values.is_some()
    {
        crate::guided::normalize::prepare_transmission(state);
    }
    ensure_selected_pixel(state);

    let available_width = ui.available_width();
    let spacing_x = ui.spacing().item_spacing.x;

    let col_height = (ui.available_height() - 40.0).max(120.0);
    let (image_width, spectrum_width) = cockpit_column_widths(available_width, spacing_x);

    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(image_width, col_height),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                image_panel(ui, state);
            },
        );

        ui.separator();

        ui.allocate_ui_with_layout(
            egui::vec2(spectrum_width, col_height),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                spectrum_panel(ui, state);
            },
        );
    });

    fit_info_drawer(ui.ctx(), state);
    isotope_track_picker(ui.ctx(), state);

    let can_continue = state.spatial_result.is_some();
    match design::nav_buttons(
        ui,
        Some("\u{2190} Back"),
        "Results \u{2192}",
        can_continue,
        "Run analysis to continue",
    ) {
        NavAction::Back => state.nav_prev(),
        NavAction::Continue => state.nav_next(),
        NavAction::None => {}
    }
}

fn cockpit_column_widths(available_width: f32, spacing_x: f32) -> (f32, f32) {
    const IMAGE_MIN: f32 = 340.0;
    const IMAGE_MAX: f32 = 720.0;
    const CENTER_MIN: f32 = 520.0;

    let chrome = spacing_x * 4.0;
    let usable = (available_width - chrome).max(120.0);
    let minimum_total = CENTER_MIN + IMAGE_MIN;

    if usable < minimum_total {
        let image = usable * 0.42;
        let center = usable - image;
        return (image, center);
    }

    let image = (usable * 0.38).clamp(IMAGE_MIN, IMAGE_MAX);
    let center = usable - image;
    (image, center)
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
        let label = ui.label("Fit input:");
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

fn fit_controls(ui: &mut egui::Ui, state: &mut AppState, available_height_hint: f32) {
    fit_input_picker(ui, state);
    if display_as_counts(state) {
        ui.horizontal(|ui| {
            ui.label("Max iter:");
            ui.add(egui::DragValue::new(&mut state.counts_max_iterations).range(1..=10000));
        });
    }

    let auto_show_advanced = available_height_hint > 300.0;
    let show_advanced = state.show_advanced_solver.unwrap_or(auto_show_advanced);
    let gear = if show_advanced {
        "\u{2699} Advanced \u{25b2}"
    } else {
        "\u{2699} Advanced \u{25bc}"
    };
    if ui
        .add(egui::Button::new(egui::RichText::new(gear).small()).frame(false))
        .clicked()
    {
        state.show_advanced_solver = Some(!show_advanced);
    }

    if show_advanced {
        let prev_fit_temperature = state.fit_temperature;

        let prev_fit_energy_range = state.fit_energy_range;

        let prev_baseline_enabled = state.baseline_enabled;

        let draw_advanced_solver = |ui: &mut egui::Ui, state: &mut AppState| {
            ui.indent("advanced_solver", |ui| {
                ui.checkbox(&mut state.fit_temperature, "Fit temperature");
                let mut restrict_enabled = state.fit_energy_range.is_some();
                let cb = ui
                    .checkbox(
                        &mut restrict_enabled,
                        "Restrict fit energy range (SAMMY EMIN/EMAX)",
                    )
                    .on_hover_text(
                        "Fit bins inside the selected energy range. The convolution includes neighboring energies within the resolution support.",
                    );
                if cb.changed() {
                    state.fit_energy_range = if restrict_enabled {

                        state
                            .energies
                            .as_ref()
                            .and_then(|e| Some((e.first()?.min(*e.last()?), e.first()?.max(*e.last()?))))
                    } else {
                        None
                    };
                }
                if let Some((mut min_ev, mut max_ev)) = state.fit_energy_range {
                    ui.horizontal(|ui| {
                        ui.label("Min (eV):");
                        ui.add(
                            egui::DragValue::new(&mut min_ev)
                                .speed(0.01)
                                .range(0.0..=f64::INFINITY),
                        );
                        ui.label("Max (eV):");
                        ui.add(
                            egui::DragValue::new(&mut max_ev)
                                .speed(0.01)
                                .range(0.0..=f64::INFINITY),
                        );
                    });
                    state.fit_energy_range = Some((min_ev, max_ev));
                }
                if display_as_counts(state) { crate::counts::controls(ui,state); } else { crate::transmission::controls(ui,state); }
                ui.checkbox(
                    &mut state.baseline_enabled,
                    "Multiplicative baseline B(E) (bounded, ln-E quadratic)",
                )
                .on_hover_text("Fit constant, slope and curvature in log energy independently for each spectrum.");
                let mut automatic=state.normalization_reference_ev.is_none();
                if ui.checkbox(&mut automatic,"Use fit-window midpoint for normalization").changed(){
                    state.normalization_reference_ev=if automatic {None} else {Some(1.)};
                    state.clear_analyze_downstream();
                }
                if let Some(e)=state.normalization_reference_ev.as_mut()
                    && ui.add(egui::DragValue::new(e).range(1e-12..=1e9).suffix(" eV")).changed(){state.clear_analyze_downstream();}
                let calibration = if display_as_counts(state) { &mut state.counts_settings.spectrum } else { &mut state.transmission_settings.spectrum };
                ui.checkbox(&mut calibration.calibrate_time_zero, "Calibrate time zero");
                ui.checkbox(&mut calibration.calibrate_flight_path, "Calibrate flight path");
                if ui.add_enabled(state.require_flight_path().is_ok(), egui::Button::new("Calibrate on selected reference pixel")).clicked(){
                    let result=calibrate_pixel(state);
                    match result{
                        Ok((c, quality)) => {
                            use nereids_physics::calibration::FitStatistic;
                            let (label, value) = match quality.statistic {
                                FitStatistic::ChiSquare(x) => ("chi-square", x),
                                FitStatistic::Deviance(x) => ("deviance", x),
                            };
                            state.calibration = Some(c);
                            state.clear_analyze_downstream();
                            state.status_message = format!("Reference calibration applied with {label} {value:.1} for {} degrees of freedom.", quality.degrees_of_freedom);
                        }
                        Err(e)=>state.status_message=e,
                    }
                }
                if let Some(c) = &state.calibration {
                    results::calibration_summary(ui, c);
                    if ui.button("Clear reference calibration").clicked() {
                        state.calibration = None;
                        state.clear_analyze_downstream();
                    }
                }
            });
        };

        if auto_show_advanced {
            draw_advanced_solver(ui, state);
        } else {
            egui::ScrollArea::vertical()
                .id_salt("advanced_solver_scroll")
                .max_height(160.0)
                .auto_shrink([false, false])
                .show(ui, |ui| draw_advanced_solver(ui, state));
        }

        let solver_changed = state.fit_temperature != prev_fit_temperature
            || state.fit_energy_range != prev_fit_energy_range
            || state.baseline_enabled != prev_baseline_enabled;
        if solver_changed {
            state.clear_analyze_downstream();
        }
    }

    if state.is_fitting {
        if let Some(ref fp) = state.fitting_progress {
            let done = fp.done();
            let total = fp.total();
            let frac = fp.fraction();
            crate::widgets::design::progress_mini(ui, frac, &format!("{done}/{total} px"));
        } else {
            ui.spinner();
            ui.label("Fitting...");
        }
    }
}

fn run_action_buttons(ui: &mut egui::Ui, state: &mut AppState) {
    let has_enabled_iso = state
        .isotope_entries
        .iter()
        .any(|e| e.enabled && e.resonance_data.is_some());
    let has_enabled_grp = state
        .isotope_groups
        .iter()
        .any(|g| g.enabled && g.overall_status() == EndfStatus::Loaded);
    let ready = (display_as_counts(state)
        || (state.normalized.is_some() && state.energies.is_some()))
        && (has_enabled_iso || has_enabled_grp);

    let missing_path = state.fit_path_requirement();
    if let Some(message) = missing_path {
        ui.label(message);
    }
    let can_run = ready && missing_path.is_none() && !state.is_fitting;

    ui.horizontal(|ui| {
        if ui
            .add_enabled(can_run, egui::Button::new("●"))
            .on_hover_text("Fit selected pixel")
            .clicked()
        {
            run(state, Selection::Pixel);
        }
        if ui
            .add_enabled(can_run, egui::Button::new("▣"))
            .on_hover_text("Fit ROI average")
            .clicked()
        {
            run(state, Selection::Region);
        }
        if ui
            .add_enabled(can_run, egui::Button::new("▦"))
            .on_hover_text("Fit spatial map for all pixels")
            .clicked()
        {
            run(state, Selection::Map);
        }
    });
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
    if let Some(result) = state.pixel_fit_result.clone() {
        return Some(result);
    }

    let result = state.spatial_result.as_ref()?;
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

    let termination = result
        .termination_map
        .get((y, x))
        .copied()
        .flatten()
        .or_else(|| {
            let fit = state
                .counts_spatial
                .as_ref()?
                .get((y, x))?
                .as_ref()?
                .as_ref()
                .ok()?;
            Some(("Stationary Poisson score", fit.iterations))
        });
    Some(SpectrumDisplay {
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

        back_d: result.back_d_map.as_ref().map(|map| map[[y, x]]),
        back_f: result.back_f_map.as_ref().map(|map| map[[y, x]]),
        t0_us: result.t0_us_map.as_ref().map(|map| map[[y, x]]),
        l_scale: result.l_scale_map.as_ref().map(|map| map[[y, x]]),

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
        state.rebuild_pipeline();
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
            spectrum_values: Some(Arc::new(vec![100.0, 101.0, 102.0])),
            spectrum_unit: nereids_io::spectrum::SpectrumUnit::TofMicroseconds,
            spectrum_kind: nereids_io::spectrum::SpectrumValueKind::BinEdges,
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
        state.beamline.flight_path_m = 15.;
        let config = crate::counts::Acquisition::new(&state).unwrap();
        assert_eq!(config.template.exposure_ratio, 6.0);
        state.counts_charge_ratio_override = Some(1.0);
        state.proton_charge_sample = 20.0;
        let config = crate::counts::Acquisition::new(&state).unwrap();
        assert_eq!(config.template.exposure_ratio, 1.0);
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
            assert!(tx.send(Err("discarded".into())).is_err());
        }
    }
}
