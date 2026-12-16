use crate::quantity as q;
mod image;
pub(crate) mod results;
pub(crate) mod run;
mod spectrum;
mod ticks;

use crate::fit_display::SpectrumDisplay;
use crate::state::{AppState, EndfStatus, FitInput, InputMode, RoiSelection, SpectrumAxis};
use crate::widgets::design;
use crate::widgets::image_view::{
    RoiEditorResult, apply_colormap, data_range, show_image_with_roi_editor,
};
use egui_plot::{Line, PlotPoints, PlotTransform, Points, VLine};
use image::image_panel;
use ndarray::Axis;
use results::{fit_info_button, fit_info_drawer, isotope_track_picker};
use spectrum::{isotope_track_label, spectrum_panel};
use ticks::{draw_aligned_tick_row, draw_dragged_resonance_ruler};

use std::sync::Arc;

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
    let label = match state.target {
        Selection::Pixel => "Fit pixel",
        Selection::Region => "Fit region",
        Selection::Map => "Fit map",
    };
    let reason = if state.job.is_some() {
        Some("Wait for the map to finish.")
    } else if state.target == Selection::Region && state.rois.is_empty() {
        Some("Shift-drag on the image to draw a region.")
    } else {
        fit_blocked(state)
    };
    if super::title(ui, state, label, reason) {
        run_selected(state);
        return;
    }

    if ui.available_width() < 1100. {
        ui.spacing_mut().item_spacing.y = 2.;
        let strip = ui
            .horizontal_top(|ui| {
                let strip = ui
                    .allocate_ui_with_layout(
                        egui::vec2(218., 194.),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| image_panel(ui, state),
                    )
                    .inner;
                ui.vertical(|ui| {
                    options(ui, state);
                    ui.label("Click a pixel or Shift-drag on the image to select a region.");
                });
                strip
            })
            .inner;
        if let Some(strip) = strip {
            image::image_tool_strip(ui, state, strip);
        }
        let height = (ui.ctx().content_rect().bottom()
            - ui.cursor().top()
            - ui.spacing().interact_size.y
            - 20.)
            .max(280.);
        spectrum_view(ui, state, height);
    } else {
        ui.add_space(8.);
        options(ui, state);
        ui.horizontal_top(|ui| {
            let width = ui.available_width().min(1500.) * 0.33;
            ui.allocate_ui_with_layout(
                egui::vec2(width, 422.),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.label("Click a pixel or Shift-drag on the image to select a region.");
                    if let Some(strip) = image_panel(ui, state) {
                        image::image_tool_strip(ui, state, strip);
                    }
                },
            );
            spectrum_view(ui, state, 485.);
        });
    }
}

fn options(ui: &mut egui::Ui, state: &mut AppState) {
    design::card(ui, |ui| {
        ui.spacing_mut().interact_size.y = crate::theme::size(ui, 25.);
        ui.horizontal_wrapped(|ui| {
            let previous = state.target;
            design::field(ui, "Fit target", "", "", |ui| {
                egui::ComboBox::from_id_salt("target")
                    .width(86.)
                    .selected_text(target_name(state.target))
                    .show_ui(ui, |ui| {
                        for target in [Selection::Pixel, Selection::Region, Selection::Map] {
                            ui.selectable_value(&mut state.target, target, target_name(target));
                        }
                    })
                    .response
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
            let mut enabled = state.fit_energy_range.is_some();
            if ui.checkbox(&mut enabled, "Limit fit window").changed() {
                state.fit_energy_range = if enabled {
                    state
                        .energies
                        .as_deref()
                        .and_then(nereids_analysis::defaults::full_window)
                } else {
                    None
                };
                state.settings_changed();
            }
        });
        fit_controls(ui, state);
        if !counts_available(state) {
            ui.label(q::FIT_DIRECT);
        } else if display_as_counts(state) {
            ui.label(q::FIT_PAIRED);
        } else {
            ui.label(q::FIT_NORMALIZED);
        }
        if state.target == Selection::Region && state.rois.is_empty() {
            ui.label("Shift-drag to draw a region first.");
        }
        if state.target == Selection::Map && !state.rois.is_empty() {
            ui.label("Map only the drawn regions.");
        }
    });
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
        Selection::Map => q::MAP,
    }
}

fn fit_blocked(state: &AppState) -> Option<&'static str> {
    super::blocked(state, crate::state::GuidedStep::Analyze).or_else(|| {
        state
            .temperature_k
            .is_none()
            .then_some("Enter the free-gas effective temperature in kelvin.")
    })
}

pub(crate) fn run_selected(state: &mut AppState) {
    if crate::jobs::busy(state) {
        return;
    }
    if let Some(message) = fit_blocked(state) {
        state
            .notices
            .refuse(state.guided_step, None, message.into());
    } else if state.target == Selection::Region && state.rois.is_empty() {
        state.notices.refuse(
            state.guided_step,
            None,
            "Shift-drag on the image to draw a region.".into(),
        );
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
    design::field(ui, "Fit path", "", "", |ui| {
        egui::ComboBox::from_id_salt("fit_input")
            .width(130.)
            .selected_text(match selected {
                FitInput::NormalizedTransmission => q::TRANSMISSION,
                FitInput::RawCounts => q::COUNTS,
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut choice,
                    FitInput::NormalizedTransmission,
                    q::TRANSMISSION,
                );
                crate::theme::enabled_ui(ui, has_counts, |ui| {
                    ui.selectable_value(&mut choice, FitInput::RawCounts, q::COUNTS)
                        .on_hover_text(q::COUNTS_HINT);
                });
            })
            .response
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
        ui.spacing_mut().item_spacing.x = 5.;
        for group in &mut settings.spectrum.groups {
            let mut value = group.density.start();
            let mut free = matches!(group.density, Param::Free { .. });
            let density = design::field(ui, &group.name, q::DENSITY.unit, "", |ui| {
                ui.add(design::density_input(&mut value))
            });
            ui.ctx().accesskit_node_builder(density.id, |node| {
                node.set_label(format!("{} {}", group.name, q::DENSITY.name.to_lowercase()))
            });
            let edited = density.changed();
            let toggle = ui.checkbox(&mut free, "Free");
            ui.ctx().accesskit_node_builder(toggle.id, |node| {
                node.set_label(format!(
                    "Free {} {}",
                    group.name,
                    q::DENSITY.name.to_lowercase()
                ))
            });
            if toggle.changed() || edited {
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
            if state.expert
                && let Param::Free {
                    lower,
                    upper,
                    bound_source,
                    ..
                } = &mut group.density
                && (lower.is_none() || *lower == Some(0.))
                && upper.is_none_or(|v| v > 0.)
            {
                let mut bounded = lower.is_some();
                let bound = ui.checkbox(&mut bounded, "≥ 0").on_hover_text(
                    "A zero lower bound can raise the mean density of a weak component.",
                );
                ui.ctx().accesskit_node_builder(bound.id, |node| {
                    node.set_label(format!("Nonnegative {} density", group.name))
                });
                if bound.changed() {
                    *lower = bounded.then_some(0.);
                    *bound_source = nereids_analysis::BoundSource::User;
                    changed = true;
                }
            }
            ui.separator();
        }
        let value = format!(
            "{} · {}",
            state
                .temperature_k
                .map_or_else(|| "Enter value".into(), |t| q::TEMPERATURE.with_unit(t)),
            if state.fit_temperature {
                "Free"
            } else {
                "Fixed"
            }
        );
        let mut temperature = |ui: &mut egui::Ui| {
            changed |= design::field(ui, q::TEMPERATURE.name, q::TEMPERATURE.unit, "", |ui| {
                design::optional_number(
                    ui,
                    &mut state.temperature_k,
                    0.1,
                    q::TEMPERATURE,
                    0.0..=f64::MAX,
                )
            })
            .changed();
            let fit = ui
                .checkbox(&mut state.fit_temperature, "Fit")
                .on_hover_text(q::FIT_TEMPERATURE);
            ui.ctx()
                .accesskit_node_builder(fit.id, |node| node.set_label(q::FIT_TEMPERATURE));
            changed |= fit.changed();
        };
        if settings.spectrum.groups.len() > 1 && !state.expert {
            let caption = format!("{}\n{value} ▾", q::TEMPERATURE.name);
            let menu = ui.menu_button(caption, temperature);
            menu.response.clone().on_hover_text(&value);
            ui.ctx().accesskit_node_builder(menu.response.id, |node| {
                node.set_label(q::TEMPERATURE.name);
                node.set_value(value);
                node.set_expanded(menu.inner.is_some());
            });
        } else {
            temperature(ui);
        }
    });
    if let Some((low, high)) = &mut state.fit_energy_range {
        ui.horizontal(|ui| {
            for (value, label) in [(low, "Min"), (high, "Max")] {
                changed |= design::field(ui, label, q::ENERGY.unit, "", |ui| {
                    ui.add(q::ENERGY.input(value).speed(0.1).range(q::ENERGY.range()))
                })
                .changed();
            }
        });
    }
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
                changed |= design::field(ui, q::REFERENCE, q::ENERGY.unit, "", |ui| {
                    ui.add(q::ENERGY.input(e).range(q::ENERGY.range()))
                })
                .changed();
            }
            if ui.available_size_before_wrap().x < crate::theme::size(ui, 202.) {
                ui.end_row();
            }
            let limit = if counts {
                &mut state.counts_max_iterations
            } else {
                &mut settings.max_iterations
            };
            changed |= design::field(ui, "Iteration limit", "", "", |ui| {
                ui.add(q::NUMBER.input(limit).range(1..=usize::MAX))
            })
            .changed();
        });
        if counts {
            ui.horizontal_wrapped(|ui| crate::counts::controls(ui, state));
        } else {
            crate::transmission::controls(ui, state);
        }
    }
    if changed {
        state.settings_changed();
    }
}

pub(super) fn reference(ui: &mut egui::Ui, state: &mut AppState) {
    ui.label("Load a reference as the sample and enter its known composition. After calibration, load the measurement.");
    if let Some(sample) = &state.sample_data {
        let (_, height, width) = sample.dim();
        let (y, x) = state.selected_pixel.get_or_insert((height / 2, width / 2));
        ui.horizontal(|ui| {
            design::field(ui, "Row", "", "", |ui| {
                ui.add(q::NUMBER.input(y).range(0..=height.saturating_sub(1)))
            });
            design::field(ui, "Column", "", "", |ui| {
                ui.add(q::NUMBER.input(x).range(0..=width.saturating_sub(1)))
            });
        });
    }
    fit_input_picker(ui, state);
    let panel = if display_as_counts(state) {
        &state.counts_settings
    } else {
        &state.transmission_settings
    };
    let groups = crate::panel_settings::groups(state, &panel.spectrum);
    if !state.reference_matches(&groups) {
        state.reference.densities = vec![None; groups.len()];
        state.reference_groups = groups;
    }
    design::field(
        ui,
        "Reference free-gas effective temperature",
        q::TEMPERATURE.unit,
        "A thermometer measures the reference material's physical temperature. Enter the effective temperature that reproduces its Doppler width. Lattice motion can make these differ in a solid.",
        |ui| {
            design::optional_number(
                ui,
                &mut state.reference.temperature_k,
                0.1,
                q::TEMPERATURE,
                0.0..=f64::MAX,
            )
        },
    );
    for (group, value) in state
        .reference_groups
        .iter()
        .zip(&mut state.reference.densities)
    {
        design::field(
            ui,
            &group.name,
            q::DENSITY.unit,
            "Reference density",
            |ui| design::optional_number(ui, value, 0.00001, q::DENSITY, 0.0..=f64::MAX),
        );
    }
    let complete = state.reference.temperature_k.is_some()
        && state.reference.densities.iter().all(Option::is_some);
    if !complete {
        ui.label("Enter the reference free-gas effective temperature and each reference density.");
    }
    let settings = if display_as_counts(state) {
        &mut state.counts_settings.spectrum
    } else {
        &mut state.transmission_settings.spectrum
    };
    ui.checkbox(&mut settings.calibrate_time_zero, q::CALIBRATE_ORIGIN);
    ui.checkbox(&mut settings.calibrate_flight_path, q::CALIBRATE_PATH);
    if let Some(reason) = nereids_analysis::FlightPathReason::Calibration.missing(state.geometry) {
        ui.label(reason);
    }
    if crate::theme::control(
        ui,
        state.job.is_none() && !state.response_missing() && complete,
        egui::Button::new("Calibrate reference pixel"),
    )
    .clicked()
    {
        crate::jobs::start(state, crate::notice::Operation::Calibrate, |state| {
            if state.input_mode == InputMode::TransmissionTiff {
                super::normalize::prepare_transmission(state);
            }
            match calibrate_pixel(state) {
                Ok((c, quality)) => {
                    state.before_calibration.get_or_insert(state.geometry);
                    state.geometry.time_zero_us = Some(c.energy_scale.t0_us);
                    state.geometry.flight_path_m = Some(c.energy_scale.flight_path_m);
                    state.calibration = Some(c);
                    super::normalize::beamline_changed(state);
                    let (label, value) = match quality.statistic {
                        nereids_analysis::Statistic::ChiSquare(v) => (q::CHI_SQUARE, v),
                        nereids_analysis::Statistic::Deviance(v) => (q::DEVIANCE, v),
                    };
                    state.notices.info(format!(
                        "Reference calibration applied with {label} {} for {} degrees of freedom.",
                        q::QUALITY.value(value),
                        quality.degrees_of_freedom
                    ));
                    state.calibration_report = Some(quality);
                }
                Err(e) => state
                    .notices
                    .analysis(crate::notice::Operation::Calibrate, e),
            }
        });
    }
    if state.job.is_some() {
        ui.label("Wait for the current job before calibrating.");
    }
    if let Some(c) = &state.calibration {
        if let Some(report) = &state.calibration_report
            && report.errors_conditional
        {
            results::conditional_errors(
                ui,
                &report.bound_parameters.join(", "),
                &report.default_bound_parameters,
            );
        }
        if let Some(limit) = state
            .calibration_report
            .as_ref()
            .and_then(|r| r.provenance.as_ref()?.scattering_limit.as_ref())
        {
            ui.label(&limit.warning);
        }
        results::calibration_summary(ui, c);
        if let Some(p) = state
            .calibration_report
            .as_ref()
            .and_then(|r| r.provenance.as_ref())
        {
            for span in &p.extensions {
                ui.label(span.to_string());
            }
        }
        if state
            .calibration_report
            .as_ref()
            .is_some_and(|r| r.termination == "roundoff")
        {
            ui.label(nereids_analysis::ROUNDOFF);
        }
        if let Some(threads) = state
            .calibration_report
            .as_ref()
            .and_then(|r| r.threads_used)
        {
            ui.label(format!("Calibration threads: {threads}"));
        }
        if ui.button("Clear reference calibration").clicked() {
            if let Some(geometry) = state.before_calibration.take() {
                state.geometry = geometry;
            }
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

        state.proton_charge_sample = Some(1.);
        state.proton_charge_ob = Some(1.);
        let mut saved = serde_json::to_value(SessionCache::from_state(&state).unwrap()).unwrap();
        assert!(saved["temperature_k"].is_null());
        crate::state::session_temperature_round_trip(&mut state);
        saved.as_object_mut().unwrap().remove("fit_input");
        for (method, counts) in [("LevenbergMarquardt", false), ("PoissonKL", true)] {
            saved["solver_method"] = method.into();
            let cache: SessionCache = serde_json::from_value(saved.clone()).unwrap();
            cache.apply_to(&mut state);
            assert!(state.response_missing());
            let notice = &state.notices.latest;
            assert!(notice.summary.contains("No instrument response"));
            assert_eq!(display_as_counts(&state), counts);
        }
        let mut saved = serde_json::to_value(SessionCache::from_state(&state).unwrap()).unwrap();
        let mut state = AppState::default();
        serde_json::from_value::<SessionCache>(saved.clone())
            .unwrap()
            .apply_to(&mut state);
        assert_eq!(
            state.proton_charge_sample.zip(state.proton_charge_ob),
            Some((1., 1.))
        );
        saved.as_object_mut().unwrap().remove("exposure_entered");
        let mut cache: SessionCache = serde_json::from_value(saved).unwrap();
        cache.apply_to(&mut state);
        assert!(state.proton_charge_sample.is_none() && state.proton_charge_ob.is_none());
        assert_eq!(state.notices.latest.summary, AppState::RESPONSE_REQUIRED);
        assert!(
            state
                .notices
                .latest
                .detail
                .contains(AppState::RESPONSE_REQUIRED)
        );
        assert!(state.notices.latest.detail.contains("no exposure"));
        cache.counts_charge_ratio_override = Some(1.);
        cache.apply_to(&mut state);
        assert_eq!(state.counts_charge_ratio(), 1.);
        state.set_counts_charge_ratio_override(None);
        assert!(state.exposure().is_err());
        state.transmission_settings.instrument =
            Some(nereids_analysis::TransmissionInstrument::NoBroadening);
        let cache = SessionCache::from_state(&state).unwrap();
        let mut restored = AppState::default();
        cache.apply_to(&mut restored);
        assert!(!restored.response_missing());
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
            proton_charge_sample: Some(12.0),
            proton_charge_ob: Some(2.0),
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
                resonance_data: Some(std::sync::Arc::new(
                    nereids_endf::resonance::ResonanceData {
                        evaluation: Default::default(),
                        isotope: nereids_core::types::Isotope::new(73, 181).unwrap(),
                        za: 73181,
                        awr: 179.4,
                        ranges: vec![],
                        smooth: Default::default(),
                    },
                )),
            }],
            ..AppState::default()
        };
        state.geometry.flight_path_m = Some(15.);
        assert_eq!(state.counts_charge_ratio(), 6.0);
        state.counts_charge_ratio_override = Some(1.0);
        state.proton_charge_sample = Some(20.0);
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
            let mut state = AppState::default();
            state.set_fit_input(FitInput::RawCounts);
            state.set_counts_charge_ratio_override(Some(1.0));
            crate::jobs::start(&mut state, crate::notice::Operation::Map, |_| {});
            edit(&mut state);
            assert!(state.pending_changed && state.is_fitting);
            assert!(!state.progress.stopped());
            state.invalidate_results();
            assert!(state.progress.stopped());
        }
    }
}
