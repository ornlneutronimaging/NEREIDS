//! Studio mode — "Final Cut"-style IDE workspace with document tabs,
//! resizable bottom dock, and shared tool embedding.
//!
//! Layout:
//!   1. Bottom dock (resizable, 4 tabs: Isotopes/Residuals/Provenance/Export)
//!   2. Mini-inspector sidebar (right, 220px, Analysis tab only)
//!   3. Central panel with document tabs (Analysis / Forward Model / Detectability)

use crate::guided::{detectability, forward_model, result_widgets};
use crate::state::{AppState, Colormap, EndfStatus, SpectrumAxis, StudioDocTab};
use crate::theme::ThemeColors;
use crate::widgets::design;
use crate::widgets::image_view::show_colormapped_image_with_roi;
use egui_plot::{Line, Plot, PlotPoints};

/// Render the Studio mode content.
pub(crate) fn studio_content(ui: &mut egui::Ui, state: &mut AppState) {
    let has_results = state.spatial_result.is_some();

    if let Some(ref r) = state.spatial_result {
        let has_temp = r.temperature_map.is_some();
        let needed = r.density_maps.len() + 1 + has_temp as usize;
        if state.tile_display.len() < needed {
            state.init_tile_display(r.density_maps.len());
        }
    }

    if state.studio_show_dock {
        bottom_dock(ui, state);
    }

    if state.studio_doc_tab == StudioDocTab::Analysis {
        parameter_sidebar(ui, state);
    }

    let colors = ThemeColors::from_ctx(ui.ctx());
    egui::CentralPanel::default()
        .frame(
            egui::Frame::NONE
                .fill(colors.bg)
                .inner_margin(egui::Margin::same(12)),
        )
        .show_inside(ui, |ui| {
            doc_tab_bar(ui, state);
            ui.add_space(4.0);

            match state.studio_doc_tab {
                StudioDocTab::Analysis => {
                    if has_results {
                        analysis_tab(ui, state);
                    } else {
                        no_results_placeholder(ui);
                    }
                }
                StudioDocTab::ForwardModel => {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        studio_forward_model(ui, state);
                    });
                }
                StudioDocTab::Detectability => {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        studio_detectability(ui, state);
                    });
                }
            }
        });
}

fn doc_tab_bar(ui: &mut egui::Ui, state: &mut AppState) {
    let labels = &["Analysis", "Forward Model", "Detectability"];
    let mut idx = state.studio_doc_tab as usize;
    design::underline_tabs(ui, labels, &mut idx);
    state.studio_doc_tab = match idx {
        1 => StudioDocTab::ForwardModel,
        2 => StudioDocTab::Detectability,
        _ => StudioDocTab::Analysis,
    };
}

fn analysis_tab(ui: &mut egui::Ui, state: &mut AppState) {
    let (n_density, symbols, density_maps) = match state.spatial_result {
        Some(ref r) => {
            let symbols = r.isotope_labels.clone();
            let n_density = r.density_maps.len().min(symbols.len());
            let density_maps = r.density_maps.clone();
            (n_density, symbols, density_maps)
        }
        None => return,
    };

    if n_density == 0 {
        ui.label("No density maps available.");
        return;
    }

    let has_temp_map_early = state
        .spatial_result
        .as_ref()
        .is_some_and(|r| r.temperature_map.is_some());
    let n_options_early = n_density + has_temp_map_early as usize;
    if state.studio_analysis_isotope >= n_options_early {
        state.studio_analysis_isotope = 0;
    }
    if let Some(prev_sym) = &state.studio_analysis_prev_symbol
        && symbols.get(state.studio_analysis_isotope) != Some(prev_sym)
    {
        state.studio_analysis_isotope = 0;
    }

    let available = ui.available_width();
    let left_width = (available * 0.55).max(200.0);
    let right_width = (available - left_width - 12.0).max(200.0);

    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(left_width, ui.available_height().max(400.0)),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                analysis_map_column(ui, state, n_density, &symbols, &density_maps);
            },
        );

        ui.separator();

        ui.allocate_ui_with_layout(
            egui::vec2(right_width, ui.available_height().max(400.0)),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                analysis_spectrum_column(ui, state);
            },
        );
    });
}

/// Left column of Analysis tab: isotope selector + density map + toolbelt.
fn analysis_map_column(
    ui: &mut egui::Ui,
    state: &mut AppState,
    n_density: usize,
    symbols: &[String],
    density_maps: &[ndarray::Array2<f64>],
) {
    let has_temp_map = state
        .spatial_result
        .as_ref()
        .is_some_and(|r| r.temperature_map.is_some());
    // The temperature tile follows the last density map.
    let n_options = n_density + has_temp_map as usize;

    ui.horizontal(|ui| {
        ui.label("Map:");
        let sel = state.studio_analysis_isotope;
        let sel_text = if sel < n_density {
            symbols.get(sel).map_or("—", |s| s.as_str())
        } else if has_temp_map && sel == n_density {
            "Temperature"
        } else {
            "—"
        };
        egui::ComboBox::from_id_salt("analysis_isotope_sel")
            .selected_text(sel_text)
            .show_ui(ui, |ui| {
                for (i, sym) in symbols.iter().enumerate().take(n_density) {
                    ui.selectable_value(&mut state.studio_analysis_isotope, i, sym);
                }
                if has_temp_map {
                    ui.selectable_value(
                        &mut state.studio_analysis_isotope,
                        n_density,
                        "Temperature",
                    );
                }
            });
    });
    ui.add_space(4.0);

    if state.studio_analysis_isotope >= n_options {
        state.studio_analysis_isotope = 0;
    }

    state.studio_analysis_prev_symbol = symbols.get(state.studio_analysis_isotope).cloned();

    let tile_idx = state.studio_analysis_isotope;
    let colormap = state
        .tile_display
        .get(tile_idx)
        .map_or(Colormap::Viridis, |t| t.colormap);
    let show_bar = state
        .tile_display
        .get(tile_idx)
        .is_some_and(|t| t.show_colorbar);

    let map_data: Option<&ndarray::Array2<f64>> = if tile_idx < n_density {
        density_maps.get(tile_idx)
    } else if has_temp_map && tile_idx == n_density {
        state
            .spatial_result
            .as_ref()
            .and_then(|r| r.temperature_map.as_ref())
    } else {
        None
    };

    if let Some(data) = map_data {
        let colorbar_reserved = if show_bar { 70.0 } else { 0.0 };

        let (dh, dw) = (data.shape()[0], data.shape()[1]);
        let img_avail_w = (ui.available_width() - colorbar_reserved).max(32.0);
        let img_avail_h = ui.available_height();
        let scale_w = img_avail_w / dw.max(1) as f32;
        let scale = if img_avail_h > 2000.0 {
            scale_w
        } else {
            let scale_h = img_avail_h / dh.max(1) as f32;
            scale_w.min(scale_h)
        };
        let img_height = dh as f32 * scale;

        let strip_height = img_height.max(128.0);
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), strip_height),
            egui::Layout::left_to_right(egui::Align::TOP),
            |ui| {
                if let Some((y, x)) = show_colormapped_image_with_roi(
                    ui,
                    data,
                    symbols.get(tile_idx).map_or("Temperature", String::as_str),
                    colormap,
                    &[],
                    state.selected_pixel,
                )
                .0
                {
                    state.selected_pixel = Some((y, x));
                    state.pixel_fit_result = None;
                    state.residuals_cache = None;
                }
                if show_bar {
                    result_widgets::draw_colorbar(ui, data, colormap);
                }
            },
        );

        let label = if tile_idx < n_density {
            symbols
                .get(tile_idx)
                .map_or("unknown", |s| s.as_str())
                .to_string()
        } else {
            "temperature".to_string()
        };
        result_widgets::tile_toolbelt(
            ui,
            tile_idx,
            &label,
            &mut state.tile_display,
            &mut state.file_dialogs,
        );
    }
}

/// Right column of Analysis tab: axis toggle + spectrum plot + fit results.
fn analysis_spectrum_column(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        ui.label("Axis:");
        ui.selectable_value(
            &mut state.analyze_spectrum_axis,
            SpectrumAxis::EnergyEv,
            "Energy (eV)",
        );
        ui.selectable_value(
            &mut state.analyze_spectrum_axis,
            SpectrumAxis::TofMicroseconds,
            "TOF (\u{03bc}s)",
        );
    });
    ui.add_space(4.0);

    let norm = match state.normalized {
        Some(ref n) => n.clone(),
        None => {
            ui.label("No normalized data available for spectrum.");
            return;
        }
    };

    let n_tof = norm.transmission.shape()[0];

    let Some((x_values, x_label)) = design::build_spectrum_x_axis(&design::SpectrumXAxisParams {
        axis: state.analyze_spectrum_axis,
        energies: state.energies.as_deref(),
        spectrum_values: state.spectrum_values.as_ref().map(|v| v.as_slice()),
        spectrum_unit: state.spectrum_unit,
        spectrum_kind: state.spectrum_kind,
        flight_path_m: state.beamline.flight_path_m,
        delay_us: state.beamline.delay_us,
        n_tof,
    }) else {
        ui.label("No energy grid loaded.");
        return;
    };

    let (y, x) = match state.selected_pixel {
        Some(px) => px,
        None => {
            ui.label("Click the density map to view the spectrum at a pixel.");
            return;
        }
    };

    let shape = norm.transmission.shape();
    if y >= shape[1] || x >= shape[2] {
        ui.label("Selected pixel is out of bounds.");
        return;
    }

    let n_plot = n_tof.min(x_values.len());
    if n_plot == 0 {
        return;
    }

    let counts_fit = state.counts_pixel.as_ref().or_else(|| {
        state
            .counts_spatial
            .as_ref()?
            .get((y, x))?
            .as_ref()?
            .as_ref()
            .ok()
    });
    let mut x_values = x_values;
    if counts_fit.is_some() && state.analyze_spectrum_axis == SpectrumAxis::EnergyEv {
        x_values.reverse();
    }
    let measured_points: PlotPoints = (0..n_plot)
        .filter(|&i| x_values[i].is_finite())
        .filter_map(|i| {
            let ratio = if counts_fit.is_some() {
                let (sample, open) = match state
                    .counts_pixel
                    .as_ref()
                    .and(state.counts_observed.as_ref())
                {
                    Some(d) => (d.sample[i] as f64, d.open[i] as f64),
                    None => (
                        state.sample_data.as_ref()?[[i, y, x]],
                        state.open_beam_data.as_ref()?[[i, y, x]],
                    ),
                };
                if open == 0.0 {
                    return None;
                }
                sample / (state.counts_charge_ratio() * open)
            } else {
                norm.transmission[[i, y, x]]
            };
            Some([x_values[i], ratio])
        })
        .collect();
    let measured_line = Line::new("Measured", measured_points);
    let fit_line = if let Some(f) = counts_fit {
        let c = state.counts_charge_ratio();
        let pts: PlotPoints = x_values
            .iter()
            .zip(f.expected_sample.iter().zip(&f.expected_open))
            .filter(|(_, (_, o))| **o > 0.0)
            .map(|(&x, (&s, &o))| [x, s / (c * o)])
            .collect();
        Some(Line::new("Fitted transmission", pts))
    } else {
        state
            .pixel_fit_result
            .as_ref()
            .and_then(|result| design::build_fit_line(state, result, &x_values, n_plot))
    };
    let plot_height = ui.available_height().clamp(200.0, 400.0);
    Plot::new("studio_spectrum")
        .height(plot_height)
        .x_axis_label(x_label)
        .y_axis_label("Transmission")
        .legend(egui_plot::Legend::default())
        .show(ui, |plot_ui| {
            plot_ui.line(measured_line);
            if let Some(fit) = fit_line {
                plot_ui.line(fit);
            }
        });

    if let Some(ref result) = state.pixel_fit_result {
        ui.separator();
        ui.horizontal(|ui| {
            let (label, color) = if result.converged {
                ("Converged", crate::theme::semantic::GREEN)
            } else {
                ("NOT converged", crate::theme::semantic::RED)
            };
            ui.label(egui::RichText::new(label).color(color).strong());
            let (gof_label, quality) = counts_fit
                .map_or(("chi2_r", result.reduced_chi_squared), |f| {
                    ("Half deviance", f.half_deviance)
                });
            if state.uncertainty_is_estimated {
                ui.label(
                    egui::RichText::new(format!("{} = {:.4} (approx.)", gof_label, quality))
                        .color(crate::theme::semantic::ORANGE),
                );
            } else {
                ui.label(format!("{} = {:.4}", gof_label, quality));
            }
            ui.label(format!("iter = {}", result.iterations));
            if let Some(t) = result.temperature_k {
                if !state.uncertainty_is_estimated {
                    if let Some(u) = result.temperature_k_unc {
                        ui.label(format!("T = {t:.1} \u{00b1} {u:.1} K"));
                    } else {
                        ui.label(format!("T = {t:.1} K"));
                    }
                } else {
                    ui.label(format!("T = {t:.1} K"));
                }
            }
        });

        for (i, entry) in state
            .isotope_entries
            .iter()
            .filter(|e| e.enabled && e.resonance_data.is_some())
            .enumerate()
        {
            if i < result.densities.len() {
                let dot_color = design::isotope_dot_color(&entry.symbol);
                ui.horizontal(|ui| {
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(rect.center(), 4.0, dot_color);
                    if state.uncertainty_is_estimated {
                        ui.label(format!("{}: {:.4e}", entry.symbol, result.densities[i]));
                    } else {
                        let unc_str = result
                            .uncertainties
                            .as_ref()
                            .and_then(|u| u.get(i))
                            .map_or("N/A".to_string(), |u| format!("{:.2e}", u));
                        ui.label(format!(
                            "{}: {:.4e} \u{00b1} {}",
                            entry.symbol, result.densities[i], unc_str
                        ));
                    }
                });
            }
        }

        let enabled_individual_count = state
            .isotope_entries
            .iter()
            .filter(|e| e.enabled && e.resonance_data.is_some())
            .count();
        let enabled_group_count = state
            .isotope_groups
            .iter()
            .filter(|g| g.enabled && g.overall_status() == EndfStatus::Loaded)
            .count();
        if enabled_individual_count + enabled_group_count == result.densities.len() {
            let mut group_idx = enabled_individual_count;
            for group in &state.isotope_groups {
                if group.enabled && group.overall_status() == EndfStatus::Loaded {
                    if group_idx < result.densities.len() {
                        let dot_color = design::isotope_dot_color(&group.name);
                        ui.horizontal(|ui| {
                            let (rect, _) = ui
                                .allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                            ui.painter().circle_filled(rect.center(), 4.0, dot_color);
                            if state.uncertainty_is_estimated {
                                ui.label(format!(
                                    "{}: {:.4e}",
                                    group.name, result.densities[group_idx]
                                ));
                            } else {
                                let unc_str = result
                                    .uncertainties
                                    .as_ref()
                                    .and_then(|u| u.get(group_idx))
                                    .map_or("N/A".to_string(), |u| format!("{:.2e}", u));
                                ui.label(format!(
                                    "{}: {:.4e} \u{00b1} {}",
                                    group.name, result.densities[group_idx], unc_str
                                ));
                            }
                        });
                    }
                    group_idx += 1;
                }
            }
        }
    }
}

fn studio_forward_model(ui: &mut egui::Ui, state: &mut AppState) {
    design::content_header(ui, "Forward Model", "Simulated transmission spectrum");

    ui.horizontal(|ui| {
        ui.add_enabled_ui(
            !state.is_fetching_fm_endf && !state.is_fetching_endf,
            |ui| {
                if ui.button("Copy from Config").clicked() {
                    forward_model::copy_config_to_fm(state);
                }
            },
        );
        ui.add_enabled_ui(!state.is_fetching_endf, |ui| {
            if ui.button("Push to Config").clicked() {
                forward_model::push_fm_to_config(state);
            }
        });
        ui.separator();
        ui.selectable_value(
            &mut state.fm_spectrum_axis,
            SpectrumAxis::EnergyEv,
            "Energy (eV)",
        );
        ui.selectable_value(
            &mut state.fm_spectrum_axis,
            SpectrumAxis::TofMicroseconds,
            "TOF (\u{03bc}s)",
        );
    });
    ui.add_space(8.0);

    forward_model::fm_spectrum_panel(ui, state);
    ui.add_space(12.0);

    forward_model::fm_resolution_card(ui, state);
    ui.add_space(8.0);

    forward_model::fm_isotopes_card(ui, state);
}

fn studio_detectability(ui: &mut egui::Ui, state: &mut AppState) {
    design::content_header(ui, "Detectability", "Trace element sensitivity analysis");

    ui.horizontal(|ui| {
        ui.add_enabled_ui(
            !state.is_fetching_detect_endf && !state.is_fetching_endf,
            |ui| {
                if ui.button("Copy matrix from Config").clicked() {
                    detectability::copy_config_to_detect_matrix(state);
                }
            },
        );
    });
    ui.add_space(4.0);

    let locked = state.is_fetching_detect_endf;
    detectability::detect_library_selector(ui, state, locked);
    ui.add_space(8.0);

    detectability::detect_matrix_card(ui, state, locked);
    ui.add_space(8.0);

    detectability::detect_trace_card(ui, state, locked);
    ui.add_space(8.0);

    detectability::detect_resolution_card(ui, state);
    ui.add_space(8.0);

    detectability::detect_advanced_config(ui, state);
    ui.add_space(8.0);

    detectability::detect_action_buttons(ui, state);
    ui.add_space(12.0);

    detectability::detect_results_panel(ui, state);
}

mod dock;
use dock::bottom_dock;

mod parameters;
use parameters::parameter_sidebar;

fn no_results_placeholder(ui: &mut egui::Ui) {
    let colors = ThemeColors::from_ctx(ui.ctx());
    ui.centered_and_justified(|ui| {
        ui.label(
            egui::RichText::new(
                "No results yet \u{2014} run spatial mapping in Guided mode,\nor use the Forward Model and Detectability tabs.",
            )
            .heading()
            .color(colors.fg3),
        );
    });
}
