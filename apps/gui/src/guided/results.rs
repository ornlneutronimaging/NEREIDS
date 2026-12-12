use super::{analyze, landing, result_widgets};
use crate::state::{AppState, Colormap};
use crate::widgets::{design, image_view};
use egui_plot::Line;

pub(crate) fn results_step(ui: &mut egui::Ui, state: &mut AppState) {
    if let Some(map) = &state.spatial_result
        && state.selected_pixel.is_none()
        && !map.converged_map.is_empty()
    {
        let (h, w) = map.converged_map.dim();
        state.selected_pixel = Some((h / 2, w / 2));
    }
    let exporting = state.results_tab == 3;
    if state
        .export_suggestion
        .as_ref()
        .is_some_and(|s| s.format != state.export_kind())
    {
        state.export_suggestion = None;
        state.export_status = None;
    }
    let disabled = if exporting && state.export_directory.is_none() {
        Some("Choose an export folder.")
    } else {
        None
    };
    let action = if !exporting {
        "Export".to_owned()
    } else if let Some(offer) = &state.export_suggestion {
        if offer.format.is_some() {
            format!("Export to {}/", offer.name)
        } else {
            format!("Export as {}", offer.name)
        }
    } else {
        "Export results".to_owned()
    };
    if super::title(ui, state, &action, disabled) {
        if exporting {
            result_widgets::run_export(state);
        } else {
            state.export_status = None;
            state.export_suggestion = None;
            state.results_tab = 3;
        }
    }
    ui.add_space(8.);
    super::changed_notice(ui, state);
    ui.horizontal_wrapped(|ui| {
        if state.pixel_fit_result.is_some() && state.spatial_result.is_some() {
            let map = state.map_cursor.is_some();
            if ui.selectable_label(!map, "Single fit").clicked() {
                state.map_cursor = None;
                state.results_tab = 0;
            }
            if ui.selectable_label(map, "Inspect map").clicked() {
                state.map_cursor = state.selected_pixel;
                state.results_tab = 0;
            }
        }
        for (idx, name) in ["Fit", "Residuals", "Provenance"].into_iter().enumerate() {
            ui.selectable_value(&mut state.results_tab, idx, name);
        }
        if state.spatial_result.is_some() {
            ui.selectable_value(&mut state.results_tab, 4, "Summary");
        }
        ui.separator();
        landing::tools(ui, state);
    });
    ui.separator();
    if state.results_tab == 3 {
        if exporting {
            export(ui, state);
        }
        return;
    }
    if state.results_tab == 4
        && let Some(map) = &state.spatial_result
    {
        result_widgets::summary_card(
            ui,
            map,
            state.uncertainty_is_estimated,
            state.counts_spatial.as_ref(),
        );
        return;
    }
    let mapped = state.inspecting_map();
    if state.results_tab == 2 {
        provenance(ui, state);
        return;
    }
    let compact = ui.ctx().content_rect().height() < 800.;
    if mapped && ui.available_width() >= 940. {
        ui.horizontal_top(|ui| {
            let width = (ui.available_width() * 0.36).min(540.);
            ui.allocate_ui_with_layout(
                egui::vec2(width, 480.),
                egui::Layout::top_down(egui::Align::Min),
                |ui| map_view(ui, state),
            );
            ui.vertical(|ui| details(ui, state, if compact { 260. } else { 390. }));
        });
    } else {
        if mapped {
            map_view(ui, state);
        }
        details(
            ui,
            state,
            if mapped {
                230.
            } else if compact {
                280.
            } else {
                340.
            },
        );
    }
}

fn details(ui: &mut egui::Ui, state: &mut AppState, height: f32) {
    if state.results_tab == 1 {
        let report = state
            .pixel_fit_result
            .as_ref()
            .filter(|_| !state.inspecting_map())
            .and_then(|f| f.report.clone())
            .or_else(|| {
                let (y, x) = state.display_pixel()?;
                analyze::map_pixel(state, y, x)
            });
        if let Some(report) = report {
            let residuals = report
                .counts
                .as_ref()
                .map_or(&report.residuals, |c| &c.sample_residuals);
            if let Some(rms) = residuals.rms {
                ui.label(format!("Root mean square residual   {rms:.4e}"));
            }
            let source = &report.provenance;
            let Some(energies) = nereids_analysis::energy_scale(source.geometry, false)
                .ok()
                .and_then(|scale| source.axis.energies(scale).ok())
            else {
                ui.label("Energy axis unavailable.");
                return;
            };
            debug_assert_eq!(energies.len(), residuals.values.len());
            if energies.len() != residuals.values.len() {
                ui.label("Residuals and energy bins have different lengths.");
                return;
            }
            let points: Vec<[f64; 2]> = energies
                .into_iter()
                .zip(&residuals.values)
                .filter_map(|(energy, v)| Some([energy, (*v)?]))
                .collect();
            if state.expert
                && let Some(max) = residuals.max_abs
            {
                ui.label(format!(
                    "Maximum absolute residual   {max:.4e}   ·   {} points",
                    points.len()
                ));
            }
            let zero = ui.visuals().weak_text_color();
            design::plot(ui, "residuals")
                .height(height)
                .x_axis_label("Energy (eV)")
                .y_axis_label("Residual")
                .show(ui, |plot| {
                    plot.hline(egui_plot::HLine::new("Zero", 0.).color(zero));
                    plot.line(Line::new("Residual", points));
                });
        } else {
            ui.label("Select a fitted pixel to view residuals.");
        }
        return;
    }
    analyze::spectrum_view(ui, state, height);
    if !state.inspecting_map()
        && let Some(single) = &state.pixel_fit_result
    {
        analyze::results::fit_results_panel(ui, state, single);
    } else {
        result_widgets::pixel_inspector(ui, state);
    }
}

fn provenance(ui: &mut egui::Ui, state: &AppState) {
    let provenance = state
        .pixel_fit_result
        .as_ref()
        .filter(|_| !state.inspecting_map())
        .and_then(|r| r.report.as_ref().map(|f| &f.provenance))
        .or_else(|| {
            state
                .spatial_result
                .as_ref()?
                .report
                .as_ref()
                .map(|m| &m.provenance)
        });
    let Some(p) = provenance else {
        ui.label("This project has no recorded fit settings.");
        return;
    };
    let settings = &p.settings;
    ui.heading(match settings.path {
        nereids_analysis::FitPath::Counts => "Raw counts fit",
        nereids_analysis::FitPath::Transmission => "Transmission fit",
    });
    if let Some(library) = &p.endf_library {
        ui.label(format!("Nuclear data library   {library}"));
    }
    ui.label(format!("Detected pixels excluded   {}", p.detected_count));
    if let Some(path) = p.geometry.flight_path_m {
        ui.label(format!("Flight path   {path} m"));
    }
    if let Some(origin) = p.geometry.time_zero_us {
        ui.label(format!("Time origin   {origin} µs"));
    }
    ui.label(format!(
        "Temperature   {} K",
        settings.spectrum.temperature.start()
    ));
    for g in &settings.spectrum.groups {
        ui.label(format!(
            "{}   {} atoms/barn",
            g.name,
            design::density(g.density.start())
        ));
    }
    if let Some((low, high)) = settings.spectrum.energy_range_ev {
        ui.label(format!("Fit window   {low} to {high} eV"));
    }
    if state.expert
        && let Ok(text) =
            serde_json::to_string_pretty(&(&p.settings, &p.geometry, &p.calibration, &p.exposure))
    {
        ui.monospace(text);
    }
}

fn map_view(ui: &mut egui::Ui, state: &mut AppState) {
    let Some(map) = state.spatial_result.as_ref() else {
        return;
    };
    let n = map.density_count();
    let mut labels = map.isotope_labels.clone();
    if map.temperature_plane().is_some() {
        labels.push("Temperature".into());
    }
    if map.report.is_some() {
        labels.push("Fit quality".into());
    }
    labels.push("Fit status".into());
    let mut index = state.map_display_isotope.min(labels.len() - 1);
    if index < n && map.density_plane(index, false).is_none() {
        index = labels.len() - 1;
    }
    design::field(ui, "Map", "", "", |ui| {
        egui::ComboBox::from_id_salt("map")
            .selected_text(&labels[index])
            .show_ui(ui, |ui| {
                for (i, name) in labels.iter().enumerate() {
                    if (i >= n || map.density_plane(i, false).is_some())
                        && ui.selectable_value(&mut index, i, name).clicked()
                    {
                        state.map_display_isotope = i;
                    }
                }
            })
            .response
    });
    let status = index == labels.len() - 1;
    let quality = map.report.is_some() && index == labels.len() - 2;
    let i = if quality { n + 1 } else { index };
    let data = if quality || status {
        Some(&map.chi_squared_map)
    } else if i < n {
        map.density_plane(i, false)
    } else {
        map.temperature_plane()
    };
    let Some(data) = data else {
        return;
    };
    let label = if status {
        "fit-status"
    } else if quality {
        "fit-quality"
    } else if i < n {
        labels[i].as_str()
    } else {
        "temperature"
    };
    let cmap = state
        .tile_display
        .get(i)
        .map_or(Colormap::Viridis, |tile| tile.colormap);
    ui.label(if status {
        "Fit status"
    } else if quality {
        if state.counts_spatial.is_some() {
            "Deviance per degree of freedom"
        } else {
            "Reduced chi-square"
        }
    } else if i < n {
        "Density (atoms/barn)"
    } else {
        "Temperature (K)"
    });
    let selected = state.display_pixel();
    ui.horizontal_top(|ui| {
        let height = if ui.ctx().content_rect().width() < 1100. {
            260.
        } else {
            360.
        };
        let size = ui
            .allocate_ui_with_layout(
                egui::vec2(ui.available_width() - 90., height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    let (pixel, rect) = image_view::show_colormapped_image_with_roi(
                        ui, data, label, cmap, map, selected, &map.rois,
                    );
                    if let Some(pixel) = pixel {
                        if state.pixel_fit_result.is_some() {
                            state.map_cursor = Some(pixel);
                        } else {
                            state.selected_pixel = Some(pixel);
                            state.selected_roi = None;
                        }
                    }
                    rect.height()
                },
            )
            .inner;
        if !status {
            result_widgets::draw_colorbar(ui, data, cmap, size);
        }
    });
    ui.horizontal_wrapped(|ui| {
        if status {
            let (r, g, b) = image_view::FITTED;
            ui.colored_label(egui::Color32::from_rgb(r, g, b), "■");
            ui.label("Fitted");
        }
        for ((r, g, b), label) in [
            (image_view::FAILED, "Failed"),
            (image_view::MASKED, "Masked"),
            (image_view::UNFITTED, "Unfitted"),
        ] {
            ui.colored_label(egui::Color32::from_rgb(r, g, b), "■");
            ui.label(label);
        }
    });
    if state.expert && !status {
        result_widgets::tile_toolbelt(
            ui,
            i,
            label,
            &mut state.tile_display,
            &mut state.file_dialogs,
        );
    }
    for warning in &map.warnings {
        ui.label(warning);
    }
}

fn export(ui: &mut egui::Ui, state: &mut AppState) {
    if let Some(status) = &state.export_status {
        ui.strong(status);
    }
    if !state.inspecting_map() {
        if state.export_status.is_none() {
            ui.label("Export the fit report, including uncertainties and settings, as fit.json.");
        }
    } else {
        design::field(ui, "Format", "", "", |ui| {
            let current_label = state.export_format.label();
            egui::ComboBox::from_id_salt("dock_export_format")
                .selected_text(current_label)
                .show_ui(ui, |ui| {
                    for fmt in crate::state::ExportFormat::ALL {
                        ui.selectable_value(&mut state.export_format, fmt, fmt.label());
                    }
                })
                .response
        });
    }
    if ui.button("Choose export folder").clicked() {
        state.file_dialogs.pick_folder(
            crate::file_dialog::DialogIntent::ExportDirectory,
            Default::default(),
        );
    }
    if let Some(dir) = &state.export_directory {
        ui.label(dir.display().to_string());
    }
}
