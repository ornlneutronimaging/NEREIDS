use super::{analyze, landing, result_widgets};
use crate::quantity as q;
use crate::state::{AppState, Colormap};
use crate::widgets::{design, image_view};

pub(crate) fn results_step(ui: &mut egui::Ui, state: &mut AppState) {
    if let Some(map) = &state.spatial_result
        && state.pixel_fit_result.is_none()
        && state.display_pixel().is_none()
        && !map.converged_map.is_empty()
    {
        let (h, w) = map.converged_map.dim();
        state.map_cursor = Some((h / 2, w / 2));
    }
    if state.results_tab == 4 && state.spatial_result.is_none() {
        state.results_tab = 0;
    }
    let format = state.export_kind();
    state.notices.active.retain(
        |n| !matches!(n.action, Some(crate::notice::Action::ExportAs(kind, _)) if kind != format),
    );
    let exporting = state.results_tab == 3;
    let disabled = if exporting {
        crate::jobs::blocked(state, crate::notice::Operation::Export).or_else(|| {
            state
                .export_directory
                .is_none()
                .then_some("Choose an export folder.")
        })
    } else {
        None
    };
    if super::title(
        ui,
        state,
        if exporting {
            "Export results"
        } else {
            "Export"
        },
        disabled,
    ) {
        if exporting {
            crate::jobs::start(
                state,
                crate::notice::Operation::Export,
                result_widgets::run_export,
            );
        } else {
            state.results_tab = 3;
        }
    }
    ui.add_space(8.);

    ui.horizontal_wrapped(|ui| {
        if state.pixel_fit_result.is_some() && state.spatial_result.is_some() {
            let mut map = state.map_cursor.is_some();
            design::field(ui, q::VIEW, "", "", |ui| {
                egui::ComboBox::from_id_salt("result_view")
                    .width(crate::theme::size(ui, 94.))
                    .selected_text(if map { q::MAP } else { q::SINGLE_FIT })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut map, false, q::SINGLE_FIT);
                        ui.selectable_value(&mut map, true, q::MAP);
                    })
                    .response
            });
            if map != state.map_cursor.is_some() {
                state.map_cursor = map.then_some(state.selected_pixel.unwrap_or((0, 0)));
                state.results_tab = 0;
            }
            ui.separator();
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
    if state.results_tab != 4
        && !state.inspecting_map()
        && let Some(single) = &state.pixel_fit_result
    {
        analyze::results::fitted_selection(ui, single);
    }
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
    if mapped && ui.available_width() >= crate::theme::size(ui, 940.) {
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
    use crate::notice::Operation::Inspect;
    if state.inspecting_map()
        && let Some((y, x)) = state.display_pixel()
        && state
            .spatial_result
            .as_ref()
            .is_some_and(|m| m.report.is_some() && m.has_fit((y, x)))
        && analyze::map_pixel(state, y, x).is_none()
    {
        let paused = state.paused.contains(&Inspect);
        if !paused && crate::jobs::blocked(state, Inspect).is_none() {
            crate::jobs::start(state, Inspect, move |s| {
                if let Err(e) = analyze::run::inspect(s, y, x) {
                    s.notices.analysis(Inspect, e);
                } else {
                    s.notices.info("Pixel ready".into());
                }
            });
        }
        if state.results_tab == 1 || state.normalized.is_none() {
            ui.label(format!("Pixel ({y}, {x})"));
        }
        ui.label(if paused {
            "Select the pixel again to retry inspection."
        } else if state.job.as_ref().is_some_and(|j| j.op == Inspect) {
            "Loading spectrum…"
        } else {
            "Waiting to load spectrum…"
        });
        if state.results_tab == 0 {
            ui.label("Current data only.");
            analyze::spectrum_view(ui, state, height);
            if paused
                && let Some(map) = state
                    .spatial_result
                    .as_ref()
                    .and_then(|m| m.report.as_ref())
            {
                let p = (y, x);
                let dof = map.degrees_of_freedom[p];
                let quality = q::quality(
                    map.provenance.settings.path == nereids_analysis::FitPath::Counts,
                    map.pixel_statistic(p).reduced(dof),
                    map.unweighted,
                );
                ui.label(format!("{quality} · {dof} degrees of freedom"));
                if let Some(message) = map.stop_messages.get(&(y * map.status.ncols() + x)) {
                    ui.label(message);
                } else if map.termination[p] == nereids_analysis::ROUNDOFF_CODE {
                    ui.label(nereids_analysis::ROUNDOFF);
                }
                for group in &map.provenance.settings.spectrum.groups {
                    if let Some(d) = map.estimate(nereids_analysis::EstimateRole::Density(group)) {
                        let flag = match d.bound[p] {
                            1 => "Lower limit",
                            2 => "Upper limit",
                            3 => "Fixed",
                            _ if d.determined[p] == 0 => "Undetermined",
                            _ => "Free",
                        };
                        ui.label(format!(
                            "{}   {} · {flag}",
                            group.name,
                            q::DENSITY.with_unit(d.value[p])
                        ));
                    }
                }
            }
        }
        return;
    }
    if state.inspecting_map()
        && let Some((y, x)) = state.display_pixel()
        && let Some(report) = analyze::map_pixel(state, y, x)
    {
        analyze::results::replay_warnings(ui, &report);
    }
    if state.results_tab == 1 {
        let report = state
            .pixel_fit_result
            .as_ref()
            .filter(|_| !state.inspecting_map())
            .and_then(|f| f.report.clone())
            .or_else(|| {
                if !state.inspecting_map() {
                    return None;
                }
                let (y, x) = state.display_pixel()?;
                analyze::map_pixel(state, y, x)
            });
        if let Some(report) = report {
            if state.inspecting_map() {
                ui.label(analyze::results::selection_name(&report.selection));
            }
            let raw = &report.residuals;
            let mut show_raw = ui.data(|d| {
                d.get_temp::<bool>(egui::Id::new("raw residuals"))
                    .unwrap_or_default()
            });
            if report.counts.is_none()
                && state.expert
                && ui.checkbox(&mut show_raw, "Raw residuals").changed()
            {
                ui.data_mut(|d| d.insert_temp(egui::Id::new("raw residuals"), show_raw));
            }
            let standardized = report.counts.is_none() && !(state.expert && show_raw);
            let residuals = if standardized {
                let Some(r) = &report.standardized_residuals else {
                    ui.label("Residual uncertainty is unavailable. Fit again or view raw residuals in Expert.");
                    return;
                };
                r
            } else {
                raw
            };
            if let Some(rms) = residuals.rms {
                ui.label(format!(
                    "Root mean square residual   {}",
                    q::NUMBER.value(rms)
                ));
            }
            let Ok(energies) = nereids_analysis::fitted_energies(&report) else {
                ui.label(q::AXIS_UNAVAILABLE);
                return;
            };
            if energies.len() != residuals.values.len() {
                ui.label(q::RESIDUAL_LENGTH);
                return;
            }
            let values: Vec<_> = residuals
                .values
                .iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect();
            let points: Vec<_> = energies
                .iter()
                .zip(&values)
                .filter_map(|(&x, &y)| nereids_analysis::plot_point(x, y))
                .collect();
            if state.expert
                && let Some(max) = residuals.max_abs
            {
                ui.label(format!(
                    "Maximum absolute residual   {}   ·   {} points",
                    q::NUMBER.value(max),
                    points.len()
                ));
            }
            let palette = crate::theme::ThemeColors::from_ctx(ui.ctx());
            let zero = palette.fg2;
            design::spectrum(ui, "Residuals plot", |ui, graph| {
                graph
                    .height(height)
                    .x_axis_label(q::ENERGY_AXIS)
                    .y_axis_label(if standardized {
                        "Standardized residual"
                    } else {
                        "Residual"
                    })
                    .show(ui, |plot| {
                        if standardized && !points.is_empty() {
                            let a = points[0][0];
                            let b = points[points.len() - 1][0];
                            plot.polygon(
                                egui_plot::Polygon::new(
                                    q::Series::Band.name(),
                                    vec![[a, -2.], [b, -2.], [b, 2.], [a, 2.]],
                                )
                                .fill_color(zero.gamma_multiply(0.14))
                                .stroke(egui::Stroke::new(1_f32, palette.border)),
                            );
                        }
                        plot.add(design::Pattern(
                            egui_plot::HLine::new(q::Series::Zero.name(), 0.).color(zero),
                            q::Series::Zero.style(),
                        ));
                        for line in design::build_fit_lines(
                            palette.accent,
                            &energies,
                            &values,
                            1.,
                            q::Series::Residual,
                        ) {
                            plot.add(line);
                        }
                    })
            });
        } else {
            ui.label(if state.inspecting_map() {
                "Select a fitted pixel to view residuals."
            } else {
                "Residuals unavailable for this fit."
            });
        }
        return;
    }
    analyze::spectrum_view(ui, state, height);
    if !state.inspecting_map()
        && let Some(single) = &state.pixel_fit_result
    {
        for warning in &single.warnings {
            crate::guided::warning_label(ui, warning);
        }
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
        .and_then(|r| {
            r.report
                .as_ref()
                .map(|f| (&f.provenance, f.grid.max_pre_origin_fraction))
        })
        .or_else(|| {
            if !state.inspecting_map() {
                return None;
            }
            state.spatial_result.as_ref()?.report.as_ref().map(|m| {
                (
                    &m.provenance,
                    m.max_pre_origin_fraction
                        .as_ref()
                        .and_then(|a| a.iter().copied().filter(|v| v.is_finite()).reduce(f64::max)),
                )
            })
        });
    let Some((p, omitted)) = provenance else {
        ui.label("This project has no recorded fit settings.");
        return;
    };
    let settings = &p.settings;
    ui.heading(format!(
        "{} fit",
        match settings.path {
            nereids_analysis::FitPath::Counts => q::COUNTS,
            nereids_analysis::FitPath::Transmission => q::TRANSMISSION,
        }
    ));
    if !p.library_spread_assessed {
        ui.label("Spread between evaluation libraries was not assessed.");
    }
    for member in &p.evaluations {
        let e = &member.evaluation;
        let source = e
            .library
            .clone()
            .unwrap_or_else(|| format!("{:?}", e.source));
        ui.label(format!("{}   {source}", member.isotope))
            .on_hover_text(e.sha256.as_deref().unwrap_or("No input digest recorded"));
    }
    if let Some(v) = omitted {
        ui.label(format!("Maximum omitted pulse fraction   {v:.6e}"));
    }
    if p.axis.unit == nereids_io::spectrum::SpectrumUnit::EnergyEv {
        ui.label(format!(
            "File geometry · {}",
            crate::notice::geometry(p.geometry)
        ));
    } else if p.calibration.is_none() {
        ui.label(format!(
            "Input geometry · {}",
            crate::notice::geometry(p.geometry)
        ));
    }
    if let Some(c) = &p.calibration {
        ui.label(format!(
            "Calibrated · {}",
            crate::notice::geometry(nereids_analysis::Geometry {
                flight_path_m: Some(c.flight_path_m),
                time_zero_us: Some(c.time_zero_us)
            })
        ));
    }
    ui.label("Starting values");
    if let Some(t) = settings.spectrum.temperature {
        ui.label(format!(
            "{}   {}",
            q::TEMPERATURE.name,
            q::TEMPERATURE.with_unit(t.start())
        ));
    }
    for group in &settings.spectrum.groups {
        ui.label(format!(
            "{}   {}",
            group.name,
            q::DENSITY.with_unit(group.density.start())
        ));
    }
    if let Some((low, high)) = settings.spectrum.energy_range_ev {
        ui.label(format!(
            "Fit window   {} to {}",
            q::ENERGY.value(low),
            q::ENERGY.with_unit(high)
        ));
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
        labels.push(q::TEMPERATURE.name.into());
    }
    if map.report.is_some() {
        labels.push(q::QUALITY.name.into());
    }
    labels.push("Fit status".into());
    let mut index = state.map_display_isotope.min(labels.len() - 1);
    if index < n && map.density_plane(index, false).is_none() {
        index = labels.len() - 1;
    }
    design::field(ui, q::MAP, "", "", |ui| {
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
    let quantity = if quality {
        q::QUALITY
    } else if i < n {
        q::DENSITY
    } else {
        q::TEMPERATURE
    };
    if status {
        ui.label("Fit status");
    } else if quality {
        ui.label(q::metric(
            state.counts_spatial.is_some(),
            map.unweighted(state.uncertainty_is_estimated),
        ));
    } else {
        ui.label(quantity.heading());
    }
    let selected = state.display_pixel();
    ui.horizontal_top(|ui| {
        let height = if ui.ctx().content_rect().width() < 1100. {
            260.
        } else {
            360.
        };
        let size = ui
            .allocate_ui_with_layout(
                egui::vec2(ui.available_width() - crate::theme::size(ui, 90.), height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    let (pixel, rect) = image_view::show_colormapped_image_with_roi(
                        ui, data, label, cmap, map, selected, &map.rois,
                    );
                    if let Some(pixel) = pixel {
                        state.paused.remove(&crate::notice::Operation::Inspect);
                        state.map_cursor = Some(pixel);
                        if state.pixel_fit_result.is_none() {
                            state.selected_pixel = Some(pixel);
                            state.selected_roi = None;
                        }
                    }
                    rect.height()
                },
            )
            .inner;
        if !status {
            result_widgets::draw_colorbar(quantity, ui, data, cmap, size);
        }
    });
    ui.horizontal_wrapped(|ui| {
        if status {
            let (r, g, b) = image_view::FITTED;
            crate::theme::swatch(ui, (r, g, b));
            ui.label("Fitted");
        }
        for ((r, g, b), label) in [
            (image_view::FAILED, "Failed"),
            (image_view::MASKED, "Masked"),
            (image_view::UNFITTED, "Unfitted"),
        ] {
            crate::theme::swatch(ui, (r, g, b));
            ui.label(label);
        }
    });
    if state.expert && !status {
        let reason = crate::jobs::blocked(state, crate::notice::Operation::Export);
        result_widgets::tile_toolbelt(
            ui,
            i,
            label,
            &mut state.tile_display,
            &mut state.file_dialogs,
            reason,
        );
    }
    for warning in &map.warnings {
        crate::guided::warning_label(ui, warning);
    }
}

fn export(ui: &mut egui::Ui, state: &mut AppState) {
    if super::normalize::exposure_hint(state).is_none()
        && let Some(reason) = crate::edits::stale(state)
    {
        ui.strong(format!(
            "{reason} changed. Export uses the settings saved with this fit."
        ));
    }
    if !state.inspecting_map() {
        ui.label("Export the fit report, including uncertainties and settings, as fit.json.");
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
