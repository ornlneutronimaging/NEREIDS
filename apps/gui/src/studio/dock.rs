use super::*;

pub(super) fn bottom_dock(ui: &mut egui::Ui, state: &mut AppState) {
    let colors = ThemeColors::from_ctx(ui.ctx());
    egui::Panel::bottom("studio_dock")
        .resizable(true)
        .default_size(200.0)
        .min_size(140.0)
        .max_size(400.0)
        .frame(
            egui::Frame::NONE
                .fill(colors.bg)
                .inner_margin(egui::Margin::symmetric(12, 8))
                .stroke(egui::Stroke::new(1.0_f32, colors.border)),
        )
        .show_inside(ui, |ui| {
            let labels = &["Isotopes", "Residuals", "Provenance", "Export"];
            design::underline_tabs(ui, labels, &mut state.studio_dock_tab);
            ui.add_space(4.0);

            egui::ScrollArea::vertical().show(ui, |ui| match state.studio_dock_tab {
                0 => dock_isotopes(ui, state),
                1 => dock_residuals(ui, state),
                2 => dock_provenance(ui, state),
                3 => dock_export(ui, state),
                _ => {}
            });
        });
}

/// Isotopes table (read-only reference view; editing is in the left sidebar).
fn dock_isotopes(ui: &mut egui::Ui, state: &AppState) {
    if state.isotope_entries.is_empty() && state.isotope_groups.is_empty() {
        ui.label(
            egui::RichText::new(
                "No isotopes configured. Add isotopes in Guided \u{2192} Configure.",
            )
            .small()
            .color(ThemeColors::from_ctx(ui.ctx()).fg3),
        );
        return;
    }

    ui.label(
        egui::RichText::new(
            "Read-only reference \u{2014} edit densities in the sidebar Isotopes card.",
        )
        .small()
        .color(ThemeColors::from_ctx(ui.ctx()).fg3),
    );
    ui.add_space(4.0);

    egui::Grid::new("dock_isotope_grid")
        .num_columns(6)
        .spacing([12.0, 4.0])
        .striped(true)
        .show(ui, |ui| {
            ui.label(egui::RichText::new("On").small().strong());
            ui.label(egui::RichText::new("Symbol").small().strong());
            ui.label(egui::RichText::new("Z").small().strong());
            ui.label(egui::RichText::new("A").small().strong());
            ui.label(egui::RichText::new("Density").small().strong());
            ui.label(egui::RichText::new("ENDF").small().strong());
            ui.end_row();

            for entry in &state.isotope_entries {
                let icon = if entry.enabled {
                    "\u{2611}"
                } else {
                    "\u{2610}"
                };
                ui.label(egui::RichText::new(icon).small());

                ui.horizontal(|ui| {
                    let dot_color = design::isotope_dot_color(&entry.symbol);
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                    ui.painter().circle_filled(rect.center(), 3.0, dot_color);
                    ui.label(egui::RichText::new(&entry.symbol).small());
                });

                ui.label(egui::RichText::new(entry.z.to_string()).small());
                ui.label(egui::RichText::new(entry.a.to_string()).small());
                ui.label(egui::RichText::new(format!("{:.4e}", entry.initial_density)).small());

                let (badge_text, badge_variant) = match entry.endf_status {
                    EndfStatus::Pending => ("Pending", design::BadgeVariant::Orange),
                    EndfStatus::Fetching => ("...", design::BadgeVariant::Orange),
                    EndfStatus::Loaded => ("OK", design::BadgeVariant::Green),
                    EndfStatus::Failed => ("ERR", design::BadgeVariant::Red),
                };
                design::badge(ui, badge_text, badge_variant);

                ui.end_row();
            }
        });

    if !state.isotope_groups.is_empty() {
        ui.add_space(8.0);
        ui.label(egui::RichText::new("Groups").small().strong());
        ui.add_space(4.0);

        egui::Grid::new("dock_group_grid")
            .num_columns(4)
            .spacing([12.0, 4.0])
            .striped(true)
            .show(ui, |ui| {
                ui.label(egui::RichText::new("On").small().strong());
                ui.label(egui::RichText::new("Name").small().strong());
                ui.label(egui::RichText::new("Density").small().strong());
                ui.label(egui::RichText::new("ENDF").small().strong());
                ui.end_row();

                for group in &state.isotope_groups {
                    let icon = if group.enabled {
                        "\u{2611}"
                    } else {
                        "\u{2610}"
                    };
                    ui.label(egui::RichText::new(icon).small());

                    ui.horizontal(|ui| {
                        let dot_color = design::isotope_dot_color(&group.name);
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                        ui.painter().circle_filled(rect.center(), 3.0, dot_color);
                        ui.label(egui::RichText::new(&group.name).small());
                    });

                    ui.label(egui::RichText::new(format!("{:.4e}", group.initial_density)).small());

                    let status = group.overall_status();
                    let (badge_text, badge_variant) = match status {
                        EndfStatus::Pending => ("Pending", design::BadgeVariant::Orange),
                        EndfStatus::Fetching => ("...", design::BadgeVariant::Orange),
                        EndfStatus::Loaded => ("OK", design::BadgeVariant::Green),
                        EndfStatus::Failed => ("ERR", design::BadgeVariant::Red),
                    };
                    design::badge(ui, badge_text, badge_variant);

                    ui.end_row();
                }
            });
    }
}

/// Show the selected pixel residuals and statistics.
fn dock_residuals(ui: &mut egui::Ui, state: &mut AppState) {
    let colors = ThemeColors::from_ctx(ui.ctx());

    let (py, px) = match state.selected_pixel {
        Some(p) => p,
        None => {
            ui.label(
                egui::RichText::new(
                    "Click a pixel in the density map to view residuals for that fit.",
                )
                .small()
                .color(colors.fg3),
            );
            return;
        }
    };

    let counts = state.counts_pixel.as_ref().or_else(|| {
        state
            .counts_spatial
            .as_ref()?
            .get((py, px))?
            .as_ref()?
            .as_ref()
            .ok()
    });
    if let Some(fit) = counts {
        let Some(sample) = state.sample_data.as_ref() else {
            return;
        };
        let observed = state
            .counts_pixel
            .as_ref()
            .and(state.counts_observed.as_ref());
        let points: egui_plot::PlotPoints = fit
            .expected_sample
            .iter()
            .enumerate()
            .filter_map(|(k, mu)| {
                let y = match observed {
                    Some(d) if d.excluded.as_ref().is_some_and(|mask| mask[k]) => return None,
                    Some(d) => d.sample[k] as f64,
                    None => *sample.get((k, py, px))?,
                };
                Some([k as f64, y - mu])
            })
            .collect();
        ui.label(format!(
            "Half deviance {:.4}, {} degrees of freedom",
            fit.half_deviance, fit.degrees_of_freedom
        ));
        egui_plot::Plot::new("counts_residuals")
            .x_axis_label("Detector bin")
            .y_axis_label("Sample counts − expected")
            .show(ui, |plot| {
                plot.line(egui_plot::Line::new("Residual", points))
            });
        return;
    }
    let pixel_info = extract_pixel_fit_info(state, py, px);
    let (densities, effective_temp, chi2_r, converged) = match pixel_info {
        Some(info) => info,
        None => {
            ui.label(
                egui::RichText::new("No fit data for this pixel.")
                    .small()
                    .color(colors.fg3),
            );
            return;
        }
    };

    if !converged {
        ui.label(
            egui::RichText::new("Fit did not converge \u{2014} no residuals to display.")
                .small()
                .color(colors.fg3),
        );
        return;
    }

    let cache_valid = state.residuals_cache.as_ref().is_some_and(|c| {
        c.fit_gen == state.fit_result_gen
            && c.pixel == (py, px)
            && c.resolution_enabled == state.resolution_enabled
            && c.resolution_mode == state.resolution_mode
            && c.flight_path_m == state.beamline.flight_path_m
            && c.temperature_k == effective_temp
    });

    if !cache_valid {
        let new_cache = build_residuals_cache(state, (py, px), &densities, effective_temp, chi2_r);
        state.residuals_cache = new_cache;
    }

    let cache = match &state.residuals_cache {
        Some(c) => c,
        None => {
            ui.label(
                egui::RichText::new(
                    "Could not compute residuals (missing data or isotope mismatch).",
                )
                .small()
                .color(colors.fg3),
            );
            return;
        }
    };

    design::stat_row(
        ui,
        &[
            (&format!("{:.2e}", cache.rms), "RMS"),
            (&format!("{:.2e}", cache.max_abs), "Max |r|"),
            (&cache.n_points.to_string(), "Points"),
            (
                &if state.uncertainty_is_estimated {
                    format!("{:.4}~", cache.chi2_r)
                } else {
                    format!("{:.4}", cache.chi2_r)
                },
                "\u{03c7}\u{00b2}_r",
            ),
        ],
    );
    ui.add_space(4.0);

    let plot_height = ui.available_height().clamp(100.0, 250.0);
    let res_points: egui_plot::PlotPoints = cache.residuals.iter().map(|&(e, r)| [e, r]).collect();
    egui_plot::Plot::new("dock_residuals_plot")
        .height(plot_height)
        .x_axis_label("Energy (eV)")
        .y_axis_label("Residual")
        .show(ui, |plot_ui| {
            plot_ui.line(
                egui_plot::Line::new("Residual", res_points)
                    .color(egui::Color32::from_rgb(100, 160, 255)),
            );
            plot_ui.hline(
                egui_plot::HLine::new("zero", 0.0)
                    .color(egui::Color32::from_rgba_premultiplied(150, 150, 150, 80))
                    .style(egui_plot::LineStyle::dashed_loose()),
            );
        });
}

/// Extract per-pixel fit info from `pixel_fit_result` or `spatial_result`.
///
/// Returns `(densities, effective_temperature, chi2_r, converged)`.
fn extract_pixel_fit_info(
    state: &AppState,
    py: usize,
    px: usize,
) -> Option<(Vec<f64>, f64, f64, bool)> {
    if let Some(ref result) = state.pixel_fit_result {
        let temp = result.temperature_k.unwrap_or(state.temperature_k);
        return Some((
            result.densities.clone(),
            temp,
            result.reduced_chi_squared,
            result.converged,
        ));
    }

    let sr = state.spatial_result.as_ref()?;
    if py >= sr.converged_map.nrows() || px >= sr.converged_map.ncols() {
        return None;
    }
    let n_isotopes = sr.density_maps.len();
    if n_isotopes == 0 {
        return None;
    }
    let densities: Vec<f64> = (0..n_isotopes)
        .map(|i| sr.density_maps[i][[py, px]])
        .collect();
    let temp = sr
        .temperature_map
        .as_ref()
        .map_or(state.temperature_k, |m| m[[py, px]]);
    let chi2_r = sr.chi_squared_map[[py, px]];
    let converged = sr.converged_map[[py, px]];
    Some((densities, temp, chi2_r, converged))
}

/// Compute residuals against the selected fitted spectrum.
///
/// Returns `None` if any prerequisite is missing (no energies, etc.).
fn build_residuals_cache(
    state: &AppState,
    pixel: (usize, usize),
    _densities: &[f64],
    temperature_k: f64,
    chi2_r: f64,
) -> Option<crate::state::CachedResiduals> {
    let energies = state.energies.as_ref()?;
    let norm = state.normalized.as_ref()?;
    let (py, px) = pixel;

    let shape = norm.transmission.shape();
    let n_tof = shape[0];
    if py >= shape[1] || px >= shape[2] {
        return None;
    }

    let fit = crate::guided::analyze::selected_pixel_fit_result_for_overlay(state, py, px)?;
    let fitted = crate::transmission::fitted_spectrum(state, &fit, energies)?;
    let n_plot = n_tof.min(energies.len()).min(fitted.len());
    if n_plot == 0 {
        return None;
    }

    let mut residuals = Vec::with_capacity(n_plot);
    let mut sum_sq = 0.0;
    let mut max_abs = 0.0f64;
    for i in 0..n_plot {
        let meas = norm.transmission[[i, py, px]];
        let res = meas - fitted[i];
        if res.is_finite() {
            residuals.push((energies[i], res));
            sum_sq += res * res;
            max_abs = max_abs.max(res.abs());
        }
    }
    let n_points = residuals.len();
    let rms = if n_points > 0 {
        (sum_sq / n_points as f64).sqrt()
    } else {
        0.0
    };

    Some(crate::state::CachedResiduals {
        fit_gen: state.fit_result_gen,
        pixel,
        resolution_enabled: state.resolution_enabled,
        resolution_mode: state.resolution_mode.clone(),
        flight_path_m: state.beamline.flight_path_m,
        temperature_k,
        chi2_r,
        residuals,
        rms,
        max_abs,
        n_points,
    })
}

/// Provenance log (flat list, no collapsing header).
fn dock_provenance(ui: &mut egui::Ui, state: &AppState) {
    if state.provenance_log.is_empty() {
        ui.label(
            egui::RichText::new("No events recorded yet.")
                .small()
                .color(ThemeColors::from_ctx(ui.ctx()).fg3),
        );
        return;
    }

    for event in state.provenance_log.iter().rev() {
        ui.horizontal(|ui| {
            let ts = event.formatted_timestamp();
            let time_str = ts.get(11..19).unwrap_or("??:??:??");
            ui.label(egui::RichText::new(time_str).small().monospace());

            let kind_color = match event.kind {
                crate::state::ProvenanceEventKind::DataLoaded => crate::theme::semantic::YELLOW,
                crate::state::ProvenanceEventKind::ConfigChanged => crate::theme::semantic::ORANGE,
                crate::state::ProvenanceEventKind::Normalized => crate::theme::semantic::GREEN,
                crate::state::ProvenanceEventKind::AnalysisRun => crate::theme::semantic::ORANGE,
                crate::state::ProvenanceEventKind::Exported => crate::theme::semantic::GREEN,
                crate::state::ProvenanceEventKind::ProjectSaved => crate::theme::semantic::GREEN,
                crate::state::ProvenanceEventKind::ProjectLoaded => crate::theme::semantic::GREEN,
            };
            ui.label(
                egui::RichText::new(format!("{:?}", event.kind))
                    .small()
                    .color(kind_color),
            );
            ui.label(egui::RichText::new(&event.message).small());
        });
    }
}

/// Export panel — flat layout without card wrapper to fit in the dock.
fn dock_export(ui: &mut egui::Ui, state: &mut AppState) {
    use crate::state::ExportFormat;

    ui.horizontal(|ui| {
        ui.label("Format:");
        let current_label = state.export_format.label();
        egui::ComboBox::from_id_salt("dock_export_format")
            .selected_text(current_label)
            .show_ui(ui, |ui| {
                for fmt in ExportFormat::ALL {
                    ui.selectable_value(&mut state.export_format, fmt, fmt.label());
                }
            });
    });

    ui.horizontal(|ui| {
        ui.label("Directory:");
        let dir_label = state
            .export_directory
            .as_ref()
            .map_or("(not set)".to_string(), |p| p.display().to_string());
        ui.label(egui::RichText::new(dir_label).monospace().small());

        if ui.button("Browse\u{2026}").clicked() {
            state.file_dialogs.pick_folder(
                crate::file_dialog::DialogIntent::ExportDirectory,
                Default::default(),
            );
        }
    });

    ui.add_space(4.0);

    let can_export = state.spatial_result.is_some() && state.export_directory.is_some();
    if ui
        .add_enabled(can_export, egui::Button::new("Export Results"))
        .clicked()
    {
        result_widgets::run_export(state);
    }

    if let Some(ref status) = state.export_status {
        let color = if status.starts_with("Error") {
            crate::theme::semantic::RED
        } else {
            crate::theme::semantic::GREEN
        };
        ui.label(egui::RichText::new(status.as_str()).small().color(color));
    }
}
