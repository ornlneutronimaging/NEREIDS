use super::*;
use crate::quantity as q;
pub(crate) use spectrum::selection_name;
pub(crate) fn fitted_selection(ui: &mut egui::Ui, fit: &SpectrumDisplay) {
    if let Some(report) = &fit.report {
        ui.strong(format!("Fitted · {}", selection_name(&report.selection)));
    } else {
        ui.label("Stored selection unavailable.");
    }
}

pub(crate) fn replay_warnings(ui: &mut egui::Ui, report: &nereids_analysis::FitReport) {
    for warning in &report.provenance.warnings {
        crate::guided::warning_label(ui, warning);
    }
}

fn has_fit_details(state: &AppState) -> bool {
    if state.pixel_fit_result.is_some() || state.last_fit_feedback.is_some() {
        return true;
    }

    let Some((y, x)) = state.selected_pixel else {
        return false;
    };
    state
        .spatial_result
        .as_ref()
        .is_some_and(|r| r.has_fit((y, x)))
}

pub(super) fn fit_info_button(ui: &mut egui::Ui, state: &mut AppState) {
    let enabled = has_fit_details(state);
    let response = crate::theme::control(
        ui,
        enabled,
        egui::Button::new(egui::RichText::new("Fit details").strong()).small(),
    );
    if response.clicked() {
        state.show_analyze_fit_info = true;
    }
    response.on_hover_text(if enabled {
        "Show fit details"
    } else {
        "Run a fit to enable fit details"
    });
}

pub(super) fn fit_info_drawer(ctx: &egui::Context, state: &mut AppState) {
    if !has_fit_details(state) {
        state.show_analyze_fit_info = false;
        return;
    }
    if !state.show_analyze_fit_info {
        return;
    }

    let mut open = state.show_analyze_fit_info;
    egui::Window::new("Fit Details")
        .default_width(360.0)
        .default_height(420.0)
        .resizable(true)
        .collapsible(false)
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-24.0, 96.0))
        .show(ctx, |ui| {
            open = !crate::widgets::design::dialog_close(ui);
            egui::ScrollArea::vertical()
                .id_salt("analyze_fit_details_drawer")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    fit_feedback_panel(ui, state);

                    let selected_fit = state.pixel_fit_result.clone().or_else(|| {
                        let (y, x) = state.display_pixel()?;
                        selected_pixel_fit_result_for_overlay(state, y, x)
                    });
                    if let Some(ref result) = selected_fit {
                        ui.add_space(8.0);
                        ui.separator();
                        if state.pixel_fit_result.is_none()
                            && let Some((y, x)) = state.display_pixel()
                        {
                            ui.strong(format!("Fitted · Pixel ({y}, {x})"));
                            if let Some(report) = &result.report {
                                replay_warnings(ui, report);
                            }
                        } else {
                            fitted_selection(ui, result);
                        }
                        ui.add_space(4.0);
                        fit_results_panel(ui, state, result);
                    }

                    convergence_summary(ui, state);
                });
        });
    state.show_analyze_fit_info = open;
}

/// Select isotope tracks displayed below the spectrum.
pub(super) fn isotope_track_picker(ctx: &egui::Context, state: &mut AppState) {
    if !state.show_isotope_track_picker {
        return;
    }

    struct PickerRow {
        z: u32,
        a: u32,
        label: String,
        color: egui::Color32,
    }
    let palette = crate::theme::ThemeColors::from_ctx(ctx);
    let mut entries: Vec<PickerRow> = Vec::new();
    for entry in &state.isotope_entries {
        if entry.enabled && entry.resonance_data.is_some() {
            entries.push(PickerRow {
                z: entry.z,
                a: entry.a,
                label: isotope_track_label(&entry.symbol, entry.a),
                color: palette.series(crate::theme::ordinal(ctx, entry.z, entry.a)),
            });
        }
    }

    for group in &state.isotope_groups {
        if group.enabled && group.overall_status() == EndfStatus::Loaded {
            for member in &group.members {
                if member.resonance_data.is_some() {
                    entries.push(PickerRow {
                        z: member.z,
                        a: member.a,
                        label: isotope_track_label(&member.symbol, member.a),
                        color: palette.series(crate::theme::ordinal(ctx, member.z, member.a)),
                    });
                }
            }
        }
    }

    if entries.is_empty() {
        state.show_isotope_track_picker = false;
        return;
    }

    let mut open = state.show_isotope_track_picker;
    egui::Window::new(q::MARKERS)
        .default_width(280.0)
        .default_height(320.0)
        .resizable(true)
        .collapsible(false)
        .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-24.0, -120.0))
        .show(ctx, |ui| {
            open = !crate::widgets::design::dialog_close(ui);
            ui.label(egui::RichText::new(q::MARKERS).small());
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.small_button("Show all").clicked() {
                    state.hidden_isotope_tracks.clear();
                }
                if ui.small_button("Hide all").clicked() {
                    state.hidden_isotope_tracks = entries.iter().map(|r| (r.z, r.a)).collect();
                }
            });
            ui.separator();
            egui::ScrollArea::vertical()
                .id_salt("analyze_track_picker")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for row in &entries {
                        let key = (row.z, row.a);
                        let mut visible = !state.hidden_isotope_tracks.contains(&key);
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut visible, &row.label).changed() {
                                if visible {
                                    state.hidden_isotope_tracks.remove(&key);
                                } else {
                                    state.hidden_isotope_tracks.insert(key);
                                }
                            }

                            let (rect, _) = ui
                                .allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                            ui.painter().circle_filled(rect.center(), 4.0, row.color);
                        });
                    }
                });
        });
    state.show_isotope_track_picker = open;
}

fn fit_feedback_panel(ui: &mut egui::Ui, state: &AppState) {
    let Some(ref fb) = state.last_fit_feedback else {
        return;
    };

    let c = crate::theme::ThemeColors::from_ctx(ui.ctx());
    let bg_color = c.bg3;
    let (status, color) = if matches!(
        fb.summary.as_str(),
        nereids_analysis::ROUNDOFF | nereids_analysis::SEARCH_STOP
    ) {
        (fb.summary.as_str(), c.warning)
    } else if fb.success {
        ("Converged", c.success)
    } else {
        ("Did not converge", c.error)
    };
    egui::Frame::default()
        .fill(bg_color)
        .corner_radius(4.0)
        .inner_margin(6.0)
        .show(ui, |ui| {
            ui.label(egui::RichText::new(status).color(color).strong());
            if fb.summary != status {
                ui.label(&fb.summary);
            }
            for (symbol, density) in &fb.densities {
                ui.label(format!("{symbol}: {}", q::DENSITY.with_unit(*density)));
            }
            if let Some(t) = fb.temperature_k {
                ui.label(format!(
                    "{} {}",
                    q::TEMPERATURE.name,
                    q::TEMPERATURE.with_unit(t)
                ));
            }

            for w in &fb.warnings {
                ui.label(
                    egui::RichText::new(format!("\u{26A0} {w}"))
                        .color(crate::theme::ThemeColors::from_ctx(ui.ctx()).warning)
                        .size(crate::theme::size(ui, 11.0)),
                );
            }
        });
}

/// Small convergence map + summary, shown in the controls column after spatial map.
fn convergence_summary(ui: &mut egui::Ui, state: &AppState) {
    let result = match state.spatial_result {
        Some(ref r) => r,
        None => return,
    };

    ui.add_space(12.0);
    ui.label(egui::RichText::new("Convergence").strong());
    if result.partial() {
        ui.label(crate::state::MAP_CANCELLED);
    }
    ui.label(
        egui::RichText::new(format!(
            "{}/{} converged",
            result.n_converged, result.n_total
        ))
        .size(crate::theme::size(ui, 11.0)),
    );

    for w in &result.warnings {
        ui.label(
            egui::RichText::new(format!("\u{26A0} {w}"))
                .color(crate::theme::ThemeColors::from_ctx(ui.ctx()).warning)
                .size(crate::theme::size(ui, 11.0)),
        );
    }
}

pub(crate) fn fit_results_panel(ui: &mut egui::Ui, state: &AppState, result: &SpectrumDisplay) {
    use nereids_analysis::{Bound, CountSensitivity, EstimateRole};
    let report = result.report.as_deref();
    ui.horizontal_wrapped(|ui| {
        let (label, color) = crate::guided::result_widgets::fit_status(ui, result);
        let mark = if label == "Converged" { "✓" } else { "⚠" };
        ui.label(
            egui::RichText::new(format!("{mark} {label}"))
                .color(color)
                .strong(),
        );
        ui.separator();
        if let Some(report) = report {
            ui.label(crate::guided::result_widgets::quality(report));
        } else {
            ui.label(q::quality(
                false,
                Some(result.reduced_chi_squared),
                state.uncertainty_is_estimated
                    && state.counts_spatial.is_none()
                    && state.fit_input != FitInput::RawCounts,
            ));
        }
    });
    ui.add_space(6.);
    let sensitivity = report.and_then(|r| r.counts.as_ref()?.sensitivity.as_ref());
    if let Some(s) = sensitivity {
        ui.label(&s.note);
    }
    let heading = if report.is_some_and(|r| r.counts.is_some()) {
        "Value ± Poisson SE"
    } else {
        "Value ± error"
    };
    egui::Grid::new("fit_parameters")
        .num_columns(5)
        .striped(true)
        .spacing([20., 6.])
        .show(ui, |ui| {
            for header in ["Quantity", heading, "Unit", "Setting", "At bound"] {
                ui.strong(header);
            }
            ui.end_row();
            if let Some(report) = report {
                let groups = &report.provenance.settings.spectrum.groups;
                let show_free = state.expert
                    || (sensitivity.is_some()
                        && report
                            .estimates
                            .iter()
                            .filter(|e| e.bound != Bound::Fixed)
                            .count()
                            == 1);
                for (i, e) in report.estimates.iter().enumerate() {
                    let group = groups
                        .iter()
                        .find(|g| EstimateRole::Density(g).name() == e.name);
                    let (name, unit) = if let Some(g) = group {
                        (g.name.as_str(), q::DENSITY.unit)
                    } else if e.name == EstimateRole::Temperature.name() {
                        (q::TEMPERATURE.name, q::TEMPERATURE.unit)
                    } else if e.name == EstimateRole::TimeOrigin.name() && e.bound != Bound::Fixed {
                        (q::ORIGIN.name, q::ORIGIN.unit)
                    } else if e.name == EstimateRole::FlightPath.name() {
                        if result.energy_scale_flight_path_m.is_none()
                            || (e.bound == Bound::Fixed && !state.expert)
                        {
                            continue;
                        }
                        (q::PATH.name, q::PATH.unit)
                    } else if e.bound != Bound::Fixed
                        && let Some(&pair) = nereids_analysis::calibration::MODERATOR_UNITS
                            .iter()
                            .find(|(name, _)| e.name == *name)
                    {
                        pair
                    } else if show_free && e.bound != Bound::Fixed {
                        (e.name.as_str(), "")
                    } else {
                        continue;
                    };
                    let quantity = q::for_unit(unit);
                    let fixed = e.bound == Bound::Fixed;
                    let target = sensitivity
                        .and_then(|s| s.targets.get(i))
                        .filter(|_| !fixed);
                    let value = if fixed {
                        quantity.value(e.value)
                    } else {
                        quantity.estimate_with_robust(
                            e.value,
                            e.standard_error,
                            target.and_then(|t| t.robust_se),
                        )
                    };
                    ui.label(name);
                    if let Some(t) = target {
                        ui.vertical(|ui| {
                            ui.add(
                                egui::Label::new(egui::RichText::new(value).monospace()).extend(),
                            );
                            if t.robust_se.is_none()
                                && let Some(reason) = &t.reason
                            {
                                ui.label(reason);
                            }
                            if let Some(n) = t.effective_bins {
                                if n >= 9.95 && !CountSensitivity::enough_bins(n) {
                                    ui.label("Effective bins <10");
                                } else {
                                    ui.label(format!("Effective bins {n:.1}"));
                                }
                            }
                        });
                    } else {
                        ui.monospace(value);
                    }
                    ui.label(unit);
                    ui.label(if report.undetermined.contains(&e.name) {
                        "Undetermined"
                    } else if fixed {
                        "Fixed"
                    } else {
                        "Free"
                    });
                    ui.label(match e.bound {
                        Bound::Lower => "Lower",
                        Bound::Upper => "Upper",
                        _ => "—",
                    });
                    ui.end_row();
                }
                if report.estimate(EstimateRole::Temperature).is_none()
                    && let Some(t) = report.provenance.settings.spectrum.temperature
                {
                    ui.label(q::TEMPERATURE.name);
                    ui.monospace(q::TEMPERATURE.value(t.start()));
                    ui.label(q::TEMPERATURE.unit);
                    ui.label(if matches!(t, nereids_analysis::Param::Fixed(_)) {
                        "Fixed"
                    } else {
                        "Free"
                    });
                    ui.label("—");
                    ui.end_row();
                }
            } else {
                for (i, &d) in result.densities.iter().enumerate() {
                    let label = state
                        .spatial_result
                        .as_ref()
                        .filter(|_| state.inspecting_map() || state.pixel_fit_result.is_none())
                        .and_then(|m| m.isotope_labels.get(i));
                    let err = result
                        .uncertainties
                        .as_ref()
                        .and_then(|u| u.get(i))
                        .copied();
                    ui.label(label.map_or(q::DENSITY.name, String::as_str));
                    ui.monospace(q::DENSITY.estimate(d, err));
                    ui.label(q::DENSITY.unit);
                    ui.label("—");
                    ui.label("—");
                    ui.end_row();
                }
            }
        });
    if report.is_some_and(|r| r.provenance.calibration.is_some()) {
        ui.label(nereids_analysis::CALIBRATION_NOTE);
    }
    if let Some(r) = report
        && r.errors_conditional()
    {
        conditional_errors(ui, &r.bound_parameters().collect::<Vec<_>>().join(", "));
    }
    if let Some(message) = report.and_then(|r| r.stop_message.as_deref()) {
        ui.label(message);
    }
    if let Some(warning) = report.and_then(|r| r.region_warning.as_deref()) {
        ui.label(warning);
    }
    if let Some(r) = report.filter(|r| r.errors_scaled_by_residual_variance) {
        ui.label(if r.degrees_of_freedom == 0 {
            "No scaled errors are available with zero degrees of freedom."
        } else {
            "Standard errors scaled by the residual standard deviation"
        });
    }
    if state.expert {
        ui.horizontal_wrapped(|ui| {
            if let Some(grid) = result.grid {
                ui.label(if grid.bin_averaged {
                    "Bin-averaged prediction"
                } else {
                    "Point prediction"
                });
                ui.label(format!("Grid refinement level: {}", grid.level));
                if let Some(shift) = grid.max_shift {
                    ui.label(format!(
                        "Largest normalized grid change: {} (limit 0.1)",
                        q::NUMBER.value(shift)
                    ))
                    .on_hover_text(
                        "The larger of the normalized prediction change and the estimated parameter shift in standard errors. The shift is a local linear estimate for identified interior parameters.",
                    );
                } else {
                    ui.label("No interior parameter shift to report");
                }
            }
            if let Some(reason) = result.termination
                && result.converged
            {
                ui.label(reason);
            }
            if result.termination.is_some() || result.iterations > 0 {
                ui.label(format!("iter = {}", result.iterations));
            }
        });
        if let Some(r) = report
            && r.dropped_bins > 0
        {
            ui.label(format!("Dropped bins: {}", r.dropped_bins));
        }
    }
}

pub(super) fn conditional_errors(ui: &mut egui::Ui, names: &str) {
    ui.label(format!("Parameters at a bound ({names}) have no standard error. Other errors assume these values are held constant."));
}

pub(crate) fn undetermined(
    cal: &nereids_physics::calibration::Calibration,
) -> impl Iterator<Item = String> + '_ {
    cal.covariance_roles
        .iter()
        .zip(&cal.active_bounds)
        .filter(|(_, bound)| {
            **bound == Some(nereids_physics::calibration::CalibrationBound::Undetermined)
        })
        .map(|(role, _)| format!("The calibration could not determine the {role}."))
}

pub(crate) fn calibration_summary(
    ui: &mut egui::Ui,
    cal: &nereids_physics::calibration::Calibration,
) {
    use nereids_physics::calibration::CalibrationRole;
    let errors = nereids_analysis::calibration::standard_errors(cal);
    for warning in undetermined(cal) {
        crate::guided::warning_label(ui, &warning);
    }
    for (role, label, value, unit) in [
        (
            CalibrationRole::TimeZero,
            q::ORIGIN.name,
            cal.energy_scale.t0_us,
            q::ORIGIN.unit,
        ),
        (
            CalibrationRole::FlightPath,
            q::PATH.name,
            cal.energy_scale.flight_path_m,
            q::PATH.unit,
        ),
    ] {
        let quantity = q::for_unit(unit);
        let detail = match cal.covariance_roles.iter().position(|r| *r == role) {
            None => format!("{} (fixed)", quantity.value(value)),
            Some(i) => match errors.get(i).copied().flatten() {
                Some(error) => quantity.estimate(value, Some(error)),
                None => format!("{} (uncertainty unavailable)", quantity.value(value)),
            },
        };
        ui.label(format!("{label}: {detail} {unit}"));
    }
}
