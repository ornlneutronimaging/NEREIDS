use super::*;
use crate::quantity as q;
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

                    let selected_fit = state
                        .display_pixel()
                        .and_then(|(y, x)| selected_pixel_fit_result_for_overlay(state, y, x));
                    if let Some(ref result) = selected_fit {
                        ui.add_space(8.0);
                        ui.separator();
                        ui.label(egui::RichText::new("Selected Fit").strong());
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
    let border_color = if matches!(
        fb.summary.as_str(),
        nereids_analysis::ROUNDOFF | nereids_analysis::SEARCH_STOP
    ) {
        c.warning
    } else if fb.success {
        c.success
    } else {
        c.error
    };
    egui::Frame::default()
        .fill(bg_color)
        .stroke(egui::Stroke::new(1.5_f32, border_color))
        .corner_radius(4.0)
        .inner_margin(6.0)
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(&fb.summary)
                    .color(border_color)
                    .strong(),
            );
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
            "Optimizer converged: {}{}",
            result
                .n_converged
                .map_or_else(|| "unknown".into(), |n| n.to_string()),
            result.n_total.map_or(String::new(), |n| format!("/{n}"))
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
    use nereids_analysis::{Bound, EstimateRole};
    let report = result.report.as_deref();
    let pixel = report.is_some_and(|r| {
        r.pixel_checks.is_some()
            || (state.map_cursor.is_some()
                && matches!(r.selection, nereids_analysis::Selection::Pixel(..)))
    });
    let (quality, mut notes) = result
        .report
        .as_ref()
        .map(|fit| cached_notes(ui, fit))
        .unwrap_or_default();
    for line in notes.cautions.drain(..) {
        ui.colored_label(crate::theme::ThemeColors::from_ctx(ui.ctx()).warning, line);
    }
    ui.horizontal_wrapped(|ui| {
        let (label, color) = crate::guided::result_widgets::fit_status(ui, result);
        let mark = if label == "Optimizer converged" {
            "✓"
        } else {
            "⚠"
        };
        ui.label(
            egui::RichText::new(format!("{mark} {label}"))
                .color(color)
                .strong(),
        );
        ui.separator();
        if report.is_some() {
            ui.label(quality);
        } else {
            ui.label(crate::guided::result_widgets::saved_summary(
                result.metric,
                result.converged,
                Some(result.reduced_chi_squared),
            ));
        }
    });
    if let Some(r) = report {
        if state.inspecting_map() {
            for line in &notes.details[..notes.visible] {
                ui.label(line);
            }
            ui.weak("See Residuals for pixel checks and error details.");
        } else {
            if !r.errors_scaled_by_residual_variance
                && let Some(warning) = &r.weight_warning
            {
                notes.details.push(warning.clone());
            }
            notes_panel(ui, notes, Some(&r.provenance));
        }
    }
    ui.add_space(6.);
    egui::Grid::new("fit_parameters")
        .num_columns(5)
        .striped(true)
        .spacing([20., 6.])
        .show(ui, |ui| {
            let label = match report {
                Some(r) if r.statistic.half_deviance().is_some() => {
                    if pixel {
                        "Value ± Poisson-model SE"
                    } else {
                        "Value ± Poisson-model SE\nRobust SE (sensitivity)"
                    }
                }
                Some(r) if r.errors_scaled_by_residual_variance => "Value ± Residual-scaled SE",
                Some(_) => "Value ± Supplied-error SE",
                None => "Value ± error",
            };
            for header in ["Quantity", label, "Unit", "Setting", "At bound"] {
                ui.strong(header);
            }
            ui.end_row();
            if let Some(report) = report {
                let groups = &report.provenance.settings.spectrum.groups;
                let sensitivity = report.counts.as_ref().and_then(|c| c.sensitivity.as_ref());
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
                    } else if state.expert && e.bound != Bound::Fixed {
                        (e.name.as_str(), "")
                    } else {
                        continue;
                    };
                    let quantity = q::for_unit(unit);
                    let fixed = e.bound == Bound::Fixed;
                    let estimate = if fixed {
                        quantity.value(e.value)
                    } else {
                        quantity.estimate(e.value, e.standard_error)
                    };
                    ui.label(name);
                    if !pixel && report.statistic.half_deviance().is_some() {
                        let mut value = String::new();
                        if let Some(target) = sensitivity.and_then(|s| s.targets.get(i)) {
                            value += &target
                                .robust_se
                                .map(|x| quantity.uncertainty(e.value, x))
                                .unwrap_or_else(|| {
                                    target
                                        .reason
                                        .clone()
                                        .unwrap_or_else(|| "Unavailable".into())
                                });
                            if let Some(b) = target.effective_bins {
                                value += &format!(" ({b:.1} effective bins)");
                            }
                            if sensitivity.is_some_and(|s| s.provisional)
                                && let Some(h) = target.imbalance
                            {
                                value += &format!(" · score imbalance {h:.3e}");
                            }
                        } else {
                            value += "No stored count scores";
                        }
                        ui.vertical(|ui| {
                            ui.set_max_width(255.);
                            ui.monospace(estimate);
                            ui.add(egui::Label::new(value).wrap());
                        });
                    } else {
                        ui.monospace(estimate);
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
                        .and_then(|m| m.isotope_labels.get(i))
                        .or_else(|| {
                            state
                                .isotope_entries
                                .iter()
                                .filter(|e| e.enabled)
                                .nth(i)
                                .map(|e| &e.symbol)
                        });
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
    if let Some(r) = report {
        if let Some(s) = r.counts.as_ref().and_then(|c| c.sensitivity.as_ref()) {
            ui.label(format!(
                "{} included bins · {} and {} pairs at lags one and two",
                s.bins, s.pairs[0], s.pairs[1]
            ));
            for note in s
                .cautions
                .iter()
                .filter(|s| !s.starts_with("High deviance."))
            {
                ui.label(note);
            }
        }
    }
    if let Some(r) = report
        && r.bound_parameters().next().is_some()
    {
        conditional_errors(
            ui,
            &r.bound_parameters().collect::<Vec<_>>().join(", "),
            &r.default_bound_parameters,
            r.estimates
                .iter()
                .any(|p| p.standard_error.is_some_and(|s| s.is_finite() && s > 0.)),
        );
    }
    if let Some(message) = report.and_then(|r| r.stop_message.as_deref()) {
        ui.label(message);
    }
    if let Some(r) = report {
        if pixel {
            for note in nereids_analysis::pixel_error_notes(r) {
                ui.label(note);
            }
        }
        for span in &r.provenance.extensions {
            ui.label(span.to_string());
        }
    }
    if let Some(warning) = report.and_then(|r| r.low_count_warning.as_deref()) {
        ui.label(warning);
    }
    if let Some(warning) = report
        .filter(|r| state.inspecting_map() || r.errors_scaled_by_residual_variance)
        .and_then(|r| r.weight_warning.as_deref())
    {
        ui.label(warning);
    }
    if let Some(warning) = report.and_then(|r| r.region_warning.as_deref()) {
        ui.label(warning);
    }
    if report.is_some_and(|r| r.errors_scaled_by_residual_variance && r.weight_warning.is_none()) {
        ui.label("Standard errors scaled by the residual variance");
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
                        "Largest grid shift: {} standard errors",
                        q::NUMBER.value(shift)
                    ));
                } else {
                    ui.label("Grid check requires a free parameter away from its bounds");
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

pub(super) fn conditional_errors(
    ui: &mut egui::Ui,
    names: &str,
    defaults: &[String],
    has_errors: bool,
) {
    if !defaults.is_empty() {
        ui.label(format!("Held by a default bound: {}.", defaults.join(", ")));
    }
    ui.label(format!(
        "Parameters at a bound ({names}) have no standard error."
    ));
    if has_errors {
        ui.label("Other errors assume these values are held constant.");
    }
}

pub(super) fn calibration_summary(
    ui: &mut egui::Ui,
    cal: &nereids_physics::calibration::Calibration,
) {
    use nereids_physics::calibration::CalibrationRole;
    result_notes(
        ui,
        nereids_analysis::presentation::calibration(
            cal.reference_support.as_ref(),
            &cal.covariance_roles
                .iter()
                .map(|r| format!("{r:?}"))
                .collect::<Vec<_>>(),
        ),
    );
    let errors = nereids_analysis::calibration::standard_errors(cal);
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

pub(crate) fn cached_notes(
    ui: &egui::Ui,
    fit: &Arc<nereids_analysis::FitReport>,
) -> (String, nereids_analysis::presentation::ResultNotes) {
    type Entry = (
        std::sync::Weak<nereids_analysis::FitReport>,
        (String, nereids_analysis::presentation::ResultNotes),
    );
    let key = egui::Id::new("fit statistic");
    let current = Arc::downgrade(fit);
    if let Some((prior, value)) = ui.data(|data| data.get_temp::<Entry>(key))
        && prior.ptr_eq(&current)
    {
        return value;
    }
    let value = (
        crate::guided::result_widgets::quality(fit),
        nereids_analysis::presentation::fit(fit),
    );
    ui.data_mut(|data| data.insert_temp(key, (current, value.clone())));
    value
}

pub(crate) fn result_notes(ui: &mut egui::Ui, notes: nereids_analysis::presentation::ResultNotes) {
    notes_panel(ui, notes, None);
}

fn notes_panel(
    ui: &mut egui::Ui,
    notes: nereids_analysis::presentation::ResultNotes,
    provenance: Option<&Arc<nereids_analysis::Provenance>>,
) {
    for line in notes.cautions {
        ui.colored_label(crate::theme::ThemeColors::from_ctx(ui.ctx()).warning, line);
    }
    for line in &notes.details[..notes.visible] {
        ui.label(line);
    }
    if notes.details.len() > notes.visible {
        ui.collapsing("Checks and error details", |ui| {
            for line in &notes.details[notes.visible..] {
                ui.label(line);
            }
            if let Some(p) = provenance.filter(|p| p.residual_screen.deficit.is_some()) {
                cached_lines(ui, p);
            }
        });
    }
}

fn uncertainty(
    ui: &mut egui::Ui,
    label: &str,
    quantity: q::Quantity,
    value: &mut Option<f64>,
    speed: f64,
) {
    design::field(ui, label, quantity.unit, "", |ui| {
        let response = design::optional_number(ui, value, speed, quantity, 0.0..=f64::MAX);
        if value.is_some()
            && ui
                .small_button("Clear")
                .on_hover_text(format!("Clear {label}"))
                .clicked()
        {
            *value = None;
        }
        response
    });
}

pub(super) fn reference_fields(
    ui: &mut egui::Ui,
    state: &mut AppState,
    groups: Vec<nereids_analysis::FitGroup>,
) {
    if !state.reference_matches(&groups) {
        state.reference.density_uncertainties.clear();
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
    ui.weak("Optional standard uncertainties. Leave blank if unknown.");
    uncertainty(
        ui,
        "Temperature error",
        q::TEMPERATURE,
        &mut state.reference.temperature_uncertainty_k,
        0.1,
    );
    let errors = &mut state.reference.density_uncertainties;
    errors.resize(state.reference_groups.len(), None);
    for ((group, value), error) in state
        .reference_groups
        .iter()
        .zip(&mut state.reference.densities)
        .zip(errors)
    {
        design::field(
            ui,
            &group.name,
            q::DENSITY.unit,
            "Reference density",
            |ui| design::optional_number(ui, value, 0.00001, q::DENSITY, 0.0..=f64::MAX),
        );
        uncertainty(
            ui,
            &format!("{} error", group.name),
            q::DENSITY,
            error,
            0.000001,
        );
    }
    ui.checkbox(
        &mut state.reference.sensitivities,
        "Compute shifts per 1% density and 1 K (extra fits)",
    );
}

pub(crate) fn cached_lines(ui: &mut egui::Ui, p: &Arc<nereids_analysis::Provenance>) {
    use std::sync::{OnceLock, Weak};
    type Lookup = (
        Weak<nereids_analysis::Provenance>,
        Arc<OnceLock<Vec<String>>>,
    );
    let key = egui::Id::new("residual line lookup");
    let current = Arc::downgrade(p);
    let last = ui.data(|d| d.get_temp::<Lookup>(key));
    if let Some((source, output)) = last {
        if let Some(lines) = output.get() {
            if source.ptr_eq(&current) {
                for line in lines {
                    ui.label(line);
                }
            }
        } else {
            ui.spinner();
            ui.label("Checking cached lines…");
            return;
        }
    }
    if ui.button("Inspect cached lines").clicked() {
        let output = Arc::new(OnceLock::new());
        let lookup: Lookup = (current, output.clone());
        let ctx = ui.ctx().clone();
        let input = p.clone();
        let task = std::thread::Builder::new().spawn(move || {
            let lines = nereids_analysis::residual::coincidences(&input, &[])
                .map(|v| v.result_notes)
                .unwrap_or_else(|e| vec![e.to_string()]);
            let _ = output.set(lines);
            ctx.request_repaint();
        });
        if task.is_err() {
            let _ = lookup
                .1
                .set(vec!["Unable to start the cache lookup. Try again.".into()]);
        }
        ui.data_mut(|d| d.insert_temp(key, lookup));
    }
}
