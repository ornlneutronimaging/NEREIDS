//! Detectability tool — multi-matrix + trace isotope analysis with resolution broadening,
//! verdict badges, hero stats, and delta-T spectrum plot.

use super::tool_groups;
use crate::state::{AppState, EndfStatus, FetchTarget, PeriodicTableTarget};
use crate::widgets::design;
use egui_plot::{HLine, Line, PlotPoints};

/// Draw the Detectability tool content.
pub(crate) fn detectability_step(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        design::content_header(ui, "Detectability", "Trace element sensitivity analysis");
    });
    ui.horizontal(|ui| {
        if ui
            .add_enabled(
                !state.is_fetching_endf && !state.is_fetching_detect_endf,
                egui::Button::new("Copy matrix from Set up"),
            )
            .clicked()
        {
            copy_config_to_detect_matrix(state);
        }
    });

    ui.add_space(8.0);

    let isotope_locked = state.is_fetching_detect_endf;
    ui.label(design::library_name(state.endf_library));

    ui.add_space(8.0);

    detect_matrix_card(ui, state, isotope_locked);
    ui.add_space(8.0);

    detect_trace_card(ui, state, isotope_locked);
    ui.add_space(8.0);

    if state.expert {
        detect_resolution_card(ui, state);
        ui.add_space(8.0);

        detect_advanced_config(ui, state);
    }
    ui.add_space(8.0);

    detect_action_buttons(ui, state);
    ui.add_space(12.0);

    detect_results_panel(ui, state);
}

/// Card: matrix isotopes list with add/remove, density, ENDF badges.
pub(crate) fn detect_matrix_card(ui: &mut egui::Ui, state: &mut AppState, locked: bool) {
    design::card_with_header(ui, "Matrix Isotopes", None, |ui| {
        let mut matrix_remove = None;
        for (idx, matrix) in state.detect_matrix_entries.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                let dot_color = design::isotope_dot_color(&matrix.symbol);
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 4.0, dot_color);

                ui.add_enabled_ui(!locked, |ui| {
                    let z_changed = design::field(ui, "Z", "", "", |ui| {
                        ui.add(egui::DragValue::new(&mut matrix.z).range(1..=118))
                    })
                    .changed();
                    let a_changed = design::field(ui, "A", "", "", |ui| {
                        ui.add(egui::DragValue::new(&mut matrix.a).range(1..=300))
                    })
                    .changed();
                    if z_changed && matrix.z > matrix.a {
                        matrix.a = matrix.z;
                    }
                    if a_changed && matrix.a < matrix.z {
                        matrix.z = matrix.a;
                    }
                    if z_changed || a_changed {
                        matrix.symbol = format!(
                            "{}-{}",
                            endf_mat::element_symbol(matrix.z).unwrap_or("??"),
                            matrix.a
                        );
                        matrix.resonance_data = None;
                        matrix.endf_status = EndfStatus::Pending;
                        state.detect_stale = true;
                    }
                });
                ui.label(&matrix.symbol);
                ui.add_enabled_ui(!locked, |ui| {
                    if design::field(ui, "Density", "atoms/barn", "", |ui| {
                        ui.add(design::density_input(&mut matrix.initial_density).range(1e-6..=1.))
                    })
                    .changed()
                    {
                        state.detect_stale = true;
                    }
                });

                match matrix.endf_status {
                    EndfStatus::Loaded => design::badge(ui, "OK", design::BadgeVariant::Green),
                    EndfStatus::Fetching => {
                        ui.label("Loading");
                    }
                    EndfStatus::Failed => design::badge(ui, "ERR", design::BadgeVariant::Red),
                    EndfStatus::Pending => design::badge(ui, "...", design::BadgeVariant::Orange),
                }

                ui.add_enabled_ui(!locked, |ui| {
                    if ui.small_button("\u{00d7}").clicked() {
                        matrix_remove = Some(idx);
                    }
                });
            });
        }
        if ui
            .add_enabled_ui(!locked, |ui| {
                tool_groups::controls(ui, &mut state.detect_groups)
            })
            .inner
        {
            state.detect_stale = true;
        }
        if let Some(idx) = matrix_remove {
            state.detect_matrix_entries.remove(idx);
            state.detect_stale = true;
        }

        ui.add_space(4.0);
        ui.add_enabled_ui(!locked, |ui| {
            if ui.button("Add Matrix Isotope...").clicked() {
                state.periodic_table_open = true;
                state.periodic_table_target = PeriodicTableTarget::DetectMatrix;
                state.periodic_table_selected_z = None;
                state.periodic_table_density = 0.005;
            }
        });
    });
}

/// Card: trace isotopes list with add/remove, concentration, ENDF status.
pub(crate) fn detect_trace_card(ui: &mut egui::Ui, state: &mut AppState, locked: bool) {
    design::card_with_header(ui, "Trace Isotopes", None, |ui| {
        let mut to_remove = None;
        for (idx, entry) in state.detect_trace_entries.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                let dot_color = design::isotope_dot_color(&entry.symbol);
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 4.0, dot_color);

                ui.add_enabled_ui(!locked, |ui| {
                    let z_changed = design::field(ui, "Z", "", "", |ui| {
                        ui.add(egui::DragValue::new(&mut entry.z).range(1..=118))
                    })
                    .changed();
                    let a_changed = design::field(ui, "A", "", "", |ui| {
                        ui.add(egui::DragValue::new(&mut entry.a).range(1..=300))
                    })
                    .changed();
                    if z_changed && entry.z > entry.a {
                        entry.a = entry.z;
                    }
                    if a_changed && entry.a < entry.z {
                        entry.z = entry.a;
                    }
                    if z_changed || a_changed {
                        entry.symbol = format!(
                            "{}-{}",
                            endf_mat::element_symbol(entry.z).unwrap_or("??"),
                            entry.a
                        );
                        entry.resonance_data = None;
                        entry.endf_status = EndfStatus::Pending;
                        state.detect_stale = true;
                    }
                });
                ui.label(&entry.symbol);
                ui.add_enabled_ui(!locked, |ui| {
                    if design::field(ui, "Concentration", "ppm", "", |ui| {
                        ui.add(
                            egui::DragValue::new(&mut entry.concentration_ppm)
                                .speed(10.)
                                .range(0.1..=1e6),
                        )
                    })
                    .changed()
                    {
                        state.detect_stale = true;
                    }
                });

                match entry.endf_status {
                    EndfStatus::Loaded => design::badge(ui, "OK", design::BadgeVariant::Green),
                    EndfStatus::Fetching => design::badge(ui, "…", design::BadgeVariant::Orange),
                    EndfStatus::Failed => design::badge(ui, "ERR", design::BadgeVariant::Red),
                    EndfStatus::Pending => design::badge(ui, "...", design::BadgeVariant::Orange),
                }

                ui.add_enabled_ui(!locked, |ui| {
                    if ui.small_button("\u{00d7}").clicked() {
                        to_remove = Some(idx);
                    }
                });
            });
        }
        if let Some(idx) = to_remove {
            state.detect_trace_entries.remove(idx);
            state.detect_stale = true;
        }

        ui.add_space(4.0);
        ui.add_enabled_ui(!locked, |ui| {
            if ui.button("Add Trace...").clicked() {
                state.periodic_table_open = true;
                state.periodic_table_target = PeriodicTableTarget::DetectTrace;
                state.periodic_table_selected_z = None;
                state.periodic_table_density = 1000.0;
            }
        });
    });
}

/// Resolution card: Gaussian (parametric) or tabulated file, with shared widget.
pub(crate) fn detect_resolution_card(ui: &mut egui::Ui, state: &mut AppState) {
    let res = design::resolution_card(
        ui,
        &mut state.detect_resolution_enabled,
        &mut state.detect_resolution_mode,
        state.geometry.flight_path_m.unwrap_or_default(),
        &mut state.file_dialogs,
        crate::file_dialog::ResolutionTarget::Detectability,
    );
    if res.changed {
        state.detect_stale = true;
    }
}

/// Advanced config: SNR threshold, I0, energy range, points, temperature.
pub(crate) fn detect_advanced_config(ui: &mut egui::Ui, state: &mut AppState) {
    let prev_snr = state.detect_snr_threshold;
    let prev_i0 = state.detect_i0;
    let prev_emin = state.detect_energy_min;
    let prev_emax = state.detect_energy_max;
    let prev_npts = state.detect_n_energy_points;
    let prev_temp = state.detect_temperature_k;

    egui::CollapsingHeader::new("Advanced")
        .default_open(false)
        .show(ui, |ui| {
            design::field(ui, "SNR threshold", "", "", |ui| {
                ui.add(
                    egui::DragValue::new(&mut state.detect_snr_threshold)
                        .speed(0.1)
                        .range(0.1..=10.0),
                )
            });
            design::field(ui, "Incident counts", "counts/bin", "", |ui| {
                ui.add(
                    egui::DragValue::new(&mut state.detect_i0)
                        .speed(100.0)
                        .range(1.0..=1e8),
                )
            })
            .on_hover_text("More counts per bin lower the detection threshold.");
            design::field(ui, "Minimum energy", "eV", "", |ui| {
                ui.add(
                    egui::DragValue::new(&mut state.detect_energy_min)
                        .speed(0.1)
                        .range(0.001..=1e4),
                )
            });
            design::field(ui, "Maximum energy", "eV", "", |ui| {
                ui.add(
                    egui::DragValue::new(&mut state.detect_energy_max)
                        .speed(1.0)
                        .range(0.01..=1e6),
                )
            });
            design::field(ui, "Energy points", "", "", |ui| {
                ui.add(
                    egui::DragValue::new(&mut state.detect_n_energy_points)
                        .speed(10.0)
                        .range(100..=50000),
                )
            });
            design::field(ui, "Temperature", "K", "", |ui| {
                ui.add(
                    egui::DragValue::new(&mut state.detect_temperature_k)
                        .range(1.0..=5000.0)
                        .speed(1.0),
                )
            });
        });

    if state.detect_snr_threshold != prev_snr
        || state.detect_i0 != prev_i0
        || state.detect_energy_min != prev_emin
        || state.detect_energy_max != prev_emax
        || state.detect_n_energy_points != prev_npts
        || state.detect_temperature_k != prev_temp
    {
        state.detect_stale = true;
    }
}

/// Fetch ENDF + Run Analysis buttons.
pub(crate) fn detect_action_buttons(ui: &mut egui::Ui, state: &mut AppState) {
    let has_pending = state
        .detect_matrix_entries
        .iter()
        .any(|m| m.endf_status == EndfStatus::Pending)
        || state
            .detect_trace_entries
            .iter()
            .any(|t| t.endf_status == EndfStatus::Pending);
    if (has_pending || tool_groups::pending(&state.detect_groups)) && !state.is_fetching_detect_endf
    {
        detect_fetch_endf_data(state);
    }

    ui.horizontal(|ui| {
        let can_run = tool_groups::detect_ready(state);

        ui.add_enabled_ui(can_run, |ui| {
            if state.job.is_none() && design::btn_primary(ui, "Run Analysis").clicked() {
                crate::jobs::start(
                    state,
                    nereids_analysis::Operation::Detect,
                    run_detectability,
                );
            }
        });
    });

    let has_failed = state
        .detect_matrix_entries
        .iter()
        .any(|m| m.endf_status == EndfStatus::Failed)
        || state
            .detect_trace_entries
            .iter()
            .any(|t| t.endf_status == EndfStatus::Failed);
    if has_failed && !state.is_fetching_detect_endf && ui.button("Retry failed").clicked() {
        state.paused = None;
        for e in &mut state.detect_matrix_entries {
            if e.endf_status == EndfStatus::Failed {
                e.endf_status = EndfStatus::Pending;
            }
        }
        for e in &mut state.detect_trace_entries {
            if e.endf_status == EndfStatus::Failed {
                e.endf_status = EndfStatus::Pending;
            }
        }
    }
}

/// Results panel: hero stat row, verdict table with badges, delta-T spectrum.
pub(crate) fn detect_results_panel(ui: &mut egui::Ui, state: &AppState) {
    if state.detect_results.is_empty() {
        design::card(ui, |ui| {
            ui.label(
                egui::RichText::new(
                    "Configure matrix and trace isotopes, then click Run Analysis.",
                )
                .italics()
                .color(crate::theme::semantic::ORANGE),
            );
        });
        return;
    }

    let n_total = state.detect_results.len();
    let n_detect = state
        .detect_results
        .iter()
        .filter(|(_, r)| r.detectable)
        .count();
    let summary = if n_detect == n_total && !state.detect_stale {
        format!(
            "ALL DETECTABLE (>{:.0}\u{03c3})",
            state.detect_snr_threshold
        )
    } else {
        format!("{}/{} DETECTABLE", n_detect, n_total)
    };
    let summary_variant = if n_detect == n_total {
        design::BadgeVariant::Green
    } else if n_detect > 0 {
        design::BadgeVariant::Orange
    } else {
        design::BadgeVariant::Red
    };
    design::badge(ui, &summary, summary_variant);
    ui.add_space(8.0);

    if let Some((best_name, best)) = state.detect_results.iter().max_by(|(_, a), (_, b)| {
        a.peak_snr
            .partial_cmp(&b.peak_snr)
            .unwrap_or(std::cmp::Ordering::Equal)
    }) {
        let snr_str = format!("{:.1}\u{03c3}", best.peak_snr);
        let energy_str = format!("{:.2} eV", best.peak_energy_ev);
        design::stat_row(
            ui,
            &[
                (&snr_str, "Best SNR"),
                (best_name, "Best Isotope"),
                (&energy_str, "Peak Energy"),
            ],
        );
    }

    ui.add_space(8.0);

    let max_opaque = state
        .detect_results
        .iter()
        .map(|(_, r)| r.opaque_fraction)
        .fold(0.0f64, f64::max);
    if state.detect_results.iter().any(|(_, r)| r.opaque) {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "\u{26a0} Matrix is opaque at {:.0}% of energies — reduce matrix density",
                    max_opaque * 100.0,
                ))
                .color(crate::theme::semantic::ORANGE),
            );
        });
        ui.add_space(4.0);
    }

    design::card_with_header(ui, "Verdict Table", None, |ui| {
        egui::Grid::new("detect_verdict_grid")
            .striped(true)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                ui.label(egui::RichText::new("Isotope").strong());
                ui.label(egui::RichText::new("Peak E (eV)").strong());
                ui.label(egui::RichText::new("Peak SNR").strong());
                ui.label(egui::RichText::new("\u{0394}T/ppm").strong());
                ui.label(egui::RichText::new("Verdict").strong());
                ui.end_row();

                for (name, report) in &state.detect_results {
                    ui.label(name);
                    ui.label(format!("{:.2}", report.peak_energy_ev));
                    ui.label(format!("{:.2}\u{03c3}", report.peak_snr));
                    ui.label(format!("{:.2e}", report.peak_delta_t_per_ppm));
                    if report.detectable {
                        design::badge(ui, "DETECTABLE", design::BadgeVariant::Green);
                    } else if report.opaque {
                        design::badge(ui, "OPAQUE MATRIX", design::BadgeVariant::Red);
                    } else {
                        design::badge(ui, "NOT DETECTED", design::BadgeVariant::Red);
                    }
                    ui.end_row();
                }
            });
    });

    ui.add_space(12.0);

    if state
        .detect_results
        .iter()
        .any(|(_, r)| !r.delta_t_spectrum.is_empty())
    {
        design::card_with_header(ui, "\u{0394}T Spectrum", None, |ui| {
            ui.label(
                egui::RichText::new("Transmission difference per trace")
                    .small()
                    .weak(),
            );
            let plot_height = ui.available_height().clamp(200.0, 300.0);
            ui.horizontal_wrapped(|ui| {
                design::key(ui, egui::Color32::from_gray(180), "Threshold");
                for (name, _) in &state.detect_results {
                    design::key(ui, design::isotope_dot_color(name), name);
                }
            });
            design::plot(ui, "detect_delta_t_plot")
                .height(plot_height)
                .x_axis_label("Energy (eV)")
                .y_axis_label("|\u{0394}T|")
                .show(ui, |plot_ui| {
                    let threshold = state.detect_results[0].1.threshold;
                    plot_ui.hline(
                        HLine::new("threshold", threshold)
                            .color(egui::Color32::from_rgb(200, 200, 200))
                            .style(egui_plot::LineStyle::dashed_loose()),
                    );

                    for (name, report) in &state.detect_results {
                        if report.delta_t_spectrum.is_empty() {
                            continue;
                        }
                        let n = report.energies.len().min(report.delta_t_spectrum.len());
                        let points: PlotPoints = (0..n)
                            .filter(|&i| {
                                report.energies[i].is_finite()
                                    && report.delta_t_spectrum[i].is_finite()
                            })
                            .map(|i| [report.energies[i], report.delta_t_spectrum[i]])
                            .collect();
                        let color = design::isotope_dot_color(name);
                        plot_ui.line(Line::new(name.as_str(), points).color(color).width(1.5_f32));
                    }
                });
        });
    }
}

/// Run detectability analysis for all trace candidates against the matrix.
pub(crate) fn run_detectability(state: &mut AppState) {
    let matrix_isotopes: Vec<_> = state
        .detect_matrix_entries
        .iter()
        .filter(|e| e.enabled)
        .filter_map(|e| e.resonance_data.clone().map(|rd| (rd, e.initial_density)))
        .chain(tool_groups::materials(&state.detect_groups).map(|(_, rd, n)| (rd.clone(), n)))
        .collect();

    if matrix_isotopes.is_empty() {
        state.notices.fail(
            nereids_analysis::Operation::Detect,
            "Matrix isotope(s) need ENDF data",
        );
        return;
    }

    let e_min = state.detect_energy_min;
    let e_max = state.detect_energy_max;
    let n = state.detect_n_energy_points;
    let energies =
        match nereids_analysis::energy_grid(e_min, e_max, n, nereids_analysis::Spacing::Log) {
            Ok(grid) => grid,
            Err(e) => {
                state
                    .notices
                    .fail(nereids_analysis::Operation::Detect, e.to_string());
                return;
            }
        };

    let res_fn = match design::build_resolution_function(
        state.detect_resolution_enabled,
        &state.detect_resolution_mode,
        state.geometry.flight_path_m.unwrap_or_default(),
    ) {
        Ok(rf) => rf,
        Err(msg) => {
            state.notices.fail(nereids_analysis::Operation::Detect, msg);
            state.detect_stale = true;
            return;
        }
    };

    let traces = state.detect_trace_entries.iter().filter_map(|e| {
        Some((
            e.symbol.clone(),
            e.resonance_data.clone()?,
            e.concentration_ppm,
        ))
    });
    let traces = traces.collect::<Vec<_>>();
    let total = traces.len();
    let traces = traces
        .into_iter()
        .enumerate()
        .map_while(|(i, t)| (!state.progress.update(i, total)).then_some(t));
    let (results, errors) = nereids_analysis::detectability(
        &matrix_isotopes,
        traces,
        &energies,
        state.detect_temperature_k,
        res_fn.as_ref(),
        state.detect_i0,
        state.detect_snr_threshold,
    );

    if results.is_empty() && errors.is_empty() {
        state.notices.fail(
            nereids_analysis::Operation::Detect,
            "No trace isotopes had data to analyze",
        );
        return;
    }

    state.detect_results = results;
    if errors.is_empty() {
        state.notices.info("Detectability analysis complete".into());
    } else {
        state.notices.fail(
            nereids_analysis::Operation::Detect,
            format!(
                "Detectability analysis failed for {}",
                errors
                    .iter()
                    .map(|(name, e)| format!("{name}: {e}"))
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
        );
    }
}

pub(crate) use tool_groups::copy_config_to_detect_matrix;

/// Fetch ENDF data for matrix + trace isotopes.
///
/// Results are matched by `(z, a)` + `FetchTarget` (DetectMatrix vs DetectTrace)
/// so the receiver routes each result to the correct list regardless of
/// list mutations during the background fetch.
pub(crate) fn detect_fetch_endf_data(state: &mut AppState) {
    if state.job.is_some() {
        return;
    }
    if state.paused == Some(nereids_analysis::Operation::Fetch) {
        return;
    }
    use nereids_core::types::Isotope;
    use nereids_io::endf as retrieval;

    let mut work: Vec<design::EndfWorkItem> = Vec::new();
    let mut failed_matrix: Vec<usize> = Vec::new();
    let mut failed_trace: Vec<usize> = Vec::new();

    for (i, entry) in state.detect_matrix_entries.iter().enumerate() {
        if entry.endf_status == EndfStatus::Pending {
            match Isotope::new(entry.z, entry.a) {
                Ok(isotope) => {
                    if retrieval::mat_number(&isotope, state.endf_library).is_some() {
                        work.push(design::EndfWorkItem {
                            z: entry.z,
                            a: entry.a,
                            target: FetchTarget::DetectMatrix,
                            isotope,
                            symbol: entry.symbol.clone(),
                            library: state.endf_library,
                        });
                    } else {
                        state.notices.fail(
                            nereids_analysis::Operation::Fetch,
                            format!(
                                "Unavailable isotope matrix {} \u{2014} isotope not in database",
                                entry.symbol
                            ),
                        );
                        failed_matrix.push(i);
                    }
                }
                Err(e) => {
                    state.notices.fail(
                        nereids_analysis::Operation::Fetch,
                        format!(
                            "Matrix isotope Z={} A={} is not supported: {}",
                            entry.z, entry.a, e
                        ),
                    );
                    failed_matrix.push(i);
                }
            }
        }
    }

    for (i, entry) in state.detect_trace_entries.iter().enumerate() {
        if entry.endf_status == EndfStatus::Pending {
            match Isotope::new(entry.z, entry.a) {
                Ok(isotope) => {
                    if retrieval::mat_number(&isotope, state.endf_library).is_some() {
                        work.push(design::EndfWorkItem {
                            z: entry.z,
                            a: entry.a,
                            target: FetchTarget::DetectTrace,
                            isotope,
                            symbol: entry.symbol.clone(),
                            library: state.endf_library,
                        });
                    } else {
                        state.notices.fail(
                            nereids_analysis::Operation::Fetch,
                            format!(
                                "Unavailable isotope {} \u{2014} isotope not in database",
                                entry.symbol
                            ),
                        );
                        failed_trace.push(i);
                    }
                }
                Err(e) => {
                    state.notices.fail(
                        nereids_analysis::Operation::Fetch,
                        format!("Invalid isotope {}: {}", entry.symbol, e),
                    );
                    failed_trace.push(i);
                }
            }
        }
    }
    for i in failed_matrix {
        state.detect_matrix_entries[i].endf_status = EndfStatus::Failed;
    }
    for i in failed_trace {
        state.detect_trace_entries[i].endf_status = EndfStatus::Failed;
    }

    tool_groups::enqueue(
        &mut state.notices,
        &mut state.detect_groups,
        state.endf_library,
        FetchTarget::DetectMatrix,
        &mut work,
    );
    if !work.is_empty() {
        crate::jobs::fetch(state, work);
    }
}
