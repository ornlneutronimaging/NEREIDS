use crate::quantity as q;
use crate::state::AppState;
use nereids_io::project::ProjectReview;
use std::path::Path;

fn quantity(name: &str) -> q::Quantity {
    use nereids_analysis::EstimateRole as E;
    if name.starts_with("density of ") {
        q::DENSITY
    } else if name == E::Temperature.name() {
        q::TEMPERATURE
    } else if name == E::TimeOrigin.name() || name == "TimeZero" {
        q::ORIGIN
    } else if name == E::FlightPath.name() || name == "FlightPath" {
        q::PATH
    } else {
        q::NUMBER
    }
}

pub(crate) struct Recovery {
    reason: String,
    saved: ProjectReview,
    pixel: usize,
}

impl Recovery {
    pub(super) fn read(path: &Path, reason: String) -> Result<Self, nereids_io::error::IoError> {
        let saved = nereids_io::project::read_project_review(path, |p| {
            nereids_analysis::defaults::fit(vec![], p)
        })?;
        Ok(Self {
            reason: format!("{} — {reason} No mask was applied.", path.display()),
            saved,
            pixel: 0,
        })
    }
}

pub(crate) fn show(ui: &mut egui::Ui, state: &mut AppState) -> bool {
    let Some(review) = &mut state.recovery else {
        return false;
    };
    let close = egui::CentralPanel::default()
        .show_inside(ui, |ui| {
            ui.heading("Read-only project");
            ui.label(egui::RichText::new(&review.reason).strong());
            let close = ui.button("Close read-only project").clicked();
            let saved = &review.saved;
            egui::ScrollArea::vertical().show(ui, |ui| {
                if let Some(warning) = &saved.notice {
                    ui.label(warning);
                }
                ui.heading("Saved settings");
                ui.collapsing("Fit settings", |ui| {
                    ui.monospace(format!("{:#}", saved.settings));
                });
                ui.heading("Saved reports");
                let reports = &saved.reports;
                if let Some(fit) = &reports.fit {
                    ui.collapsing("Fit report", |ui| {
                        ui.label(&fit.termination);
                        if fit.pixel_checks.is_some()
                            || matches!(fit.selection, nereids_analysis::Selection::Pixel(..))
                        {
                            for note in nereids_analysis::pixel_error_notes(fit) {
                                ui.label(note);
                            }
                        }
                        if let Some(warning) = &fit.low_count_warning {
                            ui.label(warning);
                        }
                        if let Some(warning) = &fit.weight_warning {
                            ui.label(warning);
                        }
                        if let Some(warning) = &fit.region_warning {
                            ui.label(warning);
                        }
                        for e in &fit.estimates {
                            ui.label(format!(
                                "{}  {} {}",
                                e.name,
                                quantity(&e.name).estimate(e.value, e.standard_error),
                                quantity(&e.name).unit
                            ));
                        }
                        ui.label(q::quality(fit));
                    });
                }
                if let Some(map) = &reports.map {
                    ui.collapsing("Map report", |ui| {
                        for note in nereids_analysis::map_error_summary(map).lines {
                            ui.label(note);
                        }
                        if let Some(warning) = &map.weight_warning {
                            ui.label(warning);
                        }
                        if let Some(warning) = &map.region_warning {
                            ui.label(warning);
                        }
                        for (status, n) in &map.status_counts {
                            ui.label(format!("{status}  {n}"));
                        }
                        if !map.status.is_empty() {
                            ui.add(
                                egui::Slider::new(&mut review.pixel, 0..=map.status.len() - 1)
                                    .text("Pixel"),
                            );
                            let point = (
                                review.pixel / map.status.ncols(),
                                review.pixel % map.status.ncols(),
                            );
                            ui.label(format!("Row {} · Column {}", point.0, point.1));
                            if map.status[point] == nereids_analysis::FITTED {
                                for note in nereids_analysis::saved_pixel_notes(map, point) {
                                    ui.label(note);
                                }
                                for (name, e) in &map.estimates {
                                    ui.label(format!(
                                        "{name}  {} {}",
                                        quantity(name).estimate(
                                            e.value[point],
                                            e.standard_error[point]
                                                .is_finite()
                                                .then_some(e.standard_error[point])
                                        ),
                                        quantity(name).unit
                                    ));
                                }
                            } else {
                                ui.label("No fitted values at this pixel.");
                            }
                        }
                    });
                }
                if let Some(c) = &reports.calibration {
                    ui.collapsing("Calibration report", |ui| {
                        ui.label(&c.termination);
                        if let Some(warning) = &c.weight_warning {
                            ui.label(warning);
                        }
                        if let Some(warning) = &c.region_warning {
                            ui.label(warning);
                        }
                        for (i, (role, value)) in c
                            .calibration
                            .roles
                            .iter()
                            .zip(&c.calibration.values)
                            .enumerate()
                        {
                            ui.label(format!(
                                "{}  {} {}",
                                if matches!(role.as_str(), "TimeZero" | "FlightPath") {
                                    quantity(role).name
                                } else {
                                    role
                                },
                                quantity(role)
                                    .estimate(*value, c.standard_errors.get(i).copied().flatten()),
                                quantity(role).unit
                            ));
                        }
                    });
                }
                if reports.fit.is_none() && reports.map.is_none() && reports.calibration.is_none() {
                    if matches!(
                        saved.settings["schema_version"].as_str(),
                        Some("1.0" | "2.0")
                    ) {
                        ui.label("This view cannot show results from older projects.");
                    } else {
                        ui.label("No readable reports.");
                    }
                }
            });
            close
        })
        .inner;
    let close_window = ui.input(|i| i.viewport().close_requested());
    if close_window {
        ui.ctx()
            .send_viewport_cmd(egui::ViewportCommand::CancelClose);
    }
    if close || close_window {
        state.recovery = None;
        ui.ctx().request_repaint();
    }
    true
}
