use crate::state::{AppState, Colormap, ExportFormat, ProvenanceEventKind, TileDisplayState};
use crate::widgets::design::{self, BadgeVariant};
use crate::widgets::image_view::{apply_colormap, data_range, render_to_rgba};

/// Summary statistics card showing convergence and density stats.
///
/// When `uncertainty_is_estimated` is true, chi-squared values are displayed
/// with a warning badge since they are based on estimated (not measured) uncertainty.
pub(crate) fn summary_card(
    ui: &mut egui::Ui,
    result: &crate::fit_display::MapDisplay,
    uncertainty_is_estimated: bool,
    counts: Option<&crate::counts::PixelFits>,
) {
    let uncertainty_is_estimated = result
        .report
        .as_ref()
        .map_or(uncertainty_is_estimated, |map| map.unweighted);
    let (pct, convergence) =
        nereids_analysis::convergence_count(result.n_converged, result.n_total);
    let badge = |q| match q {
        nereids_analysis::Quality::Good => BadgeVariant::Green,
        nereids_analysis::Quality::Caution => BadgeVariant::Orange,
        _ => BadgeVariant::Red,
    };
    let conv_badge = badge(convergence);

    design::card_with_header(
        ui,
        "Summary Statistics",
        Some((&format!("{:.0}%", pct), conv_badge)),
        |ui| {
            if result.partial() {
                ui.label(crate::state::MAP_CANCELLED);
            }
            ui.label(format!(
                "Converged: {} / {} ({:.1}%)",
                result.n_converged, result.n_total, pct
            ));

            let gof_label = if counts.is_some() {
                "Fit quality (deviance per degree of freedom)"
            } else {
                "Fit quality (reduced chi-square)"
            };
            if let Some(mean_chi2) =
                nereids_analysis::map_mean(&result.chi_squared_map, &result.converged_map)
            {
                ui.horizontal(|ui| {
                    if uncertainty_is_estimated {
                        ui.label(
                            egui::RichText::new(format!(
                                "Mean {}: {:.4} (approx.)",
                                gof_label, mean_chi2
                            ))
                            .color(crate::theme::semantic::ORANGE),
                        );
                    } else {
                        ui.label(format!("Mean {}: {:.4}", gof_label, mean_chi2));
                    }
                    let quality = nereids_analysis::Quality::from_reduced(
                        Some(mean_chi2),
                        uncertainty_is_estimated && counts.is_none(),
                    );
                    if quality == nereids_analysis::Quality::Unweighted {
                        ui.label("Not judged: unweighted fit");
                    } else {
                        design::badge(ui, &format!("{mean_chi2:.2}"), badge(quality));
                    }
                });
                if uncertainty_is_estimated {
                    ui.label(
                        egui::RichText::new("Standard errors scaled by the residual variance")
                            .small()
                            .color(crate::theme::semantic::ORANGE),
                    );
                }
            }

            if let Some(mean_t) = result
                .temperature_plane()
                .and_then(|m| nereids_analysis::map_mean(m, &result.converged_map))
            {
                ui.label(format!("Mean temperature: {mean_t:.1} K"));
            }
            for (i, label) in result.isotope_labels.iter().enumerate() {
                if let Some(mean) = result
                    .density_plane(i, false)
                    .and_then(|m| nereids_analysis::map_mean(m, &result.converged_map))
                {
                    ui.label(format!("{label}: mean density = {mean:.4e} atoms/barn"));
                }
            }
        },
    );
}

/// Per-tile toolbelt: colormap selector, colorbar toggle, save PNG.
///
/// Takes split borrows to avoid conflicting with `&state.spatial_result`
/// references held by the caller (density map data lives in spatial_result).
/// The PNG save itself happens in [`save_tile_png`] when the dialog
/// resolves through the dispatcher.
pub(crate) fn tile_toolbelt(
    ui: &mut egui::Ui,
    tile_idx: usize,
    label: &str,
    tile_display: &mut [TileDisplayState],
    dialogs: &mut crate::file_dialog::FileDialogs,
) {
    ui.horizontal(|ui| {
        if let Some(tile) = tile_display.get_mut(tile_idx) {
            let current_label = tile.colormap.label();
            egui::ComboBox::from_id_salt(format!("cmap_{tile_idx}"))
                .selected_text(current_label)
                .width(80.0)
                .show_ui(ui, |ui| {
                    for cmap in Colormap::ALL {
                        ui.selectable_value(&mut tile.colormap, cmap, cmap.label());
                    }
                });
        }

        if ui.small_button("Save PNG").clicked() {
            dialogs.save_file(
                crate::file_dialog::DialogIntent::SaveTilePng {
                    tile_idx,
                    label: label.to_string(),
                },
                crate::file_dialog::DialogOptions {
                    file_name: Some(format!("{label}.png")),
                    filters: vec![("PNG", &["png"])],
                    ..Default::default()
                },
            );
        }
    });
}

/// Save a density or temperature tile as a colormapped PNG.
pub(crate) fn save_tile_png(
    state: &mut AppState,
    tile_idx: usize,
    label: &str,
    path: &std::path::Path,
) {
    let msg = {
        let Some(result) = state.spatial_result.as_ref() else {
            state.status_message = "PNG save error: no results available".into();
            return;
        };
        let n_density = result.density_count().min(result.isotope_labels.len());
        let (data, current_label) = if tile_idx < n_density {
            (
                result.density_plane(tile_idx, false),
                result.isotope_labels.get(tile_idx).map(String::as_str),
            )
        } else if tile_idx == n_density {
            (
                result.temperature_plane(),
                result
                    .temperature_plane()
                    .is_some()
                    .then_some("temperature"),
            )
        } else if tile_idx == n_density + 1 && result.report.is_some() {
            (Some(&result.chi_squared_map), Some("fit-quality"))
        } else {
            (None, None)
        };
        let Some(data) = data else {
            state.status_message = format!("PNG save error: tile {tile_idx} no longer exists");
            return;
        };
        if current_label != Some(label) {
            state.status_message = format!(
                "PNG not saved: results changed since the dialog was opened \
                 ('{label}' is no longer tile {tile_idx})"
            );
            return;
        }
        let colormap = state
            .tile_display
            .get(tile_idx)
            .map_or(Colormap::Viridis, |t| t.colormap);
        let rgba = render_to_rgba(data, colormap, Some(result));
        let (h, w) = (data.shape()[0] as u32, data.shape()[1] as u32);
        match image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8) {
            Ok(()) => format!("Saved PNG: {}", path.display()),
            Err(e) => format!("PNG save error: {e}"),
        }
    };
    state.status_message = msg;
}

/// Draw a vertical colorbar gradient strip next to an image.
pub(crate) fn draw_colorbar(ui: &mut egui::Ui, data: &ndarray::Array2<f64>, colormap: Colormap) {
    let bar_width = 16.0;
    let bar_height = 128.0;
    let n_steps = 64;

    let (vmin, vmax) = data_range(data);

    let (response, painter) = ui.allocate_painter(
        egui::Vec2::new(bar_width + 50.0, bar_height),
        egui::Sense::hover(),
    );
    let rect = response.rect;
    let bar_rect = egui::Rect::from_min_size(rect.min, egui::Vec2::new(bar_width, bar_height));

    let step_height = bar_height / n_steps as f32;
    for i in 0..n_steps {
        let t = 1.0 - (i as f64 / (n_steps - 1) as f64);
        let (r, g, b) = apply_colormap(colormap, t);
        let y0 = bar_rect.top() + i as f32 * step_height;
        let step_rect = egui::Rect::from_min_size(
            egui::pos2(bar_rect.left(), y0),
            egui::Vec2::new(bar_width, step_height),
        );
        painter.rect_filled(step_rect, 0.0, egui::Color32::from_rgb(r, g, b));
    }

    painter.rect_stroke(
        bar_rect,
        0.0,
        egui::Stroke::new(1.0_f32, egui::Color32::GRAY),
        egui::StrokeKind::Outside,
    );

    let label_x = bar_rect.right() + 4.0;
    painter.text(
        egui::pos2(label_x, bar_rect.top()),
        egui::Align2::LEFT_TOP,
        format!("{vmax:.2e}"),
        egui::FontId::proportional(10.0),
        ui.visuals().text_color(),
    );
    painter.text(
        egui::pos2(label_x, bar_rect.bottom()),
        egui::Align2::LEFT_BOTTOM,
        format!("{vmin:.2e}"),
        egui::FontId::proportional(10.0),
        ui.visuals().text_color(),
    );
}

/// Pixel inspector: shows per-isotope density at the selected pixel.
pub(crate) fn pixel_inspector(ui: &mut egui::Ui, state: &AppState) {
    let (y, x) = match state.display_pixel() {
        Some(px) => px,
        None => return,
    };

    let result = match state.spatial_result {
        Some(ref r) => r,
        None => return,
    };

    let shape = result.converged_map.shape();
    if y >= shape[0] || x >= shape[1] {
        return;
    }

    use crate::widgets::image_view::{MASKED, UNFITTED, status_color};
    if let Some(color) = status_color(result, y, x) {
        let status = match color {
            MASKED => "Masked",
            UNFITTED => "Unfitted",
            _ => "Failed",
        };
        ui.label(format!("Pixel ({y}, {x}) · {status}"));
        if let Some(Err(error)) = result.report.as_ref().and_then(|r| r.pixel(y, x)) {
            ui.label(error.to_string());
        }
        return;
    }
    let converged = result.converged_map[[y, x]];
    let loaded = crate::guided::analyze::map_pixel(state, y, x);
    let report = loaded.as_deref();
    let conv_badge = if let Some(message) = report.and_then(|r| nereids_analysis::fit_caution(r)) {
        Some((message, BadgeVariant::Orange))
    } else if converged {
        Some(("Converged", BadgeVariant::Green))
    } else {
        Some(("NOT converged", BadgeVariant::Red))
    };

    design::card_with_header(
        ui,
        &format!("Pixel Inspector ({}, {})", y, x),
        conv_badge,
        |ui| {
            if let Some(report) = report {
                parameter_list(ui, report);
            }
            let (pixel_label, chi) = if let Some(fits) = &state.counts_spatial {
                if let Some(Err(e)) = fits.pixel(y, x) {
                    ui.label(e.to_string());
                }
                (
                    "Fit quality (half deviance)",
                    fits.pixel_statistic((y, x))
                        .half_deviance()
                        .unwrap_or(f64::NAN),
                )
            } else {
                (
                    "Fit quality (reduced chi-square)",
                    result.chi_squared_map[[y, x]],
                )
            };
            if result
                .report
                .as_ref()
                .map_or(state.uncertainty_is_estimated, |m| m.unweighted)
            {
                let text = if chi.is_finite() {
                    format!("{pixel_label} = {chi:.4} (approx.)")
                } else {
                    format!("{pixel_label} = \u{2014}")
                };
                ui.label(egui::RichText::new(text).color(crate::theme::semantic::ORANGE));
            } else if chi.is_finite() {
                ui.label(format!("{pixel_label} = {chi:.4}"));
            } else {
                ui.label(format!("{pixel_label} = \u{2014}"));
            }

            if let Some(t_map) = result.temperature_plane() {
                let t = t_map[[y, x]];
                if t.is_finite() {
                    ui.label(format!("  T = {t:.1} K"));
                }
            }

            for (i, label) in result.isotope_labels.iter().enumerate() {
                if let Some(map) = result.density_plane(i, false) {
                    let density = map[[y, x]];
                    if !density.is_finite() {
                        ui.label(format!("  {}: \u{2014} atoms/barn", label));
                    } else {
                        let unc = result.density_plane(i, true).map(|u| u[[y, x]]).map_or(
                            "N/A".to_string(),
                            |u| {
                                if u.is_finite() {
                                    format!("{:.2e}", u)
                                } else {
                                    "N/A".to_string()
                                }
                            },
                        );
                        ui.label(format!(
                            "  {}: {:.6e} +/- {} atoms/barn",
                            label, density, unc
                        ));
                    }
                }
            }
        },
    );
}

/// Execute the export based on the selected format.
pub(crate) fn run_export(state: &mut AppState) {
    let dir = match state.export_directory {
        Some(ref d) => d.clone(),
        None => return,
    };

    let result = if let Some(report) = state
        .pixel_fit_result
        .as_ref()
        .filter(|_| !state.inspecting_map())
        .and_then(|r| r.report.as_ref())
    {
        export_fit(&dir, report)
    } else if let Some(maps) = &state.spatial_result {
        write_export(&dir, state, maps)
    } else {
        Err("This project has no fit report. Run the fit again.".into())
    };

    match result {
        Ok(msg) => {
            state.export_status = Some(msg.clone());
            state.log_provenance(
                ProvenanceEventKind::Exported,
                format!(
                    "Exported {} to {}",
                    if state.pixel_fit_result.is_some() && !state.inspecting_map() {
                        "fit report"
                    } else {
                        state.export_format.label()
                    },
                    dir.display()
                ),
            );
        }
        Err(e) => {
            state.export_status = Some(format!("Error: {e}"));
        }
    }
}

fn export_fit(
    dir: &std::path::Path,
    report: &nereids_analysis::FitReport,
) -> Result<String, String> {
    let stage = tempfile::tempdir_in(dir).map_err(|e| e.to_string())?;
    let file = stage.path().join("fit.json");
    let data = serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?;
    std::fs::write(&file, data).map_err(|e| e.to_string())?;
    publish_files(dir, &[file], |src, dst| std::fs::rename(src, dst))?;
    Ok(format!("Exported fit.json to {}", dir.display()))
}

fn write_export(
    dir: &std::path::Path,
    state: &AppState,
    maps: &crate::fit_display::MapDisplay,
) -> Result<String, String> {
    let labels = &maps.isotope_labels;
    if labels.len() != maps.density_count() {
        return Err("Every density map requires a fit-result label".into());
    }
    let mut seen = std::collections::HashSet::new();
    for label in labels {
        if std::path::Path::new(label)
            .file_name()
            .and_then(|s| s.to_str())
            != Some(label)
            || label.contains(['/', '\\'])
            || !seen.insert(label.to_lowercase())
        {
            return Err(format!("Invalid or duplicate fit-result label: {label}"));
        }
    }

    let planes = |errors| {
        (0..maps.density_count())
            .map(|i| maps.density_plane(i, errors).cloned())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| "The map has no estimate for a fitted group.".to_owned())
    };
    let density = planes(false)?;
    let staging = tempfile::tempdir_in(dir).map_err(|e| e.to_string())?;
    let stage = staging.path();
    match state.export_format {
        ExportFormat::Tiff => export_tiff(stage, &density, labels, maps.temperature_plane())?,
        ExportFormat::Hdf5 => export_hdf5(
            stage,
            maps,
            state.counts_spatial.as_ref(),
            labels,
            &density,
            &planes(true)?,
        )?,
        ExportFormat::Markdown => export_markdown(
            stage,
            labels,
            &density,
            &maps.converged_map,
            maps.n_converged,
            maps.n_total,
            &state.provenance_log,
        )?,
    }
    let entries = std::fs::read_dir(stage)
        .and_then(|files| {
            files
                .map(|file| file.map(|f| f.path()))
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(|e| e.to_string())?;
    publish_files(dir, &entries, |src, dst| std::fs::rename(src, dst))?;
    Ok(format!(
        "Exported {} file(s) to {}",
        entries.len(),
        dir.display()
    ))
}

pub(crate) fn publish_files(
    dir: &std::path::Path,
    staged: &[std::path::PathBuf],
    rename: impl Fn(&std::path::Path, &std::path::Path) -> std::io::Result<()>,
) -> Result<(), String> {
    use std::fs::File;
    let mut published = Vec::new();
    for source in staged {
        let dest = dir.join(source.file_name().expect("staged directory entry"));
        let mut publish = || -> std::io::Result<()> {
            let mut reserved = File::create_new(&dest)?;
            published.push(dest.clone());
            if rename(source, &dest).is_err() {
                std::io::copy(&mut File::open(source)?, &mut reserved)?;
                reserved.sync_all()?;
            }
            Ok(())
        };
        if let Err(error) = publish() {
            let mut message = format!("{}: {error}", dest.display());
            for path in published {
                if let Err(error) = std::fs::remove_file(&path) {
                    message.push_str(&format!("; removing {}: {error}", path.display()));
                }
            }
            return Err(message);
        }
    }
    Ok(())
}

fn export_tiff(
    dir: &std::path::Path,
    density_maps: &[ndarray::Array2<f64>],
    labels: &[String],
    temperature_map: Option<&ndarray::Array2<f64>>,
) -> Result<(), String> {
    for (map, label) in density_maps.iter().zip(labels) {
        if dir.join(format!("{label}_density.tiff")).exists() {
            return Err(format!("Duplicate density filename for {label}"));
        }
        nereids_io::export::export_density_tiff(dir, map, label).map_err(|e| e.to_string())?;
    }
    if let Some(t_map) = temperature_map {
        nereids_io::export::export_map_tiff(dir, t_map, "temperature")
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn export_hdf5(
    dir: &std::path::Path,
    maps: &crate::fit_display::MapDisplay,
    counts: Option<&crate::counts::PixelFits>,
    labels: &[String],
    density: &[ndarray::Array2<f64>],
    uncertainty: &[ndarray::Array2<f64>],
) -> Result<(), String> {
    let path = dir.join("nereids_results.hdf5");
    let half_deviance;
    let degrees_of_freedom;
    let stats = if let Some(fits) = counts {
        (half_deviance, degrees_of_freedom) = nereids_analysis::counts_statistic_maps(fits);
        vec![
            ("half_deviance", &half_deviance),
            ("degrees_of_freedom", &degrees_of_freedom),
        ]
    } else {
        vec![("chi_squared", &maps.chi_squared_map)]
    };
    nereids_io::export::export_fit_maps_hdf5(
        &path,
        density,
        uncertainty,
        &stats,
        &maps.converged_map,
        labels,
        maps.temperature_plane(),
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

fn export_markdown(
    dir: &std::path::Path,
    labels: &[String],
    density_maps: &[ndarray::Array2<f64>],
    converged_map: &ndarray::Array2<bool>,
    n_converged: usize,
    n_total: usize,
    provenance_log: &[crate::state::ProvenanceEvent],
) -> Result<(), String> {
    let path = dir.join("nereids_report.md");
    let provenance: Vec<(String, String)> = provenance_log
        .iter()
        .map(|ev| (ev.formatted_timestamp(), ev.message.clone()))
        .collect();
    nereids_io::export::export_markdown_report(
        &path,
        labels,
        density_maps,
        converged_map,
        n_converged,
        n_total,
        &provenance,
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

pub(crate) fn fit_status(
    result: &crate::fit_display::SpectrumDisplay,
) -> (&'static str, egui::Color32) {
    if let Some(message) = result
        .report
        .as_deref()
        .and_then(nereids_analysis::fit_caution)
    {
        (message, crate::theme::semantic::ORANGE)
    } else if result.converged {
        ("Converged", crate::theme::semantic::GREEN)
    } else {
        ("NOT converged", crate::theme::semantic::RED)
    }
}

pub(crate) fn parameter_list(ui: &mut egui::Ui, report: &nereids_analysis::FitReport) {
    use nereids_analysis::Bound;
    for e in report.estimates.iter().filter(|e| e.bound != Bound::Fixed) {
        let state = if report.undetermined.contains(&e.name) {
            "undetermined"
        } else {
            match e.bound {
                Bound::Free => "free",
                Bound::Lower => "at lower bound",
                Bound::Upper => "at upper bound",
                Bound::Fixed => unreachable!(),
            }
        };
        let error = e
            .standard_error
            .map_or_else(|| "unavailable".into(), |s| format!("{s:.4e}"));
        ui.label(format!(
            "{} = {:.4e}, standard error {error} ({state})",
            e.name, e.value
        ));
    }
    if report.dropped_bins > 0 {
        ui.label(format!("Dropped bins: {}", report.dropped_bins));
    }
}
