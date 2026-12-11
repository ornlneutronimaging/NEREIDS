//! Shared result display widgets used by both Guided Results step and Studio mode.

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
    let pct = if result.n_total > 0 {
        100.0 * result.n_converged as f64 / result.n_total as f64
    } else {
        0.0
    };
    let conv_badge = if pct > 95.0 {
        BadgeVariant::Green
    } else if pct > 50.0 {
        BadgeVariant::Orange
    } else {
        BadgeVariant::Red
    };

    design::card_with_header(
        ui,
        "Summary Statistics",
        Some((&format!("{:.0}%", pct), conv_badge)),
        |ui| {
            ui.label(format!(
                "Converged: {} / {} ({:.1}%)",
                result.n_converged, result.n_total, pct
            ));

            let (gof_label, chi2_vals): (_, Vec<f64>) = if let Some(fits) = counts {
                (
                    "Half deviance",
                    fits.iter()
                        .flatten()
                        .filter_map(|r| r.as_ref().ok().map(|f| f.half_deviance))
                        .collect(),
                )
            } else {
                (
                    "chi2_r",
                    result
                        .chi_squared_map
                        .iter()
                        .copied()
                        .filter(|c| c.is_finite())
                        .collect(),
                )
            };
            if !chi2_vals.is_empty() {
                let mean_chi2: f64 = chi2_vals.iter().sum::<f64>() / chi2_vals.len() as f64;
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
                    let chi2_variant = if mean_chi2 < 2.0 {
                        BadgeVariant::Green
                    } else if mean_chi2 < 5.0 {
                        BadgeVariant::Orange
                    } else {
                        BadgeVariant::Red
                    };
                    let chi2_text = format!("{:.2}", mean_chi2);
                    design::badge(ui, &chi2_text, chi2_variant);
                });
                if uncertainty_is_estimated {
                    ui.label(
                        egui::RichText::new(
                            "⚠ chi² approximate (uncertainty estimated, not measured)",
                        )
                        .small()
                        .color(crate::theme::semantic::ORANGE),
                    );
                }
            }

            if let Some(ref t_map) = result.temperature_map {
                let (sum_t, count_t) = t_map.iter().zip(result.converged_map.iter()).fold(
                    (0.0_f64, 0_usize),
                    |(sum, count), (&t, &conv)| {
                        if conv && t.is_finite() {
                            (sum + t, count + 1)
                        } else {
                            (sum, count)
                        }
                    },
                );
                if count_t > 0 {
                    let mean_t = sum_t / count_t as f64;
                    ui.label(format!("Mean temperature: {mean_t:.1} K"));
                }
            }

            for (i, label) in result.isotope_labels.iter().enumerate() {
                if i < result.density_maps.len() {
                    let map = &result.density_maps[i];
                    let conv_vals: Vec<f64> = map
                        .iter()
                        .zip(result.converged_map.iter())
                        .filter(|&(_, &conv)| conv)
                        .map(|(&d, _)| d)
                        .filter(|&d| d.is_finite())
                        .collect();
                    if !conv_vals.is_empty() {
                        let mean: f64 = conv_vals.iter().sum::<f64>() / conv_vals.len() as f64;
                        ui.label(format!("{label}: mean density = {:.4e} atoms/barn", mean));
                    }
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

            ui.checkbox(&mut tile.show_colorbar, "Bar");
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
        let n_density = result.density_maps.len().min(result.isotope_labels.len());
        let (data, current_label) = if tile_idx < n_density {
            (
                result.density_maps.get(tile_idx),
                result.isotope_labels.get(tile_idx).map(String::as_str),
            )
        } else if tile_idx == n_density {
            (
                result.temperature_map.as_ref(),
                result.temperature_map.is_some().then_some("temperature"),
            )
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
        let rgba = render_to_rgba(data, colormap);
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
    let (y, x) = match state.selected_pixel {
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

    let converged = result.converged_map[[y, x]];
    let conv_badge = if converged {
        Some(("Converged", BadgeVariant::Green))
    } else {
        Some(("NOT converged", BadgeVariant::Red))
    };

    design::card_with_header(
        ui,
        &format!("Pixel Inspector ({}, {})", y, x),
        conv_badge,
        |ui| {
            let (pixel_label, chi) = if let Some(fits) = &state.counts_spatial {
                match &fits[[y, x]] {
                    Some(Ok(f)) => ("Half deviance", f.half_deviance),
                    Some(Err(e)) => {
                        ui.label(e.to_string());
                        ("Half deviance", f64::NAN)
                    }
                    None => ("Half deviance", f64::NAN),
                }
            } else {
                ("chi2_r", result.chi_squared_map[[y, x]])
            };
            if state.uncertainty_is_estimated {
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

            if let Some(ref t_map) = result.temperature_map {
                let t = t_map[[y, x]];
                if t.is_finite() {
                    ui.label(format!("  T = {t:.1} K"));
                }
            }

            let enabled: Vec<_> = state
                .isotope_entries
                .iter()
                .filter(|e| e.enabled && e.resonance_data.is_some())
                .collect();

            for (i, entry) in enabled.iter().enumerate() {
                if i < result.density_maps.len() {
                    let density = result.density_maps[i][[y, x]];
                    if !density.is_finite() {
                        ui.label(format!("  {}: \u{2014} atoms/barn", entry.symbol));
                    } else if state.uncertainty_is_estimated {
                        ui.label(format!("  {}: {:.6e} atoms/barn", entry.symbol, density));
                    } else {
                        let unc = result.uncertainty_maps.get(i).map(|u| u[[y, x]]).map_or(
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
                            entry.symbol, density, unc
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

    let Some(maps) = state.spatial_result.as_ref() else {
        return;
    };

    let result = write_export(&dir, state, maps);

    match result {
        Ok(msg) => {
            state.export_status = Some(msg.clone());
            state.log_provenance(
                ProvenanceEventKind::Exported,
                format!(
                    "Exported {} to {}",
                    state.export_format.label(),
                    dir.display()
                ),
            );
        }
        Err(e) => {
            state.export_status = Some(format!("Error: {e}"));
        }
    }
}

fn write_export(
    dir: &std::path::Path,
    state: &AppState,
    maps: &crate::fit_display::MapDisplay,
) -> Result<String, String> {
    let labels = &maps.isotope_labels;
    if labels.len() != maps.density_maps.len() {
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

    let staging = tempfile::tempdir_in(dir).map_err(|e| e.to_string())?;
    let stage = staging.path();
    match state.export_format {
        ExportFormat::Tiff => export_tiff(
            stage,
            &maps.density_maps,
            labels,
            maps.temperature_map.as_ref(),
        )?,
        ExportFormat::Hdf5 => export_hdf5(stage, maps, state.counts_spatial.as_ref(), labels)?,
        ExportFormat::Markdown => export_markdown(
            stage,
            labels,
            &maps.density_maps,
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
) -> Result<(), String> {
    let path = dir.join("nereids_results.hdf5");
    let half_deviance;
    let degrees_of_freedom;
    let stats = if let Some(fits) = counts {
        half_deviance = fits.map(|r| {
            r.as_ref()
                .and_then(|r| r.as_ref().ok())
                .map_or(f64::NAN, |f| f.half_deviance)
        });
        degrees_of_freedom = fits.map(|r| {
            r.as_ref()
                .and_then(|r| r.as_ref().ok())
                .map_or(f64::NAN, |f| f.degrees_of_freedom as f64)
        });
        vec![
            ("half_deviance", &half_deviance),
            ("degrees_of_freedom", &degrees_of_freedom),
        ]
    } else {
        vec![("chi_squared", &maps.chi_squared_map)]
    };
    nereids_io::export::export_fit_maps_hdf5(
        &path,
        &maps.density_maps,
        &maps.uncertainty_maps,
        &stats,
        &maps.converged_map,
        labels,
        maps.temperature_map.as_ref(),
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
