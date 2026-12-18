use crate::notice::operation::FileError;
use crate::quantity as q;
use crate::state::{AppState, Colormap, ExportFormat, ProvenanceEventKind, TileDisplayState};
use crate::widgets::design;
use crate::widgets::image_view::{apply_colormap, data_range, render_to_rgba};
use nereids_io::error::IoError;
use nereids_io::project::settings::SavedMetric;

/// Summary statistics card showing convergence and density stats.
pub(crate) fn summary_card(ui: &mut egui::Ui, result: &crate::fit_display::MapDisplay) {
    design::card_with_header(ui, "Summary Statistics", None, |ui| {
        if result.partial() {
            ui.label(crate::state::MAP_CANCELLED);
        }
        super::analyze::results::result_notes(ui, result.notes.clone());
        ui.label(result.outcomes().to_string());
        for line in &result.error_summary.lines {
            ui.label(line);
        }
        if let Some(map) = &result.report {
            if let Some(note) = map_bound_note(map) {
                ui.label(note);
            }
            for span in &map.provenance.extensions {
                ui.label(span.to_string());
            }
        }
        let warning = result
            .report
            .as_ref()
            .and_then(|r| r.weight_warning.as_deref());
        if let Some(warning) = warning {
            ui.label(warning);
        }
        ui.label(nereids_io::export::MAP_STATISTICS);

        if let Some(mean_chi2) =
            nereids_analysis::map_mean(&result.chi_squared_map, &result.converged_map)
        {
            ui.label(format!(
                "Mean {} {}",
                q::saved_metric(result.metric),
                q::QUALITY.value(mean_chi2)
            ));
            if result.metric == SavedMetric::Unscaled {
                ui.label("Unweighted, no reference");
            } else if result.metric == SavedMetric::Unweighted && warning.is_none() {
                ui.label(
                    egui::RichText::new("Standard errors scaled by the residual variance")
                        .small()
                        .color(crate::theme::ThemeColors::from_ctx(ui.ctx()).warning),
                );
            }
        }

        if let Some(mean_t) = result
            .temperature_plane()
            .and_then(|m| nereids_analysis::map_mean(m, &result.converged_map))
        {
            ui.label(format!(
                "Mean {} {}",
                q::TEMPERATURE.name,
                q::TEMPERATURE.with_unit(mean_t)
            ));
        }
        for (i, label) in result.isotope_labels.iter().enumerate() {
            if let Some(mean) = result
                .density_plane(i, false)
                .and_then(|m| nereids_analysis::map_mean(m, &result.converged_map))
            {
                ui.label(format!(
                    "{label} · Mean {} {}",
                    q::DENSITY.name,
                    q::DENSITY.with_unit(mean)
                ));
            }
        }
    });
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
    busy: bool,
) {
    ui.horizontal(|ui| {
        if let Some(tile) = tile_display.get_mut(tile_idx) {
            let current_label = tile.colormap.label();
            design::field(ui, "Palette", "", "", |ui| {
                egui::ComboBox::from_id_salt(format!("cmap_{tile_idx}"))
                    .selected_text(current_label)
                    .width(80.0)
                    .show_ui(ui, |ui| {
                        for cmap in Colormap::ALL {
                            ui.selectable_value(&mut tile.colormap, cmap, cmap.label());
                        }
                    })
                    .response
            });
        }

        if crate::theme::control(
            ui,
            !busy,
            egui::Button::new(if busy {
                "Save PNG · wait for job"
            } else {
                "Save PNG"
            })
            .small(),
        )
        .clicked()
        {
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
    let mut changed = |detail| {
        state.notices.io(
            crate::notice::Operation::Export,
            FileError::ChangedTile(detail),
        )
    };
    let msg = {
        let Some(result) = state.spatial_result.as_ref() else {
            changed("PNG save error: no results available".into());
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
            changed(format!("PNG save error: tile {tile_idx} no longer exists"));
            return;
        };
        if current_label != Some(label) {
            changed(format!(
                "PNG not saved: results changed since the dialog was opened \
                 ('{label}' is no longer tile {tile_idx})"
            ));
            return;
        }
        let colormap = state
            .tile_display
            .get(tile_idx)
            .map_or(Colormap::Viridis, |t| t.colormap);
        let rgba = render_to_rgba(data, colormap, Some(result), false);
        let (h, w) = (data.shape()[0] as u32, data.shape()[1] as u32);
        let save = || -> Result<(), FileError> {
            let stage =
                tempfile::tempdir_in(path.parent().unwrap_or_else(|| std::path::Path::new(".")))
                    .map_err(FileError::Destination)?;
            let file = stage.path().join(
                path.file_name()
                    .ok_or_else(|| IoError::WriteError("Invalid filename".into()))?,
            );
            image::save_buffer(&file, &rgba, w, h, image::ColorType::Rgba8)
                .map_err(|e| IoError::WriteError(e.to_string()))?;
            state.progress.publish().map_err(IoError::WriteError)?;
            publish_files(
                path.parent().unwrap_or_else(|| std::path::Path::new(".")),
                &[file],
                |a, b| std::fs::rename(a, b),
            )
            .map_err(FileError::Destination)
        };
        match save() {
            Ok(()) => format!("Saved PNG: {}", path.display()),
            Err(e) => return state.notices.io(crate::notice::Operation::Export, e),
        }
    };
    state.notices.info(msg);
}

/// Draw a vertical colorbar gradient strip next to an image.
pub(crate) fn draw_colorbar(
    quantity: q::Quantity,
    ui: &mut egui::Ui,
    data: &ndarray::Array2<f64>,
    colormap: Colormap,
    bar_height: f32,
) {
    let bar_width = 16.0;
    let n_steps = 64;

    let (vmin, vmax) = data_range(data);

    let font = egui::FontId::proportional(crate::theme::size(ui, 10.0));
    let [low, high] = [vmin, vmax].map(|v| {
        ui.painter()
            .layout_no_wrap(quantity.value(v), font.clone(), ui.visuals().text_color())
    });
    let width = low.size().x.max(high.size().x).ceil();
    let (response, painter) = ui.allocate_painter(
        egui::Vec2::new(bar_width + 6. + width, bar_height),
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
        painter.rect_filled(step_rect, 0.0, crate::theme::map_color((r, g, b)));
    }

    painter.rect_stroke(
        bar_rect,
        0.0,
        egui::Stroke::new(
            1.0_f32,
            crate::theme::ThemeColors::from_ctx(ui.ctx()).border,
        ),
        egui::StrokeKind::Outside,
    );

    let label_x = bar_rect.right() + 4.0;
    let top = egui::pos2(label_x, bar_rect.top());
    let bottom = egui::pos2(label_x, bar_rect.bottom() - low.size().y);
    #[cfg(test)]
    ui.data_mut(|d| {
        d.insert_temp(
            egui::Id::new("map label bounds"),
            (
                rect,
                [
                    egui::Rect::from_min_size(top, high.size()),
                    egui::Rect::from_min_size(bottom, low.size()),
                ],
            ),
        )
    });
    painter.galley(top, high, ui.visuals().text_color());
    painter.galley(bottom, low, ui.visuals().text_color());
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

    use crate::widgets::image_view::{pixel_word, status_color};
    let color = status_color(result, y, x);
    ui.label(format!("Pixel ({y}, {x}) · {}", pixel_word(color)));
    if color.is_some() {
        if let Some(Err(error)) = result.report.as_ref().and_then(|r| r.pixel(y, x)) {
            ui.label(error.to_string());
        }
        return;
    }
    if let Some(fit) = super::analyze::selected_pixel_fit_result_for_overlay(state, y, x) {
        super::analyze::results::fit_results_panel(ui, state, &fit);
    } else {
        ui.label("No fit report for this pixel.");
    }
}

pub(crate) fn run_export(state: &mut AppState) {
    run_export_as(state, 1);
}

pub(crate) fn run_export_as(state: &mut AppState, number: usize) {
    use crate::notice::Operation::Export;
    use FileError::Destination;
    let dir = match state.export_directory {
        Some(ref d) => d.clone(),
        None => return,
    };

    if dir.is_file() {
        return state
            .notices
            .io(Export, IoError::NotADirectory(dir.display().to_string()));
    }
    let staging = match tempfile::tempdir_in(&dir) {
        Ok(stage) => stage,
        Err(error) => {
            return state
                .notices
                .io(crate::notice::Operation::Export, Destination(error));
        }
    };
    let format = state.export_kind();
    let result = if let Some(maps) = state.spatial_result.as_ref().filter(|_| format.is_some()) {
        let folder = (number > 1).then(|| format!("maps-{number}"));
        write_export(&dir, staging.path(), folder.as_deref(), state, maps)
    } else if let Some(report) = state
        .pixel_fit_result
        .as_ref()
        .and_then(|r| r.report.as_ref())
    {
        let name = if number == 1 {
            "fit.json".to_owned()
        } else {
            format!("fit-{number}.json")
        };
        let mut report = (**report).clone();
        super::analyze::run::export_observations(state, &mut report)
            .and_then(|()| export_fit(&dir, staging.path(), &name, &report, &state.progress))
            .map_err(Destination)
    } else {
        return state.notices.io(
            Export,
            FileError::MissingReport {
                map: state.spatial_result.is_some(),
            },
        );
    };

    match result {
        Ok(msg) => {
            state.notices.info(msg);
            state.log_provenance(
                ProvenanceEventKind::Exported,
                format!(
                    "Exported {} to {}",
                    if format.is_none() {
                        "fit report"
                    } else {
                        state.export_format.label()
                    },
                    dir.display()
                ),
            );
        }
        Err(Destination(e)) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let next = (2..)
                .find(|i| {
                    let candidate = match format {
                        Some(_) => format!("maps-{i}"),
                        None => format!("fit-{i}.json"),
                    };
                    dir.join(candidate).symlink_metadata().is_err()
                })
                .unwrap();
            state.notices.warn(
                &format!("Nothing was exported because {e} already exists."),
                e.to_string(),
                crate::notice::Action::ExportAs(format, next),
            );
        }
        Err(e) => {
            state.notices.io(Export, e);
        }
    }
}

fn export_json(record: &impl serde::Serialize) -> serde_json::Result<Vec<u8>> {
    #[derive(serde::Serialize)]
    struct Document<T> {
        schema_version: &'static str,
        writer_version: &'static str,
        #[serde(flatten)]
        record: T,
    }
    serde_json::to_vec_pretty(&Document {
        schema_version: nereids_io::export::SCHEMA_VERSION,
        writer_version: env!("CARGO_PKG_VERSION"),
        record,
    })
}

fn export_fit(
    dir: &std::path::Path,
    stage: &std::path::Path,
    name: &str,
    report: &nereids_analysis::FitReport,
    progress: &crate::jobs::Progress,
) -> std::io::Result<String> {
    let file = stage.join(name);
    let data = export_json(report)?;
    std::fs::write(&file, data)?;
    progress.publish().map_err(std::io::Error::other)?;
    publish_files(dir, &[file], |src, dst| std::fs::rename(src, dst))?;
    Ok(format!("Exported {name} to {}", dir.display()))
}

fn write_export(
    dir: &std::path::Path,
    stage: &std::path::Path,
    folder: Option<&str>,
    state: &AppState,
    maps: &crate::fit_display::MapDisplay,
) -> Result<String, FileError> {
    let labels = &maps.isotope_labels;
    if labels.len() != maps.density_count() {
        return Err(FileError::ExportData(q::MISSING_LABEL.into()));
    }
    let planes = |errors| {
        (0..maps.density_count())
            .map(|i| maps.density_plane(i, errors).cloned())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                FileError::ExportData("The map has no estimate for a fitted group.".into())
            })
    };
    let density = planes(false)?;
    let model = maps
        .report
        .as_ref()
        .map_or(state.temperature_model.as_str(), |r| {
            r.provenance.temperature_model.as_str()
        });

    match state.export_format {
        ExportFormat::Tiff => {
            export_tiff(stage, &density, labels, maps.temperature_plane(), model)?
        }
        ExportFormat::Hdf5 => export_hdf5(
            stage,
            maps,
            state.counts_spatial.as_ref(),
            labels,
            &density,
            &planes(true)?,
            model,
        )?,
        ExportFormat::Markdown => {
            let mut names = labels.clone();
            if let Some(report) = &maps.report {
                for (name, group) in names
                    .iter_mut()
                    .zip(&report.provenance.settings.spectrum.groups)
                {
                    if let Some(info) = &group.subset {
                        let mode = match info.mode {
                            nereids_core::types::SubsetMode::Natural => "natural",
                            nereids_core::types::SubsetMode::Renormalized => "renormalized",
                        };
                        name.push_str(&format!(" ({mode}, F={})", info.retained_fraction));
                    }
                }
            }
            export_markdown(stage, &names, &density, maps, &state.provenance_log)?
        }
    }
    if let Some(report) = &maps.report {
        let data =
            export_json(&report.provenance).map_err(|e| IoError::WriteError(e.to_string()))?;
        std::fs::write(stage.join("fit-settings.json"), data).map_err(FileError::Destination)?;
    }
    let entries = std::fs::read_dir(stage)
        .and_then(|files| {
            files
                .map(|file| file.map(|f| f.path()))
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(FileError::Destination)?;
    state.progress.publish().map_err(IoError::WriteError)?;
    let destination = if let Some(name) = folder {
        let path = dir.join(name);
        std::fs::create_dir(&path)
            .map_err(|e| FileError::Destination(destination_error(&path, e)))?;
        path
    } else {
        dir.to_owned()
    };
    if let Err(e) = publish_files(&destination, &entries, |src, dst| std::fs::rename(src, dst)) {
        if folder.is_some()
            && let Err(cleanup) = std::fs::remove_dir(&destination)
        {
            tracing::error!(path=%destination.display(), %cleanup,"Could not remove export folder");
        }
        return Err(FileError::Destination(e));
    }
    Ok(format!(
        "Exported {} file(s) to {}",
        entries.len(),
        destination.display()
    ))
}

fn destination_error(path: &std::path::Path, error: std::io::Error) -> std::io::Error {
    if error.kind() == std::io::ErrorKind::AlreadyExists {
        return std::io::Error::new(
            error.kind(),
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        );
    }
    std::io::Error::new(error.kind(), format!("{}: {error}", path.display()))
}

pub(crate) fn publish_files(
    dir: &std::path::Path,
    staged: &[std::path::PathBuf],
    rename: impl Fn(&std::path::Path, &std::path::Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    publish_with(dir, staged, |path| std::fs::File::create_new(path), rename)
}

pub(crate) fn publish_with(
    dir: &std::path::Path,
    staged: &[std::path::PathBuf],
    reserve: impl Fn(&std::path::Path) -> std::io::Result<std::fs::File>,
    rename: impl Fn(&std::path::Path, &std::path::Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::fs::File;
    let mut published = Vec::new();
    for source in staged {
        let dest = dir.join(source.file_name().expect("staged directory entry"));
        let mut publish = || -> std::io::Result<()> {
            let mut reserved = reserve(&dest)?;
            published.push(dest.clone());
            if rename(source, &dest).is_err() {
                std::io::copy(&mut File::open(source)?, &mut reserved)?;
                reserved.sync_all()?;
            }
            Ok(())
        };
        if let Err(error) = publish() {
            let failure = destination_error(&dest, error);
            for path in published {
                if let Err(error) = std::fs::remove_file(&path) {
                    tracing::error!(path=%path.display(), %error,"Could not remove partial export");
                }
            }
            return Err(failure);
        }
    }
    Ok(())
}

fn export_tiff(
    dir: &std::path::Path,
    density_maps: &[ndarray::Array2<f64>],
    labels: &[String],
    temperature_map: Option<&ndarray::Array2<f64>>,
    model: &str,
) -> Result<(), FileError> {
    let keys = nereids_io::export::density_tiff_keys(labels);
    let names: std::collections::BTreeMap<_, _> = keys.iter().zip(labels).collect();
    let data = serde_json::to_vec_pretty(&names).map_err(|e| IoError::WriteError(e.to_string()))?;
    std::fs::write(dir.join("tiff-labels.json"), data).map_err(FileError::Destination)?;
    for (map, label) in density_maps.iter().zip(&keys) {
        if dir.join(format!("{label}_density.tiff")).exists() {
            return Err(FileError::ExportData(format!(
                "Duplicate {} filename for {label}",
                q::DENSITY.name.to_lowercase()
            )));
        }
        nereids_io::export::export_density_tiff(dir, map, label)?;
    }
    if let Some(t_map) = temperature_map {
        std::fs::write(dir.join("temperature-model.txt"), model).map_err(FileError::Destination)?;
        nereids_io::export::export_map_tiff(dir, t_map, "temperature")?;
    }
    Ok(())
}

pub(crate) fn export_hdf5(
    dir: &std::path::Path,
    maps: &crate::fit_display::MapDisplay,
    counts: Option<&crate::counts::PixelFits>,
    labels: &[String],
    density: &[ndarray::Array2<f64>],
    uncertainty: &[ndarray::Array2<f64>],
    model: &str,
) -> Result<(), IoError> {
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
        let name = match maps.metric {
            SavedMetric::Deviance => "reduced_deviance",
            SavedMetric::Unknown => "reduced_statistic",
            _ => "chi_squared",
        };
        vec![(name, &maps.chi_squared_map)]
    };
    if model == nereids_analysis::TEMPERATURE_MODEL {
        nereids_io::export::export_fit_maps_hdf5(
            &path,
            density,
            uncertainty,
            &stats,
            &maps.converged_map,
            labels,
            maps.temperature_plane(),
        )?;
    } else {
        nereids_io::export::export_labeled_maps_hdf5(
            &path,
            density,
            uncertainty,
            &stats,
            &maps.converged_map,
            labels,
            maps.temperature_plane().map(|plane| (plane, model)),
        )?;
    }
    if let Some(map) = &maps.report {
        let summary = serde_json::to_vec(&maps.error_summary)
            .map_err(|e| IoError::WriteError(e.to_string()))?;
        nereids_io::export::export_error_records(&path, map, &summary)?;
    }
    Ok(())
}

pub(crate) fn map_bound_note(map: &nereids_analysis::MapReport) -> Option<String> {
    let mut notes = Vec::new();
    for name in &map.held_bound_parameters {
        let limit = if map.held_default_bound_parameters.contains(name) {
            "a default limit"
        } else {
            "a limit"
        };
        notes.push(format!(
            "The region fit reached {limit} for {name}. All pixels use this value."
        ));
    }
    notes.extend(pixel_bound_note(map));
    (!notes.is_empty()).then(|| notes.join(" "))
}

fn pixel_bound_note(map: &nereids_analysis::MapReport) -> Option<String> {
    let names = &map.default_bound_parameters;
    (!names.is_empty()).then(|| {
        format!(
            "Held by a default bound in one or more pixels: {}.",
            names.join(", ")
        )
    })
}

pub(crate) fn export_markdown(
    dir: &std::path::Path,
    labels: &[String],
    density_maps: &[ndarray::Array2<f64>],
    maps: &crate::fit_display::MapDisplay,
    provenance_log: &[crate::state::ProvenanceEvent],
) -> Result<(), IoError> {
    let path = dir.join("nereids_report.md");
    let mut provenance: Vec<(String, String)> = provenance_log
        .iter()
        .map(|ev| (ev.formatted_timestamp(), ev.message.clone()))
        .collect();
    if let Some(limit) = maps
        .report
        .as_ref()
        .and_then(|m| m.provenance.scattering_limit.as_ref())
    {
        provenance.push(("Scattering".into(), limit.warning.clone()));
    }
    if let Some(warning) = maps.report.as_ref().and_then(|m| m.weight_warning.as_ref()) {
        provenance.push(("Transmission weights".into(), warning.clone()));
    }
    if let Some(note) = maps.report.as_deref().and_then(map_bound_note) {
        provenance.push(("Fit bounds".into(), note));
    }
    if let Some(mean) = maps
        .temperature_plane()
        .and_then(|v| nereids_analysis::map_mean(v, &maps.converged_map))
    {
        provenance.push((
            "Mean free-gas effective temperature".into(),
            format!("{mean:.6e} K"),
        ));
    }
    if let Some(map) = &maps.report {
        let notes = nereids_analysis::presentation::map(map);
        provenance.extend(
            notes
                .cautions
                .into_iter()
                .chain(notes.details)
                .map(|s| ("Map".into(), s)),
        );
    }
    provenance.extend(
        maps.error_summary
            .lines
            .iter()
            .map(|s| ("Pixel errors".into(), s.clone())),
    );
    nereids_io::export::export_markdown_summary(
        &path,
        labels,
        density_maps,
        &maps.converged_map,
        maps.outcomes(),
        &provenance,
    )
}

pub(crate) fn fit_status(
    ui: &egui::Ui,
    result: &crate::fit_display::SpectrumDisplay,
) -> (&'static str, egui::Color32) {
    if let Some(message) = result
        .report
        .as_deref()
        .and_then(nereids_analysis::fit_caution)
    {
        (
            message,
            crate::theme::ThemeColors::from_ctx(ui.ctx()).warning,
        )
    } else if result.converged {
        (
            "Optimizer converged",
            crate::theme::ThemeColors::from_ctx(ui.ctx()).success,
        )
    } else {
        (
            "Optimizer did not converge",
            crate::theme::ThemeColors::from_ctx(ui.ctx()).error,
        )
    }
}

pub(crate) fn quality(report: &nereids_analysis::FitReport) -> String {
    q::quality(report)
}

pub(crate) fn saved_summary(kind: SavedMetric, converged: bool, reduced: Option<f64>) -> String {
    if !converged {
        return "Did not converge".into();
    }
    let metric = q::saved_metric(kind);
    let Some(value) = reduced.filter(|x| x.is_finite() && *x >= 0.) else {
        return format!("{metric} unavailable");
    };
    let reason = if matches!(kind, SavedMetric::Unweighted | SavedMetric::Unscaled) {
        "Unweighted, no reference"
    } else {
        "degrees of freedom unknown"
    };
    format!("{metric} {} · {reason}", q::QUALITY.value(value))
}
