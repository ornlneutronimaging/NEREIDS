use crate::quantity as q;
use crate::state::{
    AppState, EndfStatus, InputMode, ProvenanceEventKind, SpectrumAxis, SpectrumDataSource,
};
use crate::widgets::design;
use crate::widgets::image_view::show_preview;
use egui_plot::{PlotPoints, VLine};
use ndarray::Axis;
use nereids_analysis::{Selection, SpectrumData};
use nereids_io::spectrum::SpectrumUnit;
use std::sync::{Arc, mpsc};

pub(super) const CALCULATING: &str = "Calculating spectrum";

/// Draw the normalization controls within the guided scroll area.
pub(crate) fn normalize_step(ui: &mut egui::Ui, state: &mut AppState) {
    let has_data = state.normalized.is_some() && state.energies.is_some();
    if has_data {
        super::continue_to(ui, state, crate::state::GuidedStep::Analyze);
    } else {
        let label = if state.input_mode == InputMode::TransmissionTiff {
            q::PREPARE
        } else {
            "Normalize"
        };
        if super::title(
            ui,
            state,
            label,
            crate::jobs::blocked(state, crate::notice::Operation::Normalize)
                .or_else(|| super::blocked(state, crate::state::GuidedStep::Normalize))
                .or_else(|| exposure_required(state)),
        ) {
            crate::jobs::start(state, crate::notice::Operation::Normalize, |state| {
                state.preparation_error = None;
                if state.input_mode == InputMode::TiffPair {
                    normalize_data(state);
                } else {
                    prepare_transmission(state);
                }
            });
        }
        ui.add_space(12.);
    }
    normalization_controls_card(ui, state);
    if has_data
        && state.expert
        && let (Some(norm), Some(energies)) = (&state.normalized, &state.energies)
    {
        let shape = norm.transmission.shape();
        let bins = format!("{}", shape[0]);
        let pixels = format!("{}", shape[1] * shape[2]);
        let (lo, hi) = nereids_analysis::defaults::full_window(energies).unwrap_or_default();
        let e_min = q::ENERGY.value(lo);
        let e_max = q::ENERGY.value(hi);
        design::stat_row(
            ui,
            &[
                (&bins, q::ENERGY_BINS),
                (&pixels, "Pixels"),
                (&e_min, &format!("Minimum {}", q::ENERGY.heading())),
                (&e_max, &format!("Maximum {}", q::ENERGY.heading())),
            ],
        );
    }

    if has_data && state.normalized.is_some() {
        ui.add_space(8.0);
        transmission_preview_card(ui, state);
    }
}

pub(crate) fn exposure_hint(state: &AppState) -> Option<&'static str> {
    (state.normalized.is_none()
        && state.energies.is_some()
        && state.sample_data.is_some()
        && state.open_beam_data.is_some()
        && state.exposure().is_ok())
    .then_some("Exposure changed. Run Normalize again to enable Analyze.")
}

pub(super) fn exposure_required(state: &AppState) -> Option<&'static str> {
    (state.input_mode != InputMode::TransmissionTiff
        && state.counts_charge_ratio_override.is_none()
        && (state.proton_charge_sample.is_none() || state.proton_charge_ob.is_none()))
    .then_some("Enter both proton charges or an exposure ratio in Normalize.")
}

fn normalization_controls_card(ui: &mut egui::Ui, state: &mut AppState) {
    design::card_with_header(ui, "Exposure and masks", None, |ui| {
        if state.input_mode != InputMode::TransmissionTiff {
            let previous = state.exposure().ok();
            ui.horizontal_wrapped(|ui| {
                for (name, charge) in [
                    ("Sample charge", &mut state.proton_charge_sample),
                    ("Open beam charge", &mut state.proton_charge_ob),
                ] {
                    design::field(ui, name, "", "", |ui| {
                        design::optional_number(ui, charge, 0.01, q::NUMBER, q::CHARGE_RANGE)
                    });
                }
            });
            if previous != state.exposure().ok() {
                charges_changed(state);
            }
            ui.horizontal_wrapped(|ui| {
                crate::counts::exposure_control(ui, state);
                if state.counts_charge_ratio_override.is_some() {
                    ui.label("The exposure ratio overrides both charges.");
                }
            });
        }
        if state.normalized.is_some() && state.energies.is_some() {
            ui.label(format!(
                "{} ready   ·   {} masked pixels",
                q::TRANSMISSION,
                state
                    .dead_pixels
                    .as_ref()
                    .map_or(0, |m| m.iter().filter(|&&v| v).count())
            ));
        }
    });
}

fn transmission_preview_card(ui: &mut egui::Ui, state: &mut AppState) {
    design::card_with_header(ui, q::PREVIEW, None, |ui| {
        let available_width = ui.available_width();
        if available_width < 760. {
            ui.allocate_ui(egui::vec2(240., 140.), |ui| preview_image_panel(ui, state));
            preview_spectrum_panel(ui, state);
            return;
        }
        let image_width = 245.;

        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(image_width, 260.),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    preview_image_panel(ui, state);
                },
            );

            ui.separator();

            ui.vertical(|ui| {
                preview_spectrum_panel(ui, state);
            });
        });
    });
}

fn preview_image_panel(ui: &mut egui::Ui, state: &mut AppState) {
    let norm = match state.normalized {
        Some(ref n) => n,
        None => return,
    };

    let n_tof = norm.transmission.shape()[0];
    if n_tof == 0 {
        ui.label("(no data)");
        return;
    }

    if state.tof_slice_index >= n_tof {
        state.tof_slice_index = n_tof - 1;
    }

    let slice = norm
        .transmission
        .index_axis(Axis(0), state.tof_slice_index)
        .to_owned();
    show_preview(ui, &slice, q::PREVIEW);

    design::field(ui, "Time bin", "", "", |ui| {
        let slider = ui.add(
            egui::Slider::new(&mut state.tof_slice_index, 0..=n_tof.saturating_sub(1))
                .show_value(false),
        );
        ui.label(state.tof_slice_index.to_string());
        slider
    });
}

struct CachedSpectrum {
    selection: Selection,
    data: Result<Arc<SpectrumData>, String>,
}

pub(crate) struct PreviewSpectrum {
    normalized: std::sync::Weak<crate::state::NormalizedData>,
    sample: std::sync::Weak<ndarray::Array3<f64>>,
    open: std::sync::Weak<ndarray::Array3<f64>>,
    mask: Option<ndarray::Array2<bool>>,
    exposure: Option<nereids_analysis::Exposure>,
    mode: InputMode,
    unweighted: bool,
    estimated: bool,
    axis: Option<(SpectrumUnit, nereids_analysis::SpectrumValueKind)>,
    grid: Vec<f64>,
    recent: Vec<CachedSpectrum>,
    pending: Option<mpsc::Receiver<CachedSpectrum>>,
    #[cfg(test)]
    pub(crate) scans: usize,
}

pub(super) fn same_grid(a: &[f64], b: &[f64]) -> bool {
    a.iter()
        .map(|v| v.to_bits())
        .eq(b.iter().map(|v| v.to_bits()))
}

pub(crate) fn preview_spectrum(
    state: &AppState,
    selection: Selection,
) -> Result<Arc<SpectrumData>, String> {
    let norm = state.normalized.as_ref().ok_or("Load normalized data.")?;
    if matches!(selection, Selection::Pixel(..)) {
        return super::analyze::run::display_spectrum(state, norm, selection).map(Arc::new);
    }
    let sample = state
        .sample_data
        .as_ref()
        .map(Arc::downgrade)
        .unwrap_or_default();
    let open = state
        .open_beam_data
        .as_ref()
        .map(Arc::downgrade)
        .unwrap_or_default();
    let normalized = Arc::downgrade(norm);
    let exposure = state.exposure().ok();
    let measured = state.spectrum_values();
    let axis = measured.map(|_| (state.axis.unit, state.axis.kind));
    let grid = measured
        .or(state.energies.as_ref())
        .ok_or_else(|| crate::notice::operation::missing_axis().to_string())?;
    let mut cache = state.preview_spectrum.borrow_mut();
    let fresh = cache.as_ref().is_some_and(|c| {
        c.normalized.ptr_eq(&normalized)
            && c.sample.ptr_eq(&sample)
            && c.open.ptr_eq(&open)
            && c.mask == state.dead_pixels
            && c.exposure == exposure
            && c.mode == state.input_mode
            && c.unweighted == state.unweighted
            && c.estimated == state.uncertainty_is_estimated
            && c.axis == axis
            && same_grid(&c.grid, grid)
    });
    if !fresh {
        *cache = Some(PreviewSpectrum {
            normalized,
            sample,
            open,
            mask: state.dead_pixels.clone(),
            exposure,
            mode: state.input_mode,
            unweighted: state.unweighted,
            estimated: state.uncertainty_is_estimated,
            axis,
            grid: grid.clone(),
            recent: Vec::new(),
            pending: None,
            #[cfg(test)]
            scans: 0,
        });
    }
    let cache = cache.as_mut().unwrap();
    let recent = &mut cache.recent;
    if let Some(rx) = &cache.pending {
        match rx.try_recv() {
            Ok(entry) => {
                recent.insert(0, entry);
                cache.pending = None;
            }
            Err(mpsc::TryRecvError::Empty) => (),
            Err(mpsc::TryRecvError::Disconnected) => {
                cache.pending = None;
                return Err("Could not calculate the spectrum.".into());
            }
        }
    }
    if let Some(i) = recent.iter().position(|entry| entry.selection == selection) {
        recent[..=i].rotate_right(1);
        return recent[0].data.clone();
    }
    if cache.pending.is_some() {
        return Err(CALCULATING.into());
    }
    // Normalize, Analyze and Results may each display a different region.
    recent.truncate(2);
    #[cfg(test)]
    {
        cache.scans += 1;
    }
    let calculate = move |s: &AppState| CachedSpectrum {
        data: super::analyze::run::display_spectrum(
            s,
            s.normalized.as_ref().unwrap(),
            selection.clone(),
        )
        .map(Arc::new),
        selection,
    };
    // Keep one scan in flight per input set, even while dragging a region.
    if norm.transmission.len() > 262_144 {
        let build = crate::jobs::snapshot(state);
        let ctx = state.egui_ctx.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .spawn(move || {
                let _ = tx.send(calculate(&build()));
                if let Some(ctx) = ctx {
                    ctx.request_repaint();
                }
            })
            .map_err(|e| e.to_string())?;
        cache.pending = Some(rx);
        return Err(CALCULATING.into());
    }
    recent.insert(0, calculate(state));
    recent[0].data.clone()
}

fn preview_spectrum_panel(ui: &mut egui::Ui, state: &mut AppState) {
    if state.expert {
        ui.horizontal(|ui| {
            ui.label("Source:");
            ui.selectable_value(
                &mut state.normalize_spectrum_source,
                SpectrumDataSource::FullImage,
                "Full Image",
            );
            ui.selectable_value(
                &mut state.normalize_spectrum_source,
                SpectrumDataSource::RoiAverage,
                "ROI Average",
            );
        });

        ui.horizontal(|ui| {
            ui.label("Axis:");
            ui.selectable_value(
                &mut state.normalize_spectrum_axis,
                SpectrumAxis::EnergyEv,
                q::ENERGY_AXIS,
            );
            ui.selectable_value(
                &mut state.normalize_spectrum_axis,
                SpectrumAxis::TofMicroseconds,
                q::TIME_AXIS,
            );
            ui.separator();
            ui.checkbox(&mut state.show_resonance_dips, q::MARKERS);
        });
    }
    let norm = match state.normalized {
        Some(ref n) => n,
        None => return,
    };

    let n_tof = norm.transmission.shape()[0];

    let Some((x_values, x_label)) = design::build_spectrum_x_axis(&design::SpectrumXAxisParams {
        axis: state.normalize_spectrum_axis,
        energies: state.energies.as_deref(),
        spectrum_values: state.spectrum_values().map(|v| v.as_slice()),
        spectrum_unit: state.axis.unit,
        spectrum_kind: state.axis.kind,
        flight_path_m: state.fit_geometry().flight_path_m.unwrap_or_default(),
        delay_us: state.fit_geometry().time_zero_us.unwrap_or(f64::NAN),
        n_tof,
    }) else {
        return;
    };

    let selection = if state.normalize_spectrum_source == SpectrumDataSource::RoiAverage
        && !state.rois.is_empty()
    {
        super::analyze::run::selected_region(state)
    } else {
        let (_, h, w) = norm.transmission.dim();
        Selection::Region(vec![nereids_analysis::Rect {
            y_start: 0,
            y_end: h,
            x_start: 0,
            x_end: w,
        }])
    };
    let spectrum = match preview_spectrum(state, selection) {
        Ok(s) => s.plot_values(),
        Err(e) => {
            ui.label(e);
            return;
        }
    };
    let n_plot = spectrum.len().min(x_values.len());
    if n_plot == 0 {
        return;
    }

    let points: PlotPoints = (0..n_plot)
        .filter_map(|i| nereids_analysis::plot_point(x_values[i], spectrum[i]))
        .collect();
    let palette = crate::theme::ThemeColors::from_ctx(ui.ctx());
    let line = egui_plot::Points::new(q::Series::Transmission.name(), points)
        .radius(1.4_f32)
        .color(palette.measured);

    let tof_marker_x = x_values
        .get(state.tof_slice_index.min(n_plot.saturating_sub(1)))
        .copied();

    ui.horizontal(|ui| {
        design::key(ui, palette.measured, q::Series::Transmission);
        design::key(ui, palette.time_bin, q::Series::Bin);
    });
    design::spectrum(ui, q::PREVIEW_SPECTRUM, |ui, graph| {
        graph
            .height(if ui.available_width() < 500. {
                175.
            } else {
                (ui.clip_rect().bottom() - ui.cursor().top() - 10.).clamp(175., 300.)
            })
            .x_axis_label(x_label)
            .y_axis_label(q::TRANSMISSION)
            .show(ui, |plot_ui| {
                plot_ui.points(line);

                if let Some(x) = tof_marker_x {
                    plot_ui.add(design::Pattern(
                        VLine::new(q::Series::Bin.name(), x).color(palette.time_bin),
                        q::Series::Bin.style(),
                    ));
                }

                if state.show_resonance_dips
                    && state.normalize_spectrum_axis == SpectrumAxis::EnergyEv
                {
                    let mut all_rd: Vec<&nereids_endf::resonance::ResonanceData> = state
                        .isotope_entries
                        .iter()
                        .filter(|e| e.enabled && e.resonance_data.is_some())
                        .filter_map(|e| e.resonance_data.as_deref())
                        .collect();
                    for g in &state.isotope_groups {
                        if g.enabled && g.overall_status() == EndfStatus::Loaded {
                            for m in &g.members {
                                if let Some(rd) = &m.resonance_data {
                                    all_rd.push(rd);
                                }
                            }
                        }
                    }
                    design::draw_resonance_dips(palette.fg2, plot_ui, &all_rd, &x_values);
                }
            })
    });
}

fn set_energies(state: &mut AppState, energies: Vec<f64>) {
    state.fm_stale |= state.energies.as_ref() != Some(&energies);
    state.energies = Some(energies);
}

fn log_normalization(state: &mut AppState) {
    state.log_provenance(
        ProvenanceEventKind::Normalized,
        format!(
            "Normalized with sample/open beam exposure ratio = {}",
            state.counts_charge_ratio()
        ),
    );
}

/// Standard normalization: sample + open beam → transmission.
pub(crate) fn normalize_data(state: &mut AppState) {
    state.settings_changed();

    let (Some(sample), Some(open_beam)) = (state.sample_data.clone(), state.open_beam_data.clone())
    else {
        state.notices.analysis(
            crate::notice::Operation::Normalize,
            crate::notice::operation::rebin_counts(),
        );
        return;
    };

    match state.exposure().and_then(|exposure| {
        nereids_analysis::normalize(&sample, &open_beam, exposure, state.detect_pixels)
    }) {
        Ok(nereids_analysis::NormalizationResult {
            data: norm,
            detected,
        }) => {
            let (mask_notice, mask_err) = match detected {
                Ok(mask) => (state.set_detected_dead_pixels(Some(mask)), None),
                Err(e) => (state.set_detected_dead_pixels(None), Some(e)),
            };
            if let Some(notice) = mask_notice {
                state.log_provenance(ProvenanceEventKind::ConfigChanged, notice);
            }

            let n_tof = sample.shape()[0];
            match compute_energies(state, n_tof) {
                Ok(energies) => set_energies(state, energies),
                Err(e) => {
                    state.normalized = None;
                    state.energies = None;
                    state
                        .notices
                        .analysis(crate::notice::Operation::Normalize, e);
                    return;
                }
            }

            state.normalized = Some(Arc::new(norm.into()));
            state.uncertainty_is_estimated = false;
            log_normalization(state);
            if let Some(e) = mask_err {
                state.notices.warn(
                    "Pixel detection failed. Check the mask before fitting.",
                    e.to_string(),
                    crate::notice::Action::Log,
                );
            } else {
                state.notices.info("Normalization complete".into());
            }
        }
        Err(e) => {
            state
                .notices
                .analysis(crate::notice::Operation::Normalize, e);
        }
    }
}

pub(crate) fn prepare_transmission(state: &mut AppState) {
    if state.preparation_error.is_some() || (state.normalized.is_some() && state.energies.is_some())
    {
        return;
    }
    if let Err(error) = prepare(state) {
        state.preparation_error = Some(error.to_string());
        state
            .notices
            .analysis(crate::notice::Operation::Normalize, error);
    }
}

fn prepare(state: &mut AppState) -> Result<(), nereids_analysis::AnalysisError> {
    if state.input_mode != InputMode::TransmissionTiff && state.open_beam_data.is_none() {
        return Err(crate::notice::operation::missing_beam());
    }
    let sample = state
        .sample_data
        .as_deref()
        .ok_or_else(crate::notice::operation::missing_sample)?;
    let energies = compute_energies(state, sample.dim().0)?;
    if state.input_mode != InputMode::TransmissionTiff {
        return normalize_hdf5_with_ob(state, energies);
    }

    let uncertainty =
        nereids_analysis::transmission_uncertainty(state.uncertainties.clone(), state.unweighted)?;
    state.normalized = Some(Arc::new(
        nereids_analysis::prepare_transmission(&uncertainty, sample)?.into(),
    ));
    set_energies(state, energies);
    if let Some(message) = state.set_detected_dead_pixels(None) {
        state.log_provenance(ProvenanceEventKind::ConfigChanged, message);
    }
    state.uncertainty_is_estimated = state.unweighted;
    state.notices.info(
        if state.unweighted {
            q::UNWEIGHTED
        } else {
            q::WEIGHTED
        }
        .into(),
    );
    state.log_provenance(
        ProvenanceEventKind::Normalized,
        state.notices.latest.detail.clone(),
    );
    Ok(())
}

/// Normalize sample counts by open-beam counts with Poisson uncertainty.
fn normalize_hdf5_with_ob(
    state: &mut AppState,
    energies: Vec<f64>,
) -> Result<(), nereids_analysis::AnalysisError> {
    state.settings_changed();

    let sample_arc = state
        .sample_data
        .as_ref()
        .ok_or_else(crate::notice::operation::missing_sample)?
        .clone();
    let ob_arc = state
        .open_beam_data
        .as_ref()
        .ok_or_else(crate::notice::operation::missing_beam)?
        .clone();

    if sample_arc.shape() != ob_arc.shape() {
        let message = crate::notice::operation::unmatched_beam(sample_arc.shape(), ob_arc.shape());
        state.open_beam_data = None;
        state.open_beam_tof_axis = None;
        state.hdf5_ob_path = None;
        return Err(message);
    }

    let result =
        nereids_analysis::normalize(&sample_arc, &ob_arc, state.exposure()?, state.detect_pixels)?;
    let normalized = result.data;
    let (mask_notice, mask_err) = match result.detected {
        Ok(detected) => (state.set_detected_dead_pixels(Some(detected)), None),
        Err(e) => (state.set_detected_dead_pixels(None), Some(e)),
    };
    if let Some(notice) = mask_notice {
        state.log_provenance(ProvenanceEventKind::ConfigChanged, notice);
    }

    set_energies(state, energies);
    state.normalized = Some(Arc::new(normalized.into()));
    state.uncertainty_is_estimated = false;
    log_normalization(state);
    if let Some(e) = mask_err {
        state.notices.warn(
            "Pixel detection failed. Check the mask before fitting.",
            e.to_string(),
            crate::notice::Action::Log,
        );
    } else {
        state.notices.info("Normalization complete".into());
    }
    Ok(())
}

pub(crate) fn charges_changed(state: &mut AppState) {
    state.unsaved = true;
    state.preparation_error = None;
    if state.input_mode != InputMode::TransmissionTiff {
        state.normalized = None;
        state.settings_changed();
        state.mark_dirty(crate::state::GuidedStep::Normalize);
    }
}

pub(crate) fn beamline_changed(state: &mut AppState) {
    state.fm_stale = true;
    state.detect_stale = true;
    state.settings_changed();
    state.mark_dirty(crate::state::GuidedStep::Normalize);
    state.preparation_error = None;
    if let Some(norm) = &state.normalized {
        match compute_energies(state, norm.transmission.dim().0) {
            Ok(energies) => state.energies = Some(energies),
            Err(message) => {
                state.energies = None;
                state
                    .notices
                    .analysis(crate::notice::Operation::Normalize, message);
            }
        }
    } else {
        state.energies = None;
    }
}

/// Compute energy bin centers using the loaded spectrum and its units.
pub(crate) fn compute_energies(
    state: &AppState,
    n_tof: usize,
) -> Result<Vec<f64>, nereids_analysis::AnalysisError> {
    use nereids_analysis::AnalysisError;
    state
        .spectrum_values()
        .ok_or_else(crate::notice::operation::missing_axis)?;
    if state.axis.unit == SpectrumUnit::TofMicroseconds {
        state.require_flight_path().map_err(|_| {
            AnalysisError::Geometry(crate::state::MEASURED_TIME_PATH_REQUIRED.into())
        })?;
    }
    let scale = nereids_analysis::energy_scale(
        state.fit_geometry(),
        state.axis.unit == SpectrumUnit::TofMicroseconds || state.calibration.is_some(),
    )?;
    let energies = if let Some(c) = &state.calibration {
        nereids_analysis::calibrated_energies(&state.axis, scale, c.energy_scale)?
    } else {
        nereids_analysis::display_energies(&state.axis, scale)?
    };
    if energies.len() != n_tof {
        return Err(crate::notice::operation::invalid_bin_count(
            energies.len(),
            n_tof,
        ));
    }
    Ok(energies)
}
