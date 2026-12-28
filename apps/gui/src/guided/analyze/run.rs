use super::{AppState, Arc, display_as_counts};
use crate::state::FitFeedback;

use crate::state::NormalizedData;
use nereids_analysis::{Dataset, FitPath, FitSettings, Isotopes, Measurement, Selection as Target};
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
use nereids_physics::calibration::Calibration;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Selection {
    Pixel,
    Region,
    Map,
}

struct Panel {
    dataset: Dataset,
    settings: FitSettings,
    isotopes: Isotopes,
    calibration: Option<Calibration>,
}

fn dataset(
    state: &AppState,
    norm: Option<&NormalizedData>,
) -> Result<Dataset, nereids_analysis::AnalysisError> {
    let measurement = if state.input_mode != crate::state::InputMode::TransmissionTiff
        && let (Some(sample), Some(open_beam)) = (&state.sample_data, &state.open_beam_data)
    {
        Measurement::Counts {
            sample: sample.clone(),
            open_beam: open_beam.clone(),
            exposure: state.exposure()?,
        }
    } else {
        let norm = norm.ok_or_else(crate::notice::operation::missing_spectrum)?;
        let uncertainty = nereids_analysis::transmission_uncertainty(
            (!state.uncertainty_is_estimated).then(|| norm.uncertainty.clone()),
            state.unweighted,
        )?;
        Measurement::Transmission {
            values: state
                .sample_data
                .clone()
                .filter(|v| {
                    state.input_mode == crate::state::InputMode::TransmissionTiff
                        && v.dim() == norm.transmission.dim()
                })
                .unwrap_or_else(|| norm.transmission.clone()),
            uncertainty,
        }
    };
    let axis = measured_axis(state)?;
    Ok(Dataset {
        axis,
        geometry: state.fit_geometry(),
        incident_flux: None,
        measurement,
        endf_library: Some(crate::widgets::design::library_name(state.endf_library).into()),
        detected_count: state.detected_count(),
        pixel_mask: state.dead_pixels.clone(),
    })
}

pub(crate) fn map_pixel(
    state: &AppState,
    y: usize,
    x: usize,
) -> Option<Arc<nereids_analysis::FitReport>> {
    let map = state.spatial_result.as_ref()?.report.as_ref()?;
    let identity = Arc::downgrade(map);
    if let Some((cached, p, report)) = &*state.map_pixel_cache.borrow()
        && *p == (y, x)
        && cached.ptr_eq(&identity)
    {
        return Some(report.clone());
    }
    None
}

pub(crate) fn inspect(
    state: &mut AppState,
    y: usize,
    x: usize,
) -> Result<(), nereids_analysis::AnalysisError> {
    if state.progress.stopped() {
        return Err(nereids_analysis::AnalysisError::Cancelled);
    }
    let map = state
        .spatial_result
        .as_ref()
        .and_then(|m| m.report.as_ref())
        .ok_or_else(crate::notice::operation::missing_spectrum)?;
    let inputs = if let Some(inputs) = state.map_inputs.as_ref() {
        inputs.clone()
    } else {
        if !map.unweighted
            && map.provenance.exposure.is_none()
            && crate::edits::map_uncertainty_changed(state)
        {
            return Err(crate::notice::operation::missing_uncertainties());
        }
        let data = dataset(state, state.normalized.as_deref())?;
        let isotopes = crate::panel_settings::isotopes(state, &map.provenance.settings)?;
        Arc::new((data, isotopes))
    };
    let report = nereids_analysis::predict_pixel(&inputs.0, &inputs.1, map, y, x, &|| {
        state.progress.stopped()
    })?;
    *state.map_pixel_cache.get_mut() = Some((Arc::downgrade(map), (y, x), Arc::new(report)));
    Ok(())
}

pub(super) fn measured_axis(
    state: &AppState,
) -> Result<nereids_analysis::Axis, nereids_analysis::AnalysisError> {
    Ok(if state.spectrum_values().is_some() {
        state.axis.clone()
    } else {
        nereids_analysis::Axis {
            values: state
                .energies
                .clone()
                .ok_or_else(crate::notice::operation::missing_axis)?,
            unit: SpectrumUnit::EnergyEv,
            kind: SpectrumValueKind::BinCenters,
        }
    })
}

impl Panel {
    fn new(state: &AppState) -> Result<Self, nereids_analysis::AnalysisError> {
        if let Some(reason) = state.fit_path_requirement() {
            return Err(nereids_analysis::AnalysisError::Geometry(reason.into()));
        }
        let path = if display_as_counts(state) {
            FitPath::Counts
        } else {
            FitPath::Transmission
        };
        let settings = crate::panel_settings::settings(state, path)?;
        let isotopes = crate::panel_settings::isotopes(state, &settings)?;
        let dataset = dataset(state, state.normalized.as_deref())?;
        Ok(Self {
            dataset,
            settings,
            isotopes,
            calibration: state.calibration.clone(),
        })
    }
}

pub(super) fn reference_name((target, pixels): &(Target, usize)) -> String {
    let name = super::results::selection_name(target);
    match target {
        Target::Region(_) if *pixels == 1 => format!("{name} (1 pixel)"),
        Target::Region(_) => format!("{name} ({pixels} pixels)"),
        _ => name,
    }
}

pub(super) fn reference_selection(
    state: &AppState,
) -> Result<(Target, usize), nereids_analysis::AnalysisError> {
    if state.rois.is_empty() {
        return state
            .selected_pixel
            .map(|(y, x)| (Target::Pixel(y, x), 1))
            .ok_or_else(crate::notice::operation::missing_reference_selection);
    }
    let (_, h, w) = state
        .sample_data
        .as_ref()
        .map(|s| s.dim())
        .or_else(|| state.normalized.as_ref().map(|n| n.transmission.dim()))
        .ok_or_else(crate::notice::operation::missing_spectrum)?;
    let target = selected_region(state);
    let mask = nereids_analysis::region_mask((h, w), &target, state.dead_pixels.as_ref())?;
    Ok((target, mask.iter().filter(|&&v| v).count()))
}

pub(super) fn moderator(state: &AppState) -> bool {
    state.resolution_enabled
        && matches!(
            state.resolution_mode,
            crate::state::ResolutionMode::Moderator { .. }
        )
}

pub(crate) fn calibrate_reference(
    state: &AppState,
) -> Result<(Calibration, nereids_analysis::CalibrationReport), nereids_analysis::AnalysisError> {
    use nereids_analysis::AnalysisError;
    if let Some(reason) =
        nereids_analysis::FlightPathReason::Calibration.missing(state.fit_geometry())
    {
        return Err(AnalysisError::Geometry(reason.into()));
    }
    let selection = reference_selection(state)?;
    if let Some(reason) = crate::guided::normalize::exposure_required(state) {
        return Err(AnalysisError::Input(reason.into()));
    }
    let mut p = Panel::new(state)?;
    p.settings.reference = Some(state.reference_for(&p.settings));
    let mut prior = p.calibration.as_ref().into();
    if moderator(state) {
        // Start each calibration from the displayed shape. Explicit geometry
        // holds it. With either choice, defaults::reference fixes unchecked axes.
        if let Some(c) = &p.calibration {
            prior = nereids_analysis::calibration::Prior::ScaleOnly(c);
        }
        p.settings.instrument = Some(state.resolution_mode.instrument().ok_or_else(|| {
            AnalysisError::Input(crate::notice::operation::MISSING_MODERATOR.into())
        })?);
        p.settings.time_zero_us = None;
        p.settings.flight_path_m = None;
        if !p.settings.spectrum.calibrate_moderator {
            crate::panel_settings::sync_geometry(&mut p.settings, true, p.dataset.geometry);
        }
    }
    let progress = &state.progress;
    let control = nereids_analysis::RunControl {
        progress: &|done, total, _| progress.update(done, total),
        stop: &|| progress.stopped(),
    };
    let mut r = nereids_analysis::calibrate(
        &p.dataset,
        &selection.0,
        &p.isotopes,
        &p.settings,
        prior,
        control,
    )?;
    r.reference_selection = Some(selection);
    Ok((
        nereids_analysis::calibration::load(r.calibration.clone())?,
        r,
    ))
}

pub(crate) fn selected_region(state: &AppState) -> Target {
    Target::Region(
        state
            .rois
            .iter()
            .map(|r| nereids_analysis::Rect {
                y_start: r.y_start,
                y_end: r.y_end,
                x_start: r.x_start,
                x_end: r.x_end,
            })
            .collect(),
    )
}

fn paired(state: &AppState) -> bool {
    state.input_mode != crate::state::InputMode::TransmissionTiff
        && state.sample_data.is_some()
        && state.open_beam_data.is_some()
}

pub(crate) fn display_spectrum(
    state: &AppState,
    norm: &NormalizedData,
    selection: Target,
) -> Result<nereids_analysis::SpectrumData, String> {
    if !paired(state) {
        if state.uncertainty_is_estimated {
            nereids_analysis::transmission_uncertainty(None, state.unweighted)
                .map_err(|e| e.to_string())?;
        }
        return nereids_analysis::normalized_spectrum(
            &measured_axis(state).map_err(|e| e.to_string())?,
            state.dead_pixels.as_ref(),
            &selection,
            &norm.transmission,
            (!state.uncertainty_is_estimated).then_some(&norm.uncertainty),
        )
        .map_err(|e| e.to_string());
    }
    let data = dataset(state, Some(norm)).map_err(|e| e.to_string())?;
    nereids_analysis::spectrum(&data, &selection).map_err(|e| e.to_string())
}

pub(super) fn operation(selection: Selection) -> crate::notice::Operation {
    use crate::notice::Operation;
    match selection {
        Selection::Map => Operation::Map,
        Selection::Region => Operation::Region,
        Selection::Pixel => Operation::Pixel,
    }
}

pub(crate) fn run(state: &mut AppState, selection: Selection) {
    let op = operation(selection);
    crate::panel_settings::initialize(state);
    crate::jobs::start(state, op, move |s| {
        if let Err(e) = execute(s, selection) {
            s.notices.analysis(op, e);
        }
    });
}

pub(crate) fn execute(
    state: &mut AppState,
    selection: Selection,
) -> Result<(), nereids_analysis::AnalysisError> {
    let panel = Panel::new(state)?;
    let progress = &state.progress;
    let control = nereids_analysis::RunControl {
        progress: &|done, total, _| progress.update(done, total),
        stop: &|| progress.stopped(),
    };
    let target = match selection {
        Selection::Map => {
            let (_, h, w) = panel.dataset.shape();
            let mask = nereids_analysis::region_mask(
                (h, w),
                &selected_region(state),
                state.dead_pixels.as_ref(),
            )?;
            if !mask.iter().any(|&included| included) {
                return Err(nereids_analysis::AnalysisError::Input(
                    "No pixels to fit. Check the mask and selected regions.".into(),
                ));
            }
            let report = nereids_analysis::map(
                &panel.dataset,
                &mask,
                &panel.isotopes,
                &panel.settings,
                panel.calibration.as_ref(),
                control,
            )?;
            if state.progress.stopped() {
                return Err(nereids_analysis::AnalysisError::Cancelled);
            }
            let message = nereids_analysis::map_failure(&report);
            let (mut map, counts) = crate::fit_display::MapDisplay::from_report(Arc::new(report));
            let detail = format!("{} of {} pixels converged", map.n_converged, map.n_total);
            state.log_provenance(
                crate::state::ProvenanceEventKind::AnalysisRun,
                detail.clone(),
            );
            if let Some(summary) = message {
                state.notices.error(
                    crate::notice::Operation::Map,
                    summary,
                    detail,
                    Some(crate::notice::Action::Settings),
                );
            } else {
                state.notices.info(detail);
            }
            state.counts_spatial = counts;
            state.init_tile_display(map.density_count());
            map.rois = state.rois.clone();
            state.spatial_result = Some(Arc::new(map));
            state.selected_roi = None;
            state.map_inputs = Some(Arc::new((panel.dataset, panel.isotopes)));
            state.map_cursor = state.selected_pixel.or(Some((0, 0)));
            if let Some((y, x)) = state.map_cursor
                && state
                    .spatial_result
                    .as_ref()
                    .is_some_and(|m| m.has_fit((y, x)))
            {
                inspect(state, y, x)?;
            }
            state.results_tab = 0;
            state.guided_step = crate::state::GuidedStep::Results;
            return Ok(());
        }
        Selection::Pixel => {
            state.selected_roi = None;
            let (y, x) = state
                .selected_pixel
                .ok_or_else(crate::notice::operation::missing_pixel)?;
            Target::Pixel(y, x)
        }
        Selection::Region => {
            state.selected_roi.get_or_insert(0);
            selected_region(state)
        }
    };
    let f = nereids_analysis::fit(
        &panel.dataset,
        &target,
        &panel.isotopes,
        &panel.settings,
        panel.calibration.as_ref(),
        control,
    )?;
    state.counts_pixel = f.counts.clone();
    let summary = if matches!(
        f.termination.as_str(),
        nereids_analysis::ROUNDOFF | nereids_analysis::SEARCH_STOP
    ) {
        f.termination.clone()
    } else {
        crate::guided::result_widgets::quality(&f)
    };
    let result = crate::fit_display::SpectrumDisplay::from_report(Arc::new(f));
    state.last_fit_feedback = Some(FitFeedback {
        success: result.converged,
        summary: summary.clone(),
        densities: panel
            .settings
            .spectrum
            .groups
            .iter()
            .map(|g| g.name.clone())
            .zip(result.densities.iter().copied())
            .collect(),
        temperature_k: result.temperature_k,
        warnings: result.warnings.clone(),
    });
    state.notices.info(summary);
    state.map_cursor = None;
    state.pixel_changed = Ok(false);
    state.pixel_fit_result = Some(result);
    state.guided_step = crate::state::GuidedStep::Results;
    state.results_tab = 0;
    Ok(())
}

pub(super) fn correlations(ui: &mut egui::Ui, state: &mut AppState) {
    let tip = "Use a uniform patch with stable gains and the same spectral shape in every pixel. \
               All rectangles share the panel’s bins and pixel mask.";
    let region = state.target == Selection::Region && !state.rois.is_empty();
    let reason = crate::jobs::blocked(state, crate::notice::Operation::Correlate);
    if region
        && paired(state)
        && crate::jobs::button(ui, "Count correlations", reason)
            .on_hover_text(tip)
            .clicked()
    {
        start_correlations(state);
    }
}

fn start_correlations(state: &mut AppState) {
    use crate::notice::Operation::Correlate;
    state.notices.details = None;
    state.notices.info("Measuring count correlations…".into());
    crate::jobs::start(state, Correlate, |s| {
        if let Err(e) = measure(s) {
            s.notices.analysis(Correlate, e);
        }
    });
}

fn measure(s: &mut AppState) -> Result<(), nereids_analysis::AnalysisError> {
    use crate::panel_settings::{counts, transmission};
    use nereids_analysis::{count_correlations, fit_observations};
    let data = dataset(s, None)?;
    let active = if display_as_counts(s) {
        counts
    } else {
        transmission
    };
    let (axis, _) = fit_observations(&data, &active(s), s.calibration.as_ref(), None)?;
    let skip: Vec<_> = axis.into_iter().map(f64::is_nan).collect();
    let (pixels, sample, open_beam) = count_correlations(&data, &selected_region(s), &skip)?;
    s.notices
        .info(format!("Count correlations for {pixels} pixels"));
    let d = &mut s.notices.latest.detail;
    *d = "Observed / reference (pairs)\nNeighbour lags 0, 1, 2. Same pixel lags 1, 2.\n\
          The reference is a ratio of expected sums for independent counts. With few pairs, \
          the mean coefficient can differ even at high counts.\n\
          Changing gains or different spectral shapes across pixels can mimic correlation."
        .into();
    for (label, arm) in [("Sample", sample), ("Open beam", open_beam)] {
        d.push_str(&format!("\n\n{label}"));
        for (axis, pairs) in arm {
            d.push_str(&format!("\n{}", axis.replace('_', " ")));
            let (.., first) = pairs[0];
            let same = first.is_some() && pairs.iter().all(|&(.., reason)| reason == first);
            let limit = if same { 1 } else { pairs.len() };
            for (n, observed, expected, reason) in pairs.into_iter().take(limit) {
                match observed.zip(expected) {
                    Some((x, e)) => d.push_str(&format!("   {x:.3} / {e:.3e} ({n})")),
                    None => d.push_str(&format!("   {}", reason.unwrap_or("—"))),
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::AppState;
    use nereids_io::endf::EndfLibrary;

    #[test]
    fn map_tokens_and_library_defaults() {
        let first = crate::jobs::Progress::default();
        let second = crate::jobs::Progress::default();
        first.update(1, 2);
        assert_eq!(second.done(), 0);
        let state = AppState::default();
        assert_eq!(
            [EndfLibrary::default(), state.endf_library,],
            [EndfLibrary::EndfB8_1; 2]
        );
    }

    fn check_energy_calibration(norm: &NormalizedData) {
        use nereids_core::units::EnergyScale;
        use nereids_physics::resolution::{GaussianParams, Resolution};
        let mut s = AppState::default();
        s.axis.unit = SpectrumUnit::EnergyEv;
        s.axis.kind = SpectrumValueKind::BinCenters;
        s.axis.values = vec![10., 12.];
        s.geometry.flight_path_m = Some(20.);
        s.geometry.time_zero_us = Some(0.);
        s.apply_calibration(
            Calibration::new(
                EnergyScale::nominal(20.2),
                Resolution::Gaussian(GaussianParams::new(20.2, 0., 0., 0.).unwrap()),
            ),
            None,
        );
        s.fit_energy_scale = true;
        let panel = crate::panel_settings::transmission(&s);
        assert_eq!(panel.flight_path_m.unwrap().start(), 20.);
        let data = dataset(&s, Some(norm)).unwrap();
        let (energies, _) =
            nereids_analysis::fit_observations(&data, &panel, s.calibration.as_ref(), None)
                .unwrap();
        let time = EnergyScale::nominal(20.).tof_us(10.);
        assert_eq!(energies[0], EnergyScale::nominal(20.2).energy_ev(time));
    }

    #[test]
    fn region_excludes_empty_bins() {
        let norm = Arc::new(NormalizedData {
            transmission: ndarray::arr3(&[[[0., 1.]], [[1., 1.]]]).into(),
            uncertainty: ndarray::arr3(&[[[1., 2.]], [[1., 0.]]]).into(),
        });
        let region = |s: &mut AppState| {
            use crate::guided::normalize::preview_spectrum;
            let full = Target::Region(vec![nereids_analysis::Rect {
                y_start: 0,
                y_end: 1,
                x_start: 0,
                x_end: 2,
            }]);
            let image = preview_spectrum(s, full.clone()).unwrap();
            let current =
                display_spectrum(s, s.normalized.as_ref().unwrap(), full.clone()).unwrap();
            assert_eq!(image.values[0], current.values[0]);
            assert_eq!(image.counts, current.counts);
            let pooled = preview_spectrum(s, selected_region(s)).unwrap();
            assert!(Arc::ptr_eq(&image, &preview_spectrum(s, full).unwrap()));
            assert!(Arc::ptr_eq(
                &pooled,
                &preview_spectrum(s, selected_region(s)).unwrap()
            ));
            pooled
        };
        let mut state = AppState {
            normalized: Some(norm.clone()),
            energies: Some(vec![1., 2.]),
            ..Default::default()
        };
        state.rois = [0..1, 0..2]
            .map(|x| crate::state::RoiSelection {
                x_start: x.start,
                x_end: x.end,
                y_start: 0,
                y_end: 1,
            })
            .to_vec();
        let saved = region(&mut state);
        crate::jobs::start(&mut state, crate::notice::Operation::Calibrate, |s| {
            s.geometry.time_zero_us = Some(1.);
        });
        crate::jobs::wait(&mut state);
        let plotted = saved.plot_values();
        assert!(Arc::ptr_eq(&saved, &region(&mut state)));
        assert_eq!(plotted[0], 0.5);
        assert!(plotted[1].is_nan());
        state.dead_pixels = Some(ndarray::arr2(&[[true, false]]));
        assert_eq!(region(&mut state).plot_values()[0], 1.);
        assert_eq!(saved.missing, [false, true]);
        assert!((saved.uncertainty[0] - 5_f64.sqrt() / 2.).abs() < 1e-14);
        state.dead_pixels.as_mut().unwrap()[[0, 0]] = false;
        assert_eq!(region(&mut state).values[0], 0.5);
        let second = state.rois.pop().unwrap();
        assert_eq!(region(&mut state).values[0], 0.);
        state.rois.push(second);
        assert_eq!(region(&mut state).values[0], 0.5);
        state.normalized = Some(Arc::new(NormalizedData {
            transmission: ndarray::arr3(&[[[0., 0.6]], [[1., 1.]]]).into(),
            uncertainty: norm.uncertainty.clone(),
        }));
        assert_eq!(region(&mut state).values[0], 0.3);
        check_energy_calibration(&norm);

        use crate::guided::normalize::preview_spectrum;
        let mut large = crate::jobs::snapshot(&state)();
        large.dead_pixels = None;
        large.energies = Some(vec![1., f64::NAN]);
        let select = selected_region(&large);
        for level in [0.25, 0.75] {
            large.normalized = Some(Arc::new(NormalizedData {
                transmission: Arc::new(ndarray::Array3::from_elem((2, 512, 512), level)),
                uncertainty: Arc::new(ndarray::Array3::ones((2, 512, 512))),
            }));
            assert_eq!(
                preview_spectrum(&large, select.clone()).unwrap_err(),
                "Calculating spectrum"
            );
        }
        let start = std::time::Instant::now();
        let ready = loop {
            if let Ok(data) = preview_spectrum(&large, select.clone()) {
                break data;
            }
            assert!(start.elapsed().as_secs() < 1);
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(ready.values[0], 0.75);
        for _ in 0..3 {
            assert!(Arc::ptr_eq(
                &ready,
                &preview_spectrum(&large, select.clone()).unwrap()
            ));
        }
        assert_eq!(large.preview_spectrum.borrow().as_ref().unwrap().scans, 1);
        large.energies.as_mut().unwrap()[0] = 1.5;
        assert_eq!(
            preview_spectrum(&large, select).unwrap_err(),
            "Calculating spectrum"
        );

        state.sample_data = Some(Arc::new(ndarray::arr3(&[[[1., 9.]], [[1., 2.]]])));
        state.open_beam_data = Some(Arc::new(ndarray::arr3(&[[[2., 10.]], [[0., 0.]]])));
        state.proton_charge_sample = Some(2.);
        state.proton_charge_ob = Some(1.);
        state.dead_pixels = None;
        let pooled = region(&mut state);
        let (t, s) = (&pooled.values, &pooled.uncertainty);
        assert_eq!(pooled.missing, [false, true]);
        assert!((t[0] - 5. / 12.).abs() < 1e-14);
        assert!((s[0] - t[0] * (1_f64 / 10. + 1. / 12.).sqrt()).abs() < 1e-14);

        state.proton_charge_sample = Some(1.);
        assert_eq!(region(&mut state).values[0], 10. / 12.);
        Arc::make_mut(state.sample_data.as_mut().unwrap())[[0, 0, 0]] = 3.;
        assert_eq!(region(&mut state).values[0], 1.);
        Arc::make_mut(state.open_beam_data.as_mut().unwrap())[[0, 0, 0]] = 5.;
        assert_eq!(region(&mut state).values[0], 12. / 15.);

        let cube = Arc::new(ndarray::Array3::from_shape_fn((6, 1, 5), |(i, _, x)| {
            (10 + i * x) as f64
        }));
        state.sample_data = Some(cube.clone());
        state.open_beam_data = Some(cube);
        state.energies = Some(vec![1., 2., 3., 4., 5., 6.]);
        state.rois[1].x_end = 5;
        state.dead_pixels = Some(ndarray::arr2(&[[false, true, false, false, false]]));
        state.fit_input = crate::state::FitInput::RawCounts;
        state.geometry.flight_path_m = Some(10.);
        state.fit_energy_range = Some((2., 6.));
        state.counts_settings.spectrum.excluded = vec![false, false, false, true, false, false];
        start_correlations(&mut state);
        crate::jobs::wait(&mut state);
        let notice = state.notices.details.as_ref().unwrap();
        assert!(notice.summary.contains("4 pixels"));
        let mut arms = notice.detail.split("\n\n").skip(1);
        for label in ["Sample", "Open beam"] {
            let mut lines = arms.next().unwrap().lines();
            assert_eq!(lines.next(), Some(label));
            let counts = |axis: &str| {
                let row = lines.clone().find(|s| s.starts_with(axis)).unwrap();
                row.split_whitespace()
                    .filter_map(|s| s.strip_prefix('(')?.strip_suffix(')'))
                    .map(|n| n.parse::<usize>().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(counts("horizontal"), [8, 8, 4]);
            assert_eq!(counts("same pixel"), [8, 4]);
        }
        state.sample_data = None;
        start_correlations(&mut state);
        assert!(state.notices.details.is_none());
        crate::jobs::wait(&mut state);
        assert!(state.notices.details.is_none());
    }
}
