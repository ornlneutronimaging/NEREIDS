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
    let report = nereids_analysis::predict_pixel(&inputs.0, &inputs.1, map, y, x)?;
    *state.map_pixel_cache.get_mut() = Some((Arc::downgrade(map), (y, x), Arc::new(report)));
    Ok(())
}

fn measured_axis(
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

pub(crate) fn calibrate_pixel(
    state: &AppState,
) -> Result<(Calibration, nereids_analysis::CalibrationReport), nereids_analysis::AnalysisError> {
    use nereids_analysis::AnalysisError;
    if let Some(reason) =
        nereids_analysis::FlightPathReason::Calibration.missing(state.fit_geometry())
    {
        return Err(AnalysisError::Geometry(reason.into()));
    }
    let (y, x) = state
        .selected_pixel
        .ok_or_else(crate::notice::operation::missing_reference_pixel)?;
    let mut p = Panel::new(state)?;
    p.settings.reference = Some(state.reference_for(&p.settings));
    let r = nereids_analysis::calibrate(
        &p.dataset,
        &Target::Pixel(y, x),
        &p.isotopes,
        &p.settings,
        p.calibration.as_ref(),
        &|done, total, _| state.progress.update(done, total),
    )?;
    Ok((
        nereids_analysis::calibration::load(r.calibration.clone())?,
        r,
    ))
}

pub(super) fn selected_region(state: &AppState) -> Target {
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

pub(crate) fn region_data(
    state: &AppState,
    norm: &NormalizedData,
) -> Result<nereids_analysis::SpectrumData, String> {
    display_spectrum(state, norm, selected_region(state))
}

pub(crate) fn display_spectrum(
    state: &AppState,
    norm: &NormalizedData,
    selection: Target,
) -> Result<nereids_analysis::SpectrumData, String> {
    if state.input_mode == crate::state::InputMode::TransmissionTiff
        || state.sample_data.is_none()
        || state.open_beam_data.is_none()
    {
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

pub(crate) fn run(state: &mut AppState, selection: Selection) {
    use crate::notice::Operation;
    let op = match selection {
        Selection::Map => Operation::Map,
        Selection::Region => Operation::Region,
        Selection::Pixel => Operation::Pixel,
    };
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
    let target = match selection {
        Selection::Map => {
            let (_, h, w) = panel.dataset.shape();
            let mask = nereids_analysis::region_mask(
                (h, w),
                &selected_region(state),
                state.dead_pixels.as_ref(),
            )?;
            let progress = state.progress.clone();
            let report = nereids_analysis::map(
                &panel.dataset,
                &mask,
                &panel.isotopes,
                &panel.settings,
                panel.calibration.as_ref(),
                &|done, total, _| progress.update(done, total),
            )?;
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
        &|done, total, _| state.progress.update(done, total),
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
    if state.target != Selection::Region {
        return;
    }
    if state.rois.is_empty() {
        ui.label("Shift-drag to draw a region first.");
        return;
    }
    let tip = "All drawn rectangles together, using this panel’s bin selection and pixel mask. Use a uniform patch.";
    if super::counts_available(state)
        && ui.button("Count correlations").on_hover_text(tip).clicked()
    {
        start_correlations(state);
    }
}

fn start_correlations(state: &mut AppState) {
    state.notices.details = None;
    state.notices.info("Measuring count correlations…".into());
    crate::jobs::start(state, crate::notice::Operation::Correlate, |s| {
        if let Err(e) = measure(s) {
            s.notices.analysis(crate::notice::Operation::Correlate, e);
        }
    });
}

fn measure(state: &mut AppState) -> Result<(), nereids_analysis::AnalysisError> {
    let data = dataset(state, None)?;
    let panel = if display_as_counts(state) {
        crate::panel_settings::counts(state)
    } else {
        crate::panel_settings::transmission(state)
    };
    let (energies, _) =
        nereids_analysis::fit_observations(&data, &panel, state.calibration.as_ref(), None)?;
    let skip: Vec<_> = energies.iter().map(|e| e.is_nan()).collect();
    let r = nereids_analysis::count_correlations(&data, &selected_region(state), &skip)?;
    let row = |pairs: &[nereids_analysis::Correlation]| {
        pairs
            .iter()
            .map(|p| match (p.correlation, p.expected) {
                (Some(x), Some(e)) => format!("{x:.3} / {e:.3} ({})", p.pairs),
                _ => "—".into(),
            })
            .collect::<Vec<_>>()
            .join("   ")
    };
    let arm = |a: &nereids_analysis::ArmCorrelations| match a.unavailable {
        Some(message) => message.to_owned(),
        None => format!(
            "Horizontal  {}\nVertical  {}\nSame pixel  {}",
            row(&a.horizontal),
            row(&a.vertical),
            row(&a.same_pixel)
        ),
    };
    state.notices.info(format!(
        "Count correlations for {} pixels, all rectangles together",
        r.pixels
    ));
    state.notices.latest.detail = format!(
        "Observed / independent (pairs)\nSample\n{}\n\nOpen beam\n{}\n\n{}",
        arm(&r.sample),
        arm(&r.open_beam),
        r.note
    );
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

    fn check_correlations(state: &mut AppState) {
        let counts = Arc::new(ndarray::Array3::from_shape_fn((6, 1, 5), |(i, _, x)| {
            (10 + i * x) as f64
        }));
        state.sample_data = Some(counts.clone());
        state.open_beam_data = Some(counts);
        state.energies = Some(vec![1., 2., 3., 4., 5., 6.]);
        state.rois[0].x_end = 3;
        state.rois[1].x_end = 5;
        state.rois[1].x_start = 3;
        state.dead_pixels = Some(ndarray::arr2(&[[false, true, false, false, false]]));
        state.fit_input = crate::state::FitInput::RawCounts;
        state.geometry.flight_path_m = Some(10.);
        state.fit_energy_range = Some((2., 6.));
        state.counts_settings.spectrum.excluded = vec![false, false, false, true, false, false];
        start_correlations(state);
        crate::jobs::wait(state);
        let notice = &state.notices.latest;
        assert!(
            notice.summary.contains("4 pixels") && notice.detail.contains("(8)"),
            "{} {}",
            notice.summary,
            notice.detail
        );
        assert!(state.notices.details.is_some());
        state.sample_data = None;
        start_correlations(state);
        assert!(state.notices.details.is_none());
        crate::jobs::wait(state);
        assert!(state.notices.details.is_none());
    }

    #[test]
    fn region_excludes_empty_bins() {
        let norm = NormalizedData {
            transmission: ndarray::arr3(&[[[0., 1.]], [[1., 1.]]]).into(),
            uncertainty: ndarray::arr3(&[[[1., 2.]], [[1., 0.]]]).into(),
        };
        let mut state = AppState {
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
        let nereids_analysis::SpectrumData {
            values: t,
            uncertainty: s,
            missing,
            ..
        } = region_data(&state, &norm).unwrap();
        let plotted = super::super::spectrum::region_transmission(&state, &norm).unwrap();
        assert_eq!(plotted[0], 0.5);
        assert!(plotted[1].is_nan());
        state.dead_pixels = Some(ndarray::arr2(&[[true, false]]));
        assert_eq!(
            super::super::spectrum::region_transmission(&state, &norm).unwrap()[0],
            1.
        );
        assert_eq!(missing, [false, true]);
        assert_eq!(t[0], 0.5);
        assert!((s[0] - 5_f64.sqrt() / 2.).abs() < 1e-14);
        check_energy_calibration(&norm);
        state.sample_data = Some(Arc::new(ndarray::arr3(&[[[1., 9.]], [[1., 2.]]])));
        state.open_beam_data = Some(Arc::new(ndarray::arr3(&[[[2., 10.]], [[0., 0.]]])));
        state.proton_charge_sample = Some(2.);
        state.proton_charge_ob = Some(1.);
        state.dead_pixels = None;
        let nereids_analysis::SpectrumData {
            values: t,
            uncertainty: s,
            missing,
            ..
        } = region_data(&state, &norm).unwrap();
        assert_eq!(missing, [false, true]);
        check_correlations(&mut state);
        assert!((t[0] - 5. / 12.).abs() < 1e-14);
        assert!((s[0] - t[0] * (1_f64 / 10. + 1. / 12.).sqrt()).abs() < 1e-14);
    }
}
