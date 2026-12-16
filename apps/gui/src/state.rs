//! Application state shared across all GUI panels.

use crate::quantity as q;
use ndarray::{Array2, Array3};
use std::path::PathBuf;
use std::sync::Arc;

use crate::fit_display::MapDisplay;
use crate::fit_display::SpectrumDisplay;
use nereids_analysis::DetectabilityReport as TraceMetrics;
use nereids_analysis::Geometry;
use nereids_endf::resonance::ResonanceData;
use nereids_io::endf::EndfLibrary;
use nereids_io::nexus::{Hdf5TreeEntry, NexusMetadata};
pub(crate) struct NormalizedData {
    pub(crate) transmission: Arc<Array3<f64>>,
    pub(crate) uncertainty: Arc<Array3<f64>>,
}

impl From<nereids_io::reduce::NormalizedData> for NormalizedData {
    fn from(data: nereids_io::reduce::NormalizedData) -> Self {
        Self {
            transmission: data.transmission.into(),
            uncertainty: data.uncertainty.into(),
        }
    }
}
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};

mod session;
pub(crate) use session::*;

mod workflow;
pub(crate) use workflow::*;

pub(crate) const MAP_CANCELLED: &str = "Spatial mapping cancelled.";

pub(crate) const MEASURED_TIME_PATH_REQUIRED: &str =
    nereids_analysis::FlightPathReason::MeasuredTime.message();

/// Main application state.
pub(crate) struct AppState {
    pub(crate) transmission_settings: nereids_analysis::FitSettings,
    pub(crate) counts_settings: nereids_analysis::FitSettings,
    pub(crate) panels_initialized: bool,
    pub(crate) input_mode: InputMode,
    pub(crate) tiff: crate::guided::load::tiff::Inputs,
    pub(crate) kind_override: Option<InputMode>,
    pub(crate) pixel_changed: Result<bool, String>,
    pub(crate) map_changed: Result<bool, String>,
    pub(crate) pending_changed: bool,
    pub(crate) before_calibration: Option<Geometry>,
    pub(crate) sample_path: Option<PathBuf>,
    pub(crate) open_beam_path: Option<PathBuf>,
    pub(crate) sample_data: Option<Arc<Array3<f64>>>,
    pub(crate) open_beam_data: Option<Arc<Array3<f64>>>,
    /// Time-of-flight axis in microseconds for the loaded open beam.
    pub(crate) open_beam_tof_axis: Option<Arc<Vec<f64>>>,
    pub(crate) preparation_error: Option<String>,
    pub(crate) normalized: Option<Arc<NormalizedData>>,
    pub(crate) preview_spectrum: Option<crate::guided::normalize::PreviewSpectrum>,
    /// Effective union of the declared and most recently detected pixel masks.
    pub(crate) dead_pixels: Option<Array2<bool>>,
    /// Dead-pixel mask declared by the input file.
    pub(crate) file_dead_pixels: Option<Array2<bool>>,
    pub(crate) detect_pixels: bool,
    pub(crate) detected_total: Option<usize>,
    /// Dead and hot pixels from the latest detection.
    pub(crate) detected_dead_pixels: Option<Array2<bool>>,

    pub(crate) spectrum_path: Option<PathBuf>,
    pub(crate) axis: nereids_analysis::Axis,

    pub(crate) geometry: Geometry,
    pub(crate) file_geometry: Geometry,
    pub(crate) offset_subtracted: Option<bool>,
    pub(crate) proton_charge_sample: Option<f64>,
    pub(crate) proton_charge_ob: Option<f64>,

    pub(crate) energies: Option<Vec<f64>>,

    pub(crate) isotope_entries: Vec<IsotopeEntry>,
    pub(crate) isotope_groups: Vec<IsotopeGroupEntry>,
    pub(crate) endf_library: EndfLibrary,

    pub(crate) resolution_enabled: bool,
    pub(crate) resolution_mode: ResolutionMode,

    pub(crate) temperature_model: String,
    pub(crate) temperature_k: Option<f64>,
    pub(crate) reference: nereids_analysis::ReferenceValues,
    pub(crate) reference_source: Option<Measurement>,
    pub(crate) reference_groups: Vec<nereids_analysis::FitGroup>,
    pub(crate) counts_max_iterations: usize,
    pub(crate) calibration_report: Option<nereids_analysis::CalibrationReport>,
    pub(crate) calibration: Option<nereids_physics::calibration::Calibration>,
    pub(crate) normalization_reference_ev: Option<f64>,
    pub(crate) fit_temperature: bool,
    pub(crate) unconfirmed: nereids_io::project::settings::UnconfirmedInputs,
    pub(crate) temperature_bounds: nereids_io::project::settings::TemperatureBounds,
    /// Fit residual time-zero (μs) and flight-path scale.
    pub(crate) fit_energy_scale: bool,
    /// Optional energy interval in eV for fitted detector bins.
    pub(crate) fit_energy_range: Option<(f64, f64)>,

    pub(crate) unweighted: bool,
    /// Whether uncertainties were estimated without an open-beam measurement.
    pub(crate) uncertainty_is_estimated: bool,

    /// Fit the counts-model transmission normalization.
    pub(crate) counts_fit_anorm: bool,
    /// Explicit sample-to-open-beam charge ratio for counts fits.
    pub(crate) counts_charge_ratio_override: Option<f64>,
    /// Enable the multiplicative quadratic baseline in log energy.
    pub(crate) baseline_enabled: bool,

    pub(crate) selected_pixel: Option<(usize, usize)>,
    pub(crate) rois: Vec<RoiSelection>,
    pub(crate) selected_roi: Option<usize>,

    /// Toggle: show provenance history popup window.
    pub(crate) show_history_window: bool,
    /// Toggle: show the on-demand Analyze fit-details drawer.
    pub(crate) show_analyze_fit_info: bool,
    /// Toggle: show the Analyze isotope tick-strip picker popover.
    pub(crate) show_isotope_track_picker: bool,
    /// Hidden isotope markers indexed by atomic and mass number.
    pub(crate) hidden_isotope_tracks: std::collections::HashSet<(u32, u32)>,
    pub(crate) pixel_fit_result: Option<SpectrumDisplay>,
    pub(crate) counts_pixel: Option<Arc<nereids_analysis::CountSpectra>>,
    pub(crate) archived_checks: Option<Arc<ArchivedChecks>>,
    pub(crate) spatial_result: Option<Arc<MapDisplay>>,
    pub(crate) map_inputs: Option<Arc<(nereids_analysis::Dataset, nereids_analysis::Isotopes)>>,
    pub(crate) map_pixel_cache: std::cell::RefCell<
        Option<(
            std::sync::Weak<nereids_analysis::MapReport>,
            (usize, usize),
            Arc<nereids_analysis::FitReport>,
        )>,
    >,
    pub(crate) counts_spatial: Option<crate::counts::PixelFits>,
    /// Prominent feedback from last fit attempt (pixel or ROI).
    pub(crate) last_fit_feedback: Option<FitFeedback>,

    pub(crate) fitting_type: Option<FittingType>,
    pub(crate) data_type: Option<DataType>,
    pub(crate) expert: bool,
    pub(crate) recent: Vec<PathBuf>,
    pub(crate) tool_origin: GuidedStep,
    pub(crate) target: crate::guided::analyze::Selection,
    pub(crate) results_tab: usize,
    pub(crate) map_cursor: Option<(usize, usize)>,
    pub(crate) uncertainties: Option<Arc<Array3<f64>>>,
    pub(crate) guided_step: GuidedStep,
    pub(crate) theme_preference: ThemePreference,
    pub(crate) display: crate::theme::Display,
    pub(crate) about: bool,
    /// Cached resolved dark-mode boolean; used to skip redundant `apply_theme`.
    pub(crate) last_applied_dark_mode: Option<bool>,
    pub(crate) notices: crate::notice::Notices,
    pub(crate) job: Option<crate::jobs::Job>,
    #[cfg(test)]
    pub(crate) pause_publish: bool,
    pub(crate) progress: crate::jobs::Progress,
    pub(crate) computed: crate::edits::Computed,
    pub(crate) uncertainty_revision: u64,
    pub(crate) history: crate::edits::History,
    pub(crate) confirm: Option<crate::edits::Confirm>,
    pub(crate) unsaved: bool,
    pub(crate) close_after_save: bool,
    pub(crate) allow_close: bool,
    pub(crate) paused: Option<crate::notice::Operation>,
    pub(crate) is_fitting: bool,
    pub(crate) is_fetching_endf: bool,
    /// Cloned egui context for background threads to request repaints.
    pub(crate) egui_ctx: Option<egui::Context>,
    /// Poll-based file-dialog service; picks are routed by
    /// `crate::file_dialog::dispatch_results` each frame.
    pub(crate) file_dialogs: crate::file_dialog::FileDialogs,

    /// Prevents auto-load retry after a loading failure; cleared when file paths change.
    pub(crate) load_error: bool,

    /// Integer rebin factor (1 = no rebinning).
    pub(crate) rebin_factor: usize,
    /// True after rebinning has been applied to sample_data/open_beam_data.
    pub(crate) rebin_applied: bool,

    pub(crate) hdf5_path: Option<PathBuf>,
    /// Open-beam file for histogram or event data.
    pub(crate) hdf5_ob_path: Option<PathBuf>,
    pub(crate) units: crate::guided::load::units::Choices,
    pub(crate) angles: crate::guided::load::angles::Choices,
    pub(crate) nexus_metadata: Option<NexusMetadata>,
    /// Inline error message from NeXus probe (shown in red below metadata).
    pub(crate) nexus_probe_error: Option<String>,
    pub(crate) applied_window_entered: bool,
    pub(crate) applied_event_params: Option<nereids_io::nexus::EventBinningParams>,
    pub(crate) event_n_bins: Option<f64>,
    pub(crate) event_tof_min_us: Option<f64>,
    pub(crate) event_tof_max_us: Option<f64>,
    pub(crate) event_height: usize,
    pub(crate) event_width: usize,

    pub(crate) fit_input: FitInput,
    pub(crate) normalize_spectrum_source: SpectrumDataSource,
    pub(crate) normalize_spectrum_axis: SpectrumAxis,
    pub(crate) tof_slice_index: usize,
    pub(crate) show_resonance_dips: bool,

    pub(crate) analyze_spectrum_axis: SpectrumAxis,
    pub(crate) analyze_tof_slice_index: usize,

    pub(crate) preview_image: Option<Array2<f64>>,
    pub(crate) map_display_isotope: usize,

    pub(crate) fm_isotope_entries: Vec<IsotopeEntry>,
    pub(crate) fm_groups: Vec<IsotopeGroupEntry>,
    pub(crate) is_fetching_fm_endf: bool,
    pub(crate) fm_temperature_k: f64,
    pub(crate) fm_temperature_entered: bool,
    pub(crate) fm_spectrum_axis: SpectrumAxis,
    pub(crate) fm_spectrum: Option<Vec<f64>>,
    pub(crate) fm_provenance: Option<nereids_analysis::PredictionProvenance>,
    pub(crate) fm_stale: bool,
    pub(crate) detect_stale: bool,
    pub(crate) fm_per_isotope_spectra: Vec<(crate::theme::Curve, Vec<f64>)>,
    pub(crate) fm_energies: Option<Vec<f64>>,
    pub(crate) fm_resolution_enabled: Option<bool>,
    pub(crate) fm_resolution_mode: ResolutionMode,

    pub(crate) detect_matrix_entries: Vec<IsotopeEntry>,
    pub(crate) detect_groups: Vec<IsotopeGroupEntry>,
    pub(crate) detect_trace_entries: Vec<DetectTraceEntry>,
    pub(crate) detect_snr_threshold: f64,
    pub(crate) detect_i0: f64,
    pub(crate) detect_energy_min: f64,
    pub(crate) detect_energy_max: f64,
    pub(crate) detect_n_energy_points: usize,
    pub(crate) detect_results: Vec<(crate::theme::Curve, TraceMetrics)>,
    pub(crate) is_fetching_detect_endf: bool,
    pub(crate) detect_temperature_k: f64,
    pub(crate) detect_resolution_enabled: Option<bool>,
    pub(crate) detect_resolution_mode: ResolutionMode,

    pub(crate) periodic_table_open: bool,
    pub(crate) periodic_table_target: PeriodicTableTarget,
    pub(crate) periodic_table_selected_z: Option<u32>,
    pub(crate) periodic_table_selected_isotopes: Vec<(u32, u32)>,
    pub(crate) periodic_table_density: f64,
    pub(crate) periodic_table_custom_z: u32,
    pub(crate) periodic_table_custom_a: u32,

    pub(crate) hdf5_tree: Option<Vec<Hdf5TreeEntry>>,

    /// Earliest invalidated workflow stage.
    pub(crate) dirty_from: Option<GuidedStep>,
    pub(crate) sources: nereids_io::project::sources::Sources,
    pub(crate) provenance_log: Vec<ProvenanceEvent>,
    pub(crate) tile_display: Vec<TileDisplayState>,
    pub(crate) export_format: ExportFormat,
    pub(crate) export_directory: Option<PathBuf>,
    pub(crate) recovery: Option<Box<crate::project::recovery::Recovery>>,
    /// Path of the last saved/loaded project file (.nrd.h5).
    pub(crate) project_file_path: Option<PathBuf>,
    pub(crate) project_upgrade: bool,
    /// Whether the save-mode chooser modal is open.
    pub(crate) show_save_modal: bool,
    /// Selected data mode for the next save operation.
    pub(crate) save_data_mode: SaveDataMode,
    /// Data mode used in the last explicit save (for Cmd+S re-save).
    pub(crate) last_save_mode: SaveDataMode,
    /// Whether a background save is in progress.
    pub(crate) is_saving: bool,
    pub(crate) text_was_focused: bool,
    pub(crate) retiring: Vec<crate::jobs::Job>,
    pub(crate) save_join_handle: Option<std::thread::JoinHandle<()>>,

    /// Cached session from a previous run (loaded at startup, cleared on use).
    pub(crate) cached_session: Option<SessionCache>,
}

mod selection;
pub(crate) use selection::*;

pub(crate) const BROADENING_PATH_REQUIRED: &str =
    nereids_analysis::FlightPathReason::Broadening.message();

impl AppState {
    pub(crate) fn spectrum_values(&self) -> Option<&Vec<f64>> {
        (!self.axis.values.is_empty()).then_some(&self.axis.values)
    }

    pub(crate) fn require_flight_path(&self) -> Result<f64, &'static str> {
        let path = self.geometry.flight_path_m.unwrap_or_default();
        if path.is_finite() && path > 0. {
            Ok(path)
        } else {
            Err(q::MISSING_PATH)
        }
    }

    pub(crate) fn fit_path_requirement(&self) -> Option<&'static str> {
        nereids_analysis::flight_path_reason(
            self.axis.unit,
            self.calibration.is_some(),
            self.resolution_enabled
                || nereids_analysis::has_broadening(&self.transmission_settings),
            self.fit_energy_scale,
        )
        .and_then(|reason| reason.missing(self.geometry))
    }

    pub(crate) fn restore_exposure(
        &mut self,
        sample: f64,
        open: f64,
        ratio: Option<f64>,
        entered: Option<bool>,
    ) -> Option<&'static str> {
        self.counts_charge_ratio_override = ratio;
        if !entered.unwrap_or(sample != 1. || open != 1.) {
            self.proton_charge_sample = None;
            self.proton_charge_ob = None;
            self.unconfirmed.unit_charges =
                ratio.is_none() && (entered.is_none() || self.unconfirmed.unit_charges);
            return (ratio.is_none() && self.input_mode != InputMode::TransmissionTiff).then_some(if self.unconfirmed.unit_charges {
                "The saved inputs held charges of 1 and 1, a preset that records no exposure. Enter both charges or a ratio in Normalize. Use ratio 1 for equal exposures."
            } else {
                "The file recorded no exposure. Enter both proton charges or a ratio in Normalize. Use ratio 1 for equal exposures."
            });
        }
        self.proton_charge_sample = (sample != 0.).then_some(sample);
        self.proton_charge_ob = (open != 0.).then_some(open);
        None
    }

    pub(crate) const RESPONSE_REQUIRED: &str = "No instrument response was recorded. Choose a response in Set up or select None for no broadening.";

    pub(crate) fn response_missing(&self) -> bool {
        !self.resolution_enabled
            && self.calibration.is_none()
            && self.transmission_settings.instrument.is_none()
    }

    pub(crate) const REFERENCE_REQUIRED: &str = "No separate reference values were recorded. Enter the reference free-gas effective temperature and densities before calibration.";

    pub(crate) fn reference_matches(&self, groups: &[nereids_analysis::FitGroup]) -> bool {
        self.reference.densities.len() == groups.len()
            && self.reference_groups.len() == groups.len()
            && self
                .reference_groups
                .iter()
                .zip(groups)
                .all(|(a, b)| a.name == b.name && a.members == b.members)
    }

    pub(crate) fn counts_charge_ratio(&self) -> f64 {
        self.exposure().map_or(f64::NAN, |e| e.ratio())
    }

    pub(crate) fn exposure(
        &self,
    ) -> Result<nereids_analysis::Exposure, nereids_analysis::AnalysisError> {
        nereids_analysis::resolve_exposure(
            self.proton_charge_sample
                .zip(self.proton_charge_ob)
                .filter(|_| self.input_mode != InputMode::TransmissionTiff),
            self.counts_charge_ratio_override,
        )
    }

    pub(crate) fn set_fit_input(&mut self, input: FitInput) {
        if self.fit_input != input {
            crate::panel_settings::initialize(self);
            crate::panel_settings::capture(self);
            self.fit_input = input;
            crate::panel_settings::apply(self);
            self.mark_dirty(GuidedStep::Analyze);
            self.settings_changed();
        }
    }

    pub(crate) fn set_counts_charge_ratio_override(&mut self, ratio: Option<f64>) {
        let previous = self.exposure().ok();
        self.counts_charge_ratio_override = ratio;
        if self.exposure().ok() != previous {
            self.settings_changed();
            if self.normalized.is_some()
                && self.sample_data.is_some()
                && self.open_beam_data.is_some()
                && self.input_mode != InputMode::TransmissionTiff
            {
                self.normalized = None;
            }
        }
    }

    pub(crate) fn clear_event_window(&mut self) {
        self.applied_window_entered = false;
        self.applied_event_params = None;
        self.event_n_bins = None;
        self.event_tof_min_us = None;
        self.event_tof_max_us = None;
    }

    pub(crate) fn draft_binning(&self) -> Option<nereids_io::nexus::EventBinningParams> {
        let bins = self.event_n_bins?;
        let (start, end) = (self.event_tof_min_us?, self.event_tof_max_us?);
        if !(1.0..=10000.).contains(&bins)
            || bins.fract() != 0.
            || !start.is_finite()
            || !end.is_finite()
            || start >= end
        {
            return None;
        }
        Some(nereids_io::nexus::EventBinningParams {
            n_bins: bins as usize,
            tof_min_us: start,
            tof_max_us: end,
            height: self.event_height,
            width: self.event_width,
        })
    }

    pub(crate) fn active_binning(&self) -> Option<nereids_io::nexus::EventBinningParams> {
        if self.input_mode != InputMode::Hdf5Event {
            return None;
        }
        self.applied_event_params
            .clone()
            .or_else(|| self.draft_binning())
    }

    pub(crate) fn detected_count(&self) -> usize {
        self.detected_total.unwrap_or_default()
    }

    pub(crate) fn settings_changed(&mut self) {
        self.pixel_changed = Ok(self.pixel_fit_result.is_some());
        self.map_changed = Ok(self.spatial_result.is_some());
        self.pending_changed = self.is_fitting;
    }

    pub(crate) fn clear_analyze_downstream(&mut self) {
        self.pending_changed = self.is_fitting;
        self.map_cursor = None;
        self.pixel_fit_result = None;
        self.counts_pixel = None;
        self.map_inputs = None;
        self.spatial_result = None;
        self.counts_spatial = None;
        self.last_fit_feedback = None;
        self.show_analyze_fit_info = false;
    }

    pub(crate) fn invalidate_fit_results(&mut self) {
        self.preparation_error = None;
        self.normalized = None;
        self.energies = None;
        self.settings_changed();
    }

    pub(crate) fn set_detected_dead_pixels(
        &mut self,
        detected: Option<Array2<bool>>,
    ) -> Result<(), nereids_io::error::IoError> {
        if let Some(data) = self.sample_data.as_deref() {
            nereids_io::reduce::check_declared_mask(self.file_dead_pixels.as_ref(), data)?;
        }
        self.dead_pixels = nereids_analysis::effective_pixel_mask(
            self.file_dead_pixels.as_ref(),
            detected.as_ref(),
        )?;
        self.preview_spectrum = None;
        self.detected_total = detected.as_ref().map(|m| m.iter().filter(|&&v| v).count());
        self.detected_dead_pixels = detected;
        Ok(())
    }

    /// Cancel pending work and clear selections, normalization and results.
    pub(crate) fn invalidate_results(&mut self) {
        crate::jobs::cancel(self);
        self.selected_pixel = None;
        self.rois.clear();
        self.selected_roi = None;
        self.map_cursor = None;
        self.pixel_fit_result = None;
        self.counts_pixel = None;
        self.map_inputs = None;
        self.spatial_result = None;
        self.counts_spatial = None;
        self.last_fit_feedback = None;
        self.preview_image = None;
        self.energies = None;
        self.preparation_error = None;
        self.normalized = None;
        self.dead_pixels = None;
        self.file_dead_pixels = None;
        self.detected_dead_pixels = None;
        self.detected_total = None;
        self.axis.values.clear();
        self.tile_display.clear();
        self.rebin_applied = false;
        self.rebin_factor = 1;
        self.analyze_tof_slice_index = 0;
        self.dirty_from = None;
    }

    pub(crate) fn mark_dirty(&mut self, step: GuidedStep) {
        self.dirty_from = Some(match self.dirty_from {
            Some(existing) if existing.stage_order() <= step.stage_order() => existing,
            _ => step,
        });
    }

    /// Clear dirty state after a successful pipeline re-run.
    pub(crate) fn clear_dirty(&mut self) {
        self.dirty_from = None;
    }

    /// Append a provenance event to the session audit trail.
    pub(crate) fn log_provenance(&mut self, kind: ProvenanceEventKind, message: impl Into<String>) {
        self.provenance_log.push(ProvenanceEvent {
            timestamp: std::time::SystemTime::now(),
            kind,
            message: message.into(),
        });
    }

    pub(crate) fn remember(&mut self, path: PathBuf) {
        self.recent.retain(|p| *p != path);
        self.recent.insert(0, path);
        self.recent.truncate(4);
    }

    pub(crate) fn export_kind(&self) -> Option<ExportFormat> {
        (self.spatial_result.is_some()
            && (self.pixel_fit_result.is_none() || self.inspecting_map()))
        .then_some(self.export_format)
    }

    pub(crate) fn inspecting_map(&self) -> bool {
        self.guided_step == GuidedStep::Results
            && self.spatial_result.is_some()
            && (self.pixel_fit_result.is_none() || self.map_cursor.is_some())
    }

    pub(crate) fn display_pixel(&self) -> Option<(usize, usize)> {
        if self.inspecting_map() {
            self.map_cursor.or(self.selected_pixel)
        } else {
            self.selected_pixel
        }
    }

    pub(crate) fn has_results(&self) -> bool {
        self.pixel_fit_result.is_some() || self.spatial_result.is_some()
    }

    pub(crate) fn previous(&self) -> GuidedStep {
        let target = match self.guided_step {
            GuidedStep::ForwardModel | GuidedStep::Detectability => self.tool_origin,
            step => GuidedStep::STEPS[(step as usize).saturating_sub(1)],
        };
        GuidedStep::STEPS[..=target as usize]
            .iter()
            .rev()
            .copied()
            .find(|step| crate::guided::blocked(self, *step).is_none())
            .unwrap_or(GuidedStep::Landing)
    }

    pub(crate) fn nav_prev(&mut self) {
        self.guided_step = self.previous();
    }

    /// Allocate display entries for the current result tiles.
    pub(crate) fn init_tile_display(&mut self, n_density_maps: usize) {
        let needed = n_density_maps + 2;

        self.tile_display
            .resize_with(needed, TileDisplayState::default);
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            transmission_settings: nereids_analysis::defaults::fit(
                vec![],
                nereids_analysis::FitPath::Transmission,
            ),
            counts_settings: nereids_analysis::defaults::fit(
                vec![],
                nereids_analysis::FitPath::Counts,
            ),
            panels_initialized: false,
            input_mode: InputMode::TiffPair,
            tiff: Default::default(),
            kind_override: None,
            before_calibration: None,
            pixel_changed: Ok(false),
            map_changed: Ok(false),
            pending_changed: false,
            sample_path: None,
            open_beam_path: None,
            sample_data: None,
            open_beam_data: None,
            open_beam_tof_axis: None,
            preparation_error: None,
            normalized: None,
            preview_spectrum: None,
            dead_pixels: None,
            file_dead_pixels: None,
            detect_pixels: nereids_analysis::defaults::DETECT_PIXELS,
            detected_dead_pixels: None,
            detected_total: None,
            load_error: false,
            rebin_factor: 1,
            rebin_applied: false,

            spectrum_path: None,
            axis: nereids_analysis::Axis {
                values: Vec::new(),
                unit: SpectrumUnit::TofMicroseconds,
                kind: SpectrumValueKind::BinEdges,
            },

            geometry: Geometry::default(),
            file_geometry: Geometry::default(),
            offset_subtracted: Some(false),
            proton_charge_sample: None,
            proton_charge_ob: None,

            energies: None,

            isotope_entries: Vec::new(),
            isotope_groups: Vec::new(),
            endf_library: EndfLibrary::default(),

            resolution_enabled: false,
            resolution_mode: ResolutionMode::default(),

            temperature_model: nereids_analysis::TEMPERATURE_MODEL.into(),
            temperature_k: None,
            reference: Default::default(),
            reference_source: None,
            reference_groups: Vec::new(),
            counts_max_iterations: nereids_analysis::defaults::COUNTS_ITERATIONS,
            calibration_report: None,
            calibration: None,
            normalization_reference_ev: None,
            fit_temperature: false,
            temperature_bounds: [None; 2],
            unconfirmed: Default::default(),
            fit_energy_scale: false,
            fit_energy_range: None,
            unweighted: false,
            uncertainty_is_estimated: false,
            counts_fit_anorm: true,
            baseline_enabled: false,
            counts_charge_ratio_override: None,

            selected_pixel: None,
            rois: Vec::new(),
            selected_roi: None,
            show_history_window: false,
            show_analyze_fit_info: false,
            show_isotope_track_picker: false,
            hidden_isotope_tracks: std::collections::HashSet::new(),
            pixel_fit_result: None,
            counts_pixel: None,
            archived_checks: None,
            spatial_result: None,
            counts_spatial: None,
            map_inputs: None,
            map_pixel_cache: Default::default(),
            last_fit_feedback: None,

            fitting_type: None,
            data_type: None,
            expert: false,
            recent: Vec::new(),
            tool_origin: GuidedStep::Landing,
            target: crate::guided::analyze::Selection::Pixel,
            results_tab: 0,
            map_cursor: None,
            uncertainties: None,
            guided_step: GuidedStep::Landing,
            theme_preference: ThemePreference::Auto,
            display: Default::default(),
            about: false,
            last_applied_dark_mode: None,
            notices: Default::default(),
            job: None,
            #[cfg(test)]
            pause_publish: false,
            progress: Default::default(),
            computed: Default::default(),
            uncertainty_revision: 0,
            history: Default::default(),
            confirm: None,
            unsaved: false,
            close_after_save: false,
            allow_close: false,
            paused: None,
            is_fitting: false,
            is_fetching_endf: false,
            egui_ctx: None,
            file_dialogs: Default::default(),

            hdf5_path: None,
            hdf5_ob_path: None,
            units: Default::default(),
            angles: Default::default(),
            nexus_metadata: None,
            nexus_probe_error: None,
            applied_window_entered: false,
            applied_event_params: None,
            event_n_bins: None,
            event_tof_min_us: None,
            event_tof_max_us: None,
            event_height: 512,
            event_width: 512,

            fit_input: FitInput::default(),
            normalize_spectrum_source: SpectrumDataSource::FullImage,
            normalize_spectrum_axis: SpectrumAxis::EnergyEv,
            tof_slice_index: 0,
            show_resonance_dips: false,

            analyze_spectrum_axis: SpectrumAxis::EnergyEv,
            analyze_tof_slice_index: 0,

            preview_image: None,
            map_display_isotope: 0,

            fm_isotope_entries: Vec::new(),
            fm_groups: Vec::new(),
            is_fetching_fm_endf: false,
            fm_temperature_k: nereids_analysis::defaults::TEMPERATURE_K,
            fm_temperature_entered: false,
            fm_spectrum_axis: SpectrumAxis::EnergyEv,
            fm_spectrum: None,
            fm_provenance: None,
            fm_stale: false,
            detect_stale: false,
            fm_per_isotope_spectra: Vec::new(),
            fm_energies: None,
            fm_resolution_enabled: None,
            fm_resolution_mode: ResolutionMode::default(),

            detect_matrix_entries: Vec::new(),
            detect_groups: Vec::new(),
            detect_trace_entries: Vec::new(),
            detect_snr_threshold: nereids_analysis::defaults::TRACE_THRESHOLD,
            detect_i0: nereids_analysis::defaults::INCIDENT_COUNTS,
            detect_energy_min: nereids_analysis::defaults::TOOL_ENERGY_RANGE.0,
            detect_energy_max: nereids_analysis::defaults::TOOL_ENERGY_RANGE.1,
            detect_n_energy_points: nereids_analysis::defaults::TOOL_GRID_POINTS,
            detect_results: Vec::new(),
            is_fetching_detect_endf: false,
            detect_temperature_k: nereids_analysis::defaults::TEMPERATURE_K,
            detect_resolution_enabled: None,
            detect_resolution_mode: ResolutionMode::default(),

            periodic_table_open: false,
            periodic_table_target: PeriodicTableTarget::Configure,
            periodic_table_selected_z: None,
            periodic_table_selected_isotopes: Vec::new(),
            periodic_table_density: nereids_analysis::defaults::INITIAL_DENSITY,
            periodic_table_custom_z: 94,
            periodic_table_custom_a: 239,

            hdf5_tree: None,

            dirty_from: None,
            sources: Default::default(),
            provenance_log: Vec::new(),
            tile_display: Vec::new(),
            export_format: ExportFormat::Tiff,
            export_directory: None,
            recovery: None,
            project_file_path: None,
            project_upgrade: false,
            show_save_modal: false,
            save_data_mode: SaveDataMode::Linked,
            last_save_mode: SaveDataMode::Linked,
            is_saving: false,
            text_was_focused: false,
            retiring: Vec::new(),
            save_join_handle: None,

            cached_session: None,
        }
    }
}

#[cfg(test)]
mod tests;
