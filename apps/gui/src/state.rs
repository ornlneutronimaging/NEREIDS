//! Application state shared across all GUI panels.

use ndarray::{Array2, Array3};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;

use crate::fit_display::MapDisplay;
use crate::fit_display::SpectrumDisplay;
use nereids_endf::resonance::ResonanceData;
use nereids_io::endf::EndfLibrary;
use nereids_io::nexus::{Hdf5TreeEntry, NexusMetadata};
use nereids_io::reduce::NormalizedData;
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
use nereids_io::tof::BeamlineParams;
use nereids_transmission::detectability::TraceMetrics;

mod session;
pub(crate) use session::*;

mod workflow;
pub(crate) use workflow::*;

pub(crate) const MEASURED_TIME_PATH_REQUIRED: &str =
    "A flight path is required to convert measured times to energy. Enter it in Configure.";

type MapResult = Result<(MapDisplay, Option<crate::counts::PixelFits>), String>;

/// Main application state.
pub(crate) struct AppState {
    pub(crate) transmission_settings: nereids_io::project::settings::TransmissionSettings,
    pub(crate) counts_settings: nereids_io::project::settings::CountsSettings,
    pub(crate) panels_initialized: bool,
    pub(crate) input_mode: InputMode,
    pub(crate) sample_path: Option<PathBuf>,
    pub(crate) open_beam_path: Option<PathBuf>,
    pub(crate) sample_data: Option<Arc<Array3<f64>>>,
    pub(crate) open_beam_data: Option<Arc<Array3<f64>>>,
    /// Time-of-flight axis in microseconds for the loaded open beam.
    pub(crate) open_beam_tof_axis: Option<Arc<Vec<f64>>>,
    pub(crate) preparation_error: Option<String>,
    pub(crate) normalized: Option<Arc<NormalizedData>>,
    /// Effective union of the declared and most recently detected pixel masks.
    pub(crate) dead_pixels: Option<Array2<bool>>,
    /// Dead-pixel mask declared by the input file.
    pub(crate) file_dead_pixels: Option<Array2<bool>>,
    /// Dead and hot pixels from the latest detection.
    pub(crate) detected_dead_pixels: Option<Array2<bool>>,

    pub(crate) spectrum_path: Option<PathBuf>,
    pub(crate) spectrum_values: Option<Arc<Vec<f64>>>,
    pub(crate) spectrum_unit: SpectrumUnit,
    pub(crate) spectrum_kind: SpectrumValueKind,

    pub(crate) beamline: BeamlineParams,
    pub(crate) proton_charge_sample: f64,
    pub(crate) proton_charge_ob: f64,

    pub(crate) energies: Option<Vec<f64>>,

    pub(crate) isotope_entries: Vec<IsotopeEntry>,
    pub(crate) isotope_groups: Vec<IsotopeGroupEntry>,
    pub(crate) endf_library: EndfLibrary,

    pub(crate) resolution_enabled: bool,
    pub(crate) resolution_mode: ResolutionMode,

    pub(crate) temperature_k: f64,
    pub(crate) counts_max_iterations: usize,
    pub(crate) calibration: Option<nereids_physics::calibration::Calibration>,
    pub(crate) normalization_reference_ev: Option<f64>,
    pub(crate) fit_temperature: bool,
    /// Fit residual time-zero (μs) and flight-path scale.
    pub(crate) fit_energy_scale: bool,
    /// Optional energy interval in eV for fitted detector bins.
    pub(crate) fit_energy_range: Option<(f64, f64)>,
    pub(crate) show_advanced_solver: Option<bool>,

    /// Whether uncertainties were estimated without an open-beam measurement.
    pub(crate) uncertainty_is_estimated: bool,

    /// Enable the additive transmission background and normalization.
    pub(crate) transmission_background: bool,
    /// Fit the counts-model transmission normalization.
    pub(crate) counts_fit_anorm: bool,
    /// Explicit sample-to-open-beam charge ratio for counts fits.
    pub(crate) counts_charge_ratio_override: Option<f64>,
    /// Enable the multiplicative quadratic baseline in log energy.
    pub(crate) baseline_enabled: bool,

    pub(crate) selected_pixel: Option<(usize, usize)>,
    pub(crate) rois: Vec<RoiSelection>,
    pub(crate) selected_roi: Option<usize>,

    /// Regions included when the spatial fit started.
    pub(crate) fitting_rois: Vec<RoiSelection>,
    /// Toggle: show provenance history popup window.
    pub(crate) show_history_window: bool,
    /// Toggle: show the on-demand Analyze fit-details drawer.
    pub(crate) show_analyze_fit_info: bool,
    /// Toggle: show the Analyze isotope tick-strip picker popover.
    pub(crate) show_isotope_track_picker: bool,
    /// Hidden isotope markers indexed by atomic and mass number.
    pub(crate) hidden_isotope_tracks: std::collections::HashSet<(u32, u32)>,

    pub(crate) pixel_fit_result: Option<SpectrumDisplay>,
    pub(crate) counts_pixel: Option<nereids_counts::CountsFit>,
    pub(crate) counts_observed: Option<nereids_counts::CountsData>,
    /// Generation counter; incremented each time `pixel_fit_result` is replaced.
    pub(crate) fit_result_gen: u64,
    /// Cached residuals for the Studio dock (keyed by `fit_result_gen` + resolution config).
    pub(crate) residuals_cache: Option<CachedResiduals>,
    pub(crate) spatial_result: Option<MapDisplay>,
    pub(crate) counts_spatial: Option<crate::counts::PixelFits>,
    /// Prominent feedback from last fit attempt (pixel or ROI).
    pub(crate) last_fit_feedback: Option<FitFeedback>,

    pub(crate) fitting_type: Option<FittingType>,
    pub(crate) data_type: Option<DataType>,
    pub(crate) pipeline: Vec<PipelineEntry>,
    pub(crate) wizard_step: u8,

    pub(crate) ui_mode: UiMode,
    pub(crate) guided_step: GuidedStep,
    pub(crate) theme_preference: ThemePreference,
    /// Cached resolved dark-mode boolean; used to skip redundant `apply_theme`.
    pub(crate) last_applied_dark_mode: Option<bool>,
    /// Whether the guided-mode sidebar is collapsed (icon-only mode).
    pub(crate) sidebar_collapsed: bool,
    pub(crate) status_message: String,
    pub(crate) is_fitting: bool,
    pub(crate) is_fetching_endf: bool,
    /// Cloned egui context for background threads to request repaints.
    pub(crate) egui_ctx: Option<egui::Context>,
    /// Poll-based file-dialog service; picks are routed by
    /// `crate::file_dialog::dispatch_results` each frame.
    pub(crate) file_dialogs: crate::file_dialog::FileDialogs,
    /// Dismissible native-dialog backend warning.
    pub(crate) native_dialog_warning: Option<String>,

    /// Prevents auto-load retry after a loading failure; cleared when file paths change.
    pub(crate) load_error: bool,

    /// Integer rebin factor (1 = no rebinning).
    pub(crate) rebin_factor: usize,
    /// True after rebinning has been applied to sample_data/open_beam_data.
    pub(crate) rebin_applied: bool,

    pub(crate) hdf5_path: Option<PathBuf>,
    /// Open-beam file for histogram or event data.
    pub(crate) hdf5_ob_path: Option<PathBuf>,
    pub(crate) nexus_metadata: Option<NexusMetadata>,
    /// Inline error message from NeXus probe (shown in red below metadata).
    pub(crate) nexus_probe_error: Option<String>,
    pub(crate) event_n_bins: usize,
    pub(crate) event_tof_min_us: f64,
    pub(crate) event_tof_max_us: f64,
    pub(crate) event_height: usize,
    pub(crate) event_width: usize,

    pub(crate) fit_input: FitInput,
    pub(crate) normalize_spectrum_source: SpectrumDataSource,
    pub(crate) normalize_spectrum_axis: SpectrumAxis,
    pub(crate) tof_slice_index: usize,
    pub(crate) show_resonance_dips: bool,

    pub(crate) analyze_spectrum_axis: SpectrumAxis,
    pub(crate) analyze_tof_slice_index: usize,

    pub(crate) pending_spatial: Option<mpsc::Receiver<MapResult>>,
    pub(crate) pending_endf: Option<mpsc::Receiver<EndfFetchResult>>,
    pub(crate) cancel_token: Arc<AtomicBool>,

    pub(crate) preview_image: Option<Array2<f64>>,
    pub(crate) map_display_isotope: usize,

    pub(crate) fm_isotope_entries: Vec<IsotopeEntry>,
    pub(crate) fm_groups: Vec<IsotopeGroupEntry>,
    pub(crate) fm_endf_library: EndfLibrary,
    pub(crate) pending_fm_endf: Option<mpsc::Receiver<EndfFetchResult>>,
    pub(crate) is_fetching_fm_endf: bool,
    pub(crate) fm_temperature_k: f64,
    pub(crate) fm_spectrum_axis: SpectrumAxis,
    pub(crate) fm_spectrum: Option<Vec<f64>>,
    pub(crate) fm_per_isotope_spectra: Vec<(String, Vec<f64>)>,
    pub(crate) fm_energies: Option<Vec<f64>>,
    pub(crate) fm_resolution_enabled: bool,
    pub(crate) fm_resolution_mode: ResolutionMode,

    pub(crate) detect_matrix_entries: Vec<IsotopeEntry>,
    pub(crate) detect_groups: Vec<IsotopeGroupEntry>,
    pub(crate) detect_trace_entries: Vec<DetectTraceEntry>,
    pub(crate) detect_snr_threshold: f64,
    pub(crate) detect_i0: f64,
    pub(crate) detect_energy_min: f64,
    pub(crate) detect_energy_max: f64,
    pub(crate) detect_n_energy_points: usize,
    pub(crate) detect_results: Vec<(String, TraceMetrics)>,
    pub(crate) pending_detect_endf: Option<mpsc::Receiver<EndfFetchResult>>,
    pub(crate) is_fetching_detect_endf: bool,
    pub(crate) detect_endf_library: EndfLibrary,
    pub(crate) detect_temperature_k: f64,
    pub(crate) detect_resolution_enabled: bool,
    pub(crate) detect_resolution_mode: ResolutionMode,

    pub(crate) editing_isotope_density: Option<usize>,

    pub(crate) periodic_table_open: bool,
    pub(crate) periodic_table_target: PeriodicTableTarget,
    pub(crate) periodic_table_selected_z: Option<u32>,
    pub(crate) periodic_table_selected_isotopes: Vec<(u32, u32)>,
    pub(crate) periodic_table_density: f64,
    pub(crate) periodic_table_library: Option<EndfLibrary>,
    pub(crate) periodic_table_custom_z: u32,
    pub(crate) periodic_table_custom_a: u32,

    pub(crate) hdf5_tree: Option<Vec<Hdf5TreeEntry>>,

    /// Earliest invalidated workflow stage.
    pub(crate) dirty_from: Option<GuidedStep>,

    pub(crate) studio_doc_tab: StudioDocTab,
    pub(crate) studio_dock_tab: usize,
    pub(crate) studio_show_dock: bool,
    pub(crate) studio_analysis_isotope: usize,
    /// Last isotope symbol displayed in the Studio analysis tab.
    pub(crate) studio_analysis_prev_symbol: Option<String>,

    pub(crate) fitting_progress: Option<FittingProgress>,

    pub(crate) provenance_log: Vec<ProvenanceEvent>,

    pub(crate) tile_display: Vec<TileDisplayState>,

    pub(crate) export_format: ExportFormat,
    pub(crate) export_directory: Option<PathBuf>,
    pub(crate) export_status: Option<String>,

    /// Path of the last saved/loaded project file (.nrd.h5).
    pub(crate) project_file_path: Option<PathBuf>,
    /// Whether the save-mode chooser modal is open.
    pub(crate) show_save_modal: bool,
    /// Selected data mode for the next save operation.
    pub(crate) save_data_mode: SaveDataMode,
    /// Data mode used in the last explicit save (for Cmd+S re-save).
    pub(crate) last_save_mode: SaveDataMode,
    /// Whether a background save is in progress.
    pub(crate) is_saving: bool,
    /// Channel to receive the save result from the background thread.
    pub(crate) pending_save: Option<mpsc::Receiver<Result<(PathBuf, SaveDataMode), String>>>,
    /// Join handle for the background save thread (used to block on shutdown).
    pub(crate) save_join_handle: Option<std::thread::JoinHandle<()>>,

    /// Cached session from a previous run (loaded at startup, cleared on use).
    pub(crate) cached_session: Option<SessionCache>,
}

mod selection;
pub(crate) use selection::*;

pub(crate) const BROADENING_PATH_REQUIRED: &str =
    "A flight path is required for instrument broadening. Enter it in Configure.";

impl AppState {
    pub(crate) fn require_flight_path(&self) -> Result<f64, &'static str> {
        let path = self.beamline.flight_path_m;
        if path.is_finite() && path > 0. {
            Ok(path)
        } else {
            Err("A flight path is required. Enter it in Configure.")
        }
    }

    pub(crate) fn fit_path_requirement(&self) -> Option<&'static str> {
        if self.require_flight_path().is_ok() {
            None
        } else if self.spectrum_unit == SpectrumUnit::TofMicroseconds {
            Some(MEASURED_TIME_PATH_REQUIRED)
        } else if self.calibration.is_some() {
            Some(
                "A flight path is required to apply the reference calibration. Enter it in Configure.",
            )
        } else if self.resolution_enabled
            || self
                .transmission_settings
                .instrument
                .as_ref()
                .is_some_and(|instrument| {
                    use nereids_io::project::settings::{
                        FitParameter::Fixed, TransmissionInstrument,
                    };
                    !matches!(
                        instrument,
                        TransmissionInstrument::Gaussian([Fixed(0.), Fixed(0.), Fixed(0.)])
                    )
                })
        {
            Some(BROADENING_PATH_REQUIRED)
        } else if self.fit_energy_scale {
            Some("A flight path is required to fit the energy scale. Enter it in Configure.")
        } else {
            None
        }
    }

    pub(crate) fn counts_charge_ratio(&self) -> f64 {
        self.counts_charge_ratio_override.unwrap_or_else(|| {
            let ratio = self.proton_charge_sample / self.proton_charge_ob;
            if self.input_mode != InputMode::TransmissionTiff
                && self.proton_charge_sample > 0.0
                && self.proton_charge_ob > 0.0
                && ratio.is_finite()
                && ratio > 0.0
            {
                ratio
            } else {
                1.0
            }
        })
    }

    pub(crate) fn set_fit_input(&mut self, input: FitInput) {
        if self.fit_input != input {
            crate::panel_settings::initialize(self);
            crate::panel_settings::capture(self);
            self.fit_input = input;
            crate::panel_settings::apply(self);
            self.mark_dirty(GuidedStep::Analyze);
            self.clear_analyze_downstream();
        }
    }

    pub(crate) fn set_counts_charge_ratio_override(&mut self, ratio: Option<f64>) {
        let previous = self.counts_charge_ratio();
        self.counts_charge_ratio_override = ratio;
        if self.fit_input == FitInput::RawCounts && self.counts_charge_ratio() != previous {
            self.clear_analyze_downstream();
        }
    }

    pub(crate) fn cancel_spatial_map(&mut self) {
        if let Some(progress) = self.fitting_progress.take() {
            progress.cancel.store(true, Ordering::Relaxed);
        }
        self.pending_spatial = None;
        self.is_fitting = false;
    }

    pub(crate) fn clear_analyze_downstream(&mut self) {
        if self.pending_spatial.is_some() {
            self.cancel_spatial_map();
            self.status_message = "Spatial mapping cancelled.".into();
        }
        self.pixel_fit_result = None;
        self.counts_pixel = None;
        self.counts_observed = None;
        self.spatial_result = None;
        self.counts_spatial = None;
        self.residuals_cache = None;
        self.last_fit_feedback = None;
        self.fitting_rois.clear();
        self.show_analyze_fit_info = false;
    }

    pub(crate) fn clear_spectrum_fit(&mut self) {
        self.pixel_fit_result = None;
        self.counts_pixel = None;
        self.counts_observed = None;
        self.residuals_cache = None;
        self.last_fit_feedback = None;
        self.show_analyze_fit_info = false;
    }

    /// Signal current workers, drop their receivers and renew the cancellation token.
    pub(crate) fn cancel_pending_tasks(&mut self) {
        self.cancel_token.store(true, Ordering::Relaxed);
        self.cancel_token = Arc::new(AtomicBool::new(false));
        self.cancel_spatial_map();
        self.pending_endf = None;
        self.pending_fm_endf = None;
        self.pending_detect_endf = None;
        self.is_fetching_endf = false;
        self.is_fetching_fm_endf = false;
        self.is_fetching_detect_endf = false;
        for e in &mut self.isotope_entries {
            if e.endf_status == EndfStatus::Fetching {
                e.endf_status = EndfStatus::Pending;
            }
        }
        for g in self.isotope_groups.iter_mut().chain(&mut self.fm_groups).chain(&mut self.detect_groups) {
            for m in &mut g.members {
                if m.endf_status == EndfStatus::Fetching {
                    m.endf_status = EndfStatus::Pending;
                }
            }
        }
        for e in &mut self.fm_isotope_entries {
            if e.endf_status == EndfStatus::Fetching {
                e.endf_status = EndfStatus::Pending;
            }
        }
        for e in &mut self.detect_matrix_entries {
            if e.endf_status == EndfStatus::Fetching {
                e.endf_status = EndfStatus::Pending;
            }
        }
        for e in &mut self.detect_trace_entries {
            if e.endf_status == EndfStatus::Fetching {
                e.endf_status = EndfStatus::Pending;
            }
        }
        self.fm_spectrum = None;
        self.fm_per_isotope_spectra.clear();
        self.detect_results.clear();
    }

    /// Invalidate normalized data and downstream fits while retaining the input sample.
    pub(crate) fn invalidate_fit_results(&mut self) {
        self.cancel_pending_tasks();
        self.preparation_error = None;
        self.normalized = None;
        self.pixel_fit_result = None;
        self.counts_pixel = None;
        self.counts_observed = None;
        self.residuals_cache = None;
        self.spatial_result = None;
        self.counts_spatial = None;
        self.last_fit_feedback = None;
        self.fitting_rois.clear();
        self.export_status = None;
    }

    /// Replace the detection component and merge it with the file mask when shapes agree.
    #[must_use = "declared-mask-drop notice: surface it (provenance/status), never drop it (#646 F1)"]
    pub(crate) fn set_detected_dead_pixels(
        &mut self,
        detected: Option<Array2<bool>>,
    ) -> Option<String> {
        self.detected_dead_pixels = detected.clone();
        let mut notice = None;
        self.dead_pixels = match (self.file_dead_pixels.clone(), detected) {
            (Some(mut declared), Some(det)) if declared.dim() == det.dim() => {
                ndarray::Zip::from(&mut declared)
                    .and(&det)
                    .for_each(|m, &d| *m = *m || d);
                Some(declared)
            }
            (Some(declared), Some(det)) => {
                notice = Some(format!(
                    "Declared pixel mask {} does not match the data \
                     geometry {}; declared mask ignored for this \
                     recomputation — detected-only mask applied",
                    crate::fit_display::dimensions(declared.shape()),
                    crate::fit_display::dimensions(det.shape())
                ));
                Some(det)
            }
            (Some(declared), None) => Some(declared),
            (None, det) => det,
        };
        notice
    }

    /// Cancel pending work and clear selections, normalization and results.
    pub(crate) fn invalidate_results(&mut self) {
        self.cancel_pending_tasks();
        self.selected_pixel = None;
        self.rois.clear();
        self.selected_roi = None;
        self.pixel_fit_result = None;
        self.counts_pixel = None;
        self.counts_observed = None;
        self.residuals_cache = None;
        self.spatial_result = None;
        self.counts_spatial = None;
        self.last_fit_feedback = None;
        self.fitting_rois.clear();
        self.preview_image = None;
        self.energies = None;
        self.preparation_error = None;
        self.normalized = None;
        self.dead_pixels = None;
        self.file_dead_pixels = None;
        self.detected_dead_pixels = None;
        self.spectrum_values = None;
        self.tile_display.clear();
        self.export_status = None;
        self.rebin_applied = false;
        self.rebin_factor = 1;
        self.analyze_tof_slice_index = 0;
        self.dirty_from = None;
    }

    /// Compute the bounding box of all ROIs, or `None` if no ROIs exist.
    pub(crate) fn bounding_roi(&self) -> Option<RoiSelection> {
        if self.rois.is_empty() {
            return None;
        }
        let mut y_start = usize::MAX;
        let mut y_end = 0;
        let mut x_start = usize::MAX;
        let mut x_end = 0;
        for r in &self.rois {
            y_start = y_start.min(r.y_start);
            y_end = y_end.max(r.y_end);
            x_start = x_start.min(r.x_start);
            x_end = x_end.max(r.x_end);
        }
        Some(RoiSelection {
            y_start,
            y_end,
            x_start,
            x_end,
        })
    }

    /// Mark the pipeline as dirty from the given step.
    ///
    /// Uses min-semantics: if already dirty from an earlier step, keeps the
    /// earlier one. Called by Studio parameter edits to track what needs
    /// re-running.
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

    /// Index of the current step in the pipeline, or `None` if not a pipeline step.
    pub(crate) fn pipeline_index(&self) -> Option<usize> {
        self.pipeline
            .iter()
            .position(|e| e.step == self.guided_step)
    }

    /// Return the one-based number for a required step.
    pub(crate) fn step_display_number(&self, step: GuidedStep) -> Option<u8> {
        let mut n = 0u8;
        for entry in &self.pipeline {
            if !entry.optional {
                n += 1;
            }
            if entry.step == step {
                return if entry.optional { None } else { Some(n) };
            }
        }
        None
    }

    /// Navigate to the next step in the pipeline.
    pub(crate) fn nav_next(&mut self) {
        if let Some(idx) = self.pipeline_index()
            && idx + 1 < self.pipeline.len()
        {
            self.guided_step = self.pipeline[idx + 1].step;
            self.status_message = String::new();
        }
    }

    /// Return to the preceding stage or the wizard at the start of the workflow.
    pub(crate) fn nav_prev(&mut self) {
        if let Some(idx) = self.pipeline_index() {
            if idx > 0 {
                self.guided_step = self.pipeline[idx - 1].step;
            } else {
                self.guided_step = GuidedStep::Wizard;
                self.wizard_step = 2;
            }
            self.status_message = String::new();
        }
    }

    /// Recompute the pipeline from the current fitting_type and data_type.
    pub(crate) fn rebuild_pipeline(&mut self) {
        if let (Some(ft), Some(dt)) = (self.fitting_type, self.data_type) {
            self.pipeline = GuidedStep::pipeline(ft, dt);
        }
    }

    /// Allocate display entries for the current result tiles.
    pub(crate) fn init_tile_display(&mut self, n_density_maps: usize) {
        let has_temp = self
            .spatial_result
            .as_ref()
            .is_some_and(|r| r.temperature_map.is_some());
        let needed = n_density_maps + 1 + has_temp as usize;
        self.tile_display
            .resize_with(needed, TileDisplayState::default);
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            transmission_settings: Default::default(),
            counts_settings: Default::default(),
            panels_initialized: false,
            input_mode: InputMode::TiffPair,
            sample_path: None,
            open_beam_path: None,
            sample_data: None,
            open_beam_data: None,
            open_beam_tof_axis: None,
            preparation_error: None,
            normalized: None,
            dead_pixels: None,
            file_dead_pixels: None,
            detected_dead_pixels: None,
            load_error: false,
            rebin_factor: 1,
            rebin_applied: false,

            spectrum_path: None,
            spectrum_values: None,
            spectrum_unit: SpectrumUnit::TofMicroseconds,
            spectrum_kind: SpectrumValueKind::BinEdges,

            beamline: BeamlineParams::default(),
            proton_charge_sample: 1.0,
            proton_charge_ob: 1.0,

            energies: None,

            isotope_entries: Vec::new(),
            isotope_groups: Vec::new(),
            endf_library: EndfLibrary::default(),

            resolution_enabled: false,
            resolution_mode: ResolutionMode::default(),

            temperature_k: 296.0,
            counts_max_iterations: 200,
            calibration: None,
            normalization_reference_ev: None,
            fit_temperature: false,
            fit_energy_scale: false,
            fit_energy_range: None,
            show_advanced_solver: None,
            uncertainty_is_estimated: false,
            transmission_background: false,
            counts_fit_anorm: false,
            baseline_enabled: false,
            counts_charge_ratio_override: None,

            selected_pixel: None,
            rois: Vec::new(),
            selected_roi: None,
            fitting_rois: Vec::new(),
            show_history_window: false,
            show_analyze_fit_info: false,
            show_isotope_track_picker: false,
            hidden_isotope_tracks: std::collections::HashSet::new(),

            pixel_fit_result: None,
            counts_pixel: None,
            counts_observed: None,
            fit_result_gen: 0,
            residuals_cache: None,
            spatial_result: None,
            counts_spatial: None,
            last_fit_feedback: None,

            fitting_type: None,
            data_type: None,
            pipeline: Vec::new(),
            wizard_step: 0,

            ui_mode: UiMode::Guided,
            guided_step: GuidedStep::Landing,
            theme_preference: ThemePreference::Auto,
            last_applied_dark_mode: None,
            sidebar_collapsed: false,
            status_message: "Ready".into(),
            is_fitting: false,
            is_fetching_endf: false,
            egui_ctx: None,
            file_dialogs: Default::default(),
            native_dialog_warning: None,

            hdf5_path: None,
            hdf5_ob_path: None,
            nexus_metadata: None,
            nexus_probe_error: None,
            event_n_bins: 500,
            event_tof_min_us: 1000.0,
            event_tof_max_us: 20000.0,
            event_height: 512,
            event_width: 512,

            fit_input: FitInput::default(),
            normalize_spectrum_source: SpectrumDataSource::FullImage,
            normalize_spectrum_axis: SpectrumAxis::EnergyEv,
            tof_slice_index: 0,
            show_resonance_dips: false,

            analyze_spectrum_axis: SpectrumAxis::EnergyEv,
            analyze_tof_slice_index: 0,

            pending_spatial: None,
            pending_endf: None,
            cancel_token: Arc::new(AtomicBool::new(false)),

            preview_image: None,
            map_display_isotope: 0,

            fm_isotope_entries: Vec::new(),
            fm_groups: Vec::new(),
            fm_endf_library: EndfLibrary::default(),
            pending_fm_endf: None,
            is_fetching_fm_endf: false,
            fm_temperature_k: 296.0,
            fm_spectrum_axis: SpectrumAxis::EnergyEv,
            fm_spectrum: None,
            fm_per_isotope_spectra: Vec::new(),
            fm_energies: None,
            fm_resolution_enabled: false,
            fm_resolution_mode: ResolutionMode::default(),

            detect_matrix_entries: Vec::new(),
            detect_groups: Vec::new(),
            detect_trace_entries: Vec::new(),
            detect_snr_threshold: 3.0,
            detect_i0: 100_000.0,
            detect_energy_min: 1.0,
            detect_energy_max: 100.0,
            detect_n_energy_points: 2000,
            detect_results: Vec::new(),
            pending_detect_endf: None,
            is_fetching_detect_endf: false,
            detect_endf_library: EndfLibrary::default(),
            detect_temperature_k: 296.0,
            detect_resolution_enabled: false,
            detect_resolution_mode: ResolutionMode::default(),

            editing_isotope_density: None,

            periodic_table_open: false,
            periodic_table_target: PeriodicTableTarget::Configure,
            periodic_table_selected_z: None,
            periodic_table_selected_isotopes: Vec::new(),
            periodic_table_density: 0.001,
            periodic_table_library: None,
            periodic_table_custom_z: 94,
            periodic_table_custom_a: 239,

            hdf5_tree: None,

            dirty_from: None,
            studio_doc_tab: StudioDocTab::Analysis,
            studio_dock_tab: 0,
            studio_show_dock: true,
            studio_analysis_isotope: 0,
            studio_analysis_prev_symbol: None,
            fitting_progress: None,

            provenance_log: Vec::new(),
            tile_display: Vec::new(),
            export_format: ExportFormat::Tiff,
            export_directory: None,
            export_status: None,

            project_file_path: None,
            show_save_modal: false,
            save_data_mode: SaveDataMode::Linked,
            last_save_mode: SaveDataMode::Linked,
            is_saving: false,
            pending_save: None,
            save_join_handle: None,

            cached_session: None,
        }
    }
}

#[cfg(test)]
mod tests;
