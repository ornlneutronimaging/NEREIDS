use super::*;

/// Which target list an ENDF fetch result belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FetchTarget {
    Configure,
    ForwardModel,
    DetectMatrix,
    DetectTrace,
}

/// Isotope fetch result keyed by atomic and mass number.
pub(crate) struct EndfFetchResult {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) target: FetchTarget,
    pub(crate) symbol: String,
    pub(crate) result: Result<ResonanceData, String>,
}

/// Input mode: which type of data is being loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum InputMode {
    /// Sample TIFF stack + Open beam TIFF stack + Spectrum file.
    TiffPair,
    /// Pre-normalized transmission TIFF + Spectrum file.
    TransmissionTiff,
    /// HDF5/NeXus file with pre-histogrammed counts.
    Hdf5Histogram,
    /// HDF5/NeXus file with raw neutron events (histogrammed on load).
    Hdf5Event,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum FitInput {
    #[serde(alias = "LevenbergMarquardt")]
    NormalizedTransmission,
    #[default]
    #[serde(alias = "PoissonKL")]
    RawCounts,
}

#[derive(Clone, Default)]
pub(crate) struct CalibrationSource {
    pub(crate) path: Option<PathBuf>,
    fallback: Option<Arc<nereids_analysis::Axis>>,
    factor: usize,
}

impl AppState {
    pub(crate) fn reference_for(
        &self,
        panel: &nereids_analysis::FitSettings,
    ) -> nereids_analysis::ReferenceValues {
        let mut reference = self.reference.clone();
        if !self.reference_matches(&panel.spectrum.groups) {
            reference.densities.clear();
        }
        reference
    }

    pub(crate) fn set_fit_input(&mut self, input: FitInput) {
        if self.fit_input != input {
            crate::panel_settings::initialize(self);
            crate::panel_settings::capture(self);
            let next = match input {
                FitInput::RawCounts => {
                    self.transmission_settings.reference =
                        Some(self.reference_for(&self.transmission_settings));
                    &mut self.counts_settings
                }
                FitInput::NormalizedTransmission => {
                    self.counts_settings.reference =
                        Some(self.reference_for(&self.counts_settings));
                    &mut self.transmission_settings
                }
            };
            self.reference = next.reference.take().unwrap_or_default();
            self.reference_groups.clone_from(&next.spectrum.groups);
            self.fit_input = input;
            crate::panel_settings::apply(self);
            self.mark_dirty(GuidedStep::Analyze);
            self.settings_changed();
        }
    }

    pub(crate) fn beam_source(&self) -> Option<&PathBuf> {
        self.open_beam_path
            .as_ref()
            .or(self.hdf5_ob_path.as_ref())
            .or(self.exposure_beam.as_ref())
    }

    const REENTER_EXPOSURE: &str = "Enter the proton charges or exposure ratio again.";

    pub(crate) fn settings_changed(&mut self) {
        if self.exposure_entered() && self.exposure().is_ok() {
            let review = crate::notice::Action::ReviewFit;
            let panel =
                self.notices.active.iter().any(|n| {
                    n.action == Some(review) && n.summary.ends_with(Self::REENTER_EXPOSURE)
                });
            self.notices
                .clear_where(|n| n.summary.ends_with(Self::REENTER_EXPOSURE));
            if panel {
                self.notices
                    .warn(self.fit_label(), self.panel_notice(), review);
            }
        }
        self.pixel_changed = Ok(self.pixel_fit_result.is_some());
        self.map_changed = Ok(self.spatial_result.is_some());
        self.pending_changed = self.is_fitting;
    }

    pub(crate) fn clear_exposure(&mut self) {
        self.exposure_beam = None;
        if self.input_mode != InputMode::TransmissionTiff && self.exposure_entered() {
            self.notices.warn(
                Self::REENTER_EXPOSURE,
                "Enter both proton charges or the exposure ratio again in Normalize.".into(),
                crate::notice::Action::Inputs,
            );
        }
        self.proton_charge_sample = None;
        self.proton_charge_ob = None;
        self.counts_charge_ratio_override = None;
    }

    pub(crate) fn acquisition_geometry(&self) -> Geometry {
        self.before_calibration.unwrap_or(self.geometry)
    }

    pub(crate) fn fit_geometry(&self) -> Geometry {
        // Detector times must be reconstructed on the scale that produced the file's energies.
        match self.axis.unit {
            SpectrumUnit::EnergyEv => self.acquisition_geometry(),
            SpectrumUnit::TofMicroseconds => self.geometry,
        }
    }

    pub(crate) fn apply_calibration(
        &mut self,
        c: nereids_physics::calibration::Calibration,
        report: Option<nereids_analysis::CalibrationReport>,
    ) {
        self.before_calibration.get_or_insert(self.geometry);
        self.geometry.time_zero_us = Some(c.energy_scale.t0_us);
        self.geometry.flight_path_m = Some(c.energy_scale.flight_path_m);
        self.calibration = Some(c);
        self.calibration_report = report;
        self.calibration_source = Default::default();
        self.calibration_source.path = self.reference_source.as_ref().map(|(_, p)| p.clone());
        self.check_calibration_axis();
        crate::guided::normalize::beamline_changed(self);
    }

    pub(crate) fn clear_calibration(&mut self) {
        self.geometry = self.acquisition_geometry();
        self.before_calibration = None;
        self.calibration = None;
        self.calibration_source = Default::default();
        self.calibration_report = None;
        self.notices
            .clear_where(|n| n.action == Some(crate::notice::Action::Calibration));
        crate::guided::normalize::beamline_changed(self);
    }

    pub(crate) fn other_sample(&self) -> bool {
        matches!((&self.calibration_source.path, &self.reference_source),
            (Some(foil), Some((_, sample))) if foil != sample)
    }

    pub(crate) fn check_calibration_axis(&mut self) {
        if self.calibration.is_none() || self.other_sample() || self.axis.values.is_empty() {
            return;
        }
        let source = &mut self.calibration_source;
        let report = self
            .calibration_report
            .as_ref()
            .and_then(|r| r.provenance.as_ref());
        let axis: &nereids_analysis::Axis = match report {
            Some(p) => &p.axis,
            None => source
                .fallback
                .get_or_insert_with(|| Arc::new(self.axis.clone())),
        };
        if self.rebin_applied {
            if axis == &self.axis {
                source.factor = self.rebin_factor;
            }
            return;
        }
        let raw = &self.axis.values;
        // A project saved after reloading the raw files may only retain the fitted boundaries.
        if source.factor == 0 && axis.kind == SpectrumValueKind::BinEdges {
            source.factor = raw
                .iter()
                .position(|v| Some(v) == axis.values.get(1))
                .unwrap_or(1);
        }
        let same = if source.factor > 1 {
            axis.values == nereids_io::reduce::rebin_edges(raw, source.factor)
        } else {
            axis.values == *raw
        };
        if !same || axis.unit != self.axis.unit || axis.kind != self.axis.kind {
            self.discard_calibration();
        }
    }

    pub(crate) fn discard_calibration(&mut self) {
        if self.calibration.is_some() {
            let old = self.geometry;
            self.clear_calibration();
            let value =
                |v: Option<f64>, unit| v.map_or_else(|| "unset".into(), |x| format!("{x} {unit}"));
            self.notices.warn(
                "Reference calibration cleared.",
                format!(
                    "Flight path {} → {}, time origin {} → {}. Calibrate again to use a reference.",
                    value(old.flight_path_m, "m"),
                    value(self.geometry.flight_path_m, "m"),
                    value(old.time_zero_us, "µs"),
                    value(self.geometry.time_zero_us, "µs")
                ),
                crate::notice::Action::Cleared,
            );
        }
    }

    pub(crate) fn set_response(&mut self, enabled: Option<bool>) {
        self.discard_calibration();
        self.resolution_enabled = enabled == Some(true);
        let instrument = match enabled {
            Some(true) => self.resolution_mode.instrument(),
            Some(false) => Some(nereids_analysis::TransmissionInstrument::NoBroadening),
            None => None,
        };
        self.transmission_settings.instrument = instrument.clone();
        self.counts_settings.instrument = instrument;
    }

    pub(crate) fn select_estimator(&mut self) {
        let path = self.estimator();
        if !self.panels_initialized {
            self.fit_input = path;
        } else if self.fit_input != path {
            self.set_fit_input(path);
            let mut summary = self.fit_label().to_owned();
            let mut detail = self.panel_notice();
            if self.notices.latest.action == Some(crate::notice::Action::Inputs) {
                summary.push_str(&format!(" {}", self.notices.latest.summary));
                detail.push_str(&format!(" {}", self.notices.latest.detail));
            }
            self.notices
                .warn(&summary, detail, crate::notice::Action::ReviewFit);
        }
    }

    pub(crate) fn panel_notice(&self) -> String {
        let mut notice = self.fit_label().to_owned();
        if self.fit_input == FitInput::RawCounts {
            notice.push_str(
                " Check the Counts panel’s own temperature, fit window, isotopes and reference.",
            );
        }
        notice
    }

    pub(crate) fn missing_pair(&self) -> bool {
        let edge = self.axis.kind == nereids_analysis::SpectrumValueKind::BinEdges;
        self.input_mode != InputMode::TransmissionTiff
            && !matches!((&self.sample_data, &self.open_beam_data), (Some(s), Some(b))
                if s.dim() == b.dim() && self.axis.values.len() == s.dim().0 + usize::from(edge))
    }

    pub(crate) fn fit_label(&self) -> &'static str {
        if self.missing_pair() {
            "Load the sample, open beam and spectrum axis to choose the fit."
        } else if self.fit_input == FitInput::RawCounts {
            crate::quantity::FIT_PAIRED
        } else if self.input_mode == InputMode::TransmissionTiff {
            crate::quantity::FIT_DIRECT
        } else if self.axis.kind == nereids_analysis::SpectrumValueKind::BinCenters {
            "Transmission fit. The bin edges are missing."
        } else if !self.axis.increasing_time_edges() {
            "Transmission fit. The bin edges run backwards in time."
        } else {
            "Transmission fit. These data are not whole counts."
        }
    }

    pub(crate) fn estimator(&self) -> FitInput {
        if self.missing_pair() {
            self.fit_input
        } else if self.input_mode != InputMode::TransmissionTiff
            && let (Some(s), Some(b)) = (&self.sample_data, &self.open_beam_data)
            && nereids_io::reduce::counts_pair(&self.axis, s, b)
        {
            FitInput::RawCounts
        } else {
            FitInput::NormalizedTransmission
        }
    }
}

impl InputMode {
    pub(crate) fn fit_input(self) -> FitInput {
        if self == Self::TransmissionTiff {
            FitInput::NormalizedTransmission
        } else {
            FitInput::RawCounts
        }
    }
}

/// Data source for the normalize-preview spectrum plot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpectrumDataSource {
    /// Average over all pixels in the full image.
    FullImage,
    /// Average over the selected ROI.
    RoiAverage,
}

/// X-axis unit for the spectrum plot in the normalize preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpectrumAxis {
    EnergyEv,
    TofMicroseconds,
}

/// Prominent feedback from a fit operation, displayed in the Analyze controls.
#[derive(Debug, Clone)]
pub(crate) struct FitFeedback {
    /// True if fit converged.
    pub(crate) success: bool,
    /// Fit outcome displayed alongside the diagnostic.
    pub(crate) summary: String,
    /// Per-isotope densities: (symbol, density_atoms_per_barn).
    pub(crate) densities: Vec<(String, f64)>,
    /// Fitted temperature (K), when temperature fitting was enabled.
    pub(crate) temperature_k: Option<f64>,
    /// Fit configuration warnings displayed with the result.
    pub(crate) warnings: Vec<String>,
}

/// A single provenance event in the session audit trail.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProvenanceEvent {
    pub(crate) timestamp: std::time::SystemTime,
    pub(crate) kind: ProvenanceEventKind,
    pub(crate) message: String,
}

/// Classification of provenance events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProvenanceEventKind {
    DataLoaded,
    ConfigChanged,
    Normalized,
    AnalysisRun,
    Exported,
    ProjectSaved,
    ProjectLoaded,
}

impl ProvenanceEventKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::DataLoaded => "Data loaded",
            Self::ConfigChanged => "Configuration changed",
            Self::Normalized => "Normalized",
            Self::AnalysisRun => "Analysis run",
            Self::Exported => "Exported",
            Self::ProjectSaved => "Project saved",
            Self::ProjectLoaded => "Project loaded",
        }
    }
}

impl ProvenanceEvent {
    /// Format the timestamp as "YYYY-MM-DD HH:MM:SS UTC".
    pub(crate) fn formatted_timestamp(&self) -> String {
        self.timestamp
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| {
                let secs = d.as_secs();
                let days = secs / 86400;
                let time_secs = secs % 86400;
                let h = time_secs / 3600;
                let m = (time_secs / 60) % 60;
                let s = time_secs % 60;
                let (y, mo, day) = days_to_civil(days);
                format!("{y:04}-{mo:02}-{day:02} {h:02}:{m:02}:{s:02} UTC")
            })
            .unwrap_or_else(|_| "????-??-?? ??:??:?? UTC".to_string())
    }
}

/// Convert days since Unix epoch to (year, month, day).
///
/// Algorithm from Howard Hinnant's `chrono`-compatible civil date conversion.
pub(crate) fn days_to_civil(days: u64) -> (i32, u32, u32) {
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m as u32, d as u32)
}

/// Available colormaps for density map rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Colormap {
    Viridis,
    Inferno,
    Plasma,
    Grayscale,
}

impl Colormap {
    pub(crate) const ALL: [Colormap; 4] = [
        Colormap::Viridis,
        Colormap::Inferno,
        Colormap::Plasma,
        Colormap::Grayscale,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Viridis => "Viridis",
            Self::Inferno => "Inferno",
            Self::Plasma => "Plasma",
            Self::Grayscale => "Grayscale",
        }
    }
}

/// Export format for spatial mapping results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExportFormat {
    Tiff,
    Hdf5,
    Markdown,
}

impl ExportFormat {
    pub(crate) const ALL: [ExportFormat; 3] = [
        ExportFormat::Tiff,
        ExportFormat::Hdf5,
        ExportFormat::Markdown,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Tiff => "TIFF (f32)",
            Self::Hdf5 => "HDF5",
            Self::Markdown => "Markdown Report",
        }
    }
}

/// Data mode for project file save.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum SaveDataMode {
    #[default]
    Linked,
    Embedded,
}

/// Per-tile display settings for density map rendering.
#[derive(Debug, Clone)]
pub(crate) struct TileDisplayState {
    pub(crate) colormap: Colormap,
}

impl Default for TileDisplayState {
    fn default() -> Self {
        Self {
            colormap: Colormap::Viridis,
        }
    }
}

/// Target context for the periodic table modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PeriodicTableTarget {
    Configure,
    ConfigureGroup,
    ForwardModel,
    DetectMatrix,
    DetectTrace,
}

/// Pulse family and its input values.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) enum ResolutionMode {
    Moderator {
        shape: [Option<f64>; 6],
        grid: (f64, f64, usize, usize),
    },
    /// Analytical Gaussian: Δt (μs) and ΔL (m).
    Gaussian {
        delta_t_us: Option<f64>,
        delta_l_m: Option<f64>,
    },
    /// Tabulated from a VENUS/FTS resolution file.
    Tabulated {
        path: PathBuf,
        #[serde(skip)]
        data: Option<Arc<nereids_physics::resolution::TabulatedResolution>>,
        #[serde(skip)]
        error: Option<String>,
    },
}

impl ResolutionMode {
    pub(crate) fn moderator() -> Self {
        Self::Moderator {
            shape: [None; 6],
            grid: nereids_analysis::defaults::MODERATOR_GRID,
        }
    }
    pub(crate) fn instrument(&self) -> Option<nereids_analysis::TransmissionInstrument> {
        let Self::Moderator {
            shape,
            grid: (lo, hi, ne, nt),
        } = self
        else {
            return None;
        };
        if shape.contains(&None) {
            return None;
        }
        Some(nereids_analysis::TransmissionInstrument::Moderator {
            shape: shape.map(|v| nereids_analysis::Param::Fixed(v.unwrap())),
            energy_bounds: [*lo, *hi],
            grid_shape: [*ne, *nt],
        })
    }
}
impl PartialEq for ResolutionMode {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Moderator { shape: a, grid: x }, Self::Moderator { shape: b, grid: y }) => {
                a == b && x == y
            }
            (
                Self::Gaussian {
                    delta_t_us: dt1,
                    delta_l_m: dl1,
                },
                Self::Gaussian {
                    delta_t_us: dt2,
                    delta_l_m: dl2,
                },
            ) => dt1 == dt2 && dl1 == dl2,
            (
                Self::Tabulated {
                    path: p1,
                    data: d1,
                    error: e1,
                },
                Self::Tabulated {
                    path: p2,
                    data: d2,
                    error: e2,
                },
            ) => match (d1, d2) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => p1 == p2 && e1 == e2,
                _ => false,
            },
            _ => false,
        }
    }
}

impl Default for ResolutionMode {
    fn default() -> Self {
        Self::Gaussian {
            delta_t_us: None,
            delta_l_m: None,
        }
    }
}

/// A trace isotope entry for detectability analysis.
#[derive(Clone)]
pub(crate) struct DetectTraceEntry {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) symbol: String,
    pub(crate) concentration_ppm: f64,
    pub(crate) resonance_data: Option<Arc<ResonanceData>>,
    pub(crate) endf_status: EndfStatus,
}

impl AppState {
    pub(crate) fn record_time_note(
        &mut self,
        arm: usize,
        path: &std::path::Path,
        note: Option<String>,
    ) {
        self.nexus_notes[arm] = note.map(|note| {
            let source = ["Sample", "Open beam"][arm];
            let file = path.file_name().unwrap_or_default().to_string_lossy();
            self.log_provenance(
                ProvenanceEventKind::DataLoaded,
                format!("{source} {file}. {note}"),
            );
            format!("{source}. {note}")
        });
    }

    pub(crate) fn measurement(&self) -> Option<(InputMode, PathBuf)> {
        let path = match self.input_mode {
            InputMode::TiffPair | InputMode::TransmissionTiff => self.sample_path.as_ref(),
            InputMode::Hdf5Histogram | InputMode::Hdf5Event => self.hdf5_path.as_ref(),
        }
        .or(self.project_file_path.as_ref())?;
        Some((
            self.input_mode,
            path.canonicalize().unwrap_or_else(|_| path.clone()),
        ))
    }

    pub(crate) fn sample_loaded(&mut self, file: Geometry) {
        let source = self.measurement();
        self.file_geometry = file;
        if source == self.reference_source {
            let current = self
                .before_calibration
                .as_mut()
                .unwrap_or(&mut self.geometry);
            current.flight_path_m = current.flight_path_m.or(file.flight_path_m);
            current.time_zero_us = current.time_zero_us.or(file.time_zero_us);
            return;
        }
        if self.reference_source.is_some() {
            self.reference = Default::default();
            self.reference_groups.clear();
            self.counts_settings.reference = None;
            self.transmission_settings.reference = None;
        }
        self.reference_source = source;
        if self.calibration.is_some() {
            self.before_calibration = Some(file);
        } else {
            self.geometry = file;
        }
    }
}
