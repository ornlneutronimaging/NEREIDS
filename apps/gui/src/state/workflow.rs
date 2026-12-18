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

impl FitInput {
    pub(crate) fn from_source(mode: InputMode) -> Self {
        match mode {
            InputMode::TransmissionTiff => Self::NormalizedTransmission,
            InputMode::TiffPair | InputMode::Hdf5Histogram | InputMode::Hdf5Event => {
                Self::RawCounts
            }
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
fn days_to_civil(days: u64) -> (i32, u32, u32) {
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
#[derive(Clone, Debug)]
pub(crate) enum ResolutionMode {
    Moderator {
        shape: [Option<f64>; 6],
        grid: (f64, f64, usize, usize),
        automatic: bool,
        nearest: bool,
    },
    /// Analytical Gaussian: Δt (μs) and ΔL (m).
    Gaussian {
        delta_t_us: Option<f64>,
        delta_l_m: Option<f64>,
    },
    /// Tabulated from a VENUS/FTS resolution file.
    Tabulated {
        path: PathBuf,
        data: Option<Arc<nereids_physics::resolution::TabulatedResolution>>,
        source: Option<Arc<nereids_io::project::sources::Source>>,
        error: Option<String>,
    },
}

impl ResolutionMode {
    pub(crate) fn automatic_grid(&self) -> bool {
        matches!(
            self,
            Self::Moderator {
                automatic: true,
                ..
            }
        )
    }

    pub(crate) fn same_pulse(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Moderator {
                    shape: a, grid: g, ..
                },
                Self::Moderator {
                    shape: b, grid: h, ..
                },
            ) => a == b && g == h,
            (Self::Tabulated { data: Some(a), .. }, Self::Tabulated { data: Some(b), .. }) => {
                Arc::ptr_eq(a, b)
                    || (a.flight_path_m() == b.flight_path_m()
                        && a.ref_energies() == b.ref_energies()
                        && a.kernels() == b.kernels())
            }
            _ => self == other,
        }
    }

    pub(crate) fn restore_table(state: &crate::state::AppState, path: PathBuf) -> Self {
        let mut mode = Self::default();
        crate::widgets::design::apply_resolution_file(
            &mut mode,
            path,
            state.geometry.flight_path_m.unwrap_or_default(),
        );
        if let Self::Tabulated { data, .. } = &mut mode {
            if state.transmission_settings.extend_response_nearest
                && let Some(tab) = data
            {
                Arc::make_mut(tab).coverage =
                    nereids_physics::resolution::KernelCoverage::nearest();
            }
        }
        mode
    }

    pub(crate) fn moderator() -> Self {
        Self::Moderator {
            shape: [None; 6],
            grid: nereids_analysis::defaults::MODERATOR_GRID,
            automatic: true,
            nearest: false,
        }
    }
    pub(crate) fn instrument(&self) -> Option<nereids_analysis::TransmissionInstrument> {
        let Self::Moderator {
            shape,
            grid: (lo, hi, ne, nt),
            ..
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
            (
                Self::Moderator {
                    shape: a,
                    grid: x,
                    automatic: i,
                    nearest: p,
                },
                Self::Moderator {
                    shape: b,
                    grid: y,
                    automatic: j,
                    nearest: q,
                },
            ) => a == b && x == y && p == q && i == j,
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
                    ..
                },
                Self::Tabulated {
                    path: p2,
                    data: d2,
                    error: e2,
                    ..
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

#[derive(Clone)]
pub(crate) struct Measurement {
    pub(crate) origin: (InputMode, PathBuf),
    pub(crate) source: Option<Arc<nereids_io::project::sources::Source>>,
}

impl Measurement {
    fn matches(&self, other: &Self) -> bool {
        self.origin == other.origin
            && match (&self.source, &other.source) {
                (Some(a), Some(b)) => a.same_files(b),
                (None, None) => true,
                _ => false,
            }
    }
}

impl AppState {
    pub(crate) fn linked_sources(&self) -> nereids_io::project::sources::Sources {
        let mut links = self.sources.clone();
        if self.calibration.is_none() {
            links.reference = None;
        }
        if self.pixel_fit_result.is_none() {
            links.fit_pulse = None;
        }
        if self.spatial_result.is_none() {
            links.map_pulse = None;
        }
        links.pulse = match &self.resolution_mode {
            ResolutionMode::Tabulated { source, .. } => links.pulse.or_else(|| source.clone()),
            _ => None,
        };
        links
    }

    pub(crate) fn restore_pulse_links(&mut self) {
        if self.pixel_fit_result.is_some() && self.sources.fit_pulse.is_none() {
            self.sources.fit_pulse = self.sources.pulse.clone();
        }
        if self.spatial_result.is_some() && self.sources.map_pulse.is_none() {
            self.sources.map_pulse = self.sources.pulse.clone();
        }
    }

    fn active_pulse(&self) -> Option<Arc<nereids_io::project::sources::Source>> {
        if self.calibration.is_some() {
            return self
                .sources
                .reference
                .as_ref()
                .map_or_else(|| self.sources.pulse.clone(), |r| r.pulse.clone());
        }
        match &self.resolution_mode {
            ResolutionMode::Tabulated { source, .. } if self.resolution_enabled => source.clone(),
            _ => None,
        }
    }

    pub(crate) fn record_reference(&mut self) {
        self.sources.pulse = self.active_pulse();
        use nereids_io::project::sources::ReferenceSources;
        self.sources.reference = Some(Arc::new(ReferenceSources::from(&self.sources)));
    }

    pub(crate) fn fitted_pulse(&mut self, map: bool) {
        let pulse = self.active_pulse();
        self.sources.pulse = pulse.clone();
        if map {
            self.sources.map_pulse = pulse;
        } else {
            self.sources.fit_pulse = pulse;
        }
    }

    pub(crate) fn measurement(&self) -> Option<Measurement> {
        let path = match self.input_mode {
            InputMode::TiffPair | InputMode::TransmissionTiff => self.sample_path.as_ref(),
            InputMode::Hdf5Histogram | InputMode::Hdf5Event => self.hdf5_path.as_ref(),
        }
        .or(self.project_file_path.as_ref())?;
        Some(Measurement {
            origin: (
                self.input_mode,
                path.canonicalize().unwrap_or_else(|_| path.clone()),
            ),
            source: self.sources.sample.clone(),
        })
    }

    pub(crate) fn sample_loaded(&mut self) {
        if let Some(source) = self.measurement()
            && self
                .reference_source
                .replace(source.clone())
                .is_some_and(|previous| !previous.matches(&source))
        {
            self.reference = Default::default();
            self.reference_groups.clear();
        }
    }
}
