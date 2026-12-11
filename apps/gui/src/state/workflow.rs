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

/// Analysis mode — determines how fitting operates in the Analyze step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum AnalysisMode {
    /// Fit every pixel independently (full spatial map).
    FullSpatialMap,
    /// Average ROI into one spectrum, fit once.
    RoiSingleSpectrum,
    /// Bin NxN pixels, fit the binned map.
    SpatialBinning(u8),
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
#[derive(Debug, Clone)]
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
    pub(crate) show_colorbar: bool,
}

impl Default for TileDisplayState {
    fn default() -> Self {
        Self {
            colormap: Colormap::Viridis,
            show_colorbar: false,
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

/// Resolution broadening mode: parametric Gaussian or tabulated from file.
#[derive(Clone, Debug)]
pub(crate) enum ResolutionMode {
    /// Analytical Gaussian: Δt (μs) and ΔL (m).
    Gaussian { delta_t_us: f64, delta_l_m: f64 },
    /// Tabulated from a VENUS/FTS resolution file.
    Tabulated {
        path: PathBuf,
        data: Option<Arc<nereids_physics::resolution::TabulatedResolution>>,
        error: Option<String>,
    },
}

impl PartialEq for ResolutionMode {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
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
            delta_t_us: 1.0,
            delta_l_m: 0.01,
        }
    }
}

/// A trace isotope entry for detectability analysis.
pub(crate) struct DetectTraceEntry {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) symbol: String,
    pub(crate) concentration_ppm: f64,
    pub(crate) resonance_data: Option<ResonanceData>,
    pub(crate) endf_status: EndfStatus,
}

/// Progress state for spatial mapping.
///
/// Holds an `Arc<AtomicUsize>` shared with the background thread and the
/// pixel total.  Display code reads the atomic directly each frame — no
/// intermediate polling step, no sync issues.
pub(crate) struct FittingProgress {
    pub(crate) cancel: Arc<AtomicBool>,
    counter: Arc<AtomicUsize>,
    total: usize,
}

impl FittingProgress {
    pub(crate) fn new(total: usize) -> (Self, Arc<AtomicUsize>) {
        let counter = Arc::new(AtomicUsize::new(0));
        let handle = Arc::clone(&counter);
        (
            Self {
                counter,
                total,
                cancel: Arc::new(AtomicBool::new(false)),
            },
            handle,
        )
    }

    /// Current number of completed pixels (reads atomic).
    pub(crate) fn done(&self) -> usize {
        self.counter.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn total(&self) -> usize {
        self.total
    }

    pub(crate) fn fraction(&self) -> f32 {
        self.done() as f32 / self.total.max(1) as f32
    }
}

/// Cached residuals data for the Studio dock, avoiding per-frame model rebuild.
#[derive(Clone, Debug)]
pub(crate) struct CachedResiduals {
    /// Generation counter of the `pixel_fit_result` that produced this cache.
    pub(crate) fit_gen: u64,
    /// Selected pixel at cache time.
    pub(crate) pixel: (usize, usize),
    /// Resolution enabled flag at cache time.
    pub(crate) resolution_enabled: bool,
    /// Resolution mode at cache time (compared via PartialEq).
    pub(crate) resolution_mode: ResolutionMode,
    /// Flight path at cache time (affects Gaussian resolution).
    pub(crate) flight_path_m: f64,
    /// Effective temperature used for the forward model overlay.
    pub(crate) temperature_k: f64,
    /// Reduced chi-squared (stored so display doesn't need to re-extract).
    pub(crate) chi2_r: f64,
    /// Residual points: (energy_ev, residual_value).
    pub(crate) residuals: Vec<(f64, f64)>,
    /// RMS of residuals.
    pub(crate) rms: f64,
    /// Maximum absolute residual.
    pub(crate) max_abs: f64,
    /// Number of finite residual points.
    pub(crate) n_points: usize,
}
