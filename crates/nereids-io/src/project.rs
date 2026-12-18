//! HDF5 project archives for neutron imaging analyses.
//!
//! Schema 2.2 stores typed settings under `/config` and reports under `/results`.
//! The optional float64 dataset `/data/bin_edges_us` contains measured detector-time edges in microseconds.

mod controls;
mod version;
pub use version::{check_replacement, check_version, unknown_keys};
mod fields;
mod fingerprint;
mod map;
mod reports;
pub use reports::{FitContext, ProjectReports, PulseInput, ResultInputs};
mod read_config;
mod read_data;
mod read_results;
pub mod settings;
pub mod sources;
mod write;
mod write_results;

use read_config::{read_config, read_meta};
use read_data::{read_data_links, read_endf_cache_into, read_intermediate, read_provenance_into};
use read_results::read_results;
use settings::{FitPath, FitSettings, SavedCalibration};
use write::{
    write_config, write_data_links, write_endf_cache, write_intermediate, write_meta,
    write_provenance,
};
use write_results::write_results;

use std::path::Path;

use hdf5::types::VarLenUnicode;
use ndarray::{Array2, Array3};

use nereids_endf::resonance::ResonanceData;

use crate::error::{IoError, format_shape};

/// Current schema version written to `/meta/version`.
pub const PROJECT_SCHEMA_VERSION: &str = crate::export::SCHEMA_VERSION;

fn current_layout(version: &str) -> bool {
    matches!(version, "2.1" | PROJECT_SCHEMA_VERSION)
}

/// Dataset format for the detected dead-pixel mask.
const DETECTED_DEAD_PIXELS_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SuppliedUnit {
    #[serde(default)]
    pub sha256: Option<String>,
    pub path: std::path::PathBuf,
    pub events: bool,
    pub unit: String,
}

/// Serialization-friendly snapshot of the full session state.
///
/// All GUI-specific enums are stored as plain strings so this struct
/// has no dependency on the GUI crate. The GUI handles
/// `AppState <-> ProjectSnapshot` conversion.
#[derive(Debug)]
pub struct ProjectSnapshot {
    pub reports: ProjectReports,
    pub unweighted: bool,
    pub transmission: FitSettings,
    pub counts: FitSettings,
    pub calibration: Option<SavedCalibration>,
    pub measured_edges_us: Option<Vec<f64>>,
    pub temperature_model: String,
    pub load_notice: Option<String>,

    pub schema_version: String,
    pub created_utc: String,
    pub software_version: String,
    /// Spatial or single-spectrum analysis.
    pub fitting_type: String,
    /// Events, pre-normalized data or transmission.
    pub data_type: String,

    pub flight_path_m: f64,
    pub delay_us: f64,
    pub proton_charge_sample: f64,
    pub proton_charge_ob: f64,
    pub exposure_entered: Option<bool>,

    pub isotope_z: Vec<u32>,
    pub isotope_a: Vec<u32>,
    pub isotope_symbol: Vec<String>,
    pub isotope_density: Vec<f64>,
    pub isotope_enabled: Vec<bool>,

    /// Z for each group.
    pub isotope_group_z: Vec<u32>,
    /// Display name of each isotope group.
    pub isotope_group_names: Vec<String>,
    /// Group members with mass number, isotope symbol and atom fraction.
    pub isotope_group_members_json: Vec<String>,
    /// Initial density per group.
    pub isotope_group_density: Vec<f64>,
    /// Enabled flag per group.
    pub isotope_group_enabled: Vec<bool>,

    /// TIFF pair, transmission TIFF, histogram or event input, with an empty value for unspecified input.
    pub input_mode: String,
    pub offset_subtracted: Option<bool>,
    pub supplied_units: [Option<SuppliedUnit>; 2],
    pub event_window_entered: bool,
    pub event_n_bins: u32,
    pub event_tof_min_us: f64,
    pub event_tof_max_us: f64,
    pub event_height: u32,
    pub event_width: u32,

    pub fit_input: String,
    pub max_iter: u32,
    /// Free-gas effective temperature in kelvin.
    pub temperature_k: Option<f64>,
    /// Fit the free-gas effective temperature.
    pub fit_temperature: bool,
    /// Free-gas effective temperature bounds in kelvin.
    pub temperature_bounds: settings::TemperatureBounds,
    pub unconfirmed: settings::UnconfirmedInputs,
    /// Vary detector time zero and flight path.
    pub fit_energy_scale: Option<bool>,
    /// Fit energy interval in eV, with no restriction when absent.
    pub fit_energy_range: Option<(f64, f64)>,

    pub resolution_enabled: bool,
    /// Gaussian or tabulated instrument resolution.
    pub resolution_kind: String,
    pub delta_t_us: Option<f64>,
    pub delta_l_m: Option<f64>,
    pub tabulated_path: Option<String>,

    /// Each ROI: [y_start, y_end, x_start, x_end].
    pub rois: Vec<[u64; 4]>,

    pub endf_library: String,

    /// Linked or embedded acquisition data.
    pub data_mode: String,
    pub sample_path: Option<String>,
    pub open_beam_path: Option<String>,
    pub spectrum_path: Option<String>,
    pub hdf5_path: Option<String>,
    /// Path to the HDF5 open beam file (HDF5 modes only).
    pub hdf5_ob_path: Option<String>,
    /// Detector time in microseconds or neutron energy in eV.
    pub spectrum_unit: String,
    /// Bin edges or bin centers.
    pub spectrum_kind: String,
    pub rebin_factor: u32,
    pub rebin_applied: bool,

    pub sample_data: Option<Array3<f64>>,
    pub open_beam_data: Option<Array3<f64>>,
    pub spectrum_values: Option<Vec<f64>>,

    pub normalized: Option<Array3<f64>>,
    /// Absolute per-bin uncertainty with the same shape as normalized transmission.
    pub normalized_uncertainty: Option<Array3<f64>>,
    pub energies: Option<Vec<f64>>,
    /// Open-beam pixels marked unusable in the source.
    pub beam_dead_pixels: Option<Array2<bool>>,
    /// Automatic pixel detection for the next normalization.
    pub detect_pixels: Option<bool>,
    /// Sample pixels marked unusable in the source.
    pub dead_pixels: Option<Array2<bool>>,
    /// Detected unusable pixels, combined with the declared mask upon restore.
    pub detected_dead_pixels: Option<Array2<bool>>,

    pub density_maps: Option<Vec<Array2<f64>>>,
    pub uncertainty_maps: Option<Vec<Array2<f64>>>,
    pub saved_metric: settings::SavedMetric,
    pub saved_map_metric: settings::SavedMetric,
    pub chi_squared_map: Option<Array2<f64>>,
    pub converged_map: Option<Array2<bool>>,
    /// Free-gas effective temperature in kelvin.
    pub temperature_map: Option<Array2<f64>>,
    /// Standard error of the free-gas effective temperature in kelvin.
    pub temperature_uncertainty_map: Option<Array2<f64>>,
    pub n_converged: Option<usize>,
    pub n_total: Option<usize>,
    pub n_failed: Option<usize>,
    pub result_isotope_labels: Option<Vec<String>>,
    /// Per-pixel normalization factor (background fitting).
    pub anorm_map: Option<Array2<f64>>,
    /// Per-pixel additive background coefficient maps A, B and C.
    pub background_maps: Option<[Array2<f64>; 3]>,
    /// Global multiplicative baseline coefficients in ascending polynomial order.
    pub baseline_global: Option<[f64; 3]>,
    /// Reference energy in eV of the log-energy baseline.
    pub baseline_e_ref_ev: Option<f64>,
    /// Per-pixel multiplicative baseline coefficients in ascending polynomial order.
    pub baseline_maps: Option<[Array2<f64>; 3]>,

    pub single_fit_densities: Option<Vec<f64>>,
    pub single_fit_uncertainties: Option<Vec<f64>>,
    pub single_fit_chi_squared: Option<f64>,
    /// Free-gas effective temperature in kelvin.
    pub single_fit_temperature: Option<f64>,
    /// Standard error of the free-gas effective temperature in kelvin.
    pub single_fit_temperature_unc: Option<f64>,
    pub single_fit_converged: Option<bool>,
    pub single_fit_iterations: Option<usize>,
    pub single_fit_pixel: Option<(usize, usize)>,
    pub single_fit_labels: Option<Vec<String>>,
    /// Fitted normalization factor from single-pixel fit (1.0 default).
    pub single_fit_anorm: Option<f64>,
    /// Fitted background [BackA, BackB, BackC] from single-pixel fit.
    pub single_fit_background: Option<[f64; 3]>,
    /// Single-spectrum multiplicative baseline coefficients in ascending polynomial order.
    pub single_fit_baseline: Option<[f64; 3]>,
    /// Single-spectrum baseline reference energy in eV.
    pub single_fit_baseline_e_ref_ev: Option<f64>,

    /// Transmission uncertainties estimated from pre-normalized input.
    pub uncertainty_is_estimated: Option<bool>,
    /// Enable a bounded multiplicative baseline.
    pub baseline_enabled: Option<bool>,
    /// User-supplied sample to open-beam exposure ratio.
    pub counts_charge_ratio_override: Option<f64>,

    /// (symbol, resonance_data) pairs for offline loading.
    pub endf_cache: Vec<(String, ResonanceData)>,
    /// Cache notices from loading this snapshot.
    pub endf_cache_notices: Vec<String>,

    pub sources: sources::Sources,
    /// (timestamp, kind, message) triples.
    pub provenance: Vec<(String, String, String)>,
}

#[derive(serde::Deserialize, serde::Serialize)]
pub struct ProjectMember {
    #[serde(default)]
    pub subset: Option<nereids_core::types::SubsetInfo>,
    pub z: Option<u32>,
    pub a: u32,
    pub symbol: String,
    pub ratio: f64,
}

impl ProjectSnapshot {
    pub fn isotope_compositions(&self) -> Result<Vec<Vec<ProjectMember>>, IoError> {
        let n = self.isotope_z.len();
        let m = self.isotope_group_z.len();
        if [
            self.isotope_a.len(),
            self.isotope_symbol.len(),
            self.isotope_density.len(),
            self.isotope_enabled.len(),
        ]
        .iter()
        .any(|&len| len != n)
            || [
                self.isotope_group_names.len(),
                self.isotope_group_members_json.len(),
                self.isotope_group_density.len(),
                self.isotope_group_enabled.len(),
            ]
            .iter()
            .any(|&len| len != m)
        {
            return Err(hdf5_err("isotopes", "inconsistent column lengths"));
        }
        self.isotope_group_members_json
            .iter()
            .zip(&self.isotope_group_z)
            .map(|(json, z)| {
                let members: Vec<ProjectMember> =
                    serde_json::from_str(json).map_err(|e| hdf5_err("isotope group", e))?;
                if members.iter().any(|m| {
                    nereids_core::types::Isotope::new(m.z.unwrap_or(*z), m.a).is_err()
                        || m.symbol.is_empty()
                        || !m.ratio.is_finite()
                        || m.ratio < 0.
                }) {
                    return Err(hdf5_err("isotope group", "invalid group member"));
                }
                if members.iter().skip(1).any(|m| m.subset.is_some()) {
                    return Err(hdf5_err(
                        "isotope group",
                        "only the first member may carry subset information",
                    ));
                }
                if let Some(info) = members.first().and_then(|m| m.subset.as_ref()) {
                    let weights: Vec<_> = members
                        .iter()
                        .map(|m| (m.z.unwrap_or(*z), m.a, m.ratio))
                        .collect();
                    info.validate_members(&weights)
                        .map_err(|e| hdf5_err("isotope group subset", e))?;
                }
                Ok(members)
            })
            .collect()
    }
}

impl Default for ProjectSnapshot {
    fn default() -> Self {
        Self {
            transmission: FitSettings::empty(FitPath::Transmission),
            counts: FitSettings::empty(FitPath::Counts),
            reports: Default::default(),
            unweighted: false,
            calibration: None,
            measured_edges_us: None,
            temperature_model: nereids_core::records::TEMPERATURE_MODEL.into(),
            load_notice: None,
            schema_version: String::new(),
            created_utc: String::new(),
            software_version: String::new(),
            fitting_type: String::new(),
            data_type: String::new(),
            flight_path_m: 0.0,
            delay_us: 0.0,
            proton_charge_sample: 0.0,
            proton_charge_ob: 0.0,
            exposure_entered: None,
            isotope_z: vec![],
            isotope_a: vec![],
            isotope_symbol: vec![],
            isotope_density: vec![],
            isotope_enabled: vec![],
            isotope_group_z: vec![],
            isotope_group_names: vec![],
            isotope_group_members_json: vec![],
            isotope_group_density: vec![],
            isotope_group_enabled: vec![],
            input_mode: String::new(),
            offset_subtracted: None,
            supplied_units: Default::default(),
            event_window_entered: false,
            event_n_bins: 0,
            event_tof_min_us: 0.0,
            event_tof_max_us: 0.0,
            event_height: 0,
            event_width: 0,
            fit_input: "raw_counts".into(),
            max_iter: 0,
            temperature_k: None,
            fit_temperature: false,
            temperature_bounds: [None; 2],
            unconfirmed: Default::default(),
            fit_energy_scale: None,
            fit_energy_range: None,
            resolution_enabled: false,
            resolution_kind: String::new(),
            delta_t_us: None,
            delta_l_m: None,
            tabulated_path: None,
            rois: vec![],
            endf_library: String::new(),
            data_mode: String::new(),
            sample_path: None,
            open_beam_path: None,
            spectrum_path: None,
            hdf5_path: None,
            hdf5_ob_path: None,
            spectrum_unit: String::new(),
            spectrum_kind: String::new(),
            rebin_factor: 0,
            rebin_applied: false,
            sample_data: None,
            open_beam_data: None,
            spectrum_values: None,
            normalized: None,
            normalized_uncertainty: None,
            energies: None,
            dead_pixels: None,
            beam_dead_pixels: None,
            detect_pixels: None,
            detected_dead_pixels: None,
            density_maps: None,
            uncertainty_maps: None,
            saved_metric: Default::default(),
            saved_map_metric: Default::default(),
            chi_squared_map: None,
            converged_map: None,
            temperature_map: None,
            temperature_uncertainty_map: None,
            n_converged: None,
            n_total: None,
            n_failed: None,
            result_isotope_labels: None,
            anorm_map: None,
            background_maps: None,
            baseline_global: None,
            baseline_e_ref_ev: None,
            baseline_maps: None,
            single_fit_densities: None,
            single_fit_uncertainties: None,
            single_fit_chi_squared: None,
            single_fit_temperature: None,
            single_fit_temperature_unc: None,
            single_fit_converged: None,
            single_fit_iterations: None,
            single_fit_pixel: None,
            single_fit_labels: None,
            single_fit_anorm: None,
            single_fit_background: None,
            single_fit_baseline: None,
            single_fit_baseline_e_ref_ev: None,
            uncertainty_is_estimated: None,

            baseline_enabled: None,
            counts_charge_ratio_override: None,
            endf_cache: vec![],
            endf_cache_notices: vec![],
            sources: Default::default(),
            provenance: vec![],
        }
    }
}

/// Borrowed references to raw data for embedded saves.
///
/// Avoids cloning multi-GB arrays into [`ProjectSnapshot`].
/// Pass `None` for linked-mode saves.
pub struct EmbeddedData<'a> {
    pub sample: Option<&'a Array3<f64>>,
    pub open_beam: Option<&'a Array3<f64>>,
    pub spectrum: Option<&'a [f64]>,
}

/// Estimated compression ratio for gzip-4 on float64 neutron data.
pub const EMBED_COMPRESSION_RATIO: f64 = 3.0;

/// Estimate (uncompressed, compressed) byte sizes for embedding raw data.
pub fn estimate_embedded_size(
    sample: Option<&Array3<f64>>,
    open_beam: Option<&Array3<f64>>,
    spectrum: Option<&[f64]>,
) -> (u64, u64) {
    let mut raw: u64 = 0;
    if let Some(s) = sample {
        raw += (s.len() as u64) * 8;
    }
    if let Some(ob) = open_beam {
        raw += (ob.len() as u64) * 8;
    }
    if let Some(sp) = spectrum {
        raw += (sp.len() as u64) * 8;
    }
    let compressed = (raw as f64 / EMBED_COMPRESSION_RATIO) as u64;
    (raw, compressed)
}

/// Write a project snapshot to an HDF5 file at `path`.
///
/// An existing file at `path` is replaced.
pub fn save_project(path: &Path, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let embedded = (snap.data_mode == "embedded").then(|| EmbeddedData {
        sample: snap.sample_data.as_ref(),
        open_beam: snap.open_beam_data.as_ref(),
        spectrum: snap.spectrum_values.as_deref(),
    });
    save_project_with_data(path, snap, embedded.as_ref())
}

/// Write a project snapshot with optional embedded raw data.
///
/// When `embedded` is `Some`, raw data arrays are written to `/data/embedded/`
/// and the mode attribute is set to `"embedded"`. File paths in `/data/links/`
/// are always written for provenance.
/// An existing file at `path` is replaced.
pub fn save_project_with_data(
    path: &Path,
    snap: &ProjectSnapshot,
    embedded: Option<&EmbeddedData<'_>>,
) -> Result<(), IoError> {
    snap.isotope_compositions()?;
    reports::validate(&snap.reports)?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    let permissions = {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::metadata(path) {
            Ok(meta) => Some(meta.permissions()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                builder.permissions(std::fs::Permissions::from_mode(0o666));
                None
            }
            Err(e) => return Err(hdf5_err("project permissions", e)),
        }
    };
    let tmp = builder
        .tempfile_in(dir)
        .map_err(|e| hdf5_err("create project", e))?;
    let file = hdf5::File::create(tmp.path()).map_err(|e| hdf5_err("create project", e))?;

    write_meta(&file, snap)?;
    write_config(&file, snap)?;
    write_data_links(&file, snap, embedded)?;
    settings::write_analysis(&file, snap)?;
    write_intermediate(&file, snap)?;
    write_results(&file, snap)?;
    reports::save(&file, &snap.reports)?;
    write_endf_cache(&file, snap)?;
    write_provenance(&file, snap)?;
    file.close().map_err(|e| hdf5_err("close project", e))?;
    #[cfg(unix)]
    if let Some(permissions) = permissions {
        tmp.as_file()
            .set_permissions(permissions)
            .map_err(|e| hdf5_err("project permissions", e))?;
    }
    check_replacement(path, tmp.path())?;
    tmp.persist(path).map_err(|e| hdf5_err("save project", e))?;

    Ok(())
}

fn hdf5_err(context: &str, e: impl std::fmt::Display) -> IoError {
    IoError::Hdf5Error(format!("{context}: {e}"))
}

fn write_str_attr(loc: &hdf5::Group, name: &str, value: &str) -> Result<(), IoError> {
    let val: VarLenUnicode = value.parse().map_err(|e| hdf5_err(name, e))?;
    loc.new_attr::<VarLenUnicode>()
        .shape(())
        .create(name)
        .and_then(|a| a.write_scalar(&val))
        .map_err(|e| hdf5_err(name, e))
}

fn write_f64_attr(loc: &hdf5::Group, name: &str, value: f64) -> Result<(), IoError> {
    loc.new_attr::<f64>()
        .shape(())
        .create(name)
        .and_then(|a| a.write_scalar(&value))
        .map_err(|e| hdf5_err(name, e))
}

fn write_u32_attr(loc: &hdf5::Group, name: &str, value: u32) -> Result<(), IoError> {
    loc.new_attr::<u32>()
        .shape(())
        .create(name)
        .and_then(|a| a.write_scalar(&value))
        .map_err(|e| hdf5_err(name, e))
}

fn write_bool_attr(loc: &hdf5::Group, name: &str, value: bool) -> Result<(), IoError> {
    let v: u8 = u8::from(value);
    loc.new_attr::<u8>()
        .shape(())
        .create(name)
        .and_then(|a| a.write_scalar(&v))
        .map_err(|e| hdf5_err(name, e))
}

fn write_u64_attr(loc: &hdf5::Group, name: &str, value: u64) -> Result<(), IoError> {
    loc.new_attr::<u64>()
        .shape(())
        .create(name)
        .and_then(|a| a.write_scalar(&value))
        .map_err(|e| hdf5_err(name, e))
}

fn write_u32_attr_ds(ds: &hdf5::Dataset, name: &str, value: u32) -> Result<(), IoError> {
    ds.new_attr::<u32>()
        .shape(())
        .create(name)
        .and_then(|a| a.write_scalar(&value))
        .map_err(|e| hdf5_err(name, e))
}

fn read_u32_attr_ds_opt(ds: &hdf5::Dataset, name: &str) -> Option<u32> {
    ds.attr(name).ok()?.read_scalar::<u32>().ok()
}

fn read_str_attr(loc: &hdf5::Group, name: &str) -> Result<String, IoError> {
    let val: VarLenUnicode = loc
        .attr(name)
        .and_then(|a| a.read_scalar())
        .map_err(|e| hdf5_err(name, e))?;
    Ok(val.as_str().to_string())
}

fn read_f64_attr(loc: &hdf5::Group, name: &str) -> Result<f64, IoError> {
    loc.attr(name)
        .and_then(|a| a.read_scalar())
        .map_err(|e| hdf5_err(name, e))
}

fn read_u32_attr(loc: &hdf5::Group, name: &str) -> Result<u32, IoError> {
    loc.attr(name)
        .and_then(|a| a.read_scalar())
        .map_err(|e| hdf5_err(name, e))
}

fn read_bool_attr(loc: &hdf5::Group, name: &str) -> Result<bool, IoError> {
    let v: u8 = loc
        .attr(name)
        .and_then(|a| a.read_scalar())
        .map_err(|e| hdf5_err(name, e))?;
    match v {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(hdf5_err(name, "invalid boolean")),
    }
}

fn read_u64_attr(loc: &hdf5::Group, name: &str) -> Result<u64, IoError> {
    loc.attr(name)
        .and_then(|a| a.read_scalar())
        .map_err(|e| hdf5_err(name, e))
}

fn optional_attr<T>(
    g: &hdf5::Group,
    name: &str,
    read: impl FnOnce(&hdf5::Group, &str) -> Result<T, IoError>,
) -> Result<Option<T>, IoError> {
    let names = g.attr_names().map_err(|e| hdf5_err(name, e))?;
    if names.iter().any(|s| s == name) {
        read(g, name).map(Some)
    } else {
        Ok(None)
    }
}

pub struct ProjectReview {
    pub settings: serde_json::Value,
    pub reports: ProjectReports,
    pub notice: Option<String>,
}

/// Read saved settings and reports without loading detector data or masks.
///
/// # Errors
/// Returns an error if the file or its settings cannot be read.
pub fn read_project_review(
    path: &Path,
    migration_settings: impl Fn(FitPath) -> FitSettings,
) -> Result<ProjectReview, IoError> {
    let file = hdf5::File::open(path).map_err(|e| hdf5_err("open", e))?;
    let mut snap = read_header(&file, migration_settings, false)?;
    let reports = if current_layout(&snap.schema_version) {
        reports::load(&file, &mut snap.load_notice)
    } else {
        ProjectReports::default()
    };
    let mut settings = serde_json::json!({
        "schema_version":snap.schema_version,
        "fit_input": snap.fit_input,
        "flight_path_m": snap.flight_path_m, "time_zero_us": snap.delay_us,
        "sample_charge": snap.proton_charge_sample, "open_beam_charge": snap.proton_charge_ob,
        "exposure_ratio": snap.counts_charge_ratio_override,
        "unweighted": snap.unweighted, "library": snap.endf_library,
        "calibration": snap.calibration,
    });
    if snap.schema_version == "1.0" {
        if snap.proton_charge_sample == 1. && snap.proton_charge_ob == 1. {
            settings["sample_charge"] = serde_json::Value::Null;
            settings["open_beam_charge"] = serde_json::Value::Null;
        }
        settings["solver"] = serde_json::json!({
            "temperature_k": snap.temperature_k, "fit_temperature": snap.fit_temperature,
            "isotopes": snap.isotope_symbol, "densities": snap.isotope_density,
            "max_iterations": snap.max_iter, "energy_range_ev": snap.fit_energy_range
        });
    } else {
        settings["transmission"] = serde_json::json!(snap.transmission);
        settings["counts"] = serde_json::json!(snap.counts);
    }
    Ok(ProjectReview {
        settings,
        reports,
        notice: snap.load_notice,
    })
}

/// Load a project snapshot from an HDF5 file at `path`.
pub fn read_project(
    path: &Path,
    migration_settings: impl Fn(FitPath) -> FitSettings,
) -> Result<ProjectSnapshot, IoError> {
    std::fs::File::open(path).map_err(|e| IoError::FileNotFound(path.display().to_string(), e))?;
    let file = hdf5::File::open(path).map_err(|e| IoError::Hdf5Error(format!("open: {e}")))?;

    let mut snap = read_header(&file, migration_settings, true)?;
    read_intermediate(&file, &mut snap)?;
    let declared =
        crate::reduce::combine_masks(snap.dead_pixels.as_ref(), snap.beam_dead_pixels.as_ref())?;
    for data in snap.sample_data.iter().chain(&snap.normalized) {
        crate::reduce::check_declared_mask(declared.as_ref(), data)?;
    }
    if snap.sample_data.is_none()
        && snap.normalized.is_none()
        && let (Some(a), Some(b)) = (&declared, &snap.detected_dead_pixels)
        && a.dim() != b.dim()
    {
        crate::reduce::combine_masks(Some(a), Some(b))?;
    }
    read_results(&file, &mut snap)?;
    if current_layout(&snap.schema_version) {
        snap.reports = reports::load(&file, &mut snap.load_notice);
    }
    if file
        .attr_names()
        .map_err(|e| hdf5_err("temperature_model", e))?
        .iter()
        .any(|n| n == "temperature_model")
    {
        snap.temperature_model = read_str_attr(&file, "temperature_model")?;
    }
    let reports = &snap.reports;
    let current = nereids_core::records::TEMPERATURE_MODEL;
    for (source, stored) in [
        ("Project", Some(&snap.temperature_model)),
        (
            "Fit",
            reports
                .fit
                .as_ref()
                .map(|r| &r.provenance.temperature_model),
        ),
        (
            "Map",
            reports
                .map
                .as_ref()
                .map(|r| &r.provenance.temperature_model),
        ),
        (
            "Calibration",
            reports
                .calibration
                .as_ref()
                .and_then(|r| r.provenance.as_ref())
                .map(|p| &p.temperature_model),
        ),
    ] {
        if let Some(model) = stored.filter(|m| m.as_str() != current) {
            let notice = snap.load_notice.get_or_insert_with(String::new);
            if !notice.is_empty() {
                notice.push(' ');
            }
            notice.push_str(&format!(
                "{source} temperature model is {model:?}. New calculations use {current:?}."
            ));
        }
    }
    read_endf_cache_into(false, &file, &mut snap)?;
    read_provenance_into(&file, &mut snap)?;

    Ok(snap)
}

fn read_header(
    file: &hdf5::File,
    migration_settings: impl Fn(FitPath) -> FitSettings,
    with_data: bool,
) -> Result<ProjectSnapshot, IoError> {
    let mut snap = read_meta(file)?;
    if !current_layout(&snap.schema_version) {
        snap.transmission = migration_settings(FitPath::Transmission);
        snap.counts = migration_settings(FitPath::Counts);
    }
    read_config(file, &mut snap)?;
    snap.isotope_compositions()?;
    if with_data {
        read_data_links(file, &mut snap)?;
    }
    if snap.schema_version == "1.0" {
        settings::migrate(file, &mut snap)?;
    } else {
        settings::read_analysis(file, &mut snap)?;
        if file.link_exists("config/view") {
            controls::read_controls(
                &file.group("config").map_err(|e| hdf5_err("config", e))?,
                &mut snap,
            )?;
        }
    }
    settings::restore_temperature(file, &mut snap)?;
    Ok(snap)
}

#[cfg(test)]
mod cache_tests;

#[cfg(test)]
mod tests;
