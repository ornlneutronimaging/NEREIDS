use serde::{Serialize, de::DeserializeOwned};

use super::{IoError, ProjectSnapshot, hdf5_err, read_str_attr};

pub use crate::settings::*;

/// Free temperature bounds without a start, in transmission and counts order.
pub type TemperatureBounds = [Option<(Option<f64>, Option<f64>)>; 2];

#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Deserialize, Serialize)]
pub struct UnconfirmedInputs {
    /// Presets in kelvin for transmission and counts, respectively.
    pub temperatures: [Option<f64>; 2],
    pub unit_charges: bool,
    pub missing_reference: bool,
}

pub fn temperature_notice(value: Option<f64>, panel: &str) -> Option<String> {
    let t = value.filter(|t| [293.6, 296.].contains(t))?;
    Some(format!(
        "{panel} held {t} K, a preset in earlier builds. Enter the free-gas effective temperature to confirm or change it."
    ))
}

fn store<T: Serialize>(file: &hdf5::File, path: &str, value: &T) -> Result<(), IoError> {
    super::fields::write(file, path, value)
}

fn read<T: DeserializeOwned>(file: &hdf5::File, path: &str) -> Result<T, IoError> {
    let group = file.group(path).map_err(|e| hdf5_err(path, e))?;
    if group
        .attr_names()
        .map_err(|e| hdf5_err(path, e))?
        .iter()
        .any(|a| a == "kind")
    {
        return super::fields::read(file, path);
    }
    serde_json::from_str(&read_str_attr(&group, "settings")?).map_err(|e| hdf5_err(path, e))
}

pub(super) fn write_analysis(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    validate(snap)?;
    super::write_str_attr(file, "temperature_model", &snap.temperature_model)?;
    store(file, "config/fit", &[&snap.transmission, &snap.counts])?;
    store(
        file,
        "config/temperature_entered",
        &[&snap.transmission, &snap.counts].map(|p| p.spectrum.temperature.is_some()),
    )?;
    let mut unconfirmed = snap.unconfirmed;
    let mut bounds = snap.temperature_bounds;
    for (i, (b, p)) in bounds
        .iter_mut()
        .zip([&snap.transmission, &snap.counts])
        .enumerate()
    {
        if p.spectrum.temperature.is_some() {
            *b = None;
            unconfirmed.temperatures[i] = None;
        }
    }
    if unconfirmed != UnconfirmedInputs::default() {
        store(file, "config/unconfirmed_inputs", &unconfirmed)?;
    }
    if bounds.iter().any(Option::is_some) {
        store(file, "config/temperature_bounds", &bounds)?;
    }
    if let Some(cal) = &snap.calibration {
        store(file, "calibration", cal)?;
    }
    if let Some(edges) = &snap.measured_edges_us {
        validate_edges(edges)?;
        file.new_dataset_builder()
            .with_data(edges)
            .create("data/bin_edges_us")
            .map_err(|e| hdf5_err("data/bin_edges_us", e))?;
    }
    Ok(())
}

pub(super) fn confirmations(file: &hdf5::File) -> Result<UnconfirmedInputs, IoError> {
    read(file, "config/unconfirmed_inputs")
}

pub(super) fn restore_temperature(
    file: &hdf5::File,
    snap: &mut ProjectSnapshot,
) -> Result<(), IoError> {
    let path = "config/temperature_entered";
    let entered: [bool; 2] = if file.link_exists(path) {
        read(file, path)?
    } else {
        [false; 2]
    };
    let active = usize::from(snap.fit_input == "raw_counts");
    let mut notices = Vec::new();
    if file.link_exists("config/unconfirmed_inputs") {
        match confirmations(file) {
            Ok(record) => snap.unconfirmed = record,
            Err(_) => notices.push("Cannot read config/unconfirmed_inputs. Confirm missing temperatures, exposure and reference values before use.".into()),
        }
    }
    if file.link_exists("config/temperature_bounds") {
        snap.temperature_bounds = read(file, "config/temperature_bounds")?;
    }
    for (i, panel) in [&mut snap.transmission, &mut snap.counts]
        .into_iter()
        .enumerate()
    {
        if entered[i] {
            snap.unconfirmed.temperatures[i] = None;
            continue;
        }
        let temp = &mut panel.spectrum.temperature;
        let value = temp
            .map(FitParameter::start)
            .or(snap.unconfirmed.temperatures[i]);
        if let Some(message) = temperature_notice(value, ["Transmission", "Counts"][i]) {
            snap.unconfirmed.temperatures[i] = value;
            if let Some(FitParameter::Free { lower, upper, .. }) = temp.take() {
                snap.temperature_bounds[i] = Some((lower, upper));
            }
            notices.push(message);
        } else {
            snap.unconfirmed.temperatures[i] = None;
        }
    }
    if !entered[active]
        && let Some(message) = temperature_notice(snap.temperature_k, "Transmission and Counts")
    {
        let value = snap.temperature_k.take();
        if snap.schema_version == "1.0" {
            snap.unconfirmed.temperatures =
                entered.map(|confirmed| if confirmed { None } else { value });
            notices.push(message);
        } else if notices.is_empty() {
            snap.unconfirmed.temperatures[active] = value;
            notices.push(message);
        }
    }
    snap.fit_temperature |= snap.temperature_bounds[active].is_some();
    if !notices.is_empty() {
        let notice = snap.load_notice.get_or_insert_with(String::new);
        if !notice.is_empty() {
            notice.push(' ');
        }
        notice.push_str(&notices.join(" "));
    }
    Ok(())
}

fn validate_edges(edges: &[f64]) -> Result<(), IoError> {
    if edges.len() < 2
        || edges.iter().any(|e| !e.is_finite())
        || edges.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(hdf5_err(
            "data/bin_edges_us",
            "expected finite increasing bin edges",
        ));
    }
    Ok(())
}

pub(super) fn read_analysis(file: &hdf5::File, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    if snap.schema_version == "2.0" {
        let t: TransmissionSettings = read(file, "config/transmission")?;
        let c: CountsSettings = read(file, "config/counts")?;
        let panel = &mut snap.transmission;
        panel.spectrum = t.spectrum;
        panel.instrument = t.instrument;
        panel.time_zero_us = t.time_zero_us;
        panel.flight_path_m = t.flight_path_m;
        panel.background = t.background;
        let panel = &mut snap.counts;
        panel.spectrum = c.spectrum;
        panel.background_shapes = c.background;
        panel.background_scales = c.background_scales;
        panel.nodes_per_bin = c.nodes_per_bin;
        panel.max_iterations = c.max_iterations;
    } else {
        let [t, c]: [FitSettings; 2] = read(file, "config/fit")?;
        if t.path != FitPath::Transmission || c.path != FitPath::Counts {
            return Err(hdf5_err(
                "config/fit",
                "expected transmission and counts settings",
            ));
        }
        snap.transmission = t;
        snap.counts = c;
        let active = if snap.fit_input == "raw_counts" {
            &snap.counts.spectrum
        } else {
            &snap.transmission.spectrum
        };
        snap.max_iter = u32::try_from(snap.counts.max_iterations)
            .map_err(|e| hdf5_err("iteration limit", e))?;
        snap.temperature_k = active.temperature.map(FitParameter::start);
        snap.fit_temperature = matches!(active.temperature, Some(FitParameter::Free { .. }));
        snap.fit_energy_range = active.energy_range_ev;
        snap.baseline_enabled = Some(
            active.normalization[1..]
                .iter()
                .any(|p| matches!(p, FitParameter::Free { .. })),
        );
    }
    if file.link_exists("calibration") {
        let cal: SavedCalibration = if snap.schema_version == "2.0" {
            let c: LegacyCalibration = read(file, "calibration")?;
            SavedCalibration {
                reference_support: None,
                time_zero_us: c.time_zero_us,
                flight_path_m: c.flight_path_m,
                resolution_path_m: c.resolution_path_m,
                resolution: c.resolution,
                roles: c.roles,
                values: c.values,
                bounds: c.bounds,
                covariance: c.covariance,
            }
        } else {
            read(file, "calibration")?
        };
        snap.calibration = Some(cal);
    }
    if file.link_exists("data/bin_edges_us") {
        let ds = file
            .dataset("data/bin_edges_us")
            .map_err(|e| hdf5_err("data/bin_edges_us", e))?;
        let edges = ds
            .read_1d::<f64>()
            .map_err(|e| hdf5_err("data/bin_edges_us", e))?
            .to_vec();
        validate_edges(&edges)?;
        snap.measured_edges_us = Some(edges);
    }
    validate(snap)
}

pub(super) fn migrate(file: &hdf5::File, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    let group = file
        .group("config/solver")
        .map_err(|e| hdf5_err("config/solver", e))?;
    let attrs = group
        .attr_names()
        .map_err(|e| hdf5_err("config/solver", e))?;
    let dropped: Vec<_> = [
        ("method", "solver_method"),
        ("lm_background_enabled", "lm_background_enabled"),
        ("kl_background_enabled", "kl_background_enabled"),
        ("kl_c_ratio", "kl_c_ratio"),
        ("kl_polish_override", "kl_enable_polish_override"),
    ]
    .into_iter()
    .filter(|(key, name)| attrs.iter().any(|a| a == key || a == name))
    .map(|(_, name)| name)
    .collect();
    if !dropped.is_empty() {
        snap.load_notice = Some(format!("Ignored retired settings: {}", dropped.join(", ")));
    }

    validate(snap)
}

fn validate(snap: &ProjectSnapshot) -> Result<(), IoError> {
    for settings in [&snap.transmission, &snap.counts] {
        settings
            .validate()
            .map_err(|e| hdf5_err("fit settings", e))?;
    }
    if let Some(edges) = &snap.measured_edges_us {
        validate_edges(edges)?;
        let n = edges.len() - 1;
        if snap
            .sample_data
            .iter()
            .chain(&snap.open_beam_data)
            .any(|v| v.dim().0 != n)
            || [&snap.counts.spectrum, &snap.transmission.spectrum]
                .iter()
                .any(|s| !s.excluded.is_empty() && s.excluded.len() != n)
            || snap
                .counts
                .background_shapes
                .iter()
                .flatten()
                .any(|b| b.len() != n)
        {
            return Err(hdf5_err(
                "bin_edges_us",
                "inconsistent count or exclusion axes",
            ));
        }
    }
    if let Some(c) = &snap.calibration {
        let n = c.roles.len();
        let roles = [
            "TimeZero",
            "FlightPath",
            "TimingWidth",
            "PathWidth",
            "DecayTime",
            "WidthScale",
            "WidthExponent",
            "AlphaSqrt",
            "AlphaConstant",
            "Beta",
            "StorageFraction",
            "BurstSigma",
            "ChannelFwhm",
        ];
        if !c.time_zero_us.is_finite()
            || !(c.flight_path_m.is_finite() && c.flight_path_m > 0.)
            || !(c.resolution_path_m.is_finite() && c.resolution_path_m > 0.)
            || c.roles
                .iter()
                .enumerate()
                .any(|(i, r)| !roles.contains(&r.as_str()) || c.roles[..i].contains(r))
            || c.bounds
                .iter()
                .flatten()
                .any(|s| !matches!(s.as_str(), "Lower" | "Upper" | "Undetermined"))
            || c.values.len() != n
            || c.bounds.len() != n
            || c.covariance.len() != n
            || c.values.iter().any(|x| !x.is_finite())
            || c.covariance
                .iter()
                .any(|row| row.len() != n || row.iter().flatten().any(|x| !x.is_finite()))
        {
            return Err(hdf5_err("calibration", "invalid geometry or covariance"));
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, serde::Deserialize, Serialize)]
pub(super) struct TransmissionSettings {
    instrument: Option<TransmissionInstrument>,
    spectrum: SpectrumSettings,
    background: [FitParameter; 5],
    time_zero_us: Option<FitParameter>,
    flight_path_m: Option<FitParameter>,
}

#[derive(Clone, Debug, PartialEq, serde::Deserialize, Serialize)]
pub(super) struct CountsSettings {
    beam_shape: Option<ArchivedBeam>,
    shared_beam_shape: Option<bool>,
    interior_knots: Option<usize>,
    spectrum: SpectrumSettings,
    background_scales: [FitParameter; 2],
    background: [Option<Vec<f64>>; 2],
    nodes_per_bin: usize,
    max_iterations: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SavedMetric {
    ChiSquare,
    Unweighted,
    /// Unit weights without residual scaling.
    Unscaled,
    Deviance,
    #[default]
    Unknown,
}

impl SavedMetric {
    pub fn from_solver(solver: &str, estimated: bool) -> Self {
        match solver {
            "lm" | "normalized_transmission" if estimated => Self::Unweighted,
            "lm" | "normalized_transmission" => Self::ChiSquare,
            "raw_counts" => Self::Deviance,
            _ => Self::Unknown,
        }
    }
}

#[derive(serde::Deserialize, Serialize)]
pub(super) struct LegacyCalibration {
    time_zero_us: f64,
    flight_path_m: f64,
    resolution_path_m: f64,
    resolution: SavedResolution,
    roles: Vec<String>,
    values: Vec<f64>,
    bounds: Vec<Option<String>>,
    covariance: Vec<Vec<Option<f64>>>,
}

#[derive(Clone, Debug, PartialEq, serde::Deserialize, Serialize)]
#[serde(untagged)]
enum ArchivedBeam {
    Values(Vec<f64>),
    Spline {
        knots_us: Vec<f64>,
        coefficients: Vec<f64>,
    },
}
