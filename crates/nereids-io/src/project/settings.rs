use serde::{Serialize, de::DeserializeOwned};

use super::{EmbeddedData, IoError, ProjectSnapshot, hdf5_err, read_str_attr};

pub use crate::settings::*;

/// Free temperature bounds without a start, in transmission and counts order.
pub type TemperatureBounds = [Option<(Option<f64>, Option<f64>)>; 2];

fn temperature_notice(value: Option<f64>, panel: &str) -> Option<String> {
    let t = value.filter(|t| [293.6, 296.].contains(t))?;
    Some(format!(
        "{panel} held {t} K, a preset in earlier builds. Enter the free-gas effective temperature to confirm or change it."
    ))
}

/// The names are HDF5 paths so other 2.1 readers can address each record directly.
#[derive(Serialize)]
struct Document<'a> {
    #[serde(rename = "config/acquisition")]
    acquisition: super::controls::Acquisition,
    #[serde(rename = "config/fit")]
    fit: [&'a FitSettings; 2],
    #[serde(rename = "config/temperature_entered")]
    entered: [bool; 2],
    #[serde(rename = "config/temperature_bounds")]
    bounds: Option<TemperatureBounds>,
    calibration: Option<&'a SavedCalibration>,
    #[serde(rename = "results/inputs")]
    inputs: Option<&'a super::ResultInputs>,
    #[serde(rename = "results/fit_report")]
    fit_report: Option<&'a crate::records::FitReport>,
    #[serde(rename = "results/map_rois")]
    map_rois: Option<&'a Vec<[u64; 4]>>,
    #[serde(rename = "results/map_report/provenance")]
    provenance: Option<&'a crate::records::Provenance>,
    #[serde(rename = "results/calibration_report")]
    calibration_report: Option<&'a crate::records::CalibrationReport>,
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

pub(super) fn write_document(
    file: &hdf5::File,
    snap: &ProjectSnapshot,
    embedded_axis: Option<&[f64]>,
) -> Result<(), IoError> {
    let r = &snap.reports;
    super::reports::validate(r)?;
    super::write_str_attr(file, "temperature_model", &snap.temperature_model)?;
    let fit = [&snap.transmission, &snap.counts];
    let entered = fit.map(|p| p.spectrum.temperature.is_some());
    let mut bounds = snap.temperature_bounds;
    for (b, present) in bounds.iter_mut().zip(entered) {
        if present {
            *b = None;
        }
    }
    if let Some(map) = &r.map {
        super::map::save(file, map)?;
    }
    super::fields::write_document(
        file,
        &Document {
            acquisition: super::controls::acquisition(snap),
            fit,
            entered,
            bounds: bounds.iter().any(Option::is_some).then_some(bounds),
            calibration: snap.calibration.as_ref(),
            inputs: r.inputs.as_ref(),
            fit_report: r.fit.as_deref(),
            map_rois: r.map_rois.as_ref(),
            provenance: r.map.as_ref().map(|m| m.provenance.as_ref()),
            calibration_report: r.calibration.as_ref(),
        },
    )?;
    if let Some(edges) = &snap.measured_edges_us {
        let path = "data/bin_edges_us";
        if embedded_axis.is_some_and(|axis| {
            bytemuck::cast_slice::<_, u8>(axis) == bytemuck::cast_slice::<_, u8>(edges)
        }) {
            file.link_hard("data/embedded/spectrum", path)
        } else {
            file.new_dataset_builder()
                .with_data(edges)
                .create(path)
                .map(drop)
        }
        .map_err(|e| hdf5_err(path, e))?;
    }
    Ok(())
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
    if file.link_exists("config/temperature_bounds") {
        snap.temperature_bounds = read(file, "config/temperature_bounds")?;
    }
    for (i, panel) in [&mut snap.transmission, &mut snap.counts]
        .into_iter()
        .enumerate()
    {
        if entered[i] {
            continue;
        }
        let temp = &mut panel.spectrum.temperature;
        if let Some(message) =
            temperature_notice(temp.map(FitParameter::start), ["Transmission", "Counts"][i])
        {
            if let Some(FitParameter::Free { lower, upper, .. }) = temp.take() {
                snap.temperature_bounds[i] = Some((lower, upper));
            }
            notices.push(message);
        }
    }
    if !entered[active]
        && let Some(message) = temperature_notice(snap.temperature_k, "Transmission and Counts")
    {
        snap.temperature_k = None;
        if notices.is_empty() {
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
    snap.max_iter =
        u32::try_from(snap.counts.max_iterations).map_err(|e| hdf5_err("iteration limit", e))?;
    snap.temperature_k = active.temperature.map(FitParameter::start);
    snap.fit_temperature = matches!(active.temperature, Some(FitParameter::Free { .. }));
    snap.fit_energy_range = active.energy_range_ev;
    snap.baseline_enabled = Some(
        active.normalization[1..]
            .iter()
            .any(|p| matches!(p, FitParameter::Free { .. })),
    );
    if file.link_exists("calibration") {
        snap.calibration = Some(read(file, "calibration")?);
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
    validate(snap, snap.embedded_data().as_ref())
}

pub(super) fn validate(
    snap: &ProjectSnapshot,
    embedded: Option<&EmbeddedData<'_>>,
) -> Result<(), IoError> {
    for settings in [&snap.transmission, &snap.counts] {
        settings
            .validate()
            .map_err(|e| hdf5_err("fit settings", e))?;
    }
    if let Some(edges) = &snap.measured_edges_us {
        validate_edges(edges)?;
        let n = edges.len() - 1;
        if embedded.is_some_and(|data| {
            [data.sample, data.open_beam]
                .into_iter()
                .flatten()
                .any(|v| v.dim().0 != n)
        }) || [&snap.counts.spectrum, &snap.transmission.spectrum]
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
