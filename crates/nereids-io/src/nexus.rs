//! NeXus imaging histograms, position-tagged events and pulse-indexed banks.
//!
//! Histogram and imaging-event times require ns, µs, ms or s in the file or from the caller. Banks require explicit time units. Returned time-of-flight axes are in microseconds.

mod bank;
pub use bank::{BankBinningParams, BankSpectrum, load_nexus_bank_spectrum};

use std::path::Path;

use hdf5::types::VarLenUnicode;
use ndarray::{Array3, s};

use crate::error::{IoError, format_shape};

fn axis_scale(recorded: Option<&str>, supplied: Option<&str>) -> Result<f64, IoError> {
    let fallback = supplied
        .map(|raw| {
            tof_scale_to_us(Some(raw)).map_err(|_| {
                IoError::InvalidParameter(format!(
                    "Supplied time unit '{raw}' is unsupported. Choose ns, µs, ms or s."
                ))
            })
        })
        .transpose()?;
    let Some(unit) = recorded.filter(|u| !u.trim().is_empty()) else {
        return fallback.ok_or(IoError::MissingTimeUnits);
    };
    let scale = tof_scale_to_us(Some(unit))?;
    if let Some((raw, value)) = supplied.zip(fallback)
        && value != scale
    {
        return Err(IoError::InvalidParameter(format!(
            "Supplied time unit '{raw}' conflicts with file unit '{unit}'. Check the file and choose matching units."
        )));
    }
    Ok(scale)
}

fn tof_scale_to_us(units: Option<&str>) -> Result<f64, IoError> {
    match units {
        None => Err(IoError::MissingTimeUnits),
        Some(raw) => {
            let normalised = raw.trim().to_ascii_lowercase();
            match normalised.as_str() {
                "ns" | "nanosecond" | "nanoseconds" => Ok(1e-3),
                "us" | "µs" | "\u{03bc}s" | "microsecond" | "microseconds" => Ok(1.0),
                "ms" | "millisecond" | "milliseconds" => Ok(1e3),
                "s" | "sec" | "second" | "seconds" => Ok(1e6),
                _ => Err(IoError::InvalidParameter(format!(
                    "Unsupported NeXus TOF units attribute '{raw}': expected one of \
                     'ns', 'us'/'µs', 'ms', 's' (case-insensitive); refusing to \
                     guess a scale factor"
                ))),
            }
        }
    }
}

pub(crate) fn read_string_attr(
    loc: &hdf5::Location,
    name: &str,
) -> Result<Option<String>, IoError> {
    let names = loc.attr_names().map_err(|e| {
        IoError::InvalidParameter(format!(
            "Failed to list attributes while looking for '{name}': {e}"
        ))
    })?;
    if !names.iter().any(|n| n == name) {
        return Ok(None);
    }
    let attr = loc.attr(name).map_err(|e| {
        IoError::InvalidParameter(format!(
            "Failed to open attribute '{name}' (listed but unreadable): {e}"
        ))
    })?;
    use hdf5::types::{FixedAscii, FixedUnicode, TypeDescriptor, VarLenAscii};
    let td = attr.dtype().and_then(|d| d.to_descriptor()).map_err(|e| {
        IoError::InvalidParameter(format!("Failed to inspect type of attribute '{name}': {e}"))
    })?;
    let read_err = |e: hdf5::Error| {
        IoError::InvalidParameter(format!(
            "Failed to read string attribute '{name}': {e} (stored as {td})"
        ))
    };
    let value = match td {
        TypeDescriptor::VarLenUnicode => attr
            .read_scalar::<VarLenUnicode>()
            .map_err(read_err)?
            .as_str()
            .to_string(),
        TypeDescriptor::VarLenAscii => attr
            .read_scalar::<VarLenAscii>()
            .map_err(read_err)?
            .as_str()
            .to_string(),
        TypeDescriptor::FixedAscii(n) | TypeDescriptor::FixedUnicode(n) if n <= 1024 => match td {
            TypeDescriptor::FixedAscii(_) => attr
                .read_scalar::<FixedAscii<1024>>()
                .map_err(read_err)?
                .as_str()
                .to_string(),
            _ => attr
                .read_scalar::<FixedUnicode<1024>>()
                .map_err(read_err)?
                .as_str()
                .to_string(),
        },
        TypeDescriptor::FixedAscii(n) | TypeDescriptor::FixedUnicode(n) => {
            return Err(IoError::InvalidParameter(format!(
                "String attribute '{name}' is {n} bytes, exceeding the supported \
                 fixed-string read buffer (1024)"
            )));
        }
        other => {
            return Err(IoError::InvalidParameter(format!(
                "Attribute '{name}' is not a string (stored as {other})"
            )));
        }
    };
    let value = value.trim_end_matches(['\0', ' ']).to_string();
    Ok(Some(value))
}

#[derive(Debug, Clone)]
pub struct NexusMetadata {
    /// Whether a histogram dataset is available.
    pub has_histogram: bool,
    /// Whether position-tagged events are available.
    pub has_events: bool,
    /// Count dimensions in angle, row, column and time order.
    pub histogram_shape: Option<[usize; 4]>,
    /// Number of position-tagged events, when available.
    pub n_events: Option<usize>,
    /// Flight path in meters, when recorded.
    pub flight_path_m: Option<f64>,
    /// Time offset in nanoseconds, when recorded.
    pub tof_offset_ns: Option<f64>,
    /// Time axis in microseconds.
    pub tof_edges_us: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
pub struct Hdf5TreeEntry {
    /// Absolute dataset or group path.
    pub path: String,
    /// Group or dataset.
    pub kind: Hdf5EntryKind,
    /// Dataset dimensions, when available.
    pub shape: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hdf5EntryKind {
    Group,
    Dataset,
}

#[derive(Debug, Clone)]
pub struct NexusHistogramData {
    /// Source time unit before conversion to microseconds.
    pub time_unit: &'static str,
    /// Recorded offset subtracted from the detector axis, in microseconds.
    pub applied_offset_us: Option<f64>,
    /// Counts in time, row and column order.
    pub counts: Array3<f64>,
    /// Time axis in microseconds.
    pub tof_edges_us: Vec<f64>,
    /// Flight path in meters, when recorded.
    pub flight_path_m: Option<f64>,
    /// Declared mask in row and column order.
    pub dead_pixels: Option<ndarray::Array2<bool>>,
    /// Number of input rotation angles.
    pub n_rotation_angles: usize,
    /// Event retention counts for binned event data.
    pub event_stats: Option<EventRetentionStats>,
}

#[derive(Debug, Clone)]
pub struct EventRetentionStats {
    /// Total input events.
    pub total: usize,
    /// Events included in the histogram.
    pub kept: usize,
    /// Events excluded for non-finite coordinates or time.
    pub dropped_non_finite: usize,
    /// Events outside the half-open time window.
    pub dropped_tof_range: usize,
    /// Events outside the detector.
    pub dropped_spatial: usize,
}

fn open_nexus(path: &Path) -> Result<hdf5::File, IoError> {
    hdf5::File::open(path).map_err(|err| match std::fs::metadata(path) {
        Err(source) => IoError::FileNotFound(path.display().to_string(), source),
        Ok(_) => IoError::Hdf5Error(err.to_string()),
    })
}

/// Read histogram and event metadata without loading detector counts.
pub fn probe_nexus(path: &Path) -> Result<NexusMetadata, IoError> {
    let file = open_nexus(path)?;

    let entry = file
        .group("entry")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry group: {e}")))?;

    let (has_histogram, histogram_shape, tof_edges_us) = probe_histogram_group(&entry);

    let (has_events, n_events) = probe_event_group(&entry);

    let flight_path_m = read_f64_attr(&entry, "flight_path_m");
    let tof_offset_ns = read_f64_attr(&entry, "tof_offset_ns");

    Ok(NexusMetadata {
        has_histogram,
        has_events,
        histogram_shape,
        n_events,
        flight_path_m,
        tof_offset_ns,
        tof_edges_us,
    })
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MultiAngleMode {
    #[default]
    Error,
    Sum,
    SelectAngle(usize),
}
/// Read histogram counts in (time, row, column) order and the time-of-flight axis in microseconds.
///
/// The angle mode selects one projection, sums all projections, or requires a single projection. An axis can contain bin edges or bin centers.
pub fn load_histogram(path: &Path, mode: MultiAngleMode) -> Result<NexusHistogramData, IoError> {
    load_histogram_with_unit(path, mode, None)
}

/// Read a histogram with a caller-supplied time unit for an unlabelled axis.
pub fn load_histogram_with_unit(
    path: &Path,
    mode: MultiAngleMode,
    tof_unit: Option<&str>,
) -> Result<NexusHistogramData, IoError> {
    let file = open_nexus(path)?;

    let entry = file
        .group("entry")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry group: {e}")))?;

    let hist_group = entry
        .group("histogram")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry/histogram group: {e}")))?;

    let counts_ds = hist_group.dataset("counts").map_err(|e| {
        IoError::InvalidParameter(format!("Missing /entry/histogram/counts dataset: {e}"))
    })?;

    let shape = counts_ds.shape();
    if shape.len() != 4 {
        return Err(IoError::ShapeMismatch(format!(
            "Expected 4D histogram counts, got {}D",
            shape.len()
        )));
    }

    let n_rot = shape[0];
    if n_rot == 0 {
        return Err(IoError::InvalidParameter(
            "NeXus histogram has zero rotation angles; /entry/histogram/counts axis 0 must \
             be >= 1"
                .into(),
        ));
    }
    for (axis, name) in [(1usize, "y"), (2, "x"), (3, "tof")] {
        if shape[axis] == 0 {
            return Err(IoError::InvalidParameter(format!(
                "NeXus histogram has a zero-sized {name} axis; \
                 /entry/histogram/counts axis {axis} must be >= 1 (shape {})",
                format_shape(&shape)
            )));
        }
    }
    match mode {
        MultiAngleMode::Error if n_rot > 1 => {
            return Err(IoError::InvalidParameter(format!(
                "NeXus histogram has {n_rot} rotation angles. Choose one angle or sum all angles."
            )));
        }
        MultiAngleMode::SelectAngle(idx) if idx >= n_rot => {
            return Err(IoError::InvalidParameter(format!(
                "Rotation angle index {idx} is out of range. Choose an index from 0 to {last}.",
                last = n_rot - 1
            )));
        }
        _ => {}
    }

    let read_angle = |index| -> Result<Array3<f64>, IoError> {
        let frame: Array3<f64> = counts_ds.read_slice(s![index, .., .., ..]).map_err(|e| {
            IoError::InvalidParameter(format!("Failed to read rotation angle {index}: {e}"))
        })?;
        crate::reduce::first_non_finite_or_negative(frame.iter().copied()).map_err(|(i, v)| {
            IoError::InvalidParameter(format!(
                "Invalid count {v} at rotation angle {index}, flat index {i}"
            ))
        })?;
        Ok(frame)
    };
    let mut counts = read_angle(match mode {
        MultiAngleMode::SelectAngle(index) => index,
        _ => 0,
    })?;
    if mode == MultiAngleMode::Sum {
        for index in 1..n_rot {
            counts += &read_angle(index)?;
        }
        if counts.iter().any(|v| !v.is_finite()) {
            return Err(IoError::InvalidParameter(
                "Rotation-angle count sum exceeds f64 range".into(),
            ));
        }
    }

    let counts_f64 = counts
        .permuted_axes([2, 0, 1])
        .as_standard_layout()
        .into_owned();
    let n_tof = counts_f64.shape()[0];

    let (mut tof_edges_us, time_unit) = read_tof_axis(&hist_group, tof_unit)?;
    let applied_offset_us = correct_time_axis(&entry, &mut tof_edges_us, 0.)?;

    if tof_edges_us.len() != n_tof + 1 && tof_edges_us.len() != n_tof {
        return Err(IoError::InvalidParameter(format!(
            "TOF axis length {} is incompatible with {} histogram bins (expected {} or {})",
            tof_edges_us.len(),
            n_tof,
            n_tof,
            n_tof + 1
        )));
    }

    let flight_path_m = read_f64_attr(&hist_group, "flight_path_m")
        .or_else(|| read_f64_attr(&entry, "flight_path_m"));

    let dead_pixels = read_dead_pixel_mask(&entry, (counts_f64.shape()[1], counts_f64.shape()[2]))?;

    Ok(NexusHistogramData {
        applied_offset_us,
        time_unit,
        counts: counts_f64,
        tof_edges_us,
        flight_path_m,
        dead_pixels,
        n_rotation_angles: n_rot,
        event_stats: None,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct EventBinningParams {
    /// Number of time-of-flight bins.
    pub n_bins: usize,
    /// Inclusive lower time bound in microseconds.
    pub tof_min_us: f64,
    /// Exclusive upper time bound in microseconds.
    pub tof_max_us: f64,
    /// Detector rows.
    pub height: usize,
    /// Detector columns.
    pub width: usize,
}

/// Histogram position-tagged events into time, row and column bins.
///
/// Times use microseconds. Coordinates are rounded to the nearest pixel. Events outside the detector or time window and non-finite coordinates are recorded in the drop counters.
pub fn load_nexus_events(
    path: &Path,
    params: &EventBinningParams,
) -> Result<NexusHistogramData, IoError> {
    load_nexus_events_with_unit(path, params, None)
}

/// Bin events with a caller-supplied time unit for unlabelled event times.
pub fn load_nexus_events_with_unit(
    path: &Path,
    params: &EventBinningParams,
    tof_unit: Option<&str>,
) -> Result<NexusHistogramData, IoError> {
    load_nexus_events_at_origin(path, params, tof_unit, 0.)
}

/// Bin events with a detector time origin in microseconds.
pub fn load_nexus_events_at_origin(
    path: &Path,
    params: &EventBinningParams,
    tof_unit: Option<&str>,
    origin_us: f64,
) -> Result<NexusHistogramData, IoError> {
    if params.n_bins == 0 {
        return Err(IoError::InvalidParameter("n_bins must be positive".into()));
    }
    if params.height == 0 || params.width == 0 {
        return Err(IoError::InvalidParameter(
            "height and width must be positive".into(),
        ));
    }
    if !params.tof_min_us.is_finite() || !params.tof_max_us.is_finite() {
        return Err(IoError::InvalidParameter(
            "TOF bounds must be finite".into(),
        ));
    }
    if params.tof_max_us <= params.tof_min_us {
        return Err(IoError::InvalidParameter(format!(
            "tof_max_us ({}) must be greater than tof_min_us ({})",
            params.tof_max_us, params.tof_min_us
        )));
    }

    let file = open_nexus(path)?;

    let entry = file
        .group("entry")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry group: {e}")))?;

    let neutrons = entry
        .group("neutrons")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry/neutrons group: {e}")))?;

    let tof_ds = neutrons.dataset("event_time_offset").map_err(|e| {
        IoError::InvalidParameter(format!("Missing event_time_offset dataset: {e}"))
    })?;
    let tof_units = read_string_attr(&tof_ds, "units")?;
    let tof_scale = axis_scale(tof_units.as_deref(), tof_unit)?;
    let tof_raw = tof_ds
        .read_1d::<f64>()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to read event_time_offset: {e}")))?;

    let x_coords: Vec<f64> = neutrons
        .dataset("x")
        .map_err(|e| IoError::InvalidParameter(format!("Missing x dataset: {e}")))?
        .read_1d()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to read x: {e}")))?
        .to_vec();

    let y_coords: Vec<f64> = neutrons
        .dataset("y")
        .map_err(|e| IoError::InvalidParameter(format!("Missing y dataset: {e}")))?
        .read_1d()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to read y: {e}")))?
        .to_vec();

    if tof_raw.len() != x_coords.len() || tof_raw.len() != y_coords.len() {
        return Err(IoError::ShapeMismatch(format!(
            "Event arrays have mismatched lengths: tof={}, x={}, y={}",
            tof_raw.len(),
            x_coords.len(),
            y_coords.len()
        )));
    }

    let mut tof_edges_us =
        crate::tof::linspace_tof_edges(params.tof_min_us, params.tof_max_us, params.n_bins)?;

    let dt_us = (params.tof_max_us - params.tof_min_us) / params.n_bins as f64;
    let mut counts = Array3::<f64>::zeros((params.n_bins, params.height, params.width));
    let total = tof_raw.len();
    let mut kept = 0usize;
    let mut dropped_non_finite = 0usize;
    let mut dropped_tof_range = 0usize;
    let mut dropped_spatial = 0usize;

    for i in 0..tof_raw.len() {
        let tof_us = tof_raw[i] * tof_scale;
        if !tof_us.is_finite() {
            dropped_non_finite += 1;
            continue;
        }

        if tof_us < params.tof_min_us || tof_us >= params.tof_max_us {
            dropped_tof_range += 1;
            continue;
        }

        let xf = x_coords[i];
        let yf = y_coords[i];
        if !xf.is_finite() || !yf.is_finite() {
            dropped_non_finite += 1;
            continue;
        }
        let px = xf.round() as isize;
        let py = yf.round() as isize;

        if px < 0 || py < 0 || px >= params.width as isize || py >= params.height as isize {
            dropped_spatial += 1;
            continue;
        }

        let tof_bin = ((tof_us - params.tof_min_us) / dt_us) as usize;
        let tof_bin = tof_bin.min(params.n_bins - 1);
        counts[[tof_bin, py as usize, px as usize]] += 1.0;
        kept += 1;
    }

    let applied_offset_us = correct_time_axis(&entry, &mut tof_edges_us, origin_us)?;
    let flight_path_m = read_f64_attr(&neutrons, "flight_path_m")
        .or_else(|| read_f64_attr(&entry, "flight_path_m"));

    let dead_pixels = read_dead_pixel_mask(&entry, (params.height, params.width))?;

    debug_assert_eq!(
        total,
        kept + dropped_non_finite + dropped_tof_range + dropped_spatial,
        "event retention accounting mismatch"
    );

    Ok(NexusHistogramData {
        applied_offset_us,
        time_unit: unit_name(tof_scale),
        counts,
        tof_edges_us,
        flight_path_m,
        dead_pixels,
        n_rotation_angles: 1,
        event_stats: Some(EventRetentionStats {
            total,
            kept,
            dropped_non_finite,
            dropped_tof_range,
            dropped_spatial,
        }),
    })
}

fn probe_histogram_group(entry: &hdf5::Group) -> (bool, Option<[usize; 4]>, Option<Vec<f64>>) {
    let hist = match entry.group("histogram") {
        Ok(g) => g,
        Err(_) => return (false, None, None),
    };

    let counts = match hist.dataset("counts") {
        Ok(ds) => ds,
        Err(_) => return (false, None, None),
    };

    let shape = counts.shape();
    if shape.len() != 4 {
        return (false, None, None);
    }

    let histogram_shape = Some([shape[0], shape[1], shape[2], shape[3]]);

    let tof_edges_us = hist.dataset("time_of_flight").ok().and_then(|ds| {
        let raw = ds.read_1d::<f64>().ok()?.to_vec();
        let units = read_string_attr(&ds, "units").ok()?;
        let scale = tof_scale_to_us(units.as_deref()).ok()?;
        Some(raw.into_iter().map(|v| v * scale).collect())
    });

    (true, histogram_shape, tof_edges_us)
}

fn probe_event_group(entry: &hdf5::Group) -> (bool, Option<usize>) {
    let neutrons = match entry.group("neutrons") {
        Ok(g) => g,
        Err(_) => return (false, None),
    };

    let n_events = neutrons
        .dataset("event_time_offset")
        .ok()
        .map(|ds| ds.shape().first().copied().unwrap_or(0));

    (n_events.is_some(), n_events)
}

fn unit_name(scale: f64) -> &'static str {
    match scale {
        1e-3 => "ns",
        1. => "µs",
        1e3 => "ms",
        1e6 => "s",
        _ => unreachable!(),
    }
}

fn read_tof_axis(
    hist_group: &hdf5::Group,
    tof_unit: Option<&str>,
) -> Result<(Vec<f64>, &'static str), IoError> {
    let tof_ds = hist_group.dataset("time_of_flight").map_err(|e| {
        IoError::InvalidParameter(format!(
            "Missing /entry/histogram/time_of_flight dataset: {e}"
        ))
    })?;

    let raw: Vec<f64> = tof_ds
        .read_1d::<f64>()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to read time_of_flight: {e}")))?
        .to_vec();

    let units = read_string_attr(&tof_ds, "units")?;
    let scale = axis_scale(units.as_deref(), tof_unit)?;

    let edges: Vec<f64> = raw.iter().map(|&v| v * scale).collect();

    for (i, &edge) in edges.iter().enumerate() {
        if !edge.is_finite() || edge <= 0.0 {
            return Err(IoError::InvalidParameter(format!(
                "NeXus TOF axis edge {i} must be finite and positive, got {edge}"
            )));
        }
    }
    crate::spectrum::validate_monotonic(&edges)?;

    Ok((edges, unit_name(scale)))
}

fn correct_time_axis(
    entry: &hdf5::Group,
    times: &mut [f64],
    origin_us: f64,
) -> Result<Option<f64>, IoError> {
    let attrs = entry
        .attr_names()
        .map_err(|e| IoError::Hdf5Error(e.to_string()))?;
    if attrs.iter().any(|name| name == "tof_offset_ns") {
        let offset = entry
            .attr("tof_offset_ns")
            .and_then(|a| a.read_scalar::<f64>())
            .map_err(|e| IoError::InvalidParameter(format!("invalid tof_offset_ns: {e}")))?;
        if !offset.is_finite() {
            return Err(IoError::InvalidParameter(
                "tof_offset_ns must be finite".into(),
            ));
        }
        for t in times {
            *t -= offset / 1000.;
            if !t.is_finite() || !origin_us.is_finite() || *t <= origin_us {
                return Err(IoError::InvalidParameter(
                    "Corrected flight times must be finite and positive. Check the offset and time units.".into(),
                ));
            }
        }
        return Ok(Some(offset / 1000.));
    }
    Ok(None)
}

fn read_f64_attr(group: &hdf5::Group, name: &str) -> Option<f64> {
    group
        .attr(name)
        .ok()
        .and_then(|a| a.read_scalar::<f64>().ok())
}

fn read_dead_pixel_mask(
    entry: &hdf5::Group,
    expected_hw: (usize, usize),
) -> Result<Option<ndarray::Array2<bool>>, IoError> {
    let entry_members = entry
        .member_names()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to list /entry members: {e}")))?;
    if !entry_members.iter().any(|n| n == "pixel_masks") {
        return Ok(None);
    }
    let masks = entry.group("pixel_masks").map_err(|e| {
        IoError::InvalidParameter(format!(
            "/entry/pixel_masks is present but is not a readable group: {e}"
        ))
    })?;

    let mask_members = masks.member_names().map_err(|e| {
        IoError::InvalidParameter(format!("Failed to list /entry/pixel_masks members: {e}"))
    })?;
    if !mask_members.iter().any(|n| n == "dead") {
        return Ok(None);
    }
    let dead_ds = masks.dataset("dead").map_err(|e| {
        IoError::InvalidParameter(format!(
            "/entry/pixel_masks/dead is present but is not a readable dataset: {e}"
        ))
    })?;
    let dead_u8: ndarray::Array2<u8> = dead_ds.read().map_err(|e| {
        IoError::InvalidParameter(format!("Failed to read /entry/pixel_masks/dead: {e}"))
    })?;
    let (eh, ew) = expected_hw;
    if dead_u8.dim() != (eh, ew) {
        return Err(IoError::ShapeMismatch(format!(
            "dead-pixel mask shape {} does not match detector spatial dimensions {eh}×{ew}",
            format_shape(dead_u8.shape()),
        )));
    }
    Ok(Some(dead_u8.mapv(|v| v != 0)))
}

/// List groups and datasets up to the requested depth.
pub fn list_hdf5_tree(path: &Path, max_depth: usize) -> Result<Vec<Hdf5TreeEntry>, IoError> {
    let file = hdf5::File::open(path)
        .map_err(|e| IoError::Hdf5Error(format!("Cannot open HDF5 file: {e}")))?;
    let mut entries = Vec::new();
    walk_group(
        &file
            .as_group()
            .map_err(|e| IoError::Hdf5Error(format!("Cannot read root group: {e}")))?,
        "/",
        0,
        max_depth,
        &mut entries,
    );
    Ok(entries)
}

fn walk_group(
    group: &hdf5::Group,
    prefix: &str,
    depth: usize,
    max_depth: usize,
    entries: &mut Vec<Hdf5TreeEntry>,
) {
    let Ok(members) = group.member_names() else {
        return;
    };
    let mut members = members;
    members.sort();
    for name in &members {
        let child_path = if prefix == "/" {
            format!("/{name}")
        } else {
            format!("{prefix}/{name}")
        };

        if let Ok(ds) = group.dataset(name) {
            let shape = ds.shape();
            entries.push(Hdf5TreeEntry {
                path: child_path,
                kind: Hdf5EntryKind::Dataset,
                shape: Some(shape),
            });
        } else if let Ok(child_group) = group.group(name) {
            entries.push(Hdf5TreeEntry {
                path: child_path.clone(),
                kind: Hdf5EntryKind::Group,
                shape: None,
            });
            if depth < max_depth {
                walk_group(&child_group, &child_path, depth + 1, max_depth, entries);
            }
        }
    }
}

#[cfg(test)]
mod bank_tests;
#[cfg(test)]
mod event_tests;

#[cfg(test)]
mod histogram_tests;
