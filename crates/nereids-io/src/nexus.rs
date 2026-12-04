//! NeXus/HDF5 reading for rustpix-processed neutron imaging data.
//!
//! Supports two data modalities from rustpix output files:
//! - **Histogram**: 4D counts array `(rot_angle, y, x, tof)`.  The loader
//!   requires the caller to choose how multi-angle files are handled via
//!   [`MultiAngleMode`] (error, sum, or select-angle) and transposes the
//!   chosen 3D slice to NEREIDS convention `(tof, y, x)`.
//! - **Events**: per-neutron `(event_time_offset, x, y)` histogrammed into
//!   a `(tof, y, x)` grid with user-specified binning parameters.
//!
//! ## Multi-angle handling
//!
//! Earlier revisions of this module silently summed multi-angle
//! histograms into a single `(tof, y, x)` volume at load time — an
//! irreversible data loss in the import path.  The default now is to
//! **refuse** multi-angle files via [`MultiAngleMode::Error`]; callers
//! who genuinely want the legacy sum-over-angles behaviour opt in
//! explicitly with [`MultiAngleMode::Sum`], and callers who want to
//! work with a single projection from a multi-angle acquisition
//! choose [`MultiAngleMode::SelectAngle`].
//!
//! ## HDF5 Schema (rustpix convention)
//!
//! ```text
//! /entry/histogram/counts          — u64 4D [rot_angle, y, x, tof]
//! /entry/histogram/time_of_flight  — f64 1D, TOF axis (see "Units" below)
//! /entry/neutrons/event_time_offset — u64 1D, TOF per event (see "Units" below)
//! /entry/neutrons/x                — f64 1D, pixel coordinate
//! /entry/neutrons/y                — f64 1D, pixel coordinate
//! /entry/pixel_masks/dead          — u8  2D [y, x]
//! ```
//!
//! Metadata attributes on `/entry` or group level:
//! - `flight_path_m` (f64)
//! - `tof_offset_ns` (f64)
//!
//! ## Units convention
//!
//! **Canonical internal TOF unit: microseconds (µs).**  Every TOF
//! quantity returned to NEREIDS callers — `tof_edges_us`,
//! `EventBinningParams::tof_min_us`/`tof_max_us`, downstream
//! `nereids_io::tof` energy conversions — is in µs.  All other parts of
//! the pipeline (energy mapping, normalization, fitting) assume µs.
//!
//! On read, both `time_of_flight` (histogram path) and
//! `event_time_offset` (events path) consult the HDF5 `units`
//! attribute on the dataset (the NeXus/NXtof convention) and rescale
//! to µs accordingly:
//!
//! | `units` attribute       | Rescale to µs |
//! |-------------------------|---------------|
//! | `ns`, `nanoseconds`     | `× 1e-3`      |
//! | `us`, `µs`, `microseconds` | `× 1`      |
//! | `ms`, `milliseconds`    | `× 1e3`       |
//! | `s`, `seconds`          | `× 1e6`       |
//! | (missing)               | `× 1e-3` (assume ns — rustpix legacy default) |
//! | anything else           | hard error    |
//!
//! The "missing → assume ns" fallback serves rustpix and the VENUS
//! fixture tooling, which write nanoseconds without a `units`
//! attribute.  Any file that *does* set `units` is parsed strictly:
//! an unrecognised value is an error, never a guessed scale.

use std::path::Path;

use hdf5::types::VarLenUnicode;
use ndarray::{Array3, s};

use crate::error::IoError;

/// Multiplicative scale factor from a NeXus `units` attribute string to
/// the canonical internal unit (microseconds).
///
/// See the module-level "Units convention" table for the full mapping.
/// `None` for the `units` attribute means "attribute absent" and falls
/// back to the rustpix legacy assumption of nanoseconds.  Any
/// recognised unit is matched case-insensitively after trimming
/// surrounding whitespace.  An unrecognised non-empty string returns
/// an error.
fn tof_scale_to_us(units: Option<&str>) -> Result<f64, IoError> {
    match units {
        // Absent attribute: rustpix and the VENUS fixture tooling write ns without `units`.
        None => Ok(1e-3),
        Some(raw) => {
            let normalised = raw.trim().to_ascii_lowercase();
            match normalised.as_str() {
                "ns" | "nanosecond" | "nanoseconds" => Ok(1e-3),
                // NeXus producers write both MICRO SIGN U+00B5 and Greek MU U+03BC;
                // to_ascii_lowercase leaves either unchanged.
                "us" | "µs" | "\u{03bc}s" | "microsecond" | "microseconds" => Ok(1.0),
                "ms" | "millisecond" | "milliseconds" => Ok(1e3),
                "s" | "sec" | "second" | "seconds" => Ok(1e6),
                _ => Err(IoError::InvalidParameter(format!(
                    "Unsupported NeXus TOF units attribute {raw:?}: expected one of \
                     'ns', 'us'/'µs', 'ms', 's' (case-insensitive); refusing to \
                     guess a scale factor (issue #554)"
                ))),
            }
        }
    }
}

/// Read a string-valued attribute from an HDF5 `Location` (Group or
/// Dataset both deref to `Location`), returning `None` if the
/// attribute is absent.  Both storage conventions decode: variable-length
/// (rustpix) and fixed-length (SNS/ADARA) strings, ASCII or UTF-8, with
/// trailing NUL/space padding trimmed.  `Err` when the attribute exists
/// but is not a string, is a fixed string longer than the 1024-byte read
/// buffer, or cannot be read/decoded.
///
/// Absence is detected via [`Location::attr_names`], so genuine HDF5
/// errors (corrupt file, permission denied, internal failure) surface
/// as [`IoError::InvalidParameter`], not as a missing attribute.
pub(crate) fn read_string_attr(
    loc: &hdf5::Location,
    name: &str,
) -> Result<Option<String>, IoError> {
    // hdf5-metno 0.12 has no typed "attribute not found" error; the
    // attribute table is the only way to tell absence from failure.
    let names = loc.attr_names().map_err(|e| {
        IoError::InvalidParameter(format!(
            "Failed to list attributes while looking for {name:?}: {e}"
        ))
    })?;
    if !names.iter().any(|n| n == name) {
        return Ok(None);
    }
    let attr = loc.attr(name).map_err(|e| {
        IoError::InvalidParameter(format!(
            "Failed to open attribute {name:?} (listed but unreadable): {e}"
        ))
    })?;
    // rustpix writes variable-length UTF-8; SNS/ADARA files write fixed-length
    // ASCII (e.g. the 35-byte ISO timestamp on `event_time_zero@offset`).
    use hdf5::types::{FixedAscii, FixedUnicode, TypeDescriptor, VarLenAscii};
    let td = attr.dtype().and_then(|d| d.to_descriptor()).map_err(|e| {
        IoError::InvalidParameter(format!("Failed to inspect type of attribute {name:?}: {e}"))
    })?;
    let read_err = |e: hdf5::Error| {
        IoError::InvalidParameter(format!(
            "Failed to read string attribute {name:?}: {e} (stored as {td:?})"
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
        // HDF5 soft conversion repacks any fixed length into this buffer;
        // the NUL/space padding it leaves is trimmed.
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
                "String attribute {name:?} is {n} bytes, exceeding the supported \
                 fixed-string read buffer (1024)"
            )));
        }
        other => {
            return Err(IoError::InvalidParameter(format!(
                "Attribute {name:?} is not a string (stored as {other:?})"
            )));
        }
    };
    let value = value.trim_end_matches(['\0', ' ']).to_string();
    Ok(Some(value))
}

/// Metadata probed from a NeXus/HDF5 file without loading full data.
#[derive(Debug, Clone)]
pub struct NexusMetadata {
    /// Whether `/entry/histogram/counts` exists.
    pub has_histogram: bool,
    /// Whether `/entry/neutrons` group exists with event data.
    pub has_events: bool,
    /// Shape of the histogram `(rot_angle, y, x, tof)`, if present.
    pub histogram_shape: Option<[usize; 4]>,
    /// Number of events in `/entry/neutrons/event_time_offset`, if present.
    pub n_events: Option<usize>,
    /// Flight path in meters (from attributes), if present.
    pub flight_path_m: Option<f64>,
    /// TOF offset in nanoseconds (from attributes), if present.
    pub tof_offset_ns: Option<f64>,
    /// TOF bin edges or centers in **microseconds**, if present.  The
    /// probe path consults the dataset's `units` attribute and
    /// rescales to µs the same way [`load_nexus_histogram`] does, so
    /// this field is unit-consistent with [`NexusHistogramData::tof_edges_us`].
    pub tof_edges_us: Option<Vec<f64>>,
}

/// An entry in the HDF5 group/dataset tree hierarchy.
#[derive(Debug, Clone)]
pub struct Hdf5TreeEntry {
    /// Full path within the HDF5 file (e.g., `/entry/histogram/counts`).
    pub path: String,
    /// Whether this entry is a group or dataset.
    pub kind: Hdf5EntryKind,
    /// Dataset shape, if this entry is a dataset.
    pub shape: Option<Vec<usize>>,
}

/// Kind of HDF5 tree entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hdf5EntryKind {
    Group,
    Dataset,
}

/// Histogram data loaded from a NeXus file, ready for NEREIDS processing.
#[derive(Debug, Clone)]
pub struct NexusHistogramData {
    /// Counts array in NEREIDS convention: `(n_tof, height, width)`.
    pub counts: Array3<f64>,
    /// TOF bin edges in microseconds.
    pub tof_edges_us: Vec<f64>,
    /// Flight path in meters, if available from the file.
    pub flight_path_m: Option<f64>,
    /// Dead pixel mask at `/entry/pixel_masks/dead`, if present.
    pub dead_pixels: Option<ndarray::Array2<bool>>,
    /// Number of rotation angles summed (D-5). 1 means no collapse occurred.
    pub n_rotation_angles: usize,
    /// Event retention statistics (only populated for event-mode loading).
    pub event_stats: Option<EventRetentionStats>,
}

/// Statistics on how many events were kept vs dropped during histogramming.
#[derive(Debug, Clone)]
pub struct EventRetentionStats {
    /// Total events read from the file.
    pub total: usize,
    /// Events successfully histogrammed.
    pub kept: usize,
    /// Events dropped due to non-finite values in TOF or spatial coordinates.
    ///
    /// For u64 TOF input (`event_time_offset`), the TOF channel is always
    /// finite, so the TOF path contributes zero to this counter. Non-finite
    /// values arise from the f64 x/y pixel coordinates (NaN or Inf from
    /// upstream processing or detector artifacts).
    pub dropped_non_finite: usize,
    /// Events dropped due to TOF outside `[tof_min, tof_max)`.
    pub dropped_tof_range: usize,
    /// Events dropped due to pixel coordinates outside detector bounds.
    pub dropped_spatial: usize,
}

/// Probe a NeXus/HDF5 file for available data modalities and metadata.
///
/// Opens the file read-only and checks for histogram and event groups
/// without loading any large datasets.
pub fn probe_nexus(path: &Path) -> Result<NexusMetadata, IoError> {
    let file = hdf5::File::open(path).map_err(|e| {
        IoError::FileNotFound(
            path.display().to_string(),
            std::io::Error::other(e.to_string()),
        )
    })?;

    let entry = file
        .group("entry")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry group: {e}")))?;

    // Probe histogram
    let (has_histogram, histogram_shape, tof_edges_us) = probe_histogram_group(&entry);

    // Probe events
    let (has_events, n_events) = probe_event_group(&entry);

    // Read metadata attributes from the /entry group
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

/// Policy for handling multi-angle NeXus histogram files.
///
/// the loader must refuse to silently collapse the
/// rotation-angle dimension.  Callers choose explicitly which
/// projection (or combination of projections) they want.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MultiAngleMode {
    /// Reject files with more than one rotation angle with a clear
    /// [`IoError::InvalidParameter`].  Single-angle files (`n_rot == 1`)
    /// load normally.  Default, so callers that are not multi-angle-aware
    /// never lose data silently.
    #[default]
    Error,
    /// Sum across all rotation angles into a single `(tof, y, x)`
    /// volume, as an **explicit opt-in**.  Multi-angle analysis
    /// information is irreversibly lost on this path.
    Sum,
    /// Extract a single rotation angle by index.  Returns an error if
    /// the index is out of range.
    SelectAngle(usize),
}

/// Load histogram data from a NeXus file, refusing multi-angle inputs.
///
/// Reads `/entry/histogram/counts` (u64 4D), converts to f64, and
/// transposes the chosen single-angle slice to NEREIDS convention
/// `(tof, y, x)`.  TOF values are converted from nanoseconds to
/// microseconds.
///
/// If the file has more than one rotation angle (`n_rot > 1`), the
/// call returns [`IoError::InvalidParameter`] pointing at
/// [`load_nexus_histogram_with_mode`].  Single-angle files
/// (`n_rot == 1`) load normally.
pub fn load_nexus_histogram(path: &Path) -> Result<NexusHistogramData, IoError> {
    load_nexus_histogram_with_mode(path, MultiAngleMode::Error)
}

/// Load histogram data from a NeXus file with an explicit multi-angle
/// handling policy.  See [`MultiAngleMode`] for the options.
///
/// The explicit-opt-in variant of [`load_nexus_histogram`], for files
/// that may hold several rotation angles.
pub fn load_nexus_histogram_with_mode(
    path: &Path,
    mode: MultiAngleMode,
) -> Result<NexusHistogramData, IoError> {
    let file = hdf5::File::open(path).map_err(|e| {
        IoError::FileNotFound(
            path.display().to_string(),
            std::io::Error::other(e.to_string()),
        )
    })?;

    let entry = file
        .group("entry")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry group: {e}")))?;

    let hist_group = entry
        .group("histogram")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry/histogram group: {e}")))?;

    // Read counts: u64 4D [rot_angle, y, x, tof]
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

    // The rotation-angle policy needs only metadata, so it runs before
    // the multi-GB counts read.
    let n_rot = shape[0];
    if n_rot == 0 {
        // An all-zero output would look like a valid but empty measurement.
        return Err(IoError::InvalidParameter(
            "NeXus histogram has zero rotation angles; /entry/histogram/counts axis 0 must \
             be >= 1"
                .into(),
        ));
    }
    // Same guard for the y, x and tof axes of [rot_angle, y, x, tof].
    for (axis, name) in [(1usize, "y"), (2, "x"), (3, "tof")] {
        if shape[axis] == 0 {
            return Err(IoError::InvalidParameter(format!(
                "NeXus histogram has a zero-sized {name} axis; \
                 /entry/histogram/counts axis {axis} must be >= 1 (shape {shape:?})"
            )));
        }
    }
    match mode {
        MultiAngleMode::Error if n_rot > 1 => {
            return Err(IoError::InvalidParameter(format!(
                "NeXus histogram has {n_rot} rotation angles — refusing to silently \
                 combine them (issue #430).  Call load_nexus_histogram_with_mode with \
                 MultiAngleMode::Sum to preserve the legacy sum-over-angles behaviour, \
                 or MultiAngleMode::SelectAngle(i) to extract a single projection."
            )));
        }
        MultiAngleMode::SelectAngle(idx) if idx >= n_rot => {
            return Err(IoError::InvalidParameter(format!(
                "MultiAngleMode::SelectAngle({idx}) out of range: file has {n_rot} \
                 rotation angle(s); valid indices are 0..{n_rot} (exclusive, i.e. \
                 last valid index is {last})",
                last = n_rot - 1
            )));
        }
        _ => {}
    }

    // Hyperslab-read one projection unless `Sum` needs every angle;
    // multi-angle files are multi-GB per acquisition.
    let combined_yxtof: ndarray::Array3<u64> = match mode {
        MultiAngleMode::Error | MultiAngleMode::Sum if n_rot == 1 => {
            counts_ds.read_slice(s![0, .., .., ..]).map_err(|e| {
                IoError::InvalidParameter(format!("Failed to read single-angle slice: {e}"))
            })?
        }
        MultiAngleMode::Sum => {
            let full: ndarray::Array4<u64> = counts_ds.read().map_err(|e| {
                IoError::InvalidParameter(format!("Failed to read histogram counts: {e}"))
            })?;
            full.sum_axis(ndarray::Axis(0))
        }
        MultiAngleMode::SelectAngle(idx) => {
            counts_ds.read_slice(s![idx, .., .., ..]).map_err(|e| {
                IoError::InvalidParameter(format!("Failed to read selected-angle slice: {e}"))
            })?
        }
        MultiAngleMode::Error => {
            // Unreachable: n_rot > 1 was rejected above, n_rot == 1 is
            // matched by the first arm, n_rot == 0 was rejected earlier.
            unreachable!("Error mode reached with n_rot = {n_rot}")
        }
    };

    // Convert to f64 and transpose [y, x, tof] → NEREIDS convention [tof, y, x]
    let counts_f64: Array3<f64> = combined_yxtof
        .mapv(|v| v as f64)
        .permuted_axes([2, 0, 1])
        .as_standard_layout()
        .into_owned();
    let n_tof = counts_f64.shape()[0];

    // Read TOF axis (nanoseconds → microseconds)
    let tof_edges_us = read_tof_axis(&hist_group)?;

    // Validate TOF edges count against histogram TOF dimension
    if tof_edges_us.len() != n_tof + 1 && tof_edges_us.len() != n_tof {
        return Err(IoError::InvalidParameter(format!(
            "TOF axis length {} is incompatible with {} histogram bins (expected {} or {})",
            tof_edges_us.len(),
            n_tof,
            n_tof,
            n_tof + 1
        )));
    }

    // Read flight path
    let flight_path_m = read_f64_attr(&hist_group, "flight_path_m")
        .or_else(|| read_f64_attr(&entry, "flight_path_m"));

    // Read dead pixel mask, validated against the detector's spatial dims.
    // counts_f64 is [tof, y, x], so (height, width) = (shape[1], shape[2]).
    let dead_pixels = read_dead_pixel_mask(&entry, (counts_f64.shape()[1], counts_f64.shape()[2]))?;

    Ok(NexusHistogramData {
        counts: counts_f64,
        tof_edges_us,
        flight_path_m,
        dead_pixels,
        n_rotation_angles: n_rot,
        event_stats: None, // histogram mode, not events
    })
}

/// Parameters for histogramming neutron event data into a 3D grid.
#[derive(Debug, Clone, PartialEq)]
pub struct EventBinningParams {
    /// Number of TOF bins.
    pub n_bins: usize,
    /// Minimum TOF in microseconds.
    pub tof_min_us: f64,
    /// Maximum TOF in microseconds.
    pub tof_max_us: f64,
    /// Detector height in pixels.
    pub height: usize,
    /// Detector width in pixels.
    pub width: usize,
}

/// Load neutron event data from a NeXus file and histogram into a 3D grid.
///
/// Reads `/entry/neutrons/event_time_offset` (u64), `x` (f64), `y` (f64),
/// rescales TOF to the canonical internal unit of microseconds based on
/// the `event_time_offset` dataset's `units` attribute, then
/// bins events into a `(n_bins, height, width)` histogram grid.
///
/// # TOF units handling
///
/// The loader consults the NeXus `units` attribute on the
/// `event_time_offset` dataset and rescales the raw `u64` channel
/// counts to µs accordingly.  See the module-level "Units convention"
/// table for the recognised values.  If the `units` attribute is
/// absent, the loader falls back to the rustpix legacy assumption of
/// nanoseconds (`× 1e-3`); if it is present but unrecognised, the
/// call returns [`IoError::InvalidParameter`].
///
/// # Binning behaviour (D-8)
///
/// - **Out-of-range events are dropped and counted**: events with TOF outside
///   `[tof_min_us, tof_max_us)`, pixel coordinates outside `[0, width)` /
///   `[0, height)`, or non-finite spatial coordinates are excluded. Per-category
///   drop counts are returned in [`EventRetentionStats`] via
///   [`NexusHistogramData::event_stats`].
/// - **Pixel coordinates are rounded to the nearest integer** (`f64::round()`
///   then cast to `isize`), snapping sub-pixel positions to a discrete grid.
///   Fractional coordinates exactly at 0.5 round up.
pub fn load_nexus_events(
    path: &Path,
    params: &EventBinningParams,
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

    let file = hdf5::File::open(path).map_err(|e| {
        IoError::FileNotFound(
            path.display().to_string(),
            std::io::Error::other(e.to_string()),
        )
    })?;

    let entry = file
        .group("entry")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry group: {e}")))?;

    let neutrons = entry
        .group("neutrons")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry/neutrons group: {e}")))?;

    // Read event arrays.  Open the dataset first so we can consult its
    // `units` attribute before reading the data.
    let tof_ds = neutrons.dataset("event_time_offset").map_err(|e| {
        IoError::InvalidParameter(format!("Missing event_time_offset dataset: {e}"))
    })?;
    let tof_units = read_string_attr(&tof_ds, "units")?;
    let tof_scale = tof_scale_to_us(tof_units.as_deref())?;
    let tof_raw: Vec<u64> = tof_ds
        .read_1d()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to read event_time_offset: {e}")))?
        .to_vec();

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

    // Generate linear TOF bin edges
    let tof_edges_us =
        crate::tof::linspace_tof_edges(params.tof_min_us, params.tof_max_us, params.n_bins)?;

    // Histogram events with retention tracking.
    let dt_us = (params.tof_max_us - params.tof_min_us) / params.n_bins as f64;
    let mut counts = Array3::<f64>::zeros((params.n_bins, params.height, params.width));
    let total = tof_raw.len();
    let mut kept = 0usize;
    let mut dropped_non_finite = 0usize;
    let mut dropped_tof_range = 0usize;
    let mut dropped_spatial = 0usize;

    for i in 0..tof_raw.len() {
        let tof_us = tof_raw[i] as f64 * tof_scale;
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

    // Read flight path
    let flight_path_m = read_f64_attr(&neutrons, "flight_path_m")
        .or_else(|| read_f64_attr(&entry, "flight_path_m"));

    // Read dead pixel mask, validated against the requested detector dims.
    let dead_pixels = read_dead_pixel_mask(&entry, (params.height, params.width))?;

    debug_assert_eq!(
        total,
        kept + dropped_non_finite + dropped_tof_range + dropped_spatial,
        "event retention accounting mismatch"
    );

    Ok(NexusHistogramData {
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

// ---- Internal helpers ----

/// Probe the histogram group for shape and TOF axis without loading counts.
///
/// The returned TOF edges are in **microseconds**, rescaled from the
/// dataset's NeXus `units` attribute via [`tof_scale_to_us`] — the
/// same logic the full [`load_nexus_histogram`] uses.  If the `units`
/// attribute is unparseable, the TOF axis is `None`, matching the
/// function's "any failure → no data for that field" contract.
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

    // Best effort: any failure gives `None` and leaves the rest of the
    // metadata intact.
    let tof_edges_us = hist.dataset("time_of_flight").ok().and_then(|ds| {
        let raw = ds.read_1d::<f64>().ok()?.to_vec();
        let units = read_string_attr(&ds, "units").ok()?;
        let scale = tof_scale_to_us(units.as_deref()).ok()?;
        Some(raw.into_iter().map(|v| v * scale).collect())
    });

    (true, histogram_shape, tof_edges_us)
}

/// Probe the neutron event group for event count.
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

/// Read TOF axis from the histogram group, rescaling to µs based on
/// the dataset's `units` attribute (see module docs / ).
fn read_tof_axis(hist_group: &hdf5::Group) -> Result<Vec<f64>, IoError> {
    let tof_ds = hist_group.dataset("time_of_flight").map_err(|e| {
        IoError::InvalidParameter(format!(
            "Missing /entry/histogram/time_of_flight dataset: {e}"
        ))
    })?;

    let raw: Vec<f64> = tof_ds
        .read_1d::<f64>()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to read time_of_flight: {e}")))?
        .to_vec();

    // Consult the dataset's NeXus `units` attribute.  Missing →
    // legacy nanoseconds assumption (rustpix); known value → use
    // table; unknown value → hard error (no silent mis-scale).
    let units = read_string_attr(&tof_ds, "units")?;
    let scale = tof_scale_to_us(units.as_deref())?;

    let edges: Vec<f64> = raw.iter().map(|&v| v * scale).collect();

    // A non-finite or non-positive edge gives NaN or negative energy downstream.
    // Order comparisons pass NaN and a trailing +∞, so each edge is checked here.
    for (i, &edge) in edges.iter().enumerate() {
        if !edge.is_finite() || edge <= 0.0 {
            return Err(IoError::InvalidParameter(format!(
                "NeXus TOF axis edge {i} must be finite and positive, got {edge}"
            )));
        }
    }
    crate::spectrum::validate_monotonic(&edges)?;

    Ok(edges)
}

/// Read a scalar f64 attribute from a group.
fn read_f64_attr(group: &hdf5::Group, name: &str) -> Option<f64> {
    group
        .attr(name)
        .ok()
        .and_then(|a| a.read_scalar::<f64>().ok())
}

/// Read the dead-pixel mask at `/entry/pixel_masks/dead`, validating its
/// shape against the detector's `(height, width)`.
///
/// Returns `Ok(None)` when the mask group / dataset is simply *absent* (a file
/// without a dead-pixel mask is valid).  Returns `Err` when the mask is
/// *present but malformed*:
/// * `pixel_masks` exists but is not a group, or `dead` exists but is not a
///   readable dataset — surfaced as `InvalidParameter`, since dropping it
///   would mask the wrong pixels or none at all;
/// * the mask shape does not match the counts' spatial dimensions — surfaced
///   as `ShapeMismatch`.
///
/// Absence vs malformed is decided by link existence (`member_names`), not by
/// whether `group()` / `dataset()` *succeed*: those collapse "the link is not
/// there" and "the link is there but the wrong object kind / unreadable" into
/// the same `Err`, which would otherwise mask real corruption as absence.
fn read_dead_pixel_mask(
    entry: &hdf5::Group,
    expected_hw: (usize, usize),
) -> Result<Option<ndarray::Array2<bool>>, IoError> {
    // `pixel_masks` link absent → no mask (valid file).
    let entry_members = entry
        .member_names()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to list /entry members: {e}")))?;
    if !entry_members.iter().any(|n| n == "pixel_masks") {
        return Ok(None);
    }
    // Link present but not openable as a group → malformed, not absent.
    let masks = entry.group("pixel_masks").map_err(|e| {
        IoError::InvalidParameter(format!(
            "/entry/pixel_masks is present but is not a readable group: {e}"
        ))
    })?;

    // `dead` link absent → no mask (valid file).
    let mask_members = masks.member_names().map_err(|e| {
        IoError::InvalidParameter(format!("Failed to list /entry/pixel_masks members: {e}"))
    })?;
    if !mask_members.iter().any(|n| n == "dead") {
        return Ok(None);
    }
    // Link present but not openable as a dataset → malformed, not absent.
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
            "dead-pixel mask shape {:?} != detector spatial dimensions ({eh}, {ew})",
            dead_u8.dim(),
        )));
    }
    Ok(Some(dead_u8.mapv(|v| v != 0)))
}

/// List the group/dataset tree structure of an HDF5 file.
///
/// Walks the file hierarchy recursively up to `max_depth` levels deep,
/// returning entries with their path, kind (group vs dataset), and shape
/// (for datasets).  Useful for displaying file structure in a GUI browser.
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

/// Recursively walk an HDF5 group, collecting tree entries.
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

        // Try dataset first (leaf nodes)
        if let Ok(ds) = group.dataset(name) {
            let shape = ds.shape();
            entries.push(Hdf5TreeEntry {
                path: child_path,
                kind: Hdf5EntryKind::Dataset,
                shape: Some(shape),
            });
        } else if let Ok(child_group) = group.group(name) {
            // It's a group — record it and recurse if within depth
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
mod tests {
    use super::*;

    /// Create a minimal NeXus HDF5 file with histogram data for testing.
    fn create_test_histogram(
        path: &Path,
        counts: &[u64],
        shape: [usize; 4],
        tof_ns: &[f64],
        flight_path_m: Option<f64>,
    ) {
        let file = hdf5::File::create(path).expect("create test file");
        let entry = file.create_group("entry").expect("create entry");

        if let Some(fp) = flight_path_m {
            entry
                .new_attr::<f64>()
                .shape(())
                .create("flight_path_m")
                .expect("create attr")
                .write_scalar(&fp)
                .expect("write attr");
        }

        let hist = entry.create_group("histogram").expect("create histogram");
        hist.new_dataset::<u64>()
            .shape(shape)
            .create("counts")
            .expect("create counts")
            .write_raw(counts)
            .expect("write counts");

        hist.new_dataset::<f64>()
            .shape([tof_ns.len()])
            .create("time_of_flight")
            .expect("create tof")
            .write_raw(tof_ns)
            .expect("write tof");
    }

    /// Create a histogram fixture that also carries a `/entry/pixel_masks/dead`
    /// mask of the given shape, for dead-mask shape-validation tests.
    fn create_test_histogram_with_dead_mask(
        path: &Path,
        counts: &[u64],
        shape: [usize; 4],
        tof_ns: &[f64],
        dead: &[u8],
        dead_shape: [usize; 2],
    ) {
        create_test_histogram(path, counts, shape, tof_ns, None);
        let file = hdf5::File::append(path).expect("reopen test file");
        let entry = file.group("entry").expect("entry");
        let masks = entry.create_group("pixel_masks").expect("pixel_masks");
        masks
            .new_dataset::<u8>()
            .shape(dead_shape)
            .create("dead")
            .expect("create dead")
            .write_raw(dead)
            .expect("write dead");
    }

    /// Create a minimal NeXus file with neutron event data.
    fn create_test_events(
        path: &Path,
        tof_ns: &[u64],
        x: &[f64],
        y: &[f64],
        flight_path_m: Option<f64>,
    ) {
        let file = hdf5::File::create(path).expect("create");
        let entry = file.create_group("entry").expect("create entry");

        if let Some(fp) = flight_path_m {
            entry
                .new_attr::<f64>()
                .shape(())
                .create("flight_path_m")
                .expect("create attr")
                .write_scalar(&fp)
                .expect("write attr");
        }

        let neutrons = entry.create_group("neutrons").expect("create neutrons");
        neutrons
            .new_dataset::<u64>()
            .shape([tof_ns.len()])
            .create("event_time_offset")
            .expect("create tof")
            .write_raw(tof_ns)
            .expect("write tof");
        neutrons
            .new_dataset::<f64>()
            .shape([x.len()])
            .create("x")
            .expect("create x")
            .write_raw(x)
            .expect("write x");
        neutrons
            .new_dataset::<f64>()
            .shape([y.len()])
            .create("y")
            .expect("create y")
            .write_raw(y)
            .expect("write y");
    }

    /// Write a scalar string attribute on an HDF5 dataset.  Tests use
    /// this to inject `units = "ns"`, `units = "us"`, etc. on the
    /// `time_of_flight` / `event_time_offset` datasets.
    fn write_units_attr(ds: &hdf5::Dataset, units: &str) {
        let val: VarLenUnicode = units.parse().expect("parse units string");
        ds.new_attr::<VarLenUnicode>()
            .shape(())
            .create("units")
            .expect("create units attr")
            .write_scalar(&val)
            .expect("write units attr");
    }

    /// Variant of `create_test_histogram` that stamps a `units`
    /// attribute on the `time_of_flight` dataset.
    fn create_test_histogram_with_units(
        path: &Path,
        counts: &[u64],
        shape: [usize; 4],
        tof_values: &[f64],
        units: Option<&str>,
    ) {
        let file = hdf5::File::create(path).expect("create test file");
        let entry = file.create_group("entry").expect("create entry");
        let hist = entry.create_group("histogram").expect("create histogram");
        hist.new_dataset::<u64>()
            .shape(shape)
            .create("counts")
            .expect("create counts")
            .write_raw(counts)
            .expect("write counts");
        let tof_ds = hist
            .new_dataset::<f64>()
            .shape([tof_values.len()])
            .create("time_of_flight")
            .expect("create tof");
        tof_ds.write_raw(tof_values).expect("write tof");
        if let Some(u) = units {
            write_units_attr(&tof_ds, u);
        }
    }

    /// Variant of `create_test_events` that stamps a `units` attribute
    /// on the `event_time_offset` dataset.
    fn create_test_events_with_units(
        path: &Path,
        tof_values: &[u64],
        x: &[f64],
        y: &[f64],
        units: Option<&str>,
    ) {
        let file = hdf5::File::create(path).expect("create");
        let entry = file.create_group("entry").expect("create entry");
        let neutrons = entry.create_group("neutrons").expect("create neutrons");
        let tof_ds = neutrons
            .new_dataset::<u64>()
            .shape([tof_values.len()])
            .create("event_time_offset")
            .expect("create tof");
        tof_ds.write_raw(tof_values).expect("write tof");
        if let Some(u) = units {
            write_units_attr(&tof_ds, u);
        }
        neutrons
            .new_dataset::<f64>()
            .shape([x.len()])
            .create("x")
            .expect("create x")
            .write_raw(x)
            .expect("write x");
        neutrons
            .new_dataset::<f64>()
            .shape([y.len()])
            .create("y")
            .expect("create y")
            .write_raw(y)
            .expect("write y");
    }

    #[test]
    fn test_probe_nexus() {
        let dir = tempfile::tempdir().unwrap();

        // 1 rot angle, 2x3 spatial, 4 TOF bins; no `units` attribute → legacy ns.
        let path = dir.path().join("test.h5");
        let tof_ns = vec![1000.0, 2000.0, 3000.0, 4000.0, 5000.0];
        create_test_histogram(&path, &[0u64; 24], [1, 2, 3, 4], &tof_ns, Some(25.0));
        let meta = probe_nexus(&path).unwrap();
        assert!(meta.has_histogram);
        assert!(!meta.has_events);
        assert_eq!(meta.histogram_shape, Some([1, 2, 3, 4]));
        assert_eq!(meta.flight_path_m, Some(25.0));
        let edges = meta.tof_edges_us.expect("probe should return TOF edges");
        assert_eq!(edges.len(), 5);
        for (i, &expected_us) in [1.0_f64, 2.0, 3.0, 4.0, 5.0].iter().enumerate() {
            assert!(
                (edges[i] - expected_us).abs() < 1e-12,
                "edge {i}: expected {expected_us} µs, got {} µs",
                edges[i]
            );
        }

        // `units = "us"` keeps the stored µs values (no 1000× rescale).
        let path = dir.path().join("probe_units_us.h5");
        let tof_us = vec![1000.0, 2000.0, 3000.0, 4000.0, 5000.0];
        create_test_histogram_with_units(&path, &[0u64; 4], [1, 1, 1, 4], &tof_us, Some("us"));
        let meta = probe_nexus(&path).expect("probe with units=us");
        let edges = meta.tof_edges_us.expect("TOF axis should be present");
        assert_eq!(edges.len(), 5);
        for (i, &expected_us) in tof_us.iter().enumerate() {
            assert!(
                (edges[i] - expected_us).abs() < 1e-9,
                "probe edge {i}: expected {expected_us} µs (no rescale), got {} µs",
                edges[i]
            );
        }

        let path = dir.path().join("with_events.h5");
        create_test_events(
            &path,
            &[1000, 2000, 3000],
            &[0.0, 1.0, 2.0],
            &[0.0, 0.0, 1.0],
            None,
        );
        let meta = probe_nexus(&path).unwrap();
        assert!(!meta.has_histogram);
        assert!(meta.has_events);
        assert_eq!(meta.n_events, Some(3));

        let path = dir.path().join("empty.h5");
        let file = hdf5::File::create(&path).expect("create");
        file.create_group("entry").expect("create entry");
        drop(file);
        let meta = probe_nexus(&path).unwrap();
        assert!(!meta.has_histogram);
        assert!(!meta.has_events);
        assert!(meta.histogram_shape.is_none());
        assert!(meta.n_events.is_none());
    }

    #[test]
    fn test_load_nexus_histogram_single_angle() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.h5");

        // 1 rot angle, 2x3 spatial, 2 TOF bins
        let mut counts = vec![0u64; 2 * 3 * 2];
        counts[0] = 15; // rot=0, y=0, x=0, tof=0
        let tof_ns = vec![1000.0, 2000.0, 3000.0];
        create_test_histogram(&path, &counts, [1, 2, 3, 2], &tof_ns, Some(25.0));
        let data = load_nexus_histogram(&path).unwrap();

        // Shape should be (n_tof=2, n_y=2, n_x=3) after transposing
        assert_eq!(data.counts.shape(), &[2, 2, 3]);
        assert_eq!(data.counts[[0, 0, 0]], 15.0);
        assert_eq!(data.tof_edges_us.len(), 3);
        assert!((data.tof_edges_us[0] - 1.0).abs() < 1e-10);
        assert!((data.tof_edges_us[1] - 2.0).abs() < 1e-10);
        assert!((data.tof_edges_us[2] - 3.0).abs() < 1e-10);
        assert_eq!(data.flight_path_m, Some(25.0));
        assert_eq!(data.n_rotation_angles, 1);

        // 500_000 ns = 500 µs, etc.
        let path = dir.path().join("ns.h5");
        let tof_ns = vec![500_000.0, 1_000_000.0, 1_500_000.0, 2_000_000.0];
        create_test_histogram(&path, &[0u64; 3], [1, 1, 1, 3], &tof_ns, None);
        let data = load_nexus_histogram(&path).unwrap();
        assert!((data.tof_edges_us[0] - 500.0).abs() < 1e-10);
        assert!((data.tof_edges_us[1] - 1000.0).abs() < 1e-10);
        assert!((data.tof_edges_us[2] - 1500.0).abs() < 1e-10);
        assert!((data.tof_edges_us[3] - 2000.0).abs() < 1e-10);
    }

    #[test]
    fn test_load_nexus_histogram_angle_modes() {
        let dir = tempfile::tempdir().unwrap();
        let tof_ns = vec![1000.0, 2000.0, 3000.0];

        let path = dir.path().join("multi_angle_sum.h5");
        let mut counts = vec![0u64; 2 * 2 * 3 * 2];
        counts[0] = 10; // rot=0, y=0, x=0, tof=0
        counts[12] = 5; // rot=1, y=0, x=0, tof=0
        create_test_histogram(&path, &counts, [2, 2, 3, 2], &tof_ns, Some(25.0));
        let data = load_nexus_histogram_with_mode(&path, MultiAngleMode::Sum).unwrap();
        assert_eq!(data.counts.shape(), &[2, 2, 3]);
        assert_eq!(data.counts[[0, 0, 0]], 15.0);
        assert_eq!(data.n_rotation_angles, 2);

        let path = dir.path().join("multi_angle_select.h5");
        let mut counts = vec![0u64; 3 * 2 * 3 * 2];
        counts[0] = 100;
        counts[12] = 200;
        counts[24] = 300;
        create_test_histogram(&path, &counts, [3, 2, 3, 2], &tof_ns, Some(25.0));
        let data = load_nexus_histogram_with_mode(&path, MultiAngleMode::SelectAngle(1)).unwrap();
        assert_eq!(data.counts[[0, 0, 0]], 200.0);
        assert_eq!(data.n_rotation_angles, 3);

        // One angle: all three modes agree and the value is not doubled.
        let path = dir.path().join("single_parity.h5");
        create_test_histogram(&path, &[7u64; 2 * 3 * 2], [1, 2, 3, 2], &tof_ns, None);
        let d_err = load_nexus_histogram_with_mode(&path, MultiAngleMode::Error).unwrap();
        let d_sum = load_nexus_histogram_with_mode(&path, MultiAngleMode::Sum).unwrap();
        let d_sel = load_nexus_histogram_with_mode(&path, MultiAngleMode::SelectAngle(0)).unwrap();
        assert_eq!(d_err.counts, d_sum.counts);
        assert_eq!(d_err.counts, d_sel.counts);
        assert_eq!(d_err.counts[[0, 0, 0]], 7.0);
        assert_eq!(d_err.n_rotation_angles, 1);
    }

    /// A matching dead-pixel mask loads; an absent `pixel_masks` group is `None`.
    #[test]
    fn test_load_nexus_histogram_dead_mask() {
        let dir = tempfile::tempdir().unwrap();
        let counts = vec![1u64; 2 * 3 * 2];
        let tof_ns = vec![1000.0, 2000.0, 3000.0];

        let path = dir.path().join("ok_mask.h5");
        let dead = vec![0u8, 1, 0, 0, 0, 0];
        create_test_histogram_with_dead_mask(&path, &counts, [1, 2, 3, 2], &tof_ns, &dead, [2, 3]);
        let data = load_nexus_histogram(&path).expect("matching mask should load");
        let mask = data.dead_pixels.expect("mask present");
        assert_eq!(mask.dim(), (2, 3));
        assert!(mask[[0, 1]]);

        let path = dir.path().join("no_mask.h5");
        create_test_histogram(&path, &counts, [1, 2, 3, 2], &tof_ns, None);
        let data = load_nexus_histogram(&path).expect("absent mask should load");
        assert!(
            data.dead_pixels.is_none(),
            "absent dead mask must map to None"
        );
    }

    #[test]
    fn test_load_nexus_histogram_rejects() {
        type Setup = fn(&Path);
        type Check = fn(&IoError) -> bool;
        type Case<'a> = (&'a str, Setup, MultiAngleMode, Check, &'a [&'a str]);
        let any: Check = |_| true;
        let zero_angles: Setup =
            |p| create_test_histogram(p, &[], [0, 2, 3, 2], &[1000.0, 2000.0, 3000.0], None);
        let cases: [Case<'_>; 14] = [
            (
                "multi-angle file under the default mode",
                |p| {
                    create_test_histogram(
                        p,
                        &[1u64; 24],
                        [2, 2, 3, 2],
                        &[1000.0, 2000.0, 3000.0],
                        None,
                    )
                },
                MultiAngleMode::Error,
                any,
                &[
                    "2 rotation angles",
                    "#430",
                    "MultiAngleMode::Sum",
                    "MultiAngleMode::SelectAngle",
                ],
            ),
            (
                "SelectAngle out of range",
                |p| {
                    create_test_histogram(
                        p,
                        &[0u64; 36],
                        [3, 2, 3, 2],
                        &[1000.0, 2000.0, 3000.0],
                        None,
                    )
                },
                MultiAngleMode::SelectAngle(3),
                any,
                &["SelectAngle(3)", "3 rotation angle"],
            ),
            (
                "zero angles, Error",
                zero_angles,
                MultiAngleMode::Error,
                any,
                &["zero rotation angles"],
            ),
            (
                "zero angles, Sum",
                zero_angles,
                MultiAngleMode::Sum,
                any,
                &["zero rotation angles"],
            ),
            (
                "zero angles, SelectAngle(0)",
                zero_angles,
                MultiAngleMode::SelectAngle(0),
                any,
                &["zero rotation angles"],
            ),
            (
                "zero-sized y",
                |p| create_test_histogram(p, &[], [1, 0, 3, 2], &[1000.0, 2000.0, 3000.0], None),
                MultiAngleMode::Error,
                any,
                &["zero-sized y axis"],
            ),
            (
                "zero-sized x",
                |p| create_test_histogram(p, &[], [1, 2, 0, 2], &[1000.0, 2000.0, 3000.0], None),
                MultiAngleMode::Error,
                any,
                &["zero-sized x axis"],
            ),
            (
                "zero-sized tof",
                |p| create_test_histogram(p, &[], [1, 2, 3, 0], &[1000.0, 2000.0, 3000.0], None),
                MultiAngleMode::Error,
                any,
                &["zero-sized tof axis"],
            ),
            (
                "decreasing TOF axis",
                |p| {
                    create_test_histogram(p, &[1, 2], [1, 1, 1, 2], &[3000.0, 2000.0, 1000.0], None)
                },
                MultiAngleMode::Error,
                any,
                &["strictly increasing"],
            ),
            (
                "zero TOF edge",
                |p| create_test_histogram(p, &[1, 2], [1, 1, 1, 2], &[0.0, 1000.0, 2000.0], None),
                MultiAngleMode::Error,
                any,
                &["finite and positive"],
            ),
            (
                // Passes a monotonicity-only check; the per-edge finiteness guard rejects it.
                "trailing +inf TOF edge",
                |p| {
                    create_test_histogram(
                        p,
                        &[1, 2],
                        [1, 1, 1, 2],
                        &[1000.0, 2000.0, f64::INFINITY],
                        None,
                    )
                },
                MultiAngleMode::Error,
                any,
                &["finite and positive"],
            ),
            (
                "5x5 dead mask on a 2x3 detector",
                |p| {
                    create_test_histogram_with_dead_mask(
                        p,
                        &[1u64; 12],
                        [1, 2, 3, 2],
                        &[1000.0, 2000.0, 3000.0],
                        &[0u8; 25],
                        [5, 5],
                    )
                },
                MultiAngleMode::Error,
                |e| matches!(e, IoError::ShapeMismatch(_)),
                &["dead-pixel mask shape"],
            ),
            (
                // Present but malformed must not be read as absent.
                "dead mask stored as a group",
                |p| {
                    create_test_histogram(
                        p,
                        &[1u64; 12],
                        [1, 2, 3, 2],
                        &[1000.0, 2000.0, 3000.0],
                        None,
                    );
                    let file = hdf5::File::append(p).expect("reopen");
                    let entry = file.group("entry").expect("entry");
                    let masks = entry.create_group("pixel_masks").expect("pixel_masks");
                    masks.create_group("dead").expect("dead-as-group");
                },
                MultiAngleMode::Error,
                |e| matches!(e, IoError::InvalidParameter(_)),
                &["dead", "not a readable dataset"],
            ),
            (
                "unknown TOF units",
                |p| {
                    create_test_histogram_with_units(
                        p,
                        &[0, 0],
                        [1, 1, 1, 2],
                        &[1.0, 2.0, 3.0],
                        Some("picoseconds"),
                    )
                },
                MultiAngleMode::Error,
                any,
                &["Unsupported NeXus TOF units", "picoseconds"],
            ),
        ];
        for (label, setup, mode, check, messages) in cases {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("bad.h5");
            setup(&path);
            let err = load_nexus_histogram_with_mode(&path, mode).unwrap_err();
            assert!(check(&err), "{label}: {err:?}");
            let msg = err.to_string();
            for message in messages {
                assert!(msg.contains(message), "{label}: {msg}");
            }
        }
    }

    /// `tof_scale_to_us` table: each recognised spelling maps to the
    /// documented multiplier.  Pure-helper test — exercises the lookup
    /// without an HDF5 file.
    #[test]
    fn test_tof_scale_to_us_table() {
        // Missing → legacy ns assumption.
        assert!((tof_scale_to_us(None).unwrap() - 1e-3).abs() < 1e-15);
        for (spelling, expected) in &[
            ("ns", 1e-3),
            ("Ns", 1e-3),
            ("NS", 1e-3),
            ("nanoseconds", 1e-3),
            ("us", 1.0),
            ("US", 1.0),
            ("microseconds", 1.0),
            ("µs", 1.0),
            ("ms", 1e3),
            ("milliseconds", 1e3),
            ("s", 1e6),
            ("seconds", 1e6),
            ("  s  ", 1e6),
        ] {
            let got = tof_scale_to_us(Some(*spelling))
                .unwrap_or_else(|e| panic!("spelling {spelling:?} unexpectedly errored: {e}"));
            assert!(
                (got - expected).abs() < 1e-15,
                "spelling {spelling:?}: expected scale {expected}, got {got}"
            );
        }
        // Unknown units must error — no silent fallback.
        for bad in &["picoseconds", "ticks", "us per channel", "", "garbage"] {
            let err = tof_scale_to_us(Some(*bad)).expect_err("unknown units must error");
            let msg = err.to_string();
            assert!(
                msg.contains("Unsupported NeXus TOF units"),
                "error for {bad:?} should mention 'Unsupported NeXus TOF units', got: {msg}"
            );
        }
    }

    /// The `units` attribute on `time_of_flight` scales the histogram axis to µs.
    #[test]
    fn test_load_nexus_histogram_units() {
        type Case<'a> = (&'a str, Option<&'a str>, &'a [f64], &'a [f64], f64);
        let cases: [Case<'_>; 4] = [
            (
                "ns",
                Some("ns"),
                &[1.0, 2.0, 3.0],
                &[0.001, 0.002, 0.003],
                1e-12,
            ),
            (
                "us passes through",
                Some("us"),
                &[1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
                &[1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
                1e-9,
            ),
            (
                "s",
                Some("s"),
                &[0.001, 0.002, 0.003],
                &[1000.0, 2000.0, 3000.0],
                1e-9,
            ),
            (
                "missing attribute keeps the legacy ns assumption",
                None,
                &[1000.0, 2000.0, 3000.0],
                &[1.0, 2.0, 3.0],
                1e-12,
            ),
        ];
        for (label, units, tof, expected, tol) in cases {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("hist.h5");
            let counts = vec![0u64; tof.len() - 1];
            create_test_histogram_with_units(&path, &counts, [1, 1, 1, tof.len() - 1], tof, units);
            let data = load_nexus_histogram(&path).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(data.tof_edges_us.len(), expected.len(), "{label}");
            for (i, (&got, &want)) in data.tof_edges_us.iter().zip(expected).enumerate() {
                assert!(
                    (got - want).abs() < tol,
                    "{label}: edge {i} = {got}, expected {want}"
                );
            }
        }
    }

    #[test]
    fn test_load_nexus_events() {
        let params = |n_bins, tof_min_us, tof_max_us, height, width| EventBinningParams {
            n_bins,
            tof_min_us,
            tof_max_us,
            height,
            width,
        };
        // (total, kept, dropped_non_finite, dropped_tof_range, dropped_spatial)
        type Stats = (usize, usize, usize, usize, usize);
        type Case<'a> = (
            &'a str,
            Vec<u64>,
            Vec<f64>,
            Vec<f64>,
            Option<f64>,
            EventBinningParams,
            Vec<([usize; 3], f64)>,
            f64,
            Stats,
        );
        let cases: [Case<'_>; 4] = [
            (
                // Bin 0 [1000, 2000) µs holds 1500 and 1800; bin 1 holds 2500.
                "three events at pixel (0, 1)",
                vec![1_500_000, 2_500_000, 1_800_000],
                vec![1.0, 1.0, 1.0],
                vec![0.0, 0.0, 0.0],
                Some(25.0),
                params(2, 1000.0, 3000.0, 2, 3),
                vec![([0, 0, 1], 2.0), ([1, 0, 1], 1.0)],
                3.0,
                (3, 3, 0, 0, 0),
            ),
            (
                "one below tof_min, one with x out of bounds",
                vec![1_500_000, 500_000, 1_500_000],
                vec![0.0, 0.0, 5.0],
                vec![0.0, 0.0, 0.0],
                None,
                params(2, 1000.0, 3000.0, 2, 3),
                vec![([0, 0, 0], 1.0)],
                1.0,
                (3, 1, 0, 1, 1),
            ),
            (
                "no events",
                vec![],
                vec![],
                vec![],
                None,
                params(10, 1000.0, 20000.0, 4, 4),
                vec![],
                0.0,
                (0, 0, 0, 0, 0),
            ),
            (
                "NaN x and Inf y are dropped",
                vec![1_500_000, 1_500_000, 1_500_000, 2_500_000],
                vec![0.0, f64::NAN, 0.0, 1.0],
                vec![0.0, 0.0, f64::INFINITY, 0.0],
                None,
                params(2, 1000.0, 3000.0, 2, 3),
                vec![],
                2.0,
                (4, 2, 2, 0, 0),
            ),
        ];
        for (label, tof, x, y, flight_path, params, probes, total, stats) in cases {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("events.h5");
            create_test_events(&path, &tof, &x, &y, flight_path);
            let data = load_nexus_events(&path, &params).unwrap();
            assert_eq!(
                data.counts.shape(),
                &[params.n_bins, params.height, params.width],
                "{label}"
            );
            assert_eq!(data.tof_edges_us.len(), params.n_bins + 1, "{label}");
            assert_eq!(data.flight_path_m, flight_path, "{label}");
            for (ix, want) in probes {
                assert_eq!(data.counts[ix], want, "{label}: {ix:?}");
            }
            assert_eq!(data.counts.iter().sum::<f64>(), total, "{label}");
            let s = data
                .event_stats
                .as_ref()
                .expect("event_stats should be Some");
            let got = (
                s.total,
                s.kept,
                s.dropped_non_finite,
                s.dropped_tof_range,
                s.dropped_spatial,
            );
            assert_eq!(got, stats, "{label}");
        }
    }

    /// Event TOFs follow the `units` attribute; unknown units are an error.
    #[test]
    fn test_load_nexus_events_units() {
        let params = EventBinningParams {
            n_bins: 2,
            tof_min_us: 1000.0,
            tof_max_us: 3000.0,
            height: 2,
            width: 3,
        };
        let x = vec![1.0, 1.0, 1.0];
        let y = vec![0.0, 0.0, 0.0];
        for (units, tof) in [
            ("us", vec![1500u64, 2500, 1800]),
            ("ns", vec![1_500_000u64, 2_500_000, 1_800_000]),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("events.h5");
            create_test_events_with_units(&path, &tof, &x, &y, Some(units));
            let data = load_nexus_events(&path, &params).expect(units);
            assert_eq!(data.counts[[0, 0, 1]], 2.0, "{units}");
            assert_eq!(data.counts[[1, 0, 1]], 1.0, "{units}");
            let stats = data.event_stats.as_ref().expect("event stats");
            assert_eq!(stats.kept, 3, "{units}");
            assert_eq!(stats.dropped_tof_range, 0, "{units}");
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events_units_bad.h5");
        create_test_events_with_units(&path, &[1_500_000], &[0.0], &[0.0], Some("clock-ticks"));
        let err = load_nexus_events(&path, &params).expect_err("unknown units must error");
        let msg = err.to_string();
        assert!(
            msg.contains("Unsupported NeXus TOF units") && msg.contains("clock-ticks"),
            "error should name the offending value, got: {msg}"
        );
    }

    #[test]
    fn test_list_hdf5_tree() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tree.h5");

        // Create a file with nested groups and a dataset
        {
            let file = hdf5::File::create(&path).expect("create file");
            let g1 = file.create_group("entry").expect("create entry");
            let g2 = g1.create_group("histogram").expect("create histogram");
            g2.new_dataset::<f64>()
                .shape([3])
                .create("data")
                .expect("create data")
                .write_raw(&[1.0, 2.0, 3.0])
                .expect("write data");
        }

        let tree = list_hdf5_tree(&path, 10).unwrap();
        assert!(!tree.is_empty());

        // Check that we find the expected paths
        let paths: Vec<&str> = tree.iter().map(|e| e.path.as_str()).collect();
        assert!(paths.contains(&"/entry"));
        assert!(paths.contains(&"/entry/histogram"));
        assert!(paths.contains(&"/entry/histogram/data"));

        // The dataset should have a shape
        let data_entry = tree
            .iter()
            .find(|e| e.path == "/entry/histogram/data")
            .unwrap();
        assert!(data_entry.shape.is_some());
    }
}

// ---------------------------------------------------------------------------
// NXevent_data bank spectra with wall-clock interval filtering
// ---------------------------------------------------------------------------

/// TOF binning parameters for a 1-D NXevent_data bank spectrum.
///
/// NXevent_data banks (facility NeXus convention: `/entry/<bank>/` with
/// `event_time_offset`, `event_index`, `event_time_zero`) have no per-event
/// pixel coordinates in the general case (monitors never do), so the result
/// is a 1-D TOF spectrum, not a `(tof, y, x)` cube.
#[derive(Debug, Clone, Copy)]
pub struct BankBinningParams {
    /// Number of TOF bins.
    pub n_bins: usize,
    /// Minimum TOF in microseconds (inclusive).
    pub tof_min_us: f64,
    /// Maximum TOF in microseconds (exclusive).
    pub tof_max_us: f64,
}

/// Result of [`load_nexus_bank_spectrum`]: a 1-D TOF spectrum plus pulse and
/// event retention statistics.
///
/// The drop counters (`dropped_tof_range`, `dropped_non_finite`) cover only
/// events belonging to **kept** pulses; events on pulses excluded by
/// `keep_intervals` are accounted for as `events_total - events_kept -
/// dropped_tof_range - dropped_non_finite` and are not itemised.
#[derive(Debug, Clone)]
pub struct BankSpectrum {
    /// TOF bin edges in microseconds (`n_bins + 1` values, linear grid).
    pub tof_edges_us: Vec<f64>,
    /// Histogrammed event counts per TOF bin (`n_bins` values).
    pub counts: Vec<u64>,
    /// Total number of pulses recorded in the bank.
    pub pulses_total: usize,
    /// Pulses whose `event_time_zero` fell inside `keep_intervals`
    /// (equals `pulses_total` when no filter was given).
    pub pulses_kept: usize,
    /// Total number of events recorded in the bank.
    pub events_total: usize,
    /// Events on kept pulses that landed inside the TOF window.
    pub events_kept: usize,
    /// Events on kept pulses dropped for TOF outside `[tof_min_us, tof_max_us)`.
    pub dropped_tof_range: usize,
    /// Events on kept pulses dropped for non-finite TOF.
    pub dropped_non_finite: usize,
    /// ISO-8601 `offset` attribute of `event_time_zero`, when recorded —
    /// the absolute wall-clock epoch that pulse times are relative to.
    /// Compare with [`crate::runlog::RunLog::offset_iso`] to confirm that
    /// interval and pulse clocks share a zero point (at SNS both are
    /// seconds since run start and the attributes match exactly).
    pub pulse_time_offset_iso: Option<String>,
}

/// Load one NXevent_data bank (e.g. a beam monitor) as a 1-D TOF spectrum,
/// optionally keeping only pulses inside wall-clock `keep_intervals`
///.
///
/// Reads `/entry/<bank>/{event_time_offset, event_index, event_time_zero}`:
///
/// - `event_time_offset` — TOF per event; its `units` attribute is
///   **required** on this path (facility files always write it; refusing to
///   guess closes the silent-rescale class). Recognised values are
///   the module-level table (ns/us/ms/s), scaled to canonical µs.
/// - `event_index` — cumulative first-event index per pulse (validated
///   non-decreasing, last entry ≤ total events).  Events of pulse `p` are
///   `event_index[p] .. event_index[p+1]` (last pulse runs to the end).
/// - `event_time_zero` — pulse wall-clock times; its `units` attribute is
///   also required (NXevent_data specifies no default; SNS writes
///   `"second"`), accepted via the same table and rescaled to seconds.
///
/// `keep_intervals` are `(t_start, t_end)` pairs in seconds on the same
/// clock as `event_time_zero` (at SNS: seconds since run start — the same
/// clock as `/entry/DASlogs/<pv>/time`, so lists from
/// [`crate::runlog::intervals_where`] /
/// [`crate::runlog::intervals_intersect`] apply directly).  Pulse `p` is
/// kept iff `t_start <= event_time_zero[p] < t_end` for some interval;
/// the list may be unsorted/overlapping (it is normalised internally), but
/// every pair must be finite with `t_end > t_start`.
///
/// **Empty-bank grace **: a bank with zero events (the normal
/// state of every imaging-detector bank on VENUS, where tpx1 is frame-mode)
/// loads to an all-zero spectrum with correct pulse statistics — it never
/// errors.
pub fn load_nexus_bank_spectrum(
    path: &Path,
    bank: &str,
    params: &BankBinningParams,
    keep_intervals: Option<&[(f64, f64)]>,
) -> Result<BankSpectrum, IoError> {
    if params.n_bins == 0 {
        return Err(IoError::InvalidParameter("n_bins must be positive".into()));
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
    // Normalise the keep-list once: validate pairs, sort, merge overlaps.
    let intervals: Option<Vec<(f64, f64)>> = match keep_intervals {
        None => None,
        Some(raw) => Some(crate::runlog::normalize_intervals(raw)?),
    };

    let file = hdf5::File::open(path).map_err(|e| {
        IoError::FileNotFound(
            path.display().to_string(),
            std::io::Error::other(e.to_string()),
        )
    })?;
    let group = file
        .group(&format!("entry/{bank}"))
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry/{bank} group: {e}")))?;

    let etz_ds = group.dataset("event_time_zero").map_err(|e| {
        IoError::InvalidParameter(format!("Missing /entry/{bank}/event_time_zero: {e}"))
    })?;
    // NXevent_data gives only the unit category (NX_TIME) and no default;
    // surveyed SNS files write units="second".
    let etz_to_s = match read_string_attr(&etz_ds, "units")? {
        None => {
            return Err(IoError::InvalidParameter(format!(
                "/entry/{bank}/event_time_zero has no units attribute; refusing to \
                 guess a time scale (issues #554/#637)"
            )));
        }
        Some(u) => tof_scale_to_us(Some(&u))? * 1e-6,
    };
    let event_time_zero: Vec<f64> = etz_ds
        .read_1d::<f64>()
        .map_err(|e| IoError::Hdf5Error(format!("Failed to read {bank}/event_time_zero: {e}")))?
        .to_vec()
        .into_iter()
        .map(|t| t * etz_to_s)
        .collect();
    // A pulse with a non-finite time matches no keep-interval, so its
    // events would leave the counts without being tallied.
    if let Some(i) = event_time_zero.iter().position(|t| !t.is_finite()) {
        return Err(IoError::InvalidParameter(format!(
            "{bank}/event_time_zero[{i}] is not finite ({}); corrupt pulse \
             times would silently exclude events from the accounting",
            event_time_zero[i]
        )));
    }
    let pulse_time_offset_iso = read_string_attr(&etz_ds, "offset")?;

    let event_index: Vec<u64> = group
        .dataset("event_index")
        .map_err(|e| IoError::InvalidParameter(format!("Missing /entry/{bank}/event_index: {e}")))?
        .read_1d::<u64>()
        .map_err(|e| IoError::Hdf5Error(format!("Failed to read {bank}/event_index: {e}")))?
        .to_vec();
    if event_index.len() != event_time_zero.len() {
        return Err(IoError::ShapeMismatch(format!(
            "{bank}: event_index has {} entries but event_time_zero has {}",
            event_index.len(),
            event_time_zero.len()
        )));
    }
    if event_index.windows(2).any(|w| w[1] < w[0]) {
        return Err(IoError::InvalidParameter(format!(
            "{bank}/event_index must be non-decreasing (cumulative first-event index per pulse)"
        )));
    }

    let eto_ds = group.dataset("event_time_offset").map_err(|e| {
        IoError::InvalidParameter(format!("Missing /entry/{bank}/event_time_offset: {e}"))
    })?;
    let tof_scale = match read_string_attr(&eto_ds, "units")? {
        Some(u) => tof_scale_to_us(Some(&u))?,
        None => {
            return Err(IoError::InvalidParameter(format!(
                "/entry/{bank}/event_time_offset has no units attribute; NXevent_data \
                 producers declare TOF units explicitly and this loader refuses to \
                 guess a scale factor (issues #554/#637)"
            )));
        }
    };
    let tof_raw: Vec<f64> = eto_ds
        .read_1d::<f64>()
        .map_err(|e| IoError::Hdf5Error(format!("Failed to read {bank}/event_time_offset: {e}")))?
        .to_vec();
    let events_total = tof_raw.len();
    if let Some(&last) = event_index.last()
        && last as usize > events_total
    {
        return Err(IoError::InvalidParameter(format!(
            "{bank}/event_index last entry ({last}) exceeds total event count ({events_total})"
        )));
    }
    // Every event belongs to a pulse slice or a drop counter; events
    // before the first pulse or after the last would go untallied.
    match event_index.first() {
        Some(&first) if first != 0 => {
            return Err(IoError::InvalidParameter(format!(
                "{bank}/event_index first entry ({first}) must be 0: {first} event(s) \
                 precede the first pulse and would be silently dropped"
            )));
        }
        None if events_total > 0 => {
            return Err(IoError::InvalidParameter(format!(
                "{bank} has {events_total} events but no pulses (empty event_index)"
            )));
        }
        _ => {}
    }

    let pulses_total = event_time_zero.len();
    let bin_w = (params.tof_max_us - params.tof_min_us) / params.n_bins as f64;
    let keep_pulse = |t: f64| -> bool {
        // Normalise -0.0 to +0.0: membership is defined numerically, but
        // total_cmp (needed for NaN robustness) orders -0.0 below +0.0.
        let t = if t == 0.0 { 0.0 } else { t };
        match &intervals {
            None => true,
            Some(iv) => match iv.binary_search_by(|&(a, _)| a.total_cmp(&t)) {
                Ok(i) => t < iv[i].1,
                Err(0) => false,
                Err(i) => t < iv[i - 1].1,
            },
        }
    };

    let mut counts = vec![0u64; params.n_bins];
    let mut pulses_kept = 0usize;
    let mut events_kept = 0usize;
    let mut dropped_tof_range = 0usize;
    let mut dropped_non_finite = 0usize;
    for p in 0..pulses_total {
        if !keep_pulse(event_time_zero[p]) {
            continue;
        }
        pulses_kept += 1;
        let e0 = event_index[p] as usize;
        let e1 = if p + 1 < pulses_total {
            event_index[p + 1] as usize
        } else {
            events_total
        };
        for &raw in &tof_raw[e0..e1] {
            let tof = raw * tof_scale;
            if !tof.is_finite() {
                dropped_non_finite += 1;
                continue;
            }
            if tof < params.tof_min_us || tof >= params.tof_max_us {
                dropped_tof_range += 1;
                continue;
            }
            // Guard the floating-point upper edge: tof < max is checked, but
            // (tof - min) / bin_w can still round up to n_bins.
            let bin = (((tof - params.tof_min_us) / bin_w) as usize).min(params.n_bins - 1);
            counts[bin] += 1;
            events_kept += 1;
        }
    }
    let tof_edges_us = (0..=params.n_bins)
        .map(|i| params.tof_min_us + i as f64 * bin_w)
        .collect();
    Ok(BankSpectrum {
        tof_edges_us,
        counts,
        pulses_total,
        pulses_kept,
        events_total,
        events_kept,
        dropped_tof_range,
        dropped_non_finite,
        pulse_time_offset_iso,
    })
}

#[cfg(test)]
mod bank_tests {
    use super::*;

    /// Write a synthetic NXevent_data bank: per-pulse wall times (s) and
    /// per-pulse event TOF lists (µs, stored in the given units).
    fn create_test_bank(
        path: &Path,
        bank: &str,
        pulse_times_s: &[f64],
        events_per_pulse: &[Vec<f64>],
        tof_units: Option<&str>,
        tof_store_scale: f64,
    ) {
        assert_eq!(pulse_times_s.len(), events_per_pulse.len());
        let file = hdf5::File::create(path).expect("create test file");
        let entry = if let Ok(g) = file.group("entry") {
            g
        } else {
            file.create_group("entry").expect("create entry")
        };
        let g = entry.create_group(bank).expect("create bank");
        let mut index: Vec<u64> = Vec::new();
        let mut tofs: Vec<f64> = Vec::new();
        for evs in events_per_pulse {
            index.push(tofs.len() as u64);
            tofs.extend(evs.iter().map(|t| t * tof_store_scale));
        }
        let etz = g
            .new_dataset_builder()
            .with_data(pulse_times_s)
            .create("event_time_zero")
            .expect("etz");
        etz.new_attr::<hdf5::types::VarLenUnicode>()
            .create("units")
            .expect("attr")
            .write_scalar(&"second".parse::<hdf5::types::VarLenUnicode>().unwrap())
            .expect("write");
        etz.new_attr::<hdf5::types::VarLenUnicode>()
            .create("offset")
            .expect("attr")
            .write_scalar(
                &"2026-06-22T19:01:07.183368667-04:00"
                    .parse::<hdf5::types::VarLenUnicode>()
                    .unwrap(),
            )
            .expect("write");
        g.new_dataset_builder()
            .with_data(&index)
            .create("event_index")
            .expect("ei");
        let eto = g
            .new_dataset_builder()
            .with_data(&tofs)
            .create("event_time_offset")
            .expect("eto");
        if let Some(u) = tof_units {
            eto.new_attr::<hdf5::types::VarLenUnicode>()
                .create("units")
                .expect("attr")
                .write_scalar(&u.parse::<hdf5::types::VarLenUnicode>().unwrap())
                .expect("write");
        }
    }

    fn params(n_bins: usize, lo: f64, hi: f64) -> BankBinningParams {
        BankBinningParams {
            n_bins,
            tof_min_us: lo,
            tof_max_us: hi,
        }
    }

    #[test]
    fn bank_spectrum_counts_all_events_in_any_tof_encoding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bank.h5");
        create_test_bank(
            &path,
            "monitor1",
            &[0.0, 1.0, 2.0],
            &[vec![100.0, 900.0], vec![500.0], vec![100.0, 500.0, 900.0]],
            Some("microsecond"),
            1.0,
        );
        let s = load_nexus_bank_spectrum(&path, "monitor1", &params(2, 0.0, 1000.0), None)
            .expect("load");
        assert_eq!(s.pulses_total, 3);
        assert_eq!(s.pulses_kept, 3);
        assert_eq!(s.events_total, 6);
        assert_eq!(s.events_kept, 6);
        assert_eq!(s.counts, vec![2, 4]); // [0,500): the two 100s; [500,1000): 500,500,900,900
        assert_eq!(s.tof_edges_us, vec![0.0, 500.0, 1000.0]);
        assert!(s.pulse_time_offset_iso.unwrap().starts_with("2026-06-22"));

        // Nanosecond storage scales to the same µs spectrum.
        let p_ns = dir.path().join("ns.h5");
        create_test_bank(&p_ns, "m", &[0.0], &[vec![250.0, 750.0]], Some("ns"), 1e3);
        let s = load_nexus_bank_spectrum(&p_ns, "m", &params(2, 0.0, 1000.0), None).unwrap();
        assert_eq!(s.counts, vec![1, 1], "ns units");

        // SNS/ADARA files store attributes as fixed-length ASCII.
        let path = dir.path().join("fixed.h5");
        create_test_bank(&path, "m", &[0.0], &[vec![250.0, 750.0]], None, 1.0);
        {
            let file = hdf5::File::open_rw(&path).expect("reopen");
            let eto = file.dataset("entry/m/event_time_offset").expect("eto");
            let units = hdf5::types::FixedAscii::<16>::from_ascii(b"microsecond").unwrap();
            eto.new_attr::<hdf5::types::FixedAscii<16>>()
                .create("units")
                .expect("attr")
                .write_scalar(&units)
                .expect("write");
        }
        let s = load_nexus_bank_spectrum(&path, "m", &params(2, 0.0, 1000.0), None)
            .expect("fixed-ascii units must parse");
        assert_eq!(s.counts, vec![1, 1], "fixed-length ASCII units");
    }

    #[test]
    fn interval_filter_keeps_only_matching_pulses_with_boundary_semantics() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bank.h5");
        // Pulses at t = 0, 10, 20, 30 s with 1, 2, 4, 8 events.
        create_test_bank(
            &path,
            "monitor1",
            &[0.0, 10.0, 20.0, 30.0],
            &[vec![50.0], vec![50.0; 2], vec![50.0; 4], vec![50.0; 8]],
            Some("microsecond"),
            1.0,
        );
        // Half-open [10, 30): keeps pulses at 10 and 20, not 0 and not 30.
        let s = load_nexus_bank_spectrum(
            &path,
            "monitor1",
            &params(1, 0.0, 100.0),
            Some(&[(10.0, 30.0)]),
        )
        .expect("load");
        assert_eq!(s.pulses_kept, 2);
        assert_eq!(s.events_kept, 6);
        assert_eq!(s.counts, vec![6]);
        // Unsorted, overlapping intervals normalise to the same union.
        let s2 = load_nexus_bank_spectrum(
            &path,
            "monitor1",
            &params(1, 0.0, 100.0),
            Some(&[(15.0, 30.0), (10.0, 20.0)]),
        )
        .expect("load");
        assert_eq!(s2.events_kept, 6);
        // Empty keep-list keeps nothing.
        let s3 = load_nexus_bank_spectrum(&path, "monitor1", &params(1, 0.0, 100.0), Some(&[]))
            .expect("load");
        assert_eq!((s3.pulses_kept, s3.events_kept), (0, 0));
        assert_eq!(s3.counts, vec![0]);

        // VENUS frame-mode banks record pulses but zero events; they must load.
        let path = dir.path().join("empty.h5");
        create_test_bank(
            &path,
            "bank100_events",
            &[0.0, 1.0, 2.0],
            &[vec![], vec![], vec![]],
            Some("microsecond"),
            1.0,
        );
        let s = load_nexus_bank_spectrum(
            &path,
            "bank100_events",
            &params(4, 0.0, 1000.0),
            Some(&[(0.5, 2.5)]),
        )
        .expect("empty bank must load");
        assert_eq!(s.pulses_total, 3);
        assert_eq!(s.pulses_kept, 2);
        assert_eq!(s.events_total, 0);
        assert_eq!(s.counts, vec![0, 0, 0, 0]);
    }

    #[test]
    fn bank_spectrum_rejects_malformed_inputs() {
        type Setup = fn(&Path);
        type Case<'a> = (
            &'a str,
            Setup,
            &'a str,
            BankBinningParams,
            Option<&'a [(f64, f64)]>,
            &'a str,
        );
        let two_pulses: Setup = |p| {
            create_test_bank(
                p,
                "m",
                &[0.0, 1.0],
                &[vec![1.0], vec![2.0]],
                Some("us"),
                1.0,
            )
        };
        let cases: [Case<'_>; 9] = [
            (
                "missing TOF units attribute",
                |p| create_test_bank(p, "m", &[0.0], &[vec![250.0]], None, 1.0),
                "m",
                params(2, 0.0, 1000.0),
                None,
                "units",
            ),
            (
                // A NaN pulse time matches no interval, so its events would vanish.
                "non-finite pulse time",
                |p| {
                    let events = [vec![100.0], vec![200.0]];
                    create_test_bank(p, "m", &[0.0, f64::NAN], &events, Some("us"), 1.0)
                },
                "m",
                params(1, 0.0, 1000.0),
                None,
                "not finite",
            ),
            (
                // event_index[0] != 0: events before the first pulse belong to no pulse.
                "orphan head events",
                |p| {
                    create_test_bank(p, "m", &[0.0], &[vec![100.0, 200.0]], Some("us"), 1.0);
                    let file = hdf5::File::open_rw(p).expect("reopen");
                    let ei = file.dataset("entry/m/event_index").expect("ei");
                    ei.write(&ndarray::arr1(&[1u64])).expect("overwrite");
                },
                "m",
                params(1, 0.0, 1000.0),
                None,
                "precede the first pulse",
            ),
            (
                "empty interval",
                two_pulses,
                "m",
                params(1, 0.0, 10.0),
                Some(&[(5.0, 5.0)]),
                "",
            ),
            (
                "reversed interval",
                two_pulses,
                "m",
                params(1, 0.0, 10.0),
                Some(&[(5.0, 1.0)]),
                "",
            ),
            (
                "NaN interval",
                two_pulses,
                "m",
                params(1, 0.0, 10.0),
                Some(&[(f64::NAN, 1.0)]),
                "",
            ),
            ("zero bins", two_pulses, "m", params(0, 0.0, 10.0), None, ""),
            (
                "empty TOF window",
                two_pulses,
                "m",
                params(1, 10.0, 10.0),
                None,
                "",
            ),
            (
                "missing bank",
                two_pulses,
                "nope",
                params(1, 0.0, 10.0),
                None,
                "",
            ),
        ];
        for (label, setup, bank, binning, keep, message) in cases {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("bank.h5");
            setup(&path);
            let err = load_nexus_bank_spectrum(&path, bank, &binning, keep).unwrap_err();
            assert!(err.to_string().contains(message), "{label}: {err}");
        }
    }
}
