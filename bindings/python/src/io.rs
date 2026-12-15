use numpy::PyUntypedArrayMethods;

pyo3::create_exception!(nereids, EdgeMismatchError, pyo3::exceptions::PyValueError);
use nereids_io::reduce::{self as norm, NormalizationParams};
use nereids_io::tof::BeamlineParams;
use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
type CubePair<'py> = (Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>);

fn parse_pixel_policy(policy: &str) -> PyResult<nereids_io::tiff::PixelValuePolicy> {
    use nereids_io::tiff::PixelValuePolicy;
    match policy {
        "reject" => Ok(PixelValuePolicy::Reject),
        "clip" => Ok(PixelValuePolicy::ClipToZero),
        "allow" => Ok(PixelValuePolicy::Allow),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "invalid pixel_policy '{}': expected \"reject\", \"clip\", or \"allow\"",
            other
        ))),
    }
}

fn is_genuine_not_found(e: &nereids_io::error::IoError) -> bool {
    matches!(
        e,
        nereids_io::error::IoError::FileNotFound(_, source)
            if source.kind() == std::io::ErrorKind::NotFound
    )
}

#[pyfunction]
#[pyo3(signature = (path, pattern, sum_chunks, pixel_policy))]
fn _read_tiff<'py>(
    py: Python<'py>,
    path: &str,
    pattern: Option<&str>,
    sum_chunks: bool,
    pixel_policy: &str,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, pyo3::types::PyDict>)> {
    let options = nereids_io::tiff::TiffOptions {
        sum_chunks,
        pixel_policy: parse_pixel_policy(pixel_policy)?,
    };
    let (arr, info) = py
        .detach(|| nereids_io::tiff::load(std::path::Path::new(path), pattern, &options))
        .map_err(map_io_error)?;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("n_files", info.n_files)?;
    d.set_item("n_chunks", info.n_chunks)?;
    d.set_item("chunk_ids", info.chunk_ids)?;
    d.set_item("chunks_summed", info.chunks_summed)?;
    d.set_item("n_clipped_pixels", info.n_clipped_pixels)?;
    d.set_item("n_unrecognized_files", info.n_unrecognized_files)?;
    d.set_item("unrecognized_examples", info.unrecognized_examples)?;
    d.set_item("chunk_inconsistent", info.chunk_inconsistent)?;
    Ok((PyArray3::from_owned_array(py, arr), d))
}

/// Read frame starts in seconds and return microsecond edges with the final frame width repeated.
///
/// # Arguments
/// - `path` — Path to the ``*_Spectra.txt`` sidecar file.
/// - `n_frames` — When given, validate the edge count against the TIFF
///         stack's frame count (``n_frames + 1`` edges).
///
/// # Returns
///     1D numpy array of N+1 ascending TOF bin edges in microseconds.
///
/// # Errors
/// - `FileNotFoundError` — If the sidecar file does not exist (genuinely
///         missing — other open failures such as permission denied raise
///         ``OSError`` instead).
/// - `ValueError` — For malformed content (fewer than 2 rows, non-finite
///         or non-increasing start times, a negative first start) or an
///         edge/frame count mismatch.
/// - `IOError` — For other I/O failures (e.g. permission denied).
#[pyfunction]
#[pyo3(signature = (path, n_frames=None))]
fn read_tof_sidecar<'py>(
    py: Python<'py>,
    path: &str,
    n_frames: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let edges = nereids_io::spectrum::read(
        std::path::Path::new(path),
        nereids_io::spectrum::SpectrumFormat::FrameStartsSeconds,
        n_frames,
    )
    .map_err(map_io_error)?;
    Ok(PyArray1::from_vec(py, edges))
}

/// Normalize raw sample and open-beam data to transmission.
///
/// Computes T = (C_sample / C_ob) × (PC_ob / PC_sample) with Poisson
/// uncertainty propagation for display. Fit paired counts directly. Use
/// transmission fits for data normalized elsewhere.
///
/// # Arguments
/// - `sample` — 3D numpy array of raw sample counts (n_tof, height, width).
/// - `open_beam` — 3D numpy array of open-beam counts (same shape).
/// - `pc_sample` — Proton charge for the sample measurement.
/// - `pc_ob` — Proton charge for the open-beam measurement.
/// - `dark_current` — Optional 2D raw dark counts (height, width).
/// - `dark_scales` — Sample and open-beam exposures divided by dark exposure.
///
/// # Returns
///     Tuple of (transmission, uncertainty) as 3D numpy arrays.
#[pyfunction]
#[pyo3(signature = (sample, open_beam, pc_sample, pc_ob, dark_current=None, dark_scales=(1., 1.)),
       text_signature = "(sample, open_beam, pc_sample, pc_ob, dark_current=None, dark_scales=(1.0, 1.0))")]
fn normalize<'py>(
    py: Python<'py>,
    sample: PyReadonlyArray3<f64>,
    open_beam: PyReadonlyArray3<f64>,
    pc_sample: f64,
    pc_ob: f64,
    dark_current: Option<PyReadonlyArray2<f64>>,
    dark_scales: (f64, f64),
) -> PyResult<CubePair<'py>> {
    nereids_analysis::resolve_exposure(Some((pc_sample, pc_ob)), None)
        .map_err(super::analysis::error)?;
    let s = sample.as_array().to_owned();
    let ob = open_beam.as_array().to_owned();
    let dc = dark_current.map(|d| d.as_array().to_owned());

    let params = NormalizationParams {
        proton_charge_sample: pc_sample,
        proton_charge_ob: pc_ob,
    };

    let result = py.detach(move || {
        norm::normalize_with_dark_scales(&s, &ob, &params, dc.as_ref(), dark_scales.into())
    });
    let result = result.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;

    Ok((
        PyArray3::from_owned_array(py, result.transmission),
        PyArray3::from_owned_array(py, result.uncertainty),
    ))
}

/// Convert TOF bin edges to energy bin centers.
///
/// Returns the energy at each detector time midpoint (ascending order).
///
/// # Arguments
/// - `tof_edges` — 1D numpy array of TOF bin edges in microseconds (ascending).
/// - `flight_path_m` — Total flight path in meters.
/// - `delay_us` — Electronic/moderator delay in microseconds.
///
/// # Returns
///     1D numpy array of energy bin centers in eV (ascending).
///     Length = len(tof_edges) - 1.
#[pyfunction]
fn tof_to_energy_centers<'py>(
    py: Python<'py>,
    tof_edges: PyReadonlyArray1<f64>,
    flight_path_m: f64,
    delay_us: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let edges = tof_edges.as_slice()?;
    let params = BeamlineParams {
        flight_path_m,
        delay_us,
    };

    let centers = nereids_io::tof::tof_edges_to_energy_centers(edges, &params)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;

    Ok(PyArray1::from_owned_array(py, centers))
}

/// Find detector pixels with zero counts in every bin.
///
/// # Arguments
/// - `data` — 3D numpy array with shape ``(n_frames, height, width)``.
///         Typically an open-beam stack or raw sample stack.
///
/// # Returns
///     2D boolean numpy array with shape ``(height, width)``.
///     ``True`` marks a dead pixel.
#[pyfunction]
fn detect_dead_pixels<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<f64>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let arr = data.as_array().to_owned();
    let mask = py.detach(move || norm::detect_dead_pixels(&arr));
    Ok(PyArray2::from_owned_array(py, mask))
}

/// Detect isolated hot pixels using neighborhood and detector-wide count statistics.
///
/// The threshold uses the median absolute deviation and a Poisson noise floor.
/// # Arguments
/// - `data` — 3D numpy array of raw counts with shape
///         ``(n_frames, height, width)``.
/// - `k_mad` — Number of robust standard deviations above the median required to mark a hot pixel.
///
/// # Returns
///     2D boolean numpy array with shape ``(height, width)``.
///     ``True`` marks a hot pixel.
///
/// # Errors
/// - `ValueError` — If ``data`` contains non-finite or negative values or
///         has zero frames (``shape[0] == 0``), or ``k_mad`` is not finite
///         and positive.
#[pyfunction]
#[pyo3(signature = (data, k_mad = norm::HOT_PIXEL_K_MAD), text_signature = "(data, k_mad=6.0)")]
fn detect_hot_pixels<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<f64>,
    k_mad: f64,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let arr = data.as_array().to_owned();
    let mask = py.detach(move || norm::detect_hot_pixels(&arr, k_mad));
    let mask = mask.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray2::from_owned_array(py, mask))
}

/// Find pixels with zero counts throughout any acquisition chunk.
///
/// # Arguments
/// - `chunks` — List of 3D numpy arrays, one per acquisition chunk, each
///         with shape ``(n_frames_i, height, width)``.
///
/// # Returns
///     2D boolean numpy array with shape ``(height, width)``.
///     ``True`` marks a pixel that is all-zero in at least one chunk.
///
/// # Errors
/// - `ValueError` — If ``chunks`` is empty, any chunk has zero frames
///         (``shape[0] == 0`` — its all-zero test would vacuously mark
///         every pixel dead), any chunk contains non-finite or negative
///         values, or the spatial dimensions differ.
#[pyfunction]
fn detect_dead_pixels_chunked<'py>(
    py: Python<'py>,
    chunks: Vec<PyReadonlyArray3<f64>>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let owned: Vec<_> = chunks.iter().map(|c| c.as_array().to_owned()).collect();
    let mask = py.detach(move || norm::detect_dead_pixels_chunked(&owned));
    let mask = mask.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray2::from_owned_array(py, mask))
}

/// Combine dead and hot pixel masks from the sample and optional open beam.
///
/// # Arguments
/// - `sample` — 3D numpy array of raw counts with shape
///         ``(n_frames, height, width)``.
/// - `open_beam` — Optional 3D numpy array of raw counts with shape
///         ``(n_frames2, height, width)``.
/// - `hot_k_mad` — Number of robust standard deviations for the hot-pixel threshold.
///
/// # Returns
///     2D boolean numpy array with shape ``(height, width)``.
///     ``True`` marks a pixel to exclude.
///
/// # Errors
/// - `ValueError` — If either stack contains non-finite or negative values
///         or has zero frames (``shape[0] == 0``), the spatial dimensions
///         differ, or ``hot_k_mad`` is not finite and positive.
#[pyfunction]
#[pyo3(signature = (sample, open_beam = None, hot_k_mad = Some(norm::HOT_PIXEL_K_MAD)), text_signature = "(sample, open_beam=None, hot_k_mad=6.0)")]
fn detect_bad_pixels<'py>(
    py: Python<'py>,
    sample: PyReadonlyArray3<f64>,
    open_beam: Option<PyReadonlyArray3<f64>>,
    hot_k_mad: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let s = sample.as_array().to_owned();
    let ob = open_beam.map(|o| o.as_array().to_owned());
    let mask = py.detach(move || norm::detect_bad_pixels(&s, ob.as_ref(), hot_k_mad));
    let mask = mask.map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    Ok(PyArray2::from_owned_array(py, mask))
}

fn map_io_error(e: nereids_io::error::IoError) -> pyo3::PyErr {
    use nereids_io::error::IoError;
    match e {
        IoError::NoMatchingFiles { .. } => {
            pyo3::exceptions::PyFileNotFoundError::new_err(e.to_string())
        }
        IoError::NotADirectory(_) => pyo3::exceptions::PyNotADirectoryError::new_err(e.to_string()),
        ref err if is_genuine_not_found(err) => {
            pyo3::exceptions::PyFileNotFoundError::new_err(format!("{e}"))
        }
        IoError::MissingTimeUnits
        | IoError::InvalidParameter(..)
        | IoError::PixelMask(..)
        | IoError::ShapeMismatch(..)
        | IoError::BadPixelValue { .. }
        | IoError::DimensionMismatch { .. }
        | IoError::ChunkMismatch { .. } => pyo3::exceptions::PyValueError::new_err(format!("{e}")),
        _ => pyo3::exceptions::PyIOError::new_err(format!("{e}")),
    }
}

/// Require identical measured detector time-bin edges for both arms.
#[pyfunction]
fn require_matching_edges(sample: Vec<f64>, open_beam: Vec<f64>) -> PyResult<()> {
    nereids_io::reduce::require_matching_edges(&sample, &open_beam)
        .map_err(|e| EdgeMismatchError::new_err(e.to_string()))
}

/// Result of probing a NeXus file for available data.
#[pyclass(name = "NexusMetadata", get_all)]
struct PyNexusMetadata {
    /// Whether the file contains a pre-histogrammed dataset.
    has_histogram: bool,
    /// Whether the file contains event data.
    has_events: bool,
    /// Shape of the histogram dataset as (rotation, y, x, tof), if present.
    histogram_shape: Option<[usize; 4]>,
    /// Number of neutron events, if present.
    n_events: Option<usize>,
    /// Flight path in metres from file metadata, if present.
    flight_path_m: Option<f64>,
    /// TOF offset in nanoseconds, if present.
    tof_offset_ns: Option<f64>,
}

#[pymethods]
impl PyNexusMetadata {
    fn __repr__(&self) -> String {
        format!(
            "NexusMetadata(histogram={}, events={}, n_events={:?}, flight_path={:?})",
            self.has_histogram, self.has_events, self.n_events, self.flight_path_m,
        )
    }
}

/// Result of loading NeXus histogram or event data.
#[pyclass(name = "NexusData", get_all)]
struct PyNexusData {
    time_unit: &'static str,
    applied_offset_us: Option<f64>,
    /// 3D counts array with shape (n_tof, height, width).
    counts: Py<PyArray3<f64>>,
    /// Measured TOF bin edges in microseconds when present.
    tof_edges_us: Option<Py<PyArray1<f64>>>,
    /// Measured TOF bin centers in microseconds when present.
    tof_centers_us: Option<Py<PyArray1<f64>>>,
    /// Time-axis representation, either edges or centers.
    tof_axis_kind: &'static str,
    /// Flight path in metres from file metadata, if present.
    flight_path_m: Option<f64>,
    /// Detector mask with true for dead pixels.
    dead_pixels: Option<Py<PyArray2<bool>>>,
    /// Number of rotation angles summed (1 for single-angle data).
    n_rotation_angles: usize,
    /// Total events before filtering (event data only).
    event_total: Option<usize>,
    /// Events kept after filtering (event data only).
    event_kept: Option<usize>,
}

#[pymethods]
impl PyNexusData {
    fn __repr__(&self, py: Python<'_>) -> String {
        let shape = self.counts.bind(py).shape();
        format!(
            "NexusData(shape=({}, {}, {}), tof_bins={}, flight_path={:?})",
            shape[0], shape[1], shape[2], shape[0], self.flight_path_m,
        )
    }
}

/// Probe a NeXus/HDF5 file for available data without loading it.
///
/// Returns metadata about what the file contains (histogram, events,
/// flight path, etc.) without reading the full dataset.
///
/// # Arguments
/// - `path` — Path to the NeXus/HDF5 file.
///
/// # Returns
///     NexusMetadata with has_histogram, has_events, n_events, etc.
#[pyfunction]
fn probe_nexus(py: Python<'_>, path: &str) -> PyResult<PyNexusMetadata> {
    let meta = py
        .detach(|| nereids_io::nexus::probe_nexus(std::path::Path::new(path)))
        .map_err(map_io_error)?;
    Ok(PyNexusMetadata {
        has_histogram: meta.has_histogram,
        has_events: meta.has_events,
        histogram_shape: meta.histogram_shape,
        n_events: meta.n_events,
        flight_path_m: meta.flight_path_m,
        tof_offset_ns: meta.tof_offset_ns,
    })
}

/// DASlogs-based run-health summary.
#[pyclass(name = "RunHealth", get_all)]
struct PyRunHealth {
    /// Time-weighted fraction of the run spent paused, if the pause PV
    /// is present.
    pause_fraction: Option<f64>,
    /// Time-weighted fraction of the run below the beam-power threshold.
    beam_dip_fraction: Option<f64>,
    /// Sample median of the power PV entries (not time-weighted), if
    /// present.
    median_power: Option<f64>,
    /// Run duration in seconds (`/entry/duration`, or the latest log
    /// timestamp as a lower bound), if determinable.
    duration_s: Option<f64>,
    /// Number of pause-PV log entries read (0 when absent).
    n_pause_entries: usize,
    /// Number of power-PV log entries read (0 when absent).
    n_power_entries: usize,
}

#[pymethods]
impl PyRunHealth {
    fn __repr__(&self) -> String {
        format!(
            "RunHealth(pause_fraction={:?}, beam_dip_fraction={:?}, median_power={:?}, duration_s={:?})",
            self.pause_fraction, self.beam_dip_fraction, self.median_power, self.duration_s,
        )
    }
}

/// Summarize pause and beam-power logs from a NeXus acquisition.
///
/// # Arguments
/// - `path` — Path to the NeXus/HDF5 file.
/// - `pause_pv` — DASlogs PV nonzero while the DAQ is paused
///         (SNS default ``"pause"``).
/// - `power_pv` — DASlogs PV proxying beam power (SNS default
///         ``"proton_charge"``).  Other facilities pass their own names.
/// - `power_dip_fraction` — Beam-dip threshold as a fraction of the
///         median power (default 0.5 — between nominal source jitter
///         and true beam-off dips).
///
/// # Returns
///     RunHealth with pause_fraction, beam_dip_fraction, median_power,
///     duration_s, n_pause_entries, n_power_entries.
///
/// # Errors
/// - `ValueError` — For a present-but-malformed PV (length mismatch,
///         non-finite entries, negative power values, decreasing
///         timestamps), a non-positive run window, or an invalid
///         power_dip_fraction.
/// - `IOError` — If the file is missing/unreadable or /entry is absent
///         (HDF5 access failures).
#[pyfunction]
#[pyo3(signature = (path, pause_pv="pause", power_pv="proton_charge", power_dip_fraction=nereids_io::daslogs::DEFAULT_POWER_DIP_FRACTION), text_signature = "(path, pause_pv='pause', power_pv='proton_charge', power_dip_fraction=0.5)")]
fn run_health(
    path: &str,
    pause_pv: &str,
    power_pv: &str,
    power_dip_fraction: f64,
) -> PyResult<PyRunHealth> {
    let options = nereids_io::daslogs::RunHealthOptions {
        pause_pv: pause_pv.to_string(),
        power_pv: power_pv.to_string(),
        power_dip_fraction,
    };
    let health: nereids_io::daslogs::RunHealth =
        nereids_io::daslogs::run_health(std::path::Path::new(path), &options)
            .map_err(map_io_error)?;
    Ok(PyRunHealth {
        pause_fraction: health.pause_fraction,
        beam_dip_fraction: health.beam_dip_fraction,
        median_power: health.median_power,
        duration_s: health.duration_s,
        n_pause_entries: health.n_pause_entries,
        n_power_entries: health.n_power_entries,
    })
}

/// Load detector histograms and measured time-bin edges from NeXus.
///
/// # Arguments
/// - `path` — Path to the NeXus/HDF5 file.
/// - `multi_angle_mode` — "error" rejects multiple angles, "sum" integrates them, and "select" reads the chosen angle.
/// - `angle_index` — index of the rotation angle to extract when
///         ``multi_angle_mode="select"``.  Ignored otherwise.
/// - `tof_unit` — Time unit for an unlabelled axis (ns, us, ms or s).
///
/// # Returns
///     NexusData with counts, tof_edges_us, flight_path_m, dead_pixels.
#[pyfunction]
#[pyo3(signature = (path, multi_angle_mode="error", angle_index=0, *, tof_unit=None))]
fn load_nexus_histogram(
    py: Python<'_>,
    path: &str,
    multi_angle_mode: &str,
    angle_index: usize,
    tof_unit: Option<&str>,
) -> PyResult<PyNexusData> {
    use nereids_io::nexus::MultiAngleMode;
    let mode = match multi_angle_mode {
        "error" => MultiAngleMode::Error,
        "sum" => MultiAngleMode::Sum,
        "select" => MultiAngleMode::SelectAngle(angle_index),
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "multi_angle_mode must be 'error', 'sum', or 'select', got {other:?}"
            )));
        }
    };
    let data = py
        .detach(|| {
            nereids_io::nexus::load_histogram_with_unit(std::path::Path::new(path), mode, tof_unit)
        })
        .map_err(map_io_error)?;
    Ok(nexus_data_to_py(py, data))
}

/// Load event data from a NeXus/HDF5 file, histogramming into TOF bins.
///
/// Reads `/entry/neutrons/event_time_offset`, `/x`, `/y` and bins
/// events into a linear TOF grid with the specified parameters.
///
/// # Arguments
/// - `path` — Path to the NeXus/HDF5 file.
/// - `n_bins` — Number of TOF bins.
/// - `tof_min_us` — Minimum TOF in microseconds.
/// - `tof_max_us` — Maximum TOF in microseconds.
/// - `height` — Detector height in pixels.
/// - `width` — Detector width in pixels.
/// - `tof_unit` — Time unit for unlabelled events (ns, us, ms or s).
///
/// # Returns
///     NexusData with counts, tof_edges_us, flight_path_m, and event stats.
#[pyfunction]
#[pyo3(signature = (path, n_bins, tof_min_us, tof_max_us, height, width, *, tof_unit=None))]
fn load_nexus_events(
    path: &Bound<'_, pyo3::types::PyString>,
    n_bins: usize,
    tof_min_us: f64,
    tof_max_us: f64,
    height: usize,
    width: usize,
    tof_unit: Option<&str>,
) -> PyResult<PyNexusData> {
    let py = path.py();
    let path = path.extract::<&str>()?;
    let params = nereids_io::nexus::EventBinningParams {
        n_bins,
        tof_min_us,
        tof_max_us,
        height,
        width,
    };
    let data = py
        .detach(|| {
            nereids_io::nexus::load_nexus_events_with_unit(
                std::path::Path::new(path),
                &params,
                tof_unit,
            )
        })
        .map_err(map_io_error)?;
    Ok(nexus_data_to_py(py, data))
}

/// Transition log for a slow-control PV at `/entry/DASlogs/<pv>`.
#[pyclass(name = "RunLog", get_all)]
struct PyRunLog {
    /// Transition times in seconds relative to run start (ascending).
    times: Py<PyArray1<f64>>,
    /// Value taking effect at the matching `times` entry.
    values: Py<PyArray1<f64>>,
    /// Total run duration in seconds (`/entry/duration`).
    duration_s: f64,
    /// ISO-8601 epoch of the time axis when recorded.
    offset_iso: Option<String>,
    /// Number of dropped records with backward timestamps or subnormal values.
    n_dropped_corrupt: usize,
}

#[pymethods]
impl PyRunLog {
    fn __repr__(&self, py: Python<'_>) -> String {
        let offset = match &self.offset_iso {
            Some(o) => format!("{o:?}"),
            None => "None".to_string(),
        };
        format!(
            "RunLog(n_entries={}, duration_s={}, offset={}, n_dropped_corrupt={})",
            self.times.bind(py).len(),
            self.duration_s,
            offset,
            self.n_dropped_corrupt,
        )
    }
}

/// Read a DASlogs process variable as a transition log.
///
/// Each value holds until the next entry or the end of the run.
///
/// # Arguments
/// - `path` — Path to the NeXus/HDF5 file.
/// - `pv` — PV name under `/entry/DASlogs/` (e.g. "pause",
///         "BL10:Det:rtdl:BeamPowerAvg").
///
/// # Returns
///     RunLog with times (s, relative to run start), values, duration_s,
///     the ISO-8601 epoch of the time axis when recorded, and
///     n_dropped_corrupt — the number of corrupt device-reconnect
///     records (backward time jump or subnormal value payload) dropped.
#[pyfunction]
#[pyo3(signature = (path, pv))]
fn read_run_log(py: Python<'_>, path: &str, pv: &str) -> PyResult<PyRunLog> {
    let log: nereids_io::runlog::RunLog = py
        .detach(|| nereids_io::runlog::read_run_log(std::path::Path::new(path), pv))
        .map_err(map_io_error)?;
    Ok(PyRunLog {
        times: PyArray1::from_vec(py, log.times).unbind(),
        values: PyArray1::from_vec(py, log.values).unbind(),
        duration_s: log.duration_s,
        offset_iso: log.offset_iso,
        n_dropped_corrupt: log.n_dropped_corrupt,
    })
}

/// Find the intervals where a transition log lies within the inclusive thresholds.
///
/// The last value holds to the acquisition end. Adjacent matching segments are merged. NaN values and time before the first recorded transition are excluded.
///
/// # Arguments
/// - `times` — Transition times in seconds (ascending).
/// - `values` — PV values taking effect at each time.
/// - `duration_s` — Total run duration in seconds.
/// - `min_value` — Keep intervals where value >= min_value (optional).
/// - `max_value` — Keep intervals where value <= max_value (optional).
///
/// # Returns
///     List of (t_start, t_end) tuples in seconds, sorted, non-overlapping.
#[pyfunction]
#[pyo3(signature = (times, values, duration_s, min_value=None, max_value=None))]
fn intervals_where(
    times: Vec<f64>,
    values: Vec<f64>,
    duration_s: f64,
    min_value: Option<f64>,
    max_value: Option<f64>,
) -> PyResult<Vec<(f64, f64)>> {
    nereids_io::runlog::intervals_where(&times, &values, duration_s, min_value, max_value)
        .map_err(map_io_error)
}

/// Intersect two lists of half-open time intervals.
#[pyfunction]
#[pyo3(signature = (a, b))]
fn intervals_intersect(a: Vec<(f64, f64)>, b: Vec<(f64, f64)>) -> PyResult<Vec<(f64, f64)>> {
    nereids_io::runlog::intervals_intersect(&a, &b).map_err(map_io_error)
}

/// A 1-D TOF spectrum from one NXevent_data bank, with pulse/event
/// retention statistics.
#[pyclass(name = "BankSpectrum", get_all)]
struct PyBankSpectrum {
    /// TOF bin edges in microseconds (length = n_bins + 1).
    tof_edges_us: Py<PyArray1<f64>>,
    /// Event counts per TOF bin (length = n_bins).
    counts: Py<PyArray1<u64>>,
    /// Total pulses recorded in the bank.
    pulses_total: usize,
    /// Pulses inside keep_intervals (= pulses_total when unfiltered).
    pulses_kept: usize,
    /// Total events recorded in the bank.
    events_total: usize,
    /// Events on kept pulses inside the TOF window.
    events_kept: usize,
    /// Events on kept pulses dropped for TOF outside the window.
    dropped_tof_range: usize,
    /// Events on kept pulses dropped for non-finite TOF.
    dropped_non_finite: usize,
    /// ISO-8601 epoch of the pulse clock when recorded.
    pulse_time_offset_iso: Option<String>,
}

#[pymethods]
impl PyBankSpectrum {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "BankSpectrum(n_bins={}, pulses={}/{}, events={}/{})",
            self.counts.bind(py).len(),
            self.pulses_kept,
            self.pulses_total,
            self.events_kept,
            self.events_total,
        )
    }
}

/// Histogram one event bank on a detector time axis in microseconds.
///
/// Both event and pulse time datasets need units. Empty banks return zero counts with the recorded pulse statistics.
///
/// # Arguments
/// - `path` — Path to the NeXus/HDF5 file.
/// - `bank` — Bank group name under `/entry` (e.g. "monitor1",
///         "bank100_events").
/// - `n_bins` — Number of TOF bins.
/// - `tof_min_us` — Minimum TOF in microseconds (inclusive).
/// - `tof_max_us` — Maximum TOF in microseconds (exclusive).
/// - `keep_intervals` — Optional half-open pulse-clock intervals in seconds. A pulse contributes when its timestamp falls in one of the intervals.
///
/// # Returns
///     BankSpectrum with tof_edges_us, counts, and pulse/event stats.
#[pyfunction]
#[pyo3(signature = (path, bank, n_bins, tof_min_us, tof_max_us, keep_intervals=None))]
fn load_nexus_bank_spectrum(
    py: Python<'_>,
    path: &str,
    bank: &str,
    n_bins: usize,
    tof_min_us: f64,
    tof_max_us: f64,
    keep_intervals: Option<Vec<(f64, f64)>>,
) -> PyResult<PyBankSpectrum> {
    let params = nereids_io::nexus::BankBinningParams {
        n_bins,
        tof_min_us,
        tof_max_us,
    };
    let s: nereids_io::nexus::BankSpectrum = py
        .detach(|| {
            nereids_io::nexus::load_nexus_bank_spectrum(
                std::path::Path::new(path),
                bank,
                &params,
                keep_intervals.as_deref(),
            )
        })
        .map_err(map_io_error)?;
    Ok(PyBankSpectrum {
        tof_edges_us: PyArray1::from_vec(py, s.tof_edges_us).unbind(),
        counts: PyArray1::from_vec(py, s.counts).unbind(),
        pulses_total: s.pulses_total,
        pulses_kept: s.pulses_kept,
        events_total: s.events_total,
        events_kept: s.events_kept,
        dropped_tof_range: s.dropped_tof_range,
        dropped_non_finite: s.dropped_non_finite,
        pulse_time_offset_iso: s.pulse_time_offset_iso,
    })
}

fn nexus_data_to_py(py: Python<'_>, data: nereids_io::nexus::NexusHistogramData) -> PyNexusData {
    let stats = data.event_stats.as_ref();
    let edges = data.tof_edges_us.len() == data.counts.dim().0 + 1;
    let axis = PyArray1::from_vec(py, data.tof_edges_us).unbind();
    let (tof_edges_us, tof_centers_us) = if edges {
        (Some(axis), None)
    } else {
        (None, Some(axis))
    };
    PyNexusData {
        counts: PyArray3::from_owned_array(py, data.counts).unbind(),
        tof_edges_us,
        tof_centers_us,
        tof_axis_kind: if edges { "edges" } else { "centers" },
        flight_path_m: data.flight_path_m,
        dead_pixels: data
            .dead_pixels
            .map(|dp| PyArray2::from_owned_array(py, dp).unbind()),
        n_rotation_angles: data.n_rotation_angles,
        event_total: stats.map(|s| s.total),
        event_kept: stats.map(|s| s.kept),
        time_unit: data.time_unit,
        applied_offset_us: data.applied_offset_us,
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNexusMetadata>()?;
    m.add_class::<PyNexusData>()?;
    m.add_class::<PyRunHealth>()?;
    m.add_function(wrap_pyfunction!(probe_nexus, m)?)?;
    m.add_function(wrap_pyfunction!(run_health, m)?)?;
    m.add_function(wrap_pyfunction!(load_nexus_histogram, m)?)?;
    m.add_function(wrap_pyfunction!(load_nexus_events, m)?)?;
    m.add_class::<PyRunLog>()?;
    m.add_class::<PyBankSpectrum>()?;
    m.add_function(wrap_pyfunction!(read_run_log, m)?)?;
    m.add_function(wrap_pyfunction!(intervals_where, m)?)?;
    m.add_function(wrap_pyfunction!(intervals_intersect, m)?)?;
    m.add_function(wrap_pyfunction!(load_nexus_bank_spectrum, m)?)?;
    m.add("EdgeMismatchError", m.py().get_type::<EdgeMismatchError>())?;
    m.add_function(wrap_pyfunction!(_read_tiff, m)?)?;
    m.add_function(wrap_pyfunction!(read_tof_sidecar, m)?)?;
    m.add_function(wrap_pyfunction!(require_matching_edges, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(tof_to_energy_centers, m)?)?;
    m.add_function(wrap_pyfunction!(detect_dead_pixels, m)?)?;
    m.add_function(wrap_pyfunction!(detect_hot_pixels, m)?)?;
    m.add_function(wrap_pyfunction!(detect_dead_pixels_chunked, m)?)?;
    m.add_function(wrap_pyfunction!(detect_bad_pixels, m)?)?;
    Ok(())
}
