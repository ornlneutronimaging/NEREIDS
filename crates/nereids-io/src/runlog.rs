//! Transition logs and beam-state intervals on the acquisition clock.

use crate::error::IoError;
use std::path::Path;

/// One slow-control PV read from `/entry/DASlogs/<pv>` plus the run length.
#[derive(Debug, Clone)]
pub struct RunLog {
    /// Transition times in seconds relative to run start (ascending).
    pub times: Vec<f64>,
    /// Value taking effect at the matching `times` entry.
    pub values: Vec<f64>,
    /// Run duration in seconds, including the final transition segment.
    pub duration_s: f64,
    /// Recorded ISO-8601 epoch of the transition clock, when present.
    pub offset_iso: Option<String>,
    /// Number of discarded records with backward or nonfinite times or subnormal values.
    pub n_dropped_corrupt: usize,
}

/// Read a process variable from a NeXus transition log.
///
/// Times are seconds since run start. The returned log records discarded corrupt entries and the epoch used to align time intervals with the pulse clock.
///
/// # Errors
/// Returns an IO error if the file cannot open, a required dataset is missing or invalid, or the time and value arrays have different lengths.
pub fn read_run_log(path: &Path, pv: &str) -> Result<RunLog, IoError> {
    let file = hdf5::File::open(path).map_err(|e| {
        IoError::FileNotFound(
            path.display().to_string(),
            std::io::Error::other(e.to_string()),
        )
    })?;
    let group = file.group(&format!("entry/DASlogs/{pv}")).map_err(|e| {
        IoError::InvalidParameter(format!("Missing /entry/DASlogs/{pv} group: {e}"))
    })?;
    let time_ds = group
        .dataset("time")
        .map_err(|e| IoError::InvalidParameter(format!("Missing {pv}/time dataset: {e}")))?;
    let times: Vec<f64> = time_ds
        .read_1d()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to read {pv}/time: {e}")))?
        .to_vec();
    let offset_iso = match crate::nexus::read_string_attr(&time_ds, "start")? {
        Some(v) => Some(v),
        None => crate::nexus::read_string_attr(&time_ds, "offset")?,
    };
    let values: Vec<f64> = group
        .dataset("value")
        .map_err(|e| IoError::InvalidParameter(format!("Missing {pv}/value dataset: {e}")))?
        .read_1d()
        .map_err(|e| {
            IoError::InvalidParameter(format!(
                "Failed to read {pv}/value as a 1-D numeric array (string-valued and \
                 multi-dimensional PVs are not supported): {e}"
            ))
        })?
        .to_vec();
    if times.len() != values.len() {
        return Err(IoError::ShapeMismatch(format!(
            "{pv}: time has {} entries but value has {}",
            times.len(),
            values.len()
        )));
    }
    let mut clean_times = Vec::with_capacity(times.len());
    let mut clean_values = Vec::with_capacity(values.len());
    let mut running_max = f64::NEG_INFINITY;
    for (&t, &v) in times.iter().zip(&values) {
        let subnormal_payload = v != 0.0 && v.abs() < f64::MIN_POSITIVE;
        if t.is_finite() && t >= running_max && !subnormal_payload {
            running_max = t;
            clean_times.push(t);
            clean_values.push(v);
        }
    }
    let n_dropped_corrupt = times.len() - clean_times.len();
    let (times, values) = (clean_times, clean_values);
    let duration_s: f64 = {
        let ds = file
            .dataset("entry/duration")
            .map_err(|e| IoError::InvalidParameter(format!("Missing /entry/duration: {e}")))?;
        if ds.ndim() == 0 {
            ds.read_scalar::<f64>()
                .map_err(|e| IoError::InvalidParameter(format!("Failed to read duration: {e}")))?
        } else {
            let v: Vec<f64> = ds
                .read_1d()
                .map_err(|e| IoError::InvalidParameter(format!("Failed to read duration: {e}")))?
                .to_vec();
            *v.first()
                .ok_or_else(|| IoError::InvalidParameter("/entry/duration is empty".to_string()))?
        }
    };
    Ok(RunLog {
        times,
        values,
        duration_s,
        offset_iso,
        n_dropped_corrupt,
    })
}

/// Find half-open intervals where a transition log satisfies both inclusive bounds.
///
/// Each value persists until the next transition. Unobserved time and NaN values are excluded. Adjacent matches merge. Padding the final interval by one float32 ULP accounts for run duration recorded at lower precision than pulse times.
///
/// # Errors
/// Rejects invalid duration, times or bounds and unequal time and value lengths.
pub fn intervals_where(
    times: &[f64],
    values: &[f64],
    duration_s: f64,
    min_value: Option<f64>,
    max_value: Option<f64>,
) -> Result<Vec<(f64, f64)>, IoError> {
    if !duration_s.is_finite() || duration_s < 0.0 {
        return Err(IoError::InvalidParameter(format!(
            "duration_s must be finite and non-negative, got {duration_s}"
        )));
    }
    if times.len() != values.len() {
        return Err(IoError::ShapeMismatch(format!(
            "times has {} entries but values has {}",
            times.len(),
            values.len()
        )));
    }
    if let Some(i) = times.iter().position(|t| !t.is_finite()) {
        return Err(IoError::InvalidParameter(format!(
            "times[{i}] is not finite ({})",
            times[i]
        )));
    }
    if times.windows(2).any(|w| w[1] < w[0]) {
        return Err(IoError::InvalidParameter(
            "times must be ascending (transition log)".to_string(),
        ));
    }
    if let (Some(lo), Some(hi)) = (min_value, max_value)
        && lo > hi
    {
        return Err(IoError::InvalidParameter(format!(
            "min_value ({lo}) must not exceed max_value ({hi})"
        )));
    }
    let matches = |v: f64| -> bool {
        v.is_finite() && min_value.is_none_or(|lo| v >= lo) && max_value.is_none_or(|hi| v <= hi)
    };
    let run_end = duration_s.max(((duration_s as f32).next_up()) as f64);
    let mut out: Vec<(f64, f64)> = Vec::new();
    for i in 0..times.len() {
        if !matches(values[i]) {
            continue;
        }
        let t0 = times[i].max(0.0);
        let t1 = if i + 1 < times.len() {
            times[i + 1].min(duration_s)
        } else {
            run_end
        };
        if t1 <= t0 {
            continue;
        }
        match out.last_mut() {
            Some(last) if t0 <= last.1 => last.1 = last.1.max(t1),
            _ => out.push((t0, t1)),
        }
    }
    Ok(out)
}

/// Intersect two lists of half-open time intervals.
///
/// Inputs may overlap or be unsorted. Output intervals are sorted, nonempty and disjoint.
///
/// # Errors
/// Rejects nonfinite endpoints and intervals whose end does not exceed their start.
pub fn intervals_intersect(a: &[(f64, f64)], b: &[(f64, f64)]) -> Result<Vec<(f64, f64)>, IoError> {
    let a = normalize_intervals(a)?;
    let b = normalize_intervals(b)?;
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if hi > lo {
            out.push((lo, hi));
        }
        if a[i].1 <= b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    Ok(out)
}

/// Sort and merge overlapping or adjoining half-open intervals.
pub(crate) fn normalize_intervals(raw: &[(f64, f64)]) -> Result<Vec<(f64, f64)>, IoError> {
    for &(a, b) in raw {
        if !a.is_finite() || !b.is_finite() || b <= a {
            return Err(IoError::InvalidParameter(format!(
                "interval entries must be finite with t_end > t_start, got ({a}, {b})"
            )));
        }
    }
    let mut v = raw.to_vec();
    v.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (a, b) in v {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    Ok(merged)
}

#[cfg(test)]
mod tests;
