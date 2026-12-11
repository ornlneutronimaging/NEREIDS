//! Time-weighted pause and beam-power statistics for NeXus transition logs.

use std::path::Path;

use crate::error::IoError;

/// Default fraction of median power below which the beam is counted as dipped.
pub const DEFAULT_POWER_DIP_FRACTION: f64 = 0.5;

/// Options for [`run_health`]: PV names and the beam-dip threshold.
#[derive(Debug, Clone)]
pub struct RunHealthOptions {
    /// Process variable with a nonzero value while the acquisition is paused.
    pub pause_pv: String,
    /// DASlogs PV proxying beam power (SNS: `"proton_charge"`).
    pub power_pv: String,
    /// Beam-dip threshold as a fraction of median power.
    pub power_dip_fraction: f64,
}

impl Default for RunHealthOptions {
    fn default() -> Self {
        Self {
            pause_pv: "pause".into(),
            power_pv: "proton_charge".into(),
            power_dip_fraction: DEFAULT_POWER_DIP_FRACTION,
        }
    }
}

/// Time-weighted fractions and log sample counts for the acquisition.
///
/// Fractions are absent when the corresponding process variable is missing or empty.
#[derive(Debug, Clone, PartialEq)]
pub struct RunHealth {
    /// Time-weighted fraction of the run spent paused (pause PV nonzero).
    pub pause_fraction: Option<f64>,
    /// Time fraction below the power threshold, absent for empty logs or nonpositive median power.
    pub beam_dip_fraction: Option<f64>,
    /// Sample median of the recorded power values.
    pub median_power: Option<f64>,
    /// Run duration in seconds, or the latest recorded transition time when duration is absent.
    pub duration_s: Option<f64>,
    /// Number of pause-PV log entries read (0 when absent or empty).
    pub n_pause_entries: usize,
    /// Number of power-PV log entries read (0 when absent or empty).
    pub n_power_entries: usize,
}

/// Compute beam-dip and pause fractions over the acquisition duration.
///
/// The first recorded state extends to time zero and the last persists to the end. Missing or empty process variables yield absent statistics. Without a recorded duration, the latest log timestamp gives a lower bound on acquisition length.
///
/// # Errors
/// * [`IoError::Hdf5Error`] for inaccessible files, groups, or datasets.
/// * [`IoError::InvalidParameter`] for invalid log dimensions, timestamps or power values, or a nonpositive or nonfinite duration or dip threshold.
pub fn run_health(path: &Path, options: &RunHealthOptions) -> Result<RunHealth, IoError> {
    if !options.power_dip_fraction.is_finite() || options.power_dip_fraction <= 0.0 {
        return Err(IoError::InvalidParameter(format!(
            "power_dip_fraction must be a positive finite number, got {}",
            options.power_dip_fraction,
        )));
    }

    let file = hdf5::File::open(path)
        .map_err(|e| IoError::Hdf5Error(format!("Cannot open HDF5 file: {e}")))?;
    let entry = file
        .group("entry")
        .map_err(|e| IoError::Hdf5Error(format!("Cannot open /entry: {e}")))?;
    let entry_members = entry
        .member_names()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to list /entry members: {e}")))?;

    let file_duration = if entry_members.iter().any(|n| n == "duration") {
        let ds = entry.dataset("duration").map_err(|e| {
            IoError::InvalidParameter(format!(
                "/entry/duration is present but is not a readable dataset: {e}"
            ))
        })?;
        let d = read_scalar_f64(&ds, "/entry/duration")?;
        if !d.is_finite() || d <= 0.0 {
            return Err(IoError::InvalidParameter(format!(
                "/entry/duration must be positive and finite, got {d}"
            )));
        }
        Some(d)
    } else {
        None
    };

    let daslogs = if entry_members.iter().any(|n| n == "DASlogs") {
        Some(entry.group("DASlogs").map_err(|e| {
            IoError::InvalidParameter(format!(
                "/entry/DASlogs is present but is not a readable group: {e}"
            ))
        })?)
    } else {
        None
    };

    let pause = match &daslogs {
        Some(group) => read_pv_series(group, &options.pause_pv, false)?,
        None => None,
    };
    let power = match &daslogs {
        Some(group) => read_pv_series(group, &options.power_pv, true)?,
        None => None,
    };

    let n_pause_entries = pause.as_ref().map_or(0, |(t, _)| t.len());
    let n_power_entries = power.as_ref().map_or(0, |(t, _)| t.len());

    let duration_s = file_duration.or_else(|| {
        let last_times = [
            pause.as_ref().and_then(|(t, _)| t.last().copied()),
            power.as_ref().and_then(|(t, _)| t.last().copied()),
        ];
        last_times.into_iter().flatten().fold(None, |acc, t| {
            Some(match acc {
                None => t,
                Some(a) if t > a => t,
                Some(a) => a,
            })
        })
    });

    if pause.is_none() && power.is_none() {
        return Ok(RunHealth {
            pause_fraction: None,
            beam_dip_fraction: None,
            median_power: None,
            duration_s,
            n_pause_entries: 0,
            n_power_entries: 0,
        });
    }

    let duration = duration_s.ok_or_else(|| {
        IoError::InvalidParameter("Cannot determine run duration for DASlogs integration".into())
    })?;
    if !duration.is_finite() || duration <= 0.0 {
        return Err(IoError::InvalidParameter(format!(
            "Run duration for DASlogs integration must be positive, got {duration}"
        )));
    }

    let pause_fraction = pause
        .as_ref()
        .map(|(time, value)| lvh_fraction(time, value, duration, |v| v != 0.0));

    let (median_power, beam_dip_fraction) = match &power {
        Some((time, value)) => {
            let median = sample_median(value);
            if !median.is_finite() || median <= 0.0 {
                (Some(median), None)
            } else {
                let threshold = options.power_dip_fraction * median;
                let dip = lvh_fraction(time, value, duration, |v| v < threshold);
                (Some(median), Some(dip))
            }
        }
        None => (None, None),
    };

    Ok(RunHealth {
        pause_fraction,
        beam_dip_fraction,
        median_power,
        duration_s: Some(duration),
        n_pause_entries,
        n_power_entries,
    })
}

fn read_scalar_f64(ds: &hdf5::Dataset, what: &str) -> Result<f64, IoError> {
    if ds.ndim() == 0 {
        return ds
            .read_scalar::<f64>()
            .map_err(|e| IoError::InvalidParameter(format!("Failed to read {what}: {e}")));
    }
    let values: Vec<f64> = ds
        .read_raw()
        .map_err(|e| IoError::InvalidParameter(format!("Failed to read {what}: {e}")))?;
    if values.len() != 1 {
        return Err(IoError::InvalidParameter(format!(
            "{what} must be a scalar, got {} values",
            values.len()
        )));
    }
    Ok(values[0])
}

type PvSeries = (Vec<f64>, Vec<f64>);

fn read_pv_series(
    daslogs: &hdf5::Group,
    pv: &str,
    require_non_negative: bool,
) -> Result<Option<PvSeries>, IoError> {
    let members = daslogs.member_names().map_err(|e| {
        IoError::InvalidParameter(format!("Failed to list /entry/DASlogs members: {e}"))
    })?;
    if !members.iter().any(|n| n == pv) {
        return Ok(None);
    }
    let group = daslogs.group(pv).map_err(|e| {
        IoError::InvalidParameter(format!(
            "/entry/DASlogs/{pv} is present but is not a readable group: {e}"
        ))
    })?;

    let read_series = |name: &str| -> Result<Vec<f64>, IoError> {
        let ds = group.dataset(name).map_err(|e| {
            IoError::InvalidParameter(format!(
                "/entry/DASlogs/{pv}/{name} is missing or unreadable: {e}"
            ))
        })?;
        ds.read_raw::<f64>().map_err(|e| {
            IoError::InvalidParameter(format!("Failed to read /entry/DASlogs/{pv}/{name}: {e}"))
        })
    };
    let time = read_series("time")?;
    let value = read_series("value")?;

    if time.is_empty() && value.is_empty() {
        return Ok(None);
    }
    if time.len() != value.len() {
        return Err(IoError::InvalidParameter(format!(
            "/entry/DASlogs/{pv}: time has {} entries but value has {}",
            time.len(),
            value.len(),
        )));
    }

    let (time, value): (Vec<f64>, Vec<f64>) = time
        .iter()
        .zip(&value)
        .filter(|&(&t, &v)| !(t == 0.0 && v != 0.0 && v.abs() < f64::MIN_POSITIVE))
        .map(|(&t, &v)| (t, v))
        .unzip();
    if time.is_empty() {
        return Ok(None);
    }
    for (i, &t) in time.iter().enumerate() {
        if !t.is_finite() {
            return Err(IoError::InvalidParameter(format!(
                "/entry/DASlogs/{pv}/time[{i}] is non-finite ({t})"
            )));
        }
    }
    for (i, &v) in value.iter().enumerate() {
        if !v.is_finite() {
            return Err(IoError::InvalidParameter(format!(
                "/entry/DASlogs/{pv}/value[{i}] is non-finite ({v})"
            )));
        }
        if require_non_negative && v < 0.0 {
            return Err(IoError::InvalidParameter(format!(
                "/entry/DASlogs/{pv}/value[{i}] is negative ({v}); \
                 this PV is physically non-negative (e.g. beam power), so \
                 a negative entry is malformed data"
            )));
        }
    }
    for window in time.windows(2) {
        if window[1] < window[0] {
            return Err(IoError::InvalidParameter(format!(
                "/entry/DASlogs/{pv}/time must be ascending, but found {} after {}",
                window[1], window[0],
            )));
        }
    }

    Ok(Some((time, value)))
}

fn lvh_fraction(time: &[f64], value: &[f64], duration: f64, pred: impl Fn(f64) -> bool) -> f64 {
    debug_assert!(!time.is_empty() && time.len() == value.len());
    debug_assert!(duration.is_finite() && duration > 0.0);
    let n = time.len();
    let mut held = 0.0;
    for i in 0..n {
        let start = if i == 0 {
            0.0
        } else {
            time[i].clamp(0.0, duration)
        };
        let end = if i + 1 < n {
            time[i + 1].clamp(0.0, duration)
        } else {
            duration
        };
        if pred(value[i]) {
            held += (end - start).max(0.0);
        }
    }
    held / duration
}

fn sample_median(values: &[f64]) -> f64 {
    debug_assert!(!values.is_empty());
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("values validated finite"));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
    }
}

#[cfg(test)]
mod tests;
