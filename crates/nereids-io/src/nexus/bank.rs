use super::{IoError, Path, read_string_attr, tof_scale_to_us};

#[derive(Debug, Clone, Copy)]
pub struct BankBinningParams {
    /// Number of time-of-flight bins.
    pub n_bins: usize,
    /// Inclusive lower time bound in microseconds.
    pub tof_min_us: f64,
    /// Exclusive upper time bound in microseconds.
    pub tof_max_us: f64,
}

#[derive(Debug, Clone)]
pub struct BankSpectrum {
    /// Time axis in microseconds.
    pub tof_edges_us: Vec<f64>,
    /// Histogrammed events per time-of-flight bin.
    pub counts: Vec<u64>,
    /// Number of recorded pulses.
    pub pulses_total: usize,
    /// Pulses inside the selected intervals.
    pub pulses_kept: usize,
    /// Number of recorded events.
    pub events_total: usize,
    /// Selected events that fell inside the time window.
    pub events_kept: usize,
    /// Events outside the half-open time window.
    pub dropped_tof_range: usize,
    /// Events excluded for non-finite coordinates or time.
    pub dropped_non_finite: usize,
    /// ISO 8601 epoch for pulse times, when recorded.
    pub pulse_time_offset_iso: Option<String>,
}

/// Histogram a bank of pulse-indexed events in microseconds.
///
/// Both time datasets require units. Optional half-open intervals select pulse times in seconds relative to the recorded epoch. Empty banks yield zero counts.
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
    let etz_to_s = match read_string_attr(&etz_ds, "units")? {
        None => {
            return Err(IoError::InvalidParameter(format!(
                "/entry/{bank}/event_time_zero has no units attribute; refusing to \
                 guess a time scale"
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
                 guess a scale factor"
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
