//! Rules on what a caller read of a raw run: its proton-charge log, its shutters and a logged value.

use std::{cmp::Ordering, fmt};

use ndarray::ArrayView2;

use super::{general, pairwise_sum, plain};
use crate::error::PipelineError;
use crate::live::Shutter;

/// Times in seconds since run start and their logged values.
#[derive(Clone, Copy)]
pub struct TimedLog<'a> {
    /// Seconds since run start in nondecreasing order.
    pub times: &'a [f64],
    /// One value per time stamp.
    pub values: &'a [f64],
    /// Corrupt entries removed by the reader.
    pub dropped: usize,
}

/// Source of the maximum trigger count for one acquisition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquisitionSize {
    /// The setting log covers camera start.
    Setting,
    /// No setting log was supplied.
    WorstCase,
    /// The first setting was logged after camera start.
    WorstCaseLateSetting,
}

/// Exposure of camera shutters in a proton-charge log.
#[derive(Debug, Clone, PartialEq)]
pub struct Exposure {
    /// Charge entries at or after camera start.
    pub entries: usize,
    /// Charged entries in the window, capped at the camera trigger count.
    pub pulses: f64,
    /// Pairwise sum of window charges in the log's unit.
    pub charge: f64,
    /// Window entries in excess of the camera trigger count.
    pub unplaced_entries: f64,
    /// Maximum number of triggers in one acquisition.
    pub acquisition_max: f64,
    /// Source of the acquisition limit.
    pub acquisition_size: AcquisitionSize,
    /// Maximum exposed pulses missing from the charge log.
    pub unlogged_pulses: f64,
    /// Lower and upper counts of exposed beam pulses.
    pub pulse_bounds: [f64; 2],
    /// Lower and upper exposed charges in the log's unit.
    pub charge_bounds: [f64; 2],
    /// Post time in seconds and counter increment for each increment above one.
    pub counter_steps: Vec<(f64, f64)>,
    /// First missing slot in seconds and slot count for each gap in the window.
    pub charge_gaps: Vec<(f64, f64)>,
    /// Camera shutter intervals with beam-carrying triggers.
    pub shutters: Vec<Shutter>,
}

impl Exposure {
    /// Describes missing pulse slots and the bounds on exposed pulses and charge.
    pub fn ambiguity(&self, log: &str, frames: &str) -> Option<String> {
        let mut note = format!("{log}, frames {frames}:");
        if self.unplaced_entries > 0.0 {
            let (entries, carry) = if self.unplaced_entries == 1.0 {
                ("entry", "carries")
            } else {
                ("entries", "carry")
            };
            note.push_str(&format!(
                " {:.0} {entries} of the charge window {carry} no camera trigger, and the logs \
                 do not say which.",
                self.unplaced_entries
            ));
        }
        let pulse = |n| if n == 1.0 { "pulse" } else { "pulses" };
        let slot = |n| if n == 1.0 { "slot" } else { "slots" };
        let missing = self.charge_gaps.iter().fold(0.0, |sum, (_, n)| sum + n);
        let verb = if missing == 1.0 { "has" } else { "have" };
        note.push_str(&format!(
            " Up to {:.0} exposed {} may be missing from the charge log: {missing:.0} pulse {} \
             inside the window {verb} no entry",
            self.unlogged_pulses,
            pulse(self.unlogged_pulses),
            slot(missing)
        ));
        if !self.charge_gaps.is_empty() {
            let mut gaps = self
                .charge_gaps
                .iter()
                .take(5)
                .map(|(time, n)| format!("{time:.3} s: {n:.0} {}", slot(*n)))
                .collect::<Vec<_>>();
            if self.charge_gaps.len() > 5 {
                gaps.push(format!("and {} more", self.charge_gaps.len() - 5));
            }
            note.push_str(&format!(" ({})", gaps.join(", ")));
        }
        let size = self.acquisition_max;
        let worst_case = |reason| {
            format!(
                ". The camera's {reason}, so these are worst-case bounds: one acquisition may hold up \
                 to {size:.0} triggers, and at most one may run past the last entry."
            )
        };
        note.push_str(&match self.acquisition_size {
            AcquisitionSize::Setting => format!(
                ". Each acquisition holds at most {size:.0} triggers (logged camera setting), \
                 and at most one may run past the last entry."
            ),
            AcquisitionSize::WorstCase => worst_case("triggers per acquisition are not logged"),
            AcquisitionSize::WorstCaseLateSetting => {
                worst_case("triggers-per-acquisition log starts after camera start")
            }
        });
        if !self.counter_steps.is_empty() {
            let steps = self
                .counter_steps
                .iter()
                .map(|(time, k)| format!("{time:.3} s: +{k:.0}"))
                .collect::<Vec<_>>()
                .join(", ");
            note.push_str(&format!(" Counter steps above one: {steps}."));
        }
        let [low, high] = self.pulse_bounds;
        let [q_low, q_high] = self.charge_bounds;
        let q_low = charge_fraction(q_low, self.charge, false);
        let q_high = charge_fraction(q_high, self.charge, true);
        note.push_str(&format!(
            " The fit uses {:.0} beam {} and the window charge; beam pulses lie in [{low:.0}, {high:.0}]; \
             the charge lies in [{q_low}, {q_high}] of the window charge.",
            self.pulses,
            pulse(self.pulses)
        ));
        Some(note)
    }
}

fn binary_parts(value: f64) -> (u128, i32) {
    let bits = value.to_bits();
    let exponent = (bits >> 52) as i32;
    let fraction = bits & ((1 << 52) - 1);
    if exponent == 0 {
        (u128::from(fraction), -1074)
    } else {
        (u128::from(fraction | (1 << 52)), exponent - 1023 - 52)
    }
}

fn compare_charge_fraction(printed: &str, bound: f64, window: f64) -> Option<Ordering> {
    let (digits, exponent) = printed.split_once('e').unwrap_or((printed, "0"));
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    let decimal = format!("{whole}{fraction}").parse::<u128>().ok()?;
    let power = exponent.parse::<i32>().ok()? - fraction.len() as i32;
    let (window, window_exp) = binary_parts(window);
    let (mut right, bound_exp) = binary_parts(bound);
    let mut left = decimal.checked_mul(window)?;
    let fives = 5_u128.checked_pow(power.unsigned_abs())?;
    if power >= 0 {
        left = left.checked_mul(fives)?;
    } else {
        right = right.checked_mul(fives)?;
    }
    let shift = window_exp + power - bound_exp;
    let twos = 1_u128.checked_shl(shift.unsigned_abs())?;
    if shift >= 0 {
        left = left.checked_mul(twos)?;
    } else {
        right = right.checked_mul(twos)?;
    }
    Some(left.cmp(&right))
}

fn charge_fraction(bound: f64, window: f64, upper: bool) -> String {
    if bound == 0.0 {
        return "0".into();
    }
    let mut ratio = bound / window;
    let mut steps = 0;
    loop {
        let printed = general(ratio, 6);
        let rounded = printed.parse::<f64>().unwrap();
        let scientific = format!("{rounded:e}");
        let (mantissa, exponent) = scientific.split_once('e').unwrap();
        let exponent = exponent.parse::<i32>().unwrap();
        // The quotient is already rounded, so compare the printed decimal with the exact ratio.
        let order = compare_charge_fraction(&printed, bound, window);
        let inward = if upper {
            Ordering::Less
        } else {
            Ordering::Greater
        };
        if order.is_some_and(|order| order != inward) || steps == 2 {
            return printed;
        }
        let decade = exponent - i32::from(!upper && mantissa == "1");
        let unit = 10_f64.powi(decade - 5);
        ratio = if upper {
            rounded + unit
        } else {
            rounded - unit
        };
        steps += 1;
    }
}

fn refusal(text: String) -> PipelineError {
    PipelineError::InvalidParameter(text)
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn unplaced(log: &str, detail: impl fmt::Display) -> PipelineError {
    refusal(format!("the exposure cannot be placed in {log}: {detail}"))
}

impl TimedLog<'_> {
    fn acquisition_limit(&self, log: &str, on: f64) -> Result<Option<f64>, PipelineError> {
        self.check_times(log, "triggers-per-acquisition")?;
        if self.values.is_empty() {
            return Err(unplaced(log, "no triggers-per-acquisition entries"));
        }
        if self
            .values
            .iter()
            .any(|&v| !positive(v) || v.fract() != 0.0)
        {
            return Err(unplaced(
                log,
                "triggers per acquisition must be a positive, finite whole number",
            ));
        }
        let after_start = self.times.partition_point(|&t| t <= on);
        if after_start == 0 {
            return Ok(None);
        }
        Ok(self.values[after_start - 1..]
            .iter()
            .copied()
            .reduce(f64::max))
    }

    fn check_times(&self, log: &str, kind: &str) -> Result<(), PipelineError> {
        if self.dropped != 0 {
            return Err(unplaced(
                log,
                format!("lost {} corrupt {kind} entries", self.dropped),
            ));
        }
        if self.times.len() != self.values.len() {
            return Err(unplaced(
                log,
                format!("{kind} times and values differ in length"),
            ));
        }
        if self.times.iter().any(|t| !t.is_finite()) || self.times.windows(2).any(|t| t[1] < t[0]) {
            return Err(unplaced(
                log,
                format!("{kind} times are not finite or go back"),
            ));
        }
        Ok(())
    }
}

/// A charge log with ordered times and finite, nonnegative entries.
#[derive(Debug)]
pub struct ChargeLog {
    times: Vec<f64>,
    values: Vec<f64>,
}

struct WindowSlots {
    missing: Vec<f64>,
    gaps: Vec<(f64, f64)>,
}

impl ChargeLog {
    /// Checks the charge entries before placing the camera exposure.
    ///
    /// # Errors
    /// Refuses missing charge, corrupt entries, invalid times or inconsistent lengths.
    pub fn new(
        log: &str,
        times: Vec<f64>,
        values: Vec<f64>,
        dropped: usize,
    ) -> Result<Self, PipelineError> {
        let record = TimedLog {
            times: &times,
            values: &values,
            dropped,
        };
        record.check_times(log, "proton-charge")?;
        if record.values.iter().any(|q| !q.is_finite() || *q < 0.0) {
            return Err(unplaced(log, "a proton charge is negative or not finite"));
        }
        if !record.values.iter().any(|q| *q > 0.0) {
            return Err(unplaced(log, "the log holds no proton charge"));
        }
        Ok(Self { times, values })
    }

    /// Counts missing slots per counter interval and records each gap in the window.
    fn pulse_slots(
        &self,
        log: &str,
        on: f64,
        posts: &[f64],
        period: f64,
    ) -> Result<WindowSlots, PipelineError> {
        let mut missing = vec![0.0; posts.len() + 1];
        let start = self.times.partition_point(|&t| t < on);
        let mut gaps = Vec::new();
        let mut distribute = |anchor: f64, first: f64, last: f64| {
            if first > last {
                return Ok(());
            }
            let count = last - first + 1.0;
            if !count.is_finite() {
                return Err(unplaced(log, "the exposure bounds are not finite"));
            }
            let time = |i: f64| anchor + i * period;
            let start = time(first);
            gaps.push((start, count));
            let begin = posts.partition_point(|&post| post < start);
            let end = posts.partition_point(|&post| post < time(last));
            let mut next = first;
            for index in begin..=end {
                let through = if index == end {
                    last
                } else {
                    slot_through(next, last, |i| time(i) <= posts[index])
                };
                let n = through - next + 1.0;
                missing[index] += n;
                next = through + 1.0;
            }
            Ok(())
        };
        // Missing slot times are known only to the nearest pulse, so allow half a period before start.
        if start == 0 {
            let first = self.times[0];
            let leading = ((first - on) / period).round();
            distribute(first, -leading, -1.0)?;
        }
        for pair in self.times[start.saturating_sub(1)..].windows(2) {
            let last = ((pair[1] - pair[0]) / period).round() - 1.0;
            if last < 1.0 {
                continue;
            }
            let first = ((on - pair[0]) / period - 0.5).ceil().max(1.0);
            distribute(pair[0], first, last)?;
        }
        Ok(WindowSlots { missing, gaps })
    }
}

/// Finds the last slot in a matching prefix, or the index before the first slot if empty.
fn slot_through(first: f64, last: f64, matches: impl Fn(f64) -> bool) -> f64 {
    if matches(last) {
        return last;
    }
    let (mut low, mut high) = (first - 1.0, last);
    loop {
        let mid = low.midpoint(high).floor();
        if mid <= low || mid >= high {
            return low;
        }
        if matches(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
}

/// Places the camera exposure between the first active state and the last charge entry.
///
/// The per-acquisition limit uses the camera setting when it is logged from camera start.
/// Otherwise the trigger total and counted acquisitions give the worst-case limit.
///
/// # Arguments
/// * `charge` — Unlogged pulses cover missing slots capped by the counter, plus one acquisition past the log's end. Each may carry up to the largest window charge.
/// * `counter` — The counter restarts at zero at camera start. Its last count plus one gives the number of acquisitions `A`.
/// * `camera` — Each shutter has the same trigger count `T`.
/// * `acquisition_triggers` — Positive, finite, whole trigger counts. The limit is the largest setting from the last entry at or before camera start onward.
/// * `pulse_period_s` — Positive, finite accelerator pulse period in seconds.
///
/// # Errors
/// Refuses invalid camera records, shutters without a common trigger count or a charge window that cannot contain the exposure.
#[allow(clippy::too_many_arguments)]
pub fn place_exposure(
    log: &str,
    frames: &str,
    charge: &ChargeLog,
    state: TimedLog<'_>,
    counter: TimedLog<'_>,
    camera: &[Shutter],
    pulse_period_s: f64,
    acquisition_triggers: Option<TimedLog<'_>>,
) -> Result<Exposure, PipelineError> {
    if !positive(pulse_period_s) {
        return Err(unplaced(
            log,
            "the accelerator pulse period must be positive and finite",
        ));
    }
    state.check_times(log, "acquisition-state")?;
    if state.values.is_empty() {
        return Err(unplaced(log, "no acquisition-state entries"));
    }
    if state.values.iter().any(|v| !v.is_finite()) {
        return Err(unplaced(log, "an acquisition-state value is not finite"));
    }
    let on = state
        .values
        .iter()
        .position(|&v| v != 0.0)
        .map(|i| state.times[i])
        .ok_or_else(|| unplaced(log, "acquisition state is never nonzero"))?;
    let window = &charge.values[charge.times.partition_point(|&t| t < on)..];
    let entries = window.len();
    let n = entries as f64;
    counter.check_times(log, "acquisition-counter")?;
    if counter
        .values
        .iter()
        .any(|v| v.is_finite() && v.fract() != 0.0)
    {
        return Err(unplaced(
            log,
            "the acquisition counter must be a whole number",
        ));
    }
    let start = counter.times.partition_point(|&t| t < on);
    let times = &counter.times[start..];
    let posts = &counter.values[start..];
    if posts.is_empty() {
        return Err(unplaced(log, "no counter posts at or after camera start"));
    }
    let end = charge.times[charge.times.len() - 1];
    if let Some(t) = times.iter().find(|&&t| t > end) {
        return Err(unplaced(
            log,
            format!("counter post at {t} s is after the charge log's end at {end} s"),
        ));
    }
    let mut last_count = 0.0;
    let slots = charge.pulse_slots(log, on, times, pulse_period_s)?;
    let mut counter_steps = Vec::new();
    for (&time, &count) in times.iter().zip(posts) {
        if !count.is_finite() || count < last_count {
            return Err(unplaced(
                log,
                "the acquisition counter is not finite or goes down",
            ));
        }
        let k = count - last_count;
        if k > 1.0 {
            counter_steps.push((time, k));
        }
        last_count = count;
    }
    let triggers = camera
        .first()
        .ok_or_else(|| unplaced(log, format!("{frames} holds no shutter")))?
        .triggers;
    for shutter in camera {
        if !positive(shutter.triggers) {
            return Err(unplaced(
                log,
                format!("camera triggers in {frames} must be positive and finite"),
            ));
        }
        if n < shutter.triggers {
            return Err(unplaced(
                log,
                format!(
                    "the window holds {entries} proton-charge entries for {} camera triggers in {frames}",
                    shutter.triggers
                ),
            ));
        }
    }
    if camera.iter().any(|s| s.triggers != triggers) {
        return Err(unplaced(
            log,
            format!("shutters in {frames} have different camera trigger counts"),
        ));
    }
    let total = pairwise_sum(window);
    if !positive(total) {
        return Err(unplaced(
            log,
            "the window holds no charge or its total is not finite",
        ));
    }
    let charged = window.iter().filter(|&&q| q > 0.0).count() as f64;
    let pulses = triggers.min(charged);
    let unplaced_entries = n - triggers;
    let worst_case = if last_count + 1.0 <= triggers {
        triggers - last_count
    } else {
        triggers
    };
    let (acquisition_size, acquisition_max) = match acquisition_triggers {
        None => (AcquisitionSize::WorstCase, worst_case),
        Some(setting) => match setting.acquisition_limit(log, on)? {
            None => (AcquisitionSize::WorstCaseLateSetting, worst_case),
            Some(size) => (AcquisitionSize::Setting, size),
        },
    };
    let mut unlogged_pulses = acquisition_max;
    let mut previous = 0.0;
    for (missing, &count) in slots.missing.iter().zip(posts.iter().chain([&last_count])) {
        unlogged_pulses += missing.min((count - previous + 1.0) * acquisition_max);
        previous = count;
    }
    unlogged_pulses = unlogged_pulses.min(triggers);
    let pulse_bounds = [
        (triggers - (n - charged) - unlogged_pulses).max(0.0),
        triggers.min(charged + unlogged_pulses),
    ];
    let keep = (triggers - unlogged_pulses).max(0.0) as usize;
    let mut sorted = window.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let charge_bounds = [
        pairwise_sum(&sorted[..keep]),
        total + unlogged_pulses * sorted[entries - 1],
    ];
    if !charge_bounds[1].is_finite() {
        return Err(unplaced(log, "the exposure bounds are not finite"));
    }
    Ok(Exposure {
        entries,
        pulses,
        charge: total,
        unplaced_entries,
        acquisition_max,
        acquisition_size,
        unlogged_pulses,
        pulse_bounds,
        charge_bounds,
        counter_steps,
        charge_gaps: slots.gaps,
        shutters: camera
            .iter()
            .map(|s| Shutter {
                triggers: pulses,
                ..*s
            })
            .collect(),
    })
}

/// Why a logged value gives no mean over its run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NoMean {
    /// The log is empty, lost entries, or holds a time or value that is not finite.
    Corrupt,
    /// The times go backwards, or the run's duration is not finite and above 0.
    Disordered,
    /// The first value is logged this many seconds after the run's start.
    Late(f64),
    /// No value holds during the run.
    Outside,
}

impl NoMean {
    /// The refusal's text for the log that a caller names `log`.
    pub fn text(&self, log: &str) -> String {
        format!("the log {log} {self}")
    }
}

impl fmt::Display for NoMean {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NoMean::Corrupt => write!(f, "is empty or corrupt"),
            NoMean::Disordered => write!(f, "is out of order or its run has no duration"),
            NoMean::Late(seconds) => write!(
                f,
                "starts {} s after the run, so its mean misses the start",
                general(*seconds, 3)
            ),
            NoMean::Outside => write!(f, "records nothing during the run"),
        }
    }
}

/// The time-weighted mean of a logged value over its run.
///
/// Each value holds from its time to the next one's, the last to the run's end, and only
/// the part between 0 and `duration_s` counts.
///
/// # Arguments
/// * `times_s` — Times of the values, in s after the run's start.
/// * `values` — The logged values, one per time.
/// * `duration_s` — The run's duration in s.
/// * `dropped` — Entries the reader dropped as corrupt.
///
/// # Errors
/// [`NoMean`] names what the log lacks.
pub fn run_mean(
    times_s: &[f64],
    values: &[f64],
    duration_s: f64,
    dropped: usize,
) -> Result<f64, NoMean> {
    let finite = |numbers: &[f64]| numbers.iter().all(|x| x.is_finite());
    if dropped != 0
        || values.is_empty()
        || times_s.len() != values.len()
        || !finite(values)
        || !finite(times_s)
    {
        return Err(NoMean::Corrupt);
    }
    if !(duration_s.is_finite() && duration_s > 0.0)
        || times_s.windows(2).any(|pair| pair[1] - pair[0] < 0.0)
    {
        return Err(NoMean::Disordered);
    }
    if times_s[0] > 0.0 {
        return Err(NoMean::Late(times_s[0]));
    }
    let inside = |time: f64| time.max(0.0).min(duration_s);
    let ends = times_s[1..].iter().copied().chain([duration_s]);
    let spans: Vec<f64> = ends
        .zip(times_s)
        .map(|(end, start)| inside(end) - inside(*start))
        .collect();
    let covered = pairwise_sum(&spans);
    if covered.is_nan() || covered <= 0.0 {
        return Err(NoMean::Outside);
    }
    let weighted: Vec<f64> = values.iter().zip(&spans).map(|(v, s)| v * s).collect();
    Ok(pairwise_sum(&weighted) / covered)
}

/// The standard deviation, n − 1 weighted, of `means`; not a number for fewer than two.
pub fn spread(means: &[f64]) -> f64 {
    let mean = pairwise_sum(means) / means.len() as f64;
    let squares: Vec<f64> = means.iter().map(|m| (m - mean) * (m - mean)).collect();
    (pairwise_sum(&squares) / (means.len() as f64 - 1.0).max(0.0)).sqrt()
}

/// What the pair's rule reads of one loaded run.
#[derive(Debug, Clone, Copy)]
pub struct Loaded<'a> {
    /// Shape of the run's counts.
    pub shape: &'a [usize],
    /// Time-bin edges in µs.
    pub time_edges_us: &'a [f64],
    /// Proton charge in the camera exposure window.
    pub charge: f64,
}

/// The proton charge of the sample run over that of its open-beam run.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] if the two runs differ in the shape of their counts or
/// in any time-bin edge; [`PipelineError::InvalidParameter`] if a run's charge is not
/// positive and finite.
pub fn charge_ratio(sample: Loaded<'_>, open: Loaded<'_>) -> Result<f64, PipelineError> {
    if sample.shape != open.shape || sample.time_edges_us != open.time_edges_us {
        return Err(PipelineError::ShapeMismatch(
            "the sample and open-beam runs do not share time bins and pixels".into(),
        ));
    }
    if !(positive(sample.charge) && positive(open.charge)) {
        return Err(refusal(format!(
            "the proton charges of the sample and open-beam runs must be positive and finite, got {} and {}",
            plain(sample.charge),
            plain(open.charge)
        )));
    }
    Ok(sample.charge / open.charge)
}

/// The mean row and the mean column of the pixels of `found`, less those of `calibrated`.
///
/// A mask without pixels gives numbers that are not numbers.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] if the two masks differ in shape.
pub fn region_shift(
    found: ArrayView2<'_, bool>,
    calibrated: ArrayView2<'_, bool>,
) -> Result<(f64, f64), PipelineError> {
    if found.dim() != calibrated.dim() {
        return Err(PipelineError::ShapeMismatch(format!(
            "the found region is of {:?} pixels and the calibration's of {:?}",
            found.dim(),
            calibrated.dim()
        )));
    }
    let centre = |mask: ArrayView2<'_, bool>| {
        let (mut rows, mut columns, mut pixels) = (0_u64, 0_u64, 0_u64);
        for ((row, column), _) in mask.indexed_iter().filter(|(_, inside)| **inside) {
            rows += row as u64;
            columns += column as u64;
            pixels += 1;
        }
        (rows as f64 / pixels as f64, columns as f64 / pixels as f64)
    };
    let (here, there) = (centre(found), centre(calibrated));
    Ok((here.0 - there.0, here.1 - there.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Times, values, duration, entries dropped, the refusal and words of its text.
    type Refused<'a> = (&'a [f64], &'a [f64], f64, usize, NoMean, &'a str);

    fn text(result: Result<impl fmt::Debug, PipelineError>) -> String {
        match result {
            Err(PipelineError::InvalidParameter(text) | PipelineError::ShapeMismatch(text)) => text,
            other => panic!("not refused: {other:?}"),
        }
    }

    fn timed<'a>(times: &'a [f64], values: &'a [f64]) -> TimedLog<'a> {
        TimedLog {
            times,
            values,
            dropped: 0,
        }
    }

    #[test]
    fn small_charge_fractions_round_outward_in_scientific_notation() {
        assert_eq!(charge_fraction(2.0, 300_000.0, false), "6.66666e-06");
        assert_eq!(charge_fraction(9.999999e-5, 1.0, false), "9.99999e-05");
        let scale = 2_f64.powi(50);
        let a = 2_400_000_000_000_002.0 / scale;
        let b = 5_600_000_000_000_005.0 / scale;
        assert_eq!(
            [
                charge_fraction(a, a + b, false),
                charge_fraction(a + 2.0 * b, a + b, true),
            ],
            ["0.299999", "1.70001"]
        );
    }

    #[test]
    fn a_run_s_beam_is_its_charged_pulses_and_a_log_that_cannot_give_it_is_refused() {
        let camera = [Shutter {
            start_us: 1.0,
            end_us: 300.0,
            triggers: 1000.0,
        }];
        let times: Vec<_> = (0..1100).map(|i| i as f64 / 60.0).collect();
        let mut values = vec![17.0; 60];
        values.extend([2.0; 900]);
        values.extend([5.0; 40]);
        values.extend([0.0; 100]);
        let charge = |times: &[f64], values: &[f64], dropped| {
            ChargeLog::new("beam", times.to_vec(), values.to_vec(), dropped)
        };
        let state = timed(&[0.0, 1.0], &[0.0, 1.0]);
        let posts: Vec<_> = (0..20).map(f64::from).collect();
        let post_times: Vec<_> = posts.iter().map(|k| 1.0 + k * 0.8).collect();
        let expose = |log: &ChargeLog, state, counter, camera: &[Shutter]| {
            place_exposure(
                "beam",
                "frames",
                log,
                state,
                counter,
                camera,
                1.0 / 60.0,
                None,
            )
        };
        let log = charge(&times, &values, 0).unwrap();
        let ticks = [0, 1, 2, 3, 8, 9, 10, 11, 12].map(|i| f64::from(i) / 60.0);
        let uneven = charge(&ticks, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 0).unwrap();
        let nine = [Shutter {
            triggers: 9.0,
            ..camera[0]
        }];
        let active = timed(&[0.0], &[1.0]);
        let trace = [0, 1, 2, 3, 4, 12, 13, 14, 15, 16, 17, 18].map(|i| f64::from(i) / 60.0);
        let twelve = [Shutter {
            triggers: 12.0,
            ..camera[0]
        }];
        let trace_counter = timed(&trace[..5], &[0.0, 1.0, 2.0, 3.0, 4.0]);
        let trace_exposure = |log: &ChargeLog, setting| {
            place_exposure(
                "beam",
                "frames",
                log,
                active,
                trace_counter,
                &twelve,
                1.0 / 60.0,
                setting,
            )
        };
        for (all_charged, truth_pulses, fit_pulses, upper_charge) in
            [(false, 8.0, 1.0, 26.0), (true, 5.0, 12.0, 48.0)]
        {
            let values = trace.map(|t| if all_charged || t == 0.0 { 2.0 } else { 0.0 });
            let log = charge(&trace, &values, 0).unwrap();
            for (setting, size_source) in [
                (None, AcquisitionSize::WorstCase),
                (Some(timed(&[0.0], &[8.0])), AcquisitionSize::Setting),
            ] {
                let placed = trace_exposure(&log, setting).unwrap();
                assert_eq!(
                    (placed.pulses, placed.charge),
                    (fit_pulses, 2.0 * fit_pulses)
                );
                assert_eq!(
                    (placed.acquisition_max, placed.unlogged_pulses),
                    (8.0, 12.0)
                );
                assert_eq!(placed.acquisition_size, size_source);
                assert_eq!(placed.pulse_bounds, [0.0, 12.0]);
                assert_eq!(placed.charge_bounds, [0.0, upper_charge]);
                let [low, high] = placed.pulse_bounds;
                assert!((low..=high).contains(&truth_pulses));
                let [low, high] = placed.charge_bounds;
                assert!((low..=high).contains(&(2.0 * truth_pulses)));
                let note = placed.ambiguity("beam", "frames").unwrap();
                assert!(note.contains(if setting.is_some() {
                    "Each acquisition holds at most 8 triggers (logged camera setting), and at most one may run past the last entry."
                } else {
                    "these are worst-case bounds: one acquisition may hold up to 8 triggers"
                }));
            }
        }
        for setting in &[[0.0], [2.5], [f64::NAN], [f64::INFINITY]] {
            assert_eq!(
                text(trace_exposure(
                    &charge(&trace, &[2.0; 12], 0).unwrap(),
                    Some(timed(&[0.0], setting))
                )),
                "the exposure cannot be placed in beam: triggers per acquisition must be a positive, finite whole number"
            );
        }
        let four = [Shutter {
            triggers: 4.0,
            ..camera[0]
        }];
        let unit_charges = charge(&[0.0, 1.0, 2.0, 3.0], &[1.0; 4], 0).unwrap();
        let four_triggers = |setting| {
            place_exposure(
                "beam",
                "frames",
                &unit_charges,
                active,
                timed(&[0.0], &[0.0]),
                &four,
                1.0,
                setting,
            )
            .unwrap()
        };
        let late = four_triggers(Some(timed(&[8.0], &[1.0])));
        assert_eq!(
            (late.pulse_bounds, late.charge_bounds),
            ([0.0, 4.0], [0.0, 8.0])
        );
        assert_eq!(late.acquisition_size, AcquisitionSize::WorstCaseLateSetting);
        assert!(late.ambiguity("beam", "frames").unwrap().contains(
            "The camera's triggers-per-acquisition log starts after camera start, so these are \
             worst-case bounds: one acquisition may hold up to 4 triggers, and at most one may run \
             past the last entry."
        ));
        let absent = four_triggers(None);
        assert_eq!(
            (late.pulse_bounds, late.charge_bounds),
            (absent.pulse_bounds, absent.charge_bounds)
        );
        for (setting, maximum) in [
            (timed(&[-2.0, -1.0], &[4.0, 1.0]), 1.0),
            (timed(&[-2.0, -1.0, 1.0], &[4.0, 1.0, 2.0]), 2.0),
        ] {
            let placed = four_triggers(Some(setting));
            assert_eq!(
                (placed.acquisition_size, placed.acquisition_max),
                (AcquisitionSize::Setting, maximum)
            );
        }
        let missing_tick = [0, 2, 3, 4].map(|i| f64::from(i) / 60.0);
        let incomplete = charge(&missing_tick, &[1.0, 0.0, 0.0, 0.0], 0).unwrap();
        let placed = expose(
            &incomplete,
            active,
            timed(&missing_tick[..2], &[0.0, 1.0]),
            &four,
        )
        .unwrap();
        assert!(
            (placed.pulse_bounds[0]..=placed.pulse_bounds[1]).contains(&2.0),
            "{:?}",
            placed.pulse_bounds
        );
        assert!((placed.charge_bounds[0]..=placed.charge_bounds[1]).contains(&2.0));
        assert_eq!((placed.acquisition_max, placed.unlogged_pulses), (3.0, 4.0));
        assert_eq!((placed.pulses, placed.charge), (1.0, 1.0));
        assert_eq!(placed.pulse_bounds, [0.0, 4.0]);
        assert_eq!(placed.charge_bounds, [0.0, 5.0]);
        assert_eq!(
            placed.ambiguity("beam", "frames").unwrap(),
            "beam, frames frames: Up to 4 exposed pulses may be missing from the charge log: \
             1 pulse slot inside the window has no entry (0.017 s: 1 slot). The camera's triggers per \
             acquisition are not logged, so these are worst-case bounds: one acquisition may hold up \
             to 3 triggers, and at most one may run past the last entry. The fit uses 1 beam pulse and the window charge; \
             beam pulses lie in [0, 4]; \
             the charge lies in [0, 5] of the window charge."
        );
        let one_hz = |times: &[f64], values: &[f64], on, counter, triggers| {
            place_exposure(
                "beam",
                "frames",
                &charge(times, values, 0).unwrap(),
                timed(&[on], &[1.0]),
                counter,
                &[Shutter {
                    triggers,
                    ..camera[0]
                }],
                1.0,
                None,
            )
            .unwrap()
        };
        let seconds = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
        for (charges, count, interval) in [
            ([1.0, 2.0], &[0.0], "[0, 2.33334]"),
            ([1.0, 2.0], &[1.0], "[0.333333, 1.66667]"),
            ([1.0; 2], &[1.0], "[0.5, 1.5]"),
        ] {
            let placed = one_hz(&seconds[..2], &charges, 0.0, timed(&[1.0], count), 2.0);
            let note = placed.ambiguity("beam", "frames").unwrap();
            assert!(
                note.ends_with(&format!("{interval} of the window charge.")),
                "{note}"
            );
        }
        let charges = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for counter in [
            timed(&[0.0, 4.0, 5.0, 6.0], &[0.0, 1.0, 2.0, 3.0]),
            timed(&[0.0, 3.0, 4.0, 5.0, 6.0], &[0.0, 0.0, 1.0, 2.0, 3.0]),
        ] {
            let e = one_hz(&seconds, &charges, 0.0, counter, 8.0);
            assert_eq!(
                (
                    e.acquisition_max,
                    e.unlogged_pulses,
                    e.pulse_bounds,
                    e.charge_bounds
                ),
                (5.0, 5.0, [0.0, 8.0], [0.0, 9.0])
            );
        }
        let entry_at_start = one_hz(
            &seconds,
            &charges,
            0.0,
            timed(&[3.5, 4.5, 5.5], &[1.0, 2.0, 3.0]),
            8.0,
        );
        let [gap_at_start, gap_half_period_before] = [1.0, 1.5].map(|on| {
            one_hz(
                &[0.0, 2.0, 3.0, 4.0, 5.0],
                &[1.0, 1.0, 0.0, 0.0, 0.0],
                on,
                timed(&[1.0, 2.5], &[0.0, 1.0]),
                4.0,
            )
        });
        assert_eq!(gap_half_period_before.charge_gaps, [(1.0, 1.0)]);
        assert_eq!(
            [entry_at_start, gap_at_start].map(|e| (
                e.acquisition_max,
                e.unlogged_pulses,
                e.pulse_bounds,
                e.charge_bounds,
            )),
            [
                (5.0, 5.0, [0.0, 8.0], [0.0, 9.0]),
                (3.0, 4.0, [0.0, 4.0], [0.0, 5.0]),
            ]
        );
        let leading = one_hz(
            &[3.0, 4.0, 5.0, 6.0],
            &[1.0; 4],
            0.0,
            timed(&[0.0, 1.0], &[0.0, 1.0]),
            4.0,
        );
        assert_eq!(leading.charge_gaps, [(0.0, 3.0)]);
        assert_eq!(
            (leading.acquisition_max, leading.unlogged_pulses),
            (3.0, 4.0)
        );
        let split = one_hz(
            &[0.0, 1.0, 12.0, 13.0],
            &[1.0; 4],
            0.0,
            timed(&[3.0, 5.0, 6.0], &[2.0, 2.0, 3.0]),
            4.0,
        );
        assert_eq!(split.charge_gaps, [(2.0, 10.0)]);
        assert_eq!((split.acquisition_max, split.unlogged_pulses), (1.0, 4.0));
        let large_charge = one_hz(
            &[0.0, 1.0, 2.0, 3.0],
            &[1.0, 1.0, 1.0, 1e30],
            0.0,
            timed(&[1.0], &[1.0]),
            4.0,
        );
        assert_eq!(large_charge.charge_bounds[0], 1.0);
        let alternating = one_hz(
            &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            &[1.0; 8],
            0.0,
            timed(&[0.0], &[0.0]),
            4.0,
        );
        assert!(alternating.ambiguity("beam", "frames").unwrap().contains(
            "7 pulse slots inside the window have no entry (1.000 s: 1 slot, 3.000 s: 1 slot, \
             5.000 s: 1 slot, 7.000 s: 1 slot, 9.000 s: 1 slot, and 2 more)"
        ));
        let skipped = timed(&[7.5 / 60.0], &[2.0]);
        let placed = expose(&uneven, active, skipped, &nine).unwrap();
        assert_eq!(placed.acquisition_max, 7.0);
        assert_eq!(
            (placed.pulses, placed.charge, placed.unplaced_entries),
            (1.0, 1.0, 0.0)
        );
        assert!(placed.pulse_bounds[1] >= 5.0, "{:?}", placed.pulse_bounds);
        assert!(placed.charge_bounds[1] >= 5.0, "{:?}", placed.charge_bounds);
        assert_eq!(placed.unlogged_pulses, 9.0);
        assert_eq!(placed.pulse_bounds, [0.0, 9.0]);
        assert_eq!(placed.charge_bounds, [0.0, 10.0]);
        let period = 1.0 / 60.0;
        let triggered_ticks = [0, 1, 2, 3, 4, 5, 9, 10];
        let logged_ticks = [1, 2, 3, 4, 5, 6, 7, 8];
        for charged_ticks in [[0, 1, 9, 10], [1, 6, 7, 8]] {
            let values = logged_ticks.map(|tick| f64::from(charged_ticks.contains(&tick)));
            for (start_tick, leading_gaps) in [(0.0, 1), (0.3, 1), (0.7, 0)] {
                let triggered: Vec<_> = triggered_ticks
                    .into_iter()
                    .filter(|&tick| f64::from(tick) >= start_tick)
                    .collect();
                let truth = triggered
                    .iter()
                    .filter(|tick| charged_ticks.contains(tick))
                    .count() as f64;
                let bounds = [0.0, 1.0, 1000.0, 12345.678].map(|origin| {
                    let time = |tick: f64| origin + tick / 60.0;
                    let times = logged_ticks.map(|tick| time(f64::from(tick)));
                    let placed = place_exposure(
                        "beam",
                        "frames",
                        &charge(&times, &values, 0).unwrap(),
                        timed(&[time(start_tick)], &[1.0]),
                        timed(&[0.0, 2.0, 8.0].map(time), &[0.0, 1.0, 3.0]),
                        &[Shutter {
                            triggers: triggered.len() as f64,
                            ..camera[0]
                        }],
                        period,
                        None,
                    )
                    .unwrap();
                    for [low, high] in [placed.pulse_bounds, placed.charge_bounds] {
                        assert!(
                            (low..=high).contains(&truth),
                            "origin {origin}, start {start_tick}, truth {truth}, bounds [{low}, {high}]"
                        );
                    }
                    assert_eq!(
                        placed.charge_gaps.len(),
                        leading_gaps,
                        "origin {origin}, start {start_tick}"
                    );
                    (placed.pulse_bounds, placed.charge_bounds)
                });
                assert_eq!(bounds, [bounds[0]; 4], "start {start_tick}");
            }
        }
        let counter = timed(&post_times, &posts);
        for period in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let refused = place_exposure(
                "beam", "frames", &log, state, counter, &camera, period, None,
            );
            assert!(text(refused).contains("pulse period must be positive and finite"));
        }
        let placed = expose(&log, state, counter, &camera).unwrap();
        assert_eq!(
            (placed.entries, placed.pulses, placed.charge),
            (1040, 940.0, 2000.0)
        );
        assert_eq!(
            (placed.unplaced_entries, placed.unlogged_pulses),
            (40.0, 981.0)
        );
        assert_eq!(placed.unlogged_pulses, placed.acquisition_max);
        assert!(placed.charge_gaps.is_empty());
        assert_eq!(placed.pulse_bounds, [0.0, 1000.0]);
        assert_eq!(placed.charge_bounds, [0.0, 6905.0]);
        assert_eq!(
            placed.shutters,
            [Shutter {
                triggers: 940.0,
                ..camera[0]
            }]
        );

        let mut paused = times.clone();
        for t in &mut paused[600..] {
            *t += 30.0;
        }
        let paused_log = charge(&paused, &values, 0).unwrap();
        let mut delayed_times = post_times.clone();
        let mut delayed_posts = posts.clone();
        delayed_times.remove(11);
        delayed_posts.remove(11);
        for t in &mut delayed_times[11..] {
            *t += 30.0;
        }
        let paused_counter = timed(&delayed_times, &delayed_posts);
        let placed = expose(&paused_log, state, paused_counter, &camera).unwrap();
        assert_eq!(placed.counter_steps, [(delayed_times[11], 2.0)]);
        assert_eq!(placed.charge_gaps, [(10.0, 1800.0)]);
        assert_eq!(placed.unlogged_pulses, 1000.0);
        assert_eq!(placed.pulse_bounds, [0.0, 1000.0]);
        assert_eq!(placed.charge_bounds, [0.0, 7000.0]);
        let placed = place_exposure(
            "beam",
            "frames",
            &paused_log,
            state,
            paused_counter,
            &camera,
            period,
            Some(timed(&[0.0], &[50.0])),
        )
        .unwrap();
        assert_eq!(placed.unlogged_pulses, 200.0);
        assert_eq!(placed.pulse_bounds, [700.0, 1000.0]);
        assert_eq!(placed.charge_bounds, [1400.0, 3000.0]);
        let short = charge(&paused[..1050], &values[..1050], 0).unwrap();
        let advanced = timed(&[1.0, 42.0], &[0.0, 31.0]);
        assert!(
            text(expose(&short, state, advanced, &camera))
                .contains("990 proton-charge entries for 1000 camera triggers")
        );
        let bad = |state, counter| text(expose(&log, state, counter, &camera));
        for (state, counter, message) in [
            (timed(&[], &[]), counter, "no acquisition-state entries"),
            (timed(&[0.0], &[0.0]), counter, "never nonzero"),
            (timed(&[0.0], &[f64::NAN]), counter, "value is not finite"),
            (
                timed(&[2.0, 1.0], &[0.0, 1.0]),
                counter,
                "times are not finite or go back",
            ),
            (
                timed(&[0.0], &[]),
                counter,
                "times and values differ in length",
            ),
            (state, timed(&[0.5], &[1.0]), "no counter posts"),
            (state, timed(&[1.0], &[-1.0]), "goes down"),
            (state, timed(&[1.0], &[1.5]), "whole number"),
            (state, timed(&[1.0, 2.0], &[1.0, 0.0]), "goes down"),
            (state, timed(&[1.0], &[f64::INFINITY]), "not finite"),
            (
                state,
                timed(&[19.0], &[0.0]),
                "post at 19 s is after the charge log's end at 18.31",
            ),
        ] {
            let message_text = bad(state, counter);
            assert!(message_text.contains(message), "{message_text}");
        }
        for (times, values, dropped, message) in [
            (&[0.0][..], &[][..], 0, "times and values differ in length"),
            (&[0.0], &[-2.0], 0, "negative or not finite"),
            (&[0.0], &[f64::NAN], 0, "negative or not finite"),
            (&[f64::NAN], &[1.0], 0, "times are not finite"),
            (&[1.0, 0.0], &[1.0; 2], 0, "go back"),
            (&[0.0], &[1.0], 1, "lost 1 corrupt proton-charge entries"),
        ] {
            assert!(text(charge(times, values, dropped)).contains(message));
        }
        let short_log = charge(&[0.0, 1.0, 2.0, 3.0, 4.0], &[17.0, 0.0, 2.0, 1.0, 4.0], 0).unwrap();
        let shutters = [
            Shutter {
                triggers: 4.0,
                ..camera[0]
            },
            Shutter {
                start_us: 320.0,
                end_us: 400.0,
                triggers: 4.0,
            },
        ];
        // A pause separates the last two charge entries on the 60 Hz clock.
        let ticks = [0, 1, 2, 60].map(|i| 1.0 + f64::from(i) / 60.0);
        let sparse = charge(&ticks, &[1.0, 0.0, 0.0, 0.0], 0).unwrap();
        let placed = expose(&sparse, state, timed(&[0.0, 2.0], &[0.0, 4.0]), &shutters).unwrap();
        assert_eq!(placed.counter_steps, [(2.0, 4.0)]);
        assert_eq!((placed.acquisition_max, placed.unlogged_pulses), (4.0, 4.0));
        assert_eq!(placed.pulse_bounds, [0.0, 4.0]);
        assert_eq!(placed.charge_bounds, [0.0, 5.0]);
        assert!(placed.ambiguity("beam", "frames").is_some());

        let gaps = timed(&[0.0, 1.0, 2.0, 4.0], &[70.0, 0.0, 2.0, 5.0]);
        let placed = expose(&short_log, state, gaps, &shutters).unwrap();
        assert_eq!(
            (placed.unplaced_entries, placed.unlogged_pulses),
            (0.0, 4.0)
        );
        assert_eq!(placed.counter_steps, [(2.0, 2.0), (4.0, 3.0)]);
        assert_eq!(
            (placed.pulse_bounds, placed.charge_bounds),
            ([0.0, 4.0], [0.0, 23.0])
        );
        assert_eq!(
            placed.shutters,
            shutters.map(|s| Shutter { triggers: 3.0, ..s })
        );
        assert_eq!(
            placed.ambiguity("beam", "frames").unwrap(),
            "beam, frames frames: Up to 4 exposed pulses may be missing from the charge log: \
             177 pulse slots inside the window have no entry (1.017 s: 59 slots, 2.017 s: 59 slots, \
             3.017 s: 59 slots). The camera's triggers per acquisition are not logged, so these are \
             worst-case bounds: one acquisition may hold up to 4 triggers, and at most one may run past the last entry. \
             Counter steps above one: 2.000 s: +2, 4.000 s: +3. The fit uses 3 beam pulses and the window charge; \
             beam pulses lie in [0, 4]; \
             the charge lies in [0, 3.28572] of the window charge."
        );
        let mut dark = vec![0.0; 1100];
        dark[0] = 1.0;
        assert!(
            text(expose(
                &charge(&times, &dark, 0).unwrap(),
                state,
                counter,
                &camera
            ))
            .contains("window holds no charge")
        );
        assert!(text(expose(&log, state, counter, &[])).contains("no shutter"));
        for triggers in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                text(expose(
                    &log,
                    state,
                    counter,
                    &[Shutter {
                        triggers,
                        ..camera[0]
                    }]
                ))
                .contains("positive and finite")
            );
        }
        // Two pixels of rows 1 and 2 in column 3, against one at row 0, column 1.
        let mut found = ndarray::Array2::from_elem((4, 5), false);
        found[[1, 3]] = true;
        found[[2, 3]] = true;
        let mut calibrated = ndarray::Array2::from_elem((4, 5), false);
        calibrated[[0, 1]] = true;
        let shift =
            |calibrated: &ndarray::Array2<bool>| region_shift(found.view(), calibrated.view());
        assert_eq!(shift(&calibrated).unwrap(), (1.5, 2.0));
        let none = shift(&ndarray::Array2::from_elem((4, 5), false)).unwrap();
        assert!(none.0.is_nan() && none.1.is_nan());
        let other = shift(&ndarray::Array2::from_elem((5, 4), true));
        assert!(matches!(other, Err(PipelineError::ShapeMismatch(_))));
        assert_eq!(
            text(other),
            "the found region is of (4, 5) pixels and the calibration's of (5, 4)"
        );
        let edges = [0.0, 1.0, 2.0];
        let loaded = |shape, time_edges_us, charge| Loaded {
            shape,
            time_edges_us,
            charge,
        };
        let sample = loaded(&[2, 3, 3], &edges, 5.0);
        assert_eq!(
            charge_ratio(sample, loaded(&[2, 3, 3], &edges, 4.0)).unwrap(),
            1.25
        );
        for other in [
            loaded(&[2, 3, 4], &edges, 4.0),
            loaded(&[2, 3, 3], &[0.0, 1.0, 2.5], 4.0),
            loaded(&[2, 3, 3], &[0.0, 1.0], 4.0),
            loaded(&[2, 3, 3], &[0.0, 1.0, f64::NAN], 4.0),
        ] {
            let refused = charge_ratio(sample, other);
            assert!(matches!(refused, Err(PipelineError::ShapeMismatch(_))));
            assert_eq!(
                text(refused),
                "the sample and open-beam runs do not share time bins and pixels"
            );
        }
        for charges in [
            (f64::NAN, 4.0),
            (5.0, 0.0),
            (5.0, f64::INFINITY),
            (-5.0, 4.0),
        ] {
            let sample = loaded(&[2, 3, 3], &edges, charges.0);
            let refused = charge_ratio(sample, loaded(&[2, 3, 3], &edges, charges.1));
            assert!(matches!(refused, Err(PipelineError::InvalidParameter(_))));
            let expected = "the proton charges of the sample and open-beam runs must be positive and finite, got ";
            assert!(text(refused).starts_with(expected), "{charges:?}");
        }
    }

    #[test]
    fn a_logged_value_s_mean_weights_each_value_by_the_time_it_holds_within_the_run() {
        // Over a 10 s run: 27 for 2 s then 29 for 8 s; 0 before the run counts for nothing;
        // one value holds throughout; 31 until 9 s, then 41.
        let logs: [(&[f64], &[f64], f64); 5] = [
            (&[0.0, 2.0], &[27.0, 29.0], 28.6),
            (&[-10.0, 0.0], &[0.0, 29.0], 29.0),
            (&[0.0], &[30.0], 30.0),
            (&[-5.0], &[30.0], 30.0),
            (&[0.0, 9.0], &[31.0, 41.0], 32.0),
        ];
        for (times, values, mean) in logs {
            let found = run_mean(times, values, 10.0, 0).unwrap();
            assert!((found - mean).abs() < 1e-12, "{times:?}: {found}");
        }
        // A value logged after the run's end holds for no time.
        assert_eq!(run_mean(&[0.0, 12.0], &[30.0, 99.0], 10.0, 0), Ok(30.0));
        let means = [28.6, 29.0, 30.0, 32.0];
        // The mean is 29.9 and the squared deviations sum to 6.92.
        assert!((spread(&means) - (6.92_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert!(spread(&[30.0]).is_nan() && spread(&[]).is_nan());
        assert_eq!(spread(&[30.0, 30.0]), 0.0);
        let refused: [Refused<'_>; 11] = [
            (&[], &[], 10.0, 0, NoMean::Corrupt, "is empty or corrupt"),
            (&[0.0], &[30.0], 10.0, 2, NoMean::Corrupt, ""),
            (&[0.0], &[f64::NAN], 10.0, 0, NoMean::Corrupt, ""),
            (&[f64::INFINITY], &[30.0], 10.0, 0, NoMean::Corrupt, ""),
            (&[0.0, 1.0], &[30.0], 10.0, 0, NoMean::Corrupt, ""),
            (
                &[0.0, 5.0, 4.0],
                &[1.0, 2.0, 3.0],
                10.0,
                0,
                NoMean::Disordered,
                "is out of order or its run has no duration",
            ),
            (&[0.0], &[30.0], 0.0, 0, NoMean::Disordered, ""),
            (&[0.0], &[30.0], f64::NAN, 0, NoMean::Disordered, ""),
            (
                &[3.0],
                &[30.0],
                10.0,
                0,
                NoMean::Late(3.0),
                "starts 3 s after the run, so its mean misses the start",
            ),
            (
                &[12.0],
                &[30.0],
                10.0,
                0,
                NoMean::Late(12.0),
                "starts 12 s after the run, so its mean misses the start",
            ),
            (
                &[1234.5],
                &[30.0],
                10.0,
                0,
                NoMean::Late(1234.5),
                "starts 1.23e+03 s after the run, so its mean misses the start",
            ),
        ];
        for (times, values, duration, dropped, why, said) in refused {
            let found = run_mean(times, values, duration, dropped);
            assert_eq!(found, Err(why), "{times:?} {values:?} {duration}");
            assert!(why.to_string().contains(said));
        }
        assert_eq!(
            NoMean::Outside.text("TC2 of run.nxs.h5"),
            "the log TC2 of run.nxs.h5 records nothing during the run"
        );
    }
}
