//! The flight path at which a reference foil, read as a sample, reads its own temperature.

use std::cmp::Ordering;

use super::{compensated_sum, cube, plain, root_sum_squares};
use crate::error::PipelineError;

/// Largest reference gap accepted, in sd of the reference's reading.
pub const GAP_TOLERANCE: f64 = 0.1;
/// First step of the search, relative to its start.
pub const LENGTH_PROBE: f64 = 2e-4;
/// Largest secant step of the search, relative to its start.
pub const LENGTH_STEP: f64 = 1.6e-3;
/// Farthest the search goes from its start, relative to it.
pub const LENGTH_REACH: f64 = 4e-3;
/// Narrowest bracket of the search, relative to its start.
pub const LENGTH_RESOLUTION: f64 = 1e-7;
/// Most trials of the search.
pub const MAX_TRIALS: usize = 10;
/// Half-width in m, about a bracket's anchor, of the trials whose line gives the gap's slope, root and scatter.
pub const GAP_LINE_HALF_WIDTH_M: f64 = 0.015;
/// A trial is within tolerance when its gap is at most this many times its line's scatter.
pub const GAP_NOISE_FACTOR: f64 = 2.0;
/// Fewest trials whose scatter about their line sets the noise tolerance.
pub const GAP_NOISE_TRIALS: usize = 5;
/// 0.90 quantiles of F(1, n − 3) for n = 4..10 trials.
pub const GAP_CURVATURE_F: [f64; 7] = [39.86, 8.53, 5.54, 4.54, 4.06, 3.78, 3.59];
/// 0.999 quantiles of F(1, n − 3) for n = 4..10 trials.
pub const GAP_SLOPE_CURVATURE_F: [f64; 7] = [405284.07, 998.5, 167.03, 74.14, 47.18, 35.51, 29.25];

/// One flight path tried and the reference's gap there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trial {
    /// The flight path in m.
    pub flight_path_m: f64,
    /// The reference's reading less its temperature in K; NaN where it could not be read.
    pub gap_k: f64,
    /// That reading's sd in K; NaN where it could not be read.
    pub sigma_k: f64,
}

/// What reading the reference at one flight path gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Gap {
    /// The reading less the reference temperature and its sd, in K; unreadable unless both are finite and the sd is 0 or more.
    Read {
        /// The gap in K.
        gap_k: f64,
        /// The reading's sd in K.
        sigma_k: f64,
    },
    /// Why the reference could not be read there.
    Unreadable(String),
}

/// The straight line of gap against flight path through some trials.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GapLine {
    /// The line's slope in K/m.
    pub slope_k_per_m: f64,
    /// The slope's sd in K/m.
    pub slope_sd_k_per_m: f64,
    /// The flight path in m at which the line reaches 0.
    pub root_m: f64,
    /// The trials' scatter about the line in K; 0 for two trials.
    pub noise_k: f64,
    /// The root's sd in m.
    pub root_sd_m: f64,
    /// Trials on the line.
    pub trials: usize,
    /// The F of a parabola against the line; 0 below four trials.
    pub curvature_f: f64,
}

/// The trials of a search and what it kept.
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroGap {
    /// Every flight path tried, in the order tried.
    pub trials: Vec<Trial>,
    /// Index of the kept trial; `None` when none is kept.
    pub chosen: Option<usize>,
    /// Why no trial is kept.
    pub reason: Option<String>,
    /// The line that kept the trial, else the line about it.
    pub line: Option<GapLine>,
}

/// The larger of two numbers, the first unless the second is greater.
fn larger(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// The smaller of two numbers, the first unless the second is less.
fn smaller(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// The first item whose key no other's is below.
fn first_least<T: Copy>(items: impl IntoIterator<Item = T>, key: impl Fn(T) -> f64) -> Option<T> {
    let mut best: Option<(T, f64)> = None;
    for item in items {
        let value = key(item);
        if best.is_none_or(|(_, least)| value < least) {
            best = Some((item, value));
        }
    }
    best.map(|(item, _)| item)
}

/// The first item whose key no other's is above.
fn first_most<T: Copy>(items: impl IntoIterator<Item = T>, key: impl Fn(T) -> f64) -> Option<T> {
    let mut best: Option<(T, f64)> = None;
    for item in items {
        let value = key(item);
        if best.is_none_or(|(_, most)| value > most) {
            best = Some((item, value));
        }
    }
    best.map(|(item, _)| item)
}

fn ascending(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// The straight line of gap against flight path through the read trials within `half_width_m` of `center_m`.
///
/// # Returns
/// `None` for fewer than two such trials, or a line that is flat.
pub fn gap_line(trials: &[Trial], center_m: f64, half_width_m: f64) -> Option<GapLine> {
    // The margin keeps a trial a full half width away, up to rounding, inside.
    let reach = half_width_m * (1.0 + 1e-9);
    let points: Vec<(f64, f64)> = trials
        .iter()
        .filter(|trial| trial.gap_k.is_finite() && (trial.flight_path_m - center_m).abs() <= reach)
        .map(|trial| (trial.flight_path_m, trial.gap_k))
        .collect();
    let n = points.len();
    if n < 2 {
        return None;
    }
    let count = n as f64;
    let mean_l = compensated_sum(points.iter().map(|&(length, _)| length)) / count;
    let mean_g = compensated_sum(points.iter().map(|&(_, gap)| gap)) / count;
    let sxx = compensated_sum(
        points
            .iter()
            .map(|&(length, _)| (length - mean_l) * (length - mean_l)),
    );
    if sxx == 0.0 {
        return None;
    }
    let slope = compensated_sum(
        points
            .iter()
            .map(|&(length, gap)| (length - mean_l) * (gap - mean_g)),
    ) / sxx;
    if slope == 0.0 || !slope.is_finite() {
        return None;
    }
    let root = mean_l - mean_g / slope;
    let left_line: Vec<f64> = points
        .iter()
        .map(|&(length, gap)| gap - mean_g - slope * (length - mean_l))
        .collect();
    let residuals = compensated_sum(left_line.iter().map(|r| r * r));
    let noise = if n > 2 {
        (residuals / (count - 2.0)).sqrt()
    } else {
        0.0
    };
    // The sd of the abscissa where a fitted line reaches 0 (inverse prediction).
    let from_mean = root - mean_l;
    let root_sd = noise / slope.abs() * (1.0 / count + from_mean * from_mean / sxx).sqrt();
    let mut curvature = 0.0;
    let scale = points
        .iter()
        .fold(f64::NEG_INFINITY, |most, &(_, gap)| larger(most, gap.abs()));
    // Scatter at rounding level is no evidence of curvature.
    let rounding = 1e3 * f64::EPSILON * scale;
    if n > 3 && residuals > count * (rounding * rounding) {
        // The quadratic term adds the part of x² orthogonal to 1 and x.
        let x: Vec<f64> = points
            .iter()
            .map(|&(length, _)| (length - mean_l) / GAP_LINE_HALF_WIDTH_M)
            .collect();
        let sx2 = compensated_sum(x.iter().map(|v| v * v));
        let sx3 = compensated_sum(x.iter().map(|&v| cube(v)));
        let q: Vec<f64> = x
            .iter()
            .map(|v| v * v - sx2 / count - v * sx3 / sx2)
            .collect();
        let qq = compensated_sum(q.iter().map(|w| w * w));
        if qq > 0.0 {
            let share = compensated_sum(q.iter().zip(&left_line).map(|(w, r)| w * r)) / qq;
            let left = compensated_sum(q.iter().zip(&left_line).map(|(w, r)| {
                let rest = r - share * w;
                rest * rest
            }));
            let explained = share * share * qq;
            curvature = if left > 0.0 {
                explained / (left / (count - 3.0))
            } else if explained > 0.0 {
                f64::INFINITY
            } else {
                0.0
            };
        }
    }
    Some(GapLine {
        slope_k_per_m: slope,
        slope_sd_k_per_m: noise / sxx.sqrt(),
        root_m: root,
        noise_k: noise,
        root_sd_m: root_sd,
        trials: n,
        curvature_f: curvature,
    })
}

/// Whether a parabola fits `line`'s trials better than the line, above `quantiles` of F for n = 4..10 trials.
pub fn curved(line: &GapLine, quantiles: &[f64; 7]) -> bool {
    line.trials > 3 && line.curvature_f > quantiles[line.trials.min(10) - 4]
}

/// The line that gives the gap's slope at `length_m`: through the most read trials nearest it not decisively curved.
///
/// # Returns
/// `None` when no such line has three trials.
pub fn slope_line(trials: &[Trial], length_m: f64) -> Option<GapLine> {
    let mut nearest: Vec<Trial> = trials
        .iter()
        .filter(|trial| trial.gap_k.is_finite())
        .copied()
        .collect();
    nearest.sort_by(|a, b| {
        ascending(
            (a.flight_path_m - length_m).abs(),
            (b.flight_path_m - length_m).abs(),
        )
    });
    (3..=nearest.len()).rev().find_map(|n| {
        gap_line(&nearest[..n], length_m, f64::INFINITY)
            .filter(|line| !curved(line, &GAP_SLOPE_CURVATURE_F))
    })
}

/// The gap's slope in K/m at the kept trial: its slope line's, else the secant to the nearest other read trial.
///
/// # Returns
/// `None` when no other trial read the reference, or `chosen` is no trial.
pub fn gap_slope(trials: &[Trial], chosen: usize) -> Option<f64> {
    let kept = *trials.get(chosen)?;
    if let Some(line) = slope_line(trials, kept.flight_path_m) {
        return Some(line.slope_k_per_m);
    }
    let others = trials
        .iter()
        .enumerate()
        .filter(|&(i, trial)| i != chosen && trial.gap_k.is_finite())
        .map(|(_, trial)| *trial);
    let other = first_least(others, |trial| {
        (trial.flight_path_m - kept.flight_path_m).abs()
    })?;
    Some((other.gap_k - kept.gap_k) / (other.flight_path_m - kept.flight_path_m))
}

/// The flight path's sd in m at the kept trial.
///
/// The kept reading's sd with `temperature_sd_k`, over the gap's slope, combined with the
/// slope line's root sd and the kept trial's distance from that root.
///
/// # Returns
/// `None` for a gap without a slope.
pub fn flight_path_sd(trials: &[Trial], chosen: usize, temperature_sd_k: f64) -> Option<f64> {
    let kept = *trials.get(chosen)?;
    let slope = gap_slope(trials, chosen)?;
    if slope == 0.0 || !slope.is_finite() {
        return None;
    }
    let (root_sd, offset) = match slope_line(trials, kept.flight_path_m) {
        Some(line) => (line.root_sd_m, kept.flight_path_m - line.root_m),
        None => (0.0, 0.0),
    };
    let reading = root_sum_squares(&[kept.sigma_k, temperature_sd_k]);
    Some(root_sum_squares(&[reading / slope.abs(), root_sd, offset]))
}

/// What a check of the trials for one within tolerance gave.
enum Accepted {
    /// A trial is kept, with the line that kept it.
    Kept(usize, Option<GapLine>),
    /// The reference was read at the line's root.
    ReadAtRoot,
    /// No trial is within tolerance.
    No,
}

struct Search<'a> {
    gap_of: &'a mut dyn FnMut(f64) -> Result<Gap, PipelineError>,
    trials: Vec<Trial>,
    failures: Vec<String>,
    start_m: f64,
    low: f64,
    high: f64,
    resolution: f64,
}

impl Search<'_> {
    /// Reads the reference at `length`; whether it could be read.
    fn run(&mut self, length: f64) -> Result<bool, PipelineError> {
        let (gap_k, sigma_k, read) = match (self.gap_of)(length)? {
            Gap::Read { gap_k, sigma_k }
                if gap_k.is_finite() && sigma_k.is_finite() && sigma_k >= 0.0 =>
            {
                (gap_k, sigma_k, true)
            }
            // An infinite sd would put any gap within tolerance.
            Gap::Read { gap_k, sigma_k } => {
                self.failures.push(format!(
                    "at {length:.6} m the reference reading gave {} K, sd {} K",
                    plain(gap_k),
                    plain(sigma_k)
                ));
                (f64::NAN, f64::NAN, false)
            }
            Gap::Unreadable(reason) => {
                self.failures.push(format!("at {length:.6} m {reason}"));
                (f64::NAN, f64::NAN, false)
            }
        };
        self.trials.push(Trial {
            flight_path_m: length,
            gap_k,
            sigma_k,
        });
        Ok(read)
    }

    fn tried(&self, length: f64) -> bool {
        self.trials
            .iter()
            .any(|trial| (trial.flight_path_m - length).abs() <= self.resolution)
    }

    fn read(&self) -> Vec<usize> {
        (0..self.trials.len())
            .filter(|&i| self.trials[i].gap_k.is_finite())
            .collect()
    }

    /// Whether `length` lies between two failed trials with no read trial nearer on either side.
    fn blocked(&self, length: f64) -> bool {
        let below = self.trials.iter().filter(|t| t.flight_path_m < length);
        let above = self.trials.iter().filter(|t| t.flight_path_m > length);
        let left = first_most(below, |t| t.flight_path_m);
        let right = first_least(above, |t| t.flight_path_m);
        matches!((left, right), (Some(left), Some(right)) if left.gap_k.is_nan() && right.gap_k.is_nan())
    }

    /// The read neighbours whose gaps change sign, nearest the start.
    fn bracket(&self) -> Option<(usize, usize)> {
        let mut ordered = self.read();
        ordered.sort_by(|&i, &j| {
            ascending(self.trials[i].flight_path_m, self.trials[j].flight_path_m)
        });
        let pairs: Vec<(usize, usize)> = ordered
            .windows(2)
            .map(|pair| (pair[0], pair[1]))
            .filter(|&(i, j)| self.trials[i].gap_k * self.trials[j].gap_k <= 0.0)
            .collect();
        first_least(pairs, |(i, j)| {
            (self.trials[i].flight_path_m + self.trials[j].flight_path_m - 2.0 * self.start_m).abs()
        })
    }

    /// The bracket's end with the smaller gap.
    fn anchor(&self, pair: (usize, usize)) -> usize {
        if self.trials[pair.1].gap_k.abs() < self.trials[pair.0].gap_k.abs() {
            pair.1
        } else {
            pair.0
        }
    }

    /// A line through three or more trials about the anchor, sloping as the bracket does.
    fn line_in(&self, pair: (usize, usize)) -> Option<GapLine> {
        let center = self.trials[self.anchor(pair)].flight_path_m;
        let line = gap_line(&self.trials, center, GAP_LINE_HALF_WIDTH_M)?;
        let rise = self.trials[pair.1].gap_k - self.trials[pair.0].gap_k;
        if line.trials < 3 || line.slope_k_per_m * rise <= 0.0 {
            return None;
        }
        Some(line)
    }

    fn finish(self, index: usize, line: Option<GapLine>) -> ZeroGap {
        let center = self.trials[index].flight_path_m;
        let line = line.or_else(|| gap_line(&self.trials, center, GAP_LINE_HALF_WIDTH_M));
        ZeroGap {
            trials: self.trials,
            chosen: Some(index),
            reason: None,
            line,
        }
    }

    fn ended(self, mut reason: String) -> ZeroGap {
        if !self.failures.is_empty() {
            reason.push_str("; trials that could not read: ");
            reason.push_str(&self.failures.join("; "));
        }
        ZeroGap {
            trials: self.trials,
            chosen: None,
            reason: Some(reason),
            line: None,
        }
    }

    /// The trial within tolerance, or a read at the line's root where none was made.
    fn accept(&mut self) -> Result<Accepted, PipelineError> {
        let trials = &self.trials;
        let read = self.read();
        let own = read
            .iter()
            .copied()
            .filter(|&i| trials[i].gap_k.abs() <= GAP_TOLERANCE * trials[i].sigma_k);
        let nearest = first_least(own, |i| {
            if trials[i].sigma_k > 0.0 {
                trials[i].gap_k.abs() / trials[i].sigma_k
            } else {
                0.0
            }
        });
        if let Some(index) = nearest {
            return Ok(Accepted::Kept(index, None));
        }
        let Some(pair) = self.bracket() else {
            return Ok(Accepted::No);
        };
        let Some(line) = self.line_in(pair) else {
            return Ok(Accepted::No);
        };
        let (llo, lhi) = (trials[pair.0].flight_path_m, trials[pair.1].flight_path_m);
        let (root, center) = (line.root_m, trials[self.anchor(pair)].flight_path_m);
        let reach = larger(self.resolution, line.root_sd_m);
        // A bracket narrower than the root sd does not place the root: the root need only lie within its sd of it.
        if !(llo - reach <= root && root <= lhi + reach) {
            return Ok(Accepted::No);
        }
        if line.trials < GAP_NOISE_TRIALS || curved(&line, &GAP_CURVATURE_F) {
            return Ok(Accepted::No);
        }
        let tolerance = GAP_NOISE_FACTOR * line.noise_k;
        let at_root: Vec<usize> = read
            .iter()
            .copied()
            .filter(|&i| {
                let length = trials[i].flight_path_m;
                (length - root).abs() <= reach && llo <= length && length <= lhi
            })
            .collect();
        let kept = at_root
            .iter()
            .copied()
            .filter(|&i| trials[i].gap_k.abs() <= tolerance);
        if let Some(index) = first_least(kept, |i| (trials[i].flight_path_m - root).abs()) {
            return Ok(Accepted::Kept(index, Some(line)));
        }
        if at_root.is_empty()
            && trials.len() < MAX_TRIALS
            && self.low <= root
            && root <= self.high
            && !self.tried(root)
            && (root - center).abs() <= GAP_LINE_HALF_WIDTH_M
        {
            self.run(root)?;
            return Ok(Accepted::ReadAtRoot);
        }
        Ok(Accepted::No)
    }

    /// The middle of the widest interval between trials inside the bracket, readable or not.
    fn widest(&self, pair: (usize, usize), center: f64) -> Option<f64> {
        let (llo, lhi) = (
            self.trials[pair.0].flight_path_m,
            self.trials[pair.1].flight_path_m,
        );
        let mut inside: Vec<f64> = self
            .trials
            .iter()
            .map(|trial| trial.flight_path_m)
            .filter(|&length| llo <= length && length <= lhi)
            .collect();
        inside.sort_by(|a, b| ascending(*a, *b));
        inside.dedup();
        let mut intervals: Vec<(f64, f64, f64)> = inside
            .windows(2)
            .map(|ends| (ends[1] - ends[0], ends[0], ends[1]))
            .collect();
        intervals.sort_by(|a, b| {
            ascending(b.0, a.0)
                .then(ascending(b.1, a.1))
                .then(ascending(b.2, a.2))
        });
        intervals.into_iter().find_map(|(width, left, right)| {
            let length = smaller(
                center + GAP_LINE_HALF_WIDTH_M,
                larger(center - GAP_LINE_HALF_WIDTH_M, 0.5 * (left + right)),
            );
            (width > 2.0 * self.resolution && !self.tried(length) && !self.blocked(length))
                .then_some(length)
        })
    }

    /// While one trial alone has read, reads halfway from it to the nearest failure, at most `most` times.
    fn halve_to_failures(&mut self, most: usize) -> Result<(), PipelineError> {
        for _ in 0..most {
            let read = self.read();
            let failed = self.trials.iter().any(|trial| trial.gap_k.is_nan());
            if read.len() != 1 || self.trials.len() >= MAX_TRIALS || !failed {
                return Ok(());
            }
            let here = self.trials[read[0]].flight_path_m;
            let failures = self
                .trials
                .iter()
                .filter(|trial| trial.gap_k.is_nan())
                .map(|trial| trial.flight_path_m);
            let Some(failure) = first_least(failures, |length| (length - here).abs()) else {
                return Ok(());
            };
            let middle = 0.5 * (here + failure);
            if self.tried(middle) {
                return Ok(());
            }
            self.run(middle)?;
        }
        Ok(())
    }

    /// Whether a failed trial lies within the resolution of `length`.
    fn failed_at(&self, length: f64) -> bool {
        self.trials.iter().any(|trial| {
            (trial.flight_path_m - length).abs() <= self.resolution && trial.gap_k.is_nan()
        })
    }

    /// The next flight path inside the bracket `pair`, within the line's half width of its anchor.
    fn step_inside(&self, pair: (usize, usize)) -> Option<f64> {
        let trials = &self.trials;
        let window = GAP_LINE_HALF_WIDTH_M;
        let b = self.anchor(pair);
        let (lb, gb) = (trials[b].flight_path_m, trials[b].gap_k);
        let (llo, lhi) = (trials[pair.0].flight_path_m, trials[pair.1].flight_path_m);
        let within = |length: f64| llo < length && length < lhi;
        let other = if b == pair.0 { pair.1 } else { pair.0 };
        let read = self.read();
        let last = read.iter().copied().max()?;
        let lost: Vec<f64> = trials[last + 1..]
            .iter()
            .map(|trial| trial.flight_path_m)
            .filter(|&length| within(length))
            .collect();
        if lost.len() == 1 {
            // After one failed read, a secant step from the anchor stopping halfway to it.
            let mut step = -gb * (trials[other].flight_path_m - lb) / (trials[other].gap_k - gb);
            if step * (lost[0] - lb) > 0.0 {
                step = smaller(step.abs(), 0.5 * (lost[0] - lb).abs()).copysign(step);
            }
            let length = smaller(
                lhi,
                larger(llo, lb + larger(-window, smaller(window, step))),
            );
            return (within(length) && !self.tried(length)).then_some(length);
        }
        if !lost.is_empty() {
            // After more, the next read passes the farthest failure toward the bracket's far end.
            let far = if b == pair.0 { lhi } else { llo };
            let farthest = first_most(lost.iter().copied(), |length| (length - lb).abs())?;
            let length = smaller(lb + window, larger(lb - window, 0.5 * (farthest + far)));
            return (!self.tried(length) && !self.blocked(length)).then_some(length);
        }
        // A straight line's slope while its root lies in the bracket, else the bracket's secant.
        let line = self.line_in(pair).filter(|line| {
            llo <= line.root_m && line.root_m <= lhi && !curved(line, &GAP_CURVATURE_F)
        });
        // Anderson and Björck (1973): each anchor-side read that leaves the far end in place
        // scales its gap by 1 - g_new / g_old, or by 1/2 when that is not positive.
        let since: Vec<f64> = read
            .iter()
            .filter(|&&i| i > other && trials[i].gap_k * trials[other].gap_k < 0.0)
            .map(|&i| trials[i].gap_k)
            .collect();
        let mut far_gap = trials[other].gap_k;
        for gaps in since.windows(2) {
            let ratio = gaps[1] / gaps[0];
            far_gap *= if ratio < 1.0 { 1.0 - ratio } else { 0.5 };
        }
        let slope = match line {
            Some(line) => line.slope_k_per_m,
            None => (far_gap - gb) / (trials[other].flight_path_m - lb),
        };
        let mut length = lb + larger(-window, smaller(window, -gb / slope));
        if line.is_none() && gap_line(trials, lb, GAP_LINE_HALF_WIDTH_M).is_some() {
            // A secant point within the gap's tolerance width of a read trial adds nothing.
            let width = GAP_TOLERANCE * trials[b].sigma_k / slope.abs();
            if read
                .iter()
                .any(|&i| (trials[i].flight_path_m - length).abs() <= width)
            {
                length = lb;
            }
        }
        if self.failed_at(length) {
            // A Newton point that failed before is moved a quarter of the way to the anchor.
            length += 0.25 * (lb - length);
        }
        (within(length) && !self.tried(length)).then_some(length)
    }

    /// The next flight path while no bracket is known; `failed` says the last read could not be made.
    fn step_outside(&self, failed: bool) -> Option<f64> {
        let trials = &self.trials;
        let read = self.read();
        let b = first_least(read.iter().copied(), |i| trials[i].gap_k.abs())?;
        let (lb, gb) = (trials[b].flight_path_m, trials[b].gap_k);
        if failed {
            // A step that could not read is halved toward the best trial, or mirrored past it.
            let lf = trials.last()?.flight_path_m;
            return [0.5 * (lb + lf), lb - 0.5 * (lf - lb)]
                .into_iter()
                .find(|&x| self.low <= x && x <= self.high && !self.tried(x) && !self.blocked(x));
        }
        let line = gap_line(trials, lb, GAP_LINE_HALF_WIDTH_M);
        let slope = match line {
            Some(line) => line.slope_k_per_m,
            None => {
                let others = read.iter().copied().filter(|&i| i != b);
                let nearest = first_least(others, |i| (trials[i].flight_path_m - lb).abs())?;
                (trials[nearest].gap_k - gb) / (trials[nearest].flight_path_m - lb)
            }
        };
        if !slope.is_finite() || slope == 0.0 {
            return None;
        }
        let mut aim = -gb / slope;
        if let (Some(root_line), true) = (slope_line(trials, lb).or(line), aim.is_finite()) {
            // The farther of the Newton point and the line's root when both lie ahead, to cross the root.
            let to_root = root_line.root_m - lb;
            if aim * to_root > 0.0 && to_root.abs() > aim.abs() {
                aim = to_root;
            }
        }
        let most = LENGTH_STEP * self.start_m;
        let step = larger(-LENGTH_STEP * self.start_m, smaller(most, aim));
        let mut length = smaller(self.high, larger(self.low, lb + step));
        if self.failed_at(length) {
            length += 0.25 * (lb - length);
        }
        Some(length)
    }
}

/// Searches the flight path at which the reference's reading equals its temperature.
///
/// A flight path where `gap_of` cannot read is kept with a NaN gap and stepped past. At
/// most [`MAX_TRIALS`] trials are made, each within [`LENGTH_REACH`] of `start_m`.
///
/// # Arguments
/// * `gap_of` — The reference's gap at a flight path in m.
/// * `start_m` — The flight path in m the search starts at.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] if `start_m` is not finite and above 0; any error
/// `gap_of` returns.
pub fn zero_gap(
    gap_of: &mut dyn FnMut(f64) -> Result<Gap, PipelineError>,
    start_m: f64,
) -> Result<ZeroGap, PipelineError> {
    if !(start_m.is_finite() && start_m > 0.0) {
        return Err(PipelineError::InvalidParameter(format!(
            "the search's start must be finite and above 0 m, got {}",
            plain(start_m)
        )));
    }
    let mut search = Search {
        gap_of,
        trials: Vec::new(),
        failures: Vec::new(),
        start_m,
        low: start_m * (1.0 - LENGTH_REACH),
        high: start_m * (1.0 + LENGTH_REACH),
        resolution: LENGTH_RESOLUTION * start_m,
    };
    // The start, then steps to either side until two trials read.
    let offsets = [
        0.0,
        LENGTH_PROBE,
        -LENGTH_PROBE,
        LENGTH_STEP,
        -LENGTH_STEP,
        2.0 * LENGTH_STEP,
        -2.0 * LENGTH_STEP,
        LENGTH_REACH,
        -LENGTH_REACH,
    ];
    for (k, offset) in offsets.into_iter().enumerate() {
        if k == 3 {
            // Two halvings toward the probes' failures before the larger steps.
            search.halve_to_failures(2)?;
        }
        if search.read().len() >= 2 || search.trials.len() >= MAX_TRIALS {
            break;
        }
        let length = start_m * (1.0 + offset);
        if !search.tried(length) {
            search.run(length)?;
        }
    }
    let read = search.read().len();
    if read < 2 {
        let reason = format!(
            "{read} of {} trials read the reference",
            search.trials.len()
        );
        return Ok(search.ended(reason));
    }
    let mut failed = false;
    loop {
        match search.accept()? {
            Accepted::ReadAtRoot => {
                failed = !search.trials.last().is_some_and(|t| t.gap_k.is_finite());
                continue;
            }
            Accepted::Kept(index, line) => return Ok(search.finish(index, line)),
            Accepted::No => {}
        }
        if search.trials.len() >= MAX_TRIALS {
            break;
        }
        let length = match search.bracket() {
            // Inside a bracket every step stays in it and within the window of its anchor.
            Some(pair) => {
                let anchor = search.trials[search.anchor(pair)].flight_path_m;
                match search
                    .step_inside(pair)
                    .or_else(|| search.widest(pair, anchor))
                {
                    Some(length) => length,
                    None => {
                        let reason = format!(
                            "the gap changes sign between {:.6} and {:.6} m without nearing 0",
                            search.trials[pair.0].flight_path_m,
                            search.trials[pair.1].flight_path_m
                        );
                        return Ok(search.ended(reason));
                    }
                }
            }
            None => {
                let next = search
                    .step_outside(failed)
                    .filter(|&length| !search.tried(length))
                    .or_else(|| {
                        [search.low, search.high]
                            .into_iter()
                            .find(|&end| !search.tried(end))
                    });
                match next {
                    Some(length) => length,
                    None => break,
                }
            }
        };
        failed = !search.run(length)?;
    }
    if search.bracket().is_some() {
        let reason =
            format!("no trial came within tolerance of the temperature in {MAX_TRIALS} trials");
        return Ok(search.ended(reason));
    }
    let read = search.read();
    let values: Vec<f64> = read.iter().map(|&i| search.trials[i].gap_k).collect();
    let lengths: Vec<f64> = read
        .iter()
        .map(|&i| search.trials[i].flight_path_m)
        .collect();
    let least = |numbers: &[f64]| numbers.iter().copied().fold(f64::INFINITY, smaller);
    let most = |numbers: &[f64]| numbers.iter().copied().fold(f64::NEG_INFINITY, larger);
    if most(&values) == least(&values) {
        let reason = format!(
            "the gap did not change across {} trials ({:+.2} K)",
            values.len(),
            values[0]
        );
        return Ok(search.ended(reason));
    }
    let both = lengths.contains(&search.low) && lengths.contains(&search.high);
    let reason = format!(
        "the gap kept its sign in {} trials from {:.6} to {:.6} m{} (gaps {:+.2} to {:+.2} K)",
        values.len(),
        least(&lengths),
        most(&lengths),
        if both { ", both ends of the reach" } else { "" },
        least(&values),
        most(&values)
    );
    Ok(search.ended(reason))
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: f64 = 24.98;
    const SD: f64 = 2.8;

    fn searched(gap: impl Fn(f64) -> Option<f64>) -> ZeroGap {
        let mut gap_of = |length: f64| {
            Ok(match gap(length) {
                Some(gap_k) => Gap::Read { gap_k, sigma_k: SD },
                None => Gap::Unreadable("the reference reading failed".into()),
            })
        };
        let found = zero_gap(&mut gap_of, START).unwrap();
        let reach = LENGTH_REACH * START * (1.0 + 1e-12);
        assert!(found.trials.len() <= MAX_TRIALS);
        assert!(
            found
                .trials
                .iter()
                .all(|t| (t.flight_path_m - START).abs() <= reach)
        );
        found
    }

    #[test]
    fn a_gap_with_a_root_in_reach_is_closed_and_one_without_says_why() {
        // A gap linear in the flight path: the start, one probe, then the secant's root.
        let root = 25.01016;
        let found = searched(|length| Some(1000.0 * (length - root)));
        let lengths: Vec<f64> = found.trials.iter().map(|t| t.flight_path_m).collect();
        assert_eq!(lengths[..2], [START, START * (1.0 + LENGTH_PROBE)]);
        assert_eq!(
            (lengths.len(), found.chosen, found.reason.as_ref()),
            (3, Some(2), None)
        );
        assert!((lengths[2] - root).abs() <= GAP_TOLERANCE * SD / 1000.0);
        // The other trials lie more than the line's half width from the kept one.
        assert_eq!(found.line, None);
        let sd_m = flight_path_sd(&found.trials, 2, 2.0).unwrap();
        assert!((sd_m / (SD.hypot(2.0) / 1000.0) - 1.0).abs() < 1e-6);
        assert!((gap_slope(&found.trials, 2).unwrap() / 1000.0 - 1.0).abs() < 1e-9);
        // A root 10 mm from the start is kept with the line through all three trials.
        let root = 24.99;
        let found = searched(|length| Some(1000.0 * (length - root)));
        let kept = found.trials[found.chosen.unwrap()].flight_path_m;
        let line = found.line.unwrap();
        assert_eq!(
            (found.trials.len(), line.trials, line.curvature_f),
            (3, 3, 0.0)
        );
        assert!(line.noise_k < 1e-6 && (line.root_m - root).abs() < 1e-9);
        assert!((line.slope_k_per_m / 1000.0 - 1.0).abs() < 1e-9);
        assert_eq!(slope_line(&found.trials, kept), Some(line));

        // Reads that fail within 10 mm of the start are stepped past, and each is named if none reads.
        let found = searched(|length| {
            ((length - START).abs() > 0.01).then_some(1000.0 * (length - 25.01016))
        });
        let kept = found.trials[found.chosen.unwrap()];
        assert!(kept.gap_k.abs() <= GAP_TOLERANCE * SD);
        assert!(
            found.trials[..3]
                .iter()
                .all(|t| t.gap_k.is_nan() && t.sigma_k.is_nan())
        );
        let found = searched(|_| None);
        let reason = found.reason.unwrap();
        assert!(found.chosen.is_none() && found.line.is_none());
        assert!(reason.starts_with("0 of 9 trials read the reference; trials that could not read: at 24.980000 m the reference reading failed; "), "{reason}");

        // A gap that does not change is read at both ends of the reach; so is one whose root lies beyond it.
        let found = searched(|_| Some(1.7));
        assert_eq!(
            found.reason.unwrap(),
            "the gap did not change across 4 trials (+1.70 K)"
        );
        let found = searched(|length| Some(100.0 * (length - 25.5)));
        let reason = found.reason.unwrap();
        assert!(reason.starts_with("the gap kept its sign in "), "{reason}");
        assert!(
            reason.contains(", both ends of the reach (gaps -") && found.chosen.is_none(),
            "{reason}"
        );

        // A gap or an sd that is no number of kelvin is a trial that could not read.
        for (gap_k, sigma_k) in [(10.0, f64::INFINITY), (10.0, -1.0), (f64::INFINITY, SD)] {
            let mut gap_of = |_: f64| Ok(Gap::Read { gap_k, sigma_k });
            let found = zero_gap(&mut gap_of, START).unwrap();
            let reason = found.reason.unwrap();
            assert!(found.chosen.is_none() && found.trials.iter().all(|t| t.gap_k.is_nan()));
            assert!(
                reason.starts_with("0 of 9 trials read the reference"),
                "{reason}"
            );
            let named = format!(
                "at 24.980000 m the reference reading gave {} K, sd {} K",
                plain(gap_k),
                plain(sigma_k)
            );
            assert!(reason.contains(&named), "{reason}");
        }

        // A start that is not a flight path is refused before any read.
        for start in [f64::NAN, f64::INFINITY, 0.0, -25.0] {
            let mut unread = |_: f64| panic!("the reference was read");
            let refused = zero_gap(&mut unread, start).unwrap_err().to_string();
            assert!(
                refused.contains("the search's start must be finite and above 0 m"),
                "{refused}"
            );
        }
        // An error of the reading itself ends the search.
        let mut cancelled = |_: f64| Err(PipelineError::Cancelled);
        assert!(matches!(
            zero_gap(&mut cancelled, START),
            Err(PipelineError::Cancelled)
        ));
    }

    #[test]
    fn the_gap_line_gives_the_slope_root_scatter_and_curvature_of_its_trials() {
        let trial = |flight_path_m: f64, gap_k: f64| Trial {
            flight_path_m,
            gap_k,
            sigma_k: SD,
        };
        // Gaps of 800 K/m about 25.002 m, with errors that sum to 0 and are orthogonal to the flight path.
        let errors = [0.1, -0.2, 0.1, 0.1, -0.2, 0.1];
        let mut trials: Vec<Trial> = (0..6)
            .map(|k| {
                let length = 25.0 + 0.001 * f64::from(k);
                trial(length, 800.0 * (length - 25.002) + errors[k as usize])
            })
            .collect();
        trials.push(trial(25.0025, f64::NAN));
        trials.push(trial(25.05, 3.0));
        let line = gap_line(&trials, 25.002, GAP_LINE_HALF_WIDTH_M).unwrap();
        assert_eq!(line.trials, 6);
        assert!(
            (line.slope_k_per_m / 800.0 - 1.0).abs() < 1e-9 && (line.root_m - 25.002).abs() < 1e-9
        );
        let noise = (0.12_f64 / 4.0).sqrt();
        assert!((line.noise_k / noise - 1.0).abs() < 1e-9);
        let sxx = 17.5e-6;
        assert!((line.slope_sd_k_per_m / (noise / f64::sqrt(sxx)) - 1.0).abs() < 1e-9);
        let root_sd = noise / 800.0 * (1.0_f64 / 6.0 + 0.0005 * 0.0005 / sxx).sqrt();
        assert!((line.root_sd_m / root_sd - 1.0).abs() < 1e-6);
        assert!(line.curvature_f > 0.0 && !curved(&line, &GAP_CURVATURE_F));
        // A parabola through the trials is told from a line; fewer than four trials show no curvature.
        let bent: Vec<Trial> = (0..6)
            .map(|k| {
                let from = 0.001 * f64::from(k) - 0.002;
                trial(
                    25.002 + from,
                    800.0 * from + 4e5 * from * from + errors[k as usize] * 1e-3,
                )
            })
            .collect();
        let line = gap_line(&bent, 25.002, GAP_LINE_HALF_WIDTH_M).unwrap();
        assert!(curved(&line, &GAP_CURVATURE_F) && curved(&line, &GAP_SLOPE_CURVATURE_F));
        assert_eq!(
            gap_line(&bent[..3], 25.002, GAP_LINE_HALF_WIDTH_M)
                .unwrap()
                .curvature_f,
            0.0
        );
        // The slope line drops the farthest trials until what is left is not decisively curved.
        let kept = slope_line(&bent, 25.002).unwrap();
        assert!(kept.trials < 6 && kept.trials >= 3 && !curved(&kept, &GAP_SLOPE_CURVATURE_F));
        // One trial, trials at one flight path, and a flat line give no line.
        assert_eq!(gap_line(&trials[..1], 25.0, GAP_LINE_HALF_WIDTH_M), None);
        assert_eq!(
            gap_line(
                &[trial(25.0, 1.0), trial(25.0, 2.0)],
                25.0,
                GAP_LINE_HALF_WIDTH_M
            ),
            None
        );
        assert_eq!(
            gap_line(&[trial(25.0, 1.0), trial(25.1, 1.0)], 25.0, f64::INFINITY),
            None
        );
        // A trial a half width from the centre is in the line; one beyond is not.
        let far = [
            trial(25.0, 0.0),
            trial(25.0 + GAP_LINE_HALF_WIDTH_M, 1.0),
            trial(25.02, 9.0),
        ];
        assert_eq!(
            gap_line(&far, 25.0, GAP_LINE_HALF_WIDTH_M).unwrap().trials,
            2
        );
        // A kept trial with no other read trial has no slope, and neither has an index of no trial.
        assert_eq!(gap_slope(&trials[..1], 0), None);
        assert_eq!(flight_path_sd(&trials[..1], 0, 0.0), None);
        assert_eq!(
            (gap_slope(&[], 0), flight_path_sd(&trials, 99, 0.0)),
            (None, None)
        );
    }
}
