//! The flight times whose neutrons can be counted in a set of detector time
//! bins, and the counts a beam predicts there, on a uniform flight-time grid.
//!
//! A neutron of flight time `u` over the flight path `L` has energy
//! `E = (TOF_FACTOR·L/u)²` and arrives at `t0 + u + delay`, the delay drawn
//! from the Ikeda–Carpenter pulse at `E`.  The grid spans every flight time
//! whose neutrons reach the bins with more than [`NEGLIGIBLE_ARRIVAL_PROBABILITY`](crate::ikeda_carpenter::NEGLIGIBLE_ARRIVAL_PROBABILITY) chance, and refuses
//! a window that neutrons from outside the pulse's energy span can reach.
//!
//! Its points keep their energies at any other `t0'` and `L'`: point `j`,
//! of flight time `u_j` at the grid's own `t0` and `L`, then arrives at
//! `t0' + (L'/L)·u_j` and stands for `(L'/L)` times the step.

use std::fmt;
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::ikeda_carpenter::{DetectorPulse, EnergyLaw, IkedaCarpenterParams};
use crate::resolution::{ResolutionParseError, TOF_FACTOR};

/// Largest number of grid points a window may need.
pub const MAX_POINTS: usize = 100_000;

/// Why a window has no flight-time grid.
#[derive(Debug)]
pub enum FlightTimeGridError {
    /// Fewer than two edges, or edges not finite and strictly ascending.
    InvalidTimeEdges,
    /// The timing offset is not finite.
    InvalidTimingOffset(f64),
    /// The flight path is not finite and positive.
    InvalidFlightPath(f64),
    /// Not supported: the pulse's `parameter` law lengthens the pulse as
    /// energy rises (α falling, or β falling with a storage term).  The range
    /// relies on arrival times growing with flight time, which such a pulse
    /// does not guarantee.
    LengthensWithEnergy { parameter: &'static str },
    /// The pulse cannot be evaluated.
    Pulse(ResolutionParseError),
    /// Neutrons with energies outside the pulse's energy span, `low_ev` to
    /// `high_ev`, can reach the window.
    OutsideCalibration { low_ev: f64, high_ev: f64 },
    /// A grid at `step_us` would need more than [`MAX_POINTS`] points.
    TooManyPoints { step_us: f64 },
    /// `found` values were given for a grid of `expected` points.
    ValuesLength { expected: usize, found: usize },
}

impl fmt::Display for FlightTimeGridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTimeEdges => {
                write!(
                    f,
                    "time edges must be at least two finite, strictly ascending values"
                )
            }
            Self::InvalidTimingOffset(t0) => write!(f, "t0 = {t0} µs must be finite"),
            Self::InvalidFlightPath(l) => {
                write!(f, "the flight path, {l} m, must be finite and positive")
            }
            Self::LengthensWithEnergy { parameter } => write!(
                f,
                "unsupported pulse: its {parameter} law lengthens the pulse as energy rises; \
                 the flight-time grid needs α and β that do not fall with energy"
            ),
            Self::Pulse(e) => write!(f, "pulse: {e}"),
            Self::OutsideCalibration { low_ev, high_ev } => write!(
                f,
                "neutrons from outside the pulse's energy span, {low_ev} to \
                 {high_ev} eV, can reach the window"
            ),
            Self::TooManyPoints { step_us } => write!(
                f,
                "a step of {step_us} µs needs more than {MAX_POINTS} grid points"
            ),
            Self::ValuesLength { expected, found } => write!(
                f,
                "{found} values were given for a grid of {expected} points"
            ),
        }
    }
}

impl std::error::Error for FlightTimeGridError {}

impl From<ResolutionParseError> for FlightTimeGridError {
    fn from(e: ResolutionParseError) -> Self {
        Self::Pulse(e)
    }
}

/// One value per bin for each grid point, kept where non-zero, with the
/// step each point stands for.
#[derive(Clone)]
pub struct Rows {
    step_us: f64,
    bins: usize,
    data: Arc<RowData>,
}

struct RowData {
    points: usize,
    // The first point of each block.
    starts: Vec<usize>,
    blocks: Vec<RowBlock>,
}

struct RowBlock {
    row_offsets: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
}

impl RowBlock {
    fn accumulate(&self, step_us: f64, values: &[f64], counts: &mut [f64]) {
        for (&v, row) in values.iter().zip(self.row_offsets.windows(2)) {
            for (&k, &p) in self.columns[row[0]..row[1]]
                .iter()
                .zip(&self.values[row[0]..row[1]])
            {
                counts[k] += step_us * v * p;
            }
        }
    }

    fn new<'a>(rows: impl Iterator<Item = &'a [(usize, f64)]>) -> Self {
        let rows: Vec<_> = rows.collect();
        let entries = rows.iter().map(|row| row.len()).sum();
        let mut row_offsets = Vec::with_capacity(rows.len() + 1);
        let mut columns = Vec::with_capacity(entries);
        let mut values = Vec::with_capacity(entries);
        row_offsets.push(0);
        for row in rows {
            for &(k, v) in row {
                columns.push(k);
                values.push(v);
            }
            row_offsets.push(values.len());
        }
        Self {
            row_offsets,
            columns,
            values,
        }
    }

    /// Each row of `kept`, followed by its row of `between` while those last.
    fn interleaved<'a>(
        kept: impl Iterator<Item = (&'a [usize], &'a [f64])>,
        between: &[Vec<(usize, f64)>],
    ) -> Self {
        let mut row_offsets = vec![0];
        let mut columns = Vec::new();
        let mut values = Vec::new();
        for (m, (kept_columns, kept_values)) in kept.enumerate() {
            columns.extend_from_slice(kept_columns);
            values.extend_from_slice(kept_values);
            row_offsets.push(values.len());
            if let Some(odd) = between.get(m) {
                columns.extend(odd.iter().map(|&(k, _)| k));
                values.extend(odd.iter().map(|&(_, v)| v));
                row_offsets.push(values.len());
            }
        }
        Self {
            row_offsets,
            columns,
            values,
        }
    }
}

impl fmt::Debug for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Retained buffer capacities, not allocator overhead or process RSS.
        let bytes = self.data.blocks.capacity() * std::mem::size_of::<RowBlock>()
            + self.data.starts.capacity() * std::mem::size_of::<usize>()
            + self
                .data
                .blocks
                .iter()
                .map(|b| {
                    (b.row_offsets.capacity() + b.columns.capacity()) * std::mem::size_of::<usize>()
                        + b.values.capacity() * std::mem::size_of::<f64>()
                })
                .sum::<usize>();
        f.debug_struct("Rows")
            .field("step_us", &self.step_us)
            .field("bins", &self.bins)
            .field("points", &self.data.points)
            .field(
                "nonzeros",
                &self
                    .data
                    .blocks
                    .iter()
                    .map(|b| b.values.len())
                    .sum::<usize>(),
            )
            .field("retained_buffer_bytes", &bytes)
            .finish()
    }
}

impl Rows {
    fn new<'a>(step_us: f64, bins: usize, rows: impl Iterator<Item = &'a [(usize, f64)]>) -> Self {
        Self::from_blocks(step_us, bins, vec![RowBlock::new(rows)])
    }

    fn from_blocks(step_us: f64, bins: usize, blocks: Vec<RowBlock>) -> Self {
        let mut points = 0;
        let mut starts = Vec::with_capacity(blocks.len());
        for block in &blocks {
            starts.push(points);
            points += block.row_offsets.len() - 1;
        }
        Self {
            step_us,
            bins,
            data: Arc::new(RowData {
                points,
                starts,
                blocks,
            }),
        }
    }

    /// Each point's bins and values, in point order.
    fn point_rows(&self) -> impl Iterator<Item = (&[usize], &[f64])> {
        self.data.blocks.iter().flat_map(|b| {
            b.row_offsets
                .windows(2)
                .map(move |row| (&b.columns[row[0]..row[1]], &b.values[row[0]..row[1]]))
        })
    }

    /// Adds `step · value · R_k(point)` to `counts[k]` for each bin `k` that
    /// grid point `point` reaches: that point's term of [`Self::predict`].
    ///
    /// # Panics
    /// If `point` is not a grid point, or `counts` does not reach a bin of
    /// that point's row.
    pub fn add_point(&self, point: usize, value: f64, counts: &mut [f64]) {
        let at = self.data.starts.partition_point(|&start| start <= point) - 1;
        let block = &self.data.blocks[at];
        let row = point - self.data.starts[at];
        let (start, end) = (block.row_offsets[row], block.row_offsets[row + 1]);
        for (&k, &p) in block.columns[start..end]
            .iter()
            .zip(&block.values[start..end])
        {
            counts[k] += self.step_us * value * p;
        }
    }

    /// Number of bins.
    #[must_use]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// `step · Σ_j v_j R_k(j)` for each bin `k`, with `values[j]` the value
    /// at grid point `j`.
    ///
    /// # Errors
    /// [`FlightTimeGridError::ValuesLength`] unless `values` has one entry
    /// per grid point.
    pub fn predict(&self, values: &[f64]) -> Result<Vec<f64>, FlightTimeGridError> {
        if values.len() != self.data.points {
            return Err(FlightTimeGridError::ValuesLength {
                expected: self.data.points,
                found: values.len(),
            });
        }
        let mut counts = vec![0.0; self.bins];
        let mut offset = 0;
        for block in &self.data.blocks {
            let points = block.row_offsets.len() - 1;
            block.accumulate(self.step_us, &values[offset..offset + points], &mut counts);
            offset += points;
        }
        Ok(counts)
    }
}

/// Uniform flight-time grid over a window, with the probability that each
/// grid point's neutrons are counted in each bin.
#[derive(Debug, Clone)]
pub struct FlightTimeGrid {
    time_edges_us: Vec<f64>,
    t0_us: f64,
    flight_path_m: f64,
    pulse: DetectorPulse,
    range_us: (f64, f64),
    step_us: f64,
    flight_times_us: Vec<f64>,
    rows: Rows,
    // Shared by clones, which are the same grid.
    halved: Arc<OnceLock<Arc<FlightTimeGrid>>>,
}

impl FlightTimeGrid {
    /// The grid for bins `time_edges_us` (µs) with timing offset `t0_us`,
    /// flight path `flight_path_m` and `pulse`.  The step, half the pulse's shorter rise at the two ends of the flight
    /// times whose neutrons can reach the bins, is a starting step: the counts
    /// are converged once [`Self::halved`] no longer changes them.  The grid
    /// extends one step beyond those flight times at each end.  For a storage
    /// fraction that rises with energy, the latest arrival that sets the
    /// earliest flight time takes the fraction at its largest over the energy
    /// span.
    ///
    /// # Errors
    /// See [`FlightTimeGridError`].
    pub fn new(
        time_edges_us: &[f64],
        t0_us: f64,
        flight_path_m: f64,
        pulse: &DetectorPulse,
    ) -> Result<Self, FlightTimeGridError> {
        Self::spanning(time_edges_us, (t0_us, t0_us), flight_path_m, pulse)
    }

    /// The grid of [`Self::new`] for every timing offset between `t0_us` and
    /// `last_t0_us`: its flight times are those whose neutrons can reach the
    /// bins at either, and [`Self::rows`] are at `t0_us`.
    ///
    /// # Errors
    /// See [`FlightTimeGridError`].
    pub fn spanning(
        time_edges_us: &[f64],
        (t0_us, last_t0_us): (f64, f64),
        flight_path_m: f64,
        pulse: &DetectorPulse,
    ) -> Result<Self, FlightTimeGridError> {
        if time_edges_us.len() < 2
            || !time_edges_us.iter().all(|t| t.is_finite())
            || time_edges_us.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(FlightTimeGridError::InvalidTimeEdges);
        }
        let range = |t0_us: f64| {
            range_us(
                time_edges_us,
                (t0_us, flight_path_m),
                pulse.params(),
                pulse.energy_span_ev(),
            )
        };
        let ((first_lo, first_hi), (last_lo, last_hi)) = (range(t0_us)?, range(last_t0_us)?);
        let (u_lo, u_hi) = (first_lo.min(last_lo), first_hi.max(last_hi));
        let energy = |u: f64| (TOF_FACTOR * flight_path_m / u).powi(2);
        let rise = pulse
            .rise_us(energy(u_lo))?
            .min(pulse.rise_us(energy(u_hi))?);
        let intervals = ((u_hi - u_lo) / (0.5 * rise)).ceil();
        let step_us = (u_hi - u_lo) / intervals;
        Self::build(
            time_edges_us,
            (t0_us, flight_path_m),
            pulse,
            (u_lo - step_us, u_hi + step_us),
            intervals as usize + 2,
        )
    }

    /// Whether the grid's points, arriving as [`Self::rows_at`] places them,
    /// cover every flight time whose neutrons can reach the bins when the
    /// timing offset is `t0_us`, the flight path `flight_path_m` and the
    /// pulse's laws `params`.
    ///
    /// # Errors
    /// As [`Self::new`] for that timing offset, flight path and pulse.
    pub fn covers(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
    ) -> Result<bool, FlightTimeGridError> {
        let (u_lo, u_hi) = range_us(
            &self.time_edges_us,
            (t0_us, flight_path_m),
            params,
            self.pulse.energy_span_ev(),
        )?;
        let scale = self.flight_path_m / flight_path_m;
        Ok(u_lo * scale >= self.range_us.0 && u_hi * scale <= self.range_us.1)
    }
}

fn range_us(
    time_edges_us: &[f64],
    (t0_us, flight_path_m): (f64, f64),
    params: &IkedaCarpenterParams,
    (e_min, e_max): (f64, f64),
) -> Result<(f64, f64), FlightTimeGridError> {
    if !t0_us.is_finite() {
        return Err(FlightTimeGridError::InvalidTimingOffset(t0_us));
    }
    if !(flight_path_m.is_finite() && flight_path_m > 0.0) {
        return Err(FlightTimeGridError::InvalidFlightPath(flight_path_m));
    }
    let change = |law: &EnergyLaw| law.eval(e_max) - law.eval(e_min);
    let storage = params.r.eval(e_min).max(params.r.eval(e_max));
    for (parameter, lengthens) in [
        ("α", change(&params.alpha) < 0.0),
        ("β", change(&params.beta) < 0.0 && storage > 0.0),
    ] {
        if lengthens {
            return Err(FlightTimeGridError::LengthensWithEnergy { parameter });
        }
    }
    let longest = IkedaCarpenterParams {
        r: if change(&params.r) > 0.0 {
            EnergyLaw::Const(storage)
        } else {
            params.r.clone()
        },
        ..params.clone()
    };
    let clock = TOF_FACTOR * flight_path_m;
    let energy = |u: f64| (clock / u).powi(2);
    let first_edge = time_edges_us[0] - t0_us;
    let last_edge = time_edges_us[time_edges_us.len() - 1] - t0_us;
    let latest = |u: f64| {
        longest
            .delays_us(energy(u))
            .map(|(_, last)| u + last - first_edge)
    };
    let earliest = |u: f64| {
        params
            .delays_us(energy(u))
            .map(|(first, _)| u + first - last_edge)
    };
    let (fastest, slowest) = (clock / e_max.sqrt(), clock / e_min.sqrt());
    let (Some(u_lo), Some(u_hi)) = (
        crossing(&latest, fastest, slowest)?,
        crossing(&earliest, fastest, slowest)?,
    ) else {
        return Err(FlightTimeGridError::OutsideCalibration {
            low_ev: e_min,
            high_ev: e_max,
        });
    };
    Ok((u_lo, u_hi))
}

impl FlightTimeGrid {
    fn build(
        time_edges_us: &[f64],
        (t0_us, flight_path_m): (f64, f64),
        pulse: &DetectorPulse,
        range_us: (f64, f64),
        intervals: usize,
    ) -> Result<Self, FlightTimeGridError> {
        let (u_lo, u_hi) = range_us;
        let step_us = (u_hi - u_lo) / intervals as f64;
        if intervals >= MAX_POINTS {
            return Err(FlightTimeGridError::TooManyPoints { step_us });
        }
        let flight_times_us: Vec<f64> =
            (0..=intervals).map(|j| u_lo + step_us * j as f64).collect();
        let mut grid = Self {
            time_edges_us: time_edges_us.to_vec(),
            t0_us,
            flight_path_m,
            pulse: pulse.clone(),
            range_us,
            step_us,
            flight_times_us,
            rows: Rows::new(step_us, 0, std::iter::empty()),
            halved: Arc::default(),
        };
        grid.rows = grid.rows_at(t0_us, flight_path_m, pulse.params())?;
        Ok(grid)
    }

    /// The same window at half the step.
    ///
    /// # Errors
    /// As [`Self::new`], when the halved grid exceeds [`MAX_POINTS`].
    pub fn halved(&self) -> Result<Self, FlightTimeGridError> {
        let params = self.pulse.params();
        self.halved_with(self.block_points::<1>(), |energy, arrival| {
            params.bin_probabilities_at(energy, arrival, &self.time_edges_us)
        })
    }

    /// [`Self::halved`], kept and shared by this grid and its clones.
    ///
    /// Callers that find none kept at the same moment each build one; all
    /// return the one that is kept.
    ///
    /// # Errors
    /// As [`Self::halved`].
    pub fn halved_shared(&self) -> Result<Arc<Self>, FlightTimeGridError> {
        self.halved_shared_with(|| self.halved())
    }

    fn halved_shared_with(
        &self,
        build: impl FnOnce() -> Result<Self, FlightTimeGridError>,
    ) -> Result<Arc<Self>, FlightTimeGridError> {
        if let Some(halved) = self.halved.get() {
            return Ok(Arc::clone(halved));
        }
        // Built before the cell is taken: a pool thread waiting on its build
        // can run another caller's job, which would wait on that same cell.
        let built = Arc::new(build()?);
        Ok(Arc::clone(self.halved.get_or_init(|| built)))
    }

    /// The halved grid, with `row(energy, arrival)` evaluated only between
    /// this grid's points.
    ///
    /// This grid's own rows are kept; a block holds about `block_points` points.
    fn halved_with(
        &self,
        block_points: usize,
        row: impl Fn(f64, f64) -> Result<Vec<f64>, ResolutionParseError> + Sync,
    ) -> Result<Self, FlightTimeGridError> {
        let (u_lo, u_hi) = self.range_us;
        let intervals = 2 * (self.flight_times_us.len() - 1);
        let step_us = (u_hi - u_lo) / intervals as f64;
        if intervals >= MAX_POINTS {
            return Err(FlightTimeGridError::TooManyPoints { step_us });
        }
        // A step that does not halve exactly moves the points, so no row is kept.
        if 2.0 * step_us != self.step_us || 2.0 * step_us != self.rows.step_us {
            return Self::build(
                &self.time_edges_us,
                (self.t0_us, self.flight_path_m),
                &self.pulse,
                self.range_us,
                intervals,
            );
        }
        let flight_times_us: Vec<f64> =
            (0..=intervals).map(|j| u_lo + step_us * j as f64).collect();
        let clock = TOF_FACTOR * self.flight_path_m;
        let between_us: Vec<f64> = flight_times_us.iter().skip(1).step_by(2).copied().collect();
        let kept_points = self.flight_times_us.len();
        let kept_per_block = (block_points / 2).max(1);
        let mut kept = self.rows.point_rows();
        let mut blocks = Vec::with_capacity(kept_points.div_ceil(kept_per_block));
        for first in (0..kept_points).step_by(kept_per_block) {
            let last = (first + kept_per_block).min(kept_points);
            let between: Vec<Vec<(usize, f64)>> = between_us
                [first.min(between_us.len())..last.min(between_us.len())]
                .par_iter()
                .map(|&u| {
                    let energy = (clock / u).powi(2);
                    let values = row(energy, self.t0_us + clock / energy.sqrt())?;
                    Ok(values
                        .into_iter()
                        .enumerate()
                        .filter(|&(_, v)| v != 0.0)
                        .collect())
                })
                .collect::<Result<_, ResolutionParseError>>()?;
            blocks.push(RowBlock::interleaved(
                kept.by_ref().take(last - first),
                &between,
            ));
        }
        drop(kept);
        Ok(Self {
            time_edges_us: self.time_edges_us.clone(),
            t0_us: self.t0_us,
            flight_path_m: self.flight_path_m,
            pulse: self.pulse.clone(),
            range_us: self.range_us,
            step_us,
            flight_times_us,
            rows: Rows::from_blocks(step_us, self.rows.bins, blocks),
            halved: Arc::default(),
        })
    }

    /// The probability that each grid point's neutrons are counted in each
    /// bin when the timing offset is `t0_us`, the flight path `flight_path_m`
    /// and the pulse's laws `params`, with the step each point then stands
    /// for.  Neutrons from flight times the grid does not
    /// [cover](Self::covers) there are not counted.
    ///
    /// # Errors
    /// [`FlightTimeGridError::InvalidTimingOffset`] or
    /// [`FlightTimeGridError::InvalidFlightPath`] unless `t0_us` is finite and
    /// `flight_path_m` finite and positive; [`FlightTimeGridError::Pulse`] if
    /// the pulse cannot be evaluated there.
    pub fn rows_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
    ) -> Result<Rows, FlightTimeGridError> {
        let [rows] = self.rows_with(t0_us, flight_path_m, |energy, arrival| {
            Ok([params.bin_probabilities_at(energy, arrival, &self.time_edges_us)?])
        })?;
        Ok(rows)
    }

    /// The derivative of [`Self::rows_at`]'s probabilities with respect to
    /// each point's arrival time, per µs, with the same step.
    ///
    /// # Errors
    /// As [`Self::rows_at`].
    pub fn arrival_slopes_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
    ) -> Result<Rows, FlightTimeGridError> {
        let [rows] = self.rows_with(t0_us, flight_path_m, |energy, arrival| {
            Ok([params.bin_arrival_slopes_at(energy, arrival, &self.time_edges_us)?])
        })?;
        Ok(rows)
    }

    /// The derivatives of [`Self::rows_at`]'s probabilities with respect to
    /// `α`, `β`, `R` and the square of the triangle's FWHM, each at its point's
    /// energy, with
    /// the same step: [`IkedaCarpenterParams::bin_pulse_slopes_at`] for every
    /// point.
    ///
    /// # Errors
    /// As [`Self::rows_at`].
    pub fn pulse_slopes_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
    ) -> Result<[Rows; 4], FlightTimeGridError> {
        self.rows_with(t0_us, flight_path_m, |energy, arrival| {
            params.bin_pulse_slopes_at(energy, arrival, &self.time_edges_us)
        })
    }

    /// The derivatives of [`Self::rows_at`]'s probabilities with respect to
    /// the detector tail's `f` and `τ_D`, with the same step:
    /// [`IkedaCarpenterParams::bin_tail_slopes_at`] for every point.
    ///
    /// # Errors
    /// As [`Self::rows_at`], and [`FlightTimeGridError::Pulse`] for a pulse
    /// without a detector tail.
    pub fn tail_slopes_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
    ) -> Result<[Rows; 2], FlightTimeGridError> {
        self.rows_with(t0_us, flight_path_m, |energy, arrival| {
            params.bin_tail_slopes_at(energy, arrival, &self.time_edges_us)
        })
    }

    /// Project arrival-time derivatives onto incident spectra without retaining
    /// the derivative matrix. Each input has one value per flight-time point;
    /// each output has one value per detector bin, in input order.
    ///
    /// The sum and handling of non-finite incident values are those of
    /// [`Rows::predict`]. Empty requests return an empty result.
    ///
    /// # Errors
    /// As [`Self::arrival_slopes_at`], or [`FlightTimeGridError::ValuesLength`]
    /// when an input does not have one value per point.
    pub fn project_arrival_slopes_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
        inputs: &[&[f64]],
    ) -> Result<Vec<Vec<f64>>, FlightTimeGridError> {
        let [output] = self.project_with(t0_us, flight_path_m, [inputs], |energy, arrival| {
            Ok([params.bin_arrival_slopes_at(energy, arrival, &self.time_edges_us)?])
        })?;
        Ok(output)
    }

    /// Project the four channels of [`Self::pulse_slopes_at`] onto incident
    /// spectra. Each channel returns one detector-bin vector per input, in
    /// input order. No full derivative matrix is retained.
    ///
    /// The sum and handling of non-finite incident values are those of
    /// [`Rows::predict`]. Channels can have no requested inputs.
    ///
    /// # Errors
    /// As [`Self::pulse_slopes_at`], or [`FlightTimeGridError::ValuesLength`]
    /// when an input does not have one value per flight-time point.
    pub fn project_pulse_slopes_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
        inputs: [&[&[f64]]; 4],
    ) -> Result<[Vec<Vec<f64>>; 4], FlightTimeGridError> {
        self.project_with(t0_us, flight_path_m, inputs, |energy, arrival| {
            params.bin_pulse_slopes_at(energy, arrival, &self.time_edges_us)
        })
    }

    /// [`Self::project_arrival_slopes_at`] as channel 0 and the four of
    /// [`Self::project_pulse_slopes_at`] after it, from one pass over the points.
    ///
    /// # Errors
    /// As [`Self::project_pulse_slopes_at`].
    pub fn project_instrument_slopes_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
        inputs: [&[&[f64]]; 5],
    ) -> Result<[Vec<Vec<f64>>; 5], FlightTimeGridError> {
        self.project_with(t0_us, flight_path_m, inputs, |energy, arrival| {
            params.bin_instrument_slopes_at(energy, arrival, &self.time_edges_us)
        })
    }

    /// Project the two channels of [`Self::tail_slopes_at`] onto incident
    /// spectra. Input and output ordering and accumulation match
    /// [`Self::project_pulse_slopes_at`].
    ///
    /// # Errors
    /// As [`Self::tail_slopes_at`] for a nonempty request, or
    /// [`FlightTimeGridError::ValuesLength`] for an incorrect input length.
    pub fn project_tail_slopes_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        params: &IkedaCarpenterParams,
        inputs: [&[&[f64]]; 2],
    ) -> Result<[Vec<Vec<f64>>; 2], FlightTimeGridError> {
        self.project_with(t0_us, flight_path_m, inputs, |energy, arrival| {
            params.bin_tail_slopes_at(energy, arrival, &self.time_edges_us)
        })
    }

    fn block_points<const N: usize>(&self) -> usize {
        // A nominal 16 MiB target for dense values plus sparse point pairs.
        // Allocator capacity and simultaneous worker buffers can add overhead.
        let bytes_per_point = N
            .saturating_mul(self.time_edges_us.len() - 1)
            .saturating_mul(24)
            .max(1);
        ((16 * 1024 * 1024) / bytes_per_point).max(1)
    }

    fn project_with<const N: usize>(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        inputs: [&[&[f64]]; N],
        row: impl Fn(f64, f64) -> Result<[Vec<f64>; N], ResolutionParseError> + Sync,
    ) -> Result<[Vec<Vec<f64>>; N], FlightTimeGridError> {
        self.project_with_block_size(self.block_points::<N>(), t0_us, flight_path_m, inputs, row)
    }

    fn project_with_block_size<const N: usize>(
        &self,
        block_points: usize,
        t0_us: f64,
        flight_path_m: f64,
        inputs: [&[&[f64]]; N],
        row: impl Fn(f64, f64) -> Result<[Vec<f64>; N], ResolutionParseError> + Sync,
    ) -> Result<[Vec<Vec<f64>>; N], FlightTimeGridError> {
        let scale = self.checked_scale(t0_us, flight_path_m)?;
        for input in inputs.iter().flat_map(|channel| channel.iter()) {
            if input.len() != self.flight_times_us.len() {
                return Err(FlightTimeGridError::ValuesLength {
                    expected: self.flight_times_us.len(),
                    found: input.len(),
                });
            }
        }
        let mut outputs =
            inputs.map(|channel| vec![vec![0.0; self.time_edges_us.len() - 1]; channel.len()]);
        if inputs.iter().all(|channel| channel.is_empty()) {
            return Ok(outputs);
        }
        self.visit_row_blocks(block_points, t0_us, flight_path_m, row, |offset, blocks| {
            for ((block, channel), outputs) in blocks.iter().zip(inputs).zip(&mut outputs) {
                let end = offset + block.row_offsets.len() - 1;
                for (input, output) in channel.iter().zip(outputs) {
                    block.accumulate(self.step_us * scale, &input[offset..end], output);
                }
            }
        })?;
        Ok(outputs)
    }

    fn checked_scale(&self, t0_us: f64, flight_path_m: f64) -> Result<f64, FlightTimeGridError> {
        if !t0_us.is_finite() {
            return Err(FlightTimeGridError::InvalidTimingOffset(t0_us));
        }
        if !(flight_path_m.is_finite() && flight_path_m > 0.0) {
            return Err(FlightTimeGridError::InvalidFlightPath(flight_path_m));
        }
        Ok(flight_path_m / self.flight_path_m)
    }

    fn rows_with<const N: usize>(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        row: impl Fn(f64, f64) -> Result<[Vec<f64>; N], ResolutionParseError> + Sync,
    ) -> Result<[Rows; N], FlightTimeGridError> {
        self.rows_with_block_size(self.block_points::<N>(), t0_us, flight_path_m, row)
    }

    fn rows_with_block_size<const N: usize>(
        &self,
        block_points: usize,
        t0_us: f64,
        flight_path_m: f64,
        row: impl Fn(f64, f64) -> Result<[Vec<f64>; N], ResolutionParseError> + Sync,
    ) -> Result<[Rows; N], FlightTimeGridError> {
        let scale = self.checked_scale(t0_us, flight_path_m)?;
        let mut blocks: [Vec<RowBlock>; N] = std::array::from_fn(|_| Vec::new());
        self.visit_row_blocks(block_points, t0_us, flight_path_m, row, |_, next| {
            for (output, block) in blocks.iter_mut().zip(next) {
                output.push(block);
            }
        })?;
        let bins = self.time_edges_us.len() - 1;
        Ok(blocks.map(|blocks| Rows::from_blocks(self.step_us * scale, bins, blocks)))
    }

    fn visit_row_blocks<const N: usize>(
        &self,
        block_points: usize,
        t0_us: f64,
        flight_path_m: f64,
        row: impl Fn(f64, f64) -> Result<[Vec<f64>; N], ResolutionParseError> + Sync,
        mut visit: impl FnMut(usize, [RowBlock; N]),
    ) -> Result<(), FlightTimeGridError> {
        let scale = self.checked_scale(t0_us, flight_path_m)?;
        let clock = TOF_FACTOR * self.flight_path_m;
        let mut offset = 0;
        for energies in self.energies_ev().chunks(block_points) {
            let points: Vec<[Vec<(usize, f64)>; N]> = energies
                .par_iter()
                .map(|&energy| {
                    Ok(
                        row(energy, t0_us + scale * (clock / energy.sqrt()))?.map(|values| {
                            values
                                .into_iter()
                                .enumerate()
                                .filter(|&(_, v)| v != 0.0)
                                .collect()
                        }),
                    )
                })
                .collect::<Result<_, ResolutionParseError>>()?;
            let blocks = std::array::from_fn(|n| {
                RowBlock::new(points.iter().map(|point| point[n].as_slice()))
            });
            drop(points);
            visit(offset, blocks);
            offset += energies.len();
        }
        Ok(())
    }

    /// The probabilities at the grid's own timing offset, flight path and
    /// pulse.
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.rows
    }

    /// The pulse the grid was built at.
    #[must_use]
    pub fn pulse(&self) -> &DetectorPulse {
        &self.pulse
    }

    /// The timing offset in µs the grid was built at.
    #[must_use]
    pub fn t0_us(&self) -> f64 {
        self.t0_us
    }

    /// The flight path in m the grid was built at.
    #[must_use]
    pub fn flight_path_m(&self) -> f64 {
        self.flight_path_m
    }

    /// `(u_lo, u_hi)`, the flight-time range in µs at the timing offset and
    /// flight path the grid was built at.
    #[must_use]
    pub fn range_us(&self) -> (f64, f64) {
        self.range_us
    }

    /// The grid step in µs at the flight path the grid was built at.
    #[must_use]
    pub fn step_us(&self) -> f64 {
        self.step_us
    }

    /// The grid's flight times in µs, ascending.
    #[must_use]
    pub fn flight_times_us(&self) -> &[f64] {
        &self.flight_times_us
    }

    /// The time-bin edges in µs, ascending.
    #[must_use]
    pub fn time_edges_us(&self) -> &[f64] {
        &self.time_edges_us
    }

    /// The energy, in eV, of each grid point, descending.
    #[must_use]
    pub fn energies_ev(&self) -> Vec<f64> {
        let clock = TOF_FACTOR * self.flight_path_m;
        self.flight_times_us
            .iter()
            .map(|u| (clock / u).powi(2))
            .collect()
    }

    /// `step · Σ_j v_j P_k(u_j)` for each bin `k`: the counts a beam of
    /// `values[j]` neutrons per µs at each grid point predicts, or, for any
    /// other per-point values, the same linear map.  It differs from the
    /// trapezoid rule by half a step of the end points' terms, where `P_k`
    /// is zero, or at most [`NEGLIGIBLE_ARRIVAL_PROBABILITY`](crate::ikeda_carpenter::NEGLIGIBLE_ARRIVAL_PROBABILITY) at the fast end
    /// for an unfolded pulse.  Features of the values narrower than the step
    /// are not resolved.
    ///
    /// # Errors
    /// [`FlightTimeGridError::ValuesLength`] unless `values` has one entry
    /// per grid point.
    pub fn predict(&self, values: &[f64]) -> Result<Vec<f64>, FlightTimeGridError> {
        self.rows.predict(values)
    }
}

fn crossing(
    signed: &dyn Fn(f64) -> Result<f64, ResolutionParseError>,
    fast: f64,
    slow: f64,
) -> Result<Option<f64>, ResolutionParseError> {
    if signed(fast)? >= 0.0 || signed(slow)? < 0.0 {
        return Ok(None);
    }
    let (mut low, mut high) = (fast, slow);
    while high - low > f64::EPSILON * high {
        let middle = 0.5 * (low + high);
        if signed(middle)? < 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    Ok(Some(high))
}

#[cfg(test)]
mod storage_tests {
    use super::*;

    fn grid() -> FlightTimeGrid {
        let mut params = IkedaCarpenterParams::constant(0.5, 0.2, 0.15);
        params.channel_fwhm_us = Some(0.35);
        params.detector_tail = Some(crate::ikeda_carpenter::DetectorTail {
            fraction: 0.1,
            decay_us: 2.0,
        });
        let pulse = DetectorPulse::new(params, (1.0, 200.0), 128).unwrap();
        FlightTimeGrid::new(&[350.0, 351.0, 352.0, 353.0, 354.0], 0.0, 25.0, &pulse).unwrap()
    }

    fn compare<const N: usize>(
        grid: &FlightTimeGrid,
        row: impl Fn(f64, f64) -> Result<[Vec<f64>; N], ResolutionParseError> + Sync,
    ) {
        let (t0, path) = (2.0, 25.1);
        let scale = path / grid.flight_path_m;
        let clock = TOF_FACTOR * grid.flight_path_m;
        // The original whole-grid builder, retained only as an equivalence
        // oracle. No reduction or summation is performed across point blocks.
        let points: Vec<[Vec<(usize, f64)>; N]> = grid
            .energies_ev()
            .iter()
            .map(|&e| {
                row(e, t0 + scale * (clock / e.sqrt()))
                    .unwrap()
                    .map(|values| {
                        values
                            .into_iter()
                            .enumerate()
                            .filter(|&(_, v)| v != 0.0)
                            .collect()
                    })
            })
            .collect();
        let old: [Rows; N] = std::array::from_fn(|n| {
            Rows::new(
                grid.step_us * scale,
                grid.time_edges_us.len() - 1,
                points.iter().map(|p| p[n].as_slice()),
            )
        });
        let new = grid.rows_with_block_size(3, t0, path, &row).unwrap();
        let input: Vec<_> = (0..points.len())
            .map(|i| [1e16, 1.0, -1e16][i % 3])
            .collect();
        let zero = vec![0.0; points.len()];
        let inputs: &[&[f64]] = &[&input, &zero];
        let projected = grid
            .project_with_block_size(3, t0, path, [inputs; N], &row)
            .unwrap();
        for (rows, outputs) in old.iter().zip(projected) {
            for (input, output) in inputs.iter().zip(outputs) {
                let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
                assert_eq!(bits(rows.predict(input).unwrap()), bits(output));
            }
        }
        let entries = |rows: &Rows| {
            rows.data
                .blocks
                .iter()
                .flat_map(|b| {
                    b.row_offsets.windows(2).map(|w| {
                        b.columns[w[0]..w[1]]
                            .iter()
                            .zip(&b.values[w[0]..w[1]])
                            .map(|(&k, &v)| (k, v.to_bits()))
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>()
        };
        for (old, new) in old.iter().zip(&new) {
            assert_eq!(entries(old), entries(new));
            assert_eq!(
                old.predict(&input)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                new.predict(&input)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert!(new.data.blocks.len() > 1);
            assert!(new.predict(&input[..input.len() - 1]).is_err());
        }
    }

    #[test]
    fn bounded_rows_preserve_each_entry_and_prediction_order() {
        let mut grid = grid();
        // Eleven points force a partial final block in the ordered builder.
        grid.flight_times_us = grid.flight_times_us[20..31].to_vec();
        fn synthetic<const N: usize>(
            _: f64,
            arrival: f64,
        ) -> Result<[Vec<f64>; N], ResolutionParseError> {
            Ok(std::array::from_fn(|n| {
                if (arrival as usize).is_multiple_of(5) {
                    vec![0.0; 4]
                } else {
                    vec![1.0, 0.0, -0.5, (n + 1) as f64]
                }
            }))
        }
        compare(&grid, synthetic::<1>);
        compare(&grid, synthetic::<2>);
        compare(&grid, synthetic::<4>);
        let params = grid.pulse.params();
        compare(&grid, |e, t| {
            Ok([params.bin_probabilities_at(e, t, &grid.time_edges_us)?])
        });
        compare(&grid, |e, t| {
            Ok([params.bin_arrival_slopes_at(e, t, &grid.time_edges_us)?])
        });
        compare(&grid, |e, t| {
            params.bin_pulse_slopes_at(e, t, &grid.time_edges_us)
        });
        compare(&grid, |e, t| {
            params.bin_tail_slopes_at(e, t, &grid.time_edges_us)
        });
        assert!(matches!(
            grid.rows_with_block_size::<1>(3, f64::NAN, 25.0, |_, _| panic!(
                "invalid clock reached callback"
            )),
            Err(FlightTimeGridError::InvalidTimingOffset(_))
        ));
        assert!(matches!(
            grid.rows_with_block_size::<1>(3, 0.0, -1.0, |_, _| panic!(
                "invalid path reached callback"
            )),
            Err(FlightTimeGridError::InvalidFlightPath(_))
        ));
        assert!(matches!(
            grid.rows_with_block_size::<1>(3, 0.0, 25.0, |_, _| Err(
                ResolutionParseError::InvalidFormat("test callback error".into())
            )),
            Err(FlightTimeGridError::Pulse(_))
        ));
    }

    #[test]
    fn projected_derivatives_match_materialized_channels_and_validate_inputs() {
        let grid = grid();
        let params = grid.pulse.params();
        let (t0, path) = (2.0, 25.1);
        let input: Vec<_> = (0..grid.flight_times_us.len())
            .map(|i| 1.0 + (i as f64).sin())
            .collect();
        let zero = vec![0.0; input.len()];
        let inputs: &[&[f64]] = &[&input, &zero];
        let same = |rows: &Rows, output: &[Vec<f64>]| {
            for (input, output) in inputs.iter().zip(output) {
                assert_eq!(
                    rows.predict(input)
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    output.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        };
        let materialized = grid.pulse_slopes_at(t0, path, params).unwrap();
        let output = grid
            .project_pulse_slopes_at(t0, path, params, [inputs; 4])
            .unwrap();
        for (rows, output) in materialized.iter().zip(&output) {
            same(rows, output);
        }
        let sparse = grid
            .project_pulse_slopes_at(t0, path, params, [inputs, &[], &[], inputs])
            .unwrap();
        assert_eq!(sparse[0], output[0]);
        assert_eq!(sparse[3], output[3]);
        assert!(sparse[1].is_empty() && sparse[2].is_empty());
        let materialized = grid.tail_slopes_at(t0, path, params).unwrap();
        let output = grid
            .project_tail_slopes_at(t0, path, params, [inputs; 2])
            .unwrap();
        for (rows, output) in materialized.iter().zip(&output) {
            same(rows, output);
        }
        same(
            &grid.arrival_slopes_at(t0, path, params).unwrap(),
            &grid
                .project_arrival_slopes_at(t0, path, params, inputs)
                .unwrap(),
        );
        let joint = grid
            .project_instrument_slopes_at(t0, path, params, [inputs, inputs, &[], inputs, inputs])
            .unwrap();
        let alone = grid
            .project_arrival_slopes_at(t0, path, params, inputs)
            .unwrap();
        let pulse_alone = grid
            .project_pulse_slopes_at(t0, path, params, [inputs; 4])
            .unwrap();
        assert_eq!(joint[0], alone);
        for n in [0, 2, 3] {
            assert_eq!(joint[n + 1], pulse_alone[n]);
        }
        assert!(joint[2].is_empty());
        assert!(
            grid.project_arrival_slopes_at(t0, path, params, &[])
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            grid.project_pulse_slopes_at(t0, path, params, [&[], &[&[]], &[], &[]]),
            Err(FlightTimeGridError::ValuesLength { found: 0, .. })
        ));
        assert!(matches!(
            grid.project_arrival_slopes_at(f64::NAN, path, params, &[]),
            Err(FlightTimeGridError::InvalidTimingOffset(_))
        ));
        assert!(matches!(
            grid.project_arrival_slopes_at(t0, 0.0, params, &[]),
            Err(FlightTimeGridError::InvalidFlightPath(_))
        ));
        let mut no_tail = params.clone();
        no_tail.detector_tail = None;
        assert!(matches!(
            grid.project_tail_slopes_at(t0, path, &no_tail, [inputs, &[]]),
            Err(FlightTimeGridError::Pulse(_))
        ));
        assert!(
            grid.project_tail_slopes_at(t0, path, &no_tail, [&[], &[]])
                .unwrap()
                .iter()
                .all(Vec::is_empty)
        );
    }

    #[test]
    fn cloned_rows_share_the_immutable_values() {
        let points = [vec![(0, 0.5), (2, -0.25)], vec![], vec![(1, 1.0)]];
        let rows = Rows::new(0.25, 3, points.iter().map(Vec::as_slice));
        let cloned = rows.clone();
        assert_eq!(
            rows.data.blocks[0].values.as_ptr(),
            cloned.data.blocks[0].values.as_ptr()
        );
        assert_eq!(
            rows.predict(&[3.0, 2.0, 1.0]).unwrap(),
            cloned.predict(&[3.0, 2.0, 1.0]).unwrap()
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::ikeda_carpenter::{IkedaCarpenter, SynthesisGrid};

    fn grid() -> FlightTimeGrid {
        let pulse = IkedaCarpenter::new(
            IkedaCarpenterParams {
                alpha: EnergyLaw::SqrtE { a0: 0.35, a1: 0.05 },
                beta: EnergyLaw::Const(0.25),
                r: EnergyLaw::Const(0.15),
                burst_sigma_us: None,
                channel_fwhm_us: Some(0.35),
                detector_tail: None,
            },
            25.0,
            &SynthesisGrid {
                e_min_ev: 1.0,
                e_max_ev: 200.0,
                n_energies: 32,
                n_tau: 256,
            },
        )
        .expect("a pulse");
        let edges: Vec<f64> = (350..=470).map(f64::from).collect();
        FlightTimeGrid::new(&edges, 3.0, 25.0, &pulse.detector_pulse()).expect("a grid")
    }

    fn built(grid: &FlightTimeGrid, intervals: usize) -> FlightTimeGrid {
        FlightTimeGrid::build(
            &grid.time_edges_us,
            (grid.t0_us, grid.flight_path_m),
            &grid.pulse,
            grid.range_us,
            intervals,
        )
        .expect("built")
    }

    fn entries(rows: &Rows) -> Vec<Vec<(usize, u64)>> {
        rows.point_rows()
            .map(|(columns, values)| {
                columns
                    .iter()
                    .zip(values)
                    .map(|(&k, v)| (k, v.to_bits()))
                    .collect()
            })
            .collect()
    }

    fn assert_same(halved: &FlightTimeGrid, built: &FlightTimeGrid) {
        assert_eq!(halved.step_us.to_bits(), built.step_us.to_bits());
        assert_eq!(halved.flight_times_us, built.flight_times_us);
        assert_eq!(halved.rows.step_us.to_bits(), built.rows.step_us.to_bits());
        assert_eq!(halved.rows.data.points, built.rows.data.points);
        assert_eq!(entries(&halved.rows), entries(&built.rows));
    }

    #[test]
    fn a_halved_grid_is_the_grid_built_at_half_the_step() {
        let grid = grid();
        let intervals = grid.flight_times_us.len() - 1;
        for parent in [grid.clone(), built(&grid, intervals + 1)] {
            let intervals = parent.flight_times_us.len() - 1;
            let whole = built(&parent, 2 * intervals);
            assert_same(&parent.halved().expect("halved"), &whole);
            let params = parent.pulse.params();
            for block_points in [1, 2, 7, 64] {
                let halved = parent
                    .halved_with(block_points, |energy, arrival| {
                        params.bin_probabilities_at(energy, arrival, &parent.time_edges_us)
                    })
                    .expect("halved");
                assert!(halved.rows.data.blocks.len() > 1);
                assert_same(&halved, &whole);
                let values: Vec<f64> = (0..halved.flight_times_us.len())
                    .map(|j| 1.0 + (j as f64).sin())
                    .collect();
                let predicted = whole.predict(&values).expect("predicted");
                assert_eq!(halved.predict(&values).expect("predicted"), predicted);
                let mut counts = vec![0.0; halved.rows.bins()];
                for (point, &value) in values.iter().enumerate() {
                    halved.rows.add_point(point, value, &mut counts);
                }
                assert_eq!(counts, predicted);
            }
        }
    }

    #[test]
    fn a_step_that_does_not_halve_exactly_is_built_anew() {
        let mut grid = grid();
        let intervals = grid.flight_times_us.len() - 1;
        grid.step_us = grid.step_us.next_up();
        assert_same(
            &grid.halved().expect("halved"),
            &built(&grid, 2 * intervals),
        );
        let kept = AtomicUsize::new(0);
        let params = grid.pulse.params();
        grid.halved_with(64, |energy, arrival| {
            kept.fetch_add(1, Ordering::Relaxed);
            params.bin_probabilities_at(energy, arrival, &grid.time_edges_us)
        })
        .expect("halved");
        assert_eq!(kept.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn halving_evaluates_the_pulse_only_between_the_grid_s_points() {
        let grid = grid();
        let evaluated = AtomicUsize::new(0);
        let params = grid.pulse.params();
        grid.halved_with(grid.block_points::<1>(), |energy, arrival| {
            evaluated.fetch_add(1, Ordering::Relaxed);
            params.bin_probabilities_at(energy, arrival, &grid.time_edges_us)
        })
        .expect("halved");
        assert_eq!(
            evaluated.load(Ordering::Relaxed),
            grid.flight_times_us.len() - 1
        );
    }

    #[test]
    fn a_grid_and_its_clones_share_one_halved_grid() {
        let grid = grid();
        let cold = grid.clone();
        let first = grid.halved_shared().expect("halved");
        for other in [&grid, &cold, &grid.clone()] {
            assert!(Arc::ptr_eq(&first, &other.halved_shared().expect("halved")));
        }
        assert_eq!(
            entries(&first.rows),
            entries(&grid.halved().expect("halved").rows)
        );
        let racing: Vec<Arc<FlightTimeGrid>> = (0..8)
            .into_par_iter()
            .map(|_| first.halved_shared().expect("halved"))
            .collect();
        assert!(racing.iter().all(|grid| Arc::ptr_eq(grid, &racing[0])));
    }

    #[test]
    fn a_build_that_asks_for_the_shared_halved_grid_gets_it() {
        let grid = grid();
        let (sent, received) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut inner = None;
            let outer = grid.halved_shared_with(|| {
                inner = Some(grid.halved_shared()?);
                grid.halved()
            });
            sent.send((inner, outer.ok())).ok();
        });
        let (inner, outer) = received
            .recv_timeout(std::time::Duration::from_secs(120))
            .expect("neither call waits on the other");
        assert!(Arc::ptr_eq(
            &inner.expect("the build's own call"),
            &outer.expect("the outer call")
        ));
    }

    #[test]
    fn a_point_s_term_is_its_share_of_the_predicted_counts() {
        let grid = grid();
        let values: Vec<f64> = (0..grid.flight_times_us.len())
            .map(|j| 1.0 + (j as f64).sin())
            .collect();
        let rows = &grid.rows;
        let mut direct = vec![0.0; rows.bins()];
        for ((columns, row_values), &value) in rows.point_rows().zip(&values) {
            for (&k, &p) in columns.iter().zip(row_values) {
                direct[k] += rows.step_us * value * p;
            }
        }
        let mut counts = vec![0.0; rows.bins()];
        for (point, &value) in values.iter().enumerate() {
            rows.add_point(point, value, &mut counts);
        }
        assert_eq!(counts, direct);
        assert_eq!(counts, grid.predict(&values).expect("predicted"));
    }
}
