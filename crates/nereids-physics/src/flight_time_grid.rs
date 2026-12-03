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

use std::{fmt, sync::Arc};

use rayon::prelude::*;

use crate::ikeda_carpenter::{DetectorPulse, EnergyLaw, IkedaCarpenterParams};
use crate::resolution::{ResolutionParseError, TOF_FACTOR};
use crate::tabulated_pulse::TabulatedPulse;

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
    /// The grid holds a different kind of pulse from the one the call is for.
    WrongPulse { expected: &'static str },
    /// The tabulated kernel's earliest or latest arrival does not rise with
    /// flight time over its energy span, which the range of flight times
    /// relies on.
    ArrivalsNotMonotonic,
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
            Self::WrongPulse { expected } => {
                write!(f, "the grid does not hold {expected}")
            }
            Self::ArrivalsNotMonotonic => write!(
                f,
                "unsupported tabulated pulse: the arrival of its earliest or latest neutron \
                 does not rise with flight time over its energy span"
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
}

impl fmt::Debug for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Retained buffer capacities, not allocator overhead or process RSS.
        let bytes = self.data.blocks.capacity() * std::mem::size_of::<RowBlock>()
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
        let points = blocks.iter().map(|b| b.row_offsets.len() - 1).sum();
        Self {
            step_us,
            bins,
            data: Arc::new(RowData { points, blocks }),
        }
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

/// The pulse a grid evaluates its probabilities with.
#[derive(Debug, Clone)]
enum Response {
    /// Rise-referenced: a neutron of flight time `u` arrives from `t0 + u` on.
    IkedaCarpenter(DetectorPulse),
    /// Mode-referenced: a neutron of flight time `u` has its mode at `t0 + u`.
    /// See [`crate::tabulated_pulse`].
    Tabulated(TabulatedPulse),
}

impl Response {
    fn energy_span_ev(&self) -> (f64, f64) {
        match self {
            Self::IkedaCarpenter(pulse) => pulse.energy_span_ev(),
            Self::Tabulated(pulse) => pulse.energy_span_ev(),
        }
    }
}

/// Uniform flight-time grid over a window, with the probability that each
/// grid point's neutrons are counted in each bin.
#[derive(Debug, Clone)]
pub struct FlightTimeGrid {
    time_edges_us: Vec<f64>,
    t0_us: f64,
    flight_path_m: f64,
    response: Response,
    range_us: (f64, f64),
    step_us: f64,
    flight_times_us: Vec<f64>,
    rows: Rows,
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

    /// The grid of [`Self::new`] for every timing offset from `t0_us` to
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
        Self::spanning_response(
            time_edges_us,
            (t0_us, last_t0_us),
            flight_path_m,
            Response::IkedaCarpenter(pulse.clone()),
            |t0_us| {
                range_us(
                    time_edges_us,
                    (t0_us, flight_path_m),
                    pulse.params(),
                    pulse.energy_span_ev(),
                )
            },
            |energy| Ok(pulse.rise_us(energy)?),
        )
    }

    /// The grid of [`Self::new`] for a tabulated, mode-referenced pulse:
    /// a neutron of flight time `u` has its mode at `t0_us + u`, and the
    /// range of flight times follows from the earliest and latest offsets
    /// the kernel holds more than
    /// [`NEGLIGIBLE_ARRIVAL_PROBABILITY`](crate::ikeda_carpenter::NEGLIGIBLE_ARRIVAL_PROBABILITY)
    /// of its mass beyond, at each energy.  The first step is a quarter of the kernel's
    /// narrower full width at half maximum at the two ends of that range.
    ///
    /// # Errors
    /// See [`FlightTimeGridError`], and
    /// [`FlightTimeGridError::ArrivalsNotMonotonic`] when the kernel's
    /// earliest or latest arrival does not rise with flight time.
    pub fn new_tabulated(
        time_edges_us: &[f64],
        t0_us: f64,
        flight_path_m: f64,
        pulse: &TabulatedPulse,
    ) -> Result<Self, FlightTimeGridError> {
        Self::spanning_tabulated(time_edges_us, (t0_us, t0_us), flight_path_m, pulse)
    }

    /// The grid of [`Self::spanning`] for a tabulated, mode-referenced pulse.
    ///
    /// # Errors
    /// As [`Self::new_tabulated`].
    pub fn spanning_tabulated(
        time_edges_us: &[f64],
        (t0_us, last_t0_us): (f64, f64),
        flight_path_m: f64,
        pulse: &TabulatedPulse,
    ) -> Result<Self, FlightTimeGridError> {
        Self::spanning_response(
            time_edges_us,
            (t0_us, last_t0_us),
            flight_path_m,
            Response::Tabulated(pulse.clone()),
            |t0_us| range_us_tabulated(time_edges_us, (t0_us, flight_path_m), pulse),
            |energy| Ok(pulse.rise_us(energy)?),
        )
    }

    fn spanning_response(
        time_edges_us: &[f64],
        (t0_us, last_t0_us): (f64, f64),
        flight_path_m: f64,
        response: Response,
        range: impl Fn(f64) -> Result<(f64, f64), FlightTimeGridError>,
        rise_us: impl Fn(f64) -> Result<f64, FlightTimeGridError>,
    ) -> Result<Self, FlightTimeGridError> {
        if time_edges_us.len() < 2
            || !time_edges_us.iter().all(|t| t.is_finite())
            || time_edges_us.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(FlightTimeGridError::InvalidTimeEdges);
        }
        let ((first_lo, first_hi), (last_lo, last_hi)) = (range(t0_us)?, range(last_t0_us)?);
        let (u_lo, u_hi) = (first_lo.min(last_lo), first_hi.max(last_hi));
        let energy = |u: f64| (TOF_FACTOR * flight_path_m / u).powi(2);
        let rise = rise_us(energy(u_lo))?.min(rise_us(energy(u_hi))?);
        let intervals = ((u_hi - u_lo) / (0.5 * rise)).ceil();
        let step_us = (u_hi - u_lo) / intervals;
        Self::build(
            time_edges_us,
            (t0_us, flight_path_m),
            &response,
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
        self.ikeda_carpenter()?;
        let (u_lo, u_hi) = range_us(
            &self.time_edges_us,
            (t0_us, flight_path_m),
            params,
            self.response.energy_span_ev(),
        )?;
        let scale = self.flight_path_m / flight_path_m;
        Ok(u_lo * scale >= self.range_us.0 && u_hi * scale <= self.range_us.1)
    }

    /// [`Self::covers`] for a tabulated pulse.
    ///
    /// # Errors
    /// As [`Self::new_tabulated`] for that timing offset and flight path, and
    /// [`FlightTimeGridError::WrongPulse`] unless the grid holds a tabulated
    /// pulse.
    pub fn covers_tabulated(
        &self,
        t0_us: f64,
        flight_path_m: f64,
    ) -> Result<bool, FlightTimeGridError> {
        let (u_lo, u_hi) = range_us_tabulated(
            &self.time_edges_us,
            (t0_us, flight_path_m),
            self.tabulated_pulse()?,
        )?;
        let scale = self.flight_path_m / flight_path_m;
        Ok(u_lo * scale >= self.range_us.0 && u_hi * scale <= self.range_us.1)
    }

    fn ikeda_carpenter(&self) -> Result<&DetectorPulse, FlightTimeGridError> {
        match &self.response {
            Response::IkedaCarpenter(pulse) => Ok(pulse),
            Response::Tabulated(_) => Err(FlightTimeGridError::WrongPulse {
                expected: "an Ikeda–Carpenter pulse",
            }),
        }
    }

    fn tabulated_pulse(&self) -> Result<&TabulatedPulse, FlightTimeGridError> {
        match &self.response {
            Response::Tabulated(pulse) => Ok(pulse),
            Response::IkedaCarpenter(_) => Err(FlightTimeGridError::WrongPulse {
                expected: "a tabulated pulse",
            }),
        }
    }
}

fn range_us_tabulated(
    time_edges_us: &[f64],
    (t0_us, flight_path_m): (f64, f64),
    pulse: &TabulatedPulse,
) -> Result<(f64, f64), FlightTimeGridError> {
    if !t0_us.is_finite() {
        return Err(FlightTimeGridError::InvalidTimingOffset(t0_us));
    }
    if !(flight_path_m.is_finite() && flight_path_m > 0.0) {
        return Err(FlightTimeGridError::InvalidFlightPath(flight_path_m));
    }
    let (e_min, e_max) = pulse.energy_span_ev();
    let clock = TOF_FACTOR * flight_path_m;
    if !pulse.arrivals_rise_with_flight_time(clock)? {
        return Err(FlightTimeGridError::ArrivalsNotMonotonic);
    }
    let energy = |u: f64| (clock / u).powi(2);
    let first_edge = time_edges_us[0] - t0_us;
    let last_edge = time_edges_us[time_edges_us.len() - 1] - t0_us;
    let latest = |u: f64| {
        pulse
            .delays_us(energy(u))
            .map(|(_, last)| u + last - first_edge)
    };
    let earliest = |u: f64| {
        pulse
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
        response: &Response,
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
            response: response.clone(),
            range_us,
            step_us,
            flight_times_us,
            rows: Rows::new(step_us, 0, std::iter::empty()),
        };
        grid.rows = match response {
            Response::IkedaCarpenter(pulse) => {
                grid.rows_at(t0_us, flight_path_m, pulse.params())?
            }
            Response::Tabulated(_) => grid.rows_tabulated_at(t0_us, flight_path_m)?,
        };
        Ok(grid)
    }

    /// The same window at half the step.
    ///
    /// # Errors
    /// As [`Self::new`], when the halved grid exceeds [`MAX_POINTS`].
    pub fn halved(&self) -> Result<Self, FlightTimeGridError> {
        Self::build(
            &self.time_edges_us,
            (self.t0_us, self.flight_path_m),
            &self.response,
            self.range_us,
            2 * (self.flight_times_us.len() - 1),
        )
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
        self.ikeda_carpenter()?;
        let [rows] = self.rows_with(t0_us, flight_path_m, |energy, arrival| {
            Ok([params.bin_probabilities_at(energy, arrival, &self.time_edges_us)?])
        })?;
        Ok(rows)
    }

    /// [`Self::rows_at`] for a tabulated pulse: the probabilities that each
    /// grid point's neutrons, their modes arriving at `t0_us` plus their
    /// flight time, are counted in each bin.
    ///
    /// # Errors
    /// As [`Self::rows_at`], and [`FlightTimeGridError::WrongPulse`] unless
    /// the grid holds a tabulated pulse.
    pub fn rows_tabulated_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
    ) -> Result<Rows, FlightTimeGridError> {
        let pulse = self.tabulated_pulse()?;
        let [rows] = self.rows_with(t0_us, flight_path_m, |energy, arrival| {
            Ok([pulse.bin_probabilities_at(energy, arrival, &self.time_edges_us)?])
        })?;
        Ok(rows)
    }

    /// [`Self::project_arrival_slopes_at`] for a tabulated pulse.
    ///
    /// # Errors
    /// As [`Self::rows_tabulated_at`], or
    /// [`FlightTimeGridError::ValuesLength`] when an input does not have one
    /// value per point.
    pub fn project_tabulated_arrival_slopes_at(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        inputs: &[&[f64]],
    ) -> Result<Vec<Vec<f64>>, FlightTimeGridError> {
        let pulse = self.tabulated_pulse()?;
        let [output] = self.project_with(t0_us, flight_path_m, [inputs], |energy, arrival| {
            Ok([pulse.bin_arrival_slopes_at(energy, arrival, &self.time_edges_us)?])
        })?;
        Ok(output)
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
        self.ikeda_carpenter()?;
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
        self.ikeda_carpenter()?;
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
        self.ikeda_carpenter()?;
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
        self.ikeda_carpenter()?;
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
        self.ikeda_carpenter()?;
        self.project_with(t0_us, flight_path_m, inputs, |energy, arrival| {
            params.bin_pulse_slopes_at(energy, arrival, &self.time_edges_us)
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
        self.ikeda_carpenter()?;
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

    /// The Ikeda–Carpenter pulse the grid was built at, or `None` for a
    /// tabulated one.
    #[must_use]
    pub fn pulse(&self) -> Option<&DetectorPulse> {
        match &self.response {
            Response::IkedaCarpenter(pulse) => Some(pulse),
            Response::Tabulated(_) => None,
        }
    }

    /// The energies in eV the grid's pulse holds over.
    #[must_use]
    pub fn energy_span_ev(&self) -> (f64, f64) {
        self.response.energy_span_ev()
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
        let params = grid.pulse().expect("an IC pulse").params();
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
        let params = grid.pulse().expect("an IC pulse").params();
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
