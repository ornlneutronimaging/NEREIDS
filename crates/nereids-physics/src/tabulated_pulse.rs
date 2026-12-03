//! A tabulated detector-time pulse, for the flight-time grid.
//!
//! A [`TabulatedPulse`] wraps a [`TabulatedResolution`], a kernel sampled from a
//! moderator and instrument simulation, with the energies it is trusted over.
//! It gives a [`FlightTimeGrid`](crate::flight_time_grid::FlightTimeGrid) what
//! the Ikeda–Carpenter [`DetectorPulse`](crate::ikeda_carpenter::DetectorPulse)
//! gives it: the delays a neutron of one energy can arrive with, the pulse's
//! rise, and the chance of each bin.
//!
//! # Timing convention
//!
//! A tabulated kernel is **mode-referenced**.  Its offsets are times from the
//! pulse mode, so a neutron of flight time `u` has its mode at `t0 + u`, and
//! its arrival is `t0 + u + offset` with `offset` drawn from the kernel at
//! the neutron's energy.  An Ikeda–Carpenter pulse is **rise-referenced**:
//! it starts at `t0 + u` and arrives at `t0 + u + delay`, `delay ≥ 0` (less the
//! proton pulse's half width when that is folded in).
//!
//! The two `t0` are different quantities and do not transfer.  For one pulse
//! at energy `E`, with the mode `τ_m(E)` after the start of the rise,
//!
//! ```text
//! t0_mode = t0_rise + τ_m(E).
//! ```
//!
//! A mode-referenced table has no moderator emission time to place its zero
//! against, and `τ_m` generally changes with `E`.  The table therefore holds
//! the mode at `t0 + u` at every energy, and a fitted `t0` absorbs the mode's
//! delay at the energies the counts constrain.  Read such a `t0` as the
//! effective clock offset of the kernel's mode, not as the start of the rise.
//!
//! # Support
//!
//! The grid's tail-support rule is the Ikeda–Carpenter one.  The delays that
//! bound a neutron's arrival are the offsets beyond which less than
//! [`NEGLIGIBLE_ARRIVAL_PROBABILITY`]
//! of the kernel's mass lies, on each side, rounded outward to a sample.
//! Neutrons whose arrival the bins reach with less than that chance are left
//! out of the grid, as for the Ikeda–Carpenter pulse, and a window that
//! neutrons from outside the energy span can reach is refused.  The kernel is a
//! sampled density with no tail beyond its last sample, so a table that ends
//! with weight left truncates the pulse there; its maker decides whether that
//! is acceptable.  The earliest and latest arrivals must rise with flight time
//! over the span, as the range of flight times needs; a kernel whose delays
//! change faster than the flight time does is refused.
//!
//! The span must lie within the table's reference energies.  A kernel outside
//! them is the nearest reference kernel unchanged, which is a choice the
//! broadening path makes and a fit has no way to check.

use std::sync::Arc;

use crate::ikeda_carpenter::NEGLIGIBLE_ARRIVAL_PROBABILITY;
use crate::resolution::{ResolutionParseError, TabulatedResolution};

/// A tabulated kernel and the energies, in eV, it holds over.
#[derive(Debug, Clone)]
pub struct TabulatedPulse {
    table: Arc<TabulatedResolution>,
    energy_span_ev: (f64, f64),
}

impl TabulatedPulse {
    /// The pulse of `table` over `energy_span_ev`, `(low, high)` in eV.
    ///
    /// # Errors
    /// [`ResolutionParseError::InvalidFormat`] unless `0 < low < high` are
    /// finite and within the table's lowest and highest reference energies,
    /// and every reference kernel has at least two samples and a positive
    /// full width at half maximum.
    pub fn new(
        table: Arc<TabulatedResolution>,
        energy_span_ev: (f64, f64),
    ) -> Result<Self, ResolutionParseError> {
        let invalid = |message: String| Err(ResolutionParseError::InvalidFormat(message));
        let (low, high) = energy_span_ev;
        if !(low.is_finite() && high.is_finite() && 0.0 < low && low < high) {
            return invalid(format!(
                "the energy span must satisfy 0 < low < high, got {energy_span_ev:?}"
            ));
        }
        let references = table.ref_energies();
        let (first, last) = (references[0], references[references.len() - 1]);
        if low < first || last < high {
            return invalid(format!(
                "the energy span {low}–{high} eV must lie within the table's reference \
                 energies {first}–{last} eV: beyond them the nearest kernel is used \
                 unchanged, which a fit cannot check"
            ));
        }
        for (energy, (offsets, weights)) in references.iter().zip(table.kernels()) {
            if offsets.len() < 2 || half_maximum_width(offsets, weights).is_none() {
                return invalid(format!(
                    "the kernel at {energy} eV needs at least two samples and a positive \
                     full width at half maximum"
                ));
            }
        }
        Ok(Self {
            table,
            energy_span_ev,
        })
    }

    /// The tabulated kernel.
    #[must_use]
    pub fn table(&self) -> &Arc<TabulatedResolution> {
        &self.table
    }

    /// `(low, high)`, the energies in eV the kernel is trusted over.
    #[must_use]
    pub fn energy_span_ev(&self) -> (f64, f64) {
        self.energy_span_ev
    }

    fn kernel(&self, energy_ev: f64) -> Result<(Vec<f64>, Vec<f64>), ResolutionParseError> {
        if !(energy_ev.is_finite() && energy_ev > 0.0) {
            return Err(ResolutionParseError::InvalidFormat(format!(
                "true energy must be positive and finite, got {energy_ev}"
            )));
        }
        Ok(self.table.kernel_at(energy_ev))
    }

    /// `(first, last)`, the earliest and latest offsets in µs from the mode at
    /// which a neutron of `energy_ev` is recorded with more than
    /// [`NEGLIGIBLE_ARRIVAL_PROBABILITY`] chance: the samples beyond which less
    /// of the kernel's mass lies, on each side.
    ///
    /// # Errors
    /// [`ResolutionParseError::InvalidFormat`] unless `energy_ev` is positive
    /// and finite and its kernel has a positive area.
    pub fn delays_us(&self, energy_ev: f64) -> Result<(f64, f64), ResolutionParseError> {
        let (offsets, weights) = self.kernel(energy_ev)?;
        let mut cumulative = Vec::with_capacity(offsets.len());
        cumulative.push(0.0);
        for (t, w) in offsets.windows(2).zip(weights.windows(2)) {
            let before = cumulative[cumulative.len() - 1];
            cumulative.push(before + (0.5 * (w[0] + w[1]) * (t[1] - t[0])).max(0.0));
        }
        let total = cumulative[cumulative.len() - 1];
        if !(total.is_finite() && total > 0.0) {
            return Err(ResolutionParseError::InvalidFormat(format!(
                "the kernel at {energy_ev} eV has no positive area"
            )));
        }
        let negligible = NEGLIGIBLE_ARRIVAL_PROBABILITY * total;
        let first = cumulative
            .partition_point(|&c| c <= negligible)
            .saturating_sub(1);
        let last = cumulative
            .partition_point(|&c| total - c > negligible)
            .min(offsets.len() - 1);
        Ok((offsets[first], offsets[last]))
    }

    /// Half the kernel's full width at half maximum at `energy_ev`, in µs,
    /// the scale the grid's first step is taken from.
    ///
    /// # Errors
    /// [`ResolutionParseError::InvalidFormat`] unless `energy_ev` is positive
    /// and finite and its kernel has a positive width.
    pub fn rise_us(&self, energy_ev: f64) -> Result<f64, ResolutionParseError> {
        let (offsets, weights) = self.kernel(energy_ev)?;
        half_maximum_width(&offsets, &weights)
            .map(|width| 0.5 * width)
            .ok_or_else(|| {
                ResolutionParseError::InvalidFormat(format!(
                    "the kernel at {energy_ev} eV has no positive full width at half maximum"
                ))
            })
    }

    /// Whether the earliest and the latest arrival of a neutron both rise with
    /// its flight time `clock_us / √E` over the energy span, probed at the
    /// span's ends, at 512 energies equally spaced in `ln E`, and at the
    /// quarter, half and three-quarter points in `ln E` of each interval
    /// between reference energies inside it; `clock_us` is `TOF_FACTOR` times
    /// the flight path.  The grid's range of flight times relies on it.  A
    /// reference energy is not probed: its kernel is used unblended there, and
    /// the blend's far tail, which a neighbouring energy has, would read as a
    /// reversal.  Between probes the delays are not bounded: a kernel that
    /// changes within one is not caught.
    ///
    /// # Errors
    /// As [`Self::delays_us`].
    pub fn arrivals_rise_with_flight_time(
        &self,
        clock_us: f64,
    ) -> Result<bool, ResolutionParseError> {
        const SAMPLES: usize = 512;
        let (low, high) = self.energy_span_ev;
        let mut energies: Vec<f64> = (0..SAMPLES)
            .map(|i| (high.ln() + (low.ln() - high.ln()) * i as f64 / (SAMPLES - 1) as f64).exp())
            .chain([low, high])
            .chain(self.table.ref_energies().windows(2).flat_map(|pair| {
                [0.25, 0.5, 0.75].map(|f| (pair[0].ln() + f * (pair[1].ln() - pair[0].ln())).exp())
            }))
            .filter(|e| (low..=high).contains(e))
            .collect();
        // From the highest energy, the shortest flight time, to the lowest.
        energies.sort_by(|a, b| b.total_cmp(a));
        energies.dedup();
        let mut previous: Option<(f64, f64)> = None;
        for energy in energies {
            let flight = clock_us / energy.sqrt();
            let (first, last) = self.delays_us(energy)?;
            let arrivals = (flight + first, flight + last);
            if let Some((a, b)) = previous
                && (arrivals.0 <= a || arrivals.1 <= b)
            {
                return Ok(false);
            }
            previous = Some(arrivals);
        }
        Ok(true)
    }

    /// The probability that a neutron of `energy_ev` whose mode arrives at
    /// `mode_arrival_us` is recorded in each bin of `time_edges_us`;
    /// [`TabulatedResolution::bin_probabilities_at`].
    ///
    /// # Errors
    /// As that method.
    pub fn bin_probabilities_at(
        &self,
        energy_ev: f64,
        mode_arrival_us: f64,
        time_edges_us: &[f64],
    ) -> Result<Vec<f64>, ResolutionParseError> {
        self.table
            .bin_probabilities_at(energy_ev, mode_arrival_us, time_edges_us)
    }

    /// The derivative of [`Self::bin_probabilities_at`] with respect to
    /// `mode_arrival_us`, per µs; [`TabulatedResolution::bin_arrival_slopes_at`].
    ///
    /// # Errors
    /// As that method.
    pub fn bin_arrival_slopes_at(
        &self,
        energy_ev: f64,
        mode_arrival_us: f64,
        time_edges_us: &[f64],
    ) -> Result<Vec<f64>, ResolutionParseError> {
        self.table
            .bin_arrival_slopes_at(energy_ev, mode_arrival_us, time_edges_us)
    }
}

/// The distance between the first and the last point at which the weights
/// reach half their largest, the piecewise-linear weights interpolated, or
/// `None` without a positive one.  A kernel that is already above half at its
/// first or last sample, because the table ends with weight left, has that
/// sample as its edge.
fn half_maximum_width(offsets: &[f64], weights: &[f64]) -> Option<f64> {
    let peak = weights.iter().copied().fold(0.0_f64, f64::max);
    if !(peak.is_finite() && peak > 0.0) || offsets.len() < 2 {
        return None;
    }
    let half = 0.5 * peak;
    let last_index = offsets.len() - 1;
    let crossing = |a: usize, b: usize| {
        offsets[a] + (half - weights[a]) / (weights[b] - weights[a]) * (offsets[b] - offsets[a])
    };
    let first = if weights[0] >= half {
        offsets[0]
    } else {
        let i = (0..last_index).find(|&i| weights[i] < half && weights[i + 1] >= half)?;
        crossing(i, i + 1)
    };
    let last = if weights[last_index] >= half {
        offsets[last_index]
    } else {
        let i = (0..last_index)
            .rev()
            .find(|&i| weights[i] >= half && weights[i + 1] < half)?;
        crossing(i, i + 1)
    };
    (last > first).then_some(last - first)
}
