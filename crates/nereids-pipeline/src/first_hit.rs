//! Acquisition metadata for one recorded hit per pixel, trigger and shutter.
//!
//! For raw bin counts `C_k`, the risk set is `R_k = N - sum(C_j, j < k)`.
//! The sum includes earlier bins excluded from fitting and any supplied crop
//! history. Independent Poisson arrivals give
//! `C_k | history ~ Binomial(R_k, 1-exp(-mu_k/N))`.
//! All physical sources that consume a hit belong in the arrival mean `mu_k`.

use nereids_fitting::likelihood::CountObservation;
use serde::{Deserialize, Serialize};

use crate::error::PipelineError;

/// One shutter on the detector time clock. Its start resets every pixel's risk set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shutter {
    /// Inclusive start in microseconds.
    pub start_us: f64,
    /// Exclusive end in microseconds.
    pub end_us: f64,
    /// Known beam-carrying triggers, independent of the proton-charge ratio.
    pub triggers: u64,
}

/// First-hit acquisition for one pixel and run. Counts remain raw integers.
/// Rates per trigger must be constant across the triggers of each shutter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FirstHit {
    /// Ordered, disjoint shutters. Every shutter must intersect the fit window;
    /// each detector bin must lie wholly inside one shutter.
    pub shutters: Vec<Shutter>,
    /// Counts in this pixel from the first shutter's start to the first time
    /// edge. Required (including explicit zero) for a cropped first shutter.
    /// Omit when the first edge is the shutter start.
    pub preceding_counts: Option<u64>,
}

impl FirstHit {
    /// Build the exact conditional observations, preserving all bin history.
    /// Reject missing crop history, mixed shutter bins and inconsistent counts.
    pub fn observations(
        &self,
        time_edges_us: &[f64],
        counts: &[f64],
    ) -> Result<Vec<CountObservation>, PipelineError> {
        let invalid = |message: &str| PipelineError::InvalidParameter(message.into());
        if counts.is_empty() || time_edges_us.len() != counts.len() + 1 {
            return Err(PipelineError::ShapeMismatch(
                "first-hit data need nonempty counts and one more time edge".into(),
            ));
        }
        if !time_edges_us.iter().all(|t| t.is_finite())
            || time_edges_us.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid(
                "first-hit time edges must be finite and increasing",
            ));
        }
        let (first, last) = (time_edges_us[0], time_edges_us[counts.len()]);
        if self.shutters.is_empty()
            || self.shutters.iter().any(|s| {
                !s.start_us.is_finite()
                    || !s.end_us.is_finite()
                    || s.start_us >= s.end_us
                    || s.end_us <= first
                    || s.start_us >= last
                    || s.triggers == 0
                    || s.triggers > (1_u64 << 53)
            })
            || self
                .shutters
                .windows(2)
                .any(|w| w[0].end_us > w[1].start_us)
        {
            return Err(invalid(
                "first-hit shutters must be finite, ordered, disjoint, intersect the window, \
                 and have 1..=2^53 known triggers",
            ));
        }
        let start = &self.shutters[0];
        let preceding = match (first == start.start_us, self.preceding_counts) {
            (true, None) => 0,
            (false, Some(c)) if first > start.start_us => c,
            _ => {
                return Err(invalid(
                    "first-hit crop history is required only when the first edge is after the shutter start",
                ));
            }
        };
        let mut risk = start.triggers.checked_sub(preceding).ok_or_else(|| {
            invalid("first-hit preceding counts exceed the shutter's trigger count")
        })?;
        let mut shutter = 0;
        let mut observations = Vec::with_capacity(counts.len());
        for (k, &count) in counts.iter().enumerate() {
            while shutter + 1 < self.shutters.len()
                && time_edges_us[k] >= self.shutters[shutter].end_us
            {
                shutter += 1;
                risk = self.shutters[shutter].triggers;
            }
            let s = &self.shutters[shutter];
            if time_edges_us[k] < s.start_us || time_edges_us[k + 1] > s.end_us {
                return Err(invalid(
                    "a first-hit bin crosses a shutter boundary or uncovered time",
                ));
            }
            observations.push(CountObservation::first_hit(count, s.triggers, risk)?);
            risk -= count as u64;
        }
        Ok(observations)
    }
}

pub(crate) fn observations(
    first_hit: Option<&FirstHit>,
    time_edges_us: &[f64],
    counts: &[f64],
) -> Result<Vec<CountObservation>, PipelineError> {
    match first_hit {
        Some(acquisition) => acquisition.observations(time_edges_us, counts),
        None => counts
            .iter()
            .map(|&c| Ok(CountObservation::poisson(c)?))
            .collect(),
    }
}

/// Observation-law identity retained in pulse calibration provenance.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountLaw {
    #[default]
    Poisson,
    FirstHitConditionalBinomial,
}
