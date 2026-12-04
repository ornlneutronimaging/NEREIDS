//! The counts the count model expects at stated values, without a fit.

use std::sync::Arc;

use nereids_endf::resonance::ResonanceData;
use nereids_fitting::lm::FitModel;
use nereids_physics::flight_time_grid::FlightTimeGrid;
use nereids_physics::lattice_doppler::PhononSpectrum;

use super::{
    Checked, Furnace, Layout, Measurement, RegionsModel, Value, checked, roles, rule_grid,
    spread_shares,
};
use crate::beam::{BEAM_ORIGIN_US, BeamSpline};
use crate::error::PipelineError;
use crate::open_beam::{BOUND, Calibration, Recorded, validate_live};

/// The expected counts of every region and the grid they were computed on.
#[derive(Debug, Clone)]
pub struct ExpectedCounts {
    /// Each region's open-beam counts, then its sample counts, one per bin.
    pub regions: Vec<[Vec<f64>; 2]>,
    /// Step, in µs, of the grid.
    pub step_us: f64,
    /// Number of points of the grid.
    pub points: usize,
    /// Halvings of the grid at the calibration's `t0`, flight path and pulse.
    pub halvings: usize,
}

/// `Σ_k (μ_fine − μ_coarse)² / μ_fine` over the bins `fine` predicts non-empty.
fn grid_change(fine: &[f64], coarse: &[f64]) -> f64 {
    fine.iter()
        .zip(coarse)
        .filter(|(fine, _)| **fine > 0.0)
        .map(|(fine, coarse)| (fine - coarse).powi(2) / fine)
        .sum()
}

/// The counts [`fit_counts`](super::fit_counts)'s count model expects in both
/// runs of every region, live fractions included, without a fit.
///
/// Each quantity takes its known, starting or measured value. The regions'
/// counts are not read, so a [`FirstHit`](crate::first_hit::FirstHit) run's
/// counts are its arrivals, before the first-hit response. A pulse
/// calibration's prior adds no term.
///
/// # Arguments
/// * `beams` - Each region's beam per µs, in the regions' order, a function
///   of the time on the time edges' clock at which a neutron arrives without
///   the pulse's delay.
/// * `halvings` - `Some(n)` halves the grid at the calibration's `t0`, flight
///   path and pulse `n` times. `None` halves the rule's grid until halving
///   changes the counts by at most [`BOUND`] in `Σ (fine − coarse)² / fine`.
///
/// # Returns
/// With the measurement and calibration of a fit that held every quantity
/// known, that fit's beams and its
/// [`CountsFit::halvings`](super::CountsFit::halvings):
/// [`RegionFit::arrivals`](super::RegionFit::arrivals), which a run without
/// a first-hit acquisition has as its
/// [`RegionFit::predicted`](super::RegionFit::predicted).
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] unless there is one beam per region and
/// one live fraction, when given, per bin.
/// [`PipelineError::InvalidParameter`] if an expected count is negative or
/// not finite, for a first-hit run of a region of several pixels or with
/// live fractions, and for every value, material, pulse and geometry
/// [`fit_counts`](super::fit_counts) refuses.
/// [`PipelineError::FlightTimeGrid`] for the grid's refusals, its point cap
/// included. Refusals of [`fit_counts`](super::fit_counts) that concern the
/// counts or the fit do not apply: a measurement without a material, or of
/// fewer than eight bins, is accepted.
pub fn expected_counts(
    measurement: &Measurement,
    calibration: &Calibration,
    beams: &[BeamSpline],
    halvings: Option<usize>,
) -> Result<ExpectedCounts, PipelineError> {
    let regions = &measurement.regions;
    if beams.len() != regions.len() {
        return Err(PipelineError::ShapeMismatch(format!(
            "{} beams for {} regions",
            beams.len(),
            regions.len()
        )));
    }
    let Checked {
        shape,
        sample_parameters,
        lines,
        instrument,
        base,
        resonances_in_span,
        ..
    } = checked(measurement, calibration)?;
    let bins = measurement.time_edges_us.len() - 1;
    let mut live = Vec::with_capacity(2 * regions.len() * bins);
    for (r, region) in regions.iter().enumerate() {
        for (acquisition, (run, fractions)) in region.first_hit.iter().zip([
            ("open-beam", &region.open_live),
            ("sample", &region.sample_live),
        ]) {
            if acquisition.is_some() && (region.pixels != 1.0 || fractions.is_some()) {
                return Err(super::in_region(
                    r,
                    PipelineError::InvalidParameter(
                        "first-hit data require one pixel per region and no live efficiency array"
                            .into(),
                    ),
                ));
            }
            live.extend(
                validate_live(run, fractions.as_deref(), bins)
                    .map_err(|e| super::in_region(r, e))?,
            );
        }
    }
    let sizes: Vec<usize> = beams.iter().map(|beam| beam.coefficients().len()).collect();
    let pixels: Vec<f64> = regions.iter().map(|region| region.pixels).collect();
    let switches: Vec<[bool; 2]> = regions
        .iter()
        .map(|region| {
            [region.capture_gammas, region.in_scatter].map(|value| value != Value::Known(0.0))
        })
        .collect();
    let mut layout = Layout::new(roles(&sizes, &shape), &pixels, &switches);
    layout.storage_span = calibration.pulse.storage_span();
    let layout = Arc::new(layout);
    let beam_origin_us = BEAM_ORIGIN_US;
    let params: Vec<f64> = beams
        .iter()
        .flat_map(|beam| beam.coefficients().iter().copied())
        .chain(sample_parameters.iter().map(|parameter| parameter.value))
        .chain(instrument.iter().map(|parameter| parameter.value))
        .collect();
    let lattices: Vec<Option<PhononSpectrum>> = regions
        .iter()
        .map(|region| region.material.as_ref().and_then(|m| m.lattice.clone()))
        .collect();
    let resonances: Vec<Arc<[ResonanceData]>> = regions
        .iter()
        .map(|region| {
            region
                .material
                .iter()
                .flat_map(|material| material.isotopes.iter().map(|(data, _)| data.clone()))
                .collect()
        })
        .collect();
    let frames = measurement
        .room_background
        .map_or([0.0; 2], |room| room.frames);
    let mixing = spread_shares(measurement)?;
    let scattered = Furnace::new(measurement);
    let counts_on = |grid: &Arc<FlightTimeGrid>| -> Result<Vec<f64>, PipelineError> {
        let model = Recorded {
            model: RegionsModel::new(
                grid,
                beams,
                &resonances,
                (measurement.charge_ratio, frames),
                beam_origin_us,
                &layout,
            )
            .lattices(&lattices)
            .spread(mixing.clone())
            .environment(scattered.clone())
            .filtered(measurement.filter.as_ref())?,
            live: &live,
        };
        let counts = model.evaluate(&params)?;
        match counts
            .iter()
            .enumerate()
            .find(|(_, count)| !(count.is_finite() && **count >= 0.0))
        {
            Some((k, count)) => Err(PipelineError::InvalidParameter(format!(
                "the expected {} count of region {} in bin {} is {count}",
                ["open-beam", "sample"][(k / bins) % 2],
                k / (2 * bins),
                k % bins
            ))),
            None => Ok(counts),
        }
    };
    let (grid, counts, halvings) = match halvings {
        Some(wanted) => {
            let mut grid = Arc::new(base);
            for _ in 0..wanted {
                grid = grid.halved_shared()?;
            }
            let counts = counts_on(&grid)?;
            (grid, counts, wanted)
        }
        None => {
            let filter = measurement.filter.as_ref();
            let (mut grid, mut halvings) =
                rule_grid(&lines, &layout, filter, &base, &resonances_in_span, &params)?;
            let mut coarse = counts_on(&grid)?;
            loop {
                let finer = grid.halved_shared()?;
                let fine = counts_on(&finer)?;
                let change = grid_change(&fine, &coarse);
                (grid, coarse, halvings) = (finer, fine, halvings + 1);
                if change <= BOUND {
                    break (grid, coarse, halvings);
                }
            }
        }
    };
    Ok(ExpectedCounts {
        regions: counts
            .chunks(2 * bins)
            .map(|both| [both[..bins].to_vec(), both[bins..].to_vec()])
            .collect(),
        step_us: grid.step_us(),
        points: grid.flight_times_us().len(),
        halvings,
    })
}
