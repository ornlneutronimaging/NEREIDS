//! The beam, in neutrons per µs of flight time, fitted to the open-beam counts
//! it produces through the instrument pulse.

use std::ops::RangeInclusive;
use std::sync::Arc;

use nereids_fitting::error::FittingError;
use nereids_fitting::lm::{FitModel, FlatMatrix};
use nereids_fitting::parameters::{FitParameter, ParameterSet};
use nereids_fitting::poisson::{PoissonConfig, PoissonResult, Prior, Rejected, Stop, poisson_fit};
use nereids_physics::flight_time_grid::{FlightTimeGrid, FlightTimeGridError};
use nereids_physics::ikeda_carpenter::{
    DETECTOR_TAIL_DECAY_US, DetectorPulse, DetectorTail, EnergyLaw, IkedaCarpenterParams,
};

use crate::beam::{BEAM_ORIGIN_US, BeamSpline};
use crate::counts_fit::{Filter, NEGLIGIBLE_PREDICTION, Value};
use crate::error::PipelineError;
use crate::pulse_calibration::PulsePrior;

/// Largest `Σ_k (μ_fine − μ_coarse)² / μ_fine`, over bins predicted non-empty,
/// by which halving the grid may change the predicted counts for the finer
/// grid to be accepted.
pub const BOUND: f64 = 0.01;

pub(crate) const PULSE_NUMBERS: [&str; 11] = [
    "α₀", "α₁", "β₀", "β₁", "R", "h²", "R_high", "f", "τ_D", "p_α", "p_β",
];

const NO_TAIL: [Value; 2] = [Value::Known(0.0), Value::Known(1.0)];

const RATE: (RangeInclusive<f64>, &str) = (0.0..=f64::INFINITY, "0 or more");

const FRACTION: (RangeInclusive<f64>, &str) = (0.0..=1.0, "within 0–1");

const CONSTANT: Value = Value::Known(0.0);

/// A neutron of flight time `u` over the flight path `flight_path_m` (m)
#[derive(Debug, Clone)]
pub struct Calibration {
    pub t0_us: Value,
    pub flight_path_m: Value,
    pub pulse: Pulse,
}

impl Calibration {
    pub(crate) fn instrument(&self) -> Result<Vec<FitParameter>, PipelineError> {
        let pulse = &self.pulse;
        let ranges = [
            RATE,
            RATE,
            RATE,
            RATE,
            FRACTION,
            RATE,
            FRACTION,
            FRACTION,
            (DETECTOR_TAIL_DECAY_US, "from 1e-9 to 1e9"),
            FRACTION,
            FRACTION,
        ];
        let mut parameters = vec![
            self.t0_us
                .parameter("t0", f64::NEG_INFINITY..=f64::INFINITY, "any real number")?,
            self.flight_path_m.parameter(
                "flight path",
                f64::MIN_POSITIVE..=f64::INFINITY,
                "positive",
            )?,
        ];
        for ((name, value), (range, allowed)) in
            PULSE_NUMBERS.into_iter().zip(pulse.numbers()).zip(ranges)
        {
            parameters.push(value.parameter(name, range, allowed)?);
        }
        Ok(parameters)
    }
}

/// The Ikeda–Carpenter pulse with `α = α₀·E^p_α + α₁` and `β = β₀·E^p_β + β₁`
/// in 1/µs, `E` in eV, a storage fraction `R` over `energy_span_ev`, or linear in
/// 0.
#[derive(Debug, Clone)]
pub struct Pulse {
    /// `[α₀, α₁]`, in 1/(µs·eV^p_α) and 1/µs, each 0 or more.
    pub alpha: [Value; 2],
    /// `[β₀, β₁]`, in 1/(µs·eV^p_β) and 1/µs, each 0 or more.
    pub beta: [Value; 2],
    /// `[p_α, p_β]`, each within 0–1; 1/2 is slowing down in an infinite medium.
    pub exponents: [Value; 2],
    /// `R`, within 0–1: the storage fraction, at the low end of
    /// `energy_span_ev` when [`Self::r_high`] is given.
    pub r: Value,
    /// `h²` in µs², 0 or more.
    pub fwhm_squared_us2: Value,
    /// `R_high`, within 0–1: the storage fraction at the high end of
    pub r_high: Option<Value>,
    /// `[f, τ_D]`: the detector records a fraction `f` (0–1) of the counts
    /// late by an exponential delay of mean `τ_D` µs (from 1e-9 to 1e9),
    /// and the rest at their arrival; the time background is recorded
    /// as it arrives.  `None` records every count at its arrival.
    pub detector_tail: Option<[Value; 2]>,
    /// `(low, high)`, the energies in eV the laws hold over; a window that
    /// neutrons from outside them can reach is refused.
    pub energy_span_ev: (f64, f64),
    /// Samples across the prompt core that find the pulse's rise, which sets
    /// the grid's first step; at least 8.
    pub n_tau: usize,
    /// `(low, high)`, the energies in eV of the lowest and highest resonance
    /// between a calibration foil's time edges, those in a window its library
    /// leaves out included.
    /// [`fit_counts`](crate::counts_fit::fit_counts) refuses a sample with a
    /// resonance outside them, of an isotope not known to be absent, between
    /// the energies of its last and first time edges; a resonance outside
    /// those energies, whose neutrons reach the window only through the
    /// pulse's delay, is not checked.  `None` checks nothing.
    pub line_span_ev: Option<(f64, f64)>,
    /// A calibration of some of the numbers, from
    /// [`PulseCalibration::calibration`](crate::pulse_calibration::PulseCalibration::calibration),
    /// that [`fit_counts`](crate::counts_fit::fit_counts) fits them with;
    /// [`fit_open_beam`] uses their starting values.
    pub prior: Option<PulsePrior>,
}

impl Pulse {
    /// `[α₀, α₁, β₀, β₁, R, h², R_high, f, τ_D, p_α, p_β]`, in the order of the
    /// fit's pulse numbers; `R_high` known 0 and unused without one, and `f`
    /// known 0 without a detector tail.
    pub(crate) fn numbers(&self) -> [&Value; 11] {
        let [f, decay] = self.detector_tail.as_ref().unwrap_or(&NO_TAIL);
        [
            &self.alpha[0],
            &self.alpha[1],
            &self.beta[0],
            &self.beta[1],
            &self.r,
            &self.fwhm_squared_us2,
            self.r_high.as_ref().unwrap_or(&CONSTANT),
            f,
            decay,
            &self.exponents[0],
            &self.exponents[1],
        ]
    }

    /// The energies in eV the storage fraction changes over, `None` when it
    /// is constant.
    pub(crate) fn storage_span(&self) -> Option<(f64, f64)> {
        self.r_high.map(|_| self.energy_span_ev)
    }

    pub(crate) fn at(&self, numbers: &[f64]) -> Result<DetectorPulse, PipelineError> {
        DetectorPulse::new(
            laws(numbers, self.storage_span()),
            self.energy_span_ev,
            self.n_tau,
        )
        .map_err(|e| PipelineError::InvalidParameter(e.to_string()))
    }
}

/// The laws of pulse numbers `numbers`, the storage fraction linear in `√E`
pub(crate) fn laws(numbers: &[f64], storage_span: Option<(f64, f64)>) -> IkedaCarpenterParams {
    IkedaCarpenterParams {
        alpha: EnergyLaw::PowerE {
            a0: numbers[0],
            a1: numbers[1],
            exponent: numbers[9],
        },
        beta: EnergyLaw::PowerE {
            a0: numbers[2],
            a1: numbers[3],
            exponent: numbers[10],
        },
        r: storage_span.map_or(EnergyLaw::Const(numbers[4]), |span_ev| {
            EnergyLaw::SqrtEBetween {
                low: numbers[4],
                high: numbers[6],
                span_ev,
            }
        }),
        burst_sigma_us: None,
        channel_fwhm_us: Some(numbers[5].sqrt()),
        detector_tail: Some(DetectorTail {
            fraction: numbers[7],
            decay_us: numbers[8],
        }),
    }
}

/// The fitted open beam.
#[derive(Debug, Clone)]
pub struct OpenBeamFit {
    /// The beam per µs over the flight-time grid's range, read at arrival times
    /// on the edges' clock; its knots span the first and last edges' times.
    /// `covariance` shows how well the counts determine it.
    pub beam: BeamSpline,
    /// Half the Poisson deviance at the fit.
    pub deviance: f64,
    /// Whether the fitter converged.  It certifies the minimisation, not that
    /// the counts determine every coefficient; `covariance` shows that.
    pub converged: bool,
    /// Covariance of the beam's coefficients, scaled by `overdispersion`, or
    /// at the Poisson scale when that is `None`; rows and columns of a
    /// coefficient the counts leave undetermined, or hold at a negligible
    /// beam, are NaN.  `None` when the fit did not converge.
    pub covariance: Option<FlatMatrix>,
    /// Variance of the counts over their Poisson variance, at least 1: the
    /// richest fitted beam's Pearson χ² over the bins predicted at least one
    /// count, per degree of freedom (each bin's one less its leverage), divided
    /// by one plus the mean of `(y − μ)/μ` over those bins (D. Fletcher,
    /// Biometrika 99, 230–237, 2012), for independent bins.  Beam structure
    /// finer than every candidate is counted in it as noise; such a beam is
    /// not supported and is fitted smooth, which shows as an overdispersion
    /// far above the detector's.  `None` when the fit did not converge or
    /// those bins leave less than one degree of freedom after the
    /// coefficients' leverage.
    pub overdispersion: Option<f64>,
    /// Whether the chosen beam is the richest fitted; the counts may then hold
    /// structure finer than its intervals, whose misfit `overdispersion`
    /// includes.
    pub at_limit: bool,
    /// Step, in µs, of the returned fit's grid, which meets [`BOUND`] when the
    /// fit converged.
    pub step_us: f64,
    /// Number of points of that grid.
    pub points: usize,
    /// How many times the first grid was halved to reach it.
    pub halvings: usize,
}

/// Fit the beam to the raw open-beam counts `open_counts` of the time bins
/// `time_edges_us` (µs), each bin recording the fraction `open_live` of the
/// counts arriving in it, or every one when that is `None`.  `known` gives,
/// per bin, the counts that arrive without the beam, before the live fraction,
/// or none when that is `None`.  `ln φ`, the
/// logarithm of the beam, is a cubic spline in `ln u` with knots from the
/// first edge's time to the last edge's on the edges' clock; outside them the beam is the
/// spline's continuation, which reaches the bins only through the pulse's
/// delay or, for a folded pulse, its early tail.  Neutrons faster than the
/// grid's range, each reaching the bins with less than
/// [`NEGLIGIBLE_ARRIVAL_PROBABILITY`](nereids_physics::ikeda_carpenter::NEGLIGIBLE_ARRIVAL_PROBABILITY)
/// chance, are left out.
///
/// The number of spline intervals doubles from one while the coefficients
/// number at most half the bins and each interval spans two bins or more.
/// Each candidate is fitted on a grid halved,
/// and the beam refitted on each finer grid, until the refitted beam's
/// predicted counts differ from the coarser grid's by at most [`BOUND`].  A
/// candidate that does not converge, or needs more grid points than allowed,
/// ends the ladder.  The candidate with the lowest `D / overdispersion + 2k` is
/// returned, `D` twice its deviance and `k` its coefficients.
///
/// Counts too sparse to determine the beam are not supported: the fit may not
/// converge, may leave coefficients undetermined (NaN in `covariance`), or,
/// when its beam varies faster than a grid within the point cap resolves, end
/// the ladder or, for the first candidate, refuse the fit.
///
/// Beam structure at or near the window's first edge is not supported: before
/// the edge, where neutrons reach the bins only through the pulse's delay, the
/// beam is the spline's continuation, which the counts cannot check.  Its error
/// biases the fitted beam near that edge and, through the continuation's mean
/// curvature, elsewhere; structure just before the edge can leave the first
/// bins unmatched, which shows as `at_limit` with an overdispersion far above
/// the detector's.  Start the window where the beam is smooth.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] unless there is one count, and one live
/// fraction and one known count when given, per bin;
/// [`PipelineError::InvalidParameter`] if a count is not a whole non-negative
/// number, every count is zero, a live fraction is not in (0, 1], a known
/// count is not finite and 0 or more, there are
/// fewer than 8 bins (one interval's four coefficients and as many bins again
/// to measure the noise), a known, starting or measured value of the
/// calibration is not finite and in its quantity's range, a measured one's sd
/// is not finite and positive, bounds are not `lower < upper` in that range
/// with the start between them, the pulse's energy span is not `0 < low <
/// high`, its `n_tau` is below 8, its starting `α` or `β` is below 1e-9
/// µs⁻¹ at an end of the span, the first edge is not after 0 µs, or the grid's
/// earliest point at the starting `t0` is not after 0 µs;
/// [`PipelineError::FlightTimeGrid`] for the grid's refusals, including the
/// first candidate's halving past the point cap; [`PipelineError::Fitting`] if
/// the fitter refuses.
pub fn fit_open_beam(
    time_edges_us: &[f64],
    open_counts: &[f64],
    calibration: &Calibration,
    open_live: Option<&[f64]>,
    known: Option<&[f64]>,
) -> Result<OpenBeamFit, PipelineError> {
    open_beam_with_intervals(
        time_edges_us,
        open_counts,
        calibration,
        open_live,
        known,
        None,
        None,
    )
}

/// The open-beam fit with `intervals` chosen, or by the ladder for `None`,
/// through `filter` at its areal density, or through none.
pub(crate) fn open_beam_with_intervals(
    time_edges_us: &[f64],
    open_counts: &[f64],
    calibration: &Calibration,
    open_live: Option<&[f64]>,
    known: Option<&[f64]>,
    intervals: Option<usize>,
    filter: Option<(&Filter, f64)>,
) -> Result<OpenBeamFit, PipelineError> {
    let start: Vec<f64> = calibration
        .instrument()?
        .iter()
        .map(|parameter| parameter.value)
        .collect();
    let t0_us = start[0];
    if let Some(&first) = time_edges_us.first()
        && first <= BEAM_ORIGIN_US
    {
        return Err(PipelineError::InvalidParameter(format!(
            "the open-beam fit needs the first time edge after {BEAM_ORIGIN_US} µs, the beam's \
             origin; got {first} µs"
        )));
    }
    let grid = Arc::new(FlightTimeGrid::new(
        time_edges_us,
        t0_us,
        start[1],
        &calibration.pulse.at(&start[2..])?,
    )?);
    let earliest = t0_us + grid.range_us().0 - BEAM_ORIGIN_US;
    if earliest <= 0.0 {
        return Err(PipelineError::InvalidParameter(format!(
            "the open-beam fit reads the beam at {earliest} µs from its origin, at or before it; \
             the starting t0 is too early for these edges and this pulse"
        )));
    }
    validate_counts("open-beam", open_counts, time_edges_us.len() - 1)?;
    let live = validate_live("open-beam", open_live, time_edges_us.len() - 1)?;
    let known = validate_known(known, time_edges_us.len() - 1)?;

    let coefficients = |intervals: usize| intervals + 3;
    let admits = |intervals: usize| {
        2 * coefficients(intervals) <= open_counts.len()
            && spans_two_bins(time_edges_us, BEAM_ORIGIN_US, intervals)
    };
    if !admits(1) {
        return Err(PipelineError::InvalidParameter(format!(
            "the open-beam fit needs at least {} time bins, one interval's {} coefficients \
             and as many again to measure the noise; got {}",
            2 * coefficients(1),
            coefficients(1),
            open_counts.len()
        )));
    }

    let u_first = time_edges_us[0] - BEAM_ORIGIN_US;
    let u_last = time_edges_us[time_edges_us.len() - 1] - BEAM_ORIGIN_US;
    let constant = BeamSpline::constant(u_first, u_last, 1.0);
    let unit = OpenBeamModel::new(&grid, &constant, &[]).filtered(filter)?;
    let per_unit_beam = grid.predict(&unit.beam(constant.coefficients()))?;
    let recorded: f64 = per_unit_beam.iter().zip(&live).map(|(c, l)| l * c).sum();
    let per_us = open_counts.iter().sum::<f64>() / recorded;
    // A weaker beam records fewer than NEGLIGIBLE_PREDICTION counts in the open-beam run.
    let negligible = (NEGLIGIBLE_PREDICTION / recorded).ln();
    let ladder_start = BeamSpline::constant(u_first, u_last, per_us).above(negligible);
    let fit_beam = |start: &BeamSpline| fit_beam(&grid, start, open_counts, &live, &known, filter);
    let mut ladder = vec![fit_beam(&ladder_start)?];
    while let Some(start) = ladder
        .last()
        .filter(|candidate| candidate.fit.converged && admits(2 * candidate.beam.intervals()))
        .map(|candidate| candidate.beam.refined())
    {
        match fit_beam(&start) {
            Ok(candidate) if candidate.fit.converged => ladder.push(candidate),
            Ok(_)
            | Err(PipelineError::FlightTimeGrid(FlightTimeGridError::TooManyPoints { .. })) => {
                break;
            }
            Err(error) => return Err(error),
        }
    }

    let richest = &ladder[ladder.len() - 1].fit;
    let overdispersion = overdispersion(
        open_counts,
        richest,
        &counted(richest, 0..open_counts.len()),
        0.0,
    );
    let scale = overdispersion.unwrap_or(1.0);
    let criterion = |candidate: &Candidate| {
        2.0 * candidate.fit.result.deviance / scale
            + 2.0 * candidate.beam.coefficients().len() as f64
    };
    let (chosen, _) =
        ladder
            .iter()
            .map(criterion)
            .enumerate()
            .fold(
                (0, f64::INFINITY),
                |best, (i, q)| {
                    if q < best.1 { (i, q) } else { best }
                },
            );
    let chosen = match intervals {
        None => chosen,
        Some(k) => ladder
            .iter()
            .position(|candidate| candidate.beam.intervals() == k)
            .ok_or_else(|| {
                FittingError::EvaluationFailed(format!(
                    "the open-beam fit does not converge with {k} intervals"
                ))
            })?,
    };
    let at_limit = chosen + 1 == ladder.len();
    let Candidate { beam, fit } = ladder.swap_remove(chosen);
    Ok(OpenBeamFit {
        beam,
        deviance: fit.result.deviance,
        converged: fit.converged,
        covariance: fit
            .result
            .covariance
            .filter(|_| fit.converged)
            .map(|mut covariance| {
                covariance.data.iter_mut().for_each(|v| *v *= scale);
                covariance
            }),
        overdispersion,
        at_limit,
        step_us: fit.step_us,
        points: fit.points,
        halvings: fit.halvings,
    })
}

/// Whether each of `intervals` equal steps of `ln u` across the bins spans two bins or more.
fn spans_two_bins(time_edges_us: &[f64], origin_us: f64, intervals: usize) -> bool {
    let last = time_edges_us.len() - 1;
    let (low, high) = (
        time_edges_us[0] - origin_us,
        time_edges_us[last] - origin_us,
    );
    let bins_before = |knot: usize| {
        if knot == intervals {
            return last as f64;
        }
        let t = origin_us + low * (high / low).powf(knot as f64 / intervals as f64);
        let bin = time_edges_us
            .partition_point(|edge| *edge <= t)
            .clamp(1, last)
            - 1;
        bin as f64 + (t - time_edges_us[bin]) / (time_edges_us[bin + 1] - time_edges_us[bin])
    };
    // 1e-9 of a bin is the rounding of an interval that spans two bins exactly.
    (0..intervals).all(|k| bins_before(k + 1) - bins_before(k) >= 2.0 - 1e-9)
}

pub(crate) fn validate_counts(run: &str, counts: &[f64], bins: usize) -> Result<(), PipelineError> {
    if counts.len() != bins {
        return Err(PipelineError::ShapeMismatch(format!(
            "{} {run} counts for {bins} time bins",
            counts.len()
        )));
    }
    if let Some((bin, count)) = counts.iter().enumerate().find(|(_, c)| !whole(**c)) {
        return Err(PipelineError::InvalidParameter(format!(
            "{run} counts must be whole non-negative numbers, got {count} in bin {bin}"
        )));
    }
    if counts.iter().all(|&c| c == 0.0) {
        return Err(PipelineError::InvalidParameter(format!(
            "the {run} run has no counts"
        )));
    }
    Ok(())
}

pub(crate) fn whole(count: f64) -> bool {
    count.is_finite() && count >= 0.0 && count.fract() == 0.0
}

pub(crate) fn validate_live(
    run: &str,
    live: Option<&[f64]>,
    bins: usize,
) -> Result<Vec<f64>, PipelineError> {
    let live = live.map_or_else(|| vec![1.0; bins], <[f64]>::to_vec);
    if live.len() != bins {
        return Err(PipelineError::ShapeMismatch(format!(
            "{} {run} live fractions for {bins} time bins",
            live.len()
        )));
    }
    if let Some((bin, fraction)) = live
        .iter()
        .enumerate()
        .find(|(_, l)| !(**l > 0.0 && **l <= 1.0))
    {
        return Err(PipelineError::InvalidParameter(format!(
            "{run} live fractions must be in (0, 1], got {fraction} in bin {bin}"
        )));
    }
    Ok(live)
}

fn validate_known(known: Option<&[f64]>, bins: usize) -> Result<Vec<f64>, PipelineError> {
    let known = known.map_or_else(|| vec![0.0; bins], <[f64]>::to_vec);
    if known.len() != bins {
        return Err(PipelineError::ShapeMismatch(format!(
            "{} known open-beam counts for {bins} time bins",
            known.len()
        )));
    }
    if let Some((bin, count)) = known
        .iter()
        .enumerate()
        .find(|(_, g)| !(g.is_finite() && **g >= 0.0))
    {
        return Err(PipelineError::InvalidParameter(format!(
            "known open-beam counts must be finite and 0 or more, got {count} in bin {bin}"
        )));
    }
    Ok(known)
}

pub(crate) const COUNTS_TO_MEASURE_NOISE: f64 = 1.0;

pub(crate) fn counted(fit: &GridFit, bins: std::ops::Range<usize>) -> Vec<usize> {
    bins.filter(|&k| fit.predicted[k] >= COUNTS_TO_MEASURE_NOISE)
        .collect()
}

pub(crate) fn overdispersion(
    observed: &[f64],
    fit: &GridFit,
    counted: &[usize],
    shared_leverage: f64,
) -> Option<f64> {
    let leverage = fit.result.leverage.as_ref().filter(|_| fit.converged)?;
    let (pearson, skew, freedom) =
        counted
            .iter()
            .fold((0.0, 0.0, 0.0), |(pearson, skew, freedom), &k| {
                let (y, mu) = (observed[k], fit.predicted[k]);
                (
                    pearson + (y - mu).powi(2) / mu,
                    skew + (y - mu) / mu,
                    freedom + 1.0 - leverage[k],
                )
            });
    let fletcher = 1.0 + skew / counted.len() as f64;
    let freedom = freedom - shared_leverage;
    (freedom >= 1.0)
        .then(|| (pearson / freedom / fletcher).clamp(1.0, f64::INFINITY))
        .filter(|phi| phi.is_finite())
}

struct Candidate {
    beam: BeamSpline,
    fit: GridFit,
}

fn fit_beam(
    first_grid: &Arc<FlightTimeGrid>,
    start: &BeamSpline,
    open_counts: &[f64],
    live: &[f64],
    known: &[f64],
    filter: Option<(&Filter, f64)>,
) -> Result<Candidate, PipelineError> {
    let mut parameters = ParameterSet::new(
        start
            .coefficients()
            .iter()
            .enumerate()
            .map(|(i, &c)| FitParameter {
                lower: start.floor(),
                ..FitParameter::unbounded(format!("beam {i}"), c)
            })
            .collect(),
    );
    let dispersion = vec![1.0; open_counts.len()];
    let fit = fit_on_halved_grids(
        first_grid,
        &mut parameters,
        open_counts,
        &dispersion,
        &[],
        |grid| {
            Ok(Recorded {
                model: OpenBeamModel::new(grid, start, known).filtered(filter)?,
                live,
            })
        },
        |spread, _, _| Ok(spread <= BOUND),
    )?;
    Ok(Candidate {
        beam: start.with_coefficients(&fit.result.params),
        fit,
    })
}

pub(crate) struct GridFit {
    pub(crate) result: PoissonResult,
    pub(crate) converged: bool,
    pub(crate) unconverged: Option<String>,
    pub(crate) predicted: Vec<f64>,
    pub(crate) coarse: Arc<FlightTimeGrid>,
    pub(crate) fine: Arc<FlightTimeGrid>,
    pub(crate) step_us: f64,
    pub(crate) points: usize,
    pub(crate) halvings: usize,
}

pub(crate) fn fit_on_halved_grids<M: FitModel>(
    first_grid: &Arc<FlightTimeGrid>,
    parameters: &mut ParameterSet,
    observed: &[f64],
    dispersion: &[f64],
    priors: &[Prior],
    model_on: impl Fn(&Arc<FlightTimeGrid>) -> Result<M, PipelineError>,
    done: impl Fn(f64, &FlightTimeGrid, &[f64]) -> Result<bool, PipelineError>,
) -> Result<GridFit, PipelineError> {
    let dispersed: Vec<f64> = observed
        .iter()
        .zip(dispersion)
        .map(|(y, d)| y / d)
        .collect();
    let mut grid = Arc::clone(first_grid);
    let mut coarse = model_on(&grid)?;
    let mut halvings = 0;
    loop {
        let finer = Arc::new(grid.halved()?);
        let fine = model_on(&finer)?;
        let result = poisson_fit(
            &Dispersed {
                model: &fine,
                dispersion,
            },
            &dispersed,
            priors,
            parameters,
            &PoissonConfig::default(),
        )?;
        let unconverged = match result.stop {
            Stop::Minimum if result.params.iter().all(|p| p.is_finite()) => None,
            Stop::Minimum => Some("a fitted number is not finite".to_string()),
            stop => {
                let free = parameters.free_indices();
                let names: Vec<&str> = (result.moving.iter())
                    .map(|&j| &*parameters.params[free[j]].name)
                    .collect();
                let mut rule = stop.to_string();
                if let (false, Some(left), Some((alone, own))) =
                    (names.is_empty(), result.decrement, result.own)
                {
                    let (names, alone) = (names.join(", "), &parameters.params[free[alone]].name);
                    rule += &format!(
                        ", still moving {names} with a further decrease of {left:.2e} predicted, \
                         {own:.2e} at most by {alone} with the others held"
                    );
                }
                let Rejected {
                    refused,
                    impossible,
                    reason,
                    tested,
                    alone,
                    again,
                    around,
                    most,
                    ..
                } = &result.rejected;
                if let Some((predicted, rise)) = tested {
                    rule += &format!(
                        "; the last trial step that could lower the objective raised it by \
                         {rise:.2e} where a decrease of {predicted:.2e} was predicted"
                    );
                }
                if let Some((alone, moved, rise)) = *alone {
                    let name = &parameters.params[free[alone]].name;
                    rule += &format!(
                        ", and its change of {name} by {moved:.2e} alone raised it by {rise:.2e}"
                    );
                }
                if let Some([half, opposite]) = around {
                    rule += &format!(
                        "; half that change raised it by {half:.2e} and the opposite change by \
                         {opposite:.2e}"
                    );
                }
                if let Some((k, before, after, changed)) = *most {
                    let edges = grid.time_edges_us();
                    let (block, bin) = (k / (edges.len() - 1), k % (edges.len() - 1));
                    let run = ["open-beam", "sample"][block % 2];
                    let scale = Some(dispersion[k]).filter(|d| d.is_finite()).unwrap_or(1.0);
                    // A negative prediction is passed to the fitter undivided.
                    let raw = |count: f64| if count < 0.0 { count } else { scale * count };
                    rule += &format!(
                        "; it changed {changed} predicted counts by more than 1e-6 of themselves, \
                         most the {run} count of region {} from {:.3} to {:.3} µs, from {:.6e} to \
                         {:.6e}",
                        block / 2,
                        edges[bin],
                        edges[bin + 1],
                        raw(before),
                        raw(after)
                    );
                }
                if let Some(again) = again.filter(|again| *again != 0.0) {
                    rule += &format!(
                        "; evaluated again at the same quantities the objective differs by \
                         {again:.2e}"
                    );
                }
                if refused + impossible > 0 {
                    rule += &format!(
                        "; {impossible} of its rejected trial steps predicted a negative count, \
                         or zero where something was counted, and the model refused {refused}"
                    );
                    if let Some(reason) = reason {
                        rule += &format!(": {reason}");
                    }
                }
                Some(rule)
            }
        };
        let converged = unconverged.is_none();
        let predicted = fine.evaluate(&result.params)?;
        let spread: f64 = predicted
            .iter()
            .zip(coarse.evaluate(&result.params)?)
            .filter(|(fine, _)| **fine > 0.0)
            .map(|(fine, coarse)| (fine - coarse).powi(2) / fine)
            .sum();
        let coarse_grid = std::mem::replace(&mut grid, finer);
        coarse = fine;
        halvings += 1;
        if !converged || done(spread, &coarse_grid, &result.params)? {
            return Ok(GridFit {
                result,
                converged,
                unconverged,
                predicted,
                coarse: coarse_grid,
                fine: Arc::clone(&grid),
                step_us: grid.step_us(),
                points: grid.flight_times_us().len(),
                halvings,
            });
        }
    }
}

struct Dispersed<'a, M> {
    model: &'a M,
    dispersion: &'a [f64],
}

impl<M: FitModel> FitModel for Dispersed<'_, M> {
    fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
        let counts = self.model.evaluate(params)?;
        Ok(counts
            .iter()
            .zip(self.dispersion)
            .map(|(&c, d)| if c < 0.0 { c } else { c / d })
            .collect())
    }

    fn analytical_jacobian(
        &self,
        params: &[f64],
        free_param_indices: &[usize],
        y_current: &[f64],
    ) -> Option<FlatMatrix> {
        let mut jacobian = self
            .model
            .analytical_jacobian(params, free_param_indices, y_current)?;
        for (row, d) in self.dispersion.iter().enumerate() {
            for col in 0..free_param_indices.len() {
                *jacobian.get_mut(row, col) /= d;
            }
        }
        Some(jacobian)
    }
}

pub(crate) struct Recorded<'a, M> {
    pub(crate) model: M,
    pub(crate) live: &'a [f64],
}

impl<M: FitModel> FitModel for Recorded<'_, M> {
    fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
        let counts = self.model.evaluate(params)?;
        Ok(counts.iter().zip(self.live).map(|(c, l)| l * c).collect())
    }

    fn analytical_jacobian(
        &self,
        params: &[f64],
        free_param_indices: &[usize],
        y_current: &[f64],
    ) -> Option<FlatMatrix> {
        let mut jacobian = self
            .model
            .analytical_jacobian(params, free_param_indices, y_current)?;
        for (row, l) in self.live.iter().enumerate() {
            for col in 0..free_param_indices.len() {
                *jacobian.get_mut(row, col) *= l;
            }
        }
        Some(jacobian)
    }
}

pub(crate) fn combined(basis: &[[(usize, f64); 5]], coefficients: &[f64]) -> Vec<f64> {
    basis
        .iter()
        .map(|pairs| pairs.iter().map(|&(i, w)| w * coefficients[i]).sum())
        .collect()
}

pub(crate) fn weights_of(basis: &[[(usize, f64); 5]], index: usize) -> Vec<f64> {
    basis
        .iter()
        .map(|pairs| {
            pairs
                .iter()
                .filter(|&&(i, _)| i == index)
                .map(|&(_, w)| w)
                .sum()
        })
        .collect()
}

pub(crate) struct OpenBeamModel {
    grid: Arc<FlightTimeGrid>,
    basis: Vec<[(usize, f64); 5]>,
    known: Vec<f64>,
    transmission: Option<Vec<f64>>,
}

impl OpenBeamModel {
    pub(crate) fn new(grid: &Arc<FlightTimeGrid>, beam: &BeamSpline, known: &[f64]) -> Self {
        Self {
            grid: Arc::clone(grid),
            basis: grid
                .flight_times_us()
                .iter()
                .map(|&u| beam.basis(grid.t0_us() - BEAM_ORIGIN_US + u))
                .collect(),
            known: known.to_vec(),
            transmission: None,
        }
    }

    /// The model with the beam crossing `filter` at its areal density.
    pub(crate) fn filtered(
        mut self,
        filter: Option<(&Filter, f64)>,
    ) -> Result<Self, PipelineError> {
        self.transmission = filter
            .map(|(filter, density)| {
                let sigma = filter.on_grid(&self.grid)?;
                Ok::<_, PipelineError>(sigma.iter().map(|s| (-density * s).exp()).collect())
            })
            .transpose()?;
        Ok(self)
    }

    pub(crate) fn beam(&self, coefficients: &[f64]) -> Vec<f64> {
        let beam = combined(&self.basis, coefficients)
            .into_iter()
            .map(f64::exp);
        match &self.transmission {
            Some(transmission) => beam.zip(transmission).map(|(phi, t)| phi * t).collect(),
            None => beam.collect(),
        }
    }

    pub(crate) fn log_slope(&self, index: usize) -> Vec<f64> {
        weights_of(&self.basis, index)
    }

    pub(crate) fn counts(&self, values: &[f64]) -> Result<Vec<f64>, FittingError> {
        self.grid
            .predict(values)
            .map_err(|e| FittingError::EvaluationFailed(e.to_string()))
    }
}

impl FitModel for OpenBeamModel {
    fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
        let mut counts = self.counts(&self.beam(params))?;
        for (c, g) in counts.iter_mut().zip(&self.known) {
            *c += g;
        }
        Ok(counts)
    }

    fn analytical_jacobian(
        &self,
        params: &[f64],
        free_param_indices: &[usize],
        y_current: &[f64],
    ) -> Option<FlatMatrix> {
        let beam = self.beam(params);
        let mut jacobian = FlatMatrix::zeros(y_current.len(), free_param_indices.len());
        for (col, &index) in free_param_indices.iter().enumerate() {
            let values: Vec<f64> = self
                .log_slope(index)
                .iter()
                .zip(&beam)
                .map(|(slope, phi)| slope * phi)
                .collect();
            for (row, value) in self.counts(&values).ok()?.into_iter().enumerate() {
                *jacobian.get_mut(row, col) = value;
            }
        }
        Some(jacobian)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use nereids_physics::ikeda_carpenter::{IkedaCarpenter, SynthesisGrid};

    use super::*;

    pub(crate) const FLIGHT_PATH_M: f64 = 25.0;
    pub(crate) const T0_US: f64 = 3.0;
    pub(crate) const EDGES_US: std::ops::RangeInclusive<u32> = 350..=470;
    pub(crate) const ALPHA: EnergyLaw = EnergyLaw::SqrtE { a0: 0.35, a1: 0.05 };
    pub(crate) const BETA: EnergyLaw = EnergyLaw::Const(0.25);
    pub(crate) const R: EnergyLaw = EnergyLaw::Const(0.15);

    pub(crate) fn grid(channel_fwhm_us: Option<f64>) -> Arc<FlightTimeGrid> {
        let pulse = IkedaCarpenter::new(
            IkedaCarpenterParams {
                alpha: ALPHA,
                beta: BETA,
                r: R,
                burst_sigma_us: None,
                channel_fwhm_us,
                detector_tail: None,
            },
            FLIGHT_PATH_M,
            &SynthesisGrid {
                e_min_ev: 1.0,
                e_max_ev: 200.0,
                n_energies: 32,
                n_tau: 256,
            },
        )
        .expect("valid IC model");
        let edges: Vec<f64> = EDGES_US.map(f64::from).collect();
        Arc::new(
            FlightTimeGrid::new(&edges, T0_US, FLIGHT_PATH_M, &pulse.detector_pulse())
                .expect("grid"),
        )
    }

    #[test]
    fn a_beam_interval_spans_two_bins_or_more() {
        // 0.16 µs bins from 127.84 µs: 512 intervals start 0.41 µs long, 1024 start 0.20.
        let fine: Vec<f64> = (0..=3262).map(|i| 127.84 + 0.16 * f64::from(i)).collect();
        assert!(spans_two_bins(&fine, 0.0, 512) && !spans_two_bins(&fine, 0.0, 1024));
        // Bins uniform in ln u: 32 intervals span two each, 64 one.
        let even: Vec<f64> = (0..=64).map(|i| 3.0 + 100.0 * 1.02_f64.powi(i)).collect();
        assert!(spans_two_bins(&even, 3.0, 32) && !spans_two_bins(&even, 3.0, 64));
        // The last knot, recomputed, rounds below this last edge, past a bin one ulp wide.
        let (low, high) = (347.21427154527134_f64, 460.0701208068366_f64);
        assert!(low * (high / low) < high);
        assert!(spans_two_bins(
            &[low, f64::from_bits(high.to_bits() - 1), high],
            0.0,
            1
        ));
    }

    struct Backwards;

    impl FitModel for Backwards {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![params[0]; 4])
        }

        fn analytical_jacobian(&self, _: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut slopes = FlatMatrix::zeros(4, free.len());
            for row in 0..4 {
                *slopes.get_mut(row, 0) = -1.0;
            }
            Some(slopes)
        }
    }

    #[test]
    fn a_grid_fit_names_the_rule_that_ended_the_fitter() {
        let mut level = ParameterSet::new(vec![FitParameter::unbounded("level", 50.0)]);
        let fit = fit_on_halved_grids(
            &grid(None),
            &mut level,
            &[100.0; 4],
            &[1.0; 4],
            &[],
            |_| Ok(Backwards),
            |_, _, _| Ok(true),
        )
        .expect("fit");
        assert!(!fit.converged);
        let rule = fit.unconverged.expect("rule");
        let (stall, trial) = rule.split_once("; ").expect("two clauses");
        assert_eq!(
            stall,
            "no step of the fitter lowers the objective, still moving level with a further \
             decrease of 1.00e2 predicted, 1.00e2 at most by level with the others held"
        );
        assert!(
            trial.starts_with("the last trial step that could lower the objective raised it by "),
            "{trial}"
        );
    }

    #[test]
    fn the_jacobian_is_the_slope_of_the_counts() {
        for channel_fwhm_us in [None, Some(2.0)] {
            let grid = grid(channel_fwhm_us);
            let (_, u_hi) = grid.range_us();
            for beam in [
                BeamSpline::constant(347.0, u_hi, 1.0e4),
                BeamSpline::constant(347.0, u_hi, 1.0e4).refined().refined(),
            ] {
                let model = OpenBeamModel::new(&grid, &beam, &[]);
                let coefficients: Vec<f64> = (0..beam.coefficients().len())
                    .map(|i| 9.0 + 0.3 * (i as f64).sin())
                    .collect();
                let counts = model.evaluate(&coefficients).expect("counts");
                let indices: Vec<usize> = (0..coefficients.len()).collect();
                let jacobian = model
                    .analytical_jacobian(&coefficients, &indices, &counts)
                    .expect("jacobian");
                for index in indices {
                    let h = 1e-4;
                    let shifted = |d: f64| {
                        let mut c = coefficients.clone();
                        c[index] += d;
                        model.evaluate(&c).expect("counts")
                    };
                    let (up, down) = (shifted(h), shifted(-h));
                    let slopes: Vec<f64> = up
                        .iter()
                        .zip(&down)
                        .map(|(u, d)| (u - d) / (2.0 * h))
                        .collect();
                    let column = slopes.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
                    for (row, &slope) in slopes.iter().enumerate() {
                        let analytic = jacobian.get(row, index);
                        assert!(
                            (analytic - slope).abs() <= 1e-6 * column,
                            "{channel_fwhm_us:?} {} {index} {row}: {analytic} vs {slope}",
                            beam.intervals()
                        );
                    }
                }
            }
        }
    }
}
