//! The beam, in neutrons per µs of flight time, fitted to the open-beam counts
//! it produces through the instrument pulse.

use std::ops::RangeInclusive;
use std::sync::Arc;

use crate::first_hit::{self, FirstHit};
use nereids_fitting::error::FittingError;
use nereids_fitting::likelihood::CountObservation;
use nereids_fitting::lm::{FitModel, FlatMatrix};
use nereids_fitting::parameters::{FitParameter, ParameterSet};
use nereids_fitting::poisson::{PoissonConfig, PoissonResult, Prior, Rejected, Stop, fit_counts};
use nereids_physics::flight_time_grid::{FlightTimeGrid, FlightTimeGridError, MAX_POINTS, Rows};
use nereids_physics::ikeda_carpenter::{
    DETECTOR_TAIL_DECAY_US, DetectorPulse, DetectorTail, EnergyLaw, IkedaCarpenterParams,
};

use crate::beam::{BEAM_ORIGIN_US, BeamSpline};
use crate::counts_fit::{Filter, NEGLIGIBLE_PREDICTION, Value};
use crate::error::PipelineError;
use crate::pulse_calibration::PulsePrior;

/// Largest summed prediction-change metric for accepting a finer grid.
/// Poisson uses `(μ_fine − μ_coarse)² / μ_fine` over non-empty predictions.
/// First-hit uses the per-bin maximum of Fisher distance and absolute observed
/// likelihood change, so both sums must fit this budget without cancellation.
pub const BOUND: f64 = 0.01;

pub(crate) const PULSE_NUMBERS: [&str; 11] = [
    "α₀", "α₁", "β₀", "β₁", "R", "h²", "R_high", "f", "τ_D", "p_α", "p_β",
];

const NO_TAIL: [Value; 2] = [Value::Known(0.0), Value::Known(1.0)];

const RATE: (RangeInclusive<f64>, &str) = (0.0..=f64::INFINITY, "0 or more");

const FRACTION: (RangeInclusive<f64>, &str) = (0.0..=1.0, "within 0–1");

const CONSTANT: Value = Value::Known(0.0);

/// A neutron of flight time `u` over the flight path `flight_path_m` (m)
/// arrives at `t0_us + u` (µs) plus a delay distributed as `pulse`.
/// [`fit_counts`](crate::counts_fit::fit_counts) fits `t0_us`,
/// `flight_path_m` and the pulse's numbers unless they are known;
/// [`fit_open_beam`] uses their starting values.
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
/// `√E` between `R` at its low end and `R_high` at its high end, the proton
/// pulse's triangle of FWHM `h` in µs, given by `h²`, in which the counts are
/// smooth down to `h = 0`, and an optional detector tail.  `α` and `β` must be
/// at least 1e-9 µs⁻¹ across the span, `β` even where the storage fraction is
/// 0.
///
/// # References
/// S. Ikeda and J. M. Carpenter, Nucl. Instrum. Methods A 239 (1985) 536,
/// Eq. 10′: the pulse. `α = α₀·√E` is the high-energy limit of its Eqs. 11–12.
///
/// Its Eqs. 13–14, a constant `β` and `R = exp(−E/E₀)`, were fitted for IPNS
/// moderators below 1 eV. `β = β₀·E^p_β` and a constant `R`, fitted per
/// instrument, are empirical.
///
/// The references give no form for the proton pulse; the triangle is assumed.
#[derive(Debug, Clone)]
pub struct Pulse {
    /// `[α₀, α₁]`, in 1/(µs·eV^p_α) and 1/µs, each 0 or more; when fitted, [`fit_counts`](crate::counts_fit::fit_counts) caps it at its bound on the prompt rate, or at the start if higher.
    pub alpha: [Value; 2],
    /// `[β₀, β₁]`, in 1/(µs·eV^p_β) and 1/µs, each 0 or more; when fitted, [`fit_counts`](crate::counts_fit::fit_counts) caps it at its bound on the storage rate, or at the start if higher.
    pub beta: [Value; 2],
    /// `[p_α, p_β]`, each within 0–1; 1/2 is slowing down in an infinite medium.
    pub exponents: [Value; 2],
    /// `R`, within 0–1: the storage fraction, at the low end of
    /// `energy_span_ev` when [`Self::r_high`] is given.
    pub r: Value,
    /// `h²` in µs², 0 or more.
    pub fwhm_squared_us2: Value,
    /// `R_high`, within 0–1: the storage fraction at the high end of
    /// `energy_span_ev`, linear in `√E` starting at `R`.  `None` holds it at `R`.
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
/// between `R` and `R_high` over `storage_span`, or `R` without it.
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

/// Why an open-beam fit fitted no beam richer than its richest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LadderEnd {
    /// The next beam is not admitted: its coefficients would number over half
    /// the bins, or one of its intervals would span under two bins.
    Admission,
    /// The next beam has more than the `intervals` intervals the caller allows.
    AtMost { intervals: usize },
    /// The fit of the beam of `intervals` intervals did not converge, by `rule`.
    Unconverged { intervals: usize, rule: String },
    /// The grid of the beam of `intervals` intervals needs more points than allowed.
    PointCap { intervals: usize },
}

impl LadderEnd {
    /// Whether an admitted beam could not be fitted.
    #[must_use]
    pub fn is_early(&self) -> bool {
        !matches!(self, Self::Admission | Self::AtMost { .. })
    }
}

impl std::fmt::Display for LadderEnd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Admission => f.write_str("the bins admit no richer beam"),
            Self::AtMost { intervals } => write!(
                f,
                "the caller allows no beam of more than {intervals} intervals"
            ),
            Self::Unconverged { intervals, rule } => write!(
                f,
                "the open-beam fit with {intervals} intervals did not converge: {rule}"
            ),
            Self::PointCap { intervals } => write!(
                f,
                "the open-beam fit with {intervals} intervals needs more grid points than allowed"
            ),
        }
    }
}

/// The fitted open beam.
#[derive(Debug, Clone)]
pub struct OpenBeamFit {
    /// The beam per µs of flight time over the flight-time grid's range, as a
    /// function of the arrival time on the edges' clock without the pulse's
    /// delay; its knots span the first and last edges.
    /// `covariance` shows how well the counts determine it.
    pub beam: BeamSpline,
    /// Half the selected count deviance at the fit.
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
    /// includes.  [`Self::ladder_end`] says why none richer was fitted.
    pub at_limit: bool,
    /// Why the fit fitted no beam richer than its richest.
    pub ladder_end: LadderEnd,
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
/// logarithm of the beam, is a cubic spline in `ln u`, `u` the arrival time
/// on the edges' clock without the pulse's delay, with knots from the first
/// edge to the last, so they do not move with the starting `t0`; outside them the beam is the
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
/// ends the ladder, and [`OpenBeamFit::ladder_end`] says which.  The candidate
/// with the lowest `D / overdispersion + 2k` is
/// returned, `D` twice its deviance and `k` its coefficients.
///
/// Counts too sparse to determine the beam are not supported: the fit may not
/// converge, may leave coefficients undetermined (NaN in `covariance`), or,
/// when its beam varies faster than a grid within the point cap resolves, end
/// the ladder or, for the first candidate, refuse the fit.
///
/// Beam structure at or near the window's first edge is not supported: before
/// the edge, where neutrons reach the bins only through the pulse's delay, the
/// beam is the spline's continuation, which the counts cannot check.  A beam of
/// two intervals or more keeps the one-interval beam's mean curvature there,
/// which `covariance` takes as known.
/// Its error biases the fitted beam near that edge; structure just before the edge can leave the first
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
/// µs⁻¹ at an end of the span, or the first edge, or the grid's earliest
/// arrival at the starting `t0`, is not after 0 µs on the edges' clock;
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
        Acquisition::Poisson(open_live),
        known,
        Rungs::default(),
        None,
    )
    .map(|start| start.fit)
}

pub(crate) struct OpenBeamStart {
    pub(crate) fit: OpenBeamFit,
    pub(crate) log_level: f64,
}

pub(crate) enum Acquisition<'a> {
    Poisson(Option<&'a [f64]>),
    FirstHit(&'a FirstHit),
}

/// The lowest and highest energy in eV of the grid a counts fit starts from for
/// bins `time_edges_us`, at `calibration`'s starting t0, flight path and pulse.
///
/// No region's timing offset is included. The grid's flight times are those whose
/// neutrons can reach the bins through the pulse, the first edge less t0 and more.
///
/// # Errors
/// An invalid instrument or pulse, or bins the grid cannot cover.
pub fn grid_energy_span_ev(
    time_edges_us: &[f64],
    calibration: &Calibration,
) -> Result<(f64, f64), PipelineError> {
    let start: Vec<f64> = calibration
        .instrument()?
        .iter()
        .map(|parameter| parameter.value)
        .collect();
    let grid = FlightTimeGrid::new(
        time_edges_us,
        start[0],
        start[1],
        &calibration.pulse.at(&start[2..])?,
    )?;
    let energies = grid.energies_ev();
    Ok((energies[energies.len() - 1], energies[0]))
}

/// The rungs an open-beam ladder may fit, and the one it keeps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Rungs {
    /// The interval count kept; the ladder's choice for `None`.
    pub(crate) kept: Option<usize>,
    /// The most intervals a rung may have; the bins' limit for `None`.
    pub(crate) at_most: Option<usize>,
}

/// The open-beam fit on the ladder's `rungs`, through `filter` at its areal
/// density, or through none.
pub(crate) fn open_beam_with_intervals(
    time_edges_us: &[f64],
    open_counts: &[f64],
    calibration: &Calibration,
    acquisition: Acquisition<'_>,
    known: Option<&[f64]>,
    rungs: Rungs,
    filter: Option<(&Filter, f64)>,
) -> Result<OpenBeamStart, PipelineError> {
    let (open_live, first_hit) = match acquisition {
        Acquisition::Poisson(live) => (live, None),
        Acquisition::FirstHit(first_hit) => (None, Some(first_hit)),
    };
    let start: Vec<f64> = calibration
        .instrument()?
        .iter()
        .map(|parameter| parameter.value)
        .collect();
    let t0_us = start[0];
    let grid = Arc::new(FlightTimeGrid::new(
        time_edges_us,
        t0_us,
        start[1],
        &calibration.pulse.at(&start[2..])?,
    )?);
    // The spline is in the logarithm of the time from the origin.
    let earliest_us = time_edges_us[0].min(t0_us + grid.range_us().0);
    if earliest_us <= BEAM_ORIGIN_US {
        return Err(PipelineError::InvalidParameter(format!(
            "the open-beam fit needs the first time edge, and the grid's earliest arrival at the \
             starting t0, after {BEAM_ORIGIN_US} µs on the edges' clock; got {earliest_us} µs"
        )));
    }
    validate_counts("open-beam", open_counts, time_edges_us.len() - 1)?;
    let live = validate_live("open-beam", open_live, time_edges_us.len() - 1)?;
    let known = validate_known(known, time_edges_us.len() - 1)?;
    let observations = first_hit::observations(first_hit, time_edges_us, open_counts)?;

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
    let level_model = Recorded {
        model: BeamLevel {
            unit: &per_unit_beam,
            known: &known,
        },
        live: &live,
    };
    let mut level = ParameterSet::new(vec![FitParameter {
        lower: negligible,
        ..FitParameter::unbounded("beam level", per_us.ln())
    }]);
    let level_fit = fit_counts(
        &level_model,
        &observations,
        &[],
        &mut level,
        &PoissonConfig {
            compute_covariance: false,
            ..PoissonConfig::default()
        },
    )?;
    let log_level = level_fit.params[0];
    // The constant fit supplies a start only. A usable iterate can seed the
    // richer spline even if the constant fit did not converge.
    if !log_level.is_finite()
        || !level_fit.deviance.is_finite()
        || level_model
            .evaluate(&[log_level])?
            .iter()
            .any(|mu| !mu.is_finite() || *mu < 0.0)
    {
        return Err(FittingError::EvaluationFailed(
            "the constant open-beam level fit did not produce a usable starting point".into(),
        )
        .into());
    }
    let ladder_start = constant
        .with_coefficients(&vec![log_level; constant.coefficients().len()])
        .above(negligible);
    let fit_beam =
        |start: &BeamSpline| fit_beam(&grid, start, &observations, &live, &known, filter);
    let first = fit_beam(&ladder_start)?;
    first_rung(&first.fit)?;
    let mut ladder = vec![first];
    let unconverged = |candidate: &Candidate| LadderEnd::Unconverged {
        intervals: candidate.beam.intervals(),
        rule: candidate.fit.unconverged.clone().unwrap_or_default(),
    };
    let ladder_end = loop {
        let last = &ladder[ladder.len() - 1];
        if !last.fit.converged {
            break unconverged(last);
        }
        let intervals = 2 * last.beam.intervals();
        if !admits(intervals) {
            break LadderEnd::Admission;
        }
        if let Some(most) = rungs.at_most.filter(|&most| intervals > most) {
            break LadderEnd::AtMost { intervals: most };
        }
        // A richer beam bends before the first knot as the one-interval beam does.
        match fit_beam(&last.beam.with_held_curvature().refined()) {
            Ok(candidate) => match richer_end(&candidate.fit, intervals) {
                None => ladder.push(candidate),
                Some(end) => break end,
            },
            Err(PipelineError::FlightTimeGrid(FlightTimeGridError::TooManyPoints { .. })) => {
                break LadderEnd::PointCap { intervals };
            }
            Err(error) => return Err(error),
        }
    };

    let richest = &ladder[ladder.len() - 1].fit;
    let overdispersion = if first_hit.is_some() {
        None
    } else {
        overdispersion(
            open_counts,
            richest,
            &counted(richest, 0..open_counts.len()),
            0.0,
        )
    };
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
    let chosen = match rungs.kept {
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
    Ok(OpenBeamStart {
        log_level,
        fit: OpenBeamFit {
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
            ladder_end,
            step_us: fit.step_us,
            points: fit.points,
            halvings: fit.halvings,
        },
    })
}

/// Whether each of `intervals` equal steps of `ln u` across the bins spans two
/// bins or more, `u` the time after `origin_us`.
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

/// The point-cap error when the one-interval beam's grid reached the cap unsettled.
fn first_rung(fit: &GridFit) -> Result<(), PipelineError> {
    if fit.capped {
        return Err(FlightTimeGridError::TooManyPoints {
            step_us: fit.step_us / 2.0,
        }
        .into());
    }
    Ok(())
}

/// How the fit of a richer beam of `intervals` intervals ends the ladder; `None` if it converged.
fn richer_end(fit: &GridFit, intervals: usize) -> Option<LadderEnd> {
    if fit.converged {
        None
    } else if fit.capped {
        Some(LadderEnd::PointCap { intervals })
    } else {
        Some(LadderEnd::Unconverged {
            intervals,
            rule: fit.unconverged.clone().unwrap_or_default(),
        })
    }
}

/// A constant incident beam of `exp(theta)` neutrons/us. Pulse folding and a
/// filter are linear in that level: mu_k = unit_k*exp(theta) + known_k.
/// `Recorded` applies any known live efficiency after these physical arrivals.
struct BeamLevel<'a> {
    unit: &'a [f64],
    known: &'a [f64],
}

impl FitModel for BeamLevel<'_> {
    fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
        let level = params[0].exp();
        Ok(self
            .unit
            .iter()
            .zip(self.known)
            .map(|(u, b)| u * level + b)
            .collect())
    }

    fn analytical_jacobian(&self, params: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
        let mut jacobian = FlatMatrix::zeros(self.unit.len(), free.len());
        for (row, &unit) in self.unit.iter().enumerate() {
            for col in 0..free.len() {
                *jacobian.get_mut(row, col) = unit * params[0].exp();
            }
        }
        Some(jacobian)
    }
}

fn fit_beam(
    first_grid: &Arc<FlightTimeGrid>,
    start: &BeamSpline,
    observations: &[CountObservation],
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
    let dispersion = vec![1.0; observations.len()];
    let fit = fit_on_halved_grids(
        first_grid,
        GridStart {
            parameters: &mut parameters,
            fallback: &[],
        },
        observations,
        &dispersion,
        &[],
        BOUND,
        AtCap::Unconverged,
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
    /// Whether the fit ended because a further halving would pass [`MAX_POINTS`].
    pub(crate) capped: bool,
    /// The grid-change spread of the last halving.
    pub(crate) spread: f64,
}

/// What a fit does when a further halving would pass [`MAX_POINTS`] before its spread meets
/// its bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AtCap {
    /// The fit ends unconverged on its last grid.
    Unconverged,
    /// The fit keeps its last grid, converged there, for a caller that sums the fits' spreads.
    Kept,
}

/// Beam coefficients can be unusable in the joint model after an open-only fit.
/// The fallback changes only these free coefficients, with the same knots and law.
pub(crate) struct GridStart<'a> {
    pub(crate) parameters: &'a mut ParameterSet,
    pub(crate) fallback: &'a [(usize, f64)],
}

impl GridStart<'_> {
    fn fit<M: FitModel>(
        &mut self,
        model: &M,
        observations: &[CountObservation],
        priors: &[Prior],
        config: &PoissonConfig,
    ) -> Result<PoissonResult, FittingError> {
        let original = self.parameters.clone();
        let result = (|| {
            let first = fit_counts(model, observations, priors, self.parameters, config)?;
            if first.iterations != 0
                || !matches!(first.stop, Stop::Start | Stop::Slope | Stop::Decomposition)
            {
                return Ok(first);
            }
            let mut changed = false;
            for &(index, level) in self.fallback {
                let parameter = &mut self.parameters.params[index];
                if !parameter.fixed {
                    let level = level.clamp(parameter.lower, parameter.upper);
                    changed |= parameter.value != level;
                    parameter.value = level;
                }
            }
            if changed {
                // This retry uses the complete joint objective and its usual checks.
                // An unusable endpoint remains a failure; no further retry is made.
                fit_counts(model, observations, priors, self.parameters, config)
            } else {
                Ok(first)
            }
        })();
        if result.is_err() {
            *self.parameters = original;
        }
        result
    }
}

/// Fits on a grid halved until `done` accepts its grid-change spread.
///
/// A halving past [`MAX_POINTS`] ends the fit on its last grid: unconverged, naming up to
/// the last three spreads and `bound`, the spread a converging fit must reach, or kept
/// there under [`AtCap::Kept`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_on_halved_grids<M: FitModel>(
    first_grid: &Arc<FlightTimeGrid>,
    start: GridStart<'_>,
    observations: &[CountObservation],
    dispersion: &[f64],
    priors: &[Prior],
    bound: f64,
    at_cap: AtCap,
    model_on: impl Fn(&Arc<FlightTimeGrid>) -> Result<M, PipelineError>,
    done: impl Fn(f64, &FlightTimeGrid, &[f64]) -> Result<bool, PipelineError>,
) -> Result<GridFit, PipelineError> {
    fit_on_halved_grids_with(
        &PoissonConfig::default(),
        first_grid,
        start,
        observations,
        dispersion,
        priors,
        bound,
        at_cap,
        model_on,
        done,
    )
}

/// As [`fit_on_halved_grids`], with each grid's fit under `config`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_on_halved_grids_with<M: FitModel>(
    config: &PoissonConfig,
    first_grid: &Arc<FlightTimeGrid>,
    mut start: GridStart<'_>,
    observations: &[CountObservation],
    dispersion: &[f64],
    priors: &[Prior],
    bound: f64,
    at_cap: AtCap,
    model_on: impl Fn(&Arc<FlightTimeGrid>) -> Result<M, PipelineError>,
    done: impl Fn(f64, &FlightTimeGrid, &[f64]) -> Result<bool, PipelineError>,
) -> Result<GridFit, PipelineError> {
    if observations.len() != dispersion.len() {
        return Err(PipelineError::ShapeMismatch(
            "one dispersion per count observation is required".into(),
        ));
    }
    let weighted = observations
        .iter()
        .zip(dispersion)
        .map(|(&o, &d)| o.with_weight(1.0 / d))
        .collect::<Result<Vec<_>, _>>()?;
    let mut grid = Arc::clone(first_grid);
    let mut coarse = model_on(&grid)?;
    let mut halvings = 0;
    let mut spreads: Vec<f64> = Vec::new();
    let mut last: Option<GridFit> = None;
    loop {
        let finer = match grid.halved_shared() {
            Ok(finer) => finer,
            Err(FlightTimeGridError::TooManyPoints { .. }) if last.is_some() => {
                let last = last.expect("a fit on the last grid");
                if at_cap == AtCap::Kept {
                    return Ok(GridFit {
                        capped: true,
                        ..last
                    });
                }
                return Ok(GridFit {
                    converged: false,
                    unconverged: Some(capped(&spreads, bound, last.step_us)),
                    capped: true,
                    ..last
                });
            }
            Err(error) => return Err(error.into()),
        };
        let fine = model_on(&finer)?;
        let result = start.fit(&fine, &weighted, priors, config)?;
        let parameters = &start.parameters;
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
                    let raw = |count: f64| {
                        if count < 0.0 || !count.is_finite() {
                            format!("{count:.6e} (invalid expected arrivals)")
                        } else {
                            format!("{:.6e}", observations[k].recorded_mean(count))
                        }
                    };
                    rule += &format!(
                        "; it changed {changed} predicted counts by more than 1e-6 of themselves, \
                         most the {run} count of region {} from {:.3} to {:.3} µs, from {} to \
                         {}",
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
        let predicted = fine.evaluate(&result.params)?;
        let spread =
            grid_change_spread(observations, &predicted, &coarse.evaluate(&result.params)?);
        let coarse_grid = std::mem::replace(&mut grid, finer);
        coarse = fine;
        halvings += 1;
        spreads.push(spread);
        let settled = unconverged.is_none() && done(spread, &coarse_grid, &result.params)?;
        let converged = unconverged.is_none();
        let fit = GridFit {
            result,
            converged,
            unconverged,
            predicted,
            coarse: coarse_grid,
            fine: Arc::clone(&grid),
            step_us: grid.step_us(),
            points: grid.flight_times_us().len(),
            halvings,
            capped: false,
            spread,
        };
        if !converged || settled {
            return Ok(fit);
        }
        last = Some(fit);
    }
}

/// Why a fit ends on the last grid below [`MAX_POINTS`]: its last spreads against `bound`.
fn capped(spreads: &[f64], bound: f64, step_us: f64) -> String {
    let last: Vec<String> = spreads[spreads.len().saturating_sub(3)..]
        .iter()
        .map(|spread| format!("{spread:.2e}"))
        .collect();
    format!(
        "the flight-time grid did not settle within {MAX_POINTS} points: its last halvings, to \
         {step_us:.3e} µs, gave grid-change spreads of {} against a bound of {bound:.2e}",
        last.join(", ")
    )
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

/// The Jacobian columns of the beam's `coefficients`, from one pass over the
/// grid's points.
///
/// For each of `values`, one set of bins per coefficient `c`: the counts
/// `rows` predict for `values · ∂ ln φ/∂c`.
pub(crate) fn beam_columns(
    rows: &Rows,
    basis: &[[(usize, f64); 5]],
    coefficients: usize,
    values: &[&[f64]],
) -> Vec<Vec<Vec<f64>>> {
    let mut columns = vec![vec![vec![0.0; rows.bins()]; coefficients]; values.len()];
    for (point, pairs) in basis.iter().enumerate() {
        for (at, &(index, _)) in pairs.iter().enumerate() {
            if pairs[..at].iter().any(|&(earlier, _)| earlier == index) {
                continue;
            }
            let slope: f64 = pairs
                .iter()
                .filter(|&&(i, _)| i == index)
                .map(|&(_, w)| w)
                .sum();
            for (run, values) in values.iter().enumerate() {
                rows.add_point(point, slope * values[point], &mut columns[run][index]);
            }
        }
    }
    columns
}

#[cfg(test)]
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
    offset: Vec<f64>,
    known: Vec<f64>,
    transmission: Option<Vec<f64>>,
}

impl OpenBeamModel {
    pub(crate) fn new(grid: &Arc<FlightTimeGrid>, beam: &BeamSpline, known: &[f64]) -> Self {
        let shift = grid.t0_us() - BEAM_ORIGIN_US;
        let at = |read: &dyn Fn(f64) -> f64| -> Vec<f64> {
            (grid.flight_times_us().iter())
                .map(|&u| read(shift + u))
                .collect()
        };
        Self {
            grid: Arc::clone(grid),
            basis: grid
                .flight_times_us()
                .iter()
                .map(|&u| beam.basis(shift + u))
                .collect(),
            offset: at(&|u| beam.log_offset(u)),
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
            .zip(&self.offset)
            .map(|(carried, offset)| (carried + offset).exp());
        match &self.transmission {
            Some(transmission) => beam.zip(transmission).map(|(phi, t)| phi * t).collect(),
            None => beam.collect(),
        }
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
        let [columns] = <[_; 1]>::try_from(beam_columns(
            self.grid.rows(),
            &self.basis,
            params.len(),
            &[&beam],
        ))
        .ok()?;
        let mut jacobian = FlatMatrix::zeros(y_current.len(), free_param_indices.len());
        for (col, &index) in free_param_indices.iter().enumerate() {
            for (row, &value) in columns[index].iter().enumerate() {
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

    #[test]
    fn a_constant_level_matches_its_analytic_minimum() {
        {
            let unit = [1.0, 2.0, 3.0, 4.0];
            let known = [0.0, 10.0, 40.0, 20.0];
            let live = [1.0, 0.5, 0.25, 1.0];
            let observed = [100.0, 105.0, 85.0, 420.0];
            let model = Recorded {
                model: BeamLevel {
                    unit: &unit,
                    known: &known,
                },
                live: &live,
            };
            let observations: Vec<_> = observed
                .into_iter()
                .map(|c| CountObservation::poisson(c).unwrap())
                .collect();
            let mut level =
                ParameterSet::new(vec![FitParameter::unbounded("log level", 50.0_f64.ln())]);
            let fit = fit_counts(
                &model,
                &observations,
                &[],
                &mut level,
                &PoissonConfig::default(),
            )
            .unwrap();
            // These independent integer counts are exactly (100*unit + known)*live.
            // Their saturated optimum has zero deviance at a level of 100.
            assert!(fit.converged && fit.deviance <= 1e-6, "{fit:?}");
            assert!((fit.params[0].exp() / 100.0 - 1.0).abs() < 0.001);
        }
        {
            let unit = [1.0; 3];
            let known = [0.0; 3];
            let model = BeamLevel {
                unit: &unit,
                known: &known,
            };
            let observations: Vec<_> = [(1000, 200.0), (800, 160.0), (640, 128.0)]
                .into_iter()
                .map(|(risk, count)| CountObservation::first_hit(count, 1000, risk).unwrap())
                .collect();
            let mut level = ParameterSet::new(vec![FitParameter::unbounded(
                "log level",
                (488.0_f64 / 3.0).ln(),
            )]);
            let fit = fit_counts(
                &model,
                &observations,
                &[],
                &mut level,
                &PoissonConfig::default(),
            )
            .unwrap();
            // Sum C=488, sum R=2440. Thus p=0.2 and mu=-1000*ln(0.8).
            let lambda = fit.params[0].exp() / 1000.0;
            let p = -(-lambda).exp_m1();
            let gap = 488.0 * (0.2 / p).ln() + 1952.0 * (0.8_f64.ln() + lambda);
            assert!(fit.converged && gap <= 1e-6, "{fit:?}");
            assert!((p - 0.2).abs() < 0.001);
        }
    }

    #[test]
    fn a_constant_level_matches_the_folded_spline_and_its_tied_slope() {
        let grid = grid(Some(0.4));
        let edges = grid.time_edges_us();
        let constant = BeamSpline::constant(edges[0] - T0_US, edges[edges.len() - 1] - T0_US, 1.0);
        let bins = edges.len() - 1;
        let known: Vec<_> = (0..bins).map(|i| 5.0 + i as f64).collect();
        let live: Vec<_> = (0..bins)
            .map(|i| 0.3 + 0.6 * i as f64 / bins as f64)
            .collect();
        // A specified nonconstant attenuation tests the linear filter placement.
        let transmission: Vec<_> = grid
            .flight_times_us()
            .iter()
            .map(|u| (-(u / 400.0).powi(2)).exp())
            .collect();
        let mut unit_model = OpenBeamModel::new(&grid, &constant, &[]);
        unit_model.transmission = Some(transmission.clone());
        let unit = unit_model
            .counts(&unit_model.beam(constant.coefficients()))
            .unwrap();
        let scalar = Recorded {
            model: BeamLevel {
                unit: &unit,
                known: &known,
            },
            live: &live,
        };
        let mut full = OpenBeamModel::new(&grid, &constant, &known);
        full.transmission = Some(transmission);
        let full = Recorded {
            model: full,
            live: &live,
        };
        for level in [0.1_f64, 1e6] {
            let theta = level.ln();
            let actual = scalar.evaluate(&[theta]).unwrap();
            let expected = full.evaluate(&[theta; 4]).unwrap();
            let slope = scalar.analytical_jacobian(&[theta], &[0], &actual).unwrap();
            let columns = full
                .analytical_jacobian(&[theta; 4], &[0, 1, 2, 3], &expected)
                .unwrap();
            for row in 0..bins {
                let tied: f64 = (0..4).map(|col| columns.get(row, col)).sum();
                assert!((actual[row] / expected[row] - 1.0).abs() < 1e-12);
                assert!((slope.get(row, 0) / tied - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn an_exhausted_first_hit_open_beam_can_start_its_spline_fit() {
        let edges: Vec<f64> = (0..=300).map(|i| 800.0 + 0.5 * f64::from(i)).collect();
        let triggers = 500_000_000_u64;
        let mut remaining = triggers;
        // Integer conditional counts near a constant 0.1 arrival/trigger/bin.
        // Five final survivors are observed in bin 199; later bins have no risk.
        let counts: Vec<f64> = (0..300)
            .map(|bin| {
                let count = if bin == 199 {
                    remaining
                } else {
                    (remaining as f64 * -(-0.1_f64).exp_m1()).round() as u64
                };
                remaining -= count;
                count as f64
            })
            .collect();
        let acquisition = FirstHit {
            shutters: vec![crate::first_hit::Shutter {
                start_us: 800.0,
                end_us: 950.0,
                triggers,
            }],
            preceding_counts: None,
        };
        let calibration = Calibration {
            t0_us: Value::Known(0.0),
            flight_path_m: Value::Known(25.0),
            pulse: Pulse {
                alpha: [Value::Known(0.0), Value::Known(2.0)],
                beta: [Value::Known(0.0), Value::Known(0.5)],
                exponents: [Value::Known(0.5); 2],
                r: Value::Known(0.2),
                fwhm_squared_us2: Value::Known(0.0),
                r_high: None,
                detector_tail: None,
                energy_span_ev: (0.3, 1000.0),
                n_tau: 600,
                line_span_ev: None,
                prior: None,
            },
        };
        let fit = open_beam_with_intervals(
            &edges,
            &counts,
            &calibration,
            Acquisition::FirstHit(&acquisition),
            None,
            Rungs::default(),
            None,
        )
        .unwrap()
        .fit;
        assert!(fit.converged, "{fit:?}");
        assert!(fit.beam.coefficients().iter().all(|c| c.is_finite()));
        // Early bins have many surviving triggers and determine the level.
        assert!(
            (fit.beam.per_us(825.0) / 1e8 - 1.0).abs() < 0.001,
            "{fit:?}"
        );
    }

    #[test]
    fn the_grid_span_takes_t0_off_the_edges_and_reaches_earlier_through_the_pulse() {
        let edges: Vec<f64> = (300..=400).map(f64::from).collect();
        let at = |t0_us: f64| {
            let calibration = Calibration {
                t0_us: Value::Known(t0_us),
                flight_path_m: Value::Known(25.0),
                pulse: Pulse {
                    alpha: [Value::Known(0.0), Value::Known(2.0)],
                    beta: [Value::Known(0.0), Value::Known(0.5)],
                    exponents: [Value::Known(0.5); 2],
                    r: Value::Known(0.2),
                    fwhm_squared_us2: Value::Known(0.0),
                    r_high: None,
                    detector_tail: None,
                    energy_span_ev: (0.3, 1000.0),
                    n_tau: 600,
                    line_span_ev: None,
                    prior: None,
                },
            };
            grid_energy_span_ev(&edges, &calibration).expect("span")
        };
        let energy =
            |flight_us: f64| (nereids_physics::resolution::TOF_FACTOR * 25.0 / flight_us).powi(2);
        for t0_us in [0.0, 20.0] {
            let (low, high) = at(t0_us);
            assert!(low <= energy(400.0 - t0_us), "{t0_us}: {low}");
            assert!(high > energy(300.0 - t0_us), "{t0_us}: {high}");
        }
        // A 20 µs offset moves the first edge's energy up 15 %, past a 10 % margin.
        assert!(
            at(20.0).1 > 1.14 * at(0.0).1,
            "{:?} {:?}",
            at(20.0),
            at(0.0)
        );
    }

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

    /// Counts of one free level plus an offset that a grid's step sets.
    struct Offset(f64);

    impl FitModel for Offset {
        fn evaluate(&self, params: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![params[0] + self.0; 4])
        }

        fn analytical_jacobian(&self, _: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut slopes = FlatMatrix::zeros(4, free.len());
            for row in 0..4 {
                *slopes.get_mut(row, 0) = 1.0;
            }
            Some(slopes)
        }
    }

    fn fit_with_offset_power(size: f64, power: f64) -> GridFit {
        fit_with_offset_power_to(size, power, BOUND)
    }

    fn fit_with_offset_power_to(size: f64, power: f64, bound: f64) -> GridFit {
        let first = grid(None);
        let step = first.step_us();
        let mut level = ParameterSet::new(vec![FitParameter::unbounded("level", 90.0)]);
        fit_on_halved_grids(
            &first,
            GridStart {
                parameters: &mut level,
                fallback: &[],
            },
            &[CountObservation::poisson(100.0).unwrap(); 4],
            &[1.0; 4],
            &[],
            bound,
            AtCap::Unconverged,
            |grid| Ok(Offset(size * (grid.step_us() / step).powf(power))),
            |spread, _, _| Ok(spread <= bound),
        )
        .expect("fit")
    }

    #[test]
    fn a_grid_change_that_does_not_reach_the_bound_within_the_point_cap_ends_unsettled() {
        {
            // Spreads shrink by 2^(-2 power) a halving: 0.87 here.
            let slow = fit_with_offset_power(40.0, 0.1);
            assert!(!slow.converged && slow.capped);
            assert!(
                slow.points <= MAX_POINTS && 2 * slow.points > MAX_POINTS,
                "{}",
                slow.points
            );
            let rule = slow.unconverged.expect("rule");
            assert!(
                rule.starts_with("the flight-time grid did not settle within"),
                "{rule}"
            );
            let fast = fit_with_offset_power(40.0, 2.0);
            assert!(fast.converged, "{:?}", fast.unconverged);
        }
        {
            let slow = fit_with_offset_power(40.0, 0.1);
            match first_rung(&slow) {
                Err(PipelineError::FlightTimeGrid(FlightTimeGridError::TooManyPoints {
                    ..
                })) => {}
                other => panic!("{other:?}"),
            }
            assert!(first_rung(&fit_with_offset_power(40.0, 2.0)).is_ok());
        }
        {
            let slow = fit_with_offset_power(40.0, 0.1);
            assert_eq!(
                richer_end(&slow, 2),
                Some(LadderEnd::PointCap { intervals: 2 })
            );
            assert_eq!(richer_end(&fit_with_offset_power(40.0, 2.0), 2), None);
        }
    }

    #[test]
    fn a_grid_change_settles_when_it_reaches_the_bound_or_its_cap_keeps_the_grid() {
        {
            // Spreads 0.0253, 0.0179, 0.0127, then 0.0090 within the bound.
            let slow = fit_with_offset_power(5.0, 0.25);
            assert!(slow.converged, "{:?}", slow.unconverged);
            assert_eq!(slow.halvings, 4);
        }
        {
            // Offsets 3.1, 2.1, 1.1, 0.1, 0: spreads 0.04 three times, then 0.0004.
            let first = grid(None);
            let step = first.step_us();
            let mut level = ParameterSet::new(vec![FitParameter::unbounded("level", 90.0)]);
            let fit = fit_on_halved_grids(
                &first,
                GridStart {
                    parameters: &mut level,
                    fallback: &[],
                },
                &[CountObservation::poisson(100.0).unwrap(); 4],
                &[1.0; 4],
                &[],
                BOUND,
                AtCap::Unconverged,
                |grid| {
                    let halvings = (step / grid.step_us()).log2().round() as usize;
                    Ok(Offset([3.1, 2.1, 1.1, 0.1, 0.0][halvings.min(4)]))
                },
                |spread, _, _| Ok(spread <= BOUND),
            )
            .expect("fit");
            assert!(fit.converged, "{:?}", fit.unconverged);
            assert_eq!(fit.halvings, 4);
        }
        {
            let first = grid(None);
            let step = first.step_us();
            let mut level = ParameterSet::new(vec![FitParameter::unbounded("level", 90.0)]);
            let bound = 1e-4 * BOUND;
            let kept = fit_on_halved_grids(
                &first,
                GridStart {
                    parameters: &mut level,
                    fallback: &[],
                },
                &[CountObservation::poisson(100.0).unwrap(); 4],
                &[1.0; 4],
                &[],
                bound,
                AtCap::Kept,
                |grid| Ok(Offset(5.0 * (grid.step_us() / step).powf(0.25))),
                |spread, _, _| Ok(spread <= bound),
            )
            .expect("fit");
            assert!(kept.converged && kept.capped, "{:?}", kept.unconverged);
            assert!(kept.spread > bound);
            let refused = fit_with_offset_power_to(5.0, 0.25, bound);
            assert_eq!(
                (kept.halvings, kept.spread),
                (refused.halvings, refused.spread)
            );
        }
        {
            // A map region's bound is its share of the counts times BOUND.
            let slow = fit_with_offset_power_to(5.0, 0.25, 1e-4 * BOUND);
            assert!(!slow.converged);
            let rule = slow.unconverged.expect("rule");
            assert!(rule.ends_with("against a bound of 1.00e-6"), "{rule}");
        }
    }

    #[test]
    fn a_grid_fit_names_the_rule_that_ended_the_fitter() {
        let mut level = ParameterSet::new(vec![FitParameter::unbounded("level", 50.0)]);
        let fit = fit_on_halved_grids(
            &grid(None),
            GridStart {
                parameters: &mut level,
                fallback: &[(0, 100.0)],
            },
            &[CountObservation::poisson(100.0).unwrap(); 4],
            &[1.0; 4],
            &[],
            BOUND,
            AtCap::Unconverged,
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
        {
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
        {
            let grid = grid(Some(0.35));
            let (u_lo, u_hi) = grid.range_us();
            let wide = BeamSpline::constant(u_lo.max(1.0), u_hi, 3.0e4)
                .refined()
                .refined()
                .refined();
            let coefficients: Vec<f64> = wide
                .coefficients()
                .iter()
                .enumerate()
                .map(|(i, c)| c + 0.3 * (1.7 * i as f64).sin())
                .collect();
            let beam = wide.with_coefficients(&coefficients);
            let model = OpenBeamModel::new(&grid, &beam, &[]);
            let free: Vec<usize> = (0..coefficients.len()).collect();
            let bins = grid.time_edges_us().len() - 1;
            let jacobian = model
                .analytical_jacobian(&coefficients, &free, &vec![0.0; bins])
                .expect("a Jacobian");
            let phi = model.beam(&coefficients);
            let twice = model
                .analytical_jacobian(&coefficients, &[2, 2], &vec![0.0; bins])
                .expect("a Jacobian");
            for row in 0..bins {
                assert_eq!(twice.get(row, 0).to_bits(), jacobian.get(row, 2).to_bits());
                assert_eq!(twice.get(row, 1).to_bits(), jacobian.get(row, 2).to_bits());
            }
            let halved: Vec<f64> = phi.iter().map(|phi| 0.5 * phi).collect();
            let both = beam_columns(
                grid.rows(),
                &model.basis,
                coefficients.len(),
                &[&phi, &halved],
            );
            for &index in &free {
                let slope = weights_of(&model.basis, index);
                for (run, values) in [&phi, &halved].into_iter().enumerate() {
                    let values: Vec<f64> = slope.iter().zip(values).map(|(s, v)| s * v).collect();
                    assert_eq!(both[run][index], grid.predict(&values).expect("predicted"));
                }
            }
            for &index in &free {
                let values: Vec<f64> = weights_of(&model.basis, index)
                    .iter()
                    .zip(&phi)
                    .map(|(slope, phi)| slope * phi)
                    .collect();
                let column = grid.predict(&values).expect("predicted");
                for (row, value) in column.iter().enumerate() {
                    assert_eq!(jacobian.get(row, index).to_bits(), value.to_bits());
                }
            }
        }
    }

    struct ArrivalLevel;
    impl FitModel for ArrivalLevel {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            Ok(vec![p[0], p[1]])
        }
        fn analytical_jacobian(&self, _: &[f64], free: &[usize], _: &[f64]) -> Option<FlatMatrix> {
            let mut j = FlatMatrix::zeros(2, free.len());
            for (col, &index) in free.iter().enumerate() {
                if index < 2 {
                    *j.get_mut(index, col) = 1.0;
                }
            }
            Some(j)
        }
    }
    fn arrival_start(level: f64) -> ParameterSet {
        ParameterSet::new(vec![
            FitParameter {
                lower: 0.0,
                ..FitParameter::unbounded("beam", level)
            },
            FitParameter {
                lower: 0.0,
                ..FitParameter::unbounded("other", 2.0)
            },
            FitParameter::fixed("fixed", 7.0),
        ])
    }
    fn arrival_observations() -> [CountObservation; 2] {
        [
            CountObservation::first_hit(50.0, 100, 100).unwrap(),
            CountObservation::poisson(4.0).unwrap(),
        ]
    }

    #[test]
    fn unusable_joint_seed_retries_the_same_likelihood_from_the_beam_level() {
        let observed = arrival_observations();
        let config = PoissonConfig::default();
        let mut direct_parameters = arrival_start(100.0);
        let direct = fit_counts(
            &ArrivalLevel,
            &observed,
            &[],
            &mut direct_parameters,
            &config,
        )
        .unwrap();
        let mut parameters = arrival_start(1e6);
        let fit = GridStart {
            parameters: &mut parameters,
            fallback: &[(0, 100.0), (2, 999.0)],
        }
        .fit(&ArrivalLevel, &observed, &[], &config)
        .unwrap();
        assert!(fit.converged, "{fit:?}");
        // Independent binomial optimum: p=C/R=1/2, mu=-N log(1-p).
        let expected = 100.0 * std::f64::consts::LN_2;
        assert!((fit.params[0] / expected - 1.0).abs() < 1e-5);
        assert!((fit.params[1] - 4.0).abs() < 1e-5);
        assert_eq!(fit.params[2], 7.0);
        assert_eq!(format!("{fit:?}"), format!("{direct:?}"));
        assert_eq!(parameters.all_values(), fit.params);
    }

    #[test]
    fn usable_starts_do_not_retry_and_failed_endpoints_restore_parameters() {
        {
            for max_iter in [0, 1, 200] {
                let config = PoissonConfig {
                    max_iter,
                    ..PoissonConfig::default()
                };
                let mut expected_parameters = arrival_start(100.0);
                let expected = fit_counts(
                    &ArrivalLevel,
                    &arrival_observations(),
                    &[],
                    &mut expected_parameters,
                    &config,
                )
                .unwrap();
                let mut parameters = arrival_start(100.0);
                let actual = GridStart {
                    parameters: &mut parameters,
                    fallback: &[(0, 1e6)],
                }
                .fit(&ArrivalLevel, &arrival_observations(), &[], &config)
                .unwrap();
                assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
                assert_eq!(parameters.all_values(), expected_parameters.all_values());
                if max_iter == 1 {
                    assert_eq!(actual.iterations, 1);
                    assert_eq!(actual.stop, Stop::StepLimit);
                }
            }
        }
        {
            for endpoint in [1e6, 2e6] {
                let mut parameters = arrival_start(1e6);
                let actual = GridStart {
                    parameters: &mut parameters,
                    fallback: &[(0, endpoint)],
                }
                .fit(
                    &ArrivalLevel,
                    &arrival_observations(),
                    &[],
                    &PoissonConfig::default(),
                )
                .unwrap();
                assert!(!actual.converged);
                assert_eq!(actual.stop, Stop::Slope);
                assert_eq!(actual.iterations, 0);
                assert!(actual.covariance.is_none());
                assert_eq!(actual.params[0], endpoint);
                assert_eq!(actual.params, parameters.all_values());
            }
        }
        {
            for start in [100.0, 1e6] {
                let mut parameters = arrival_start(start);
                let before = parameters.all_values();
                let error = GridStart {
                    parameters: &mut parameters,
                    fallback: &[(0, 100.0)],
                }
                .fit(
                    &EndpointError,
                    &arrival_observations(),
                    &[],
                    &PoissonConfig::default(),
                )
                .unwrap_err();
                assert!(error.to_string().contains("endpoint error"));
                assert_eq!(parameters.all_values(), before);
            }
        }
    }

    struct EndpointError;
    impl FitModel for EndpointError {
        fn evaluate(&self, p: &[f64]) -> Result<Vec<f64>, FittingError> {
            if p[0] < 1e6 {
                return Err(FittingError::EvaluationFailed("endpoint error".into()));
            }
            ArrivalLevel.evaluate(p)
        }
        fn analytical_jacobian(&self, p: &[f64], free: &[usize], y: &[f64]) -> Option<FlatMatrix> {
            ArrivalLevel.analytical_jacobian(p, free, y)
        }
    }

    #[test]
    fn beams_fitted_on_one_grid_share_its_halved_grids() {
        let grid = grid(None);
        let (u_lo, u_hi) = grid.range_us();
        let start = BeamSpline::constant(u_lo.max(1.0), u_hi, 2.0e3);
        let bins = grid.time_edges_us().len() - 1;
        let unit = OpenBeamModel::new(&grid, &start, &[]);
        let counts: Vec<f64> = (unit.evaluate(start.coefficients()).expect("counts"))
            .iter()
            .map(|c| c.round())
            .collect();
        let observed: Vec<CountObservation> = counts
            .iter()
            .map(|&count| CountObservation::poisson(count).expect("a count"))
            .collect();
        let (live, known) = (vec![1.0; bins], vec![0.0; bins]);
        for start in [start.clone(), start.refined()] {
            let rung = fit_beam(&grid, &start, &observed, &live, &known, None).expect("a fit");
            let mut shared = Arc::clone(&grid);
            for _ in 0..rung.fit.halvings {
                shared = shared.halved_shared().expect("halved");
            }
            assert!(Arc::ptr_eq(&shared, &rung.fit.fine));
        }
    }
}

fn grid_change_spread(
    observations: &[nereids_fitting::likelihood::CountObservation],
    fine: &[f64],
    coarse: &[f64],
) -> f64 {
    observations
        .iter()
        .zip(fine)
        .zip(coarse)
        .map(|((&o, &new), &old)| o.change_between(new, old))
        .sum()
}

#[test]
fn grid_change_resolves_observed_first_hit_likelihood() {
    use nereids_fitting::likelihood::CountObservation as O;
    let o = O::first_hit(99_999_999.0, 100_000_000, 100_000_000).unwrap();
    let spread = grid_change_spread(&[o], &[28e8], &[27e8]);
    assert!(spread > BOUND);
    assert!((spread - 0.9998811911206035).abs() < 1e-14);
    let excluded = o.with_weight(0.0).unwrap();
    let exhausted = O::first_hit(0.0, 100_000_000, 0).unwrap();
    assert_eq!(
        grid_change_spread(&[excluded, exhausted], &[0.0, 0.0], &[1.0, 1.0]),
        0.0
    );
    assert!(grid_change_spread(&[o], &[0.0], &[1.0]).is_infinite());
    let p = O::poisson(1.0).unwrap();
    assert_eq!(grid_change_spread(&[p], &[20.0], &[19.0]), 1.0 / 20.0);
}
