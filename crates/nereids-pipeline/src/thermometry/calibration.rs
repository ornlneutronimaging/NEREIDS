//! The instrument fitted on a reference foil of known temperature.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use nereids_core::materials::{LinearExpansion, linear_expansion};
use nereids_endf::resonance::ResonanceData;
use nereids_endf::retrieval::EndfLibrary;
use nereids_fitting::lm::FlatMatrix;
use nereids_physics::lattice_doppler::PhononSpectrum;

use super::foil::{
    DEBYE_POINTS, Foil, FoilIsotope, ROOM_TEMPERATURE_K, density_scale, element_of,
    named_by_their_data,
};
use super::pool::Pooled;
use super::reading::{
    self, HeldInstrument, Instrument, PULL_WARNING, PULSE_SPAN_EV, Reading, bare, invalid,
    measurement, pulse, window,
};
use super::region::FoilRegion;
use super::search::{
    self, GAP_TOLERANCE, Gap, GapLine, LENGTH_PROBE, LENGTH_REACH, LENGTH_STEP, MAX_TRIALS, Trial,
};
use super::{general, plain, root_sum_squares};
use crate::counts_fit::{
    CountsFit, Material, Measurement, Value, fit_counts, fit_counts_with_beam_at_most,
};
use crate::error::PipelineError;
use crate::open_beam::Calibration;

/// Highest neutron energy the calibration fits by default, in eV.
pub const UPPER_ENERGY_EV: f64 = 200.0;
/// Highest neutron energy a reading takes by default, in eV.
pub const READ_UPPER_ENERGY_EV: f64 = 44.0;
/// Starts of the fitted `α₀` and `β₀` in 1/(µs·√eV), of `R`, and of `h²` in µs².
pub const PULSE_START: [f64; 4] = [0.35, 0.25, 0.15, 0.1225];
/// Intervals of the first capped beam tried when a free fit is restarted: the open-beam ladder's first rung.
pub const START_BEAM_INTERVALS: usize = 1;
/// Half-deviance rise at which a fit with `R` on a bound keeps its storage term: half the 0.90 quantile of χ² with 2 degrees of freedom.
pub const STORAGE_HALF_DEVIANCE: f64 = std::f64::consts::LN_10;
/// Relative sd of the areal density by default: a 10 % thickness tolerance taken as uniform, 0.1/√3.
pub const DENSITY_SD: f64 = 0.057_735_026_918_962_58;
/// What a calibration records of the background it holds.
pub const BACKGROUND: &str = "known 0";
/// What a calibration records of its count law.
pub const COUNT_LAW: &str = "Poisson with live fractions";

/// How the calibrated flight path is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightPathRule {
    /// Held where the reference, read as a sample, reads its temperature.
    ZeroGap,
    /// Fitted with the rest of the instrument.
    Fitted,
}

impl FlightPathRule {
    /// Every rule's name.
    pub const NAMES: [&'static str; 2] = ["zero_gap", "fitted"];

    /// The rule's name.
    pub fn name(self) -> &'static str {
        match self {
            Self::ZeroGap => Self::NAMES[0],
            Self::Fitted => Self::NAMES[1],
        }
    }

    /// The rule of `name`; `None` for a name of no rule.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "zero_gap" => Some(Self::ZeroGap),
            "fitted" => Some(Self::Fitted),
            _ => None,
        }
    }
}

/// The choices a calibration follows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rules {
    /// Start of the fitted flight path in m; it also places the windows.
    pub flight_path_m: f64,
    /// Highest neutron energy fitted, in eV.
    pub upper_energy_ev: f64,
    /// Highest neutron energy read for a temperature, in eV; above 0 and at most `upper_energy_ev`.
    pub read_upper_energy_ev: f64,
    /// Relative sd of the prior on each isotope's areal density.
    pub density_sd: f64,
    /// How the calibrated flight path is set.
    pub flight_path_rule: FlightPathRule,
    /// The sd of the reference temperature in K; 0 under [`FlightPathRule::Fitted`].
    pub temperature_sd_k: f64,
    /// Flight path in m the zero-gap search starts at; `None` for the freely fitted one.
    pub search_start_m: Option<f64>,
}

impl Rules {
    /// Refuses rules no calibration can follow.
    ///
    /// # Errors
    /// [`PipelineError::InvalidParameter`] if the reference temperature's sd is negative or not
    /// finite, or above 0 under the fitted rule, the reading energy is not above 0 and at most
    /// the fitted energy, or the search's start is not finite and above 0.
    pub fn check(&self) -> Result<(), PipelineError> {
        let sd = self.temperature_sd_k;
        if !(sd.is_finite() && sd >= 0.0) {
            return Err(invalid(format!(
                "the reference temperature's sd must be finite and 0 or more, got {}",
                plain(sd)
            )));
        }
        if self.flight_path_rule == FlightPathRule::Fitted && sd > 0.0 {
            return Err(invalid(format!(
                "the fitted rule holds the reference temperature exact; it cannot use an sd of {} K",
                plain(sd)
            )));
        }
        let read = self.read_upper_energy_ev;
        if !(read.is_finite() && 0.0 < read && read <= self.upper_energy_ev) {
            return Err(invalid(format!(
                "the reading energy must be above 0 and at most the fitted {} eV, got {}",
                general(self.upper_energy_ev, 6),
                plain(read)
            )));
        }
        if let Some(start) = self.search_start_m.filter(|m| !(m.is_finite() && *m > 0.0)) {
            return Err(invalid(format!(
                "the search's start must be finite and above 0 m, got {}",
                plain(start)
            )));
        }
        Ok(())
    }
}

/// Where the fit with the pulse held placed the lines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignedStart {
    /// The fitted timing offset in µs.
    pub t0_us: f64,
    /// The fitted flight path in m.
    pub flight_path_m: f64,
    /// Whether that fit converged.
    pub converged: bool,
}

/// The lengths and counts the zero-gap search worked with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchSettings {
    /// Largest reference gap accepted, in sd of the reference's reading.
    pub gap_tolerance_sd: f64,
    /// First step of the search, relative.
    pub length_probe: f64,
    /// Largest secant step of the search, relative.
    pub length_step: f64,
    /// Farthest the search goes from its start, relative.
    pub length_reach: f64,
    /// Most trials of the search.
    pub max_trials: usize,
}

/// Every setting a calibration applied.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The library of the resonance data; records give its short name.
    pub library: EndfLibrary,
    /// Names of the fitted isotopes.
    pub isotopes: Vec<String>,
    /// Names of the natural isotopes left out.
    pub isotopes_left_out: Vec<String>,
    /// The foil's Debye temperature in K.
    pub debye_temperature_k: f64,
    /// Values of the Debye phonon spectrum.
    pub debye_points: usize,
    /// Relative sd of each density's prior.
    pub density_sd: f64,
    /// Temperature in K of the stated densities.
    pub room_temperature_k: f64,
    /// The element's thermal-expansion law; `None` when it has none.
    pub thermal_expansion: Option<LinearExpansion>,
    /// Highest neutron energy fitted, in eV.
    pub upper_energy_ev: f64,
    /// Highest neutron energy read, in eV.
    pub read_upper_energy_ev: f64,
    /// Start of the fitted flight path in m, which places the windows.
    pub flight_path_start_m: f64,
    /// How the calibrated flight path is set.
    pub flight_path_rule: FlightPathRule,
    /// Whether this fit fitted the flight path.
    pub fitted_flight_path: bool,
    /// Whether this fit fitted the pulse's storage term, `R` and `β₀`.
    pub storage_term: bool,
    /// Starts of the fitted pulse.
    pub pulse_start: [f64; 4],
    /// Most intervals allowed to the capped beam whose fit started the free fit; `None` when the aligned fit did.
    pub restart_beam_intervals: Option<usize>,
    /// Where the fit with the pulse held placed the lines.
    pub aligned_start: AlignedStart,
    /// Energies in eV over which the pulse's laws hold.
    pub pulse_span_ev: (f64, f64),
    /// The background held.
    pub background: &'static str,
    /// The count law.
    pub law: &'static str,
    /// The search's settings; `None` under the fitted rule.
    pub search: Option<SearchSettings>,
    /// The freely fitted instrument the held fits start from; `None` for the free fit itself.
    pub free_fit: Option<Instrument>,
}

/// The normalization and the instrument a calibration fit ends at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Values {
    /// The fitted normalization of the reference run.
    pub normalization: f64,
    /// The instrument's numbers.
    pub instrument: Instrument,
}

impl Values {
    /// Every quantity's name, in the fit's order.
    pub const NAMES: [&'static str; 7] = [
        "normalization",
        "t0_us",
        "flight_path_m",
        "alpha0",
        "beta0",
        "r",
        "fwhm_squared_us2",
    ];

    /// The value of the quantity `name`; `None` for a name of no quantity.
    pub fn get(&self, name: &str) -> Option<f64> {
        let instrument = &self.instrument;
        match name {
            "normalization" => Some(self.normalization),
            "t0_us" => Some(instrument.t0_us),
            "flight_path_m" => Some(instrument.flight_path_m),
            "alpha0" => Some(instrument.alpha0),
            "beta0" => Some(instrument.beta0),
            "r" => Some(instrument.r),
            "fwhm_squared_us2" => Some(instrument.fwhm_squared_us2),
            _ => None,
        }
    }
}

/// The instrument fitted on a reference foil of known temperature, and the foil's material.
#[derive(Debug, Clone)]
pub struct FoilCalibration {
    /// Whether the fit converged and, under the zero-gap rule, a flight path was found.
    pub converged: bool,
    /// The rule that ended a fit unconverged, or why no flight path was found.
    pub unconverged: Option<String>,
    /// Whether the fit converged with nothing on a bound and an sd for every fitted quantity.
    pub usable: bool,
    /// The fitted normalization and instrument.
    pub values: Values,
    /// Each fitted quantity's sd, in the fit's order; `None` where the fit gives none.
    pub sd: Vec<(String, Option<f64>)>,
    /// Fitted quantities that ended on a bound.
    pub on_bound: Vec<String>,
    /// Fitted areal density of each isotope in atoms/barn.
    pub densities: Vec<f64>,
    /// Each fitted density less its prior's centre, in prior sd.
    pub density_pulls: Vec<f64>,
    /// Isotopes whose density lies more than [`PULL_WARNING`] prior sd from the centre.
    pub pulled: Vec<String>,
    /// The reference temperature in K held in the fit.
    pub temperature_k: f64,
    /// The fit's deviance.
    pub deviance: f64,
    /// Overdispersion of the open-beam and sample counts.
    pub overdispersion: [Option<f64>; 2],
    /// Time bins fitted.
    pub bins: usize,
    /// The pixels pooled, where they were found.
    pub region: Option<FoilRegion>,
    /// Every setting the calibration applied.
    pub defaults: Settings,
    /// Resonance data of each fitted isotope.
    pub isotopes: Vec<ResonanceData>,
    /// Stated areal density of each isotope in atoms/barn, at room temperature.
    pub stated_densities: Vec<f64>,
    /// The phonon spectrum of the foil; `None` for the free gas.
    pub lattice: Option<PhononSpectrum>,
    /// Chunk loaded of the sample run and of the open-beam run.
    pub chunks: Option<(String, String)>,
    /// Open-beam counts the fit predicts per fitted bin.
    pub predicted_open: Option<Vec<f64>>,
    /// Sample counts the fit predicts per fitted bin.
    pub predicted_sample: Option<Vec<f64>>,
    /// The reference's reading less its temperature at the calibrated flight path, in K.
    pub gap_k: Option<f64>,
    /// Each flight path the search tried.
    pub gap_trials: Vec<Trial>,
    /// The reference read with the calibrated instrument, its sd the fit's alone.
    pub reference: Option<Reading>,
    /// The sd of the reference temperature in K.
    pub temperature_sd_k: f64,
    /// The trial calibration at the flight path nearest the chosen one.
    pub nearby: Option<Box<FoilCalibration>>,
    /// The line that kept the chosen trial, else the line about it.
    pub gap_line: Option<GapLine>,
    /// Instrument quantities the fit fitted, in the order of `instrument_covariance`.
    pub instrument_names: Vec<String>,
    /// The fit's covariance of `instrument_names`; `None` where the fit gives none.
    pub instrument_covariance: Option<FlatMatrix>,
}

impl FoilCalibration {
    /// Why the calibration does not fix the instrument; empty when it converged off its bounds with every sd.
    pub fn unusable(&self) -> String {
        let missing: Vec<&str> = (self.sd.iter())
            .filter(|(_, sd)| sd.is_none())
            .map(|(name, _)| name.as_str())
            .collect();
        let mut text = String::new();
        if !self.converged {
            let rule = self.unconverged.as_deref().unwrap_or("None");
            text.push_str(&format!(" it did not converge ({rule});"));
        }
        if !self.on_bound.is_empty() {
            text.push_str(&format!(" on a bound: {};", self.on_bound.join(", ")));
        }
        if !missing.is_empty() {
            text.push_str(&format!(" no sd: {}", missing.join(", ")));
        }
        text
    }

    /// The calibrated instrument and its foil, as a reading holds them.
    pub fn held(&self) -> HeldInstrument {
        let settings = &self.defaults;
        let isotopes = (settings.isotopes.iter())
            .zip(&self.isotopes)
            .zip(&self.stated_densities)
            .map(|((name, data), &stated_density)| FoilIsotope {
                name: name.clone(),
                data: data.clone(),
                stated_density,
            })
            .collect();
        HeldInstrument {
            instrument: self.values.instrument,
            temperature_k: self.temperature_k,
            isotopes,
            lattice: self.lattice.clone(),
            library: settings.library,
            density_sd: settings.density_sd,
            read_upper_energy_ev: settings.read_upper_energy_ev,
            window_flight_path_m: settings.flight_path_start_m,
            unusable: (!self.usable).then(|| self.unusable()),
        }
    }

    /// The sd of the quantity `name`; `None` where the fit gives none or did not fit it.
    pub fn sd_of(&self, name: &str) -> Option<f64> {
        (self.sd.iter())
            .find(|(quantity, _)| quantity == name)
            .and_then(|(_, sd)| *sd)
    }
}

/// A step of a calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Progress {
    /// The lines are placed with the pulse held.
    Aligning,
    /// The instrument is fitted with the flight path free.
    FreeFit,
    /// A fit that ended with `R` on a bound is fitted again without the storage term.
    WithoutStorage,
    /// A free fit that does not fix the instrument is placed again with a beam of at most `intervals` intervals.
    SmoothStart {
        /// Most intervals of the beam.
        intervals: usize,
    },
    /// The instrument is fitted with the flight path held at a trial.
    Trial {
        /// The trial's number, from 1.
        trial: usize,
        /// Most trials the search makes.
        at_most: usize,
        /// The trial's flight path in m.
        flight_path_m: f64,
    },
    /// The reference was read at a trial.
    TrialRead {
        /// The trial's number, from 1.
        trial: usize,
        /// The reference's reading less its temperature, in K.
        gap_k: f64,
        /// That reading's sd in K.
        sigma_k: f64,
    },
}

impl fmt::Display for Progress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Aligning => write!(f, "placing the lines with the pulse held"),
            Self::FreeFit => write!(f, "fitting the instrument with the flight path free"),
            Self::WithoutStorage => write!(f, "fitting again without the storage term"),
            Self::SmoothStart { intervals } => write!(
                f,
                "placing the instrument with a beam of at most {intervals} intervals"
            ),
            Self::Trial {
                trial,
                at_most,
                flight_path_m,
            } => write!(
                f,
                "trial {trial} of at most {at_most}: fitting with the flight path held at {flight_path_m:.6} m"
            ),
            Self::TrialRead {
                trial,
                gap_k,
                sigma_k,
            } => write!(
                f,
                "trial {trial}: the reference reads {gap_k:+.3} K from its temperature, sd {sigma_k:.3} K"
            ),
        }
    }
}

/// What the calibration takes from a counts fit of the instrument.
#[derive(Debug, Clone)]
pub(crate) struct InstrumentFit {
    pub(crate) converged: bool,
    pub(crate) unconverged: Option<String>,
    pub(crate) covariance: Option<FlatMatrix>,
    pub(crate) on_bound: Vec<bool>,
    pub(crate) values: Values,
    pub(crate) deviance: f64,
    pub(crate) densities: Vec<f64>,
    pub(crate) overdispersion: [Option<f64>; 2],
    pub(crate) predicted: [Vec<f64>; 2],
    pub(crate) likelihood_weights: [f64; 2],
    pub(crate) beam_intervals: usize,
}

impl InstrumentFit {
    /// Whether the fit converged off every bound with a finite positive variance for each fitted quantity.
    pub(crate) fn fixes_the_instrument(&self) -> bool {
        let fitted = self.on_bound.len();
        let determined = |covariance: &FlatMatrix| {
            (covariance.nrows, covariance.ncols) == (fitted, fitted)
                && (0..fitted).all(|at| {
                    let variance = covariance.get(at, at);
                    variance.is_finite() && variance > 0.0
                })
        };
        self.converged
            && !self.on_bound.contains(&true)
            && self.covariance.as_ref().is_some_and(determined)
    }
}

/// The fits and readings a calibration is made of.
pub(crate) trait Engine {
    /// A counts fit.
    type Fit;

    /// Fits the measurement's counts from the calibration's starts.
    fn fit(
        &self,
        measurement: &Measurement,
        calibration: &Calibration,
        most_intervals: Option<usize>,
    ) -> Result<Self::Fit, PipelineError>;

    /// The parts of `fit` a calibration uses.
    fn taken(&self, fit: &Self::Fit) -> InstrumentFit;

    /// The half count deviances of the open-beam and sample runs at `fit`, outside the bins it or `other` leaves out.
    fn half_deviances(&self, fit: &Self::Fit, other: &Self::Fit) -> [f64; 2];

    /// Reads the pair with `held`, the density priors expanded to the reading's temperature; no fit starts once `cancel` is set.
    fn read(
        &self,
        held: &HeldInstrument,
        pair: &Pooled,
        cancel: Option<&AtomicBool>,
    ) -> Result<Reading, PipelineError>;
}

/// The counts fit and the settled reading.
struct Counts;

impl Engine for Counts {
    type Fit = CountsFit;

    fn fit(
        &self,
        measurement: &Measurement,
        calibration: &Calibration,
        most_intervals: Option<usize>,
    ) -> Result<CountsFit, PipelineError> {
        match most_intervals {
            Some(most) => fit_counts_with_beam_at_most(measurement, calibration, most),
            None => fit_counts(measurement, calibration),
        }
    }

    fn taken(&self, fit: &CountsFit) -> InstrumentFit {
        let region = &fit.regions[0];
        InstrumentFit {
            converged: fit.converged,
            unconverged: fit.unconverged.clone(),
            covariance: fit.covariance.clone(),
            on_bound: fit.on_bound.clone(),
            values: Values {
                normalization: fit.normalization,
                instrument: Instrument {
                    t0_us: fit.t0_us,
                    flight_path_m: fit.flight_path_m,
                    alpha0: fit.alpha[0],
                    beta0: fit.beta[0],
                    r: fit.r,
                    fwhm_squared_us2: fit.fwhm_squared_us2,
                },
            },
            deviance: fit.deviance,
            densities: region.densities.clone(),
            overdispersion: region.overdispersion,
            predicted: region.predicted.clone(),
            likelihood_weights: region.likelihood_weights,
            beam_intervals: region.beam.intervals(),
        }
    }

    fn half_deviances(&self, fit: &CountsFit, other: &CountsFit) -> [f64; 2] {
        fit.half_deviances(other)[0]
    }

    fn read(
        &self,
        held: &HeldInstrument,
        pair: &Pooled,
        cancel: Option<&AtomicBool>,
    ) -> Result<Reading, PipelineError> {
        reading::settled_read(held, pair, None, cancel)
    }
}

/// What every fit of one calibration shares.
struct Run<'a, E: Engine> {
    engine: &'a E,
    measurement: &'a Measurement,
    pair: &'a Pooled,
    foil: &'a Foil,
    temperature_k: f64,
    density_sd: f64,
    bins: usize,
    region: &'a Option<FoilRegion>,
    temperature_sd_k: f64,
    progress: Option<&'a (dyn Fn(Progress) + Sync)>,
    cancel: Option<&'a AtomicBool>,
}

impl<E: Engine> Run<'_, E> {
    /// Reports `step` unless the calibration is cancelled, and refuses to go on once it is.
    fn step(&self, step: Progress) -> Result<(), PipelineError> {
        self.cancelled()?;
        if let Some(progress) = self.progress {
            progress(step);
        }
        self.cancelled()
    }

    fn cancelled(&self) -> Result<(), PipelineError> {
        match self.cancel {
            Some(flag) if flag.load(Ordering::Relaxed) => Err(PipelineError::Cancelled),
            _ => Ok(()),
        }
    }

    /// The counts fit of the instrument that starts at `t0_us`, `flight_path_m` and the pulse's `starts`, and whether it fits `R` and `β₀`.
    ///
    /// Without the storage term `R` is 0 and `β₀` is held at [`PULSE_START`]'s. A fit ending
    /// with `R` on a bound is fitted again without it; that fit is kept if it converged within
    /// [`STORAGE_HALF_DEVIANCE`] of the first's half count deviance.
    fn instrument_fit(
        &self,
        t0_us: f64,
        flight_path_m: f64,
        fit_length: bool,
        starts: [f64; 4],
        storage: bool,
    ) -> Result<(E::Fit, bool), PipelineError> {
        let fitted = Value::Fitted;
        let fit = |t0: f64, length: f64, numbers: [Value; 4]| {
            self.cancelled()?;
            let flight_path_m = if fit_length {
                fitted(length)
            } else {
                Value::Known(length)
            };
            let [alpha0, beta0, r, fwhm_squared_us2] = numbers;
            let calibration = Calibration {
                t0_us: fitted(t0),
                flight_path_m,
                pulse: pulse(alpha0, beta0, r, fwhm_squared_us2),
            };
            self.engine.fit(self.measurement, &calibration, None)
        };
        let prompt = |t0: f64, length: f64, alpha0: f64, fwhm_squared_us2: f64| {
            let numbers = [
                fitted(alpha0),
                Value::Known(PULSE_START[1]),
                Value::Known(0.0),
                fitted(fwhm_squared_us2),
            ];
            fit(t0, length, numbers)
        };
        if !storage {
            return Ok((prompt(t0_us, flight_path_m, starts[0], starts[3])?, false));
        }
        let full = fit(t0_us, flight_path_m, starts.map(fitted))?;
        let ended = self.engine.taken(&full).values.instrument;
        if ended.r != 0.0 && ended.r != 1.0 {
            return Ok((full, true));
        }
        self.step(Progress::WithoutStorage)?;
        let without = prompt(
            ended.t0_us,
            ended.flight_path_m,
            ended.alpha0,
            ended.fwhm_squared_us2,
        )?;
        let converged = self.engine.taken(&without).converged;
        if converged && self.half_deviance_rise(&without, &full) <= STORAGE_HALF_DEVIANCE {
            return Ok((without, false));
        }
        Ok((full, true))
    }

    /// How far `fit`'s half count deviance lies above that of `nesting`, the fit it is nested in.
    fn half_deviance_rise(&self, fit: &E::Fit, nesting: &E::Fit) -> f64 {
        // Each run is weighted with the nesting fit's dispersion, the larger model's, as in a quasi-likelihood test.
        let weights = self.engine.taken(nesting).likelihood_weights;
        let at = self.engine.half_deviances(fit, nesting);
        let beside = self.engine.half_deviances(nesting, fit);
        weights[0] * (at[0] - beside[0]) + weights[1] * (at[1] - beside[1])
    }

    /// The free fit from where the coarsest capped beam whose fit fixes the instrument places it,
    /// whether it fits the storage term, and that beam's intervals.
    ///
    /// Beams of at most [`START_BEAM_INTERVALS`] intervals, doubling, are fitted with `placed`
    /// as their start while coarser than `finest`. A capped fit that is refused, or does not fix
    /// the instrument, gives no start. `None` if none gives one or the free fit is refused.
    fn restarted(
        &self,
        placed: &Instrument,
        finest: usize,
    ) -> Result<Option<(E::Fit, bool, usize)>, PipelineError> {
        let [alpha0, beta0, r, fwhm_squared_us2] = PULSE_START.map(Value::Fitted);
        let calibration = Calibration {
            t0_us: Value::Fitted(placed.t0_us),
            flight_path_m: Value::Fitted(placed.flight_path_m),
            pulse: pulse(alpha0, beta0, r, fwhm_squared_us2),
        };
        let mut intervals = START_BEAM_INTERVALS;
        let at = loop {
            if intervals >= finest {
                return Ok(None);
            }
            self.step(Progress::SmoothStart { intervals })?;
            match self
                .engine
                .fit(self.measurement, &calibration, Some(intervals))
            {
                Ok(fit) => {
                    let fit = self.engine.taken(&fit);
                    if fit.fixes_the_instrument() {
                        break fit.values.instrument;
                    }
                }
                Err(PipelineError::Cancelled) => return Err(PipelineError::Cancelled),
                Err(_) => {}
            }
            intervals *= 2;
        };
        self.step(Progress::FreeFit)?;
        let starts = [at.alpha0, at.beta0, at.r, at.fwhm_squared_us2];
        match self.instrument_fit(at.t0_us, at.flight_path_m, true, starts, true) {
            Ok((fit, storage)) => Ok(Some((fit, storage, intervals))),
            Err(PipelineError::Cancelled) => Err(PipelineError::Cancelled),
            Err(_) => Ok(None),
        }
    }

    /// The calibration that `fit` gives under `defaults`, its flight path fitted or known, its storage term fitted or left out.
    fn calibration(
        &self,
        fit: &E::Fit,
        defaults: Settings,
    ) -> Result<FoilCalibration, PipelineError> {
        let fit = self.engine.taken(fit);
        let usable = fit.fixes_the_instrument();
        let foil = self.foil;
        let names: Vec<&str> = foil.isotopes.iter().map(|i| i.name.as_str()).collect();
        let quantities: Vec<&str> = (Values::NAMES.into_iter())
            .filter(|&name| match name {
                "beta0" | "r" => defaults.storage_term,
                "flight_path_m" => defaults.fitted_flight_path,
                _ => true,
            })
            .collect();
        let fitted: Vec<String> = (names.iter())
            .map(|name| format!("density[{name}]"))
            .chain(quantities.iter().map(|name| name.to_string()))
            .collect();
        let count = fitted.len();
        let square = |matrix: &FlatMatrix| (matrix.nrows, matrix.ncols) == (count, count);
        if fit.on_bound.len() != count || !fit.covariance.as_ref().is_none_or(square) {
            return Err(invalid(format!(
                "the fit holds {} fitted quantities and the calibration names {count}",
                fit.on_bound.len()
            )));
        }
        let sd: Vec<(String, Option<f64>)> = (fitted.iter().enumerate())
            .map(|(at, name)| {
                let sd = (fit.covariance.as_ref())
                    .map(|covariance| covariance.get(at, at))
                    .filter(|variance| variance.is_finite() && *variance > 0.0)
                    .map(f64::sqrt);
                (name.clone(), sd)
            })
            .collect();
        let on_bound: Vec<String> = (fitted.iter().zip(&fit.on_bound))
            .filter(|&(_, &flag)| flag)
            .map(|(name, _)| name.clone())
            .collect();
        let scale = density_scale(&names, self.temperature_k).unwrap_or(1.0);
        let density_pulls: Vec<f64> = (fit.densities.iter().zip(&foil.isotopes))
            .map(|(density, isotope)| {
                let centre = scale * isotope.stated_density;
                (density - centre) / (self.density_sd * centre)
            })
            .collect();
        let pulled = (names.iter().zip(&density_pulls))
            .filter(|(_, pull)| pull.abs() > PULL_WARNING)
            .map(|(name, _)| name.to_string())
            .collect();
        let instrument_names: Vec<String> = (quantities.iter())
            .filter(|&&name| name != "normalization")
            .map(|name| name.to_string())
            .collect();
        let instrument_covariance = fit.covariance.as_ref().and_then(|covariance| {
            let at = |name: &String| fitted.iter().position(|quantity| quantity == name);
            let rows: Vec<usize> = instrument_names.iter().filter_map(at).collect();
            let n = rows.len();
            let mut part = FlatMatrix::zeros(n, n);
            for (i, &row) in rows.iter().enumerate() {
                for (j, &column) in rows.iter().enumerate() {
                    *part.get_mut(i, j) = covariance.get(row, column);
                }
            }
            part.data.iter().all(|v| v.is_finite()).then_some(part)
        });
        let [predicted_open, predicted_sample] = fit.predicted;
        Ok(FoilCalibration {
            converged: fit.converged,
            unconverged: fit.unconverged,
            usable,
            values: fit.values,
            sd,
            on_bound,
            densities: fit.densities,
            density_pulls,
            pulled,
            temperature_k: self.temperature_k,
            deviance: fit.deviance,
            overdispersion: fit.overdispersion,
            bins: self.bins,
            region: self.region.clone(),
            defaults,
            isotopes: foil.isotopes.iter().map(|i| i.data.clone()).collect(),
            stated_densities: foil.isotopes.iter().map(|i| i.stated_density).collect(),
            lattice: foil.lattice.clone(),
            chunks: self.pair.chunks.clone(),
            predicted_open: Some(predicted_open),
            predicted_sample: Some(predicted_sample),
            gap_k: None,
            gap_trials: Vec::new(),
            reference: None,
            temperature_sd_k: self.temperature_sd_k,
            nearby: None,
            gap_line: None,
            instrument_names,
            instrument_covariance,
        })
    }
}

/// A tuple of names as Python writes it.
fn tuple_of(names: &[String]) -> String {
    match names {
        [] => "()".into(),
        [one] => format!("('{one}',)"),
        many => format!("('{}')", many.join("', '")),
    }
}

/// The held trial's sd of each quantity with the flight path's share added, `sd_m` its sd in m.
///
/// Each quantity's change between the two trials over the change of flight path, times `sd_m`, adds in quadrature.
fn with_flight_path_share(
    trial: &FoilCalibration,
    nearby: &FoilCalibration,
    sd_m: Option<f64>,
) -> Vec<(String, Option<f64>)> {
    let mut sd = trial.sd.clone();
    match sd.iter_mut().find(|(name, _)| name == "flight_path_m") {
        Some(entry) => entry.1 = sd_m,
        None => sd.push(("flight_path_m".to_string(), sd_m)),
    }
    let Some(sd_m) = sd_m else {
        return sd;
    };
    let step = nearby.values.instrument.flight_path_m - trial.values.instrument.flight_path_m;
    let values = (Values::NAMES.into_iter())
        .filter(|&name| name != "flight_path_m")
        .filter_map(|name| {
            Some((
                name.to_string(),
                nearby.values.get(name)? - trial.values.get(name)?,
            ))
        });
    let densities = (trial.defaults.isotopes.iter())
        .zip(trial.densities.iter().zip(&nearby.densities))
        .map(|(name, (here, there))| (format!("density[{name}]"), there - here));
    for (name, change) in values.chain(densities) {
        if let Some((_, Some(own))) = sd.iter_mut().find(|(quantity, _)| *quantity == name) {
            *own = root_sum_squares(&[*own, change / step * sd_m]);
        }
    }
    sd
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn calibrate_pooled_with<E: Engine>(
    engine: &E,
    pair: &Pooled,
    foil: &Foil,
    library: EndfLibrary,
    temperature_k: f64,
    rules: &Rules,
    region: Option<FoilRegion>,
    progress: Option<&(dyn Fn(Progress) + Sync)>,
    cancel: Option<&AtomicBool>,
) -> Result<FoilCalibration, PipelineError> {
    rules.check()?;
    let zero_gap = rules.flight_path_rule == FlightPathRule::ZeroGap;
    let fitted_window = window(pair, rules.upper_energy_ev, rules.flight_path_m)?;
    if zero_gap {
        window(pair, rules.read_upper_energy_ev, rules.flight_path_m)?;
    }
    named_by_their_data(&foil.isotopes)?;
    let names: Vec<&str> = foil.isotopes.iter().map(|i| i.name.as_str()).collect();
    let scale = density_scale(&names, temperature_k).unwrap_or(1.0);
    let solid = Material {
        isotopes: (foil.isotopes.iter())
            .map(|isotope| {
                let n = isotope.stated_density;
                let prior = Value::Measured {
                    value: scale * n,
                    sd: rules.density_sd * scale * n,
                };
                (isotope.data.clone(), prior)
            })
            .collect(),
        temperature_k: Value::Known(temperature_k),
        thickness_variance: Value::Known(0.0),
        library,
        excluded_ranges: Vec::new(),
        covariances: Vec::new(),
        lattice: foil.lattice.clone(),
    };
    let measured = measurement(pair, &fitted_window, solid);
    let run = Run {
        engine,
        measurement: &measured,
        pair,
        foil,
        temperature_k,
        density_sd: rules.density_sd,
        bins: fitted_window.len(),
        region: &region,
        temperature_sd_k: rules.temperature_sd_k,
        progress,
        cancel,
    };
    run.step(Progress::Aligning)?;
    let known = Value::Known;
    let [alpha0, beta0, r, fwhm_squared_us2] = PULSE_START.map(known);
    let aligned = engine.taken(&engine.fit(
        &measured,
        &Calibration {
            t0_us: Value::Fitted(0.0),
            flight_path_m: Value::Fitted(rules.flight_path_m),
            pulse: pulse(alpha0, beta0, r, fwhm_squared_us2),
        },
        None,
    )?);
    let placed = aligned.values.instrument;
    run.step(Progress::FreeFit)?;
    let first = run.instrument_fit(placed.t0_us, placed.flight_path_m, true, PULSE_START, true)?;
    let ended = engine.taken(&first.0);
    let restart = if ended.fixes_the_instrument() {
        None
    } else {
        (run.restarted(&placed, ended.beam_intervals)?)
            .filter(|(fit, ..)| engine.taken(fit).fixes_the_instrument())
    };
    let (free_fit, storage, restart_beam_intervals) = match restart {
        Some((fit, storage, intervals)) => (fit, storage, Some(intervals)),
        None => (first.0, first.1, None),
    };
    run.cancelled()?;
    let defaults = Settings {
        library,
        isotopes: names.iter().map(|name| name.to_string()).collect(),
        isotopes_left_out: foil.left_out.clone(),
        debye_temperature_k: foil.debye_temperature_k,
        debye_points: DEBYE_POINTS,
        density_sd: rules.density_sd,
        room_temperature_k: ROOM_TEMPERATURE_K,
        thermal_expansion: element_of(&names).and_then(linear_expansion),
        upper_energy_ev: rules.upper_energy_ev,
        read_upper_energy_ev: rules.read_upper_energy_ev,
        flight_path_start_m: rules.flight_path_m,
        flight_path_rule: rules.flight_path_rule,
        fitted_flight_path: true,
        storage_term: storage,
        pulse_start: PULSE_START,
        restart_beam_intervals,
        aligned_start: AlignedStart {
            t0_us: placed.t0_us,
            flight_path_m: placed.flight_path_m,
            converged: aligned.converged,
        },
        pulse_span_ev: PULSE_SPAN_EV,
        background: BACKGROUND,
        law: COUNT_LAW,
        search: None,
        free_fit: None,
    };
    let free = run.calibration(&free_fit, defaults.clone())?;
    if !zero_gap {
        return Ok(free);
    }
    let searched = Settings {
        search: Some(SearchSettings {
            gap_tolerance_sd: GAP_TOLERANCE,
            length_probe: LENGTH_PROBE,
            length_step: LENGTH_STEP,
            length_reach: LENGTH_REACH,
            max_trials: MAX_TRIALS,
        }),
        ..defaults
    };
    if !free.usable {
        let reason = format!(
            "the free fit does not fix the instrument:{}",
            free.unusable()
        );
        return Ok(FoilCalibration {
            converged: false,
            unconverged: Some(reason),
            defaults: searched,
            ..free
        });
    }
    let fitted = free.values.instrument;
    let held_defaults = Settings {
        fitted_flight_path: false,
        free_fit: Some(fitted),
        ..searched.clone()
    };
    let starts = [
        fitted.alpha0,
        fitted.beta0,
        fitted.r,
        fitted.fwhm_squared_us2,
    ];
    let mut found: Vec<Option<(FoilCalibration, Reading)>> = Vec::new();
    let mut gap_of = |length: f64| -> Result<Gap, PipelineError> {
        let trial = found.len() + 1;
        found.push(None);
        run.step(Progress::Trial {
            trial,
            at_most: MAX_TRIALS,
            flight_path_m: length,
        })?;
        // The free fit has fitted every bin of both windows, so a refusal here is the fit's, not the data's.
        let (held_fit, held_storage) =
            match run.instrument_fit(fitted.t0_us, length, false, starts, storage) {
                Ok(fit) => fit,
                Err(PipelineError::Cancelled) => return Err(PipelineError::Cancelled),
                Err(error) => {
                    return Ok(Gap::Unreadable(format!("the calibration failed: {error}")));
                }
            };
        let trial_defaults = Settings {
            storage_term: held_storage,
            ..held_defaults.clone()
        };
        let calibration = run.calibration(&held_fit, trial_defaults)?;
        if !calibration.usable {
            return Ok(Gap::Unreadable(format!(
                "the calibration does not fix the instrument:{}",
                calibration.unusable()
            )));
        }
        run.cancelled()?;
        let reading = match engine.read(&calibration.held(), pair, run.cancel) {
            Ok(reading) => reading,
            Err(PipelineError::Cancelled) => return Err(PipelineError::Cancelled),
            Err(error) => {
                return Ok(Gap::Unreadable(format!(
                    "the reference reading failed: {}",
                    bare(error)
                )));
            }
        };
        if !reading.converged || !reading.on_bound.is_empty() {
            let why = (reading.unconverged.clone())
                .filter(|rule| !rule.is_empty())
                .unwrap_or_else(|| tuple_of(&reading.on_bound));
            return Ok(Gap::Unreadable(format!(
                "the reference reading did not converge off its bounds ({why})"
            )));
        }
        let (gap_k, sigma_k) = (reading.temperature_k - temperature_k, reading.sigma_k);
        run.step(Progress::TrialRead {
            trial,
            gap_k,
            sigma_k,
        })?;
        found[trial - 1] = Some((calibration, reading));
        Ok(Gap::Read { gap_k, sigma_k })
    };
    let start_m = rules.search_start_m.unwrap_or(fitted.flight_path_m);
    let searched_gap = search::zero_gap(&mut gap_of, start_m)?;
    let trials = searched_gap.trials;
    let Some(chosen) = searched_gap.chosen else {
        let reason = searched_gap.reason.unwrap_or_default();
        return Ok(FoilCalibration {
            converged: false,
            usable: false,
            unconverged: Some(format!(
                "the flight-path search ended without a zero gap: {reason}"
            )),
            defaults: searched,
            gap_trials: trials,
            ..free
        });
    };
    let taken = |found: &mut Vec<Option<(FoilCalibration, Reading)>>, index: usize| {
        (found.get_mut(index).and_then(Option::take))
            .ok_or_else(|| invalid("the search names a trial that read no reference"))
    };
    let (trial, reading) = taken(&mut found, chosen)?;
    let length = trials[chosen].flight_path_m;
    let others = (trials.iter().enumerate())
        .filter(|&(i, other)| i != chosen && other.gap_k.is_finite())
        .map(|(i, other)| (i, (other.flight_path_m - length).abs()));
    let mut nearest: Option<(usize, f64)> = None;
    for (i, distance) in others {
        if nearest.is_none_or(|(_, least)| distance < least) {
            nearest = Some((i, distance));
        }
    }
    let (other, _) =
        nearest.ok_or_else(|| invalid("the search kept a trial with no other read trial"))?;
    let (nearby, _) = taken(&mut found, other)?;
    let sd_m = search::flight_path_sd(&trials, chosen, rules.temperature_sd_k);
    let sd = with_flight_path_share(&trial, &nearby, sd_m);
    Ok(FoilCalibration {
        sd,
        usable: trial.usable && sd_m.is_some(),
        gap_k: Some(trials[chosen].gap_k),
        gap_trials: trials,
        reference: Some(reading),
        nearby: Some(Box::new(nearby)),
        gap_line: searched_gap.line,
        ..trial
    })
}

/// Fits the instrument to the pooled counts of a reference foil of known temperature.
///
/// A free fit with the temperature held gives `t0`, the flight path and the pulse. The
/// zero-gap rule then holds the flight path where the reference, read as a sample, reads its
/// temperature, and refits `t0` and the pulse.
///
/// # Arguments
/// * `pair` — Counts of the foil's region in the reference pair.
/// * `foil` — The foil, its isotopes holding their resonance data.
/// * `library` — The library of the resonance data.
/// * `temperature_k` — The foil's temperature in K.
/// * `rules` — The choices the calibration follows.
/// * `region` — The pixels pooled, kept with the result.
/// * `progress` — Called at each step; `None` for no report.
/// * `cancel` — Checked before each fit, before and after each step's report, and once the free fit is kept; `None` for a calibration that runs to its end.
///
/// # Returns
/// The calibration, usable or not; under the zero-gap rule it is not converged when no
/// flight path within reach reads the reference at its temperature.
///
/// Only a free fit that is unconverged, on a bound or without an sd is restarted, from the
/// coarsest capped beam whose fit has none of these. The restart is kept only if it has
/// none; no deviances are compared.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] if the rules cannot be followed, a window holds too
/// few bins or a foil isotope is not named for its data; [`PipelineError::Cancelled`] once
/// `cancel` is set. A refusal of the first free fit passes through.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_pooled(
    pair: &Pooled,
    foil: &Foil,
    library: EndfLibrary,
    temperature_k: f64,
    rules: &Rules,
    region: Option<FoilRegion>,
    progress: Option<&(dyn Fn(Progress) + Sync)>,
    cancel: Option<&AtomicBool>,
) -> Result<FoilCalibration, PipelineError> {
    calibrate_pooled_with(
        &Counts,
        pair,
        foil,
        library,
        temperature_k,
        rules,
        region,
        progress,
        cancel,
    )
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::sync::Mutex;

    use nereids_endf::resonance::test_support::synthetic_isotope;

    use super::*;
    use crate::thermometry::search::{
        GAP_CURVATURE_F, GAP_NOISE_FACTOR, GAP_NOISE_TRIALS, curved, gap_line, slope_line,
    };

    const ROOT: f64 = 25.0103;
    const SD: f64 = 2.8;
    const ZERO_GAP: FlightPathRule = FlightPathRule::ZeroGap;
    const FITTED: FlightPathRule = FlightPathRule::Fitted;

    /// A fit with what it gives for its half count deviances.
    #[derive(Clone)]
    struct Fake {
        taken: InstrumentFit,
        half_deviances: [f64; 2],
    }

    type Fit<'a> =
        &'a dyn Fn(&Measurement, &Calibration, Option<usize>) -> Result<Fake, PipelineError>;
    type Read<'a> = &'a dyn Fn(&HeldInstrument, &Pooled) -> Result<Reading, PipelineError>;

    /// Fits and readings prepared by a test.
    struct Prepared<'a> {
        fit: Fit<'a>,
        read: Read<'a>,
    }

    impl Engine for Prepared<'_> {
        type Fit = Fake;

        fn fit(
            &self,
            measurement: &Measurement,
            calibration: &Calibration,
            most_intervals: Option<usize>,
        ) -> Result<Fake, PipelineError> {
            (self.fit)(measurement, calibration, most_intervals)
        }

        fn taken(&self, fit: &Fake) -> InstrumentFit {
            fit.taken.clone()
        }

        fn half_deviances(&self, fit: &Fake, _: &Fake) -> [f64; 2] {
            fit.half_deviances
        }

        fn read(
            &self,
            held: &HeldInstrument,
            pair: &Pooled,
            _: Option<&AtomicBool>,
        ) -> Result<Reading, PipelineError> {
            (self.read)(held, pair)
        }
    }

    fn pair(bins: u32, first_us: f64) -> Pooled {
        Pooled {
            time_edges_us: (0..=bins).map(|k| first_us + f64::from(k)).collect(),
            open_counts: vec![1000.0; bins as usize],
            sample_counts: vec![900.0; bins as usize],
            charge_ratio: 1.0,
            pixels: 100.0,
            open_live: None,
            sample_live: None,
            chunks: None,
        }
    }

    fn foil() -> Foil {
        Foil {
            material: "Ta".into(),
            isotopes: vec![FoilIsotope {
                name: "Ta-181".into(),
                data: synthetic_isotope(73, 181, 10.0, 0.01, 0.05),
                stated_density: 7.0e-4,
            }],
            left_out: vec!["Ta-180".into()],
            debye_temperature_k: 224.2,
            lattice: None,
        }
    }

    fn rules(flight_path_rule: FlightPathRule, temperature_sd_k: f64) -> Rules {
        Rules {
            flight_path_m: 25.0,
            upper_energy_ev: UPPER_ENERGY_EV,
            read_upper_energy_ev: READ_UPPER_ENERGY_EV,
            density_sd: DENSITY_SD,
            flight_path_rule,
            temperature_sd_k,
            search_start_m: None,
        }
    }

    fn fake(variances: &[f64], values: Values, deviance: f64, dispersion: f64) -> Fake {
        let n = variances.len();
        let mut covariance = FlatMatrix::zeros(n, n);
        for (k, variance) in variances.iter().enumerate() {
            *covariance.get_mut(k, k) = *variance;
        }
        Fake {
            taken: InstrumentFit {
                converged: true,
                unconverged: None,
                covariance: Some(covariance),
                on_bound: vec![false; n],
                values,
                deviance,
                densities: vec![7.1e-4],
                overdispersion: [Some(1.0), Some(dispersion)],
                predicted: [vec![1000.5; 392], vec![900.5; 392]],
                likelihood_weights: [1.0, 1.0],
                beam_intervals: 512,
            },
            half_deviances: [190.0, 200.0],
        }
    }

    /// A fit of the eight quantities with the flight path free.
    fn free(t0_us: f64, flight_path_m: f64) -> Fake {
        let values = Values {
            normalization: 0.97,
            instrument: Instrument {
                t0_us,
                flight_path_m,
                alpha0: 0.7,
                beta0: 0.05,
                r: 0.2,
                fwhm_squared_us2: 0.3,
            },
        };
        let variances = [1e-12, 1e-8, 1e-4, 1e-6, 4e-4, 1e-6, 1e-4, 9e-4];
        fake(&variances, values, 390.0, 1.1)
    }

    /// A fit of the seven quantities with the flight path held.
    fn trial(flight_path_m: f64, alpha0: f64) -> Fake {
        let values = Values {
            normalization: 0.96,
            instrument: Instrument {
                t0_us: 0.95,
                flight_path_m,
                alpha0,
                beta0: 0.051,
                r: 0.21,
                fwhm_squared_us2: 0.6,
            },
        };
        let variances = [1e-12, 1e-8, 1e-4, 4e-4, 1e-6, 1e-4, 9e-4];
        let mut fit = fake(&variances, values, 395.0, 1.2);
        fit.taken.densities = vec![7.0e-4];
        fit
    }

    fn reading(temperature_k: f64) -> Reading {
        Reading {
            converged: true,
            unconverged: None,
            temperature_k,
            sigma_k: SD,
            on_bound: Vec::new(),
            densities: vec![7.0e-4],
            density_pulls: vec![0.0],
            pulled: Vec::new(),
            normalization: 0.98,
            deviance: 390.0,
            overdispersion: [Some(1.0), Some(1.1)],
            bins: 392,
            region: None,
            region_shift: None,
            chunks: None,
            predicted_open: None,
            predicted_sample: None,
            sigma_fit_k: SD,
            sigma_flight_path_k: None,
            slope_k_per_m: None,
            sigma_nuclear_k: None,
            nuclear_data_included: false,
            nuclear_data_note: None,
            density_prior_scale: 1.0,
            density_prior_temperature_k: None,
            sigma_instrument_k: None,
        }
    }

    /// The fits of a calibration whose held fits give `alpha0` at their flight path.
    fn fits(
        alpha0: impl Fn(f64) -> f64,
    ) -> impl Fn(&Measurement, &Calibration, Option<usize>) -> Result<Fake, PipelineError> {
        move |_, calibration, _| match (calibration.flight_path_m, calibration.pulse.alpha[0]) {
            (Value::Fitted(_), Value::Known(_)) => Ok(free(1.02, 24.93)),
            (Value::Fitted(_), _) => Ok(free(0.99, 24.98)),
            (Value::Known(length), _) => Ok(trial(length, alpha0(length))),
            other => panic!("{other:?} is no flight path of a calibration"),
        }
    }

    fn calibrated(
        engine: &Prepared<'_>,
        pair: &Pooled,
        temperature_k: f64,
        rules: &Rules,
    ) -> Result<FoilCalibration, PipelineError> {
        let library = EndfLibrary::Jendl5;
        calibrate_pooled_with(
            engine,
            pair,
            &foil(),
            library,
            temperature_k,
            rules,
            None,
            None,
            None,
        )
    }

    fn no_read(_: &HeldInstrument, _: &Pooled) -> Result<Reading, PipelineError> {
        panic!("the fitted rule reads no reference")
    }

    #[test]
    fn the_lines_are_placed_with_the_pulse_held_before_everything_is_fitted() {
        let calls = RefCell::new(Vec::new());
        let prepared = fits(|_| 1.2);
        let fit = |measurement: &Measurement, calibration: &Calibration, cap| {
            calls
                .borrow_mut()
                .push((measurement.clone(), calibration.clone(), cap));
            prepared(measurement, calibration, cap)
        };
        let engine = Prepared {
            fit: &fit,
            read: &no_read,
        };
        let result = calibrated(&engine, &pair(400, 120.0), 300.0, &rules(FITTED, 0.0)).unwrap();
        let made = calls.take();
        // A free fit that fixes the instrument is the last fit: no capped beam is fitted.
        let [
            (first_measured, first, None),
            (second_measured, second, None),
        ] = &made[..]
        else {
            panic!("two fits, neither with a capped beam")
        };
        assert_eq!(
            format!("{first_measured:?}"),
            format!("{second_measured:?}")
        );
        assert_eq!(first.t0_us, Value::Fitted(0.0));
        assert_eq!(first.flight_path_m, Value::Fitted(25.0));
        assert_eq!(second.t0_us, Value::Fitted(1.02));
        assert_eq!(second.flight_path_m, Value::Fitted(24.93));
        let numbers = |calibration: &Calibration| {
            let pulse = &calibration.pulse;
            [
                pulse.alpha[0],
                pulse.beta[0],
                pulse.r,
                pulse.fwhm_squared_us2,
            ]
        };
        assert_eq!(numbers(first), PULSE_START.map(Value::Known));
        assert_eq!(numbers(second), PULSE_START.map(Value::Fitted));
        let material = first_measured.regions[0].material.as_ref().unwrap();
        assert_eq!(material.temperature_k, Value::Known(300.0));
        let scale = density_scale(&["Ta-181"], 300.0).unwrap();
        let prior = Value::Measured {
            value: scale * 7.0e-4,
            sd: DENSITY_SD * scale * 7.0e-4,
        };
        assert_eq!(material.isotopes[0].1, prior);
        assert!(result.usable && result.on_bound.is_empty());
        assert_eq!(result.values, free(0.99, 24.98).taken.values);
        let sd = [
            ("density[Ta-181]", 1e-6),
            ("normalization", 1e-4),
            ("t0_us", 1e-2),
            ("flight_path_m", 1e-3),
            ("alpha0", 2e-2),
            ("beta0", 1e-3),
            ("r", 1e-2),
            ("fwhm_squared_us2", 3e-2),
        ];
        assert_eq!(result.sd.len(), sd.len());
        for ((name, found), (expected_name, expected)) in result.sd.iter().zip(sd) {
            assert_eq!(name, expected_name);
            assert!((found.unwrap() / expected - 1.0).abs() < 1e-12, "{name}");
        }
        let settings = &result.defaults;
        let aligned = AlignedStart {
            t0_us: 1.02,
            flight_path_m: 24.93,
            converged: true,
        };
        assert_eq!(settings.aligned_start, aligned);
        assert_eq!(settings.restart_beam_intervals, None);
        assert_eq!(settings.flight_path_rule, FITTED);
        assert_eq!((settings.search, settings.free_fit), (None, None));
        assert!(settings.fitted_flight_path && settings.storage_term);
        assert_eq!(settings.isotopes_left_out, ["Ta-180"]);
        assert_eq!(settings.thermal_expansion, linear_expansion(73));
        assert!(result.gap_k.is_none() && result.gap_trials.is_empty());
        assert!(result.reference.is_none() && result.nearby.is_none());
        let predicted = |counts: &Option<Vec<f64>>| counts.as_ref().map(Vec::len);
        assert_eq!(result.bins, 392);
        assert_eq!(predicted(&result.predicted_open), Some(392));
        assert_eq!(predicted(&result.predicted_sample), Some(392));
        assert_eq!(result.chunks, None);
        assert_eq!(
            result.instrument_names,
            Values::NAMES[1..]
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>()
        );
        let covariance = result.instrument_covariance.as_ref().unwrap();
        assert_eq!((covariance.nrows, covariance.get(2, 2)), (6, 4e-4));

        // Another start of the flight path places the window and is kept, as the chunks are.
        let mut early = pair(400, 60.0);
        early.chunks = Some(("118".into(), "7".into()));
        let at = Rules {
            flight_path_m: 12.5,
            ..rules(FITTED, 0.0)
        };
        let result = calibrated(&engine, &early, 300.0, &at).unwrap();
        assert_eq!(calls.borrow()[0].1.flight_path_m, Value::Fitted(12.5));
        assert_eq!(result.defaults.flight_path_start_m, 12.5);
        assert_eq!(result.chunks, early.chunks);
        // 200 eV at 12.5 m is 63.9 µs.
        assert_eq!(result.bins, 396);

        // Only the zero-gap rule needs bins below the reading energy.
        let short = pair(200, 120.0);
        let refused = calibrated(&engine, &short, 300.0, &rules(ZERO_GAP, 0.0)).unwrap_err();
        assert!(bare(refused).contains("below 44 eV"));
        assert!(
            calibrated(&engine, &short, 300.0, &rules(FITTED, 0.0))
                .unwrap()
                .usable
        );
    }

    #[test]
    fn a_free_fit_that_does_not_fix_the_instrument_drops_the_storage_term_or_restarts_from_a_capped_beam()
     {
        let mut full = free(0.99, 24.98);
        full.taken.on_bound[6] = true;
        full.taken.values.instrument.r = 0.0;
        let without = |half_deviances: [f64; 2], weights: [f64; 2]| {
            let values = full.taken.values;
            let mut fit = fake(&[1e-12, 1e-8, 1e-4, 1e-6, 4e-4, 9e-4], values, 392.0, 1.1);
            fit.half_deviances = half_deviances;
            fit.taken.likelihood_weights = weights;
            fit
        };
        let cases = [
            ([190.0, 202.0], [1.0, 1.0], true),
            ([190.0, 202.5], [1.0, 1.0], false),
            // A rise of 2.4 is over ln 10 by the first fit's weights; by the refit's own it would be 2.18.
            ([190.0, 202.4], [1.0, 1.0 / 1.1], false),
        ];
        for (half_deviances, weights, dropped) in cases {
            let pulses = RefCell::new(Vec::new());
            let fit = |_: &Measurement, calibration: &Calibration, _| {
                let pulse = &calibration.pulse;
                pulses.borrow_mut().push((pulse.beta[0], pulse.r));
                Ok(match (pulse.alpha[0], pulse.r) {
                    (Value::Known(_), _) => free(1.02, 24.93),
                    (_, Value::Fitted(_)) => full.clone(),
                    _ => without(half_deviances, weights),
                })
            };
            let engine = Prepared {
                fit: &fit,
                read: &no_read,
            };
            let steps = Mutex::new(Vec::new());
            let progress = |step: Progress| steps.lock().unwrap().push(step);
            let result = calibrate_pooled_with(
                &engine,
                &pair(400, 120.0),
                &foil(),
                EndfLibrary::Jendl5,
                300.0,
                &rules(FITTED, 0.0),
                None,
                Some(&progress),
                None,
            )
            .unwrap();
            // Kept with R on its bound, the fit is tried again from each capped beam, none of which fixes R.
            let capped = (0..9).map(|rung| Progress::SmoothStart {
                intervals: 1 << rung,
            });
            let refit = [
                Progress::Aligning,
                Progress::FreeFit,
                Progress::WithoutStorage,
            ];
            let made: Vec<Progress> = (refit.into_iter())
                .chain(capped.filter(|_| !dropped))
                .collect();
            assert_eq!(steps.into_inner().unwrap(), made);
            let held = (Value::Known(PULSE_START[1]), Value::Known(0.0));
            assert_eq!(pulses.borrow()[2], held);
            assert_eq!(pulses.borrow().len(), made.len());
            assert_eq!(result.defaults.storage_term, !dropped, "{half_deviances:?}");
            assert_eq!(result.values.instrument.r, 0.0);
            if dropped {
                assert!(result.usable && result.on_bound.is_empty());
                assert!(result.sd_of("alpha0").is_some());
                assert!(
                    !result
                        .sd
                        .iter()
                        .any(|(name, _)| name == "r" || name == "beta0")
                );
                let names = ["t0_us", "flight_path_m", "alpha0", "fwhm_squared_us2"];
                assert_eq!(result.instrument_names, names);
                assert_eq!(result.instrument_covariance.as_ref().unwrap().nrows, 4);
            } else {
                assert!(result.converged && !result.usable);
                assert_eq!(result.on_bound, ["r"]);
            }
        }

        // A first fit that does not fix the instrument is replaced only by a restart that does,
        // made from the coarsest capped beam whose fit does.
        #[derive(Clone, Copy, PartialEq, Debug)]
        enum Restart {
            Fixes,
            OnBound,
            Unconverged,
            Refused,
        }
        let stalled = || {
            let mut fit = free(0.95, 24.95);
            fit.taken.converged = false;
            fit.taken.unconverged = Some("the step limit".into());
            fit
        };
        let calls = RefCell::new(Vec::new());
        let scripted = |finest: usize, rungs_fix: bool, restart: Restart| {
            let calls = &calls;
            move |_: &Measurement, calibration: &Calibration, cap: Option<usize>| {
                calls.borrow_mut().push((cap, calibration.clone()));
                let pulse = &calibration.pulse;
                // A capped fit keeps a beam of at most its cap, here fewer for the cap of 2.
                let capped = |mut fit: Fake, intervals: usize| {
                    fit.taken.beam_intervals = intervals;
                    Ok(fit)
                };
                match (cap, pulse.alpha[0], calibration.t0_us) {
                    (None, Value::Known(_), _) => Ok(free(1.02, 24.93)),
                    (Some(1), ..) => Err(invalid("refused")),
                    (Some(2), ..) => capped(stalled(), 1),
                    (Some(4), ..) => {
                        let mut fit = free(0.99, 24.98);
                        fit.taken.on_bound[4] = true;
                        capped(fit, 4)
                    }
                    (Some(most), ..) if rungs_fix => capped(free(0.99, 24.98), most),
                    (Some(most), ..) => capped(stalled(), most),
                    (None, _, Value::Fitted(1.02)) => {
                        let mut fit = stalled();
                        fit.taken.beam_intervals = finest;
                        Ok(fit)
                    }
                    (None, ..) => {
                        let mut fit = free(0.97, 25.01);
                        match restart {
                            Restart::Fixes => {}
                            Restart::OnBound => fit.taken.on_bound[6] = true,
                            Restart::Unconverged => fit.taken.converged = false,
                            Restart::Refused => return Err(invalid("refused")),
                        }
                        Ok(fit)
                    }
                }
            }
        };
        let climb = [None, None, Some(1), Some(2), Some(4), Some(8)];
        let every: Vec<Option<usize>> = (0..9).map(|rung| Some(1 << rung)).collect();
        let cases = [
            (512, true, Restart::Fixes, [&climb[..], &[None]].concat()),
            (512, true, Restart::OnBound, [&climb[..], &[None]].concat()),
            (
                512,
                true,
                Restart::Unconverged,
                [&climb[..], &[None]].concat(),
            ),
            (512, true, Restart::Refused, [&climb[..], &[None]].concat()),
            (512, false, Restart::Fixes, [&climb[..2], &every].concat()),
            (1, true, Restart::Fixes, climb[..2].to_vec()),
        ];
        for (finest, rungs_fix, restart, caps) in cases {
            let fit = scripted(finest, rungs_fix, restart);
            let engine = Prepared {
                fit: &fit,
                read: &no_read,
            };
            let steps = Mutex::new(Vec::new());
            let progress = |step: Progress| steps.lock().unwrap().push(step);
            let result = calibrate_pooled_with(
                &engine,
                &pair(400, 120.0),
                &foil(),
                EndfLibrary::Jendl5,
                300.0,
                &rules(FITTED, 0.0),
                None,
                Some(&progress),
                None,
            )
            .unwrap();
            let made = calls.take();
            let label = format!("{finest} {rungs_fix} {restart:?}");
            let fitted: Vec<Option<usize>> = made.iter().map(|(cap, _)| *cap).collect();
            assert_eq!(fitted, caps, "{label}");
            let reported: Vec<Progress> = (caps.iter().skip(2))
                .map(|cap| match cap {
                    Some(intervals) => Progress::SmoothStart {
                        intervals: *intervals,
                    },
                    None => Progress::FreeFit,
                })
                .collect();
            let steps = steps.into_inner().unwrap();
            assert_eq!(steps[..2], [Progress::Aligning, Progress::FreeFit]);
            assert_eq!(steps[2..], reported, "{label}");
            let numbers = |calibration: &Calibration| {
                let pulse = &calibration.pulse;
                [
                    calibration.t0_us,
                    calibration.flight_path_m,
                    pulse.alpha[0],
                    pulse.beta[0],
                    pulse.r,
                    pulse.fwhm_squared_us2,
                ]
            };
            let [a, b, r, h] = PULSE_START;
            for (cap, calibration) in &made[1..] {
                // Each capped fit starts where the first free fit did; the restart starts at the kept rung's fit.
                let starts = match (cap, calibration.t0_us) {
                    (None, Value::Fitted(t0)) if t0 != 1.02 => [0.99, 24.98, 0.7, 0.05, 0.2, 0.3],
                    _ => [1.02, 24.93, a, b, r, h],
                };
                assert_eq!(numbers(calibration), starts.map(Value::Fitted), "{label}");
            }
            if restart == Restart::Fixes && rungs_fix && finest > 1 {
                assert!(result.usable && result.converged, "{label}");
                assert_eq!(result.values, free(0.97, 25.01).taken.values);
                assert_eq!(result.defaults.restart_beam_intervals, Some(8));
            } else {
                assert!(!result.usable && !result.converged, "{label}");
                assert_eq!(result.values, stalled().taken.values, "{label}");
                assert_eq!(result.unconverged.as_deref(), Some("the step limit"));
                assert_eq!(result.defaults.restart_beam_intervals, None, "{label}");
            }
        }

        // Cancelled in the climb or before the restart, the calibration makes no further fit.
        type Stop = fn(&Progress, usize) -> bool;
        let stops: [(Stop, usize); 2] = [
            (|step, _| *step == Progress::SmoothStart { intervals: 2 }, 3),
            (|step, seen| *step == Progress::FreeFit && seen > 0, 6),
        ];
        for (at, fits) in stops {
            let fit = scripted(512, true, Restart::Fixes);
            let engine = Prepared {
                fit: &fit,
                read: &no_read,
            };
            let cancel = AtomicBool::new(false);
            let seen = std::sync::atomic::AtomicUsize::new(0);
            let stop = |step: Progress| {
                if at(&step, seen.load(Ordering::Relaxed)) {
                    cancel.store(true, Ordering::Relaxed);
                }
                seen.fetch_add(usize::from(step == Progress::FreeFit), Ordering::Relaxed);
            };
            let cancelled = calibrate_pooled_with(
                &engine,
                &pair(400, 120.0),
                &foil(),
                EndfLibrary::Jendl5,
                300.0,
                &rules(FITTED, 0.0),
                None,
                Some(&stop),
                Some(&cancel),
            );
            assert!(matches!(cancelled, Err(PipelineError::Cancelled)));
            assert_eq!(calls.take().len(), fits);
        }

        // Cancelled during the restart's free fit, or during the last capped fit when none
        // gives a start, the calibration returns no result.
        for (rungs_fix, last) in [(true, 7), (false, 11)] {
            let scripted = scripted(512, rungs_fix, Restart::Fixes);
            let cancel = AtomicBool::new(false);
            let fit = |measurement: &Measurement, calibration: &Calibration, cap| {
                let ended = scripted(measurement, calibration, cap);
                cancel.store(calls.borrow().len() == last, Ordering::Relaxed);
                ended
            };
            let engine = Prepared {
                fit: &fit,
                read: &no_read,
            };
            let cancelled = calibrate_pooled_with(
                &engine,
                &pair(400, 120.0),
                &foil(),
                EndfLibrary::Jendl5,
                300.0,
                &rules(FITTED, 0.0),
                None,
                None,
                Some(&cancel),
            );
            assert!(matches!(cancelled, Err(PipelineError::Cancelled)));
            assert_eq!(calls.take().len(), last);
        }
    }

    #[test]
    fn the_default_calibration_holds_the_flight_path_where_the_reference_reads_its_temperature() {
        let trials = RefCell::new(Vec::new());
        let prepared = fits(|_| 1.2);
        let fit = |measurement: &Measurement, calibration: &Calibration, cap| {
            if matches!(calibration.flight_path_m, Value::Known(_)) {
                let material = measurement.regions[0].material.clone().unwrap();
                trials.borrow_mut().push((calibration.clone(), material));
            }
            prepared(measurement, calibration, cap)
        };
        let reads = RefCell::new(Vec::new());
        let read = |held: &HeldInstrument, _: &Pooled| {
            let length = held.instrument.flight_path_m;
            reads.borrow_mut().push((length, held.read_upper_energy_ev));
            assert_eq!((held.unusable.as_ref(), held.temperature_k), (None, 301.79));
            assert_eq!(
                (held.window_flight_path_m, held.density_sd),
                (25.0, DENSITY_SD)
            );
            Ok(reading(301.79 + 1000.0 * (length - ROOT)))
        };
        let engine = Prepared {
            fit: &fit,
            read: &read,
        };
        let pair = pair(400, 120.0);
        let steps = Mutex::new(Vec::new());
        let progress = |step: Progress| steps.lock().unwrap().push(step);
        let result = calibrate_pooled_with(
            &engine,
            &pair,
            &foil(),
            EndfLibrary::Jendl5,
            301.79,
            &rules(ZERO_GAP, 2.0),
            None,
            Some(&progress),
            None,
        )
        .unwrap();
        assert!(result.converged && result.usable && result.unconverged.is_none());
        let settings = &result.defaults;
        assert_eq!(settings.flight_path_rule, ZERO_GAP);
        assert!(!settings.fitted_flight_path && settings.storage_term);
        assert_eq!(
            settings.free_fit,
            Some(free(0.99, 24.98).taken.values.instrument)
        );
        let search = settings.search.unwrap();
        assert_eq!(
            (search.gap_tolerance_sd, search.max_trials),
            (GAP_TOLERANCE, MAX_TRIALS)
        );
        assert_eq!(settings.read_upper_energy_ev, READ_UPPER_ENERGY_EV);
        let tolerance = GAP_TOLERANCE * SD;
        let length = result.values.instrument.flight_path_m;
        let gap = result.gap_k.unwrap();
        assert!((length - ROOT).abs() <= tolerance / 1000.0 && gap.abs() <= tolerance);
        // Every slope the trials give is the line's 1000 K/m.
        let (root_sd, offset) = result
            .gap_line
            .map_or((0.0, 0.0), |line| (line.root_sd_m, length - line.root_m));
        let expected = root_sum_squares(&[SD.hypot(2.0) / 1000.0, root_sd, offset]);
        let sd_m = result.sd_of("flight_path_m").unwrap();
        assert!(
            (sd_m / expected - 1.0).abs() < 1e-6,
            "{sd_m} against {expected}"
        );
        assert_eq!(
            result.sd.last().map(|(name, _)| name.as_str()),
            Some("flight_path_m")
        );
        assert_eq!(result.temperature_sd_k, 2.0);
        let lengths: Vec<f64> = result.gap_trials.iter().map(|t| t.flight_path_m).collect();
        let nearby = result.nearby.as_ref().unwrap();
        let there = nearby.values.instrument.flight_path_m;
        assert!(lengths.contains(&there) && there != length);
        assert!(nearby.usable && nearby.nearby.is_none() && nearby.reference.is_none());
        assert_eq!(nearby.sd_of("flight_path_m"), None);
        assert_eq!(result.values.instrument.alpha0, 1.2);
        assert_eq!(result.values.instrument.t0_us, 0.95);
        let reference = result.reference.as_ref().unwrap();
        assert!((reference.temperature_k - (301.79 + gap)).abs() < 1e-9);
        assert_eq!(reference.sigma_k, SD);
        assert_eq!(lengths[0], 24.98);
        // Each trial's flight path is read once, below the reading energy.
        let made = reads.take();
        let read_at: Vec<f64> = made.iter().map(|&(length, _)| length).collect();
        assert_eq!(read_at, lengths);
        assert!(made.iter().all(|&(_, below)| below == READ_UPPER_ENERGY_EV));
        let held_fits = trials.take();
        assert_eq!(held_fits.len(), lengths.len());
        for ((calibration, material), length) in held_fits.iter().zip(&lengths) {
            assert_eq!(calibration.flight_path_m, Value::Known(*length));
            assert_eq!(calibration.t0_us, Value::Fitted(0.99));
            let pulse = &calibration.pulse;
            let numbers = [
                pulse.alpha[0],
                pulse.beta[0],
                pulse.r,
                pulse.fwhm_squared_us2,
            ];
            assert_eq!(numbers, [0.7, 0.05, 0.2, 0.3].map(Value::Fitted));
            assert_eq!(material.temperature_k, Value::Known(301.79));
        }
        assert_eq!(result.bins, 400 - window(&pair, 200.0, 25.0).unwrap().start);
        // What a reading holds is the calibrated instrument, read below the reading energy.
        let held = result.held();
        assert_eq!(
            (held.instrument, held.unusable),
            (result.values.instrument, None)
        );
        assert_eq!(held.read_upper_energy_ev, READ_UPPER_ENERGY_EV);
        assert_eq!(held.isotopes[0].name, "Ta-181");
        assert_eq!(held.isotopes[0].stated_density, 7.0e-4);
        // The steps name each trial before its fit and after its read.
        let steps = steps.into_inner().unwrap();
        assert_eq!(steps[..2], [Progress::Aligning, Progress::FreeFit]);
        let first = Progress::Trial {
            trial: 1,
            at_most: MAX_TRIALS,
            flight_path_m: 24.98,
        };
        assert_eq!(steps[2], first);
        assert_eq!(steps.len(), 2 + 2 * lengths.len());
        let read = Progress::TrialRead {
            trial: lengths.len(),
            gap_k: result.gap_trials.last().unwrap().gap_k,
            sigma_k: SD,
        };
        assert_eq!(steps.last(), Some(&read));
        assert_eq!(
            first.to_string(),
            "trial 1 of at most 10: fitting with the flight path held at 24.980000 m"
        );

        // A search started elsewhere makes its first trial there.
        let displaced = Rules {
            search_start_m: Some(25.03),
            ..rules(ZERO_GAP, 2.0)
        };
        let result = calibrated(&engine, &pair, 301.79, &displaced).unwrap();
        assert!(result.usable && result.gap_trials[0].flight_path_m == 25.03);
        assert!((result.values.instrument.flight_path_m - ROOT).abs() <= tolerance / 1000.0);

        // A calibration cancelled at a step stops there: before the first fit, before a trial's
        // fit, and after the reading that would have closed the search.
        let last = lengths.len();
        type Stop = fn(Progress, usize) -> bool;
        let stops: [(Stop, usize, usize); 3] = [
            (|step, _| step == Progress::Aligning, 0, 0),
            (
                |step, _| matches!(step, Progress::Trial { trial: 2, .. }),
                1,
                1,
            ),
            (
                |step, last| matches!(step, Progress::TrialRead { trial, .. } if trial == last),
                last,
                last,
            ),
        ];
        for (at, fits, read) in stops {
            let cancel = AtomicBool::new(false);
            let stop = |step: Progress| {
                if at(step, last) {
                    cancel.store(true, Ordering::Relaxed);
                }
            };
            reads.borrow_mut().clear();
            trials.borrow_mut().clear();
            let cancelled = calibrate_pooled_with(
                &engine,
                &pair,
                &foil(),
                EndfLibrary::Jendl5,
                301.79,
                &rules(ZERO_GAP, 2.0),
                None,
                Some(&stop),
                Some(&cancel),
            );
            assert!(matches!(cancelled, Err(PipelineError::Cancelled)));
            assert_eq!((trials.borrow().len(), reads.borrow().len()), (fits, read));
        }

        // Cancelled on entry: no report and no fit. Cancelled by the first fit: its report alone.
        for (by_the_first_fit, reported, fitted) in [(false, 0, 0), (true, 1, 1)] {
            let cancel = AtomicBool::new(!by_the_first_fit);
            let made = Cell::new(0);
            let stopping = |measurement: &Measurement, calibration: &Calibration, cap| {
                made.set(made.get() + 1);
                cancel.store(true, Ordering::Relaxed);
                prepared(measurement, calibration, cap)
            };
            let engine = Prepared {
                fit: &stopping,
                read: engine.read,
            };
            let steps = Mutex::new(Vec::new());
            let progress = |step: Progress| steps.lock().unwrap().push(step);
            let cancelled = calibrate_pooled_with(
                &engine,
                &pair,
                &foil(),
                EndfLibrary::Jendl5,
                301.79,
                &rules(ZERO_GAP, 2.0),
                None,
                Some(&progress),
                Some(&cancel),
            );
            assert!(matches!(cancelled, Err(PipelineError::Cancelled)));
            let steps = steps.into_inner().unwrap();
            assert_eq!((steps.len(), made.get()), (reported, fitted), "{steps:?}");
        }
    }

    #[test]
    fn the_flight_path_s_sd_is_the_gap_line_s_and_enters_each_quantity_through_its_slope() {
        let pair = pair(400, 120.0);
        // A calibration closed on the gap's scatter carries its line in the flight path's sd.
        let root = 25.000274;
        let noisy = |held: &HeldInstrument, _: &Pooled| {
            let from = held.instrument.flight_path_m - root;
            // Every gap lies at least 0.35 K from 0, more than 0.1 of the reading's sd.
            let wave = 0.2 * (held.instrument.flight_path_m * 7.3e4).sin();
            Ok(reading(
                301.79 + 820.0 * from + 0.45_f64.copysign(from) + wave,
            ))
        };
        let flat = fits(|_| 1.2);
        let engine = Prepared {
            fit: &flat,
            read: &noisy,
        };
        let result = calibrated(&engine, &pair, 301.79, &rules(ZERO_GAP, 2.0)).unwrap();
        assert!(result.converged && result.usable);
        let (gap, length) = (
            result.gap_k.unwrap(),
            result.values.instrument.flight_path_m,
        );
        assert!(gap.abs() > GAP_TOLERANCE * SD);
        let line = result.gap_line.unwrap();
        assert!(line.trials >= GAP_NOISE_TRIALS && line.root_sd_m > 0.0);
        assert!(gap.abs() <= GAP_NOISE_FACTOR * line.noise_k);
        let every = gap_line(&result.gap_trials, length, f64::INFINITY).unwrap();
        assert!(!curved(&line, &GAP_CURVATURE_F) && !curved(&every, &GAP_CURVATURE_F));
        // No parabola fits the trials beyond chance, so the slope line passes through every read trial.
        assert_eq!(slope_line(&result.gap_trials, length), Some(every));
        let shares = [
            SD.hypot(2.0) / every.slope_k_per_m.abs(),
            every.root_sd_m,
            length - every.root_m,
        ];
        let sd_m = result.sd_of("flight_path_m").unwrap();
        assert!((sd_m / root_sum_squares(&shares) - 1.0).abs() < 1e-9);

        // On a noisy line the sd is the reading's sd over the gap's slope.
        let read = Cell::new(0);
        let errors = [0.0, 0.0, 0.3, -0.3, 0.0];
        let scattered = |held: &HeldInstrument, _: &Pooled| {
            let error = errors.get(read.get()).copied().unwrap_or(0.0);
            read.set(read.get() + 1);
            let from = held.instrument.flight_path_m - 24.970;
            Ok(reading(301.79 + 800.0 * from + error))
        };
        let engine = Prepared {
            fit: &flat,
            read: &scattered,
        };
        let result = calibrated(&engine, &pair, 301.79, &rules(ZERO_GAP, 0.0)).unwrap();
        assert!(result.converged && result.usable);
        let sd_m = result.sd_of("flight_path_m").unwrap();
        assert!(
            (0.8 * SD / 800.0..=1.5 * SD / 800.0).contains(&sd_m),
            "{sd_m}"
        );

        // A quantity that moves with the held flight path takes the flight path's sd through its slope.
        let moving = fits(|length| 1.2 + 30.0 * (length - ROOT));
        let straight = |held: &HeldInstrument, _: &Pooled| {
            Ok(reading(
                301.79 + 1000.0 * (held.instrument.flight_path_m - ROOT),
            ))
        };
        let engine = Prepared {
            fit: &moving,
            read: &straight,
        };
        let result = calibrated(&engine, &pair, 301.79, &rules(ZERO_GAP, 2.0)).unwrap();
        let sd_m = result.sd_of("flight_path_m").unwrap();
        let alpha0 = result.sd_of("alpha0").unwrap();
        assert!((alpha0 / 0.02_f64.hypot(30.0 * sd_m) - 1.0).abs() < 1e-9);
        assert!((result.sd_of("t0_us").unwrap() / 0.01 - 1.0).abs() < 1e-12);
        let covariance = result.instrument_covariance.as_ref().unwrap();
        assert_eq!(result.instrument_names[1], "alpha0");
        assert_eq!((covariance.nrows, covariance.get(1, 1)), (5, 4e-4));
    }

    #[test]
    fn a_calibration_that_cannot_close_says_why() {
        let pair = pair(400, 120.0);
        let flat = fits(|_| 1.2);
        let zero_gap = rules(ZERO_GAP, 0.0);
        // No flight path reads the reference at its temperature.
        let cold = |_: &HeldInstrument, _: &Pooled| Ok(reading(280.0));
        let engine = Prepared {
            fit: &flat,
            read: &cold,
        };
        let result = calibrated(&engine, &pair, 301.79, &zero_gap).unwrap();
        assert!(!result.converged && !result.usable);
        let why = result.unconverged.clone().unwrap();
        assert!(why.starts_with(
            "the flight-path search ended without a zero gap: the gap did not change"
        ));
        assert!(result.gap_trials.len() >= 2 && result.reference.is_none());
        assert_eq!(result.values.instrument.flight_path_m, 24.98);
        assert!(result.defaults.fitted_flight_path && result.defaults.search.is_some());
        assert_eq!(
            result.held().unusable,
            Some(format!(" it did not converge ({why});"))
        );

        // A free fit that does not fix the instrument ends the calibration.
        let on_bound = |measurement: &Measurement, calibration: &Calibration, cap| {
            let mut fit = flat(measurement, calibration, cap)?;
            let pulse = &calibration.pulse;
            if let (Value::Fitted(_), Value::Fitted(_)) =
                (calibration.flight_path_m, pulse.alpha[0])
            {
                fit.taken.on_bound[6] = true;
            }
            Ok(fit)
        };
        let warm = |_: &HeldInstrument, _: &Pooled| Ok(reading(301.79));
        let engine = Prepared {
            fit: &on_bound,
            read: &warm,
        };
        let result = calibrated(&engine, &pair, 301.79, &zero_gap).unwrap();
        assert!(!result.converged && !result.usable && result.gap_trials.is_empty());
        assert_eq!(
            result.unconverged.as_deref(),
            Some("the free fit does not fix the instrument: on a bound: r;")
        );
        assert_eq!(result.on_bound, ["r"]);

        // A reference reading that is refused, or ends on a bound, is a trial that could not read.
        let refusal =
            "the fit converged at 301.79 K and gives the temperature no standard deviation";
        let no_sd = |_: &HeldInstrument, _: &Pooled| Err(invalid(refusal));
        let bound = |_: &HeldInstrument, _: &Pooled| {
            let mut reading = reading(301.79);
            reading.on_bound = vec!["density[Ta-181]".into(), "normalization".into()];
            Ok(reading)
        };
        let endings: [(Read<'_>, String); 2] = [
            (&no_sd, format!("the reference reading failed: {refusal}")),
            (
                &bound,
                "the reference reading did not converge off its bounds \
                 (('density[Ta-181]', 'normalization'))"
                    .to_string(),
            ),
        ];
        for (read, reason) in endings {
            let engine = Prepared { fit: &flat, read };
            let result = calibrated(&engine, &pair, 301.79, &zero_gap).unwrap();
            assert!(!result.converged);
            let why = result.unconverged.unwrap();
            assert!(why.contains(&format!("at 24.980000 m {reason}")), "{why}");
            assert!(why.contains("0 of "), "{why}");
            assert!(result.gap_trials.len() > 2);
            assert!(result.gap_trials.iter().all(|trial| trial.gap_k.is_nan()));
        }

        // A trial calibration that the fit refuses, or that does not fix the instrument, is one too.
        let refused = |measurement: &Measurement, calibration: &Calibration, cap| match calibration
            .flight_path_m
        {
            Value::Known(_) => Err(invalid("the step limit")),
            _ => flat(measurement, calibration, cap),
        };
        let unfixed = |measurement: &Measurement, calibration: &Calibration, cap| {
            let mut fit = flat(measurement, calibration, cap)?;
            if matches!(calibration.flight_path_m, Value::Known(_)) {
                fit.taken.converged = false;
                fit.taken.unconverged = Some("the step limit".into());
                *fit.taken.covariance.as_mut().unwrap().get_mut(3, 3) = f64::NAN;
            }
            Ok(fit)
        };
        let straight = |held: &HeldInstrument, _: &Pooled| {
            Ok(reading(
                301.79 + 1000.0 * (held.instrument.flight_path_m - ROOT),
            ))
        };
        let endings: [(Fit<'_>, &str); 2] = [
            (
                &refused,
                "the calibration failed: Invalid parameter: the step limit",
            ),
            (
                &unfixed,
                "the calibration does not fix the instrument: it did not converge \
                 (the step limit); no sd: alpha0",
            ),
        ];
        for (fit, reason) in endings {
            let engine = Prepared {
                fit,
                read: &straight,
            };
            let result = calibrated(&engine, &pair, 301.79, &zero_gap).unwrap();
            let why = result.unconverged.unwrap();
            assert!(!result.converged && why.contains(reason), "{why}");
            assert_eq!(result.values.instrument.flight_path_m, 24.98);
        }

        // A fit whose quantities are not the calibration's ends it.
        let short = |measurement: &Measurement, calibration: &Calibration, cap| {
            let mut fit = flat(measurement, calibration, cap)?;
            fit.taken.on_bound.pop();
            Ok(fit)
        };
        let engine = Prepared {
            fit: &short,
            read: &straight,
        };
        let ended = calibrated(&engine, &pair, 301.79, &zero_gap).unwrap_err();
        let text = "the fit holds 7 fitted quantities and the calibration names 8";
        assert_eq!(bare(ended), text);
    }

    #[test]
    fn rules_no_calibration_can_follow_are_refused() {
        let engine = Prepared {
            fit: &|_, _, _| panic!("no fit is made"),
            read: &no_read,
        };
        let pair = pair(400, 120.0);
        let refused = |rules: Rules| bare(calibrated(&engine, &pair, 301.79, &rules).unwrap_err());
        for sd in [-1.0, f64::NAN, f64::INFINITY] {
            let text = refused(rules(ZERO_GAP, sd));
            assert!(
                text.starts_with("the reference temperature's sd must be finite and 0 or more")
            );
        }
        assert_eq!(
            refused(rules(FITTED, 2.0)),
            "the fitted rule holds the reference temperature exact; it cannot use an sd of 2.0 K"
        );
        for energy in [f64::NAN, 0.0, 250.0] {
            for rule in [ZERO_GAP, FITTED] {
                let rules = Rules {
                    read_upper_energy_ev: energy,
                    ..rules(rule, 0.0)
                };
                let text = refused(rules);
                let start = "the reading energy must be above 0 and at most the fitted 200 eV, got";
                assert!(text.starts_with(start), "{text}");
            }
        }
        for start in [f64::NAN, f64::INFINITY, 0.0] {
            let rules = Rules {
                search_start_m: Some(start),
                ..rules(ZERO_GAP, 0.0)
            };
            let text = refused(rules);
            assert!(
                text.starts_with("the search's start must be finite and above 0 m, got"),
                "{text}"
            );
        }
        // A foil whose isotope is named for other data than it holds is refused before any fit.
        let library = EndfLibrary::Jendl5;
        for (name, z, a) in [("Ta-181", 74, 184), ("ta-181", 73, 181)] {
            let mut foil = foil();
            foil.isotopes[0].name = name.into();
            foil.isotopes[0].data = synthetic_isotope(z, a, 10.0, 0.01, 0.05);
            let rules = rules(ZERO_GAP, 0.0);
            let refused = calibrate_pooled_with(
                &engine, &pair, &foil, library, 301.79, &rules, None, None, None,
            );
            assert_eq!(
                bare(refused.unwrap_err()),
                format!("the resonance data given for {name} are of Z={z} A={a}")
            );
        }
        assert_eq!(FlightPathRule::named("zero_gap"), Some(ZERO_GAP));
        assert_eq!(FlightPathRule::named(FITTED.name()), Some(FITTED));
        assert_eq!(FlightPathRule::named("guessed"), None);
        assert_eq!(STORAGE_HALF_DEVIANCE, 10.0_f64.ln());
        assert_eq!(DENSITY_SD, 0.1 / 3.0_f64.sqrt());
    }
}
