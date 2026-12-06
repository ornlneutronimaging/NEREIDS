//! A foil's temperature read from pooled counts with the calibrated instrument held.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use faer::{Mat, Side};
use nereids_core::constants::energy_to_tof;
use nereids_endf::parser::parse_resonance_covariance;
use nereids_endf::resonance::ResonanceCovariance;
use nereids_endf::retrieval::EndfLibrary;
use nereids_fitting::lm::FlatMatrix;
use nereids_physics::lattice_doppler::PhononSpectrum;

pub use super::foil::FoilIsotope;
use super::foil::density_scale;
use super::pool::Pooled;
use super::region::FoilRegion;
use super::{general, plain};
use crate::counts_fit::{
    CountsFit, Material, Measurement, NO_TIME_BACKGROUND, Region, Value, fit_counts,
};
use crate::error::PipelineError;
use crate::open_beam::{Calibration, Pulse, grid_energy_span_ev};

/// Fewest time bins a reading's fit takes.
pub const MIN_BINS: usize = 100;
/// Relative margin on each side of a reading's window within which resonances carry their File 32 covariance.
pub const COVARIANCE_MARGIN: f64 = 0.1;
/// Relative change of the density prior's scale below which a reading is not read again at its own temperature.
pub const PRIOR_SCALE_TOLERANCE: f64 = 1e-5;
/// A fitted density more than this many prior sd from its prior's centre is named as pulled.
pub const PULL_WARNING: f64 = 3.0;
/// Energies in eV over which the pulse's laws hold.
pub const PULSE_SPAN_EV: (f64, f64) = (1.0, 2400.0);
/// Relative difference within which two components of a principal axis count as equal in size.
const TIE: f64 = 1e-8;
/// Largest difference of two mirrored instrument covariances, over the product of their quantities' sd.
pub const COVARIANCE_ASYMMETRY: f64 = 1e-8;
/// A share below zero by more than this many `n ε` of the largest of `n` is negative, not rounded: 2 for the correlation's entries, 14 for the solver.
pub const SHARE_ROUNDING: f64 = 16.0;

/// The six numbers of the instrument a reading holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instrument {
    /// Timing offset in µs.
    pub t0_us: f64,
    /// Flight path in m.
    pub flight_path_m: f64,
    /// The pulse's `α₀` in 1/(µs·√eV).
    pub alpha0: f64,
    /// The pulse's `β₀` in 1/(µs·√eV).
    pub beta0: f64,
    /// The pulse's storage fraction `R`.
    pub r: f64,
    /// The square of the pulse's triangle FWHM in µs².
    pub fwhm_squared_us2: f64,
}

impl Instrument {
    /// The field a covariance calls `name`.
    fn field(name: &str) -> Result<fn(&mut Self) -> &mut f64, PipelineError> {
        Ok(match name {
            "t0_us" => |held| &mut held.t0_us,
            "flight_path_m" => |held| &mut held.flight_path_m,
            "alpha0" => |held| &mut held.alpha0,
            "beta0" => |held| &mut held.beta0,
            "r" => |held| &mut held.r,
            "fwhm_squared_us2" => |held| &mut held.fwhm_squared_us2,
            other => {
                return Err(invalid(format!(
                    "the instrument covariance names {other}, which a reading does not hold"
                )));
            }
        })
    }

    fn quantity(&mut self, name: &str) -> Result<&mut f64, PipelineError> {
        Ok(Self::field(name)?(self))
    }

    /// Whether the numbers are finite and lie inside the pulse's and the flight path's domains.
    fn valid(&self) -> bool {
        let Instrument {
            t0_us,
            flight_path_m,
            alpha0,
            beta0,
            r,
            fwhm_squared_us2,
        } = *self;
        [t0_us, flight_path_m, alpha0, beta0, r, fwhm_squared_us2]
            .iter()
            .all(|number| number.is_finite())
            && self.flight_path_m > 0.0
            && self.alpha0 >= 1e-9
            && self.beta0 >= 1e-9
            && (0.0..=1.0).contains(&self.r)
            && self.fwhm_squared_us2 >= 0.0
    }

    fn calibration(&self) -> Calibration {
        let known = Value::Known;
        Calibration {
            t0_us: known(self.t0_us),
            flight_path_m: known(self.flight_path_m),
            pulse: pulse(
                known(self.alpha0),
                known(self.beta0),
                known(self.r),
                known(self.fwhm_squared_us2),
            ),
        }
    }
}

/// The pulse of `α₀`, `β₀`, `R` and `h²`, with `α₁` and `β₁` held at 0 and both exponents at 1/2.
pub(super) fn pulse(alpha0: Value, beta0: Value, r: Value, fwhm_squared_us2: Value) -> Pulse {
    let known = Value::Known;
    Pulse {
        alpha: [alpha0, known(0.0)],
        beta: [beta0, known(0.0)],
        exponents: [known(0.5); 2],
        r,
        fwhm_squared_us2,
        r_high: None,
        detector_tail: None,
        energy_span_ev: PULSE_SPAN_EV,
        n_tau: 600,
        line_span_ev: None,
        prior: None,
    }
}

/// The pair's bins of `window` as one region of `material`, its normalization fitted from 1.
pub(super) fn measurement(pair: &Pooled, window: &Range<usize>, material: Material) -> Measurement {
    let part = |values: &Vec<f64>| values[window.clone()].to_vec();
    Measurement {
        time_edges_us: pair.time_edges_us[window.start..=window.end].to_vec(),
        charge_ratio: pair.charge_ratio,
        normalization: Value::Fitted(1.0),
        time_background: NO_TIME_BACKGROUND,
        room_background: None,
        spread: None,
        environment_scatter: None,
        filter: None,
        regions: vec![Region {
            first_hit: [None, None],
            open_counts: part(&pair.open_counts),
            sample_counts: part(&pair.sample_counts),
            open_live: pair.open_live.as_ref().map(part),
            sample_live: pair.sample_live.as_ref().map(part),
            background: [Value::Known(0.0); 5],
            pixels: pair.pixels,
            gamma_transmission: Value::Known(1.0),
            capture_gammas: Value::Known(0.0),
            in_scatter: Value::Known(0.0),
            timing_offset_us: Value::Known(0.0),
            material: Some(material),
        }],
    }
}

/// A calibrated instrument and its foil, as a reading holds them.
#[derive(Debug, Clone)]
pub struct HeldInstrument {
    /// The instrument's numbers.
    pub instrument: Instrument,
    /// The reference temperature in K: where the fitted temperature starts, and the first prior temperature.
    pub temperature_k: f64,
    /// The foil's isotopes.
    pub isotopes: Vec<FoilIsotope>,
    /// The phonon spectrum the foil's nuclei vibrate with; `None` for the free gas.
    pub lattice: Option<PhononSpectrum>,
    /// The library of the isotopes' resonance data; messages give its short name.
    pub library: EndfLibrary,
    /// Relative sd of each density's prior.
    pub density_sd: f64,
    /// Neutron energy in eV below which the reading's bins lie.
    pub read_upper_energy_ev: f64,
    /// Flight path in m that places the reading's window.
    pub window_flight_path_m: f64,
    /// Why the calibration does not fix the instrument; `None` when it does.
    pub unusable: Option<String>,
}

/// An isotope's evaluation for its File 32.
#[derive(Debug, Clone, PartialEq)]
pub enum Evaluation {
    /// The evaluation file's text.
    Text(String),
    /// Why no evaluation file could be named.
    Unreadable(String),
}

/// The calibration fit's covariance of the instrument quantities it fitted.
#[derive(Debug, Clone, PartialEq)]
pub struct InstrumentCovariance {
    /// The quantities, by their [`Instrument`] field names.
    pub names: Vec<String>,
    /// Their covariance, row by row.
    pub covariance: Vec<f64>,
}

impl InstrumentCovariance {
    /// The sd of each quantity, of a covariance a reading can propagate.
    ///
    /// # Errors
    /// [`PipelineError::InvalidParameter`] if a number is missing or not finite, a name is no
    /// [`Instrument`] field or is given twice, a variance is not positive, or two mirrored
    /// numbers differ by more than [`COVARIANCE_ASYMMETRY`] times their quantities' sd.
    fn sds(&self) -> Result<Vec<f64>, PipelineError> {
        let (names, n) = (&self.names, self.names.len());
        if self.covariance.len() != n * n {
            return Err(invalid(format!(
                "the instrument covariance holds {} numbers for {n} quantities",
                self.covariance.len()
            )));
        }
        let at = |i: usize, j: usize| self.covariance[i * n + j];
        let variances: Vec<f64> = (0..n).map(|i| at(i, i)).collect();
        let positive = |v: &f64| v.partial_cmp(&0.0) == Some(std::cmp::Ordering::Greater);
        if !variances.iter().all(positive) {
            return Err(invalid(format!(
                "the calibration's instrument covariance has a non-positive variance: {}",
                named(names, &variances)
            )));
        }
        for (i, name) in names.iter().enumerate() {
            Instrument::field(name)?;
            if names[..i].contains(name) {
                return Err(invalid(format!(
                    "the instrument covariance names {name} twice"
                )));
            }
        }
        let scale: Vec<f64> = variances.iter().map(|variance| variance.sqrt()).collect();
        for (i, j) in (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))) {
            let (below, above) = (at(i, j), at(j, i));
            let held = format!(
                "{} with {} holds {} and {}",
                names[i],
                names[j],
                plain(below),
                plain(above)
            );
            if !(below.is_finite() && above.is_finite()) {
                return Err(invalid(format!(
                    "the instrument covariance holds a number that is not finite: {held}"
                )));
            }
            if (below - above).abs() > COVARIANCE_ASYMMETRY * scale[i] * scale[j] {
                return Err(invalid(format!(
                    "the instrument covariance is not symmetric: {held}"
                )));
            }
        }
        Ok(scale)
    }
}

/// The calibration at a nearby flight path, with the flight path's sd in m.
#[derive(Debug, Clone, PartialEq)]
pub struct Nearby {
    /// The instrument's numbers at the nearby flight path.
    pub instrument: Instrument,
    /// Why the nearby calibration does not fix the instrument; `None` when it does.
    pub unusable: Option<String>,
    /// The sd of the calibrated flight path in m.
    pub flight_path_sd_m: f64,
}

/// A foil's temperature read with a calibrated instrument held.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    /// Whether the fit converged.
    pub converged: bool,
    /// The rule that ended the fit unconverged.
    pub unconverged: Option<String>,
    /// The foil's temperature in K.
    pub temperature_k: f64,
    /// The temperature's sd in K with every share it carries; NaN where the fit gives none.
    pub sigma_k: f64,
    /// Fitted quantities that ended on a bound.
    pub on_bound: Vec<String>,
    /// Fitted areal density of each isotope in atoms/barn.
    pub densities: Vec<f64>,
    /// Each fitted density less its prior's centre, in prior sd.
    pub density_pulls: Vec<f64>,
    /// Isotopes whose density lies more than [`PULL_WARNING`] prior sd from the centre.
    pub pulled: Vec<String>,
    /// The fitted normalization.
    pub normalization: f64,
    /// The fit's deviance.
    pub deviance: f64,
    /// Overdispersion of the open-beam and sample counts.
    pub overdispersion: [Option<f64>; 2],
    /// Time bins fitted.
    pub bins: usize,
    /// The pixels pooled, where a reading from raw runs found them; `None` for pooled counts, a given region, and a calibration's reference reading, whose region is `FoilCalibration::region`.
    pub region: Option<FoilRegion>,
    /// The found region's shift in (row, column) from the calibration's found region; `None` unless both were found.
    pub region_shift: Option<(f64, f64)>,
    /// Chunk loaded of the sample run and of the open-beam run.
    pub chunks: Option<(String, String)>,
    /// Open-beam counts the fit predicts per fitted bin.
    pub predicted_open: Option<Vec<f64>>,
    /// Sample counts the fit predicts per fitted bin.
    pub predicted_sample: Option<Vec<f64>>,
    /// The temperature's sd in K from the counts alone; NaN where the fit gives none.
    pub sigma_fit_k: f64,
    /// The temperature's sd in K from the flight path's sd.
    pub sigma_flight_path_k: Option<f64>,
    /// The temperature's change per m of flight path, in K/m.
    pub slope_k_per_m: Option<f64>,
    /// The temperature's sd in K from the resonance-parameter covariance.
    pub sigma_nuclear_k: Option<f64>,
    /// Whether every isotope's File 32 covariance was carried into the fit.
    pub nuclear_data_included: bool,
    /// Why a File 32 did not enter the sd.
    pub nuclear_data_note: Option<String>,
    /// Scale of the density priors' centres over the stated densities.
    pub density_prior_scale: f64,
    /// Temperature in K the density priors were expanded to; `None` without an expansion law.
    pub density_prior_temperature_k: Option<f64>,
    /// The temperature's sd in K from the calibration fit's instrument covariance.
    pub sigma_instrument_k: Option<f64>,
}

/// What a reading takes from a counts fit.
#[derive(Debug, Clone)]
pub(crate) struct Fitted {
    converged: bool,
    unconverged: Option<String>,
    covariance: Option<FlatMatrix>,
    nuclear_covariance: Option<FlatMatrix>,
    on_bound: Vec<bool>,
    normalization: f64,
    deviance: f64,
    densities: Vec<f64>,
    temperature_k: f64,
    overdispersion: [Option<f64>; 2],
    predicted: [Vec<f64>; 2],
}

impl From<CountsFit> for Fitted {
    fn from(mut fit: CountsFit) -> Self {
        let region = fit.regions.swap_remove(0);
        Self {
            converged: fit.converged,
            unconverged: fit.unconverged,
            covariance: fit.covariance,
            nuclear_covariance: fit.nuclear_covariance,
            on_bound: fit.on_bound,
            normalization: fit.normalization,
            deviance: fit.deviance,
            densities: region.densities,
            temperature_k: region.temperature_k.unwrap_or(f64::NAN),
            overdispersion: region.overdispersion,
            predicted: region.predicted,
        }
    }
}

/// Each carried File 32 covariance with its isotope's index.
type Carried = Vec<(usize, ResonanceCovariance)>;

type Fit<'a> = &'a dyn Fn(&Measurement, &Calibration) -> Result<Fitted, PipelineError>;

/// Called with a reading's central read before the reads for the sd's other shares; its error ends the reading.
pub type Central<'a> = &'a (dyn Fn(&Reading) -> Result<(), PipelineError> + Sync);

fn counts_fit(
    measurement: &Measurement,
    calibration: &Calibration,
) -> Result<Fitted, PipelineError> {
    fit_counts(measurement, calibration).map(Fitted::from)
}

pub(super) fn invalid(message: impl Into<String>) -> PipelineError {
    PipelineError::InvalidParameter(message.into())
}

/// A refusal's own text.
pub(super) fn bare(error: PipelineError) -> String {
    match error {
        PipelineError::InvalidParameter(text) | PipelineError::ShapeMismatch(text) => text,
        other => other.to_string(),
    }
}

/// Each name with its value, as `{'name': value, …}`.
fn named(names: &[String], values: &[f64]) -> String {
    let pairs: Vec<String> = names
        .iter()
        .zip(values)
        .map(|(name, value)| format!("'{name}': {}", plain(*value)))
        .collect();
    format!("{{{}}}", pairs.join(", "))
}

/// The bins of `pair` wholly below `upper_energy_ev` at `flight_path_m`.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] if the time edges are not finite and increasing, an
/// array does not hold one value per bin, the energy or flight path is not positive and
/// finite, or fewer than [`MIN_BINS`] bins lie below the energy.
pub fn window(
    pair: &Pooled,
    upper_energy_ev: f64,
    flight_path_m: f64,
) -> Result<Range<usize>, PipelineError> {
    let edges = &pair.time_edges_us;
    if edges.len() < 2
        || edges.iter().any(|t| !t.is_finite())
        || edges.windows(2).any(|w| w[1] - w[0] <= 0.0)
    {
        return Err(invalid("the time edges must be finite and increasing"));
    }
    let bins = edges.len() - 1;
    for (name, len) in [
        ("open_counts", Some(pair.open_counts.len())),
        ("sample_counts", Some(pair.sample_counts.len())),
        ("open_live", pair.open_live.as_ref().map(Vec::len)),
        ("sample_live", pair.sample_live.as_ref().map(Vec::len)),
    ] {
        if len.is_some_and(|len| len != bins) {
            return Err(invalid(format!(
                "{name} has shape ({},) and the edges make {bins} bins",
                len.unwrap_or_default()
            )));
        }
    }
    for (name, value) in [
        ("energy_ev", upper_energy_ev),
        ("flight_path_m", flight_path_m),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(format!(
                "{name} must be positive and finite, got {value}"
            )));
        }
    }
    let cut = energy_to_tof(upper_energy_ev, flight_path_m);
    let first = edges[..bins].partition_point(|&edge| edge < cut);
    if bins - first < MIN_BINS {
        return Err(invalid(format!(
            "{} time bins lie below {} eV at {} m; a fit needs {MIN_BINS}",
            bins - first,
            general(upper_energy_ev, 6),
            general(flight_path_m, 6)
        )));
    }
    Ok(first..bins)
}

/// Each isotope's File 32 covariance over `window_ev`, and why any is left out.
fn nuclear_data(
    held: &HeldInstrument,
    evaluations: &[Evaluation],
    window_ev: (f64, f64),
) -> Result<(Carried, Option<String>), PipelineError> {
    if evaluations.len() != held.isotopes.len() {
        return Err(invalid(format!(
            "{} evaluations for {} isotopes",
            evaluations.len(),
            held.isotopes.len()
        )));
    }
    let library = held.library.name();
    let (mut carried, mut missing) = (Vec::new(), Vec::new());
    for (index, (isotope, evaluation)) in held.isotopes.iter().zip(evaluations).enumerate() {
        let name = &isotope.name;
        let parsed = match evaluation {
            Evaluation::Text(text) => {
                parse_resonance_covariance(text, &isotope.data, window_ev.0..=window_ev.1)
                    .map_err(|error| error.to_string())
            }
            Evaluation::Unreadable(reason) => Err(reason.clone()),
        };
        match parsed {
            Ok(Some(covariance)) => carried.push((index, covariance)),
            Ok(None) => missing.push(format!(
                "{name}: the {library} evaluation has no resonance-parameter covariance \
                 (File 32) in {}-{} eV",
                general(window_ev.0, 4),
                general(window_ev.1, 4)
            )),
            Err(error) => missing.push(format!(
                "{name}: the {library} File 32 is not one the fit can use ({error})"
            )),
        }
    }
    let note = (!missing.is_empty()).then(|| missing.join("; "));
    Ok((carried, note))
}

/// Refuses a held instrument whose calibration does not fix it.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] with why the calibration does not.
pub fn fixed(held: &HeldInstrument) -> Result<(), PipelineError> {
    usable(held.unusable.as_deref())
}

/// Refuses a calibration that names why it does not fix the instrument.
fn usable(unusable: Option<&str>) -> Result<(), PipelineError> {
    match unusable {
        Some(reason) => Err(invalid(format!(
            "the calibration does not fix the instrument:{reason}"
        ))),
        None => Ok(()),
    }
}

/// Refuses a pair the held instrument cannot read, by the checks a reading makes before its fit.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] if the instrument is not fixed or the window holds too
/// few bins. A refusal of the window's energy grid passes through.
pub fn readable(held: &HeldInstrument, pair: &Pooled) -> Result<(), PipelineError> {
    fixed(held)?;
    let window = window(pair, held.read_upper_energy_ev, held.window_flight_path_m)?;
    let edges = &pair.time_edges_us[window.start..=window.end];
    grid_energy_span_ev(edges, &held.instrument.calibration()).map(|_| ())
}

/// One fit of the pair with `instrument` held and the density priors expanded to `prior_k`.
fn read(
    held: &HeldInstrument,
    instrument: &Instrument,
    pair: &Pooled,
    evaluations: Option<&[Evaluation]>,
    prior_k: Option<f64>,
    fit: Fit<'_>,
) -> Result<Reading, PipelineError> {
    fixed(held)?;
    let window = window(pair, held.read_upper_energy_ev, held.window_flight_path_m)?;
    let names: Vec<&str> = held.isotopes.iter().map(|i| i.name.as_str()).collect();
    let prior_temperature = prior_k.unwrap_or(held.temperature_k);
    let expanded = density_scale(&names, prior_temperature);
    let scale = expanded.unwrap_or(1.0);
    let centres: Vec<f64> = held
        .isotopes
        .iter()
        .map(|isotope| scale * isotope.stated_density)
        .collect();
    let calibration = instrument.calibration();
    let edges = pair.time_edges_us[window.start..=window.end].to_vec();
    let (carried, note) = match evaluations {
        Some(evaluations) => {
            let (lowest, highest) = grid_energy_span_ev(&edges, &calibration)?;
            let window_ev = (
                (1.0 - COVARIANCE_MARGIN) * lowest,
                (1.0 + COVARIANCE_MARGIN) * highest,
            );
            nuclear_data(held, evaluations, window_ev)?
        }
        None => (
            Vec::new(),
            Some("the reading was made without the resonance-parameter covariance".to_string()),
        ),
    };
    let has_file_32 = !carried.is_empty();
    let solid = Material {
        isotopes: held
            .isotopes
            .iter()
            .zip(&centres)
            .map(|(isotope, &n)| {
                let prior = Value::Measured {
                    value: n,
                    sd: held.density_sd * n,
                };
                (isotope.data.clone(), prior)
            })
            .collect(),
        temperature_k: Value::Fitted(held.temperature_k),
        thickness_variance: Value::Known(0.0),
        library: held.library,
        excluded_ranges: Vec::new(),
        covariances: carried,
        lattice: held.lattice.clone(),
    };
    let measurement = measurement(pair, &window, solid);
    let fitted = fit(&measurement, &calibration)?;

    // The fit orders its quantities: each density, the temperature, the normalization.
    let at = names.len();
    let quantities: Vec<String> = names
        .iter()
        .map(|name| format!("density[{name}]"))
        .chain(["temperature_k".to_string(), "normalization".to_string()])
        .collect();
    let square = |matrix: &FlatMatrix| (matrix.nrows, matrix.ncols) == (at + 2, at + 2);
    if fitted.on_bound.len() != at + 2
        || !fitted.covariance.as_ref().is_none_or(square)
        || !fitted.nuclear_covariance.as_ref().is_none_or(square)
    {
        return Err(invalid(format!(
            "the fit holds {} fitted quantities and the reading names {}",
            fitted.on_bound.len(),
            at + 2
        )));
    }
    let on_bound: Vec<String> = quantities
        .iter()
        .zip(&fitted.on_bound)
        .filter(|&(_, &flag)| flag)
        .map(|(name, _)| name.clone())
        .collect();
    let sigma = fitted
        .covariance
        .as_ref()
        .map(|covariance| covariance.get(at, at))
        .filter(|variance| variance.is_finite() && *variance > 0.0)
        .map(f64::sqrt);
    let temperature_k = fitted.temperature_k;
    // The covariance is the counts' covariance plus the File 32 term, under the same bounds.
    let (mut sigma_counts, mut sigma_nuclear) = (sigma, None);
    if let (true, Some(sigma), Some(nuclear)) = (has_file_32, sigma, &fitted.nuclear_covariance) {
        let added = nuclear.get(at, at);
        if added.is_finite() && added >= 0.0 {
            sigma_nuclear = Some(added.sqrt());
            sigma_counts = Some((sigma * sigma - added).max(0.0).sqrt());
        }
    }
    if fitted.converged && (sigma.is_none() || fitted.on_bound[at]) {
        let bounds = if on_bound.is_empty() {
            String::new()
        } else {
            format!("; on a bound: {}", on_bound.join(", "))
        };
        return Err(invalid(format!(
            "the fit converged at {temperature_k:.2} K and gives the temperature no standard \
             deviation{bounds}"
        )));
    }
    let density_pulls: Vec<f64> = fitted
        .densities
        .iter()
        .zip(&centres)
        .map(|(density, centre)| (density - centre) / (held.density_sd * centre))
        .collect();
    let pulled = names
        .iter()
        .zip(&density_pulls)
        .filter(|(_, pull)| pull.abs() > PULL_WARNING)
        .map(|(name, _)| name.to_string())
        .collect();
    let [predicted_open, predicted_sample] = fitted.predicted;
    Ok(Reading {
        converged: fitted.converged,
        unconverged: fitted.unconverged,
        temperature_k,
        sigma_k: sigma.unwrap_or(f64::NAN),
        on_bound,
        densities: fitted.densities,
        density_pulls,
        pulled,
        normalization: fitted.normalization,
        deviance: fitted.deviance,
        overdispersion: fitted.overdispersion,
        bins: window.len(),
        region: None,
        region_shift: None,
        chunks: pair.chunks.clone(),
        predicted_open: Some(predicted_open),
        predicted_sample: Some(predicted_sample),
        sigma_fit_k: sigma_counts.unwrap_or(f64::NAN),
        sigma_flight_path_k: None,
        slope_k_per_m: None,
        sigma_nuclear_k: sigma_nuclear,
        nuclear_data_included: has_file_32 && note.is_none(),
        nuclear_data_note: note,
        density_prior_scale: scale,
        density_prior_temperature_k: expanded.map(|_| prior_temperature),
        sigma_instrument_k: None,
    })
}

/// A reading whose density priors are expanded to its own temperature.
fn settled(
    held: &HeldInstrument,
    pair: &Pooled,
    evaluations: Option<&[Evaluation]>,
    fit: Fit<'_>,
) -> Result<Reading, PipelineError> {
    let reading = read(held, &held.instrument, pair, evaluations, None, fit)?;
    if reading.converged && reading.density_prior_temperature_k.is_some() {
        let names: Vec<&str> = held.isotopes.iter().map(|i| i.name.as_str()).collect();
        let moved = density_scale(&names, reading.temperature_k).is_some_and(|again| {
            (again / reading.density_prior_scale - 1.0).abs() > PRIOR_SCALE_TOLERANCE
        });
        if moved {
            let prior_k = Some(reading.temperature_k);
            return read(held, &held.instrument, pair, evaluations, prior_k, fit);
        }
    }
    Ok(reading)
}

/// The instrument moved by `step`, or by its opposite, halved until one lies inside the domains.
///
/// Returns the moved instrument and the fraction of `step` taken.
fn shifted(
    instrument: &Instrument,
    names: &[String],
    step: &[f64],
) -> Result<(Instrument, f64), PipelineError> {
    let mut fraction = 1.0;
    for _ in 0..31 {
        for sign in [1.0, -1.0] {
            let mut moved = *instrument;
            for (name, change) in names.iter().zip(step) {
                *moved.quantity(name)? += sign * fraction * change;
            }
            if moved.valid() {
                return Ok((moved, fraction));
            }
        }
        fraction /= 2.0;
    }
    Err(invalid(format!(
        "no shift along an instrument covariance axis stays inside the pulse's domains: {}",
        named(names, step)
    )))
}

/// The reading's sd in K from the calibration fit's instrument covariance, linearly propagated.
///
/// The pair is read again one sd along each principal axis of the covariance in sd units;
/// the squared changes of the temperature sum to its variance. An axis is signed so that
/// the first component within [`TIE`] of its largest in size is positive. An axis whose
/// share is below zero within [`SHARE_ROUNDING`] is left out; one further below is refused.
fn instrument_sd(
    held: &HeldInstrument,
    pair: &Pooled,
    covariance: &InstrumentCovariance,
    temperature_k: f64,
    prior_k: Option<f64>,
    fit: Fit<'_>,
) -> Result<Option<f64>, PipelineError> {
    let n = covariance.names.len();
    if n == 0 {
        return Ok(None);
    }
    let scale = covariance.sds()?;
    let at = |i: usize, j: usize| covariance.covariance[i * n + j];
    let correlation = Mat::from_fn(n, n, |i, j| at(i, j) / (scale[i] * scale[j]));
    let eigen = correlation
        .self_adjoint_eigen(Side::Lower)
        .map_err(|error| {
            invalid(format!(
                "the instrument covariance has no principal axes: {error:?}"
            ))
        })?;
    let (shares, axes) = (eigen.S().column_vector(), eigen.U());
    if let Some(share) = (0..n).map(|k| shares[k]).find(|share| !share.is_finite()) {
        return Err(invalid(format!(
            "the instrument covariance has no principal axes: one holds a share of {}",
            plain(share)
        )));
    }
    let largest = (0..n).map(|k| shares[k]).fold(0.0_f64, f64::max);
    let rounding = SHARE_ROUNDING * n as f64 * f64::EPSILON * largest;
    if let Some(share) = (0..n).map(|k| shares[k]).find(|share| *share < -rounding) {
        return Err(invalid(format!(
            "the instrument covariance of {} has a principal axis with a negative share of the \
             variance: {}",
            covariance.names.join(", "),
            plain(share)
        )));
    }
    let mut total = 0.0;
    for k in 0..n {
        let share = shares[k];
        if share <= 0.0 {
            continue;
        }
        let axis: Vec<f64> = (0..n).map(|i| axes[(i, k)]).collect();
        // A component within TIE of the largest counts as tied with it; the first such sets the sign.
        let most = axis.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        let largest = axis
            .iter()
            .find(|v| v.abs() >= (1.0 - TIE) * most)
            .copied()
            .unwrap_or(1.0);
        let sign = if largest < 0.0 { -1.0 } else { 1.0 };
        let step: Vec<f64> = (0..n)
            .map(|i| scale[i] * (sign * axis[i]) * share.sqrt())
            .collect();
        let (instrument, fraction) = shifted(&held.instrument, &covariance.names, &step)?;
        let other = read(held, &instrument, pair, None, prior_k, fit).map_err(|error| {
            invalid(format!(
                "the reading at a shifted instrument failed: {}",
                bare(error)
            ))
        })?;
        if !other.converged {
            return Err(invalid(format!(
                "the reading at a shifted instrument did not converge ({})",
                other.unconverged.as_deref().unwrap_or("None")
            )));
        }
        let change = (other.temperature_k - temperature_k) / fraction;
        total += change * change;
    }
    Ok(Some(total.sqrt()))
}

fn read_pooled_with(
    held: &HeldInstrument,
    pair: &Pooled,
    evaluations: &[Evaluation],
    covariance: Option<&InstrumentCovariance>,
    nearby: Option<&Nearby>,
    central: Option<Central<'_>>,
    fit: Fit<'_>,
) -> Result<Reading, PipelineError> {
    let reading = settled(held, pair, Some(evaluations), fit)?;
    if let Some(tell) = central {
        tell(&reading)?;
    }
    if !reading.converged {
        return Ok(reading);
    }
    let prior_k = reading.density_prior_temperature_k;
    let from_instrument = match covariance {
        Some(covariance) => {
            instrument_sd(held, pair, covariance, reading.temperature_k, prior_k, fit)?
        }
        None => None,
    };
    let (mut from_length, mut slope) = (None, None);
    if let Some(nearby) = nearby {
        let there = &nearby.instrument;
        if there.flight_path_m == held.instrument.flight_path_m {
            return Err(invalid(
                "the nearby flight path is the calibrated one, so it gives no slope",
            ));
        }
        let sd_m = nearby.flight_path_sd_m;
        if !(sd_m.is_finite() && sd_m >= 0.0) {
            return Err(invalid(format!(
                "the flight path's sd must be finite and not negative, got {}",
                plain(sd_m)
            )));
        }
        let other = usable(nearby.unusable.as_deref())
            .and_then(|()| read(held, there, pair, None, prior_k, fit))
            .map_err(|error| {
                invalid(format!(
                    "the reading at the nearby flight path failed: {}",
                    bare(error)
                ))
            })?;
        if !other.converged {
            return Err(invalid(format!(
                "the reading at the nearby flight path did not converge ({})",
                other.unconverged.as_deref().unwrap_or("None")
            )));
        }
        let per_m = (other.temperature_k - reading.temperature_k)
            / (there.flight_path_m - held.instrument.flight_path_m);
        slope = Some(per_m);
        from_length = Some(per_m.abs() * nearby.flight_path_sd_m);
    }
    if from_instrument.is_none() && from_length.is_none() {
        return Ok(reading);
    }
    let shares = [
        reading.sigma_fit_k,
        reading.sigma_nuclear_k.unwrap_or(0.0),
        from_length.unwrap_or(0.0),
        from_instrument.unwrap_or(0.0),
    ];
    Ok(Reading {
        sigma_k: shares.iter().map(|share| share * share).sum::<f64>().sqrt(),
        sigma_flight_path_k: from_length,
        slope_k_per_m: slope,
        sigma_instrument_k: from_instrument,
        ..reading
    })
}

/// Reads a foil's temperature from pooled counts with the calibrated instrument held.
///
/// The temperature, the normalization and each isotope's density are fitted. The
/// instrument covariance enters the sd through one more read per principal axis, and the
/// flight path's sd through a read at the nearby flight path.
///
/// # Arguments
/// * `held` — The calibrated instrument and its foil.
/// * `pair` — Counts of the foil's region in the sample pair.
/// * `evaluations` — Each isotope's evaluation, for its File 32.
/// * `covariance` — The calibration fit's instrument covariance; `None` for none.
/// * `nearby` — The instrument of the calibration at a nearby flight path, read with `held`'s foil; `None` for none.
/// * `central` — Given the central read before the reads for the sd's other shares; `None` for no call.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] if the instrument is not fixed, the window holds too
/// few bins, a fit gives the temperature no sd, `covariance` is not finite, positive in its
/// variances and symmetric within [`COVARIANCE_ASYMMETRY`], names a quantity twice or one
/// that is no [`Instrument`] field, or has a principal axis whose share is negative beyond
/// [`SHARE_ROUNDING`], or a read at a shifted or nearby instrument fails. The central
/// read's grid and fit errors, and an error of `central`, pass through.
pub fn read_pooled(
    held: &HeldInstrument,
    pair: &Pooled,
    evaluations: &[Evaluation],
    covariance: Option<&InstrumentCovariance>,
    nearby: Option<&Nearby>,
    central: Option<Central<'_>>,
) -> Result<Reading, PipelineError> {
    let fit = &counts_fit;
    read_pooled_with(held, pair, evaluations, covariance, nearby, central, fit)
}

/// `fit`, refused once `cancel` is set.
fn unless<'a>(
    cancel: Option<&'a AtomicBool>,
    fit: Fit<'a>,
) -> impl Fn(&Measurement, &Calibration) -> Result<Fitted, PipelineError> + 'a {
    move |measurement, calibration| match cancel {
        Some(flag) if flag.load(Ordering::Relaxed) => Err(PipelineError::Cancelled),
        _ => fit(measurement, calibration),
    }
}

/// Reads a foil's temperature with its density priors expanded to that temperature.
///
/// The pair is read with the priors at the reference temperature, and read once more at the
/// reading's own temperature when that moves their scale by more than
/// [`PRIOR_SCALE_TOLERANCE`]. `evaluations` of `None` leaves the File 32 covariances out.
///
/// # Errors
/// As [`read_pooled`]'s, for one reading; [`PipelineError::Cancelled`] if `cancel` is set
/// when a fit would start.
pub fn settled_read(
    held: &HeldInstrument,
    pair: &Pooled,
    evaluations: Option<&[Evaluation]>,
    cancel: Option<&AtomicBool>,
) -> Result<Reading, PipelineError> {
    settled(held, pair, evaluations, &unless(cancel, &counts_fit))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::atomic::AtomicUsize;

    use nereids_endf::parser::parse_endf_file2;
    use nereids_endf::resonance::test_support::synthetic_isotope;

    use super::*;

    const INSTRUMENT: Instrument = Instrument {
        t0_us: 1.0,
        flight_path_m: 25.0,
        alpha0: 0.7,
        beta0: 0.05,
        r: 0.5,
        fwhm_squared_us2: 0.3,
    };

    fn pair() -> Pooled {
        Pooled {
            time_edges_us: (0..=400).map(|k| 120.0 + f64::from(k)).collect(),
            open_counts: vec![1000.0; 400],
            sample_counts: vec![900.0; 400],
            charge_ratio: 1.0,
            pixels: 100.0,
            open_live: None,
            sample_live: None,
            chunks: Some(("118".into(), "7".into())),
        }
    }

    fn held(name: &str) -> HeldInstrument {
        HeldInstrument {
            instrument: INSTRUMENT,
            temperature_k: 300.0,
            isotopes: vec![FoilIsotope {
                name: name.into(),
                data: synthetic_isotope(73, 181, 10.0, 0.01, 0.05),
                stated_density: 7.0e-4,
            }],
            lattice: None,
            library: EndfLibrary::Jendl5,
            density_sd: 0.05,
            read_upper_energy_ev: 200.0,
            window_flight_path_m: 25.0,
            unusable: None,
        }
    }

    /// A fit that converged at `temperature_k` with a temperature sd of 2 K.
    fn fit_at(measurement: &Measurement, temperature_k: f64) -> Fitted {
        let bins = measurement.regions[0].open_counts.len();
        let mut covariance = FlatMatrix::zeros(3, 3);
        for (k, variance) in [1e-12, 4.0, 1e-8].into_iter().enumerate() {
            *covariance.get_mut(k, k) = variance;
        }
        Fitted {
            converged: true,
            unconverged: None,
            covariance: Some(covariance),
            nuclear_covariance: None,
            on_bound: vec![false; 3],
            normalization: 0.98,
            deviance: 390.0,
            densities: vec![7.1e-4],
            temperature_k,
            overdispersion: [Some(1.0), Some(1.1)],
            predicted: [vec![1000.5; bins], vec![900.5; bins]],
        }
    }

    fn known(value: Value) -> f64 {
        match value {
            Value::Known(v) => v,
            other => panic!("{other:?} is not known"),
        }
    }

    fn text(result: Result<Reading, PipelineError>) -> String {
        bare(result.unwrap_err())
    }

    const NO_FILE: [Evaluation; 1] = [Evaluation::Unreadable(String::new())];

    /// A reading that gives its central read to no one.
    fn read_pooled_with(
        held: &HeldInstrument,
        pair: &Pooled,
        evaluations: &[Evaluation],
        covariance: Option<&InstrumentCovariance>,
        nearby: Option<&Nearby>,
        fit: Fit<'_>,
    ) -> Result<Reading, PipelineError> {
        super::read_pooled_with(held, pair, evaluations, covariance, nearby, None, fit)
    }

    #[test]
    fn a_reading_fits_with_the_instrument_held_and_its_priors_at_its_own_temperature() {
        let calls = RefCell::new(Vec::new());
        let fit = |measurement: &Measurement, calibration: &Calibration| {
            calls
                .borrow_mut()
                .push((measurement.clone(), calibration.clone()));
            Ok(fit_at(measurement, 640.0))
        };
        let mut pair = pair();
        pair.open_live = Some((0..400).map(|k| 0.9 - 1e-4 * f64::from(k)).collect());
        pair.sample_live = Some((0..400).map(|k| 0.8 - 1e-4 * f64::from(k)).collect());
        let reading = read_pooled_with(&held("Ta-181"), &pair, &NO_FILE, None, None, &fit).unwrap();
        let first = window(&pair, 200.0, 25.0).unwrap().start;
        assert!(pair.time_edges_us[first] >= energy_to_tof(200.0, 25.0));
        assert!(pair.time_edges_us[first - 1] < energy_to_tof(200.0, 25.0));
        assert_eq!((reading.bins, reading.temperature_k), (400 - first, 640.0));
        assert_eq!((reading.sigma_k, reading.sigma_fit_k), (2.0, 2.0));
        assert!(reading.converged && reading.on_bound.is_empty() && reading.pulled.is_empty());
        assert_eq!(reading.normalization, 0.98);
        assert_eq!(reading.chunks, pair.chunks);
        assert_eq!(
            reading.predicted_sample.as_ref().map(Vec::len),
            Some(reading.bins)
        );
        assert_eq!(
            reading.sigma_flight_path_k.or(reading.sigma_instrument_k),
            None
        );
        // The first fit centres the priors at the reference's 300 K, the second at the reading's 640 K.
        let calls = calls.into_inner();
        assert_eq!(calls.len(), 2);
        for ((measurement, calibration), prior_k) in calls.iter().zip([300.0, 640.0]) {
            let centre = 7.0e-4 * density_scale(&["Ta-181"], prior_k).unwrap();
            let material = measurement.regions[0].material.as_ref().unwrap();
            let prior = Value::Measured {
                value: centre,
                sd: 0.05 * centre,
            };
            assert_eq!(material.isotopes[0].1, prior);
            assert_eq!(material.temperature_k, Value::Fitted(300.0));
            assert!(material.covariances.is_empty());
            assert_eq!(measurement.time_edges_us, pair.time_edges_us[first..]);
            assert_eq!(measurement.normalization, Value::Fitted(1.0));
            let region = &measurement.regions[0];
            assert_eq!(region.open_counts, pair.open_counts[first..]);
            assert_eq!(region.sample_counts, pair.sample_counts[first..]);
            assert_eq!(
                region.open_live.as_deref(),
                pair.open_live.as_ref().map(|live| &live[first..])
            );
            assert_eq!(
                region.sample_live.as_deref(),
                pair.sample_live.as_ref().map(|live| &live[first..])
            );
            let pulse = &calibration.pulse;
            let numbers = [
                calibration.t0_us,
                calibration.flight_path_m,
                pulse.alpha[0],
                pulse.beta[0],
                pulse.r,
                pulse.fwhm_squared_us2,
            ];
            assert_eq!(numbers.map(known), [1.0, 25.0, 0.7, 0.05, 0.5, 0.3]);
        }
        let centre = 7.0e-4 * density_scale(&["Ta-181"], 640.0).unwrap();
        assert_eq!(reading.density_pulls, [(7.1e-4 - centre) / (0.05 * centre)]);
        assert_eq!(reading.density_prior_temperature_k, Some(640.0));
        assert_eq!(
            reading.density_prior_scale,
            density_scale(&["Ta-181"], 640.0).unwrap()
        );

        // A reading 0.2 K from the reference's temperature moves the priors' scale by 3e-6: it is not read again.
        let count = RefCell::new(0);
        let near = |measurement: &Measurement, _: &Calibration| {
            *count.borrow_mut() += 1;
            Ok(fit_at(measurement, 300.2))
        };
        let reading =
            read_pooled_with(&held("Ta-181"), &pair, &NO_FILE, None, None, &near).unwrap();
        assert_eq!(
            (count.take(), reading.density_prior_temperature_k),
            (1, Some(300.0))
        );

        // An element without an expansion law keeps its stated density.
        let reading = read_pooled_with(&held("W-184"), &pair, &NO_FILE, None, None, &near).unwrap();
        assert_eq!((count.take(), reading.density_prior_scale), (1, 1.0));
        assert_eq!(reading.density_prior_temperature_k, None);
        assert_eq!(reading.density_pulls, [(7.1e-4 - 7.0e-4) / (0.05 * 7.0e-4)]);

        // A density 4 prior sd from its centre is named.
        let far = |measurement: &Measurement, _: &Calibration| {
            let mut fitted = fit_at(measurement, 640.0);
            fitted.densities = vec![centre * (1.0 + 4.0 * 0.05)];
            Ok(fitted)
        };
        let reading = read_pooled_with(&held("Ta-181"), &pair, &NO_FILE, None, None, &far).unwrap();
        assert_eq!(reading.pulled, ["Ta-181"]);
        assert!((reading.density_pulls[0] - 4.0).abs() < 1e-9);

        // A settled read cancelled during its first fit does not start the fit at its own temperature.
        let cancel = AtomicBool::new(false);
        let slow = |measurement: &Measurement, _: &Calibration| {
            *count.borrow_mut() += 1;
            cancel.store(true, Ordering::Relaxed);
            Ok(fit_at(measurement, 640.0))
        };
        let stopped = settled(&held("Ta-181"), &pair, None, &unless(Some(&cancel), &slow));
        assert!(matches!(stopped, Err(PipelineError::Cancelled)));
        assert_eq!(count.take(), 1);
    }

    #[test]
    fn a_fit_without_a_temperature_sd_is_refused_and_an_unconverged_one_is_returned() {
        let pair = pair();
        let with = |change: &dyn Fn(&mut Fitted)| {
            let fit = |measurement: &Measurement, _: &Calibration| {
                let mut fitted = fit_at(measurement, 640.0);
                change(&mut fitted);
                Ok(fitted)
            };
            read_pooled_with(&held("W-184"), &pair, &NO_FILE, None, None, &fit)
        };
        for variance in [f64::NAN, 0.0, -1.0] {
            let refused = text(with(&|f| {
                *f.covariance.as_mut().unwrap().get_mut(1, 1) = variance
            }));
            assert_eq!(
                refused,
                "the fit converged at 640.00 K and gives the temperature no standard deviation"
            );
        }
        assert!(text(with(&|f| f.covariance = None)).ends_with("no standard deviation"));
        let on_bound = text(with(&|f| f.on_bound = vec![true, true, false]));
        assert!(
            on_bound.ends_with("deviation; on a bound: density[W-184], temperature_k"),
            "{on_bound}"
        );
        let short = text(with(&|f| f.on_bound = vec![false; 2]));
        assert_eq!(
            short,
            "the fit holds 2 fitted quantities and the reading names 3"
        );

        let unconverged = with(&|f| {
            f.converged = false;
            f.unconverged = Some("the step limit".into());
            f.covariance = None;
        })
        .unwrap();
        assert!(
            !unconverged.converged
                && unconverged.sigma_k.is_nan()
                && unconverged.sigma_fit_k.is_nan()
        );
        assert_eq!(unconverged.unconverged.as_deref(), Some("the step limit"));

        // A calibration that does not fix the instrument is refused before any fit.
        let mut broken = held("Ta-181");
        broken.unusable = Some(" on a bound: r;".into());
        let never = |_: &Measurement, _: &Calibration| panic!("a fit ran");
        assert_eq!(
            text(read_pooled_with(
                &broken, &pair, &NO_FILE, None, None, &never
            )),
            "the calibration does not fix the instrument: on a bound: r;"
        );
        let mut few = held("Ta-181");
        few.read_upper_energy_ev = 5.0;
        let refused = text(read_pooled_with(&few, &pair, &NO_FILE, None, None, &never));
        assert_eq!(
            refused,
            "0 time bins lie below 5 eV at 25 m; a fit needs 100"
        );
    }

    #[test]
    fn a_file_32_enters_the_sd_and_its_absence_is_named() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/endf/Ta-181-file32.endf"
        );
        let file = std::fs::read_to_string(path).unwrap();
        let stripped: String = file
            .lines()
            .filter(|line| line.get(70..72) != Some("32"))
            .flat_map(|line| [line, "\n"])
            .collect();
        let mut held = held("Ta-181");
        held.isotopes[0].data = parse_endf_file2(&file).unwrap();
        held.library = EndfLibrary::EndfB8_1;
        let (carried, note) =
            nuclear_data(&held, &[Evaluation::Text(file.clone())], (10.0, 25.0)).unwrap();
        assert_eq!((carried.len(), carried[0].0, note), (1, 0, None));
        let covariance = &carried[0].1;
        assert_eq!(covariance.covariance.len(), 12 * 12);
        assert!((0..12).all(|k| covariance.covariance[13 * k] > 0.0));
        let (carried, note) =
            nuclear_data(&held, &[Evaluation::Text(stripped)], (10.0, 25.0)).unwrap();
        assert!(carried.is_empty());
        assert_eq!(
            note.as_deref(),
            Some(
                "Ta-181: the endf8.1 evaluation has no resonance-parameter covariance (File 32) in 10-25 eV"
            )
        );
        let unreadable = [Evaluation::Unreadable("MAT number not found".into())];
        let (_, note) = nuclear_data(&held, &unreadable, (10.0, 25.0)).unwrap();
        assert_eq!(
            note.as_deref(),
            Some("Ta-181: the endf8.1 File 32 is not one the fit can use (MAT number not found)")
        );
        assert!(nuclear_data(&held, &[], (10.0, 25.0)).is_err());
        // A foil whose second isotope alone has a File 32 carries it and names the first.
        let mut two = held.clone();
        two.isotopes.insert(0, two.isotopes[0].clone());
        two.isotopes[0].name = "Ta-180".into();
        let both = [unreadable[0].clone(), Evaluation::Text(file.clone())];
        let (carried, note) = nuclear_data(&two, &both, (10.0, 25.0)).unwrap();
        assert_eq!((carried.len(), carried[0].0), (1, 1));
        assert!(
            note.unwrap()
                .starts_with("Ta-180: the endf8.1 File 32 is not one the fit can use")
        );

        // Bins below 22 eV at 25 m span 12 to 22 eV, so the window with its margin lies in 10-25 eV.
        held.read_upper_energy_ev = 22.0;
        let seen = RefCell::new(Vec::new());
        let fit = |measurement: &Measurement, _: &Calibration| {
            let material = measurement.regions[0].material.as_ref().unwrap();
            seen.borrow_mut().push(material.covariances.len());
            let mut fitted = fit_at(measurement, 300.2);
            let mut nuclear = FlatMatrix::zeros(3, 3);
            *nuclear.get_mut(1, 1) = 1.44;
            fitted.nuclear_covariance = Some(nuclear);
            Ok(fitted)
        };
        let evaluations = [Evaluation::Text(file)];
        let reading = read_pooled_with(&held, &pair(), &evaluations, None, None, &fit).unwrap();
        assert_eq!(seen.take(), [1]);
        assert!(reading.nuclear_data_included && reading.nuclear_data_note.is_none());
        assert_eq!(reading.sigma_k, 2.0);
        assert!((reading.sigma_fit_k - 1.6).abs() < 1e-12);
        assert!((reading.sigma_nuclear_k.unwrap() - 1.2).abs() < 1e-12);

        // The window of the File 32 is the grid's energy span with a tenth more on each side.
        let stripped: String = evaluations[0..1]
            .iter()
            .map(|evaluation| match evaluation {
                Evaluation::Text(text) => {
                    text.lines().filter(|line| line.get(70..72) != Some("32"))
                }
                Evaluation::Unreadable(_) => unreachable!(),
            })
            .flat_map(|lines| lines.flat_map(|line| [line, "\n"]))
            .collect();
        let bare_reading = read_pooled_with(
            &held,
            &pair(),
            &[Evaluation::Text(stripped)],
            None,
            None,
            &fit,
        )
        .unwrap();
        let first = window(&pair(), 22.0, 25.0).unwrap().start;
        let span = grid_energy_span_ev(
            &pair().time_edges_us[first..],
            &held.instrument.calibration(),
        )
        .unwrap();
        assert_eq!(
            bare_reading.nuclear_data_note,
            Some(format!(
                "Ta-181: the endf8.1 evaluation has no resonance-parameter covariance (File 32) in {}-{} eV",
                general(0.9 * span.0, 4),
                general(1.1 * span.1, 4)
            ))
        );
        assert!(!bare_reading.nuclear_data_included && bare_reading.sigma_nuclear_k.is_none());
        seen.take();

        // A settled read without evaluations carries no File 32 and says so.
        let reading = settled(&held, &pair(), None, &fit).unwrap();
        assert_eq!((seen.take(), reading.sigma_nuclear_k), (vec![0], None));
        assert_eq!(reading.sigma_fit_k, 2.0);
        assert_eq!(
            reading.nuclear_data_note.as_deref(),
            Some("the reading was made without the resonance-parameter covariance")
        );
    }

    #[test]
    fn the_instrument_covariance_and_the_flight_path_s_sd_enter_the_reading_s_sd() {
        let pair = pair();
        let held = held("W-184");
        // 30 K per µs of t0, 50 K per unit of α₀, 2500 K per m of flight path, 20 K per unit of R.
        let linear = |measurement: &Measurement, calibration: &Calibration| {
            let at = |value: Value, held: f64| known(value) - held;
            let pulse = &calibration.pulse;
            let temperature_k = 640.0
                + 30.0 * at(calibration.t0_us, 1.0)
                + 50.0 * at(pulse.alpha[0], 0.7)
                + 2500.0 * at(calibration.flight_path_m, 25.0)
                + 20.0 * at(pulse.r, 0.5);
            Ok(fit_at(measurement, temperature_k))
        };
        let covariance = InstrumentCovariance {
            names: vec!["t0_us".into(), "alpha0".into()],
            covariance: vec![0.04, 0.01, 0.01, 0.09],
        };
        let expected =
            (30.0 * 30.0 * 0.04 + 2.0 * 30.0 * 50.0 * 0.01 + 50.0 * 50.0 * 0.09_f64).sqrt();
        let reading =
            read_pooled_with(&held, &pair, &NO_FILE, Some(&covariance), None, &linear).unwrap();
        assert_eq!((reading.temperature_k, reading.sigma_fit_k), (640.0, 2.0));
        assert!((reading.sigma_instrument_k.unwrap() / expected - 1.0).abs() < 1e-9);
        assert!((reading.sigma_k / 2.0_f64.hypot(expected) - 1.0).abs() < 1e-9);

        let nearby = Nearby {
            instrument: Instrument {
                flight_path_m: 25.0004,
                ..held.instrument
            },
            unusable: None,
            flight_path_sd_m: 3e-4,
        };
        let reading = read_pooled_with(
            &held,
            &pair,
            &NO_FILE,
            Some(&covariance),
            Some(&nearby),
            &linear,
        )
        .unwrap();
        assert!((reading.slope_k_per_m.unwrap() / 2500.0 - 1.0).abs() < 1e-6);
        let from_length = reading.sigma_flight_path_k.unwrap();
        assert!((from_length / 0.75 - 1.0).abs() < 1e-6);
        let whole = (4.0 + from_length * from_length + expected * expected).sqrt();
        assert!((reading.sigma_k / whole - 1.0).abs() < 1e-9);
        let alone = read_pooled_with(&held, &pair, &NO_FILE, None, Some(&nearby), &linear).unwrap();
        assert!((alone.sigma_k / 2.0_f64.hypot(from_length) - 1.0).abs() < 1e-12);
        assert_eq!(alone.sigma_instrument_k, None);
        // The read at the nearby flight path fits the held foil, from the held temperature.
        let fits = RefCell::new(Vec::new());
        let recorded = |measurement: &Measurement, calibration: &Calibration| {
            let material = measurement.regions[0].material.as_ref().unwrap();
            fits.borrow_mut().push((
                known(calibration.flight_path_m),
                material.isotopes[0].1,
                material.temperature_k,
            ));
            linear(measurement, calibration)
        };
        read_pooled_with(&held, &pair, &NO_FILE, None, Some(&nearby), &recorded).unwrap();
        let prior = Value::Measured {
            value: 7.0e-4,
            sd: 0.05 * 7.0e-4,
        };
        let start = Value::Fitted(300.0);
        assert_eq!(
            fits.into_inner(),
            [(25.0, prior, start), (25.0004, prior, start)]
        );

        // A step that leaves R's domain either way is halved, and the change is scaled back to one sd.
        let seen = RefCell::new(Vec::new());
        let watched = |measurement: &Measurement, calibration: &Calibration| {
            seen.borrow_mut().push(known(calibration.pulse.r));
            linear(measurement, calibration)
        };
        let on_r = InstrumentCovariance {
            names: vec!["r".into()],
            covariance: vec![0.625 * 0.625],
        };
        let reading =
            read_pooled_with(&held, &pair, &NO_FILE, Some(&on_r), None, &watched).unwrap();
        assert_eq!(seen.take(), [0.5, 0.8125]);
        assert!((reading.sigma_instrument_k.unwrap() / (20.0 * 0.625) - 1.0).abs() < 1e-12);
        // The central read is given before the read along the axis, and its error ends the reading there.
        let fits = AtomicUsize::new(0);
        let counted = |measurement: &Measurement, calibration: &Calibration| {
            fits.fetch_add(1, Ordering::Relaxed);
            linear(measurement, calibration)
        };
        for refuse in [false, true] {
            let tell = |central: &Reading| {
                assert_eq!(central.temperature_k, 640.0);
                assert_eq!(fits.load(Ordering::Relaxed), 1);
                if refuse {
                    return Err(invalid("told to stop"));
                }
                Ok(())
            };
            let (central, on_r) = (Some(&tell as Central<'_>), Some(&on_r));
            let told =
                super::read_pooled_with(&held, &pair, &NO_FILE, on_r, None, central, &counted);
            assert_eq!(
                told.map_err(bare).err(),
                refuse.then(|| "told to stop".into())
            );
            assert_eq!(fits.swap(0, Ordering::Relaxed), if refuse { 1 } else { 2 });
        }
        assert_eq!(
            shifted(
                &Instrument {
                    r: 0.9,
                    ..INSTRUMENT
                },
                &on_r.names,
                &[0.3]
            )
            .unwrap()
            .1,
            1.0
        );
        // An instrument outside a domain, or with a number that is not finite, has no shift.
        for outside in [
            Instrument {
                flight_path_m: -1.0,
                ..INSTRUMENT
            },
            Instrument {
                t0_us: f64::NAN,
                ..INSTRUMENT
            },
            Instrument {
                fwhm_squared_us2: f64::INFINITY,
                ..INSTRUMENT
            },
        ] {
            let refused = bare(shifted(&outside, &on_r.names, &[0.1]).unwrap_err());
            assert_eq!(
                refused,
                "no shift along an instrument covariance axis stays inside the pulse's domains: {'r': 0.1}"
            );
        }

        // An axis is signed by its largest component, the first of equal ones: (+, −) and (+, +) here.
        let curved = |measurement: &Measurement, calibration: &Calibration| {
            let (t0, alpha0) = (
                known(calibration.t0_us) - 1.0,
                known(calibration.pulse.alpha[0]) - 0.7,
            );
            Ok(fit_at(
                measurement,
                640.0 + 30.0 * t0 + 50.0 * alpha0 + 100.0 * t0 * t0,
            ))
        };
        let tied = InstrumentCovariance {
            names: vec!["t0_us".into(), "alpha0".into()],
            covariance: vec![0.04, 0.03, 0.03, 0.09],
        };
        let reading = read_pooled_with(&held, &pair, &NO_FILE, Some(&tied), None, &curved).unwrap();
        // Correlation 0.5: shares 0.5 and 1.5 along (1, −1)/√2 and (1, 1)/√2, in sd of 0.2 and 0.3.
        let step = |share: f64, sign: f64| {
            (
                0.2 * (share / 2.0).sqrt(),
                sign * 0.3 * (share / 2.0).sqrt(),
            )
        };
        let change = |(t0, alpha0): (f64, f64)| 30.0 * t0 + 50.0 * alpha0 + 100.0 * t0 * t0;
        let by_rule = (change(step(0.5, -1.0)).powi(2) + change(step(1.5, 1.0)).powi(2)).sqrt();
        assert!((reading.sigma_instrument_k.unwrap() / by_rule - 1.0).abs() < 1e-9);

        let negative = InstrumentCovariance {
            names: vec!["t0_us".into()],
            covariance: vec![-0.04],
        };
        let refused = text(read_pooled_with(
            &held,
            &pair,
            &NO_FILE,
            Some(&negative),
            None,
            &linear,
        ));
        assert!(
            refused.ends_with("non-positive variance: {'t0_us': -0.04}"),
            "{refused}"
        );

        // The lower triangle is read: a last-bit difference above the diagonal changes nothing.
        let mut rounded = tied.clone();
        rounded.covariance[1] = f64::from_bits(0.03_f64.to_bits() + 1);
        let again =
            read_pooled_with(&held, &pair, &NO_FILE, Some(&rounded), None, &curved).unwrap();
        assert_eq!(again.sigma_instrument_k, reading.sigma_instrument_k);
        // A share below zero by rounding is left out: correlation 1 + 8 ε has shares 2 + 8 ε and −8 ε.
        let above = 1.0 + 8.0 * f64::EPSILON;
        let mut rounded = tied.clone();
        rounded.covariance = vec![1.0, above, above, 1.0];
        let solved = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { above })
            .self_adjoint_eigen(Side::Lower)
            .unwrap();
        let least = solved
            .S()
            .column_vector()
            .iter()
            .copied()
            .fold(0.0, f64::min);
        assert!(least < 0.0 && least > -64.0 * f64::EPSILON, "{least:e}");
        let along =
            read_pooled_with(&held, &pair, &NO_FILE, Some(&rounded), None, &curved).unwrap();
        assert!((along.sigma_instrument_k.unwrap() / change((1.0, 1.0)) - 1.0).abs() < 1e-9);
        let (inf, nan) = (f64::INFINITY, f64::NAN);
        let refusals: [(&[&str], &[f64], &str); 8] = [
            (
                &["t0_us", "alpha0"],
                &[0.04, 0.09, 0.09, 0.09],
                "the instrument covariance of t0_us, alpha0 has a principal axis with a negative \
                 share of the variance: -0.5",
            ),
            (
                &["t0_us"],
                &[inf],
                "holds a number that is not finite: t0_us with t0_us holds inf and inf",
            ),
            (
                &["t0_us", "alpha0"],
                &[0.04, nan, 0.03, 0.09],
                "holds a number that is not finite: alpha0 with t0_us holds 0.03 and nan",
            ),
            (
                &["t0_us", "alpha0"],
                &[0.04, 0.05, 0.03, 0.09],
                "the instrument covariance is not symmetric: alpha0 with t0_us holds 0.03 and 0.05",
            ),
            (
                &["r", "r"],
                &[0.01, 0.0, 0.0, 0.01],
                "the instrument covariance names r twice",
            ),
            (
                &["gain"],
                &[1.0],
                "the instrument covariance names gain, which a reading does not hold",
            ),
            (&["t0_us"], &[nan], "non-positive variance: {'t0_us': nan}"),
            (
                &["t0_us", "alpha0"],
                &[1e-300, 1e300, 1e300, 1e-300],
                "the instrument covariance has no principal axes",
            ),
        ];
        for (names, numbers, said) in refusals {
            let odd = InstrumentCovariance {
                names: names.iter().map(|name| name.to_string()).collect(),
                covariance: numbers.to_vec(),
            };
            let refused = text(read_pooled_with(
                &held,
                &pair,
                &NO_FILE,
                Some(&odd),
                None,
                &linear,
            ));
            assert!(refused.contains(said), "{names:?}: {refused}");
        }
    }

    #[test]
    fn a_reading_at_a_shifted_or_nearby_instrument_that_fails_is_refused() {
        let pair = pair();
        let held = held("W-184");
        let nearby = Nearby {
            instrument: Instrument {
                flight_path_m: 25.0004,
                ..held.instrument
            },
            unusable: None,
            flight_path_sd_m: 3e-4,
        };
        let on_r = InstrumentCovariance {
            names: vec!["r".into()],
            covariance: vec![0.01],
        };
        // A flight path's sd below zero or not finite is refused; zero adds nothing.
        let steady = |measurement: &Measurement, _: &Calibration| Ok(fit_at(measurement, 640.0));
        for sd_m in [-3e-4, f64::NAN, f64::INFINITY] {
            let odd = Nearby {
                flight_path_sd_m: sd_m,
                ..nearby.clone()
            };
            let refused = text(read_pooled_with(
                &held,
                &pair,
                &NO_FILE,
                None,
                Some(&odd),
                &steady,
            ));
            assert!(
                refused.starts_with("the flight path's sd must be finite and not negative, got "),
                "{refused}"
            );
        }
        let still = Nearby {
            flight_path_sd_m: 0.0,
            ..nearby.clone()
        };
        let reading =
            read_pooled_with(&held, &pair, &NO_FILE, None, Some(&still), &steady).unwrap();
        assert_eq!(reading.sigma_flight_path_k, Some(0.0));
        assert_eq!(reading.sigma_k, reading.sigma_fit_k);
        // The reading away from the held instrument has no sd, or does not converge.
        let away = |spoil: fn(&mut Fitted)| {
            move |measurement: &Measurement, calibration: &Calibration| {
                let mut fitted = fit_at(measurement, 640.0);
                if known(calibration.flight_path_m) != 25.0 || known(calibration.pulse.r) != 0.5 {
                    spoil(&mut fitted);
                }
                Ok(fitted)
            }
        };
        let no_sd = away(|fitted| fitted.covariance = None);
        let stalled = away(|fitted| {
            fitted.converged = false;
            fitted.unconverged = Some("the step limit".into());
        });
        let refused = text(read_pooled_with(
            &held,
            &pair,
            &NO_FILE,
            None,
            Some(&nearby),
            &no_sd,
        ));
        assert_eq!(
            refused,
            "the reading at the nearby flight path failed: the fit converged at 640.00 K and gives \
             the temperature no standard deviation"
        );
        let refused = text(read_pooled_with(
            &held,
            &pair,
            &NO_FILE,
            None,
            Some(&nearby),
            &stalled,
        ));
        assert_eq!(
            refused,
            "the reading at the nearby flight path did not converge (the step limit)"
        );
        let refused = text(read_pooled_with(
            &held,
            &pair,
            &NO_FILE,
            Some(&on_r),
            None,
            &no_sd,
        ));
        assert!(
            refused.starts_with("the reading at a shifted instrument failed: the fit converged")
        );
        let refused = text(read_pooled_with(
            &held,
            &pair,
            &NO_FILE,
            Some(&on_r),
            None,
            &stalled,
        ));
        assert_eq!(
            refused,
            "the reading at a shifted instrument did not converge (the step limit)"
        );
        let same = Nearby {
            instrument: held.instrument,
            ..nearby.clone()
        };
        let refused = text(read_pooled_with(
            &held,
            &pair,
            &NO_FILE,
            None,
            Some(&same),
            &no_sd,
        ));
        assert_eq!(
            refused,
            "the nearby flight path is the calibrated one, so it gives no slope"
        );
        let unusable = Nearby {
            unusable: Some(" no sd: beta0".into()),
            ..nearby.clone()
        };
        let refused = text(read_pooled_with(
            &held,
            &pair,
            &NO_FILE,
            None,
            Some(&unusable),
            &no_sd,
        ));
        assert_eq!(
            refused,
            "the reading at the nearby flight path failed: the calibration does not fix the \
             instrument: no sd: beta0"
        );
    }
}
