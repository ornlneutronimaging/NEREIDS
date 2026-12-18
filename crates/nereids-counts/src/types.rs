use crate::GridError;
use nereids_endf::resonance::ResonanceData;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct Parameter {
    pub initial: f64,
    pub lower: f64,
    pub upper: f64,
}

impl Parameter {
    pub fn fixed(value: f64) -> Self {
        Self {
            initial: value,
            lower: value,
            upper: value,
        }
    }
    pub(crate) fn free(self) -> bool {
        self.lower < self.upper
    }
    pub(crate) fn validate(self) -> Result<(), CountsError> {
        if self.initial.is_finite() && self.lower <= self.initial && self.initial <= self.upper {
            Ok(())
        } else {
            Err(CountsError::InvalidInput(
                "invalid parameter start or bounds",
            ))
        }
    }
}

#[derive(Clone, Debug)]
pub struct CountsGroup {
    /// Fraction of the bulk density represented by the listed isotopes.
    pub density_scale: f64,
    pub members: Vec<(Arc<ResonanceData>, f64)>,
    /// Areal density in atoms per barn, unbounded by default.
    pub density: Parameter,
}

impl CountsGroup {
    pub fn new(members: Vec<(Arc<ResonanceData>, f64)>, initial: f64) -> Self {
        Self {
            density_scale: 1.,
            members,
            density: Parameter {
                initial,
                lower: f64::NEG_INFINITY,
                upper: f64::INFINITY,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct CountsConfig {
    pub moderator: Option<nereids_physics::resolution::Moderator<Parameter>>,
    /// Maximum flat-flux bin fraction omitted below L/c, outside the grid and at discarded moderator nodes.
    pub pre_origin_limit: f64,
    /// Hold the nearest incident rate beyond the supplied times.
    pub extend_flux_nearest: bool,
    pub groups: Vec<CountsGroup>,
    /// Free-gas effective temperature in kelvin.
    pub temperature: Parameter,
    pub uniform_flux: bool,
    /// Incident rates at detector times in microseconds.
    pub incident_flux: Option<Arc<[(f64, f64)]>>,
    pub nodes_per_bin: usize,
    pub max_iterations: usize,
    /// Constant, slope and curvature in ln(E / reference_energy_ev).
    pub normalization: [Parameter; 3],
    pub reference_energy_ev: Option<f64>,
    /// Additive transmission coefficients in the sample arm.
    pub background: [Parameter; 5],
    pub background_scales: [Parameter; 2],
    /// Retain both expected detector spectra for each completed map region.
    pub keep_map_spectra: bool,
}

impl CountsConfig {
    pub fn new(temperature: Parameter) -> Self {
        Self {
            moderator: None,
            pre_origin_limit: nereids_physics::resolution::DEFAULT_PRE_ORIGIN_LIMIT,
            groups: vec![],
            temperature,
            extend_flux_nearest: false,
            uniform_flux: false,
            incident_flux: None,
            nodes_per_bin: 4,
            max_iterations: 200,
            normalization: [
                Parameter::fixed(1.0),
                Parameter::fixed(0.0),
                Parameter::fixed(0.0),
            ],
            reference_energy_ev: None,
            background: [Parameter::fixed(0.); 5],
            background_scales: [Parameter::fixed(1.0); 2],
            keep_map_spectra: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CountsData {
    pub bin_edges_us: Arc<[f64]>,
    pub open: Vec<u64>,
    pub sample: Vec<u64>,
    pub exposure_ratio: f64,
    pub background: [Option<Arc<[f64]>>; 2],
    pub excluded: Option<Arc<[bool]>>,
}

#[derive(Clone, Debug)]
pub struct CountsFit {
    /// Local distance in standard errors when the search exhausted its steps.
    pub remaining_se: Option<f64>,
    pub shape: Option<Vec<nereids_core::records::ShapeCheck>>,
    /// Extra temperature start for a pixel with free temperature.
    pub temperature_retry: Option<nereids_core::records::TemperatureRetry>,
    /// Withheld pixel errors by parameter index and limiting term, absent outside maps.
    pub bound_effects: Option<Vec<nereids_core::records::BoundEffect>>,
    pub sensitivity: Option<nereids_core::records::CountSensitivity>,
    pub termination: CountsTermination,
    pub fitted_calibration: Option<crate::Calibration>,
    /// Largest flat-flux bin fraction omitted below L/c, outside the grid and at discarded moderator nodes.
    pub max_pre_origin_fraction: f64,
    pub minimum_energy_ev: f64,
    pub parameter_names: Vec<String>,
    pub uniform_fallback_bins: usize,
    pub residuals: Vec<f64>,
    pub transmission: Vec<f64>,
    pub refinement_level: usize,
    /// Largest normalized parameter or spectrum change, or None without an interior parameter.
    pub max_grid_shift: Option<f64>,
    pub expected_open: Vec<f64>,
    pub expected_sample: Vec<f64>,
    pub densities: Vec<f64>,
    pub density_errors: Vec<Option<f64>>,
    /// Free-gas effective temperature in kelvin.
    pub temperature_k: f64,
    /// Standard error of the free-gas effective temperature in kelvin.
    pub temperature_error: Option<f64>,
    pub normalization: [f64; 3],
    pub reference_energy_ev: f64,
    /// Coefficients of the beam-proportional sample background.
    pub background: [f64; 5],
    /// Open and sample detector template multipliers.
    pub fitted_background: [Option<f64>; 2],
    /// Covariance order is densities, temperature, normalization, transmission background, present detector scales, then free moderator parameters.
    pub covariance: Vec<Vec<Option<f64>>>,
    pub half_deviance: f64,
    pub degrees_of_freedom: usize,
    pub active_bounds: Vec<Option<crate::ActiveBound>>,
    pub iterations: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountsTermination {
    Stationary,
    Roundoff,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CountsStop {
    /// Final omitted flat-flux fraction, limit and grid reselections at this level.
    pub omission: Option<(f64, f64, usize)>,
    pub response_error: Option<Box<nereids_physics::resolution::ResolutionError>>,
    pub last_invalid: Option<Box<CountsError>>,
    pub refinement_level: usize,
    pub parameter_names: Vec<String>,
    pub moving: Vec<usize>,
    pub insensitive: Vec<usize>,
    pub active_bounds: Vec<Option<crate::ActiveBound>>,
    pub parameters: Vec<f64>,
    pub deviance: f64,
    pub iterations: usize,
    pub cancelled: bool,
}

impl CountsStop {
    fn diagnostic(&self) -> String {
        let mut detail = self
            .last_invalid
            .as_ref()
            .map(|e| format!(" {e}"))
            .unwrap_or_default();
        if let Some(e) = &self.response_error {
            detail.push_str(&format!(" {e}"));
        }
        if let Some((fraction, limit, repeats)) = self.omission {
            detail.push_str(&format!(" Omitted flat-flux fraction {fraction:.16e}, pre_origin_limit {limit:.16e}, grid reselections {repeats}."));
        }
        detail
    }

    fn names(&self, indices: impl Iterator<Item = usize>) -> String {
        let names = indices
            .map(|i| {
                self.parameter_names
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("parameter {}", i + 1))
            })
            .collect::<Vec<_>>();
        if names.is_empty() {
            "none".into()
        } else {
            names.join(", ")
        }
    }
}

#[derive(Clone, Debug, thiserror::Error, PartialEq)]
pub enum CountsError {
    #[error("First start — {0} Second start — {1}")]
    BothStarts(Box<Self>, Box<Self>),
    #[error(transparent)]
    WorkerStopped(#[from] nereids_core::solver::PixelWorkerStopped),
    #[error("measured detector time-bin edges in microseconds are required")]
    EdgesRequired,
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error(
        "Calibrate the moderator shape first and pass the fixed calibration to the counts map."
    )]
    FreeModeratorMap,
    #[error("fit cannot identify {0}")]
    Unidentifiable(&'static str),
    #[error("fit cannot identify {0}")]
    UnidentifiableParameters(String),
    #[error("Calibration derivative worker for {parameter} {reason}.")]
    DerivativeWorker {
        parameter: String,
        reason: &'static str,
    },
    #[error(
        "Cannot estimate a finite density without {0} counts. Include bins with counts in both arms."
    )]
    EmptyDensityArm(&'static str),
    #[error("no included counts")]
    NoCounts,
    #[error("Invalid {quantity} ({value}) for the {arm} arm at bin {bin}, time {time_us} µs.")]
    InvalidBin {
        arm: &'static str,
        bin: usize,
        time_us: f64,
        quantity: String,
        value: f64,
    },
    #[error("The likelihood or its information matrix exceeded the floating-point range.")]
    NumericalRange,
    #[error("grid refinement shifts a parameter by {max_grid_shift} standard errors")]
    GridNotConverged { max_grid_shift: f64 },
    #[error(transparent)]
    Resolution(nereids_physics::resolution::ResolutionError),
    #[error("The fit is pressing against the pre-origin limit. {0}")]
    PreOriginLimit(nereids_physics::resolution::ResolutionError),
    #[error("Fit {} after {} iterations at deviance {:.6}. Inspect the last parameters and active bounds before restarting.{}", if .0.cancelled { "cancelled" } else { "reached the iteration limit" }, .0.iterations, .0.deviance, .0.diagnostic())]
    IterationLimit(CountsStop),
    #[error(
        "The fitted omitted flat-flux fraction {fraction:.16e} exceeds pre_origin_limit {limit:.16e}. Shorten the high-energy window or increase pre_origin_limit. For flat flux, unit bin mass and transmission in [0, 1], the absolute transmission error is at most {fraction:.6e}."
    )]
    OmissionLimit {
        state: CountsStop,
        fraction: f64,
        limit: f64,
    },
    #[error("No feasible step reduced deviance {:.6} after {} iterations. Active bounds ({}), insensitive parameters ({}).{}", .0.deviance, .0.iterations, .0.names(.0.active_bounds.iter().enumerate().filter_map(|(i,b)| matches!(b,Some(crate::ActiveBound::Upper | crate::ActiveBound::Lower)).then_some(i))), .0.names(.0.insensitive.iter().copied()), .0.diagnostic())]
    NoProgress(CountsStop),
    #[error("{0}")]
    Physics(String),
    #[error(transparent)]
    Grid(#[from] GridError),
}

impl From<nereids_physics::xs::CrossSectionError> for CountsError {
    fn from(e: nereids_physics::xs::CrossSectionError) -> Self {
        Self::Physics(e.to_string())
    }
}
impl CountsError {
    pub(crate) fn infeasible_pulse(&self) -> bool {
        use nereids_physics::resolution::ResolutionError;
        self.invalid_shape()
            || matches!(
                self,
                Self::Resolution(
                    ResolutionError::PreOrigin { .. } | ResolutionError::ResponseSize { .. }
                )
            )
    }

    pub(crate) fn invalid_shape(&self) -> bool {
        use nereids_physics::resolution::ResolutionError;
        matches!(
            self,
            Self::Resolution(
                ResolutionError::InvalidRate
                    | ResolutionError::InvalidWidth(_)
                    | ResolutionError::InvalidFormat(_)
            )
        )
    }
}

impl From<nereids_physics::resolution::ResolutionError> for CountsError {
    fn from(e: nereids_physics::resolution::ResolutionError) -> Self {
        Self::Resolution(e)
    }
}

impl CountsData {
    pub(crate) fn validate(&self) -> Result<(), CountsError> {
        let n = self.open.len();
        if self.bin_edges_us.is_empty() || self.bin_edges_us.len() == n {
            return Err(CountsError::EdgesRequired);
        }
        if n == 0
            || self.sample.len() != n
            || self.bin_edges_us.len() != n + 1
            || self.excluded.as_ref().is_some_and(|m| m.len() != n)
        {
            return Err(CountsError::InvalidInput(
                "inconsistent counts, edges or mask lengths",
            ));
        }
        if !self.exposure_ratio.is_finite() || self.exposure_ratio <= 0.0 {
            return Err(CountsError::InvalidInput(
                "sample/open exposure ratio must be finite and positive",
            ));
        }
        if self.background.iter().flatten().any(|row| {
            row.len() != n
                || row
                    .iter()
                    .enumerate()
                    .any(|(i, x)| self.included(i) && (!x.is_finite() || *x < 0.0))
        }) {
            return Err(CountsError::InvalidInput(
                "invalid detector background shape",
            ));
        }
        Ok(())
    }
    pub(crate) fn invalid_bin(
        &self,
        row: usize,
        quantity: impl Into<String>,
        value: f64,
    ) -> CountsError {
        let bin = row % self.open.len();
        CountsError::InvalidBin {
            arm: if row < self.open.len() {
                "open"
            } else {
                "sample"
            },
            bin,
            time_us: self.bin_edges_us[bin].midpoint(self.bin_edges_us[bin + 1]),
            quantity: quantity.into(),
            value,
        }
    }
    pub(crate) fn included(&self, i: usize) -> bool {
        self.excluded.as_ref().is_none_or(|m| !m[i])
    }
    pub(crate) fn informative(&self, i: usize, config: &CountsConfig) -> bool {
        self.included(i)
            && (self.open[i] > 0
                || self.sample[i] > 0
                || self
                    .background
                    .iter()
                    .zip(config.background_scales)
                    .any(|(shape, scale)| {
                        scale.upper > 0. && shape.as_ref().is_some_and(|v| v[i] > 0.)
                    }))
    }
    pub(crate) fn informative_bins(&self, config: &CountsConfig) -> usize {
        (0..self.open.len())
            .filter(|&i| self.informative(i, config))
            .count()
    }
    pub(crate) fn observed(&self) -> Vec<Option<u64>> {
        [&self.open, &self.sample]
            .into_iter()
            .flat_map(|arm| {
                arm.iter()
                    .enumerate()
                    .map(|(i, &y)| self.included(i).then_some(y))
            })
            .collect()
    }
}

#[derive(Default, Debug)]
pub struct CountPrediction {
    pub minimum_energy_ev: f64,
    pub open: Vec<f64>,
    pub sample: Vec<f64>,
    pub transmission: Vec<f64>,
    pub residuals: Vec<f64>,
}

impl CountsFit {
    /// Returns the inverse information with active parameters held at their limits.
    pub fn conditional_covariance(&self) -> &[Vec<Option<f64>>] {
        &self.covariance
    }

    pub fn bound_parameters(&self) -> impl Iterator<Item = &str> {
        bound_parameters(&self.parameter_names, &self.active_bounds)
    }

    pub fn errors_conditional(&self) -> bool {
        self.bound_parameters().next().is_some()
    }
}

pub(crate) fn bound_parameters<'a>(
    names: &'a [String],
    active: &'a [Option<crate::ActiveBound>],
) -> impl Iterator<Item = &'a str> {
    use crate::ActiveBound::{Lower, Upper};
    names
        .iter()
        .zip(active)
        .filter(|(_, b)| matches!(b, Some(Lower | Upper)))
        .map(|(name, _)| name.as_str())
}
