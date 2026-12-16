use crate::resolution::Resolution;
use nereids_core::units::EnergyScale;

/// Returns the additive transmission background and its coefficient derivatives at √E in eV½.
pub fn transmission_background(root: f64, a: &[f64; 5]) -> (f64, [f64; 5]) {
    let tail = (-a[4] / root).exp();
    let value = a[0] + a[1] / root + a[2] * root + a[3] * tail;
    (value, [1., 1. / root, root, tail, -a[3] * tail / root])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationRole {
    TimeZero,
    FlightPath,
    TimingWidth,
    PathWidth,
    DecayTime,
    WidthScale,
    WidthExponent,
    AlphaSqrt,
    AlphaConstant,
    Beta,
    StorageFraction,
    BurstSigma,
    ChannelFwhm,
}

impl std::fmt::Display for CalibrationRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TimeZero => "time origin",
            Self::FlightPath => "flight path",
            Self::TimingWidth => "timing width",
            Self::PathWidth => "path width",
            Self::DecayTime => "decay time",
            Self::WidthScale => "width scale",
            Self::WidthExponent => "width exponent",
            Self::AlphaSqrt => "slowing-down rate slope",
            Self::AlphaConstant => "slowing-down rate intercept",
            Self::Beta => "storage decay rate",
            Self::StorageFraction => "storage fraction",
            Self::BurstSigma => "burst width",
            Self::ChannelFwhm => "channel width",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationBound {
    Undetermined,
    Lower,
    Upper,
}

#[derive(Clone, Debug)]
pub struct Calibration {
    pub reference_support: Option<nereids_core::records::ReferenceSupport>,
    pub energy_scale: EnergyScale,
    pub resolution: Resolution,
    /// Geometry and resolution parameters varied on the reference.
    pub covariance_roles: Vec<CalibrationRole>,
    pub values: Vec<f64>,
    pub active_bounds: Vec<Option<CalibrationBound>>,
    /// Rows and columns follow covariance_roles, with absent entries for parameters held on bounds.
    pub covariance: Vec<Vec<Option<f64>>>,
}

impl Calibration {
    pub fn new(energy_scale: EnergyScale, resolution: Resolution) -> Self {
        Self {
            reference_support: None,
            energy_scale,
            resolution,
            covariance_roles: vec![],
            values: vec![],
            active_bounds: vec![],
            covariance: vec![],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum FitStatistic {
    ChiSquare(f64),
    Deviance(f64),
}

#[derive(Clone, Debug)]
pub struct CalibrationStatistics {
    /// Local distance in standard errors when the search exhausted its steps.
    pub remaining_se: Option<f64>,
    pub residuals: Vec<Option<f64>>,
    pub bound_parameters: Vec<String>,
    pub uniform_fallback_bins: usize,
    /// Largest flat-flux bin fraction omitted below L/c, outside the grid and at discarded moderator nodes.
    pub max_pre_origin_fraction: f64,
    pub minimum_energy_ev: f64,
    pub threads_used: usize,
    pub statistic: FitStatistic,
    pub degrees_of_freedom: usize,
    pub termination: &'static str,
    pub iterations: usize,
    pub refinement_level: usize,
    pub max_grid_shift: Option<f64>,
    pub reference_energy_ev: f64,
}
