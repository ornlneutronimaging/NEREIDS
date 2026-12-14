use super::ModelError;
use nereids_physics::resolution::ikeda_carpenter::{
    EnergyLaw, IkedaCarpenterParams, SynthesisGrid,
};
use nereids_physics::resolution::{
    GaussianParams, IkedaCarpenter, Resolution, TabulatedResolution,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub enum Parameter {
    Fixed(f64),
    Free { start: f64, lower: f64, upper: f64 },
}

impl Parameter {
    pub fn density(start: f64) -> Self {
        Self::Free {
            start,
            lower: 0.0,
            upper: f64::INFINITY,
        }
    }
    pub(crate) fn value(self) -> f64 {
        match self {
            Self::Fixed(x) | Self::Free { start: x, .. } => x,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Density(usize),
    Temperature,
    Normalization(usize),
    Background(usize),
    TimeZero,
    FlightPath,
    Resolution(usize),
}

impl Role {
    pub(crate) fn label(
        self,
        instrument: &Instrument,
        groups: &[Vec<(&nereids_endf::resonance::ResonanceData, f64)>],
    ) -> String {
        match self {
            Self::Density(i) => {
                let members = groups[i]
                    .iter()
                    .map(|(r, _)| r.isotope.to_string())
                    .collect::<Vec<_>>();
                format!("{self} ({})", members.join(" + "))
            }
            Self::Resolution(i) => instrument.roles()[i].to_string(),
            _ => self.to_string(),
        }
    }
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Density(i) => write!(f, "density group {}", i + 1),
            Self::Normalization(i) => write!(f, "normalization coefficient {}", i + 1),
            Self::Background(i) => write!(f, "background coefficient {}", i + 1),
            Self::Resolution(i) => write!(f, "resolution parameter {}", i + 1),
            Self::Temperature => f.write_str("temperature"),
            Self::TimeZero => f.write_str("time origin"),
            Self::FlightPath => f.write_str("flight path"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Normalization {
    pub reference_ev: f64,
    /// Constant, slope and curvature in ln(E / reference_ev).
    pub coefficients: [Parameter; 3],
}

impl Normalization {
    /// Resolve the reference energy at the geometric midpoint of included detector energies when omitted.
    pub fn new(
        coefficients: [Parameter; 3],
        reference_ev: Option<f64>,
        times_us: &[f64],
        scale: nereids_core::units::EnergyScale,
        excluded: Option<&[bool]>,
    ) -> Result<Self, ModelError> {
        if excluded.is_some_and(|m| m.len() != times_us.len()) {
            return Err(ModelError::InvalidConfiguration(
                "normalization mask length",
            ));
        }
        let reference_ev = match reference_ev {
            Some(e) => e,
            None => {
                let mut lo = f64::INFINITY;
                let mut hi = 0.0_f64;
                for (_, t) in times_us
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !excluded.is_some_and(|m| m[*i]))
                {
                    let e = scale.energy_ev(*t);
                    if !e.is_finite() || e <= 0. {
                        return Err(ModelError::InvalidTimes);
                    }
                    lo = lo.min(e);
                    hi = hi.max(e);
                }
                lo.sqrt() * hi.sqrt()
            }
        };
        if !reference_ev.is_finite() || reference_ev <= 0. {
            return Err(ModelError::InvalidConfiguration(
                "normalization reference energy",
            ));
        }
        Ok(Self {
            reference_ev,
            coefficients,
        })
    }
}

#[derive(Clone, Debug)]
pub enum Instrument {
    Fixed(Resolution),
    /// Gaussian exp(−x²/W²) timing and path widths in microseconds and metres, followed by exponential decay time in microseconds.
    Gaussian([Parameter; 3]),
    /// Centroid-preserving width multiplier and power-law exponent.
    Tabulated {
        base: Arc<TabulatedResolution>,
        reference_ev: f64,
        width: [Parameter; 2],
    },
    /// Coefficients of α(E) = a√E + b, β, storage fraction, burst sigma (µs) and channel FWHM (µs).
    Moderator {
        grid: SynthesisGrid,
        shape: [Parameter; 6],
    },
}

impl Instrument {
    pub(crate) fn roles(&self) -> &'static [nereids_physics::calibration::CalibrationRole] {
        use nereids_physics::calibration::CalibrationRole::*;
        match self {
            Self::Fixed(_) => &[],
            Self::Gaussian(_) => &[TimingWidth, PathWidth, DecayTime],
            Self::Tabulated { .. } => &[WidthScale, WidthExponent],
            Self::Moderator { .. } => &[
                AlphaSqrt,
                AlphaConstant,
                Beta,
                StorageFraction,
                BurstSigma,
                ChannelFwhm,
            ],
        }
    }
    fn parameters(&self) -> &[Parameter] {
        match self {
            Self::Fixed(_) => &[],
            Self::Gaussian(width) => width,
            Self::Tabulated { width, .. } => width,
            Self::Moderator { shape, .. } => shape,
        }
    }
    pub(crate) fn build(&self, p: &[f64], path: f64) -> Result<Resolution, ModelError> {
        let r = match self {
            Self::Fixed(r) => r.with_flight_path(path)?,
            Self::Gaussian(_) => Resolution::Gaussian(GaussianParams::new(path, p[0], p[1], p[2])?),
            Self::Tabulated {
                base, reference_ev, ..
            } => {
                Resolution::Tabulated(Arc::new(base.width_corrected(p[0], p[1], *reference_ev)?))
                    .with_flight_path(path)?
            }
            Self::Moderator { grid, .. } => {
                if p[4] < 0.0 || p[5] < 0.0 {
                    return Err(ModelError::InvalidConfiguration("negative moderator width"));
                }
                let params = IkedaCarpenterParams {
                    alpha: EnergyLaw::SqrtE { a0: p[0], a1: p[1] },
                    beta: p[2],
                    r: EnergyLaw::Const(p[3]),
                    burst_sigma_us: (p[4] > 0.0).then_some(p[4]),
                    channel_fwhm_us: (p[5] > 0.0).then_some(p[5]),
                };
                Resolution::IkedaCarpenter(Arc::new(IkedaCarpenter::new(params, path, grid)?))
            }
        };
        Ok(r)
    }
}

#[derive(Clone, Debug)]
pub struct Layout {
    /// One areal density in atoms per barn per isotope group.
    pub densities: Vec<Parameter>,
    pub temperature_k: Parameter,
    pub normalization: Normalization,
    /// Coefficients A, B, C, D, F in A + B/√E + C√E + D exp(−F/√E).
    pub background: [Parameter; 5],
    pub time_zero_us: Parameter,
    pub path_m: Parameter,
    pub instrument: Instrument,
}

impl Layout {
    /// Fix the instrument and energy scale to values measured on a reference.
    pub fn apply_calibration(&mut self, calibration: &nereids_physics::calibration::Calibration) {
        self.time_zero_us = Parameter::Fixed(calibration.energy_scale.t0_us);
        self.path_m = Parameter::Fixed(calibration.energy_scale.flight_path_m);
        self.instrument = Instrument::Fixed(calibration.resolution.clone());
    }

    pub(crate) fn entries(&self) -> Vec<(Role, Parameter)> {
        let mut e: Vec<_> = self
            .densities
            .iter()
            .enumerate()
            .map(|(i, &p)| (Role::Density(i), p))
            .collect();
        e.push((Role::Temperature, self.temperature_k));
        e.extend(
            self.normalization
                .coefficients
                .iter()
                .enumerate()
                .map(|(i, &p)| (Role::Normalization(i), p)),
        );
        e.extend(
            self.background
                .iter()
                .enumerate()
                .map(|(i, &p)| (Role::Background(i), p)),
        );
        e.extend([
            (Role::TimeZero, self.time_zero_us),
            (Role::FlightPath, self.path_m),
        ]);
        e.extend(
            self.instrument
                .parameters()
                .iter()
                .enumerate()
                .map(|(i, &p)| (Role::Resolution(i), p)),
        );
        e
    }

    /// Free columns in solver order with their initial values and inclusive bounds.
    pub(crate) fn free_parameters(&self) -> Vec<(Role, f64, (f64, f64))> {
        self.entries()
            .into_iter()
            .filter_map(|(role, p)| match p {
                Parameter::Fixed(_) => None,
                Parameter::Free {
                    start,
                    lower,
                    upper,
                } => Some((role, start, (lower, upper))),
            })
            .collect()
    }
}
