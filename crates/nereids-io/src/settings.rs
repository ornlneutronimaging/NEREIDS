use serde::{Deserialize, Serialize};
pub const TEMPERATURE_K: f64 = 293.6;
pub const AMPLITUDE: FitParameter = FitParameter::Free {
    start: 1.,
    lower: Some(0.5),
    upper: Some(1.5),
};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FitParameter {
    Fixed(f64),
    Free {
        start: f64,
        lower: Option<f64>,
        upper: Option<f64>,
    },
}

impl FitParameter {
    pub fn start(self) -> f64 {
        match self {
            Self::Fixed(x) | Self::Free { start: x, .. } => x,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitGroup {
    pub name: String,
    pub members: Vec<(u32, u32, f64)>,
    pub density: FitParameter,
}

impl FitGroup {
    pub fn density_name(&self) -> String {
        format!("density of {}", self.name)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectrumSettings {
    pub groups: Vec<FitGroup>,
    pub temperature: FitParameter,
    pub normalization: [FitParameter; 3],
    pub reference_ev: Option<f64>,
    pub energy_range_ev: Option<(f64, f64)>,
    pub excluded: Vec<bool>,
    pub calibrate_time_zero: bool,
    pub calibrate_flight_path: bool,
}

impl Default for SpectrumSettings {
    fn default() -> Self {
        use FitParameter::Fixed;
        Self {
            groups: Vec::new(),
            temperature: Fixed(TEMPERATURE_K),
            normalization: [AMPLITUDE, Fixed(0.), Fixed(0.)],
            reference_ev: None,
            energy_range_ev: None,
            excluded: Vec::new(),
            calibrate_time_zero: true,
            calibrate_flight_path: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct TransmissionSettings {
    pub(crate) instrument: Option<TransmissionInstrument>,
    pub(crate) spectrum: SpectrumSettings,
    pub(crate) background: [FitParameter; 5],
    pub(crate) time_zero_us: Option<FitParameter>,
    pub(crate) flight_path_m: Option<FitParameter>,
}

impl Default for TransmissionSettings {
    fn default() -> Self {
        Self {
            spectrum: SpectrumSettings::default(),
            instrument: None,
            background: [FitParameter::Fixed(0.); 5],
            time_zero_us: None,
            flight_path_m: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TransmissionInstrument {
    Measured(SavedResolution),
    Gaussian([FitParameter; 3]),
    Tabulated {
        energies: Vec<f64>,
        kernels: Vec<(Vec<f64>, Vec<f64>)>,
        reference_ev: f64,
        width: [FitParameter; 2],
    },
    Moderator {
        energy_bounds: [f64; 2],
        grid_shape: [usize; 2],
        shape: [FitParameter; 6],
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct CountsSettings {
    pub(crate) spectrum: SpectrumSettings,
    pub(crate) background_scales: [FitParameter; 2],
    pub(crate) background: [Option<Vec<f64>>; 2],
    pub(crate) beam_shape: Option<Vec<f64>>,
    pub(crate) shared_beam_shape: bool,
    pub(crate) interior_knots: usize,
    pub(crate) nodes_per_bin: usize,
    pub(crate) max_iterations: usize,
}

impl Default for CountsSettings {
    fn default() -> Self {
        Self {
            spectrum: SpectrumSettings::default(),
            background_scales: [FitParameter::Fixed(1.); 2],
            background: [None, None],
            beam_shape: None,
            shared_beam_shape: false,
            interior_knots: 0,
            nodes_per_bin: 4,
            max_iterations: 200,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SavedResolution {
    Gaussian {
        widths: [f64; 3],
    },
    Tabulated {
        energies: Vec<f64>,
        kernels: Vec<(Vec<f64>, Vec<f64>)>,
    },
    Moderator {
        alpha: SavedLaw,
        beta: f64,
        storage: SavedLaw,
        burst_sigma_us: Option<f64>,
        channel_fwhm_us: Option<f64>,
        energy_bounds: [f64; 2],
        grid_shape: [usize; 2],
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SavedLaw {
    Constant(f64),
    SqrtE(f64, f64),
    InverseLambda(f64, f64),
    ExpMilliEv(f64),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    try_from = "crate::calibration_record::CalibrationRecord",
    into = "crate::calibration_record::CalibrationRecord"
)]
pub struct SavedCalibration {
    pub time_zero_us: f64,
    pub flight_path_m: f64,
    pub resolution_path_m: f64,
    pub resolution: SavedResolution,
    pub roles: Vec<String>,
    pub values: Vec<f64>,
    pub bounds: Vec<Option<String>>,
    pub covariance: Vec<Vec<Option<f64>>>,
}

impl FitParameter {
    fn is_valid(self) -> bool {
        match self {
            FitParameter::Fixed(x) => x.is_finite(),
            FitParameter::Free {
                start,
                lower,
                upper,
            } => {
                start.is_finite()
                    && lower.is_none_or(|l| l.is_finite() && l <= start)
                    && upper.is_none_or(|u| u.is_finite() && u >= start)
                    && lower.zip(upper).is_none_or(|(l, u)| l < u)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitPath {
    Transmission,
    Counts,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitSettings {
    pub background_shapes: [Option<Vec<f64>>; 2],
    pub path: FitPath,
    pub spectrum: SpectrumSettings,
    pub instrument: Option<TransmissionInstrument>,
    pub time_zero_us: Option<FitParameter>,
    pub flight_path_m: Option<FitParameter>,
    pub background: [FitParameter; 5],
    pub background_scales: [FitParameter; 2],
    pub beam_shape: Option<Vec<f64>>,
    pub shared_beam_shape: bool,
    pub interior_knots: usize,
    pub nodes_per_bin: usize,
    pub max_iterations: usize,
    pub pre_origin_limit: f64,
}

impl FitSettings {
    pub fn validate(&self) -> Result<(), crate::records::AnalysisError> {
        let spec = &self.spectrum;
        if spec.reference_ev.is_some_and(|e| !e.is_finite() || e <= 0.) {
            return Err(crate::records::AnalysisError::Input(
                "Normalization needs a positive reference energy or an included energy bin.".into(),
            ));
        }
        let invalid = |message: &str| crate::records::AnalysisError::Input(message.into());
        if !spec.temperature.is_valid() {
            return Err(invalid("Choose a temperature start inside its bounds."));
        }
        if !spec.normalization.iter().all(|v| v.is_valid()) {
            return Err(invalid("Choose normalization starts inside their bounds."));
        }
        if spec
            .energy_range_ev
            .is_some_and(|(lo, hi)| !(lo.is_finite() && hi.is_finite() && lo > 0. && lo <= hi))
        {
            return Err(invalid("Choose a positive, ordered energy window."));
        }
        for (index, group) in spec.groups.iter().enumerate() {
            if group.name.is_empty() || spec.groups[..index].iter().any(|g| g.name == group.name) {
                return Err(invalid("Give each isotope group a distinct nonempty name."));
            }
            if group.members.is_empty() {
                return Err(invalid("Add an isotope to each group."));
            }
            if !group.density.is_valid() {
                return Err(invalid("Choose a group density start inside its bounds."));
            }
            if group
                .members
                .iter()
                .any(|&(z, a, _)| nereids_core::types::Isotope::new(z, a).is_err())
            {
                return Err(invalid(
                    "Supply valid proton and mass numbers for each isotope.",
                ));
            }
            if group
                .members
                .iter()
                .any(|&(_, _, v)| !v.is_finite() || v < 0.)
            {
                return Err(invalid("Supply finite nonnegative isotope fractions."));
            }
            if (group.members.iter().map(|m| m.2).sum::<f64>() - 1.).abs() > 1e-10 {
                return Err(invalid(
                    "Choose isotope fractions that sum to one in each group.",
                ));
            }
        }
        let instrument: &[FitParameter] = match &self.instrument {
            Some(TransmissionInstrument::Gaussian(p)) => p,
            Some(TransmissionInstrument::Tabulated { width, .. }) => width,
            Some(TransmissionInstrument::Moderator { shape, .. }) => shape,
            _ => &[],
        };
        if !self
            .background
            .iter()
            .chain(&self.background_scales)
            .chain(&self.flight_path_m)
            .chain(&self.time_zero_us)
            .chain(instrument)
            .all(|p| p.is_valid())
        {
            return Err(crate::records::AnalysisError::Input(
                "Choose finite parameter starts inside their bounds.".into(),
            ));
        }
        Ok(())
    }

    pub fn for_path(path: FitPath) -> Self {
        Self::from_panels(
            path,
            &TransmissionSettings::default(),
            &CountsSettings::default(),
        )
    }

    pub(crate) fn from_panels(
        path: FitPath,
        transmission: &TransmissionSettings,
        counts: &CountsSettings,
    ) -> Self {
        Self {
            background_shapes: counts.background.clone(),
            path,
            spectrum: match path {
                FitPath::Transmission => &transmission.spectrum,
                FitPath::Counts => &counts.spectrum,
            }
            .clone(),
            instrument: transmission.instrument.clone(),
            time_zero_us: transmission.time_zero_us,
            flight_path_m: transmission.flight_path_m,
            background: transmission.background,
            background_scales: counts.background_scales,
            beam_shape: counts.beam_shape.clone(),
            shared_beam_shape: counts.shared_beam_shape,
            interior_knots: counts.interior_knots,
            nodes_per_bin: counts.nodes_per_bin,
            max_iterations: match path {
                FitPath::Transmission => 500,
                FitPath::Counts => counts.max_iterations,
            },
            pre_origin_limit: 1e-6,
        }
    }
}
