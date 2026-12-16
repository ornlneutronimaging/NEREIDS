use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundSource {
    #[default]
    Unknown,
    User,
    Policy,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FitParameter {
    Fixed(f64),
    Free {
        #[serde(default)]
        bound_source: BoundSource,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subset: Option<crate::types::SubsetInfo>,
    pub name: String,
    pub members: Vec<(u32, u32, f64)>,
    pub density: FitParameter,
}

impl crate::types::SubsetInfo {
    pub fn validate_members(
        &self,
        members: &[(u32, u32, f64)],
    ) -> Result<(), crate::records::RecordError> {
        let invalid = || {
            crate::records::RecordError::Input(
            "Use the natural abundances, omitted isotopes and retained fraction for this subset.".into(),
        )
        };
        let z = members.first().ok_or_else(invalid)?.0;
        let masses: Vec<_> = members.iter().map(|m| m.1).collect();
        let expected =
            crate::types::IsotopeGroup::subset(z, &masses, self.mode).map_err(|_| invalid())?;
        let reference = expected.subset_info().unwrap();
        if self.omitted != reference.omitted
            || !(self.retained_fraction > 0. && self.retained_fraction <= 1.)
            || (self.retained_fraction - reference.retained_fraction).abs() > 1e-14
            || members
                .iter()
                .zip(expected.members())
                .any(|(&(z, _, f), (iso, w))| {
                    z != iso.z() || !f.is_finite() || (f - w).abs() > 1e-14
                })
        {
            return Err(invalid());
        }
        Ok(())
    }
}

impl FitGroup {
    pub fn density_scale(&self) -> f64 {
        self.subset.as_ref().map_or(1., |s| s.density_scale())
    }

    pub fn density_name(&self) -> String {
        format!("density of {}", self.name)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectrumSettings {
    pub groups: Vec<FitGroup>,
    /// Free-gas effective temperature in kelvin.
    pub temperature: Option<FitParameter>,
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
            temperature: None,
            normalization: [Fixed(0.); 3],
            reference_ev: None,
            energy_range_ev: None,
            excluded: Vec::new(),
            calibrate_time_zero: false,
            calibrate_flight_path: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TransmissionInstrument {
    #[serde(rename = "None")]
    NoBroadening,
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
pub enum SavedResolution {
    Gaussian {
        widths: [f64; 3],
    },
    Tabulated {
        energies: Vec<f64>,
        kernels: Vec<(Vec<f64>, Vec<f64>)>,
    },
    Moderator {
        #[serde(default)]
        automatic: bool,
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
    try_from = "crate::records::calibration_record::CalibrationRecord",
    into = "crate::records::calibration_record::CalibrationRecord"
)]
pub struct SavedCalibration {
    pub reference_support: Option<super::ReferenceSupport>,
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
                ..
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

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReferenceValues {
    #[serde(default)]
    pub sensitivities: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub density_uncertainties: Vec<Option<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_uncertainty_k: Option<f64>,
    /// Free-gas effective temperature in kelvin.
    pub temperature_k: Option<f64>,
    pub densities: Vec<Option<f64>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ReferenceValues>,
    #[serde(default)]
    pub region_nuisance: Option<RegionNuisance>,
    pub background_shapes: [Option<Vec<f64>>; 2],
    pub path: FitPath,
    pub spectrum: SpectrumSettings,
    pub instrument: Option<TransmissionInstrument>,
    pub time_zero_us: Option<FitParameter>,
    pub flight_path_m: Option<FitParameter>,
    pub background: [FitParameter; 5],
    pub background_scales: [FitParameter; 2],
    #[serde(default)]
    pub uniform_flux: bool,
    #[serde(default)]
    pub extend_flux_nearest: bool,
    #[serde(default)]
    pub extend_response_nearest: bool,
    #[serde(default)]
    pub automatic_moderator_grid: bool,
    pub nodes_per_bin: usize,
    pub max_iterations: usize,
    #[serde(default)]
    pub threads: Option<usize>,
    pub pre_origin_limit: f64,
}

impl FitSettings {
    pub fn control<'a>(
        &self,
        progress: &'a dyn Fn(usize, f64, f64) -> bool,
    ) -> crate::solver::FitControl<'a> {
        crate::solver::FitControl {
            relative_weights: false,
            max_iterations: self.max_iterations,
            threads: self.threads,
            progress,
        }
    }

    pub fn validate(&self) -> Result<(), crate::records::RecordError> {
        let spec = &self.spectrum;
        if spec.reference_ev.is_some_and(|e| !e.is_finite() || e <= 0.) {
            return Err(crate::records::RecordError::Input(
                "Supply a positive normalization reference energy or include an energy bin.".into(),
            ));
        }
        let invalid = |message: &str| crate::records::RecordError::Input(message.into());
        if self.threads == Some(0) {
            return Err(invalid("Choose at least one worker thread."));
        }
        if spec.temperature.is_some_and(|t| !t.is_valid()) {
            return Err(invalid(
                "Choose a free-gas effective temperature start inside its bounds.",
            ));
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
            if let Some(info) = &group.subset {
                info.validate_members(&group.members)?;
            }
            if !group.density.is_valid() {
                return Err(invalid("Choose a group density start inside its bounds."));
            }
            if group
                .members
                .iter()
                .any(|&(z, a, _)| crate::types::Isotope::new(z, a).is_err())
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
        for (params, label) in [
            (self.background.as_slice(), "background coefficients"),
            (
                self.background_scales.as_slice(),
                "detector background scales",
            ),
            (self.flight_path_m.as_slice(), "flight path"),
            (self.time_zero_us.as_slice(), "time origin"),
            (instrument, "instrument parameters"),
        ] {
            if !params.iter().all(|p| p.is_valid()) {
                return Err(invalid(&format!(
                    "Choose finite starts inside the bounds for {label}."
                )));
            }
        }
        Ok(())
    }

    pub fn empty(path: FitPath) -> Self {
        Self {
            path,
            reference: None,
            region_nuisance: None,
            spectrum: SpectrumSettings::default(),
            instrument: None,
            time_zero_us: None,
            flight_path_m: None,
            background: [FitParameter::Fixed(0.); 5],
            background_scales: [FitParameter::Fixed(0.); 2],
            extend_flux_nearest: false,
            extend_response_nearest: false,
            automatic_moderator_grid: false,
            uniform_flux: false,
            nodes_per_bin: 0,
            max_iterations: 0,
            threads: None,
            pre_origin_limit: 0.,
            background_shapes: [None, None],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionNuisance {
    /// True includes the pixel in the regional nuisance fit.
    pub included: ndarray::Array2<bool>,
    pub normalization: bool,
    pub background: bool,
    /// Fit the free-gas effective temperature.
    pub temperature: bool,
}
