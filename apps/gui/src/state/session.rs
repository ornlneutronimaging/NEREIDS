use super::*;
use crate::{panel_settings, quantity as q};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
enum SessionVersion {
    V1,
}

/// Only this session format has a complete settings record for each panel.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct SessionCache {
    version: SessionVersion,
    fitting_type: FittingType,
    data_type: DataType,
    input_mode: InputMode,
    fit_input: FitInput,
    calibrated: bool,
    geometry: Geometry,
    #[serde(deserialize_with = "read_settings")]
    panels: Panels,
    panels_initialized: bool,
    counts_fit_anorm: bool,
    #[serde(default)]
    pending_sample: Option<(InputMode, PathBuf)>,
    reference_source: Option<(InputMode, PathBuf)>,
    proton_charge_sample: f64,
    proton_charge_ob: f64,
    exposure_entered: bool,
    exposure_beam: Option<PathBuf>,
    isotopes: Vec<IsotopeEntry>,
    endf_library_name: String,
    resolution_enabled: bool,
    resolution_mode: ResolutionMode,
    rebin_factor: usize,
    rebin_applied: bool,
    pub(crate) counts_charge_ratio_override: Option<f64>,
    fit_energy_scale: bool,
    #[serde(deserialize_with = "read_groups")]
    pub(crate) isotope_groups: Vec<IsotopeGroupEntry>,
    temperature_bounds: nereids_io::project::settings::TemperatureBounds,
}

type Panels = Box<[nereids_analysis::FitSettings; 2]>;

fn read_settings<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Panels, D::Error> {
    let panels: Panels = serde::Deserialize::deserialize(d)?;
    for panel in panels.iter() {
        panel.validate().map_err(serde::de::Error::custom)?;
    }
    Ok(panels)
}

fn read_groups<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<IsotopeGroupEntry>, D::Error> {
    let groups: Vec<IsotopeGroupEntry> = serde::Deserialize::deserialize(d)?;
    for group in &groups {
        if let Some(info) = &group.subset {
            let members: Vec<_> = group.members.iter().map(|m| (m.z, m.a, m.ratio)).collect();
            info.validate_members(&members)
                .map_err(serde::de::Error::custom)?;
        }
    }
    Ok(groups)
}

impl ResolutionMode {
    pub(crate) fn project_fields(
        &self,
    ) -> (&'static str, Option<f64>, Option<f64>, Option<String>) {
        match self {
            Self::Moderator { .. } => ("moderator", None, None, None),
            Self::Gaussian {
                delta_t_us,
                delta_l_m,
            } => ("gaussian", *delta_t_us, *delta_l_m, None),
            Self::Tabulated { path, .. } => (
                "tabulated",
                None,
                None,
                Some(path.to_string_lossy().into_owned()),
            ),
        }
    }
}

impl SessionCache {
    /// Build a session cache from the current application state.
    pub(crate) fn from_state(state: &AppState) -> Option<Self> {
        Some(Self {
            version: SessionVersion::V1,
            fitting_type: state.fitting_type?,
            data_type: state.data_type?,
            input_mode: state.input_mode,
            fit_input: state.fit_input,
            calibrated: state.calibration.is_some(),
            geometry: state.acquisition_geometry(),
            panels: Box::new(panel_settings::saved(state).map(|mut panel| {
                panel.spectrum.excluded = Vec::new();
                panel.background_shapes = [None, None];
                panel.region_nuisance = None;
                panel
            })),
            counts_fit_anorm: state.counts_fit_anorm,
            panels_initialized: state.panels_initialized,
            pending_sample: state.pending_sample.clone(),
            reference_source: state.reference_source.clone(),
            proton_charge_sample: state.proton_charge_sample.unwrap_or_default(),
            proton_charge_ob: state.proton_charge_ob.unwrap_or_default(),
            exposure_entered: state.exposure_entered(),
            exposure_beam: state.beam_source().cloned(),
            isotopes: state.isotope_entries.clone(),
            endf_library_name: crate::widgets::design::library_name(state.endf_library).to_string(),
            resolution_enabled: state.resolution_enabled,
            resolution_mode: state.resolution_mode.clone(),
            rebin_factor: state.rebin_factor,
            rebin_applied: state.rebin_applied,
            counts_charge_ratio_override: state.counts_charge_ratio_override,
            fit_energy_scale: state.fit_energy_scale,
            temperature_bounds: panel_settings::temperature_bounds(state),
            isotope_groups: state.isotope_groups.clone(),
        })
    }

    pub(crate) fn apply_to(&self, state: &mut AppState) {
        state.pending_sample = self.pending_sample.clone();
        state.reference_source = self.reference_source.clone();
        state.exposure_beam = self.exposure_beam.clone();
        state.fitting_type = Some(self.fitting_type);
        state.data_type = Some(self.data_type);
        state.preparation_error = None;
        state.input_mode = self.input_mode;
        state.kind_override = None;
        state.geometry = self.geometry;
        state.isotope_entries.clone_from(&self.isotopes);
        state.isotope_groups.clone_from(&self.isotope_groups);
        state.endf_library =
            nereids_io::endf::EndfLibrary::from_name(&self.endf_library_name).unwrap_or_default();
        state.fit_input = self.fit_input;
        state.fit_input = state.estimator();
        let change = (self.fit_input != state.fit_input).then(|| state.panel_notice());
        state.resolution_mode.clone_from(&self.resolution_mode);
        state.resolution_enabled = self.resolution_enabled;
        state.rebin_factor = self.rebin_factor;
        state.rebin_applied = self.rebin_applied;
        state.fit_energy_scale = self.fit_energy_scale;
        state.temperature_bounds = self.temperature_bounds;
        panel_settings::restore(state, (*self.panels).clone());
        state.panels_initialized = self.panels_initialized;
        panel_settings::apply(state);
        state.counts_fit_anorm = self.counts_fit_anorm;
        let exposure = state.restore_exposure(
            self.proton_charge_sample,
            self.proton_charge_ob,
            self.counts_charge_ratio_override,
            Some(self.exposure_entered),
        );
        let response = state
            .response_missing()
            .then_some(AppState::RESPONSE_REQUIRED);
        let repeat = self
            .calibrated
            .then_some("The reference calibration is not kept. Calibrate again.");
        let notices = [repeat, response, exposure, change.as_deref()];
        if let Some(summary) = notices.into_iter().flatten().next() {
            let detail = notices.into_iter().flatten().collect::<Vec<_>>().join("\n");
            state.notices.source = GuidedStep::Load;
            state
                .notices
                .warn(summary, detail, crate::notice::Action::Review);
        }
    }

    /// Describe the cached workflow and isotope selection.
    pub(crate) fn summary(&self) -> String {
        let data = match self.data_type {
            DataType::Events => "Events",
            DataType::PreNormalized => q::COUNTS,
            DataType::Transmission => q::TRANSMISSION,
        };
        let n_iso = self.isotopes.iter().filter(|i| i.enabled).count();
        if n_iso > 0 {
            format!("{data}, {n_iso} isotope(s)")
        } else {
            data.to_string()
        }
    }
}

#[cfg(test)]
pub(crate) fn resume_session(cache: &SessionCache) -> AppState {
    let mut storage = SessionStorage(String::new());
    eframe::set_value(&mut storage, "session", cache);
    let mut resumed = AppState::default();
    eframe::get_value::<SessionCache>(&storage, "session")
        .unwrap()
        .apply_to(&mut resumed);
    resumed
}

#[cfg(test)]
struct SessionStorage(String);
#[cfg(test)]
impl eframe::Storage for SessionStorage {
    fn get_string(&self, _: &str) -> Option<String> {
        Some(self.0.clone())
    }
    fn set_string(&mut self, _: &str, value: String) {
        self.0 = value;
    }
    fn flush(&mut self) {}
}
