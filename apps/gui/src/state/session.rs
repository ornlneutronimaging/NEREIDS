mod panels;
use super::*;
use crate::quantity as q;

fn read_width_flags<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<[bool; 2]>, D::Error> {
    serde::Deserialize::deserialize(d).map(Some)
}

fn write_width_flags<S: serde::Serializer>(
    flags: &Option<[bool; 2]>,
    s: S,
) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(&flags.unwrap_or_default(), s)
}

fn read_temperature<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    let value: serde_json::Value = serde::Deserialize::deserialize(d)?;
    Ok(value.as_f64())
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ArchivedChecks {
    pub(crate) names: Vec<String>,
    pub(crate) shape: (usize, usize),
    pub(crate) path: nereids_analysis::FitPath,
    pub(crate) pixels: std::collections::BTreeMap<usize, nereids_analysis::PixelChecks>,
}

/// Preferences and pipeline selections retained across sessions.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct SessionCache {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) checks: Option<Arc<ArchivedChecks>>,
    pub(crate) fitting_type: Option<FittingType>,
    pub(crate) data_type: Option<DataType>,
    pub(crate) input_mode: InputMode,
    #[serde(default, alias = "solver_method")]
    pub(crate) fit_input: FitInput,
    /// Beamline flight path (m).
    pub(crate) flight_path_m: f64,
    /// Beamline delay (μs).
    pub(crate) delay_us: Option<f64>,
    #[serde(default)]
    offset_subtracted: Option<bool>,
    #[serde(default)]
    supplied_units: [Option<nereids_io::project::SuppliedUnit>; 2],
    /// Temperature (K).
    #[serde(default, deserialize_with = "read_temperature")]
    pub(crate) temperature_k: Option<f64>,
    #[serde(default)]
    temperature_entered: Option<bool>,
    #[serde(default)]
    unconfirmed: nereids_io::project::settings::UnconfirmedInputs,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference_source: Option<(InputMode, PathBuf)>,
    #[serde(default)]
    reference_file: Option<(Option<Arc<nereids_io::project::sources::Source>>,)>,
    #[serde(default)]
    sources: nereids_io::project::sources::Sources,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference: Option<(
        nereids_analysis::ReferenceValues,
        Vec<nereids_analysis::FitGroup>,
    )>,
    /// Proton charge sample.
    pub(crate) proton_charge_sample: f64,
    /// Proton charge open beam.
    pub(crate) proton_charge_ob: f64,
    #[serde(default)]
    exposure_entered: Option<bool>,
    /// Isotope list: (z, a, symbol, density, enabled).
    pub(crate) isotopes: Vec<CachedIsotope>,
    /// Selected ENDF library name.
    pub(crate) endf_library_name: String,
    #[serde(default)]
    resolution_enabled: bool,
    /// Pulse family or explicit no broadening.
    pub(crate) resolution_kind: String,
    #[serde(default)]
    moderator_nearest: bool,
    #[serde(default)]
    moderator_automatic: bool,
    #[serde(default)]
    moderator: Option<([Option<f64>; 6], (f64, f64, usize, usize))>,
    /// Gaussian Δt (μs), only used when resolution_kind == "gaussian".
    pub(crate) resolution_delta_t_us: f64,
    /// Gaussian ΔL (m), only used when resolution_kind == "gaussian".
    pub(crate) resolution_delta_l_m: f64,
    #[serde(
        default,
        deserialize_with = "read_width_flags",
        serialize_with = "write_width_flags",
        skip_serializing_if = "Option::is_none"
    )]
    widths_unset: Option<[bool; 2]>,
    /// Tabulated resolution file path (if applicable).
    pub(crate) resolution_path: Option<String>,
    /// Energy rebin factor (1 = no rebinning).
    #[serde(default = "default_rebin_factor")]
    pub(crate) rebin_factor: usize,
    /// Whether rebinning has been applied.
    #[serde(default)]
    pub(crate) rebin_applied: bool,
    #[serde(default, skip_serializing, alias = "background_enabled")]
    pub(crate) transmission_background: bool,
    #[serde(default)]
    background: Option<[nereids_analysis::Param; 5]>,
    #[serde(default)]
    counts_background: Option<[nereids_analysis::Param; 5]>,
    #[serde(default, alias = "kl_background_enabled")]
    pub(crate) counts_fit_anorm: bool,
    /// Vary the multiplicative baseline.
    #[serde(default)]
    pub(crate) baseline_enabled: bool,
    #[serde(default)]
    pub(crate) counts_charge_ratio_override: Option<f64>,
    #[serde(default, skip_serializing)]
    #[serde(rename = "kl_c_ratio")]
    legacy_charge_ratio: Option<f64>,
    /// Fit time-zero and flight-path corrections.
    #[serde(default)]
    pub(crate) fit_energy_scale: bool,
    /// Optional fitted energy interval in eV.
    #[serde(default)]
    pub(crate) fit_energy_range: Option<(f64, f64)>,
    /// Grouped isotope selections whose resonance data must be fetched on restore.
    #[serde(default, deserialize_with = "read_groups")]
    pub(crate) isotope_groups: Vec<CachedGroupEntry>,
    #[serde(
        default,
        deserialize_with = "read_panels",
        skip_serializing_if = "Option::is_none"
    )]
    panel_groups: Option<PanelGroups>,
    #[serde(default)]
    panels: Option<panels::Panels>,
}

type PanelGroups = [Vec<nereids_analysis::FitGroup>; 2];

fn read_panels<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<PanelGroups>, D::Error> {
    let panels: Option<PanelGroups> = serde::Deserialize::deserialize(d)?;
    for group in panels.iter().flatten().flatten() {
        if let Some(info) = &group.subset {
            info.validate_members(&group.members)
                .map_err(serde::de::Error::custom)?;
        }
    }
    Ok(panels)
}

fn read_groups<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<CachedGroupEntry>, D::Error> {
    let groups: Vec<CachedGroupEntry> = serde::Deserialize::deserialize(d)?;
    for group in &groups {
        if let Some(info) = &group.subset {
            let members: Vec<_> = group
                .members
                .iter()
                .map(|m| (m.z.unwrap_or(group.z), m.a, m.ratio))
                .collect();
            info.validate_members(&members)
                .map_err(serde::de::Error::custom)?;
        }
    }
    Ok(groups)
}

fn default_rebin_factor() -> usize {
    1
}

/// A cached isotope entry (serializable).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct CachedIsotope {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) symbol: String,
    pub(crate) density: f64,
    pub(crate) enabled: bool,
}

/// A cached isotope group entry (serializable, without resonance data).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct CachedGroupEntry {
    #[serde(default)]
    pub(crate) subset: Option<nereids_core::types::SubsetInfo>,
    pub(crate) z: u32,
    pub(crate) name: String,
    pub(crate) members: Vec<CachedGroupMember>,
    pub(crate) initial_density: f64,
    pub(crate) enabled: bool,
}

/// A cached group member (serializable, without resonance data).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct CachedGroupMember {
    #[serde(default)]
    pub(crate) z: Option<u32>,
    pub(crate) a: u32,
    pub(crate) symbol: String,
    pub(crate) ratio: f64,
}

impl SessionCache {
    /// Build a session cache from the current application state.
    pub(crate) fn from_state(state: &AppState) -> Option<Self> {
        if state.fitting_type.is_none() || state.data_type.is_none() {
            return None;
        }
        Some(Self {
            checks: match &state.spatial_result {
                Some(view) => view
                    .report
                    .as_ref()
                    .filter(|m| !m.pixel_checks.is_empty())
                    .map(|m| {
                        Arc::new(ArchivedChecks {
                            names: m.names.clone(),
                            shape: m.status.dim(),
                            path: m.provenance.settings.path,
                            pixels: m.pixel_checks.clone(),
                        })
                    }),
                None => state.archived_checks.clone(),
            },
            fitting_type: state.fitting_type,
            data_type: state.data_type,
            input_mode: state.input_mode,
            fit_input: state.fit_input,
            flight_path_m: state.geometry.flight_path_m.unwrap_or_default(),
            delay_us: state.geometry.time_zero_us,
            offset_subtracted: state.offset_subtracted,
            supplied_units: crate::guided::load::units::Choices::linked(state),
            temperature_k: state.temperature_k,
            temperature_entered: Some(state.temperature_k.is_some()),
            unconfirmed: state.unconfirmed_inputs(),
            reference_source: state.reference_source.as_ref().map(|m| m.origin.clone()),
            reference_file: state.reference_source.as_ref().map(|m| (m.source.clone(),)),
            sources: state.linked_sources(),
            reference: Some((state.reference.clone(), state.reference_groups.clone())),
            proton_charge_sample: state.proton_charge_sample.unwrap_or_default(),
            proton_charge_ob: state.proton_charge_ob.unwrap_or_default(),
            exposure_entered: Some(state.exposure_entered()),
            isotopes: state
                .isotope_entries
                .iter()
                .map(|e| CachedIsotope {
                    z: e.z,
                    a: e.a,
                    symbol: e.symbol.clone(),
                    density: e.initial_density,
                    enabled: e.enabled,
                })
                .collect(),
            endf_library_name: crate::widgets::design::library_name(state.endf_library).to_string(),
            resolution_enabled: state.resolution_enabled,
            moderator_automatic: state.resolution_mode.automatic_grid(),
            moderator_nearest: matches!(
                state.resolution_mode,
                ResolutionMode::Moderator { nearest: true, .. }
            ),
            moderator: match &state.resolution_mode {
                ResolutionMode::Moderator { shape, grid, .. } => Some((*shape, *grid)),
                _ => None,
            },
            resolution_kind: match &state.resolution_mode {
                _ if matches!(
                    state.transmission_settings.instrument,
                    Some(nereids_analysis::TransmissionInstrument::NoBroadening)
                ) =>
                {
                    "no_broadening".into()
                }
                ResolutionMode::Moderator { .. } => "moderator".into(),
                ResolutionMode::Gaussian { .. } => "gaussian".to_string(),
                ResolutionMode::Tabulated { .. } => "tabulated".to_string(),
            },
            widths_unset: Some(match &state.resolution_mode {
                ResolutionMode::Gaussian {
                    delta_t_us,
                    delta_l_m,
                } => [delta_t_us.is_none(), delta_l_m.is_none()],
                _ => [true, true],
            }),
            resolution_delta_t_us: match &state.resolution_mode {
                ResolutionMode::Gaussian { delta_t_us, .. } => delta_t_us.unwrap_or_default(),
                _ => 0.0,
            },
            resolution_delta_l_m: match &state.resolution_mode {
                ResolutionMode::Gaussian { delta_l_m, .. } => delta_l_m.unwrap_or_default(),
                _ => 0.0,
            },
            resolution_path: match &state.resolution_mode {
                ResolutionMode::Tabulated { path, .. } => Some(path.to_string_lossy().to_string()),
                _ => None,
            },
            rebin_factor: state.rebin_factor,
            rebin_applied: state.rebin_applied,
            transmission_background: false,
            background: Some(state.transmission_settings.background),
            counts_background: Some(state.counts_settings.background),
            counts_fit_anorm: state.counts_fit_anorm,
            baseline_enabled: state.baseline_enabled,
            counts_charge_ratio_override: state.counts_charge_ratio_override,
            legacy_charge_ratio: None,
            fit_energy_scale: state.fit_energy_scale,
            fit_energy_range: state.fit_energy_range,
            panels: Some(panels::Panels::read(state)),
            panel_groups: state.panels_initialized.then(|| {
                let counts = if state.fit_input == FitInput::RawCounts {
                    crate::panel_settings::counts(state).spectrum.groups
                } else {
                    state.counts_settings.spectrum.groups.clone()
                };
                [
                    crate::panel_settings::transmission(state).spectrum.groups,
                    counts,
                ]
            }),
            isotope_groups: state
                .isotope_groups
                .iter()
                .map(|g| CachedGroupEntry {
                    subset: g.subset.clone(),
                    z: g.z,
                    name: g.name.clone(),
                    members: g
                        .members
                        .iter()
                        .map(|m| CachedGroupMember {
                            z: Some(m.z),
                            a: m.a,
                            symbol: m.symbol.clone(),
                            ratio: m.ratio,
                        })
                        .collect(),
                    initial_density: g.initial_density,
                    enabled: g.enabled,
                })
                .collect(),
        })
    }

    /// Apply cached settings to app state (restores pipeline + config).
    pub(crate) fn apply_to(&self, state: &mut AppState) {
        use nereids_io::project::sources::Source;
        state.archived_checks.clone_from(&self.checks);
        state.sources = self.sources.clone();
        let changed = self.restore_measurement(state);
        (state.reference, state.reference_groups) = self.reference.clone().unwrap_or_default();
        state.unconfirmed = self.unconfirmed;
        state.unconfirmed.missing_reference |= self.reference.is_none()
            && (!self.isotopes.is_empty() || !self.isotope_groups.is_empty());
        state.fitting_type = self.fitting_type;
        state.data_type = self.data_type;
        state.preparation_error = None;
        state.input_mode = self.input_mode;
        state.kind_override = None;
        state.angles = Default::default();
        state.units = Default::default();
        state.units.answers = self.supplied_units.clone();
        state.tiff = Default::default();
        state.geometry.flight_path_m = (self.flight_path_m > 0.).then_some(self.flight_path_m);
        state.geometry.time_zero_us = self.delay_us;
        let origin = state.restore_offset(self.offset_subtracted);
        state.fit_input = FitInput::from_source(state.input_mode);
        let active = usize::from(state.fit_input == FitInput::RawCounts);
        let recorded = usize::from(self.fit_input == FitInput::RawCounts);
        let held = &mut state.unconfirmed.temperatures;
        held[recorded] = match self.temperature_entered {
            None => self.temperature_k,
            Some(false) => held[recorded],
            Some(true) => None,
        };
        let mut messages = Vec::new();
        for (slot, panel) in held.iter_mut().zip(["Transmission", "Counts"]) {
            if let Some(msg) = nereids_io::project::settings::temperature_notice(*slot, panel) {
                messages.push(msg);
            } else {
                *slot = None;
            }
        }
        let message = messages.join("\n");
        let temperature = (!message.is_empty()).then_some(message.as_str());
        state.temperature_k = self.temperature_k.filter(|_| {
            held[active].is_none()
                && held[recorded].is_none()
                && self.temperature_entered != Some(false)
        });

        state.isotope_entries = self
            .isotopes
            .iter()
            .map(|c| IsotopeEntry {
                z: c.z,
                a: c.a,
                symbol: c.symbol.clone(),
                initial_density: c.density,
                resonance_data: None,
                enabled: c.enabled,
                endf_status: EndfStatus::Pending,
            })
            .collect();

        state.isotope_groups = self
            .isotope_groups
            .iter()
            .map(|g| IsotopeGroupEntry {
                subset: g.subset.clone(),
                z: g.z,
                name: g.name.clone(),
                members: g
                    .members
                    .iter()
                    .map(|m| GroupMemberState {
                        z: m.z.unwrap_or(g.z),
                        a: m.a,
                        symbol: m.symbol.clone(),
                        ratio: m.ratio,
                        resonance_data: None,
                        endf_status: EndfStatus::Pending,
                    })
                    .collect(),
                initial_density: g.initial_density,
                enabled: g.enabled,
            })
            .collect();

        state.endf_library =
            nereids_io::endf::EndfLibrary::from_name(&self.endf_library_name).unwrap_or_default();

        state.resolution_enabled = self.resolution_enabled;
        let dt = self.resolution_delta_t_us;
        let dl = self.resolution_delta_l_m;
        let unset = self.widths_unset.unwrap_or([dt == 0. && dl == 0.; 2]);
        state.resolution_mode = match (self.resolution_kind.as_str(), &self.resolution_path) {
            ("moderator", _) => {
                self.moderator
                    .map_or_else(ResolutionMode::moderator, |(shape, grid)| {
                        ResolutionMode::Moderator {
                            shape,
                            grid,
                            automatic: self.moderator_automatic,
                            nearest: self.moderator_nearest,
                        }
                    })
            }
            ("tabulated", Some(path)) => ResolutionMode::Tabulated {
                path: PathBuf::from(path),
                source: state
                    .sources
                    .pulse
                    .clone()
                    .or_else(|| Source::baseline(std::path::Path::new(path))),
                data: None,
                error: None,
            },
            _ => ResolutionMode::Gaussian {
                delta_t_us: (!unset[0]).then_some(dt),
                delta_l_m: (!unset[1]).then_some(dl),
            },
        };

        let instrument = if self.resolution_enabled {
            state.resolution_mode.instrument()
        } else {
            (self.resolution_kind == "no_broadening")
                .then_some(nereids_analysis::TransmissionInstrument::NoBroadening)
        };
        state.transmission_settings.instrument = instrument.clone();
        state.counts_settings.instrument = instrument;
        state.rebin_factor = self.rebin_factor;
        state.rebin_applied = self.rebin_applied;

        if let Some(background) = self.counts_background {
            state.counts_settings.background = background;
        }
        if let Some(background) = self.background {
            state.transmission_settings.background = background;
        } else if self.transmission_background {
            state.transmission_settings.background[..3]
                .fill(nereids_analysis::defaults::background(0., true));
        }
        state.counts_fit_anorm = self.counts_fit_anorm;
        state.baseline_enabled = self.baseline_enabled;
        let ratio = self
            .counts_charge_ratio_override
            .or_else(|| self.legacy_charge_ratio.filter(|&c| c != 1.0));
        let exposure = state.restore_exposure(
            self.proton_charge_sample,
            self.proton_charge_ob,
            ratio,
            self.exposure_entered,
        );
        state.unconfirmed = state.unconfirmed_inputs();
        let reference = state
            .unconfirmed
            .missing_reference
            .then_some(AppState::REFERENCE_REQUIRED);
        let response = state
            .response_missing()
            .then_some(AppState::RESPONSE_REQUIRED);
        if let Some(summary) = response
            .or(exposure)
            .or(temperature)
            .or(reference)
            .or(origin)
            .or(changed.as_ref().map(|_| "Check the saved source files."))
        {
            let detail = [
                exposure,
                response,
                temperature,
                reference,
                origin,
                changed.as_deref(),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("\n");
            state
                .notices
                .warn(summary, detail, crate::notice::Action::Review);
        }
        state.fit_energy_scale = self.fit_energy_scale;
        state.fit_energy_range = self.fit_energy_range;
        if let Some([transmission, counts]) = &self.panel_groups {
            crate::panel_settings::initialize(state);
            state
                .transmission_settings
                .spectrum
                .groups
                .clone_from(transmission);
            state.counts_settings.spectrum.groups.clone_from(counts);
        }
        if self.temperature_entered.is_some()
            && let Some(panels) = &self.panels
        {
            panels.apply(state);
            if state.unconfirmed.temperatures[active].is_some() {
                state.temperature_k = None;
            }
        }
        if state.unconfirmed.temperatures[1 - active].is_some() {
            crate::panel_settings::initialize(state);
            let panels = [&mut state.transmission_settings, &mut state.counts_settings];
            panels[1 - active].spectrum.temperature = None;
        }
    }

    /// Describe the cached workflow and isotope selection.
    pub(crate) fn summary(&self) -> String {
        let data = match self.data_type {
            Some(DataType::Events) => "Events",
            Some(DataType::PreNormalized) => q::COUNTS,
            Some(DataType::Transmission) => q::TRANSMISSION,
            None => "Unknown",
        };
        let n_iso = self.isotopes.iter().filter(|i| i.enabled).count();
        if n_iso > 0 {
            format!("{data}, {n_iso} isotope(s)")
        } else {
            data.to_string()
        }
    }
}

impl AppState {
    pub(crate) fn exposure_entered(&self) -> bool {
        self.proton_charge_sample.is_some()
            || self.proton_charge_ob.is_some()
            || self.counts_charge_ratio_override.is_some()
    }

    pub(crate) fn unconfirmed_inputs(&self) -> nereids_io::project::settings::UnconfirmedInputs {
        let mut held = self.unconfirmed;
        if self.panels_initialized {
            let other = usize::from(self.fit_input != FitInput::RawCounts);
            let panels = [&self.transmission_settings, &self.counts_settings];
            if panels[other].spectrum.temperature.is_some() {
                held.temperatures[other] = None;
            }
        }
        if self.temperature_k.is_some() {
            held.temperatures[usize::from(self.fit_input == FitInput::RawCounts)] = None;
        }
        held.unit_charges &= !self.exposure_entered();
        if held.missing_reference {
            let panel = match self.fit_input {
                FitInput::RawCounts => &self.counts_settings,
                FitInput::NormalizedTransmission => &self.transmission_settings,
            };
            let groups = crate::panel_settings::groups(self, &panel.spectrum);
            held.missing_reference = groups.is_empty()
                || !self.reference_matches(&groups)
                || self.reference.temperature_k.is_none()
                || self.reference.densities.iter().any(Option::is_none);
        }
        held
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
#[cfg(test)]
pub(crate) fn session_temperature_round_trip(state: &mut AppState) {
    crate::app::session_versions(&SessionCache::from_state(state).unwrap());
    let mut storage = SessionStorage(String::new());
    let previous = state.geometry.time_zero_us;
    state.geometry.time_zero_us = Some(0.);
    for saved in [Some(false), Some(true), None] {
        let mut cache = SessionCache::from_state(state).unwrap();
        cache.input_mode = InputMode::Hdf5Histogram;
        cache.offset_subtracted = saved;
        eframe::set_value(&mut storage, "session", &cache);
        let mut resumed = AppState::default();
        eframe::get_value::<SessionCache>(&storage, "session")
            .unwrap()
            .apply_to(&mut resumed);
        assert_eq!(resumed.geometry.time_zero_us, Some(0.));
        assert_eq!(resumed.offset_subtracted, saved);
        assert_eq!(
            resumed.notices.latest.detail.contains("file offset"),
            saved.is_none()
        );
    }
    let mut cache = SessionCache::from_state(state).unwrap();
    cache.input_mode = InputMode::TiffPair;
    cache.offset_subtracted = None;
    let resumed = resume_session(&cache);
    assert_eq!(resumed.geometry.time_zero_us, Some(0.));
    assert!(!resumed.notices.latest.detail.contains("file offset"));
    state.geometry.time_zero_us = previous;
    for value in [None, Some(293.6), Some(296.), Some(307.5)] {
        state.temperature_k = value;
        let cache = SessionCache::from_state(state).unwrap();
        eframe::set_value(&mut storage, "session", &cache);
        let resume = |storage: &SessionStorage| {
            let mut resumed = AppState::default();
            eframe::get_value::<SessionCache>(storage, "session")
                .unwrap()
                .apply_to(&mut resumed);
            resumed
        };
        assert_eq!(resume(&storage).temperature_k, value);
        if let Some(t) = value {
            storage.0 = storage
                .0
                .replace("temperature_entered:Some(true),", "")
                .replace(
                    &format!("temperature_k:Some({t:?})"),
                    &format!("temperature_k:{t:?}"),
                );
            assert!(storage.0.contains(&format!("temperature_k:{t:?}")));
            let mut resumed = resume(&storage);
            for _ in 0..2 {
                assert_eq!(resumed.temperature_k, value.filter(|&v| v == 307.5));
                assert_eq!(
                    resumed.notices.latest.detail.contains(&format!("{t} K")),
                    t != 307.5
                );
                resumed = resume_session(&SessionCache::from_state(&resumed).unwrap());
            }
            assert_eq!(
                resumed.notices.latest.detail.contains(&format!("{t} K")),
                t != 307.5
            );
            resumed.temperature_k = value;
            let confirmed = resume_session(&SessionCache::from_state(&resumed).unwrap());
            assert_eq!(confirmed.temperature_k, value);
            assert!(!confirmed.notices.latest.detail.contains(&format!("{t} K")));
        }
    }
    use FitInput::{NormalizedTransmission, RawCounts};
    for (i, first, second) in [
        (0, NormalizedTransmission, RawCounts),
        (1, RawCounts, NormalizedTransmission),
    ] {
        let mut cache = SessionCache::from_state(state).unwrap();
        cache.temperature_k = None;
        cache.panels = None;
        cache.temperature_entered = Some(false);
        cache.fit_input = first;
        cache.input_mode = if first == RawCounts {
            InputMode::TiffPair
        } else {
            InputMode::TransmissionTiff
        };
        let held = [Some(296.), Some(293.6)];
        cache.unconfirmed.temperatures = held;
        let mut other_panel = cache.clone();
        other_panel.fit_input = second;
        other_panel.temperature_entered = Some(true);
        other_panel.temperature_k = Some(321.);
        let restored = resume_session(&other_panel);
        assert_eq!(restored.fit_input, first);
        assert_eq!(restored.temperature_k, None);
        assert_eq!(restored.unconfirmed.temperatures[i], held[i]);
        let mut s = resume_session(&cache);
        s.temperature_k = Some(321.);
        let mut resumed = resume_session(&SessionCache::from_state(&s).unwrap());
        assert_eq!(resumed.unconfirmed.temperatures[i], None);
        assert_eq!(resumed.unconfirmed.temperatures[1 - i], held[1 - i]);
        assert!(
            resumed
                .notices
                .latest
                .detail
                .contains(&format!("{} K", held[1 - i].unwrap()))
        );
        resumed.set_fit_input(second);
        assert_eq!(resumed.temperature_k, None);
        let mut switched = resume_session(&SessionCache::from_state(&resumed).unwrap());
        assert_eq!(switched.unconfirmed.temperatures[1 - i], held[1 - i]);
        switched.set_fit_input(first);
        let other = resume_session(&SessionCache::from_state(&switched).unwrap());
        assert!(
            other
                .notices
                .latest
                .detail
                .contains(&format!("{} K", held[1 - i].unwrap()))
        );
    }
    let presets = [Some(296.), Some(293.6)];
    for (first, second, held) in [
        (RawCounts, NormalizedTransmission, [None; 2]),
        (RawCounts, NormalizedTransmission, presets),
        (NormalizedTransmission, RawCounts, presets),
    ] {
        let mut pair = AppState {
            fitting_type: state.fitting_type,
            data_type: state.data_type,
            fit_input: first,
            ..Default::default()
        };
        pair.input_mode = if second == RawCounts {
            InputMode::TiffPair
        } else {
            InputMode::TransmissionTiff
        };
        pair.unconfirmed.temperatures = held;
        pair.temperature_k = Some(412.5);
        pair.fit_temperature = true;
        pair.fit_energy_range = Some((2., 4.));
        pair.normalization_reference_ev = Some(3.);
        pair.baseline_enabled = true;
        pair.set_fit_input(second);
        pair.temperature_k = Some(500.);
        pair.fit_temperature = false;
        pair.fit_energy_range = Some((6., 8.));
        pair.normalization_reference_ev = Some(7.);
        pair.baseline_enabled = false;
        let mut saved = resume_session(&SessionCache::from_state(&pair).unwrap());
        assert_eq!(saved.temperature_k, Some(500.));
        saved.set_fit_input(first);
        assert_eq!(saved.temperature_k, Some(412.5));
        assert_eq!(saved.unconfirmed.temperatures, [None, None]);
        assert!(saved.fit_temperature && saved.baseline_enabled);
        assert_eq!(saved.fit_energy_range, Some((2., 4.)));
        assert_eq!(saved.normalization_reference_ev, Some(3.));
        saved.set_fit_input(second);
        assert_eq!(saved.temperature_k, Some(500.));
        assert!(!saved.fit_temperature && !saved.baseline_enabled);
    }
    let mut legacy = SessionCache::from_state(state).unwrap();
    legacy.temperature_k = Some(296.);
    legacy.temperature_entered = None;
    legacy.fit_input = RawCounts;
    let mut s = resume_session(&legacy);
    s.set_fit_input(NormalizedTransmission);
    let switched = resume_session(&SessionCache::from_state(&s).unwrap());
    assert!(switched.notices.latest.detail.contains("Counts held 296 K"));
    state.temperature_k = None;
}
