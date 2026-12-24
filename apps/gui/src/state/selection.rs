use super::*;

/// ENDF fetch lifecycle for an isotope entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum EndfStatus {
    #[default]
    Pending,
    Fetching,
    Loaded,
    Failed,
}

/// An isotope the user wants to include in the fit.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct IsotopeEntry {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) symbol: String,
    #[serde(rename = "density")]
    pub(crate) initial_density: f64,
    #[serde(skip)]
    pub(crate) resonance_data: Option<Arc<ResonanceData>>,
    pub(crate) enabled: bool,
    #[serde(skip)]
    pub(crate) endf_status: EndfStatus,
}

impl IsotopeEntry {
    /// Clone with `endf_status` normalized to match `resonance_data` presence.
    ///
    /// Used when copying entries between contexts (Configure → FM, Configure → Detect)
    /// to avoid propagating stale `Fetching` or `Failed` statuses.
    pub(crate) fn clone_with_normalized_status(&self) -> Self {
        Self {
            endf_status: if self.resonance_data.is_some() {
                EndfStatus::Loaded
            } else {
                EndfStatus::Pending
            },
            ..self.clone()
        }
    }
}

/// A group of isotopes sharing one density parameter (e.g., all natural W).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct IsotopeGroupEntry {
    #[serde(default)]
    pub(crate) subset: Option<nereids_core::types::SubsetInfo>,
    pub(crate) z: u32,
    pub(crate) name: String,
    pub(crate) members: Vec<GroupMemberState>,
    pub(crate) initial_density: f64,
    pub(crate) enabled: bool,
}

/// State for a single member of an isotope group.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct GroupMemberState {
    #[serde(default, with = "member_z")]
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) symbol: String,
    pub(crate) ratio: f64,
    #[serde(skip)]
    pub(crate) resonance_data: Option<Arc<ResonanceData>>,
    #[serde(skip)]
    pub(crate) endf_status: EndfStatus,
}

// Early sessions recorded only the group’s atomic number.
mod member_z {
    pub fn serialize<S: serde::Serializer>(z: &u32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_some(z)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
        <Option<u32> as serde::Deserialize>::deserialize(d).map(Option::unwrap_or_default)
    }
}

impl IsotopeGroupEntry {
    /// Derived ENDF status: Loaded if all members Loaded, Failed if any Failed, etc.
    pub(crate) fn overall_status(&self) -> EndfStatus {
        if self.members.is_empty() {
            return EndfStatus::Pending;
        }
        if self
            .members
            .iter()
            .all(|m| m.endf_status == EndfStatus::Loaded)
        {
            EndfStatus::Loaded
        } else if self
            .members
            .iter()
            .any(|m| m.endf_status == EndfStatus::Failed)
        {
            EndfStatus::Failed
        } else if self
            .members
            .iter()
            .any(|m| m.endf_status == EndfStatus::Fetching)
        {
            EndfStatus::Fetching
        } else {
            EndfStatus::Pending
        }
    }
}

/// ROI rectangle in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoiSelection {
    pub(crate) y_start: usize,
    pub(crate) y_end: usize,
    pub(crate) x_start: usize,
    pub(crate) x_end: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum FittingType {
    Spatial,
    Single,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum DataType {
    Events,
    PreNormalized,
    Transmission,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GuidedStep {
    Landing,
    Load,
    Configure,
    Normalize,
    Analyze,
    Results,
    ForwardModel,
    Detectability,
}

impl GuidedStep {
    pub(crate) const STEPS: [Self; 6] = [
        Self::Landing,
        Self::Load,
        Self::Configure,
        Self::Normalize,
        Self::Analyze,
        Self::Results,
    ];

    pub(super) fn stage_order(self) -> u8 {
        self as u8
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Landing => "Home",
            Self::Load => "Load",
            Self::Configure => "Set up",
            Self::Normalize => "Normalize",
            Self::Analyze => "Analyze",
            Self::Results => "Results",
            Self::ForwardModel => "Forward model",
            Self::Detectability => "Detectability",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub(crate) enum ThemePreference {
    #[default]
    Auto,
    Light,
    Dark,
}
