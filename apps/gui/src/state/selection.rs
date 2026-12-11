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
pub(crate) struct IsotopeEntry {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) symbol: String,
    pub(crate) initial_density: f64,
    pub(crate) resonance_data: Option<ResonanceData>,
    pub(crate) enabled: bool,
    pub(crate) endf_status: EndfStatus,
}

impl IsotopeEntry {
    /// Clone with `endf_status` normalized to match `resonance_data` presence.
    ///
    /// Used when copying entries between contexts (Configure → FM, Configure → Detect)
    /// to avoid propagating stale `Fetching` or `Failed` statuses.
    pub(crate) fn clone_with_normalized_status(&self) -> Self {
        Self {
            z: self.z,
            a: self.a,
            symbol: self.symbol.clone(),
            initial_density: self.initial_density,
            resonance_data: self.resonance_data.clone(),
            enabled: self.enabled,
            endf_status: if self.resonance_data.is_some() {
                EndfStatus::Loaded
            } else {
                EndfStatus::Pending
            },
        }
    }
}

/// A group of isotopes sharing one density parameter (e.g., all natural W).
#[derive(Clone)]
pub(crate) struct IsotopeGroupEntry {
    pub(crate) z: u32,
    pub(crate) name: String,
    pub(crate) members: Vec<GroupMemberState>,
    pub(crate) initial_density: f64,
    pub(crate) enabled: bool,
}

/// State for a single member of an isotope group.
#[derive(Clone)]
pub(crate) struct GroupMemberState {
    pub(crate) z: u32,
    pub(crate) a: u32,
    pub(crate) symbol: String,
    pub(crate) ratio: f64,
    pub(crate) resonance_data: Option<ResonanceData>,
    pub(crate) endf_status: EndfStatus,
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
#[derive(Debug, Clone, Copy)]
pub(crate) struct RoiSelection {
    pub(crate) y_start: usize,
    pub(crate) y_end: usize,
    pub(crate) x_start: usize,
    pub(crate) x_end: usize,
}

impl RoiSelection {
    /// Check whether pixel (y, x) falls inside this ROI rectangle.
    pub(crate) fn contains(&self, y: usize, x: usize) -> bool {
        y >= self.y_start && y < self.y_end && x >= self.x_start && x < self.x_end
    }
}

/// Application UI mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UiMode {
    Guided,
    Studio,
}

/// Document tab in Studio mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum StudioDocTab {
    #[default]
    Analysis,
    ForwardModel,
    Detectability,
}

/// Fitting type chosen in the wizard (Q1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum FittingType {
    Spatial,
    Single,
}

/// Data type chosen in the wizard (Q2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum DataType {
    Events,
    PreNormalized,
    Transmission,
}

/// A single entry in the dynamic pipeline.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PipelineEntry {
    pub(crate) step: GuidedStep,
    pub(crate) optional: bool,
}

/// Step within the Guided workflow.
///
/// The discriminant values define pipeline ordering for dirty tracking:
/// earlier stages have lower values, so `min()` on the discriminant
/// gives "earliest dirty stage" semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum GuidedStep {
    Landing = 0,
    Wizard = 1,
    Configure = 2,
    Load = 3,
    Bin = 4,
    Rebin = 5,
    Normalize = 6,
    Analyze = 7,
    Results = 8,
    ForwardModel = 9,
    Detectability = 10,
}

impl GuidedStep {
    /// Numeric stage index for ordering comparisons.
    pub(super) fn stage_order(self) -> u8 {
        self as u8
    }
}

impl GuidedStep {
    /// Human-readable label for display.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Landing => "Home",
            Self::Wizard => "Setup",
            Self::Configure => "Configure",
            Self::Load => "Load",
            Self::Bin => "Bin",
            Self::Rebin => "Rebin",
            Self::Normalize => "Normalize",
            Self::Analyze => "Analyze",
            Self::Results => "Results",
            Self::ForwardModel => "Forward Model",
            Self::Detectability => "Detectability",
        }
    }

    /// Compute the pipeline steps for the given fitting type and data type.
    pub(crate) fn pipeline(fitting: FittingType, data: DataType) -> Vec<PipelineEntry> {
        let req = |s| PipelineEntry {
            step: s,
            optional: false,
        };
        let opt = |s| PipelineEntry {
            step: s,
            optional: true,
        };
        match (fitting, data) {
            (FittingType::Spatial, DataType::Events) => vec![
                req(Self::Configure),
                req(Self::Load),
                req(Self::Bin),
                req(Self::Normalize),
                req(Self::Analyze),
                req(Self::Results),
            ],
            (FittingType::Single, DataType::Events) => vec![
                req(Self::Configure),
                req(Self::Load),
                req(Self::Bin),
                req(Self::Normalize),
                req(Self::Analyze),
                req(Self::Results),
            ],
            (FittingType::Spatial, DataType::PreNormalized) => vec![
                req(Self::Configure),
                req(Self::Load),
                opt(Self::Rebin),
                req(Self::Normalize),
                req(Self::Analyze),
                req(Self::Results),
            ],
            (FittingType::Single, DataType::PreNormalized) => vec![
                req(Self::Configure),
                req(Self::Load),
                opt(Self::Rebin),
                req(Self::Normalize),
                req(Self::Analyze),
                req(Self::Results),
            ],
            (FittingType::Spatial, DataType::Transmission) => vec![
                req(Self::Configure),
                req(Self::Load),
                opt(Self::Rebin),
                req(Self::Analyze),
                req(Self::Results),
            ],
            (FittingType::Single, DataType::Transmission) => vec![
                req(Self::Configure),
                req(Self::Load),
                opt(Self::Rebin),
                req(Self::Analyze),
                req(Self::Results),
            ],
        }
    }
}

/// Theme preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThemePreference {
    Auto,
    Light,
    Dark,
}
