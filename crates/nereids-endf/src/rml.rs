use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RmlRange {
    /// Target mass in neutron masses.
    pub awr: f64,
    pub reduced_widths: bool,
    pub spin_groups: Vec<ChannelGroup>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelGroup {
    pub j: f64,
    pub parity: i8,
    pub channels: Vec<ReactionChannel>,
    pub resonances: Vec<Level>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReactionChannel {
    pub mt: u32,
    /// Pair reduced mass in neutron masses.
    pub reduced_mass: f64,
    pub charge_product: f64,
    /// Reaction Q-value in eV.
    pub q: f64,
    pub calculate_penetrability: bool,
    pub calculate_shift: bool,
    pub l: u32,
    pub channel_spin: f64,
    pub boundary: f64,
    /// Phase-shift radius in fm.
    pub effective_radius: f64,
    /// Penetrability and shift radius in fm.
    pub true_radius: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<LogarithmicBackground>,
}

/// ENDF-102 D.77, with energy limits in eV.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LogarithmicBackground {
    pub ed: f64,
    pub eu: f64,
    pub r0: f64,
    pub r1: f64,
    pub r2: f64,
    pub s0: f64,
    pub s1: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Level {
    pub energy: f64,
    /// Eliminated radiative width in eV.
    pub gamma_gamma: f64,
    /// Signed channel widths in eV, or reduced amplitudes in square-root eV when IFG is one.
    pub widths: Vec<f64>,
}
