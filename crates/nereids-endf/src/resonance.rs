use nereids_core::types::Isotope;
use serde::{Deserialize, Serialize};

/// One-dimensional interpolation table (ENDF TAB1 record).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tab1 {
    /// Interpolation region boundaries (NBT, 1-based index of the last point in each region).
    pub boundaries: Vec<usize>,
    /// Interpolation law codes (INT) for each region.
    pub interp_codes: Vec<u32>,
    /// Data points as (x, y) pairs, sorted ascending in x.
    pub points: Vec<(f64, f64)>,
}

impl Tab1 {
    /// Interpolate under ENDF-102 section 0.5.
    ///
    /// Values outside the table take the nearest endpoint value. Equal energies define a discontinuity. The value at a discontinuity is the right limit.
    pub fn evaluate(&self, x: f64) -> f64 {
        let pts = &self.points;
        if pts.is_empty() {
            debug_assert!(
                !pts.is_empty(),
                "Tab1::evaluate called with empty points table"
            );
            return 0.0;
        }
        if !x.is_finite() {
            debug_assert!(x.is_finite(), "Tab1::evaluate: non-finite argument {x}");
            return if x > 0.0 {
                pts[pts.len() - 1].1
            } else {
                pts[0].1
            };
        }
        if x < pts[0].0 {
            return pts[0].1;
        }
        if x >= pts[pts.len() - 1].0 {
            return pts[pts.len() - 1].1;
        }

        let i = pts.partition_point(|(xi, _)| *xi <= x);
        let (x0, y0) = pts[i - 1];
        let (x1, y1) = pts[i];

        let lin_lin = || {
            let t = (x - x0) / (x1 - x0);
            y0 + t * (y1 - y0)
        };

        match self.interp_code_for_interval(i - 1) {
            1 => y0,
            3 => {
                if x0 > 0.0 && x1 > 0.0 && x > 0.0 {
                    let t = (x.ln() - x0.ln()) / (x1.ln() - x0.ln());
                    y0 + t * (y1 - y0)
                } else {
                    lin_lin()
                }
            }
            4 => {
                if y0 > 0.0 && y1 > 0.0 {
                    let t = (x - x0) / (x1 - x0);
                    (y0.ln() + t * (y1.ln() - y0.ln())).exp()
                } else {
                    lin_lin()
                }
            }
            5 => {
                if x0 > 0.0 && x1 > 0.0 && x > 0.0 && y0 > 0.0 && y1 > 0.0 {
                    let t = (x.ln() - x0.ln()) / (x1.ln() - x0.ln());
                    (y0.ln() + t * (y1.ln() - y0.ln())).exp()
                } else {
                    lin_lin()
                }
            }
            _ => lin_lin(),
        }
    }

    /// Return the ENDF interpolation code for the interval [pts[idx], pts[idx+1]].
    fn interp_code_for_interval(&self, idx: usize) -> u32 {
        for (j, &nbt) in self.boundaries.iter().enumerate() {
            if idx + 2 <= nbt {
                return self.interp_codes[j];
            }
        }
        self.interp_codes.last().copied().unwrap_or(2)
    }
}

/// Resonance formalism flag (ENDF LRF values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResonanceFormalism {
    /// Single-Level Breit-Wigner (LRF=1 with SLBW treatment, or SAMMY LRF=-1).
    SLBW,
    /// Multi-Level Breit-Wigner (LRF=2).
    MLBW,
    /// Reich-Moore (LRF=3).
    ReichMoore,
    /// R-Matrix Limited (LRF=7).
    RMatrixLimited,
    /// Unresolved Resonance Region (LRU=2).
    Unresolved,
}

/// Average widths for one (L, J) combination in the Unresolved Resonance Region.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrrJGroup {
    /// Total angular momentum J.
    pub j: f64,
    /// Neutron χ² degrees of freedom (AMUN).
    pub amun: f64,
    /// Fission χ² degrees of freedom (AMUF).
    pub amuf: f64,
    /// Tabulation energies (eV).
    pub energies: Vec<f64>,
    /// Average level spacing D (eV).
    pub d: Vec<f64>,
    /// Competitive width GX (eV).
    pub gx: Vec<f64>,
    /// Average neutron width (eV).
    pub gn: Vec<f64>,
    /// Average gamma (capture) width GG (eV).
    pub gg: Vec<f64>,
    /// Average fission width GF (eV).
    pub gf: Vec<f64>,
    /// Interpolation law for the energy table (LRF=2 only).
    #[serde(default = "default_int_code")]
    pub int_code: u32,
}

fn default_int_code() -> u32 {
    2
}

/// Average URR parameters for one L-value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrrLGroup {
    /// Orbital angular momentum quantum number.
    pub l: u32,
    /// Atomic weight ratio for this L-group.
    pub awri: f64,
    /// J-groups within this L-value.
    pub j_groups: Vec<UrrJGroup>,
}

/// Complete Unresolved Resonance Region data for one energy range (LRU=2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrrData {
    /// LSSF=1 assigns the infinitely dilute cross section to File 3.
    #[serde(default)]
    pub self_shielding_only: bool,
    /// LRF flag: 1 = single-level BWR (energy-independent widths), 2 = multi-level BWR (energy-dependent width tables).
    pub lrf: u32,
    /// Target spin I.
    pub spi: f64,
    /// Scattering radius AP in fm (converted from ENDF 10⁻¹² cm at parse time).
    pub ap: f64,
    /// Lower URR energy bound (eV).
    pub e_low: f64,
    /// Upper URR energy bound (eV).
    pub e_high: f64,
    /// L-groups (one per orbital angular momentum value).
    pub l_groups: Vec<UrrLGroup>,
}

/// Top-level container for all resonance data parsed from an ENDF file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResonanceData {
    /// The isotope this data belongs to.
    pub isotope: Isotope,
    /// ZA identifier (Z*1000 + A).
    pub za: u32,
    /// Atomic weight ratio (mass of target / neutron mass).
    pub awr: f64,
    /// Energy ranges containing resonance parameters.
    pub ranges: Vec<ResonanceRange>,
    #[serde(default)]
    pub smooth: SmoothCrossSections,
}

/// A single energy range within the resolved resonance region.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResonanceRange {
    /// Lower energy bound (eV).
    pub energy_low: f64,
    /// Upper energy bound (eV).
    pub energy_high: f64,
    /// Resolved (true) or unresolved (false).
    pub resolved: bool,
    /// Resonance formalism used in this range.
    pub formalism: ResonanceFormalism,
    /// Target spin (I).
    pub target_spin: f64,
    /// Scattering radius (fm).
    pub scattering_radius: f64,
    /// NAPS flag: scattering radius calculation control.
    #[serde(default)]
    pub naps: i32,
    /// Energy-dependent scattering radius AP(E) (fm), present when NRO=1.
    #[serde(default)]
    pub ap_table: Option<Tab1>,
    /// Spin groups for LRF=1/2/3 (L-grouped).
    pub l_groups: Vec<LGroup>,
    /// R-Matrix Limited data for LRF=7.
    pub rml: Option<Box<RmlRange>>,
    /// Unresolved Resonance Region data (LRU=2).
    #[serde(default)]
    pub urr: Option<Box<UrrData>>,
    /// R-external (background R-matrix) entries per spin group.
    #[serde(default)]
    pub r_external: Vec<RExternalEntry>,
}

/// Parameters grouped by orbital angular momentum L.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LGroup {
    /// Orbital angular momentum quantum number.
    pub l: u32,
    /// Atomic weight ratio for this group.
    pub awr: f64,
    /// Channel scattering radius for this L (fm).
    pub apl: f64,
    /// Q-value for competitive width (eV).
    #[serde(default)]
    pub qx: f64,
    /// Competitive width flag.
    #[serde(default)]
    pub lrx: i32,
    /// Individual resonances in this L-group.
    pub resonances: Vec<Resonance>,
}

/// A single resonance entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Resonance {
    /// Resonance energy (eV).
    pub energy: f64,
    /// Total angular momentum J.
    pub j: f64,
    /// Neutron width Γn (eV).
    pub gn: f64,
    /// Radiation (capture/gamma) width Γγ (eV).
    pub gg: f64,
    /// First fission width (eV).
    pub gfa: f64,
    /// Second fission width (eV).
    pub gfb: f64,
}

/// R-external (background R-matrix) parameters for a single spin group channel.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RExternalEntry {
    /// Orbital angular momentum L of the spin group.
    pub l: u32,
    /// Total angular momentum J (signed, per SAMMY convention).
    pub j: f64,
    /// Lower energy bound (eV).
    pub e_low: f64,
    /// Upper energy bound (eV).
    pub e_up: f64,
    /// Constant term in R-matrix polynomial.
    pub r_con: f64,
    /// Linear coefficient (eV⁻¹).
    pub r_lin: f64,
    /// Constant logarithmic coefficient.
    pub s_con: f64,
    /// Linear logarithmic coefficient (eV⁻¹).
    pub s_lin: f64,
    /// Quadratic coefficient (eV⁻²).
    pub r_quad: f64,
}

impl RExternalEntry {
    /// Evaluate R_ext(E) at the given energy.
    pub fn evaluate(&self, energy_ev: f64) -> f64 {
        let e = energy_ev;
        let mut r = self.r_con + self.r_lin * e + self.r_quad * e * e;

        let e_up_diff = self.e_up - e;
        let e_low_diff = e - self.e_low;
        if e_up_diff > 0.0 && e_low_diff > 0.0 {
            let log_val = (e_up_diff / e_low_diff).ln();
            r -= (self.s_con + self.s_lin * e) * log_val;
            r -= self.s_lin * (self.e_up - self.e_low);
        }

        r
    }
}

/// Particle pair definition for LRF=7 R-Matrix Limited.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParticlePair {
    /// Mass of particle a (neutron = 1.0, in neutron mass units).
    pub ma: f64,
    /// Mass of particle b (target nucleus, in neutron mass units).
    pub mb: f64,
    /// Charge number Z of particle a, as stored in the ENDF LRF=7 particle-pair list.
    pub za: f64,
    /// Charge number Z of particle b (target or recoil), as stored in ENDF LRF=7.
    pub zb: f64,
    /// Spin of particle a (1/2 for neutron).
    pub ia: f64,
    /// Spin of particle b (target spin I).
    pub ib: f64,
    /// Q-value for this reaction (eV).
    pub q: f64,
    /// ENDF penetrability flag PNT.
    pub pnt: i32,
    /// Shift factor flag.
    pub shf: i32,
    /// ENDF MT number identifying the reaction (2=elastic, 18=fission, 102=capture).
    pub mt: u32,
    /// Parity of particle a.
    pub pa: f64,
    /// Parity of particle b.
    pub pb: f64,
}

/// A single reaction channel within an LRF=7 spin group.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RmlChannel {
    /// Index into the parent `RmlRange::particle_pairs` vector.
    pub particle_pair_idx: usize,
    /// Orbital angular momentum quantum number L.
    pub l: u32,
    /// Channel spin S = |I ± 1/2|.
    pub channel_spin: f64,
    /// Channel boundary condition B.
    pub boundary: f64,
    /// Effective channel radius APE (fm), used to compute the hard-sphere phase φ_l.
    pub effective_radius: f64,
    /// True channel radius APT (fm), used to compute penetrability P_l and shift S_l.
    pub true_radius: f64,
}

/// A single resonance in LRF=7 format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RmlResonance {
    /// Resonance energy (eV).
    pub energy: f64,
    /// Signed channel widths in square-root eV for KRM=2 and eV for KRM=3.
    pub widths: Vec<f64>,
    /// Capture (gamma) width Γ_γ (eV) for KRM=3 Reich-Moore approximation.
    pub gamma_gamma: f64,
}

/// A spin group (J, π) in LRF=7 R-Matrix Limited format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpinGroup {
    /// Total angular momentum J.
    pub j: f64,
    /// Parity: +1.0 (even) or -1.0 (odd).
    pub parity: f64,
    /// Reaction channels for this spin group.
    pub channels: Vec<RmlChannel>,
    /// Resonances in this spin group.
    pub resonances: Vec<RmlResonance>,
    /// True when the ENDF file contained KBK > 0 or KPS > 0 background correction records for this spin group.
    #[serde(default)]
    pub has_background_correction: bool,
}

/// Complete R-Matrix Limited data for one energy range (LRF=7).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RmlRange {
    /// Target spin I.
    pub target_spin: f64,
    /// Atomic weight ratio (mass of target / neutron mass).
    pub awr: f64,
    /// Global scattering radius AP (fm).
    pub scattering_radius: f64,
    /// R-matrix type flag from ENDF CONT header.
    pub krm: u32,
    /// Particle pair definitions (NPP entries).
    pub particle_pairs: Vec<ParticlePair>,
    /// Spin groups (NJS entries), one per (J, π) combination.
    pub spin_groups: Vec<SpinGroup>,
}

/// File 3 cross sections in barns, indexed by reaction MT.
pub type SmoothCrossSections = std::collections::BTreeMap<u32, Tab1>;

impl ResonanceData {
    /// Total number of resonances across all ranges and groups.
    pub fn total_resonance_count(&self) -> usize {
        self.ranges.iter().map(|r| r.resonance_count()).sum()
    }
}

impl ResonanceRange {
    /// Reports whether the resonance evaluator supports this range at the lab energy in eV.
    ///
    /// A Breit-Wigner range is supported while all its competitive channels are closed.
    pub fn is_evaluable(&self, energy_ev: f64) -> bool {
        match self.formalism {
            ResonanceFormalism::Unresolved => self.urr.is_some(),
            ResonanceFormalism::RMatrixLimited => self.resolved && self.rml.is_some(),
            ResonanceFormalism::ReichMoore => self.resolved,
            ResonanceFormalism::SLBW | ResonanceFormalism::MLBW => {
                self.resolved
                    && self.l_groups.iter().all(|group| match group.lrx {
                        0 => true,
                        // ENDF-102 §D.3.1.A, Eqs. (D.123–124): Γx = 0 below E* = −QX (AWRI + 1) / AWRI.
                        1 => {
                            group.awr > 0.0 && energy_ev < -group.qx * (group.awr + 1.0) / group.awr
                        }
                        _ => false,
                    })
            }
        }
    }

    /// Scattering radius in femtometers.
    ///
    /// # Arguments
    /// * `energy_ev` — Lab-frame neutron energy in eV.
    pub fn scattering_radius_at(&self, energy_ev: f64) -> f64 {
        if let Some(table) = &self.ap_table {
            table.evaluate(energy_ev)
        } else {
            self.scattering_radius
        }
    }

    /// Total resonance count for this range (works for both LRF=1/2/3 and LRF=7).
    pub fn resonance_count(&self) -> usize {
        if let Some(rml) = &self.rml {
            rml.spin_groups.iter().map(|sg| sg.resonances.len()).sum()
        } else {
            self.l_groups.iter().map(|lg| lg.resonances.len()).sum()
        }
    }
}

impl std::fmt::Display for ResonanceData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ResonanceData(ZA={}, AWR={:.4}, ranges={}, total_resonances={})",
            self.za,
            self.awr,
            self.ranges.len(),
            self.total_resonance_count()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tab1_interpolation_laws() {
        for (i, expected) in [1.0, 6.0, 8.5, 16.0_f64.cbrt(), 4.0]
            .into_iter()
            .enumerate()
        {
            let table = Tab1 {
                boundaries: vec![2],
                interp_codes: vec![i as u32 + 1],
                points: vec![(1.0, 1.0), (4.0, 16.0)],
            };
            assert!((table.evaluate(2.0) - expected).abs() <= 4.0 * f64::EPSILON);
        }
        let table = Tab1 {
            boundaries: vec![2, 4],
            interp_codes: vec![1, 2],
            points: vec![(1.0, 1.0), (2.0, 1.0), (2.0, 4.0), (3.0, 6.0)],
        };
        assert_eq!(
            [
                table.evaluate(1.5),
                table.evaluate(2.0),
                table.evaluate(2.5)
            ],
            [1.0, 4.0, 5.0]
        );
    }

    #[test]
    fn midpoint_external_r_matrix() {
        let external = RExternalEntry {
            l: 0,
            j: 0.5,
            e_low: 1.0,
            e_up: 5.0,
            r_con: 2.0,
            r_lin: 1.0,
            r_quad: 2.0,
            s_con: 3.0,
            s_lin: 0.5,
        };
        assert_eq!(external.evaluate(3.0), 21.0);
    }
}
