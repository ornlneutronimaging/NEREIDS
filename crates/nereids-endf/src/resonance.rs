use crate::background::ExternalBackground;
use crate::rml::RmlRange;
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

#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("{table} does not cover {energy_ev} eV (table [{low}, {high}] eV)")]
pub struct TableRangeError {
    pub table: &'static str,
    pub low: f64,
    pub high: f64,
    pub energy_ev: f64,
}

impl Tab1 {
    /// Interpolate under ENDF-102 section 0.5.
    ///
    /// Equal energies define a discontinuity. The value at a discontinuity is the right limit.
    ///
    /// # Errors
    /// The energy must be finite and inside the closed table interval.
    pub fn evaluate(&self, x: f64) -> Result<f64, TableRangeError> {
        self.evaluate_named(x, "TAB1")
    }

    pub fn evaluate_named(&self, x: f64, table: &'static str) -> Result<f64, TableRangeError> {
        let pts = &self.points;
        let error = TableRangeError {
            table,
            energy_ev: x,
            low: pts.first().map_or(f64::NAN, |p| p.0),
            high: pts.last().map_or(f64::NAN, |p| p.0),
        };
        let Some(&(last, value)) = pts.last() else {
            return Err(error);
        };
        if !x.is_finite() || !(pts[0].0..=last).contains(&x) {
            return Err(error);
        }
        if x == last {
            return Ok(value);
        }

        let i = pts.partition_point(|(xi, _)| *xi <= x);
        let (x0, y0) = pts[i - 1];
        let (x1, y1) = pts[i];

        let lin_lin = || {
            let t = (x - x0) / (x1 - x0);
            y0 + t * (y1 - y0)
        };

        Ok(match self.interp_code_for_interval(i - 1) {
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
        })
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
    /// Radiation χ² degrees of freedom (AMUG).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amug: Option<f64>,
    /// Competitive χ² degrees of freedom (AMUX).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amux: Option<f64>,
    /// Fission χ² degrees of freedom (AMUF).
    pub amuf: f64,
    /// Tabulation energies (eV).
    pub energies: Vec<f64>,
    /// Average level spacing D (eV).
    pub d: Vec<f64>,
    /// Competitive width GX (eV).
    pub gx: Vec<f64>,
    /// Average reduced neutron width GN0 (√eV).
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
    /// LRF=1 permits tabulated fission widths and LRF=2 permits all parameters to vary.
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
    #[serde(default)]
    pub evaluation: nereids_core::records::Evaluation,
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
    pub r_external: Vec<ExternalBackground>,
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

/// File 3 cross sections in barns, indexed by reaction MT.
pub type SmoothCrossSections = std::collections::BTreeMap<u32, Tab1>;

impl ResonanceData {
    pub fn identity(&self) -> nereids_core::records::MemberEvaluation {
        nereids_core::records::MemberEvaluation {
            isotope: self.isotope,
            evaluation: self.evaluation.clone(),
        }
    }

    /// Total number of resonances across all ranges and groups.
    pub fn total_resonance_count(&self) -> usize {
        self.ranges.iter().map(|r| r.resonance_count()).sum()
    }
}

impl ResonanceRange {
    /// Check the sign and finiteness of File 2 scattering radii in femtometers.
    pub fn validate_radii(&self) -> Result<(), String> {
        let check = |name: &str, radius: f64| {
            if radius.is_finite() && radius >= 0. {
                Ok(())
            } else {
                Err(format!(
                    "File 2 range [{}, {}] eV: invalid {name} radius {radius} fm",
                    self.energy_low, self.energy_high
                ))
            }
        };
        if let Some(urr) = &self.urr {
            check("unresolved AP", urr.ap)?;
        }
        check("AP", self.scattering_radius)?;
        for g in &self.l_groups {
            check("APL", g.apl).map_err(|e| format!("{e} for L={}", g.l))?;
        }
        if let Some(table) = &self.ap_table {
            for &(energy, radius) in &table.points {
                check("AP(E)", radius).map_err(|e| format!("{e} at {energy} eV"))?;
            }
        }
        Ok(())
    }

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
    ///
    /// # Errors
    /// The tabulated radius must cover the requested energy.
    pub fn scattering_radius_at(&self, energy_ev: f64) -> Result<f64, TableRangeError> {
        match &self.ap_table {
            Some(table) => table.evaluate_named(energy_ev, "AP(E)"),
            None => Ok(self.scattering_radius),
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
            assert!((table.evaluate(2.0).unwrap() - expected).abs() <= 4.0 * f64::EPSILON);
        }
        let table = Tab1 {
            boundaries: vec![2, 4],
            interp_codes: vec![1, 2],
            points: vec![(1.0, 1.0), (2.0, 1.0), (2.0, 4.0), (3.0, 6.0)],
        };
        for x in [1.0_f64.next_down(), 3.0_f64.next_up(), f64::NAN] {
            assert!(table.evaluate(x).is_err());
        }
        assert_eq!(
            [
                table.evaluate(1.5).unwrap(),
                table.evaluate(2.0).unwrap(),
                table.evaluate(2.5).unwrap()
            ],
            [1.0, 4.0, 5.0]
        );
    }

    #[test]
    fn midpoint_external_r_matrix() {
        let external = ExternalBackground {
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
