//! Neutron cross sections in barns at laboratory energies in eV.

mod breit_wigner;
pub(crate) mod channel;
mod charged;
mod limited;
pub(crate) mod penetrability;
mod reich;
mod resolved;
mod unresolved;

use nereids_core::constants::QUANTUM_NUMBER_EPS;
use nereids_endf::resonance::Resonance;
use nereids_endf::resonance::{ResonanceData, ResonanceFormalism, ResonanceRange};
use resolved::Orbital;
use unresolved::Unresolved;

#[derive(Debug, Default, Clone, Copy)]
pub struct CrossSections {
    pub total: f64,
    pub elastic: f64,
    pub capture: f64,
    pub fission: f64,
    /// Nonelastic cross section in barns.
    pub reaction: f64,
    /// Nonelastic cross section excluding capture and fission, in barns.
    pub other_reactions: f64,
}

type Components = (f64, f64, f64, f64);

#[derive(Clone, Debug)]
pub enum CrossSectionError {
    InvalidEnergy(f64),
    UnsupportedRange {
        energy_ev: f64,
        range_index: usize,
    },
    InvalidData(&'static str),
    SourceOutsideRange {
        energy_ev: f64,
        supported_ev: [f64; 2],
    },
    SourcePanelLimit {
        limit: usize,
        requested_ev: [f64; 2],
    },
}

impl std::fmt::Display for CrossSectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEnergy(e) => {
                write!(f, "expected a positive finite neutron energy, got {e} eV")
            }
            Self::UnsupportedRange {
                energy_ev,
                range_index,
            } => write!(
                f,
                "resonance range {range_index} cannot be evaluated at {energy_ev} eV"
            ),
            Self::InvalidData(reason) => f.write_str(reason),
            Self::SourceOutsideRange {
                energy_ev,
                supported_ev,
            } => write!(
                f,
                "source energy {energy_ev} eV outside supported range {supported_ev:?} eV"
            ),
            Self::SourcePanelLimit {
                limit,
                requested_ev,
            } => write!(
                f,
                "source spectrum exceeds {limit} populated panels over {requested_ev:?} eV"
            ),
        }
    }
}

impl std::error::Error for CrossSectionError {}

struct SpinGroup<R> {
    j: f64,
    g_j: f64,
    resonances: Vec<R>,
}

fn group_resonances<R>(
    resonances: &[Resonance],
    spin: f64,
    build: impl Fn(&Resonance) -> R,
) -> Vec<SpinGroup<R>> {
    let mut groups: Vec<SpinGroup<R>> = vec![];
    for res in resonances {
        let j = res.j;
        if let Some(group) = groups
            .iter_mut()
            .find(|group| (group.j - j).abs() < QUANTUM_NUMBER_EPS)
        {
            group.resonances.push(build(res));
        } else {
            groups.push(SpinGroup {
                j,
                g_j: channel::statistical_weight(j, spin),
                resonances: vec![build(res)],
            });
        }
    }
    groups
}

enum Formalism<'a> {
    Resolved(Vec<Orbital>),
    Limited(limited::Limited<'a>),
    Unresolved(Unresolved),
    SmoothOnly,
    Unsupported,
}

struct Range<'a> {
    data: &'a ResonanceRange,
    half_open: bool,
    formalism: Formalism<'a>,
}

/// Energy-independent parameters for one ENDF material.
pub struct CrossSectionPlan<'a> {
    pub(crate) material: &'a ResonanceData,
    ranges: Vec<Range<'a>>,
    pub(crate) doppler: std::sync::Mutex<crate::doppler::Table>,
}

impl<'a> CrossSectionPlan<'a> {
    /// Prepare energy-independent resonance parameters for a material.
    pub fn new(data: &'a ResonanceData) -> Result<Self, CrossSectionError> {
        if !data.awr.is_finite() || data.awr <= 0.0 {
            return Err(CrossSectionError::InvalidData(
                "invalid material mass ratio",
            ));
        }
        for tab in data
            .smooth
            .values()
            .chain(data.ranges.iter().filter_map(|r| r.ap_table.as_ref()))
        {
            if tab.points.is_empty()
                || tab
                    .points
                    .iter()
                    .any(|(x, y)| !x.is_finite() || !y.is_finite())
                || tab.points.windows(2).any(|pair| pair[0].0 > pair[1].0)
                || tab.boundaries.len() != tab.interp_codes.len()
                || tab
                    .boundaries
                    .last()
                    .is_some_and(|&n| n != tab.points.len())
                || tab.boundaries.windows(2).any(|n| n[0] >= n[1])
                || tab.interp_codes.iter().any(|law| !(1..=5).contains(law))
            {
                return Err(CrossSectionError::InvalidData(
                    "invalid interpolation table",
                ));
            }
        }
        let mut ranges = Vec::with_capacity(data.ranges.len());
        for (i, range) in data.ranges.iter().enumerate() {
            if !range.energy_low.is_finite()
                || !range.energy_high.is_finite()
                || range.energy_high < range.energy_low
            {
                return Err(CrossSectionError::InvalidData("invalid resonance interval"));
            }
            if !range.scattering_radius.is_finite()
                || !range.target_spin.is_finite()
                || range.l_groups.iter().any(|g| {
                    !g.apl.is_finite()
                        || !g.qx.is_finite()
                        || !g.awr.is_finite()
                        || g.resonances.iter().any(|r| {
                            [r.energy, r.j, r.gn, r.gg, r.gfa, r.gfb]
                                .iter()
                                .any(|v| !v.is_finite())
                        })
                })
            {
                return Err(CrossSectionError::InvalidData(
                    "non-finite resolved parameters",
                ));
            }
            let half_open = match data.ranges.get(i + 1) {
                Some(next) if next.energy_low == range.energy_high => match next.formalism {
                    ResonanceFormalism::SLBW | ResonanceFormalism::MLBW => next.resolved,
                    _ => next.is_evaluable(next.energy_low),
                },
                _ => [1, 2, 3, 18, 102]
                    .iter()
                    .filter_map(|mt| data.smooth.get(mt))
                    .any(|t| {
                        t.points[0].0 <= range.energy_high
                            && range.energy_high < t.points[t.points.len() - 1].0
                    }),
            };
            let formalism = if !range.is_evaluable(range.energy_low) {
                Formalism::Unsupported
            } else {
                match range.formalism {
                    ResonanceFormalism::Unresolved => {
                        let urr = range.urr.as_deref().unwrap();
                        if urr.self_shielding_only {
                            Formalism::SmoothOnly
                        } else {
                            Formalism::Unresolved(Unresolved::new(urr)?)
                        }
                    }
                    ResonanceFormalism::RMatrixLimited => {
                        let rml = range.rml.as_deref().unwrap();
                        Formalism::Limited(limited::Limited::new(rml, range.target_spin)?)
                    }
                    _ => Formalism::Resolved(
                        range
                            .l_groups
                            .iter()
                            .map(|group| Orbital::new(range, group, data.awr))
                            .collect(),
                    ),
                }
            };
            ranges.push(Range {
                data: range,
                half_open,
                formalism,
            });
        }
        Ok(Self {
            material: data,
            doppler: Default::default(),
            ranges,
        })
    }

    /// Return positive table knots and range boundaries in eV for integration panels.
    pub fn integration_breaks(&self) -> Vec<f64> {
        let mut breaks = Vec::new();
        for table in self.material.smooth.values() {
            breaks.extend(table.points.iter().map(|p| p.0));
        }
        for range in &self.material.ranges {
            breaks.extend([range.energy_low, range.energy_high]);
            if let Some(table) = &range.ap_table {
                breaks.extend(table.points.iter().map(|p| p.0));
            }
            for background in &range.r_external {
                breaks.extend([background.e_low, background.e_up]);
            }
            if let Some(urr) = &range.urr {
                for l in &urr.l_groups {
                    for group in &l.j_groups {
                        breaks.extend(&group.energies);
                    }
                }
            }
        }
        breaks.retain(|e| e.is_finite() && *e > 0.);
        breaks.sort_unstable_by(f64::total_cmp);
        breaks.dedup();
        breaks
    }

    /// Return resolved resonance centres and total natural widths in eV, including out-of-window poles.
    pub fn features(&self) -> Result<Vec<(f64, f64)>, CrossSectionError> {
        let mut lines = Vec::new();
        for range in &self.ranges {
            match &range.formalism {
                Formalism::Limited(limited) => limited.features(&mut lines)?,
                Formalism::Resolved(_) => {
                    for g in &range.data.l_groups {
                        lines.extend(g.resonances.iter().map(|r| {
                            (
                                r.energy,
                                r.gn.abs() + r.gg.abs() + r.gfa.abs() + r.gfb.abs(),
                            )
                        }));
                    }
                }
                _ => {}
            }
        }
        Ok(lines)
    }

    /// Evaluate energies in input order and report the first unsupported range.
    pub fn evaluate(&self, energies: &[f64]) -> Result<Vec<CrossSections>, CrossSectionError> {
        energies
            .iter()
            .map(|&energy| self.evaluate_one(energy))
            .collect()
    }

    /// Combine File 2 and File 3 at a positive laboratory energy in eV.
    pub fn evaluate_one(&self, energy_ev: f64) -> Result<CrossSections, CrossSectionError> {
        if !energy_ev.is_finite() || energy_ev <= 0.0 {
            return Err(CrossSectionError::InvalidEnergy(energy_ev));
        }
        let smooth = |mt| {
            self.material.smooth.get(&mt).and_then(|tab| {
                let points = &tab.points;
                (energy_ev >= points[0].0 && energy_ev <= points[points.len() - 1].0)
                    .then(|| tab.evaluate(energy_ev))
            })
        };
        let file_total = smooth(1);
        let file_elastic = smooth(2);
        let file_capture = smooth(102);
        let file_fission = smooth(18);
        let nonelastic = smooth(3);
        let has_smooth = [
            file_total,
            file_elastic,
            file_capture,
            file_fission,
            nonelastic,
        ]
        .iter()
        .any(Option::is_some);
        let elastic = file_elastic.unwrap_or_default();
        let capture = file_capture.unwrap_or_default();
        let fission = file_fission.unwrap_or_default();
        let total = file_total.unwrap_or_else(|| elastic + nonelastic.unwrap_or(capture + fission));
        let reaction = nonelastic.unwrap_or(total - elastic);
        let mut xs = CrossSections {
            total,
            elastic,
            capture,
            fission,
            reaction,
            other_reactions: if nonelastic.is_some() || file_total.is_some() {
                reaction - (capture + fission)
            } else {
                0.0
            },
        };
        for (range_index, plan) in self.ranges.iter().enumerate() {
            let r = plan.data;
            if energy_ev < r.energy_low
                || energy_ev > r.energy_high
                || (plan.half_open && energy_ev == r.energy_high)
            {
                continue;
            }
            if !r.is_evaluable(energy_ev)
                || (matches!(plan.formalism, Formalism::SmoothOnly) && !has_smooth)
            {
                return Err(CrossSectionError::UnsupportedRange {
                    range_index,
                    energy_ev,
                });
            }
            let mut add = |(t, e, c, f): Components| {
                xs.total += t;
                xs.elastic += e;
                xs.capture += c;
                xs.fission += f;
                xs.reaction += match plan.formalism {
                    Formalism::Resolved(_) => c + f,
                    _ => t - e,
                };
            };
            match &plan.formalism {
                Formalism::Resolved(groups) => {
                    for group in groups {
                        add(group.evaluate(r, energy_ev));
                    }
                }
                Formalism::Limited(plan) => {
                    let limited = plan.evaluate(energy_ev)?;
                    xs.total += limited.total;
                    xs.elastic += limited.elastic;
                    xs.capture += limited.capture;
                    xs.fission += limited.fission;
                    xs.reaction += limited.reaction;
                    xs.other_reactions += limited.other_reactions;
                }
                Formalism::Unresolved(urr) => {
                    let (components, competitive) =
                        urr.evaluate(energy_ev, r.scattering_radius_at(energy_ev));
                    add(components);
                    xs.other_reactions += competitive;
                }
                Formalism::SmoothOnly => (),
                Formalism::Unsupported => {
                    return Err(CrossSectionError::UnsupportedRange {
                        range_index,
                        energy_ev,
                    });
                }
            }
        }

        Ok(xs)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod limited_tests;
