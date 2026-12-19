//! Neutron cross sections in barns at laboratory energies in eV.

mod breit_wigner;
pub(crate) mod channel;
mod charged;
mod interpolation;
mod limited;
pub(crate) mod penetrability;
mod reich;
mod resolved;
mod unresolved;

use nereids_core::constants::{PIVOT_FLOOR, QUANTUM_NUMBER_EPS};
use nereids_endf::resonance::{Resonance, Tab1, TableRangeError};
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

pub(crate) enum LocalBackground<F> {
    Constant,
    Linear(CrossSections),
    Piecewise(F),
}

type Components = (f64, f64, f64, f64);

#[derive(Clone, Debug)]
pub enum CrossSectionError {
    InvalidEnergy(f64),
    TableRange {
        error: TableRangeError,
        isotope: nereids_core::types::Isotope,
        range: [f64; 2],
        broadening: Option<(f64, f64)>,
    },
    UnsupportedRange {
        energy_ev: f64,
        range_index: usize,
    },
    InvalidData(&'static str),
    InvalidRadius(String),
    Derivative(String),
    InvalidDegreesOfFreedom {
        field: &'static str,
        value: f64,
        l: u32,
        j: f64,
    },
    SourcePanelLimit {
        limit: usize,
        requested_ev: [f64; 2],
    },
}

impl std::fmt::Display for CrossSectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TableRange {
                error,
                isotope,
                range: [lo, hi],
                broadening,
            } => {
                let symbol = isotope.element_symbol().unwrap_or("?");
                write!(
                    f,
                    "{symbol}-{} File 2 range [{lo}, {hi}] eV: {error}",
                    isotope.a()
                )?;
                if let Some((energy, temperature)) = broadening {
                    write!(f, " (broadening node for {energy} eV at {temperature} K)")?;
                }
                Ok(())
            }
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
            Self::InvalidRadius(reason) | Self::Derivative(reason) => f.write_str(reason),
            Self::InvalidData(reason) => f.write_str(reason),
            Self::InvalidDegreesOfFreedom { field, value, l, j } => {
                write!(f, "invalid {field}={value} for l={l}, J={j}")
            }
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

fn table_error(
    data: &ResonanceData,
    range: &ResonanceRange,
) -> impl Fn(TableRangeError) -> CrossSectionError {
    move |error| CrossSectionError::TableRange {
        error,
        isotope: data.isotope,
        range: [range.energy_low, range.energy_high],
        broadening: None,
    }
}

fn validate_unresolved_channel(
    data: &ResonanceData,
    r: &ResonanceRange,
) -> Result<(), CrossSectionError> {
    let (lo, hi) = (r.energy_low, r.energy_high);
    if r.naps == 0 {
        return Ok(());
    }
    let (start, end) = r.ap_table.as_ref().map_or((lo, hi), |table| {
        let points = &table.points;
        (lo.max(points[0].0), hi.min(points[points.len() - 1].0))
    });
    if start > end {
        return Ok(());
    }
    let knots = r
        .ap_table
        .iter()
        .flat_map(|t| &t.points)
        .map(|p| p.0)
        .filter(|&e| start < e && e < end);
    let field = if r.naps == 1 && r.ap_table.is_some() {
        "AP(E)"
    } else {
        "AP"
    };
    for group in &r.urr.as_ref().unwrap().l_groups {
        if group.l == 0 {
            continue;
        }
        let Some(gn0) = group
            .j_groups
            .iter()
            .filter(|g| g.d.iter().any(|&d| d > 0.))
            .flat_map(|g| g.gn.iter().map(move |&n| g.amun * n))
            .filter(|&n| n > 0.)
            .min_by(f64::total_cmp)
        else {
            continue;
        };
        for e in [start, end].into_iter().chain(knots.clone()) {
            let radius = match r.naps {
                2 => r.scattering_radius,
                _ => r.scattering_radius_at(e).map_err(table_error(data, r))?,
            };
            let rho = channel::rho(e, group.awri, radius);
            let nu = if rho == 0. {
                0.
            } else {
                penetrability::penetrability(group.l, rho) / rho
            };
            if radius == 0. || (e > 0. && gn0 * e.sqrt() * nu == 0.) {
                return Err(CrossSectionError::InvalidRadius(format!(
                    "{}-{} File 2 range [{lo}, {hi}] eV: unresolved channel radius {field} at {e} eV gives zero neutron width",
                    data.isotope.element_symbol().unwrap_or("?"),
                    data.isotope.a()
                )));
            }
        }
    }
    Ok(())
}

fn pole_factors(
    e_r: f64,
    l: u32,
    awr: f64,
    channel_radius: f64,
    ap_table: Option<&Tab1>,
) -> Result<(f64, f64), TableRangeError> {
    if e_r.abs() > PIVOT_FLOOR {
        let radius_at_er = match ap_table {
            Some(t) => t.evaluate_named(e_r.abs(), "AP(E)")?,
            None => channel_radius,
        };
        let rho_r = channel::rho(e_r.abs(), awr, radius_at_er);
        Ok((
            penetrability::penetrability(l, rho_r),
            penetrability::shift_factor(l, rho_r),
        ))
    } else {
        Ok((0.0, 0.0))
    }
}

fn penetrability_at_resonance(
    e_r: f64,
    l: u32,
    awr: f64,
    channel_radius: f64,
    ap_table: Option<&Tab1>,
) -> Result<f64, TableRangeError> {
    pole_factors(e_r, l, awr, channel_radius, ap_table).map(|(p, _)| p)
}

struct SpinGroup<R> {
    j: f64,
    g_j: f64,
    resonances: Vec<R>,
}

fn group_resonances<R>(
    resonances: &[Resonance],
    spin: f64,
    build: impl Fn(&Resonance) -> Result<R, TableRangeError>,
) -> Result<Vec<SpinGroup<R>>, TableRangeError> {
    let mut groups: Vec<SpinGroup<R>> = vec![];
    for res in resonances {
        let j = res.j;
        if let Some(group) = groups
            .iter_mut()
            .find(|group| (group.j - j).abs() < QUANTUM_NUMBER_EPS)
        {
            group.resonances.push(build(res)?);
        } else {
            groups.push(SpinGroup {
                j,
                g_j: channel::statistical_weight(j, spin),
                resonances: vec![build(res)?],
            });
        }
    }
    Ok(groups)
}

enum Formalism<'a> {
    Resolved(Vec<Orbital>),
    Limited(limited::Limited<'a>),
    Unresolved(interpolation::Averages),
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
            range
                .validate_radii()
                .map_err(CrossSectionError::InvalidRadius)?;
            if !range.target_spin.is_finite()
                || range.l_groups.iter().any(|g| {
                    !g.qx.is_finite()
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
                _ => nereids_endf::parser::RECONSTRUCTION_MTS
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
                            validate_unresolved_channel(data, range)?;
                            Formalism::Unresolved(interpolation::Averages::new(urr, range, data)?)
                        }
                    }
                    ResonanceFormalism::RMatrixLimited => {
                        let rml = range.rml.as_deref().unwrap();
                        Formalism::Limited(limited::Limited::new(
                            rml,
                            range.target_spin,
                            [range.energy_low, range.energy_high],
                        )?)
                    }
                    _ => Formalism::Resolved(
                        range
                            .l_groups
                            .iter()
                            .map(|group| Orbital::new(range, group, data))
                            .collect::<Result<_, _>>()?,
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
        for plan in &self.ranges {
            let range = plan.data;
            breaks.extend([range.energy_low, range.energy_high]);
            if let Some(table) = &range.ap_table {
                breaks.extend(table.points.iter().map(|p| p.0));
            }
            for background in &range.r_external {
                breaks.extend([background.e_low, background.e_up]);
            }
            if let Formalism::Unresolved(tables) = &plan.formalism {
                breaks.extend(tables.energies());
            } else if let Some(urr) = &range.urr {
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

    /// Return integration features as energy and scale in eV.
    ///
    /// Resolved poles, including those outside the window, use natural widths.
    /// Tabulated extrema use the smaller adjacent knot spacing.
    pub fn features(&self) -> Result<Vec<(f64, f64)>, CrossSectionError> {
        let mut lines = Vec::new();
        for table in self.material.smooth.values() {
            for w in table.points.windows(3) {
                let [(lo, a), (e, b), (hi, c)] = [w[0], w[1], w[2]];
                // A half-height crossing on either adjacent interval marks a sparsely sampled extremum.
                if (b > a && b > c && a.min(c) <= b * 0.5)
                    || (b < a && b < c && b <= a.max(c) * 0.5)
                {
                    let width = (e - lo).min(hi - e);
                    if width > 0. {
                        lines.push((e, width));
                    }
                }
            }
        }
        self.append_resolved_poles(&mut lines)?;
        Ok(lines)
    }

    /// Return resolved pole energies and natural widths in eV, including poles outside the window.
    pub fn resolved_poles(&self) -> Result<Vec<(f64, f64)>, CrossSectionError> {
        let mut lines = Vec::new();
        self.append_resolved_poles(&mut lines)?;
        Ok(lines)
    }

    fn append_resolved_poles(&self, lines: &mut Vec<(f64, f64)>) -> Result<(), CrossSectionError> {
        for range in &self.ranges {
            match &range.formalism {
                Formalism::Limited(limited) => limited.features(lines)?,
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
        Ok(())
    }

    /// Evaluate energies in input order and report the first unsupported range.
    pub fn evaluate(&self, energies: &[f64]) -> Result<Vec<CrossSections>, CrossSectionError> {
        energies
            .iter()
            .map(|&energy| self.evaluate_one(energy))
            .collect()
    }

    fn background(mut smooth: impl FnMut(u32) -> Option<f64>) -> (CrossSections, bool) {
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
        let xs = CrossSections {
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
        (xs, has_smooth)
    }

    pub(crate) fn linear_increments(
        &self,
        energy: f64,
        low: f64,
        high: f64,
    ) -> Option<LocalBackground<impl Fn(f64) -> CrossSections>> {
        if self
            .material
            .ranges
            .iter()
            .any(|r| r.energy_low <= high && r.energy_high >= low)
        {
            return None;
        }
        struct Segment {
            start: f64,
            end: f64,
            left: f64,
            right: f64,
            slope: f64,
        }
        let mut tables = Vec::new();
        let mut constant = true;
        for mt in [1, 2, 102, 18, 3] {
            let Some(table) = self.material.smooth.get(&mt) else {
                continue;
            };
            let pts = &table.points;
            if pts.first()?.0 > high || pts.last()?.0 < low {
                continue;
            }
            let first = pts.partition_point(|p| p.0 <= low).checked_sub(1)?;
            let last = pts.partition_point(|p| p.0 < high);
            if last >= pts.len() {
                return None;
            }
            let mut segments = Vec::new();
            for i in first..last {
                let ((a, left), (b, y)) = (pts[i], pts[i + 1]);
                if a == b {
                    continue;
                }
                // ENDF-102 §0.5 numbers interval endpoints from one.
                let j = table.boundaries.partition_point(|&n| n < i + 2);
                let right = match table
                    .interp_codes
                    .get(j)
                    .or(table.interp_codes.last())
                    .copied()
                    .unwrap_or(2)
                {
                    1 => left,
                    2 => y,
                    _ => return None,
                };
                let slope = (right - left) / (b - a);
                if !slope.is_finite() || (slope == 0. && left != right) {
                    return None;
                }
                constant &= left == right && left == pts[first].1;
                segments.push(Segment {
                    start: a - energy,
                    end: b - energy,
                    left,
                    right,
                    slope,
                });
            }
            let center = segments.partition_point(|s| s.end <= 0.);
            segments.get(center)?;
            tables.push((mt, center, segments));
        }
        if tables.is_empty() {
            return None;
        }
        if constant {
            return Some(LocalBackground::Constant);
        }
        if tables.iter().all(|(_, _, segments)| segments.len() == 1) {
            let (slopes, _) =
                Self::background(|mt| Some(tables.iter().find(|t| t.0 == mt)?.2[0].slope));
            return Some(LocalBackground::Linear(slopes));
        }
        Some(LocalBackground::Piecewise(move |delta| {
            Self::background(|mt| {
                let (_, center, segments) = tables.iter().find(|t| t.0 == mt)?;
                let i = segments
                    .partition_point(|s| s.end <= delta)
                    .min(segments.len() - 1);
                let a = &segments[*center];
                let b = &segments[i];
                // Facing endpoints retain jumps without subtracting rounded samples.
                Some(match i.cmp(center) {
                    std::cmp::Ordering::Less => {
                        (b.right - a.left) + a.slope * a.start + b.slope * (delta - b.end)
                    }
                    std::cmp::Ordering::Greater => {
                        (b.left - a.right) + a.slope * a.end + b.slope * (delta - b.start)
                    }
                    std::cmp::Ordering::Equal => a.slope * delta,
                })
            })
            .0
        }))
    }

    /// Combine File 2 and File 3 at a positive laboratory energy in eV.
    pub fn evaluate_one(&self, energy_ev: f64) -> Result<CrossSections, CrossSectionError> {
        if !energy_ev.is_finite() || energy_ev <= 0.0 {
            return Err(CrossSectionError::InvalidEnergy(energy_ev));
        }
        let smooth = |mt| {
            self.material
                .smooth
                .get(&mt)
                .and_then(|tab| tab.evaluate(energy_ev).ok())
        };
        let (mut xs, has_smooth) = Self::background(smooth);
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
            let context = table_error(self.material, r);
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
                        add(group.evaluate(r, energy_ev).map_err(&context)?);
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
                    if let Some(ap) = &r.ap_table {
                        ap.evaluate_named(energy_ev, "AP(E)").map_err(&context)?;
                    }
                    add(urr.evaluate(energy_ev).map_err(context)?);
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
