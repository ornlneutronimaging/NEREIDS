use super::{
    Components, CrossSectionError, ResonanceData, SpinGroup, breit_wigner as bw, channel,
    penetrability, reich,
};
use nereids_core::constants::{PIVOT_FLOOR, QUANTUM_NUMBER_EPS};
use nereids_endf::resonance::{LGroup, ResonanceFormalism, ResonanceRange, TableRangeError};

enum Groups {
    SingleLevel(Vec<bw::PrecomputedSlbwJGroup>),
    MultiLevel(Vec<bw::PrecomputedSlbwJGroup>),
    Single(Vec<SpinGroup<reich::PrecomputedResonanceSingle>>),
    Two(Vec<SpinGroup<reich::PrecomputedResonance2ch>>),
    Three(Vec<SpinGroup<reich::PrecomputedResonance3ch>>),
}

pub(super) struct Orbital {
    l: u32,
    awr: f64,
    apl: f64,
    penetration_radius: Option<f64>,
    uncovered: f64,
    groups: Groups,
}

fn covered<R>(groups: &[SpinGroup<R>]) -> f64 {
    groups.iter().map(|g| g.g_j).sum()
}

impl Orbital {
    pub(super) fn new(
        range: &ResonanceRange,
        group: &LGroup,
        data: &ResonanceData,
    ) -> Result<Self, CrossSectionError> {
        let awr = if group.awr > 0.0 { group.awr } else { data.awr };
        let l = group.l;
        let apl = group.apl;
        // ENDF-102 §2.1, D.14.
        let radius = if range.naps == 2 {
            range.scattering_radius
        } else if apl > 0. {
            apl
        } else if range.naps == 0 {
            channel::endf_channel_radius_fm(awr)
        } else {
            range.scattering_radius
        };
        let table = if range.naps == 1 && apl == 0. {
            range.ap_table.as_ref()
        } else {
            None
        };
        if !(matches!(range.naps, 0 | 1) || range.naps == 2 && range.ap_table.is_some()) {
            return Err(CrossSectionError::InvalidData(
                "unsupported resolved NRO and NAPS combination",
            ));
        }
        if !group.resonances.is_empty() {
            if let Some(t) = table {
                if t.points.iter().any(|&(_, r)| r <= 0.) {
                    return Err(CrossSectionError::InvalidData(
                        "resolved channel radius AP(E) must be positive",
                    ));
                }
            } else if radius <= 0. {
                return Err(CrossSectionError::InvalidData(
                    "resolved channel radius must be positive",
                ));
            }
        }
        let context = super::table_error(data, range);
        let spin = range.target_spin;
        let rs = &group.resonances;
        let (groups, weight) = match range.formalism {
            ResonanceFormalism::SLBW | ResonanceFormalism::MLBW => {
                let gs = bw::precompute_slbw_jgroups(rs, l, awr, radius, table, spin)
                    .map_err(context)?;
                let weight = covered(&gs);
                (
                    if range.formalism == ResonanceFormalism::SLBW {
                        Groups::SingleLevel(gs)
                    } else {
                        Groups::MultiLevel(gs)
                    },
                    weight,
                )
            }
            _ if rs.iter().any(|r| r.gfb.abs() > PIVOT_FLOOR) => {
                let gs = reich::precompute_jgroups_3ch(rs, l, awr, radius, table, spin)
                    .map_err(context)?;
                let weight = covered(&gs);
                (Groups::Three(gs), weight)
            }
            _ if rs.iter().any(|r| r.gfa.abs() > PIVOT_FLOOR) => {
                let gs = reich::precompute_jgroups_2ch(rs, l, awr, radius, table, spin)
                    .map_err(context)?;
                let weight = covered(&gs);
                (Groups::Two(gs), weight)
            }
            _ => {
                let gs = reich::precompute_jgroups_single(rs, l, awr, radius, table, spin)
                    .map_err(context)?;
                let weight = covered(&gs);
                (Groups::Single(gs), weight)
            }
        };
        // ENDF-102 §2.4.20, Eq. (2.9), includes both channel spins in 2l+1.
        let uncovered = 2.0 * f64::from(l) + 1.0 - weight;
        Ok(Self {
            l,
            awr,
            apl,
            penetration_radius: table.is_none().then_some(radius),
            uncovered,
            groups,
        })
    }

    pub(super) fn evaluate(
        &self,
        range: &ResonanceRange,
        energy: f64,
    ) -> Result<Components, TableRangeError> {
        let scattering = if self.apl > 0.0 {
            self.apl
        } else {
            range.scattering_radius_at(energy)?
        };
        let radius = self.penetration_radius.unwrap_or(scattering);
        let rho = channel::rho(energy, self.awr, radius);
        let p = penetrability::penetrability(self.l, rho);
        let phi = penetrability::phase_shift(self.l, channel::rho(energy, self.awr, scattering));
        let factor = channel::pi_over_k_squared_barns(energy, self.awr);
        let hard_sphere = 4.0 * factor * self.uncovered * phi.sin().powi(2);
        let (t, e, c, f) = match &self.groups {
            Groups::SingleLevel(gs) => bw::single_level(
                gs,
                energy,
                factor,
                p,
                phi.sin(),
                phi.cos(),
                phi.sin().powi(2),
            ),
            Groups::MultiLevel(gs) => bw::multi_level(gs, energy, factor, p, phi),
            groups => {
                let s = penetrability::shift_factor(self.l, rho);
                let external = |j: f64| {
                    range
                        .r_external
                        .iter()
                        .find(|r| r.l == self.l && (r.j - j).abs() < QUANTUM_NUMBER_EPS)
                        .map_or(0.0, |r| r.evaluate(energy))
                };
                match groups {
                    Groups::Single(gs) => sum_groups(gs, |g| {
                        reich::reich_moore_spin_group_precomputed(
                            &g.resonances,
                            energy,
                            self.awr,
                            g.g_j,
                            p,
                            s,
                            phi,
                            external(g.j),
                        )
                    }),
                    Groups::Two(gs) => sum_groups(gs, |g| {
                        reich::reich_moore_2ch_precomputed(
                            &g.resonances,
                            energy,
                            self.awr,
                            g.g_j,
                            p,
                            s,
                            phi,
                            external(g.j),
                        )
                    }),
                    Groups::Three(gs) => sum_groups(gs, |g| {
                        reich::reich_moore_3ch_precomputed(
                            &g.resonances,
                            energy,
                            self.awr,
                            g.g_j,
                            p,
                            s,
                            phi,
                            external(g.j),
                        )
                    }),
                    _ => unreachable!(),
                }
            }
        };
        Ok((t + hard_sphere, e + hard_sphere, c, f))
    }
}
fn sum_groups<R>(
    groups: &[SpinGroup<R>],
    evaluate: impl Fn(&SpinGroup<R>) -> Components,
) -> Components {
    groups
        .iter()
        .map(evaluate)
        .fold((0.0, 0.0, 0.0, 0.0), |a, b| {
            (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
        })
}
