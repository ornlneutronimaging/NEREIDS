use super::{Components, CrossSectionError, channel, penetrability};
use nereids_endf::resonance::{ResonanceRange, Tab1, TableRangeError, UrrData};
use std::f64::consts::PI;

enum Parameter {
    Constant(f64),
    Tabulated(Tab1),
}

impl Parameter {
    fn value(&self, energy: f64, name: &'static str) -> Result<f64, TableRangeError> {
        match self {
            Self::Constant(value) => Ok(*value),
            Self::Tabulated(table) => table.evaluate_named(energy, name),
        }
    }
}

struct AverageGroup {
    l: u32,
    awr: f64,
    weight: f64,
    potential_weight: f64,
    widths: [Vec<(f64, f64)>; 4],
    amun: f64,
    spacing: Parameter,
    neutron: Parameter,
    capture: Parameter,
    fission: Parameter,
    competitive: Parameter,
}

/// Infinitely dilute File 2 averages.
pub(super) struct Unresolved {
    groups: Vec<AverageGroup>,
}

fn distribution(dof: f64, rule: &[(f64, f64)]) -> Vec<(f64, f64)> {
    if dof == 0.0 {
        return vec![(1.0, 1.0)];
    }
    let shape = dof / 2.0;
    let norm = 2.0 * shape.powf(shape) / libm::tgamma(shape);
    rule.iter()
        .map(|&(node, weight)| {
            let t = 0.5 * (node + 1.0);
            let x = 10.0 * t * t;
            let density = norm * x.powf(dof - 1.0) * (-shape * x * x).exp();
            (x * x, weight * 10.0 * t * density)
        })
        .collect()
}

impl AverageGroup {
    // ENDF-102 D.89–D.90.
    fn averages(&self, means: [f64; 4]) -> [f64; 4] {
        let nodes = |i: usize| -> &[(f64, f64)] {
            if means[i] == 0.0 {
                &[(1.0, 1.0)]
            } else {
                &self.widths[i]
            }
        };
        let mut sum = [0.0; 4];
        for &(n, wn) in nodes(0) {
            for &(g, wg) in nodes(1) {
                for &(f, wf) in nodes(2) {
                    for &(x, wx) in nodes(3) {
                        let widths = [n * means[0], g * means[1], f * means[2], x * means[3]];
                        let weight = wn * wg * wf * wx * widths[0] / widths.iter().sum::<f64>();
                        for i in 0..4 {
                            sum[i] += weight * widths[i];
                        }
                    }
                }
            }
        }
        sum
    }
}

impl Unresolved {
    pub(super) fn new(urr: &UrrData) -> Result<Self, CrossSectionError> {
        let mut groups = Vec::new();
        let rule = crate::resolution::gauss_legendre(48)
            .map_err(|_| CrossSectionError::InvalidData("invalid width quadrature"))?;
        let constant = match urr.lrf {
            1 => true,
            2 => false,
            _ => {
                return Err(CrossSectionError::InvalidData(
                    "unsupported unresolved formalism",
                ));
            }
        };
        for orbital in &urr.l_groups {
            if !orbital.awri.is_finite() || orbital.awri <= 0.0 || !urr.spi.is_finite() {
                return Err(CrossSectionError::InvalidData(
                    "invalid unresolved mass ratio or spin",
                ));
            }
            for (index, g) in orbital.j_groups.iter().enumerate() {
                let law = if constant { 2 } else { g.int_code };
                let (amug, amux) = match (urr.lrf, g.amug, g.amux) {
                    (1, _, _) => (0., 0.),
                    (_, Some(gg), Some(gx)) => (gg, gx),
                    _ => return Err(CrossSectionError::InvalidData("missing LRF=2 AMUG or AMUX")),
                };
                let dof = [g.amun, amug, g.amuf, amux];
                let valid = |v, max| v == 0.0 || (1.0..=max).contains(&v);
                for (field, value, allowed) in [
                    ("AMUN", g.amun, matches!(g.amun, 1.0 | 2.0)),
                    ("AMUG", amug, valid(amug, 4.0)),
                    ("AMUF", g.amuf, valid(g.amuf, 4.0)),
                    ("AMUX", amux, valid(amux, 2.0)),
                ] {
                    if !allowed {
                        return Err(CrossSectionError::InvalidDegreesOfFreedom {
                            field,
                            value,
                            l: orbital.l,
                            j: g.j,
                        });
                    }
                }
                if !g.j.is_finite()
                    || !(1..=5).contains(&law)
                    || g.energies.iter().any(|x| !x.is_finite())
                    || g.energies.windows(2).any(|e| e[0] >= e[1])
                {
                    return Err(CrossSectionError::InvalidData(
                        "invalid unresolved interpolation grid",
                    ));
                }
                let table =
                    |values: &[f64], constant: bool| -> Result<Parameter, CrossSectionError> {
                        let energies = &g.energies;
                        if values.is_empty()
                            || values.len() != if constant { 1 } else { energies.len() }
                            || values.iter().any(|v| !v.is_finite() || *v < 0.0)
                        {
                            return Err(CrossSectionError::InvalidData(
                                "invalid unresolved parameter table",
                            ));
                        }
                        if constant {
                            return Ok(Parameter::Constant(values[0]));
                        }
                        Ok(Parameter::Tabulated(Tab1 {
                            boundaries: vec![values.len()],
                            interp_codes: vec![law],
                            points: energies
                                .iter()
                                .copied()
                                .zip(values.iter().copied())
                                .collect(),
                        }))
                    };
                groups.push(AverageGroup {
                    l: orbital.l,
                    awr: orbital.awri,
                    weight: channel::statistical_weight(g.j, urr.spi),
                    potential_weight: if index == 0 {
                        2.0 * f64::from(orbital.l) + 1.0
                    } else {
                        0.0
                    },
                    widths: dof.map(|v| distribution(v, &rule)),
                    amun: g.amun,
                    spacing: table(&g.d, constant)?,
                    neutron: table(&g.gn, constant)?,
                    capture: table(&g.gg, constant)?,
                    fission: table(&g.gf, constant && g.energies.is_empty())?,
                    competitive: table(&g.gx, constant)?,
                });
            }
        }
        Ok(Self { groups })
    }

    pub(super) fn evaluate(
        &self,
        energy: f64,
        range: &ResonanceRange,
    ) -> Result<(Components, f64), TableRangeError> {
        let scattering = range.scattering_radius_at(energy)?;
        let mut elastic = 0.0;
        let mut capture = 0.0;
        let mut fission = 0.0;
        let mut competitive = 0.0;
        for g in &self.groups {
            let d = g.spacing.value(energy, "D")?;
            let radius = match range.naps {
                0 => channel::endf_channel_radius_fm(g.awr),
                2 => range.scattering_radius,
                _ => scattering,
            };
            let rho = channel::rho(energy, g.awr, radius);
            let phi = penetrability::phase_shift(g.l, channel::rho(energy, g.awr, scattering));
            let sin2 = phi.sin().powi(2);
            let factor = channel::pi_over_k_squared_barns(energy, g.awr);
            elastic += 4.0 * factor * g.potential_weight * sin2;
            // ENDF-102 D.95, D.99.
            let nu = if g.l == 0 {
                1.0
            } else if rho == 0.0 {
                0.0
            } else {
                penetrability::penetrability(g.l, rho) / rho
            };
            let gn = g.amun * g.neutron.value(energy, "GN0")? * energy.sqrt() * nu;
            let gg = g.capture.value(energy, "GG")?;
            let gf = g.fission.value(energy, "GF")?;
            let gx = g.competitive.value(energy, "GX")?;
            if d <= 0.0 || gn <= 0.0 {
                continue;
            }
            // ENDF-102 D.86–D.88.
            let [nn, ng, nf, nx] = g.averages([gn, gg, gf, gx]);
            let scale = factor * g.weight * (2.0 * PI) / d;
            elastic += scale * (nn - 2.0 * gn * sin2);
            capture += scale * ng;
            fission += scale * nf;
            competitive += scale * nx;
        }
        Ok((
            (
                elastic + capture + fission + competitive,
                elastic,
                capture,
                fission,
            ),
            competitive,
        ))
    }
}
