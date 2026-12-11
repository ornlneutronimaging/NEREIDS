use super::{Components, CrossSectionError, channel, penetrability};
use nereids_endf::resonance::{Tab1, UrrData};
use std::f64::consts::PI;

struct AverageGroup {
    l: u32,
    awr: f64,
    weight: f64,
    spacing: Tab1,
    neutron: Tab1,
    capture: Tab1,
    fission: Tab1,
    competitive: Tab1,
}

/// Unresolved averages without width-fluctuation corrections.
pub(super) struct Unresolved {
    reduced_widths: bool,
    groups: Vec<AverageGroup>,
}

impl Unresolved {
    pub(super) fn new(urr: &UrrData) -> Result<Self, CrossSectionError> {
        let mut groups = Vec::new();
        let reduced_widths = match urr.lrf {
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
            for g in &orbital.j_groups {
                let law = if reduced_widths { 2 } else { g.int_code };
                if !g.j.is_finite()
                    || !(1..=5).contains(&law)
                    || g.energies.iter().any(|x| !x.is_finite())
                    || g.energies.windows(2).any(|e| e[0] >= e[1])
                {
                    return Err(CrossSectionError::InvalidData(
                        "invalid unresolved interpolation grid",
                    ));
                }
                let table = |values: &[f64], constant: bool| -> Result<Tab1, CrossSectionError> {
                    let energies = if constant {
                        &[urr.e_low][..]
                    } else {
                        &g.energies
                    };
                    if values.is_empty()
                        || values.len() != energies.len()
                        || values.iter().any(|v| !v.is_finite())
                    {
                        return Err(CrossSectionError::InvalidData(
                            "invalid unresolved parameter table",
                        ));
                    }
                    Ok(Tab1 {
                        boundaries: vec![values.len()],
                        interp_codes: vec![law],
                        points: energies
                            .iter()
                            .copied()
                            .zip(values.iter().copied())
                            .collect(),
                    })
                };
                groups.push(AverageGroup {
                    l: orbital.l,
                    awr: orbital.awri,
                    weight: channel::statistical_weight(g.j, urr.spi),
                    spacing: table(&g.d, reduced_widths)?,
                    neutron: table(&g.gn, reduced_widths)?,
                    capture: table(&g.gg, reduced_widths)?,
                    fission: table(&g.gf, reduced_widths && g.gf.len() == 1)?,
                    competitive: table(&g.gx, reduced_widths)?,
                });
            }
        }
        Ok(Self {
            reduced_widths,
            groups,
        })
    }

    pub(super) fn evaluate(&self, energy: f64, radius: f64) -> (Components, f64) {
        let mut elastic = 4.0 * PI * radius.powi(2) / 100.0;
        let mut capture = 0.0;
        let mut fission = 0.0;
        let mut competitive = 0.0;
        for g in &self.groups {
            let d = g.spacing.evaluate(energy);
            let mut gn = g.neutron.evaluate(energy);
            if self.reduced_widths {
                gn *= 2.0 * penetrability::penetrability(g.l, channel::rho(energy, g.awr, radius));
            }
            let gg = g.capture.evaluate(energy);
            let gf = g.fission.evaluate(energy);
            let gx = g.competitive.evaluate(energy);
            let gamma = gn + gg + gf + gx;
            if d <= 0.0 || gn <= 0.0 || gamma <= 0.0 {
                continue;
            }
            let scale =
                channel::pi_over_k_squared_barns(energy, g.awr) * g.weight * (2.0 * PI * gn) / d;
            elastic += scale * gn / gamma;
            capture += scale * gg / gamma;
            fission += scale * gf / gamma;
            competitive += scale * gx / gamma;
        }
        (
            (
                elastic + capture + fission + competitive,
                elastic,
                capture,
                fission,
            ),
            competitive,
        )
    }
}
