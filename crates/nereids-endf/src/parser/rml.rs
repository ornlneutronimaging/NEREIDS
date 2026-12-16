use super::*;
use crate::rml::{ChannelGroup, Level, LogarithmicBackground, ReactionChannel, RmlRange};

struct Pair {
    mt: u32,
    mass: f64,
    charge: f64,
    q: f64,
    penetration: bool,
    shift: bool,
}

fn integer(value: f64) -> Result<u32, EndfParseError> {
    if value.fract() != 0.0 || !(0.0..=f64::from(u32::MAX)).contains(&value) {
        return Err(invalid("invalid LRF=7 integer"));
    }
    Ok(value as u32)
}

pub(super) fn read(ctx: &mut RangeParseContext<'_>) -> Result<ResonanceRange, EndfParseError> {
    let header = parse_cont(ctx.lines, ctx.pos)?;
    if !(0..=1).contains(&header.l1) || header.l2 != 3 || header.n2 != 0 || ctx.ap_table.is_some() {
        return Err(invalid(
            "LRF=7 requires Reich-Moore, nonrelativistic kinematics and channel radii",
        ));
    }
    let reduced_widths = header.l1 == 1;
    let groups_count = checked_count(header.n1, "NJS")?;
    let list = parse_cont(ctx.lines, ctx.pos)?;
    let count = checked_count(list.l1, "NPP")?;
    if count == 0 || list.n1 != 12 * list.l1 || list.n2 != 2 * list.l1 || groups_count == 0 {
        return Err(invalid("invalid LRF=7 particle-pair or group count"));
    }
    let mut entrance = None;
    let mut pairs = Vec::new();
    for row in parse_list_values(ctx.lines, ctx.pos, 12 * count)?
        .as_chunks::<12>()
        .0
    {
        let mt = integer(row[9])?;
        let penetration = match row[7] {
            -1.0 => false,
            0.0 => !matches!(mt, 19 | 102),
            1.0 => true,
            _ => return Err(invalid("invalid LRF=7 PNT")),
        };
        let shift = match row[8] {
            -1.0 | 0.0 => false,
            1.0 => true,
            _ => return Err(invalid("invalid LRF=7 SHF")),
        };
        let (ma, mb) = (row[0], row[1]);
        if ma < 0.0
            || mb < 0.0
            || row[2] < 0.0
            || row[3] < 0.0
            || ((penetration || shift) && (ma == 0.0 || mb == 0.0))
            || (mt == 102 && (penetration || shift))
        {
            return Err(invalid("invalid LRF=7 particle pair"));
        }
        if mt == 2 {
            if ma != 1.0 || row[2] != 0.0 || mb <= 0.0 || row[6] != 0.0 || entrance.is_some() {
                return Err(invalid("ambiguous neutron entrance pair"));
            }
            entrance = Some((mb, row[5].abs()));
        }
        pairs.push(Pair {
            mt,
            mass: if ma == 0.0 || mb == 0.0 {
                0.0
            } else {
                ma / (1.0 + ma / mb)
            },
            charge: row[2] * row[3],
            q: row[6],
            penetration,
            shift,
        });
    }
    let (awr, target_spin) = entrance.ok_or_else(|| invalid("missing neutron entrance pair"))?;
    let mut groups = Vec::new();
    for _ in 0..groups_count {
        let spin = parse_cont(ctx.lines, ctx.pos)?;
        let nch = checked_count(spin.n2, "NCH")?;
        if nch == 0 || spin.n1 != spin.n2 * 6 || !matches!(spin.l1, 0 | 1) || spin.l2 != 0 {
            return Err(invalid("invalid LRF=7 channel list or unsupported KBK/KPS"));
        }
        let mut capture = None;
        let mut channels = Vec::new();
        for (column, row) in parse_list_values(ctx.lines, ctx.pos, 6 * nch)?
            .as_chunks::<6>()
            .0
            .iter()
            .enumerate()
        {
            let pair = integer(row[0])?
                .checked_sub(1)
                .and_then(|i| pairs.get(i as usize))
                .ok_or_else(|| invalid("invalid LRF=7 particle-pair index"))?;
            if pair.mt == 102 {
                if capture.replace(column).is_some() {
                    return Err(invalid("multiple eliminated capture channels"));
                }
                continue;
            }
            let l = integer(row[1])?;
            if row[4] < 0.0 || row[5] < 0.0 {
                return Err(invalid("negative LRF=7 radius"));
            }
            channels.push(ReactionChannel {
                mt: pair.mt,
                reduced_mass: pair.mass,
                charge_product: pair.charge,
                q: pair.q,
                calculate_penetrability: pair.penetration,
                calculate_shift: pair.shift,
                l,
                channel_spin: row[2].abs(),
                boundary: row[3],
                effective_radius: row[4] * ENDF_RADIUS_TO_FM,
                true_radius: row[5] * ENDF_RADIUS_TO_FM,
                background: None,
            });
        }
        let list = parse_cont(ctx.lines, ctx.pos)?;
        let nrs = checked_count(list.l2, "NRS")?;
        let stride = (nch + 1).div_ceil(6) * 6;
        let nx = (stride / 6 * nrs).max(1);
        if checked_count(list.n2, "NX")? != nx || checked_count(list.n1, "NPL")? != 6 * nx {
            return Err(invalid("invalid LRF=7 resonance list length"));
        }
        let values = parse_list_values(ctx.lines, ctx.pos, 6 * nx)?;
        let mut levels = Vec::new();
        for row in values.chunks_exact(stride).take(nrs) {
            let mut widths = row[1..=nch].to_vec();
            let gamma = capture.map_or(0.0, |column| widths.remove(column));
            let gamma_gamma = if reduced_widths {
                2.0 * gamma * gamma
            } else {
                gamma.abs()
            };
            levels.push(Level {
                energy: row[0],
                gamma_gamma,
                widths,
            });
        }
        if spin.l1 == 1 {
            let header = parse_cont(ctx.lines, ctx.pos)?;
            if header.c1 != 0.0
                || header.c2 != 0.0
                || [header.l2, header.n1, header.n2] != [2, 0, 0]
            {
                return Err(invalid("unsupported LRF=7 background record"));
            }
            let column = checked_count(header.l1, "LCH")?
                .checked_sub(1)
                .filter(|&i| i < nch && Some(i) != capture)
                .ok_or_else(|| invalid("invalid LRF=7 background channel"))?;
            let index = column - usize::from(capture.is_some_and(|i| i < column));
            let limits = parse_cont(ctx.lines, ctx.pos)?;
            if [limits.l1, limits.l2, limits.n1, limits.n2] != [0, 0, 5, 0]
                || limits.c1 >= ctx.energy_low
                || limits.c2 <= ctx.energy_high
            {
                return Err(invalid(
                    "invalid LRF=7 logarithmic background limits or layout",
                ));
            }
            let v = parse_list_values(ctx.lines, ctx.pos, 5)?;
            channels[index].background = Some(LogarithmicBackground {
                ed: limits.c1,
                eu: limits.c2,
                r0: v[0],
                r1: v[1],
                r2: v[2],
                s0: v[3],
                s1: v[4],
            });
        }
        groups.push(ChannelGroup {
            j: spin.c1.abs(),
            parity: if spin.c1 < 0.0 || (spin.c1 == 0.0 && spin.c2 < 0.0) {
                -1
            } else {
                1
            },
            channels,
            resonances: levels,
        });
    }
    Ok(ResonanceRange {
        energy_low: ctx.energy_low,
        energy_high: ctx.energy_high,
        resolved: true,
        formalism: ResonanceFormalism::RMatrixLimited,
        target_spin,
        scattering_radius: 0.0,
        naps: ctx.naps,
        ap_table: None,
        l_groups: Vec::new(),
        rml: Some(Box::new(RmlRange {
            awr,
            reduced_widths,
            spin_groups: groups,
        })),
        urr: None,
        r_external: Vec::new(),
    })
}
