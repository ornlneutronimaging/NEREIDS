use super::*;

fn self_shielding_only(flag: i32) -> Result<bool, EndfParseError> {
    match flag {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid("invalid unresolved LSSF")),
    }
}

fn fission_table(ctx: &mut RangeParseContext<'_>) -> Result<ResonanceRange, EndfParseError> {
    let header = parse_cont(ctx.lines, ctx.pos)?;
    let spi = header.c1;
    let ap = header.c2 * ENDF_RADIUS_TO_FM;
    let ne = checked_count(header.n1, "NE")?;
    let nls = checked_count(header.n2, "NLS")?;

    let fission_energies = parse_list_values(ctx.lines, ctx.pos, ne)?;
    if ne == 0 || fission_energies.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid("invalid unresolved fission energy grid"));
    }

    let mut l_groups = Vec::with_capacity(nls);

    for _ in 0..nls {
        let l_cont = parse_cont(ctx.lines, ctx.pos)?;
        let awri = l_cont.c1;
        let l = u32::try_from(l_cont.l1).map_err(|_| invalid("negative orbital momentum"))?;
        let njs = checked_count(l_cont.n1, "NJS")?;

        let mut j_groups = Vec::with_capacity(njs);

        for _ in 0..njs {
            let j_cont = parse_cont(ctx.lines, ctx.pos)?;
            let muf = j_cont.l2;
            let n1 = checked_count(j_cont.n1, "N1")?;
            if n1 != ne + 6 {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "URR LFW=1/LRF=1: per-J N1={n1} ≠ NE+6={} (NE={ne})",
                    ne + 6
                )));
            }

            let values = parse_list_values(ctx.lines, ctx.pos, ne + 6)?;

            let d = values[0];
            let aj = values[1];
            let amun = values[2];
            let gno = values[3];
            let gg = values[4];

            let gf: Vec<f64> = values[6..6 + ne].to_vec();

            j_groups.push(UrrJGroup {
                j: aj,
                amun,
                amuf: muf as f64,
                amug: None,
                amux: None,
                energies: fission_energies.clone(),
                d: vec![d],
                gx: vec![0.0],
                gn: vec![gno],
                gg: vec![gg],
                gf,
                int_code: 2,
            });
        }

        l_groups.push(UrrLGroup { l, awri, j_groups });
    }

    Ok(ResonanceRange {
        energy_low: ctx.energy_low,
        energy_high: ctx.energy_high,
        resolved: false,
        formalism: ResonanceFormalism::Unresolved,
        target_spin: spi,
        scattering_radius: ap,
        naps: ctx.naps,
        ap_table: ctx.ap_table.take(),
        l_groups: Vec::new(),
        rml: None,
        urr: Some(Box::new(UrrData {
            self_shielding_only: self_shielding_only(header.l1)?,
            lrf: 1,
            spi,
            ap,
            e_low: ctx.energy_low,
            e_high: ctx.energy_high,
            l_groups,
        })),
        r_external: vec![],
    })
}

pub(super) fn read(
    ctx: &mut RangeParseContext<'_>,
    lrf: i32,
    lfw: i32,
) -> Result<ResonanceRange, EndfParseError> {
    if lrf == 1 && lfw == 1 {
        return fission_table(ctx);
    }

    let spi_cont = parse_cont(ctx.lines, ctx.pos)?;
    let spi = spi_cont.c1;
    let ap = spi_cont.c2 * ENDF_RADIUS_TO_FM;
    let nls = checked_count(spi_cont.n1, "NLS")?;

    let mut l_groups = Vec::with_capacity(nls);

    if lrf == 1 {
        for _ in 0..nls {
            let l_cont = parse_cont(ctx.lines, ctx.pos)?;
            let awri = l_cont.c1;
            if l_cont.l1 < 0 {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "URR LRF=1: negative L={}",
                    l_cont.l1
                )));
            }
            let l = u32::try_from(l_cont.l1).map_err(|_| invalid("negative orbital momentum"))?;
            let n1 = checked_count(l_cont.n1, "N1")?;
            let njs = checked_count(l_cont.n2, "NJS")?;

            if njs == 0 || n1 != 6 * njs {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "URR LRF=1 L={l}: N1={n1} ≠ 6×NJS={} (NJS={njs})",
                    6 * njs
                )));
            }

            let values = parse_list_values(ctx.lines, ctx.pos, n1)?;

            let mut j_groups = Vec::with_capacity(njs);
            for j_idx in 0..njs {
                let base = j_idx * 6;
                j_groups.push(UrrJGroup {
                    j: values[base + 1],
                    amun: values[base + 2],
                    amug: None,
                    amux: None,
                    amuf: 0.0,
                    energies: vec![],
                    d: vec![values[base]],
                    gx: vec![0.0],
                    gn: vec![values[base + 3]],
                    gg: vec![values[base + 4]],
                    gf: vec![values[base + 5]],
                    int_code: 2,
                });
            }

            l_groups.push(UrrLGroup { l, awri, j_groups });
        }
    } else {
        for _l_idx in 0..nls {
            let l_cont = parse_cont(ctx.lines, ctx.pos)?;
            let awri = l_cont.c1;
            if l_cont.l1 < 0 {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "URR LRF=2: negative L={}",
                    l_cont.l1
                )));
            }
            let l = u32::try_from(l_cont.l1).map_err(|_| invalid("negative orbital momentum"))?;
            let njs = checked_count(l_cont.n1, "NJS")?;

            if njs == 0 {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "URR LRF=2 L={l}: NJS=0 (at least one J-group required)"
                )));
            }

            let mut j_groups = Vec::with_capacity(njs);
            for _j_idx in 0..njs {
                let j_cont = parse_cont(ctx.lines, ctx.pos)?;
                let aj = j_cont.c1;
                let int_code = j_cont.l1;
                if !(1..=5).contains(&int_code) {
                    return Err(EndfParseError::UnsupportedFormat(format!(
                        "URR LRF=2 J={aj}: INT={int_code} out of spec (expected 1..=5)"
                    )));
                }
                let n1 = checked_count(j_cont.n1, "N1")?;
                let ne = checked_count(j_cont.n2, "NE")?;

                if ne == 0 {
                    return Err(invalid("empty unresolved width table"));
                }
                let expected_n1 = 6 * (ne + 1);
                if n1 != expected_n1 {
                    return Err(EndfParseError::UnsupportedFormat(format!(
                        "URR LRF=2 J={aj}: N1={n1} ≠ 6*(NE+1)={expected_n1} (NE={ne})"
                    )));
                }

                let values = parse_list_values(ctx.lines, ctx.pos, n1)?;

                let amun = values[3];
                let amuf = values[5];

                let mut energies = Vec::with_capacity(ne);
                let mut d = Vec::with_capacity(ne);
                let mut gx = Vec::with_capacity(ne);
                let mut gn = Vec::with_capacity(ne);
                let mut gg = Vec::with_capacity(ne);
                let mut gf = Vec::with_capacity(ne);

                for row in 0..ne {
                    let base = (row + 1) * 6;
                    energies.push(values[base]);
                    d.push(values[base + 1]);
                    gx.push(values[base + 2]);
                    gn.push(values[base + 3]);
                    gg.push(values[base + 4]);
                    gf.push(values[base + 5]);
                }

                {
                    let n = energies.len();
                    if n > 1 {
                        let mut write = n - 1;
                        let mut last_e = energies[n - 1];
                        let mut read = n - 1;
                        while read > 0 {
                            read -= 1;
                            if energies[read] == last_e {
                                continue;
                            }
                            write -= 1;
                            energies[write] = energies[read];
                            d[write] = d[read];
                            gx[write] = gx[read];
                            gn[write] = gn[read];
                            gg[write] = gg[read];
                            gf[write] = gf[read];
                            last_e = energies[read];
                        }
                        let new_len = n - write;
                        energies.copy_within(write..n, 0);
                        d.copy_within(write..n, 0);
                        gx.copy_within(write..n, 0);
                        gn.copy_within(write..n, 0);
                        gg.copy_within(write..n, 0);
                        gf.copy_within(write..n, 0);
                        energies.truncate(new_len);
                        d.truncate(new_len);
                        gx.truncate(new_len);
                        gn.truncate(new_len);
                        gg.truncate(new_len);
                        gf.truncate(new_len);
                    }
                }

                for i in 0..energies.len().saturating_sub(1) {
                    if energies[i] >= energies[i + 1] {
                        return Err(EndfParseError::UnsupportedFormat(format!(
                            "URR energy grid must be strictly ascending \
                             (AJ={aj}, index {i}: {} >= {})",
                            energies[i],
                            energies[i + 1]
                        )));
                    }
                }

                j_groups.push(UrrJGroup {
                    j: aj,
                    amun,
                    amux: Some(values[2]),
                    amug: Some(values[4]),
                    amuf,
                    energies,
                    d,
                    gx,
                    gn,
                    gg,
                    gf,
                    int_code: int_code as u32,
                });
            }

            l_groups.push(UrrLGroup { l, awri, j_groups });
        }
    }

    debug_assert!(lrf == 1 || lrf == 2, "URR LRF must be 1 or 2, got: {lrf}");

    let urr = UrrData {
        self_shielding_only: self_shielding_only(spi_cont.l1)?,
        lrf: lrf as u32,
        spi,
        ap,
        e_low: ctx.energy_low,
        e_high: ctx.energy_high,
        l_groups,
    };

    Ok(ResonanceRange {
        energy_low: ctx.energy_low,
        energy_high: ctx.energy_high,
        resolved: false,
        formalism: ResonanceFormalism::Unresolved,
        target_spin: spi,
        scattering_radius: ap,
        naps: ctx.naps,
        ap_table: ctx.ap_table.take(),
        l_groups: Vec::new(),
        rml: None,
        urr: Some(Box::new(urr)),
        r_external: vec![],
    })
}
