use super::*;

pub(super) fn read(
    ctx: &mut RangeParseContext<'_>,
    awr: f64,
) -> Result<ResonanceRange, EndfParseError> {
    let cont = parse_cont(ctx.lines, ctx.pos)?;
    let target_spin = cont.c1;
    let scattering_radius = cont.c2 * ENDF_RADIUS_TO_FM;
    let ifg = cont.l1;
    if ifg != 0 {
        return Err(EndfParseError::UnsupportedFormat(format!(
            "LRF=7 IFG={ifg} is not supported (only IFG=0)"
        )));
    }
    let krm = cont.l2 as u32;
    if krm != 2 && krm != 3 {
        return Err(EndfParseError::UnsupportedFormat(format!(
            "LRF=7 KRM={krm} is not supported (only KRM=2 and KRM=3)"
        )));
    }
    let njs = checked_count(cont.n1, "NJS")?;
    let krl = cont.n2;
    if krl != 0 {
        return Err(EndfParseError::UnsupportedFormat(format!(
            "LRF=7 KRL={krl} (relativistic kinematics) is not supported (only KRL=0)"
        )));
    }

    let pp_cont = parse_cont(ctx.lines, ctx.pos)?;
    let npp = checked_count(pp_cont.l1, "NPP")?;
    let pp_values = parse_list_values(ctx.lines, ctx.pos, npp * 12)?;

    fn pp_int_flag(value: f64, field: &str, idx: usize) -> Result<i32, EndfParseError> {
        if !value.is_finite() || value.fract() != 0.0 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 particle pair {idx}: {field}={value} is not a finite integer"
            )));
        }
        Ok(value as i32)
    }

    let mut particle_pairs = Vec::with_capacity(npp);
    for i in 0..npp {
        let b = i * 12;
        particle_pairs.push(ParticlePair {
            ma: pp_values[b],
            mb: pp_values[b + 1],
            za: pp_values[b + 2],
            zb: pp_values[b + 3],
            ia: pp_values[b + 4],
            ib: pp_values[b + 5],
            q: pp_values[b + 6],
            pnt: pp_int_flag(pp_values[b + 7], "PNT", i)?,
            shf: pp_int_flag(pp_values[b + 8], "SHF", i)?,
            mt: pp_values[b + 9] as u32,
            pa: pp_values[b + 10],
            pb: pp_values[b + 11],
        });
    }

    for (i, pp) in particle_pairs.iter().enumerate() {
        if pp.pnt != 0 && pp.pnt != 1 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 particle pair {i}: PNT={} is not supported (only PNT=0 \
                 and PNT=1; SAMMY rejects Lpent outside {{0,1}})",
                pp.pnt
            )));
        }
        if pp.ma < 0.5 && pp.pnt != 0 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 particle pair {i}: massless pair (MA={}) with PNT={} is \
                 invalid; a photon/eliminated channel must have PNT=0",
                pp.ma, pp.pnt
            )));
        }
        if pp.pnt == 1 {
            let reduced_mass = pp.ma * pp.mb / (pp.ma + pp.mb);
            if !(pp.ma.is_finite()
                && pp.mb.is_finite()
                && pp.ma > 0.0
                && pp.mb > 0.0
                && reduced_mass.is_finite()
                && reduced_mass > 0.0)
            {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "LRF=7 particle pair {i}: PNT=1 requires finite positive masses \
                     yielding a finite reduced mass (MA={}, MB={})",
                    pp.ma, pp.mb
                )));
            }
        }
        if pp.za.abs() > 0.5 && pp.zb.abs() > 0.5 && pp.shf == 1 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 particle pair {i}: Coulomb channel (za={}, zb={}) with \
                 SHF=1 is not supported; closed-channel Coulomb shift at \
                 imaginary rho is not yet implemented",
                pp.za, pp.zb
            )));
        }
    }

    let mut spin_groups = Vec::with_capacity(njs);

    for _ in 0..njs {
        let sg_cont = parse_cont(ctx.lines, ctx.pos)?;
        let aj = sg_cont.c1;
        let pj = sg_cont.c2;
        let kbk = sg_cont.l1;
        let kps = sg_cont.l2;

        if kbk != 0 {
            let nch_plus_one_raw = sg_cont.n2;
            return Err(EndfParseError::UnsupportedFormat(format!(
                "Unsupported LRF=7 R-external background with KBK={kbk} \
                 for spin group with NCH+1={nch_plus_one_raw}."
            )));
        }

        if kps != 0 {
            let nch_plus_one_raw = sg_cont.n2;
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 KPS={kps} != 0 (tabulated penetrability/phase-shift override) \
                 for spin group with NCH+1={nch_plus_one_raw}"
            )));
        }

        let j = aj.abs();
        let parity = if pj != 0.0 {
            pj.signum()
        } else if aj < 0.0 {
            -1.0
        } else {
            1.0
        };
        let npl = checked_count(sg_cont.n1, "NPL")?;
        let nch_plus_one = checked_count(sg_cont.n2, "NCH+1")?;

        if nch_plus_one <= 1 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "RML spin-group LIST: NCH+1 must be >= 2, got NCH+1={nch_plus_one}"
            )));
        }
        let nch = nch_plus_one - 1;

        let sg_values = parse_list_values(ctx.lines, ctx.pos, npl)?;

        let expected_npl = 6 * (nch + 1);
        if npl < expected_npl {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 spin-group LIST: NPL={npl} < 6*(NCH+1)={expected_npl}"
            )));
        }

        let npp = particle_pairs.len();
        let mut channels = Vec::with_capacity(nch);
        for c in 0..nch {
            let b = 6 + c * 6;
            let ipp_raw = sg_values[b] as usize;
            if ipp_raw == 0 || ipp_raw > npp {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "LRF=7 spin-group channel IPP={ipp_raw} is out of range 1..={npp}"
                )));
            }
            channels.push(RmlChannel {
                particle_pair_idx: ipp_raw - 1,
                l: sg_values[b + 1] as u32,
                channel_spin: sg_values[b + 2],
                boundary: sg_values[b + 3],
                effective_radius: sg_values[b + 4] * ENDF_RADIUS_TO_FM,
                true_radius: sg_values[b + 5] * ENDF_RADIUS_TO_FM,
            });
        }

        for ch in &mut channels {
            if ch.effective_radius == 0.0 {
                ch.effective_radius = scattering_radius;
            }
            if ch.true_radius == 0.0 {
                ch.true_radius = scattering_radius;
            }
        }

        let res_cont = parse_cont(ctx.lines, ctx.pos)?;
        let nrs = checked_count(res_cont.l2, "NRS")?;
        let nx = checked_count(res_cont.n2, "NX")?;
        let res_npl = checked_count(res_cont.n1, "NPL")?;
        if res_npl != 6 * nx {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 resonance LIST: N1 ({res_npl}) != 6 * N2 ({}); ENDF-6 §2.2.1.6 \
                 requires NPL = 6*NX for the packed-row layout",
                6 * nx
            )));
        }
        if nrs > 0 && nx % nrs != 0 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 resonance LIST: N2/NX ({nx}) is not a multiple of L2/NRS ({nrs}); \
                 ENDF-6 §2.2.1.6 requires NX = NRS * ceil(stride/6) where stride is \
                 NCH+1 for KRM=2 and NCH+2 for KRM=3"
            )));
        }
        if nrs == 0 && nx != 1 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "LRF=7 resonance LIST: NRS=0 requires NX=1 (single zero-filler row \
                 per ENDF-6 §2.2.1.6); got NX={nx}"
            )));
        }
        let res_values = parse_list_values(ctx.lines, ctx.pos, res_npl)?;

        let min_stride = if krm == 3 { nch + 2 } else { nch + 1 };
        let stride = if nrs == 0 {
            min_stride
        } else {
            if res_npl % nrs != 0 {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "LRF=7 resonance block NPL={res_npl} is not divisible by NRS={nrs}"
                )));
            }
            let s = res_npl / nrs;
            if s < min_stride {
                return Err(EndfParseError::UnsupportedFormat(format!(
                    "LRF=7 resonance stride={s} < {}={min_stride} \
                     (KRM={krm}, NPL={res_npl}, NRS={nrs})",
                    if krm == 3 { "NCH+2" } else { "NCH+1" }
                )));
            }
            s
        };
        let mut resonances = Vec::with_capacity(nrs);
        for r in 0..nrs {
            let b = r * stride;
            let (widths, gamma_gamma) = if krm == 3 {
                let need = b + 2 + nch;
                if need > res_values.len() {
                    return Err(EndfParseError::UnsupportedFormat(format!(
                        "LRF=7 KRM=3 resonance row {r}: need {need} values, \
                         have {} (stride={stride}, NCH={nch})",
                        res_values.len()
                    )));
                }
                let gamma_gamma = res_values[b + 1];
                let widths = res_values[b + 2..b + 2 + nch].to_vec();
                (widths, gamma_gamma)
            } else {
                let need = b + 1 + nch;
                if need > res_values.len() {
                    return Err(EndfParseError::UnsupportedFormat(format!(
                        "LRF=7 KRM=2 resonance row {r}: need {need} values, \
                         have {} (stride={stride}, NCH={nch})",
                        res_values.len()
                    )));
                }
                (res_values[b + 1..b + 1 + nch].to_vec(), 0.0)
            };
            resonances.push(RmlResonance {
                energy: res_values[b],
                widths,
                gamma_gamma,
            });
        }

        spin_groups.push(SpinGroup {
            j,
            parity,
            channels,
            resonances,
            has_background_correction: false,
        });
    }

    let rml = RmlRange {
        target_spin,
        awr,
        scattering_radius,
        krm,
        particle_pairs,
        spin_groups,
    };

    Ok(ResonanceRange {
        energy_low: ctx.energy_low,
        energy_high: ctx.energy_high,
        resolved: true,
        formalism: ResonanceFormalism::RMatrixLimited,
        target_spin,
        scattering_radius,
        naps: ctx.naps,
        ap_table: ctx.ap_table.take(),
        l_groups: Vec::new(),
        rml: Some(Box::new(rml)),
        urr: None,
        r_external: vec![],
    })
}
