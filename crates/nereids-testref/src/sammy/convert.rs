use super::*;

const CHANNEL_OFFSET: f64 = 1e-6;

fn compute_j_offsets(
    spin_groups: &[SammySpinGroup],
    target_spin: f64,
) -> std::collections::HashMap<u32, f64> {
    let mut sg_j_offset = std::collections::HashMap::new();
    if target_spin.abs() <= 1e-10 {
        return sg_j_offset;
    }
    let mut lj_seen: std::collections::HashMap<(u32, i64), u32> = std::collections::HashMap::new();
    for sg in spin_groups {
        let j_key = (sg.j.abs() * 1_000_000.0).round() as i64;
        let count = lj_seen.entry((sg.l, j_key)).or_insert(0);
        if *count > 0 {
            sg_j_offset.insert(sg.index, *count as f64 * CHANNEL_OFFSET);
        }
        *count += 1;
    }
    sg_j_offset
}

pub(super) fn sammy_to_resonance_data_multi(
    inp: &SammyInpConfig,
    par: &SammyParFile,
) -> Result<Vec<(ResonanceData, f64)>, SammyParseError> {
    if inp.spin_groups.is_empty() {
        return Err(SammyParseError::new("no spin groups defined in .inp file"));
    }

    let sg_map: std::collections::HashMap<_, _> =
        inp.spin_groups.iter().map(|sg| (sg.index, sg)).collect();
    if sg_map.len() != inp.spin_groups.len()
        || par
            .resonances
            .iter()
            .any(|r| !sg_map.contains_key(&r.spin_group))
    {
        return Err(SammyParseError::new("duplicate or undefined spin group"));
    }
    let mut overrides = std::collections::HashMap::new();
    for (row, mass) in par.isotopic_masses.iter().enumerate() {
        for &index in &mass.spin_groups {
            if !sg_map.contains_key(&index) || overrides.insert(index, row).is_some() {
                return Err(SammyParseError::new(
                    "invalid mass-card spin group assignment",
                ));
            }
        }
    }

    let mut mass_labels = vec![None; par.isotopic_masses.len()];
    for sg in &inp.spin_groups {
        if let Some(&row) = overrides.get(&sg.index)
            && let Some(isotope) = sg
                .isotope_label
                .as_deref()
                .and_then(|name| parse_isotope_symbol(name).ok())
            && mass_labels[row]
                .replace(isotope)
                .is_some_and(|other| other != isotope)
        {
            return Err(SammyParseError::new(
                "conflicting isotope labels on mass card",
            ));
        }
    }
    let mut components = Vec::new();
    let mut keys = std::collections::HashMap::new();
    let (card2_z, card2_a) = parse_isotope_symbol(&inp.isotope_symbol)?;
    for (i, sg) in inp.spin_groups.iter().enumerate() {
        let row = overrides.get(&sg.index).copied();
        let mass = row.map(|k| &par.isotopic_masses[k]);
        let abundance = mass.and_then(|m| m.abundance).unwrap_or(sg.abundance);
        let isotope_awr = mass.map_or(inp.awr, |m| m.awr);
        let isotope = if let Some(row) = row {
            mass_labels[row].unwrap_or((card2_z, 0))
        } else {
            sg.isotope_label
                .as_deref()
                .map(parse_isotope_symbol)
                .transpose()?
                .unwrap_or((card2_z, card2_a))
        };
        let key = (isotope, row, abundance.to_bits(), sg.target_spin.to_bits());
        let index = *keys.entry(key).or_insert_with(|| {
            components.push((isotope, abundance, isotope_awr, sg.target_spin, Vec::new()));
            components.len() - 1
        });
        components[index].4.push(i);
    }

    let mut result = Vec::new();
    for ((z, mut a), abundance, isotope_awr, target_spin, member_indices) in components {
        let sg_indices: std::collections::BTreeSet<u32> = member_indices
            .iter()
            .map(|&i| inp.spin_groups[i].index)
            .collect();

        let group_resonances: Vec<&SammyResonance> = par
            .resonances
            .iter()
            .filter(|r| sg_indices.contains(&r.spin_group))
            .collect();

        let member_sgs: Vec<SammySpinGroup> = member_indices
            .iter()
            .map(|&i| inp.spin_groups[i].clone())
            .collect();
        let sg_j_offset = compute_j_offsets(&member_sgs, target_spin);

        let mut l_group_map: std::collections::BTreeMap<u32, Vec<Resonance>> =
            std::collections::BTreeMap::new();

        for res in &group_resonances {
            let sg = sg_map.get(&res.spin_group).ok_or_else(|| {
                SammyParseError::new(format!(
                    "resonance at E={} eV references undefined spin group {}",
                    res.energy_ev, res.spin_group
                ))
            })?;

            let j = sg.j + sg_j_offset.get(&sg.index).copied().unwrap_or(0.0);
            l_group_map.entry(sg.l).or_default().push(Resonance {
                energy: res.energy_ev,
                j,
                gn: res.gamma_n_ev,
                gg: res.gamma_gamma_ev,
                gfa: res.gamma_f1_ev,
                gfb: res.gamma_f2_ev,
            });
        }

        let res_sg_indices: std::collections::HashSet<u32> =
            group_resonances.iter().map(|r| r.spin_group).collect();
        for &idx in &sg_indices {
            if !res_sg_indices.contains(&idx)
                && let Some(sg) = sg_map.get(&idx)
            {
                let j = sg.j + sg_j_offset.get(&sg.index).copied().unwrap_or(0.0);
                l_group_map.entry(sg.l).or_default().push(Resonance {
                    energy: 0.0,
                    j,
                    gn: 0.0,
                    gg: 0.0,
                    gfa: 0.0,
                    gfb: 0.0,
                });
            }
        }

        let mut l_radius_map: std::collections::HashMap<u32, f64> =
            std::collections::HashMap::new();
        for &idx in &sg_indices {
            if let Some(sg) = sg_map.get(&idx)
                && let Some(&r) = par.radius_overrides.get(&sg.index)
            {
                l_radius_map.entry(sg.l).or_insert(r);
            }
        }

        let l_groups: Vec<LGroup> = l_group_map
            .into_iter()
            .map(|(l, resonances)| {
                let apl = l_radius_map.get(&l).copied().unwrap_or(0.0);
                LGroup {
                    l,
                    awr: isotope_awr,
                    apl,
                    qx: 0.0,
                    lrx: 0,
                    resonances,
                }
            })
            .collect();

        if a == 0 {
            a = (isotope_awr * crate::NEUTRON_MASS_U).round() as u32;
        }
        let za = z * 1000 + a;

        let mut r_external_entries = Vec::new();
        for &idx in &sg_indices {
            if let Some(sg) = sg_map.get(&idx)
                && let Some(params) = par.r_external.get(&sg.index)
            {
                let j = sg.j + sg_j_offset.get(&sg.index).copied().unwrap_or(0.0);
                r_external_entries.push(ExternalBackground {
                    l: sg.l,
                    j,
                    e_low: params[0],
                    e_up: params[1],
                    r_con: params[2],
                    r_lin: params[3],
                    s_con: params[4],
                    s_lin: params[5],
                    r_quad: params[6],
                });
            }
        }

        let range = ResonanceRange {
            energy_low: 0.0,
            energy_high: 2e7,
            resolved: true,
            formalism: ResonanceFormalism::ReichMoore,
            target_spin,
            scattering_radius: inp.scattering_radius_fm,
            naps: 1,
            ap_table: None,
            l_groups,
            rml: None,
            urr: None,
            r_external: r_external_entries,
        };

        let resonance_data = ResonanceData {
            evaluation: Default::default(),
            smooth: Default::default(),
            isotope: Isotope::new(z, a)
                .map_err(|e| SammyParseError::new(format!("invalid isotope: {e}")))?,
            za,
            awr: isotope_awr,
            ranges: vec![range],
        };

        result.push((resonance_data, abundance));
    }

    Ok(result)
}

pub(super) fn parse_isotope_symbol(symbol: &str) -> Result<(u32, u32), SammyParseError> {
    let joined: String = symbol
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect();
    let s = joined.to_uppercase();

    if let Some(rest) = s.strip_prefix("NAT")
        && let Some(z) = endf_mat::symbol_to_z(rest)
    {
        return Ok((z, 0));
    }

    if let Some(split_pos) = s.find(|c: char| c.is_ascii_alphabetic()) {
        let mass_str = &s[..split_pos];
        let remaining = &s[split_pos..];
        let alpha_len = remaining
            .find(|c: char| !c.is_ascii_alphabetic())
            .unwrap_or(remaining.len());
        let elem_str = &remaining[..alpha_len];
        if !mass_str.is_empty()
            && let Ok(a) = mass_str.parse::<u32>()
            && let Some(z) = endf_mat::symbol_to_z(elem_str)
        {
            return Ok((z, a));
        }
    }

    if let Some(split_pos) = s.find(|c: char| c.is_ascii_digit()) {
        let elem_str = &s[..split_pos];
        let remaining = &s[split_pos..];
        let digit_len = remaining
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(remaining.len());
        let mass_str = &remaining[..digit_len];
        if let Ok(a) = mass_str.parse::<u32>()
            && let Some(z) = endf_mat::symbol_to_z(elem_str)
        {
            return Ok((z, a));
        }
    }

    if let Some(z) = endf_mat::symbol_to_z(&s) {
        return Ok((z, 0));
    }

    if let Some(z) = (1..=118)
        .find(|&z| endf_mat::element_name(z).is_some_and(|name| name.eq_ignore_ascii_case(&s)))
    {
        return Ok((z, 0));
    }

    Err(SammyParseError::new(format!(
        "cannot parse isotope symbol: {symbol}"
    )))
}
