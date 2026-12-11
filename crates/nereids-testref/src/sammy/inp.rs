use super::*;

pub(super) fn parse_sammy_inp(content: &str) -> Result<SammyInpConfig, SammyParseError> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() < 2 {
        return Err(SammyParseError::new(
            "file too short (need at least 2 lines)",
        ));
    }

    let title = lines[0].trim().to_string();

    let iso_line = lines[1];
    if iso_line.len() < 30 {
        return Err(SammyParseError::new(format!(
            "line 2: too short for Card 2 fixed-width format (need ≥30 chars, got {})",
            iso_line.len()
        )));
    }
    let isotope_symbol = iso_line[..10.min(iso_line.len())].trim().to_string();
    let awr = iso_line[10..20.min(iso_line.len())]
        .trim()
        .parse::<f64>()
        .map_err(|e| SammyParseError::new(format!("line 2: AWR: {e}")))?;
    let awr = mass_ratio(awr)?;
    let energy_min_ev = iso_line[20..30.min(iso_line.len())]
        .trim()
        .parse::<f64>()
        .map_err(|e| SammyParseError::new(format!("line 2: Emin: {e}")))?;
    let energy_max_ev = if iso_line.len() > 30 {
        iso_line[30..40.min(iso_line.len())]
            .trim()
            .parse::<f64>()
            .map_err(|e| SammyParseError::new(format!("line 2: Emax: {e}")))?
    } else {
        energy_min_ev
    };

    let mut temperature_k = 300.0;
    let mut flight_path_m = 0.0;
    let mut delta_l_sammy = 0.0;
    let mut delta_e_sammy = 0.0;
    let mut delta_g_sammy = 0.0;
    let mut scattering_radius_fm = 0.0;
    let mut thickness_atoms_barn = 0.0;
    let mut target_spin = 0.0;
    let mut spin_groups = Vec::new();
    let mut no_broadening = false;
    let mut low_energy_cutoff = 0.0;
    let mut use_cutoff = false;
    let mut high_energy_gaussian = false;
    let mut channel_widths = Vec::new();

    let mut unsupported_curve = None;
    let mut idx = 2;
    while idx < lines.len() {
        let trimmed = lines[idx].trim();
        if trimmed.is_empty() {
            idx += 1;
            break;
        }
        let upper = trimmed.to_uppercase();
        if upper == "CLM" || upper.starts_with("USE CRYSTAL LATTICE") {
            unsupported_curve = Some("crystal-lattice Doppler broadening");
        }
        if upper.starts_with("BROADENING IS NOT") {
            no_broadening = true;
        }
        high_energy_gaussian |= upper == "HEGA"
            || upper.starts_with("HIGH ENERGY GAUSSIAN")
            || upper.starts_with("USE MULTI-STYLE DOPP");
        use_cutoff |= upper.starts_with("NO LOW-ENERGY BROADE");
        idx += 1;
    }

    let card5_present = if idx < lines.len() {
        if no_broadening {
            if idx + 1 < lines.len() {
                let next_trimmed = lines[idx + 1].trim();
                next_trimmed
                    .bytes()
                    .next()
                    .is_some_and(|b| b.is_ascii_digit() || b == b'.' || b == b'-' || b == b'+')
            } else {
                false
            }
        } else {
            true
        }
    } else {
        false
    };

    if card5_present && idx < lines.len() {
        let card5_fields: Vec<&str> = lines[idx].split_whitespace().collect();
        if !card5_fields.is_empty() {
            temperature_k = card5_fields[0]
                .parse::<f64>()
                .map_err(|e| SammyParseError::new(format!("Card 5: temperature: {e}")))?;
            if card5_fields.len() >= 2 {
                flight_path_m = card5_fields[1]
                    .parse::<f64>()
                    .map_err(|e| SammyParseError::new(format!("Card 5: flight_path: {e}")))?;
            }
            if card5_fields.len() >= 3 {
                delta_l_sammy = parse_fortran_float(card5_fields[2])
                    .map_err(|_| SammyParseError::new("invalid resolution width"))?;
            }
            if card5_fields.len() >= 4 {
                delta_e_sammy = parse_fortran_float(card5_fields[3])
                    .map_err(|_| SammyParseError::new("invalid resolution width"))?;
            }
            if card5_fields.len() >= 5 {
                delta_g_sammy = parse_fortran_float(card5_fields[4])
                    .map_err(|_| SammyParseError::new("invalid resolution width"))?;
            }
        }
        if use_cutoff {
            low_energy_cutoff = card5_fields
                .get(6)
                .unwrap_or(&"0")
                .parse()
                .map_err(|_| SammyParseError::new("invalid low-energy cutoff"))?;
        }
        idx += 1;
    }

    if delta_g_sammy < 0.0 {
        let mut header = lines
            .get(idx)
            .ok_or_else(|| SammyParseError::new("missing channel-width intervals"))?
            .split_whitespace();
        let minimum: f64 = header
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| SammyParseError::new("invalid minimum channel width"))?;
        let intervals: usize = header
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| SammyParseError::new("invalid channel-width count"))?;
        idx += 1;
        while channel_widths.len() < intervals {
            let row = lines
                .get(idx)
                .ok_or_else(|| SammyParseError::new("missing channel-width interval"))?;
            let mut fields = row.split_whitespace();
            while let Some(end) = fields.next() {
                let end = parse_fortran_float(end)
                    .map_err(|_| SammyParseError::new("invalid channel boundary"))?;
                let factor = fields
                    .next()
                    .and_then(|s| parse_fortran_float(s).ok())
                    .ok_or_else(|| SammyParseError::new("invalid channel width"))?;
                let width = minimum * factor;
                if !end.is_finite()
                    || !width.is_finite()
                    || width < 0.0
                    || end <= channel_widths.last().map_or(0.0, |&(upper, _)| upper)
                {
                    return Err(SammyParseError::new("invalid channel-width interval"));
                }
                channel_widths.push((end, width));
            }
            idx += 1;
        }
        if channel_widths.len() != intervals {
            return Err(SammyParseError::new("wrong channel-width count"));
        }
    }

    if idx < lines.len() {
        let card6_fields: Vec<&str> = lines[idx].split_whitespace().collect();
        if card6_fields.len() >= 2 {
            scattering_radius_fm = card6_fields[0]
                .parse::<f64>()
                .map_err(|e| SammyParseError::new(format!("Card 6: scattering_radius: {e}")))?;
            thickness_atoms_barn = card6_fields[1]
                .parse::<f64>()
                .map_err(|e| SammyParseError::new(format!("Card 6: thickness: {e}")))?;
        }
        idx += 1;
    }

    if scattering_radius_fm == 0.0 {
        scattering_radius_fm = 1.45 * (crate::NEUTRON_MASS_U * (1.0 + awr)).cbrt();
    }

    let mut observation_type = SammyObservationType::default();

    while idx < lines.len() {
        let trimmed = lines[idx].trim().to_uppercase();
        if trimmed.starts_with("CAPTU") {
            return Err(SammyParseError::new(
                "unsupported observation type: CAPTURE (not yet implemented in NEREIDS)",
            ));
        }
        if trimmed.starts_with("DIRAC") {
            return Err(SammyParseError::new(
                "unsupported observation type: DIRAC (not yet implemented in NEREIDS)",
            ));
        }
        if trimmed.starts_with("TRANS")
            || trimmed.starts_with("TOTAL")
            || trimmed.starts_with("FISSI")
        {
            if trimmed.starts_with("TOTAL") {
                observation_type = SammyObservationType::TotalCrossSection;
            } else if trimmed.starts_with("FISSI") {
                observation_type = SammyObservationType::Fission;
            }
            idx += 1;
            while idx < lines.len() {
                let l = lines[idx];
                let field = if l.len() >= 5 {
                    l[..5].trim()
                } else {
                    l.trim()
                };
                if field.is_empty() || field.parse::<u32>().is_ok() {
                    break;
                }
                idx += 1;
            }
            let (groups, parsed_target_spin) = parse_spin_groups(&lines[idx..])?;
            spin_groups = groups;
            target_spin = parsed_target_spin;
            while idx < lines.len() && !lines[idx].trim().is_empty() {
                idx += 1;
            }
        }
        idx += 1;
    }

    Ok(SammyInpConfig {
        title,
        isotope_symbol,
        awr,
        energy_min_ev,
        energy_max_ev,
        temperature_k,
        flight_path_m,
        delta_l_sammy,
        delta_e_sammy,
        delta_g_sammy,
        no_broadening,
        high_energy_gaussian: high_energy_gaussian || use_cutoff,
        low_energy_cutoff,
        channel_widths,
        time_calibration: None,
        scattering_radius_fm,
        thickness_atoms_barn,
        target_spin,
        spin_groups,
        total_normalization: None,
        unsupported_curve,
        observation_type,
    })
}

fn parse_spin_groups(lines: &[&str]) -> Result<(Vec<SammySpinGroup>, f64), SammyParseError> {
    let mut groups = Vec::new();
    let mut target_spin = 0.0;
    let mut i = 0;

    fn col(line: &str, start: usize, end: usize) -> &str {
        if start >= line.len() {
            return "";
        }
        let actual_end = end.min(line.len());
        line[start..actual_end].trim()
    }

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.is_empty() {
            break;
        }

        let line = lines[i];

        let index: u32 = col(line, 0, 5)
            .parse()
            .map_err(|e| SammyParseError::new(format!("spin group index: {e}")))?;
        let n_ent: u32 = {
            let s = col(line, 5, 10);
            if s.is_empty() {
                1
            } else {
                s.parse()
                    .map_err(|e| SammyParseError::new(format!("spin group n_ent ({s:?}): {e}")))?
            }
        };
        let n_exit: u32 = {
            let s = col(line, 10, 15);
            if s.is_empty() {
                0
            } else {
                s.parse()
                    .map_err(|e| SammyParseError::new(format!("spin group n_exit ({s:?}): {e}")))?
            }
        };
        let j: f64 = col(line, 15, 20)
            .parse()
            .map_err(|e| SammyParseError::new(format!("spin group J: {e}")))?;
        let abund_end = 30;
        let abundance: f64 = {
            let s = col(line, 20, abund_end);
            if s.is_empty() {
                1.0
            } else {
                s.parse().map_err(|e| {
                    SammyParseError::new(format!("spin group abundance ({s:?}): {e}"))
                })?
            }
        };

        if !abundance.is_finite() || abundance < 0.0 {
            return Err(SammyParseError::new("invalid spin-group abundance"));
        }
        let tspin_start = 30;
        let group_target_spin = {
            let s = col(line, tspin_start, tspin_start + 5);
            if s.is_empty() {
                0.0
            } else {
                s.parse::<f64>().map_err(|e| {
                    SammyParseError::new(format!("spin group target spin ({s:?}): {e}"))
                })?
            }
        };
        if groups.is_empty() {
            target_spin = group_target_spin;
        }

        let isotope_label = if line.len() > 36 {
            let s = line[36..].split_whitespace().next().unwrap_or("");
            if s.is_empty() {
                None
            } else {
                Some(s.to_string())
            }
        } else {
            None
        };

        let n_channels = n_ent + n_exit;
        let mut l = 0u32;
        if i + 1 < lines.len() {
            let l_str = col(lines[i + 1], 18, 20);
            if !l_str.is_empty() {
                l = l_str.parse().unwrap_or(0);
            }
        }

        groups.push(SammySpinGroup {
            index,
            j,
            l,
            abundance,
            target_spin: group_target_spin,
            isotope_label,
        });

        i += 1 + n_channels as usize;
    }

    Ok((groups, target_spin))
}
