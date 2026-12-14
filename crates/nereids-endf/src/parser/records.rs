use super::{EndfParseError, Tab1};

const MAX_ENDF_COUNT: i32 = 1_000_000;

pub(super) fn checked_count(value: i32, label: &str) -> Result<usize, EndfParseError> {
    if value < 0 {
        return Err(EndfParseError::UnsupportedFormat(format!(
            "Negative ENDF count: {label}={value}"
        )));
    }
    if value > MAX_ENDF_COUNT {
        return Err(EndfParseError::UnsupportedFormat(format!(
            "ENDF count too large: {label}={value} (maximum {MAX_ENDF_COUNT})"
        )));
    }
    Ok(value as usize)
}

pub(super) struct ContRecord {
    pub(super) c1: f64,
    pub(super) c2: f64,
    pub(super) l1: i32,
    pub(super) l2: i32,
    pub(super) n1: i32,
    pub(super) n2: i32,
}

pub(super) fn parse_cont(lines: &[&str], pos: &mut usize) -> Result<ContRecord, EndfParseError> {
    if *pos >= lines.len() {
        return Err(EndfParseError::UnexpectedEof(
            "Expected CONT record but reached end of data".to_string(),
        ));
    }
    let line = lines[*pos];
    *pos += 1;

    Ok(ContRecord {
        c1: parse_endf_float(line, 0)?,
        c2: parse_endf_float(line, 1)?,
        l1: parse_endf_int(line, 2)?,
        l2: parse_endf_int(line, 3)?,
        n1: parse_endf_int(line, 4)?,
        n2: parse_endf_int(line, 5)?,
    })
}

pub(super) fn parse_list_values(
    lines: &[&str],
    pos: &mut usize,
    n_values: usize,
) -> Result<Vec<f64>, EndfParseError> {
    let n_lines = n_values.div_ceil(6);
    if n_lines > lines.len().saturating_sub(*pos) {
        return Err(EndfParseError::UnexpectedEof("short LIST".into()));
    }
    let mut values = Vec::with_capacity(n_values);

    for _ in 0..n_lines {
        if *pos >= lines.len() {
            return Err(EndfParseError::UnexpectedEof(
                "Expected LIST data but reached end".to_string(),
            ));
        }
        let line = lines[*pos];
        *pos += 1;

        let remaining = n_values - values.len();
        let fields_on_line = remaining.min(6);

        for field in 0..fields_on_line {
            values.push(parse_endf_float(line, field)?);
        }
    }

    Ok(values)
}

pub(super) fn parse_endf_float(line: &str, field: usize) -> Result<f64, EndfParseError> {
    let raw = line
        .get(field * 11..field * 11 + 11)
        .ok_or_else(|| EndfParseError::UnexpectedEof("short numeric field".into()))?
        .trim();
    if raw.is_empty() {
        return Ok(0.0);
    }
    let value = raw
        .parse::<f64>()
        .or_else(|_| {
            let mut normalized = raw.replace(['D', 'd'], "E").replace(' ', "");
            if !normalized.contains(['E', 'e'])
                && let Some(i) = normalized.get(1..).and_then(|tail| tail.find(['+', '-']))
            {
                normalized.insert(i + 1, 'E');
            }
            normalized.parse()
        })
        .map_err(|_| EndfParseError::InvalidNumber(raw.into()))?;
    if !value.is_finite() {
        return Err(EndfParseError::InvalidNumber(raw.into()));
    }
    Ok(value)
}

pub(super) fn parse_endf_int(line: &str, field_index: usize) -> Result<i32, EndfParseError> {
    let start = field_index * 11;
    let end = start + 11;

    let field = line
        .get(start..end)
        .ok_or_else(|| EndfParseError::InvalidNumber("invalid integer field".into()))?;
    let trimmed = field.trim();

    if trimmed.is_empty() {
        return Ok(0);
    }

    if let Ok(v) = trimmed.parse::<i32>() {
        return Ok(v);
    }

    if let Ok(v) = parse_endf_float(line, field_index) {
        if v.fract() != 0.0 || v < i32::MIN as f64 || v > i32::MAX as f64 {
            return Err(EndfParseError::InvalidNumber(format!(
                "Non-integral value in ENDF int field: '{}' (={})",
                field, v
            )));
        }
        return Ok(v.round() as i32);
    }

    Err(EndfParseError::InvalidNumber(format!(
        "Cannot parse ENDF int: '{}'",
        field
    )))
}

pub(super) fn parse_tab1(lines: &[&str], pos: &mut usize) -> Result<Tab1, EndfParseError> {
    let cont = parse_cont(lines, pos)?;
    let nr = checked_count(cont.n1, "NR")?;
    let np = checked_count(cont.n2, "NP")?;

    let interp_raw = parse_list_values(lines, pos, nr * 2)?;
    let mut boundaries = Vec::with_capacity(nr);
    let mut interp_codes = Vec::with_capacity(nr);
    for i in 0..nr {
        let nbt_raw = interp_raw[i * 2];
        let int_raw = interp_raw[i * 2 + 1];

        if nbt_raw.fract() != 0.0 || nbt_raw < 1.0 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "TAB1 NBT[{}] is not a positive integer: {}",
                i, nbt_raw
            )));
        }
        if int_raw.fract() != 0.0 {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "TAB1 INT[{}] is not an integer: {}",
                i, int_raw
            )));
        }
        let int_code = int_raw.round() as u32;
        if !(1..=5).contains(&int_code) {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "TAB1 INT[{}]={} is out of range 1..=5",
                i, int_code
            )));
        }
        let nbt = nbt_raw.round() as usize;

        if let Some(&prev) = boundaries.last()
            && nbt <= prev
        {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "TAB1 NBT[{}]={} is not greater than NBT[{}]={}",
                i,
                nbt,
                i - 1,
                prev
            )));
        }
        boundaries.push(nbt);
        interp_codes.push(int_code);
    }

    if nr == 0 {
        return Err(EndfParseError::UnsupportedFormat(
            "TAB1 has no interpolation regions".into(),
        ));
    }
    {
        let last_nbt = *boundaries.last().unwrap();
        if last_nbt != np {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "TAB1 last NBT={} does not equal NP={}",
                last_nbt, np
            )));
        }
    }

    if np == 0 {
        return Err(EndfParseError::UnsupportedFormat(
            "TAB1 NP=0: table must have at least one point".to_string(),
        ));
    }

    let data_raw = parse_list_values(lines, pos, np * 2)?;
    let mut points = Vec::with_capacity(np);
    for i in 0..np {
        let x = data_raw[i * 2];
        let y = data_raw[i * 2 + 1];
        if let Some(&(x_prev, _)) = points.last()
            && x < x_prev
        {
            return Err(EndfParseError::UnsupportedFormat(format!(
                "TAB1 energy decreases from {} eV at index {} to {} eV at index {}",
                x_prev,
                i - 1,
                x,
                i
            )));
        }
        points.push((x, y));
    }

    Ok(Tab1 {
        boundaries,
        interp_codes,
        points,
    })
}

#[cfg(test)]
mod tests {
    use super::parse_endf_float;

    #[test]
    fn endf_number_fields() {
        for (field, value) in [
            (" 1.234567+6", 1_234_567.0),
            ("-1.234567-6", -0.000001234567),
            (" 1.00000+10", 1e10),
            ("           ", 0.0),
        ] {
            assert_eq!(parse_endf_float(field, 0).unwrap(), value);
        }
    }
}
