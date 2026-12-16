use crate::resonance::*;
use nereids_core::types::Isotope;
use std::collections::BTreeMap;

#[cfg(test)]
mod parameters;
mod records;
mod rml;
mod unresolved;

use records::{checked_count, parse_cont, parse_list_values, parse_tab1};

// ENDF-102 section 2.1 gives radii in units of ten femtometers.
const ENDF_RADIUS_TO_FM: f64 = 10.0;

fn invalid(message: &str) -> EndfParseError {
    EndfParseError::UnsupportedFormat(message.into())
}

/// Read one material's resonance parameters and smooth cross sections.
pub fn parse_endf(text: &str) -> Result<ResonanceData, EndfParseError> {
    parse_endf_with_warnings(text, |message| eprintln!("Warning: {message}"))
}

/// Read one material and report accepted header discrepancies and omitted File 3 sections.
pub fn parse_endf_with_warnings(
    text: &str,
    mut warn: impl FnMut(String),
) -> Result<ResonanceData, EndfParseError> {
    let mut sections: BTreeMap<(i32, i32), Vec<&str>> = BTreeMap::new();
    let mut material = None;
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let id = |start, end| {
            line.get(start..end)
                .and_then(|v: &str| v.trim().parse::<i32>().ok())
                .ok_or_else(|| invalid("invalid ENDF record identifiers"))
        };
        let mf = id(70, 72)?;
        let mt = id(72, 75)?;
        if !matches!((mf, mt), (1, 451) | (2, 151) | (3, 1..=999)) {
            continue;
        }
        let mat = u32::try_from(id(66, 70)?).map_err(|_| invalid("negative MAT"))?;
        if material.replace(mat).is_some_and(|first| first != mat) {
            return Err(invalid("multiple materials"));
        }
        let section = sections.entry((mf, mt)).or_default();
        if mf != 1 || section.len() < 3 {
            section.push(line);
        }
    }
    let header = sections.remove(&(1, 451)).unwrap_or_default();
    let info = header
        .first()
        .map(|line| -> Result<_, EndfParseError> {
            let za = records::parse_endf_float(line, 0)?;
            let awr = records::parse_endf_float(line, 1)?;
            let lrp = records::parse_endf_int(line, 2)?;
            Ok((za, awr, lrp))
        })
        .transpose()?;
    let evaluation = identity(text, material, &header, &mut warn)?;
    if let Some((_, _, 2)) = info {
        return Err(invalid("LRP=2 reconstructed evaluations are unsupported"));
    }
    let mut ranges = Vec::new();
    let has_material_headers = info.is_some() && sections.contains_key(&(2, 151));
    let (material_za, awr) = if let Some(lines) = sections.remove(&(2, 151)) {
        let mut pos = 0;
        let head = parse_cont(&lines, &mut pos)?;
        if head.n1 != 1 {
            return Err(invalid("MF=2 requires one isotope"));
        }
        let iso = parse_cont(&lines, &mut pos)?;
        if iso.c1 != head.c1 {
            return Err(invalid("MF=2 MT=151 ZAI differs from material ZA"));
        }
        if iso.c2 != 1.0 {
            return Err(invalid("MF=2 MT=151 requires ABN=1 for one isotope"));
        }
        if !matches!(iso.l2, 0 | 1) {
            return Err(invalid("unsupported LFW"));
        }
        let radius_only = (info.is_some_and(|(za, _, lrp)| lrp == 0 && za == head.c1)
            && iso.n1 == 1
            && iso.l2 == 0)
            .then(|| Isotope::from_za(head.c1 as u32))
            .transpose()?;
        for _ in 0..checked_count(iso.n1, "NER")? {
            if let Some(range) = read_range(&lines, &mut pos, iso.l2, radius_only, &mut warn)? {
                ranges.push(range);
            }
        }
        if pos != lines.len() {
            return Err(invalid("unconsumed File 2 records"));
        }
        if info.is_some_and(|(za, _, _)| za != head.c1) {
            return Err(invalid("File 1 and File 2 ZA differ"));
        }
        (head.c1, head.c2)
    } else if let Some((za, awr, -1 | 0)) = info {
        (za, awr)
    } else {
        return Err(EndfParseError::MissingSection("MF=2 MT=151".into()));
    };
    if material_za.fract() != 0.0 || !(1.0..=u32::MAX as f64).contains(&material_za) || awr <= 0.0 {
        return Err(invalid("invalid material ZA or AWR"));
    }
    let za = material_za as u32;
    let isotope = Isotope::from_za(za)?;
    let mut smooth = SmoothCrossSections::new();
    for ((_, mt), rows) in sections {
        let mt = mt as u32;
        match read_cross_section(
            &rows,
            material_za,
            (mt == 1 && has_material_headers).then_some(isotope),
            &mut warn,
        ) {
            Ok(table) => {
                smooth.insert(mt, table);
            }
            Err(source) => {
                let error = EndfParseError::FileThree {
                    isotope,
                    mt,
                    source: Box::new(source),
                };
                if RECONSTRUCTION_MTS.contains(&mt) {
                    return Err(error);
                }
                warn(format!("Omitted unused section {error}"));
            }
        }
    }
    Ok(ResonanceData {
        evaluation,
        isotope,
        za,
        awr,
        ranges,
        smooth,
    })
}

// ENDF-102 §1.1, MF=1 MT=451.
fn identity(
    text: &str,
    mat: Option<u32>,
    rows: &[&str],
    mut warn: impl FnMut(String),
) -> Result<nereids_core::records::Evaluation, EndfParseError> {
    use nereids_core::records::{Evaluation, EvaluationSource};
    use ring::digest::{SHA256, digest};
    use std::fmt::Write;
    let mut sha = String::with_capacity(64);
    for byte in digest(&SHA256, text.as_bytes()).as_ref() {
        write!(sha, "{byte:02x}").unwrap();
    }
    let mut field = |row: usize, column, name| {
        let Some(line) = rows.get(row) else {
            return Ok(None);
        };
        if line
            .get(11 * column..11 * (column + 1))
            .is_some_and(|s| s.trim().is_empty())
        {
            warn(format!("Omitted blank MF=1 MT=451 {name}"));
            return Ok(None);
        }
        match records::parse_endf_int(line, column) {
            Ok(value) => u32::try_from(value)
                .map(Some)
                .map_err(|_| invalid(&format!("negative {name}"))),
            Err(_) if records::parse_endf_float(line, column).is_ok_and(|v| v < 0.) => {
                Err(invalid(&format!("negative {name}")))
            }
            Err(error) => {
                if row != 2 {
                    warn(format!("Omitted unreadable MF=1 MT=451 {name}: {error}"));
                }
                Ok(None)
            }
        }
    };
    let nlib = field(0, 4, "NLIB")?;
    let nmod = field(0, 5, "NMOD")?;
    let lis = field(1, 2, "LIS")?;
    let liso = field(1, 3, "LISO")?;
    let nfor = field(1, 5, "NFOR")?;
    let nver = field(2, 5, "NVER")?;
    let lrel = field(2, 2, "LREL")?;
    // Text in a legacy header can leave apparently numeric blanks on the same row.
    let (nver, lrel) = if rows.len() >= 3 && parse_cont(rows, &mut 2).is_err() {
        warn("Omitted NVER and LREL from unreadable MF=1 MT=451 header line 3.".into());
        (None, None)
    } else {
        (nver, lrel)
    };
    Ok(Evaluation {
        source: EvaluationSource::Text,
        embedded: false,
        library: None,
        sha256: Some(sha),
        mat,
        nlib,
        nmod,
        lis,
        liso,
        nfor,
        nver,
        lrel,
    })
}

/// File 3 reactions used for total, elastic, nonelastic, fission and capture cross sections.
pub const RECONSTRUCTION_MTS: [u32; 5] = [1, 2, 3, 18, 102];

fn isotope_label(isotope: Isotope) -> String {
    format!(
        "{}-{}",
        isotope.element_symbol().unwrap_or("?"),
        isotope.a()
    )
}

fn read_cross_section(
    rows: &[&str],
    za: f64,
    redundant_total: Option<Isotope>,
    warn: &mut impl FnMut(String),
) -> Result<Tab1, EndfParseError> {
    let mut pos = 0;
    let section_za = parse_cont(rows, &mut pos)?.c1;
    if section_za != za {
        let Some(isotope) = redundant_total.filter(|_| section_za == za + 0.001) else {
            return Err(invalid("File 3 ZA differs from material ZA"));
        };
        warn(format!(
            "{} MF=3 MT=1 ZA={section_za} differs from File 1 and File 2 ZA={za}",
            isotope_label(isotope)
        ));
    }
    let table = parse_tab1(rows, &mut pos)?;
    if pos != rows.len() {
        return Err(invalid("unconsumed File 3 records"));
    }
    Ok(table)
}

fn read_range(
    lines: &[&str],
    pos: &mut usize,
    lfw: i32,
    radius_only: Option<Isotope>,
    warn: &mut impl FnMut(String),
) -> Result<Option<ResonanceRange>, EndfParseError> {
    let header = parse_cont(lines, pos)?;
    let zero_bounds = radius_only.filter(|_| {
        header.c1 == 0.0
            && header.c2 == 0.0
            && [header.l1, header.l2, header.n1, header.n2] == [0; 4]
    });
    if header.c1 >= header.c2 && zero_bounds.is_none() {
        return Err(invalid("invalid resonance interval"));
    }
    if !matches!((header.n1, header.n2), (0, 0 | 1) | (1, 0..=2)) {
        return Err(invalid(&format!(
            "MF=2 MT=151 unsupported NRO={}, NAPS={}",
            header.n1, header.n2
        )));
    }
    if (header.l1, header.l2, header.n1) == (1, 7, 1) {
        return Err(invalid(
            "MF=2 MT=151 LRF=7 requires NRO=0 for channel radii",
        ));
    }
    let ap_table = if header.n1 == 1 {
        let mut table = parse_tab1(lines, pos)?;
        for (_, radius) in &mut table.points {
            *radius *= ENDF_RADIUS_TO_FM;
        }
        Some(table)
    } else {
        None
    };
    let mut ctx = RangeParseContext {
        lines,
        pos,
        energy_low: header.c1,
        energy_high: header.c2,
        naps: header.n2,
        ap_table,
    };
    let range = match (header.l1, header.l2) {
        (0, 0) => {
            let radius = parse_cont(ctx.lines, ctx.pos)?;
            if [radius.l1, radius.l2, radius.n1, radius.n2] != [0; 4] {
                return Err(invalid("invalid scattering-radius record"));
            }
            if radius.c2 < 0. {
                return Err(invalid("negative AP in MF=2 MT=151 radius-only record"));
            }
            if ctx
                .ap_table
                .as_ref()
                .is_some_and(|t| t.points.iter().any(|p| p.1 < 0.))
            {
                return Err(invalid("negative AP(E) in MF=2 MT=151 radius-only record"));
            }
            if let Some(isotope) = zero_bounds {
                warn(format!(
                    "{} MF=2 MT=151 has EL=EH=0 for a scattering radius only",
                    isotope_label(isotope)
                ));
            }
            return Ok(None);
        }
        (1, 1) => read_resolved(&mut ctx, ResonanceFormalism::SLBW)?,
        (1, 2) => read_resolved(&mut ctx, ResonanceFormalism::MLBW)?,
        (1, 3) => read_resolved(&mut ctx, ResonanceFormalism::ReichMoore)?,
        (1, 7) => rml::read(&mut ctx)?,
        (2, lrf @ (1 | 2)) => unresolved::read(&mut ctx, lrf, lfw)?,
        _ => return Err(invalid("unsupported LRU/LRF combination")),
    };
    range
        .validate_radii()
        .map_err(EndfParseError::UnsupportedFormat)?;
    Ok(Some(range))
}

fn read_resolved(
    ctx: &mut RangeParseContext<'_>,
    formalism: ResonanceFormalism,
) -> Result<ResonanceRange, EndfParseError> {
    let header = parse_cont(ctx.lines, ctx.pos)?;
    let rm = formalism == ResonanceFormalism::ReichMoore;
    let mut l_groups = Vec::new();
    for _ in 0..checked_count(header.n1, "NLS")? {
        let group = parse_cont(ctx.lines, ctx.pos)?;
        let l = u32::try_from(group.l1).map_err(|_| invalid("negative orbital momentum"))?;
        if group.n1
            != group
                .n2
                .checked_mul(6)
                .ok_or_else(|| invalid("NRS overflow"))?
            || (!rm && !matches!(group.l2, 0 | 1))
        {
            return Err(invalid("invalid resonance LIST count or LRX"));
        }
        let values = parse_list_values(ctx.lines, ctx.pos, checked_count(group.n1, "NPL")?)?;
        let start = if rm { 2 } else { 3 };
        let resonances = values
            .as_chunks::<6>()
            .0
            .iter()
            .map(|r| Resonance {
                energy: r[0],
                j: r[1],
                gn: r[start],
                gg: r[start + 1],
                gfa: r[start + 2],
                gfb: if rm { r[5] } else { 0.0 },
            })
            .collect();
        l_groups.push(LGroup {
            l,
            awr: group.c1,
            apl: if rm {
                group.c2 * ENDF_RADIUS_TO_FM
            } else {
                0.0
            },
            qx: if rm { 0.0 } else { group.c2 },
            lrx: if rm { 0 } else { group.l2 },
            resonances,
        });
    }
    Ok(ResonanceRange {
        energy_low: ctx.energy_low,
        energy_high: ctx.energy_high,
        resolved: true,
        formalism,
        target_spin: header.c1,
        scattering_radius: header.c2 * ENDF_RADIUS_TO_FM,
        naps: ctx.naps,
        ap_table: ctx.ap_table.take(),
        l_groups,
        rml: None,
        urr: None,
        r_external: Vec::new(),
    })
}

struct RangeParseContext<'a> {
    lines: &'a [&'a str],
    pos: &'a mut usize,
    energy_low: f64,
    energy_high: f64,
    naps: i32,
    ap_table: Option<Tab1>,
}

/// Errors in ENDF structure, numeric fields, or isotope identity.
#[derive(Debug, thiserror::Error)]
pub enum EndfParseError {
    #[error("{isotope} MF=3 MT={mt}: {source}")]
    FileThree {
        isotope: Isotope,
        mt: u32,
        source: Box<Self>,
    },

    #[error("Missing section: {0}")]
    MissingSection(String),

    #[error("Unsupported format: {0}")]
    UnsupportedFormat(String),

    #[error("Invalid number: {0}")]
    InvalidNumber(String),

    #[error("Unexpected end of file: {0}")]
    UnexpectedEof(String),

    #[error("Invalid isotope: {0}")]
    InvalidIsotope(#[from] nereids_core::error::NereidsError),
}
