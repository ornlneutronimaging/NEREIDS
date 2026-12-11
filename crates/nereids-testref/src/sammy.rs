use nereids_endf::background::ExternalBackground;
use std::fmt;

use nereids_core::types::Isotope;

use nereids_endf::resonance::{
    LGroup, Resonance, ResonanceData, ResonanceFormalism, ResonanceRange,
};

#[derive(Debug)]
pub struct SammyParseError {
    message: String,
}

impl fmt::Display for SammyParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SAMMY parse error: {}", self.message)
    }
}

impl std::error::Error for SammyParseError {}

impl SammyParseError {
    fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

#[derive(Debug, Clone)]
struct SammyResonance {
    energy_ev: f64,
    gamma_gamma_ev: f64,
    gamma_n_ev: f64,
    gamma_f1_ev: f64,
    gamma_f2_ev: f64,
    spin_group: u32,
}

#[derive(Debug, Clone)]
struct IsotopicMass {
    awr: f64,
    abundance: Option<f64>,
    spin_groups: Vec<u32>,
}

#[derive(Debug, Clone)]
struct SammyParFile {
    resonances: Vec<SammyResonance>,
    radius_overrides: std::collections::HashMap<u32, f64>,
    r_external: std::collections::HashMap<u32, [f64; 7]>,
    isotopic_masses: Vec<IsotopicMass>,
}

#[derive(Debug, Clone)]
struct SammySpinGroup {
    index: u32,
    j: f64,
    l: u32,
    abundance: f64,
    target_spin: f64,
    isotope_label: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SammyObservationType {
    #[default]
    Transmission,
    TotalCrossSection,
    Fission,
}

#[derive(Debug, Clone)]
pub struct SammyInpConfig {
    pub title: String,
    pub isotope_symbol: String,
    pub awr: f64,
    pub energy_min_ev: f64,
    pub energy_max_ev: f64,
    pub temperature_k: f64,
    pub flight_path_m: f64,
    pub delta_l_sammy: f64,
    pub delta_e_sammy: f64,
    pub delta_g_sammy: f64,
    pub no_broadening: bool,
    pub high_energy_gaussian: bool,
    /// Lower energy limit for Doppler broadening, in eV.
    pub low_energy_cutoff: f64,
    /// Upper energy in eV and time-bin width in microseconds.
    pub channel_widths: Vec<(f64, f64)>,
    /// Time zero in microseconds and flight-path multiplier.
    pub time_calibration: Option<(f64, f64)>,
    pub scattering_radius_fm: f64,
    pub thickness_atoms_barn: f64,
    pub target_spin: f64,
    total_normalization: Option<[f64; 6]>,
    unsupported_curve: Option<&'static str>,
    spin_groups: Vec<SammySpinGroup>,
    pub observation_type: SammyObservationType,
}
#[cfg(test)]
fn sammy_to_nereids_resolution(inp: &SammyInpConfig) -> Option<(f64, f64, f64, f64)> {
    if inp.no_broadening {
        return None;
    }

    let delta_l = inp.delta_l_sammy;
    let delta_g = inp.delta_g_sammy.abs();
    let delta_e = inp.delta_e_sammy;

    if delta_l == 0.0 && delta_g == 0.0 && delta_e == 0.0 {
        return None;
    }

    let delta_t_us = delta_g / (2.0 * 2.0_f64.ln().sqrt());
    let delta_l_m = delta_l / 6.0_f64.sqrt();

    Some((inp.flight_path_m, delta_t_us, delta_l_m, delta_e))
}

#[derive(Debug, Clone)]
pub struct SammyPltRecord {
    pub energy_kev: f64,
    pub data: f64,
    pub uncertainty: f64,
    pub theory_initial: f64,
    pub theory_final: f64,
}
fn parse_sammy_plt(
    content: &str,
    energy_to_kev: f64,
) -> Result<Vec<SammyPltRecord>, SammyParseError> {
    let mut records = Vec::new();
    for (i, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("Energy") || trimmed.contains("Th_initial") {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.len() < 4 {
            return Err(SammyParseError::new(format!(
                "line {}: expected >=4 columns, got {}",
                i + 1,
                fields.len()
            )));
        }
        let parse = |s: &str, col: &str| {
            let value = s.parse::<f64>().map_err(|e| {
                SammyParseError::new(format!("line {}: cannot parse {col}: {e}", i + 1))
            })?;
            if !value.is_finite() {
                return Err(SammyParseError::new(format!(
                    "line {}: non-finite {col}",
                    i + 1
                )));
            }
            Ok(value)
        };
        records.push(SammyPltRecord {
            energy_kev: parse(fields[0], "energy")? * energy_to_kev,
            data: parse(fields[1], "data")?,
            uncertainty: parse(fields[2], "uncertainty")?,
            theory_initial: parse(fields[3], "theory_initial")?,
            theory_final: if fields.len() >= 5 {
                parse(fields[4], "theory_final")?
            } else {
                0.0
            },
        });
    }
    if records.is_empty() {
        return Err(SammyParseError::new("no data records found in .plt file"));
    }
    Ok(records)
}

fn parse_fortran_float(s: &str) -> Result<f64, std::num::ParseFloatError> {
    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }
    if let Some(pos) = s.find(['D', 'd']) {
        let mut fixed = String::with_capacity(s.len());
        fixed.push_str(&s[..pos]);
        fixed.push('E');
        fixed.push_str(&s[pos + 1..]);
        return fixed.parse::<f64>();
    }
    if s.len() > 1 {
        for (i, c) in s[1..].char_indices() {
            let pos = i + 1;
            if (c == '+' || c == '-') && s.as_bytes()[pos - 1].is_ascii_digit() {
                let mut fixed = String::with_capacity(s.len() + 1);
                fixed.push_str(&s[..pos]);
                fixed.push('E');
                fixed.push_str(&s[pos..]);
                return fixed.parse::<f64>();
            }
        }
    }
    s.parse::<f64>()
}

mod convert;
mod inp;
mod par;
#[cfg(test)]
mod samtry;
#[cfg(test)]
fn parse_endf_deck(text: &str) -> Result<ResonanceData, nereids_endf::parser::EndfParseError> {
    // Some SAMMY decks end with a bare file number.
    let records = text
        .trim_end()
        .rsplit_once('\n')
        .filter(|(_, last)| last.trim() == "2")
        .map_or(text, |(records, _)| records);
    if records.lines().take(2).count() == 2
        && records
            .lines()
            .take(2)
            .all(|line| line.starts_with(" 9.524101+4") && line.get(66..75) == Some("9543 2151"))
    {
        // ENDF-102 §0.5: MAT 9543 identifies ground-state Am-241; ZA and ZAI are 95241.
        let mut am241 = records.to_owned();
        let second = records.find('\n').unwrap() + 1;
        am241.replace_range(second..second + 11, " 9.524100+4");
        am241.replace_range(..11, " 9.524100+4");
        return nereids_endf::parser::parse_endf(&am241);
    }
    nereids_endf::parser::parse_endf(records)
}

#[cfg(test)]
mod unbroadened;

use convert::sammy_to_resonance_data_multi;
use inp::parse_sammy_inp;
use par::parse_sammy_par;
use std::path::{Path, PathBuf};

pub struct SammyCase {
    /// Resonance data and abundance for each group of equally weighted channels.
    pub resonance_data: Vec<(ResonanceData, f64)>,
    pub conditions: SammyInpConfig,
    pub reference_curve: Vec<SammyPltRecord>,
}

fn mass_ratio(mass_u: f64) -> Result<f64, SammyParseError> {
    if !mass_u.is_finite() || mass_u <= 0.0 {
        return Err(SammyParseError::new("expected a positive finite mass in u"));
    }
    Ok(mass_u / crate::NEUTRON_MASS_U)
}

impl From<std::io::Error> for SammyParseError {
    fn from(error: std::io::Error) -> Self {
        Self::new(error.to_string())
    }
}

fn unique_file(dir: &Path, extension: &str) -> Result<PathBuf, SammyParseError> {
    let mut found = None;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) == Some(extension)
            && found.replace(path).is_some()
        {
            return Err(SammyParseError::new(format!(
                "multiple .{extension} files in {}",
                dir.display()
            )));
        }
    }
    found.ok_or_else(|| SammyParseError::new(format!("missing .{extension} in {}", dir.display())))
}

fn broadening(content: &str) -> Result<Option<[Option<f64>; 6]>, SammyParseError> {
    for (line, row) in content.lines().zip(content.lines().skip(1)) {
        let key = line.trim().to_ascii_uppercase();
        if !(key == "BROADENING" || key.starts_with("BROADENING PARAMETER"))
            || row.trim().is_empty()
        {
            continue;
        }
        let field = |start: usize, width: usize| {
            row.get(start..row.len().min(start + width))
                .unwrap_or("")
                .trim()
        };
        let mut values = [None; 6];
        for (i, value) in values.iter_mut().enumerate() {
            let flag = field(60 + 2 * i, 2);
            let raw = field(10 * i, 10);
            if flag == "-2" {
                continue;
            }
            if !matches!(flag, "" | "-1" | "0" | "1" | "3") {
                return Err(SammyParseError::new(format!(
                    "invalid BROADENING flag {flag}"
                )));
            }
            let number = parse_fortran_float(if raw.is_empty() { "0" } else { raw })
                .map_err(|e| SammyParseError::new(e.to_string()))?;
            if !number.is_finite() {
                return Err(SammyParseError::new("non-finite BROADENING parameter"));
            }
            *value = Some(number);
        }
        return Ok(Some(values));
    }
    Ok(None)
}

fn read_files(
    inp_path: &Path,
    par_path: &Path,
    plt_path: &Path,
) -> Result<(SammyInpConfig, SammyParFile, Vec<SammyPltRecord>), SammyParseError> {
    let input = std::fs::read_to_string(inp_path)?;
    let parameters = std::fs::read_to_string(par_path)?;
    let inp = read_conditions(&input, &parameters)?;
    let par = parse_sammy_par(&parameters)?;
    let curve = parse_sammy_plt(
        &std::fs::read_to_string(plt_path)?,
        plot_energy_to_kev(&input, inp.energy_max_ev),
    )?;
    Ok((inp, par, curve))
}

fn read_conditions(input: &str, parameters: &str) -> Result<SammyInpConfig, SammyParseError> {
    if !input.is_ascii() || !parameters.is_ascii() {
        return Err(SammyParseError::new(
            "expected ASCII input and parameter cards",
        ));
    }
    let mut inp = parse_sammy_inp(input)?;
    if inp.observation_type == SammyObservationType::TotalCrossSection {
        for text in [input, parameters] {
            let mut lines = text.lines();
            if lines.any(|s| {
                let key = s.trim().to_ascii_uppercase();
                key.starts_with("NORMA") && key.contains("BACK")
            }) {
                let row = lines
                    .next()
                    .ok_or_else(|| SammyParseError::new("missing normalization card"))?;
                let mut values = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                for (i, bytes) in row.as_bytes().chunks(10).take(6).enumerate() {
                    let field = std::str::from_utf8(bytes).unwrap().trim();
                    if !field.is_empty() {
                        values[i] = parse_fortran_float(field)
                            .map_err(|_| SammyParseError::new("invalid normalization parameter"))?;
                        if !values[i].is_finite() {
                            return Err(SammyParseError::new("non-finite normalization parameter"));
                        }
                    }
                }
                inp.total_normalization = Some(values);
            }
        }
    }
    let from_input = broadening(input)?;
    let from_par = broadening(parameters)?;
    if from_input.is_some() && from_par.is_some() {
        return Err(SammyParseError::new("duplicate BROADENING parameter sets"));
    }
    if let Some([radius, temp, thickness, dl, dg, de]) = from_input.or(from_par) {
        inp.scattering_radius_fm = radius.unwrap_or(inp.scattering_radius_fm);
        inp.temperature_k = temp.unwrap_or(inp.temperature_k);
        inp.thickness_atoms_barn = thickness.unwrap_or(inp.thickness_atoms_barn);
        inp.delta_l_sammy = dl.unwrap_or(inp.delta_l_sammy);
        inp.delta_g_sammy = dg.unwrap_or(inp.delta_g_sammy);
        inp.delta_e_sammy = de.unwrap_or(inp.delta_e_sammy);
    }
    if let Some(row) = parameters
        .lines()
        .find(|line| line.to_ascii_uppercase().starts_with("TZERO"))
    {
        let field = |i: usize| -> Result<f64, SammyParseError> {
            parse_fortran_float(row.get(i..(i + 10).min(row.len())).unwrap_or("").trim())
                .map_err(|_| SammyParseError::new("invalid TZERO parameter"))
        };
        inp.time_calibration = Some((field(10)?, field(30)?));
        if inp.flight_path_m == 0.0 {
            inp.flight_path_m = field(50)?;
        }
    }
    if parameters
        .lines()
        .any(|line| line.trim().to_ascii_uppercase().starts_with("ORRES"))
    {
        inp.unsupported_curve = Some("ORELA resolution function");
    }
    if parameters.lines().any(|line| {
        line.trim()
            .to_ascii_uppercase()
            .starts_with("CHANNEL RADII IN KEY")
    }) {
        inp.unsupported_curve = Some("keyword channel radii");
    }
    Ok(inp)
}

fn plot_energy_to_kev(input: &str, maximum_ev: f64) -> f64 {
    // ORNL/TM-9179/R8, Table VI A1.2, plot energy units.
    let mut scale = if maximum_ev < 1000.0 { 0.001 } else { 1.0 };
    for command in input
        .lines()
        .skip(2)
        .take_while(|line| !line.trim().is_empty())
    {
        let upper = command.trim().to_ascii_uppercase();
        let unit = upper.split([' ', '=']).next().unwrap_or("");
        match unit {
            "EV" | "RECONSTRUCT" => scale = 0.001,
            "KEV" => scale = 1.0,
            "MEV" => scale = 1000.0,
            _ => {}
        }
    }
    scale
}

/// Read the reference curve and input conditions with parameter-card overrides.
///
/// The directory contains one .inp and one .par file. The .plt file is in the same directory or its answers subdirectory.
pub fn read_case(dir: &Path) -> Result<SammyCase, SammyParseError> {
    let answers = dir.join("answers");
    let (conditions, par, reference_curve) = read_files(
        &unique_file(dir, "inp")?,
        &unique_file(dir, "par")?,
        &unique_file(if answers.is_dir() { &answers } else { dir }, "plt")?,
    )?;
    if let Some(option) = conditions.unsupported_curve {
        return Err(SammyParseError::new(format!(
            "unsupported comparison option: {option}"
        )));
    }
    let resonance_data = sammy_to_resonance_data_multi(&conditions, &par)?;
    Ok(SammyCase {
        resonance_data,
        conditions,
        reference_curve,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isotopic_abundance_assignments() {
        let input = include_str!(
            "../../../tests/data/samtry/tr007_fe56_transmission_doppler_resolution/t007a.inp"
        );
        let par = include_str!(
            "../../../tests/data/samtry/tr007_fe56_transmission_doppler_resolution/t007a.par"
        );
        let conditions = parse_sammy_inp(input).unwrap();
        for (flag, weights) in [("-2", vec![0.9999, 0.9172]), ("00", vec![0.0])] {
            let parameters = format!(
                "{par}\nISOTOPIC MASSES\n{:10}{:10}{:10}{flag} 1 2\n",
                "55.9", "0.0", "0.0"
            );
            let parsed = parse_sammy_par(&parameters).unwrap();
            let components = sammy_to_resonance_data_multi(&conditions, &parsed).unwrap();
            assert_eq!(
                components.iter().map(|(_, w)| *w).collect::<Vec<_>>(),
                weights
            );
        }
        for (weight, groups) in [("NaN", " 1"), ("-1", " 1"), ("0.5", " 1 1"), ("0.5", " 3")] {
            let parameters = format!(
                "{par}\nISOTOPIC MASSES\n{:10}{weight:10}{:10}00{groups}\n",
                "55.9", "0.0"
            );
            assert!(
                parse_sammy_par(&parameters)
                    .and_then(|p| sammy_to_resonance_data_multi(&conditions, &p))
                    .is_err()
            );
        }
    }

    #[test]
    fn broadening_conditions_from_parameter_cards() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/samtry");
        for (case, stem, temperature, dl, dg, de) in [
            (
                "tr022_fe56_transmission_exp_tail",
                "t022a",
                Some(181.0),
                None,
                None,
                None,
            ),
            (
                "tr098_u238_transmission_clm",
                "t098a",
                None,
                None,
                Some(0.0),
                Some(0.010),
            ),
            (
                "tr157_u238_transmission_broadening_options",
                "t157a",
                None,
                Some(0.0),
                Some(0.0),
                Some(0.0),
            ),
        ] {
            let dir = dir.join(case);
            let inp = std::fs::read_to_string(dir.join(format!("{stem}.inp"))).unwrap();
            let par = std::fs::read_to_string(dir.join(format!("{stem}.par"))).unwrap();
            let conditions = read_conditions(&inp, &par).unwrap();
            for (actual, expected) in [
                (conditions.temperature_k, temperature),
                (conditions.delta_l_sammy, dl),
                (conditions.delta_g_sammy, dg),
                (conditions.delta_e_sammy, de),
            ] {
                if let Some(value) = expected {
                    assert_eq!(actual, value);
                }
            }
        }
    }

    #[test]
    #[ignore = "open: needs the SAMMY listing"]
    fn tr168c_printed_conditions() {
        assert_printed_conditions(
            "tr168c",
            "tr168_fe56_transmission_pup",
            "t168c",
            "t168b",
            "rcc",
        );
    }

    #[test]
    #[ignore = "open: needs the SAMMY listing"]
    fn tr157a_printed_conditions() {
        assert_printed_conditions(
            "tr157a",
            "tr157_u238_transmission_broadening_options",
            "t157a",
            "t157a",
            "raa",
        );
    }

    fn assert_printed_conditions(case: &str, folder: &str, input: &str, par: &str, plot: &str) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/data/samtry")
            .join(folder);
        let raw = std::fs::read(dir.join(format!("answers/{plot}-conditions.json")))
            .unwrap_or_else(|e| {
                panic!("extract the {case} listing with scripts/sammy_lpt_reference.py: {e}")
            });
        let reference: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(reference["case"], case);
        let (inp, _, _) = read_files(
            &dir.join(format!("{input}.inp")),
            &dir.join(format!("{par}.par")),
            &dir.join(format!("answers/{plot}.plt")),
        )
        .unwrap();
        for (name, observed) in [
            ("mass_u", inp.awr * crate::NEUTRON_MASS_U),
            ("temperature_k", inp.temperature_k),
            ("thickness_atoms_barn", inp.thickness_atoms_barn),
            ("delta_l", inp.delta_l_sammy),
            ("delta_g", inp.delta_g_sammy),
            ("delta_e", inp.delta_e_sammy),
        ] {
            let field = &reference["fields"][name];
            assert!(
                (observed - field["value"].as_f64().unwrap()).abs()
                    <= field["rounding"].as_f64().unwrap(),
                "{name}"
            );
        }
    }

    #[test]
    fn parameter_flags_select_input_or_card_value() {
        let card = format!(
            "BROADENING\n{:10}{:10}{:10}{:10}{:10}{:10} 0 3-2 0 1-1",
            6.0, 173.20354, ".017766765", 0.0, 0.022, 0.022
        );
        assert_eq!(
            broadening(&card).unwrap().unwrap(),
            [
                Some(6.0),
                Some(173.20354),
                None,
                Some(0.0),
                Some(0.022),
                Some(0.022)
            ]
        );
    }
}
