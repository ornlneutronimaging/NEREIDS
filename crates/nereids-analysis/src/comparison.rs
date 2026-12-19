use crate::{
    AnalysisError, Evaluation, EvaluationSource, MemberEvaluation, Provenance, ScatteringLimit,
};
use nereids_core::units::EnergyScale;
use nereids_endf::{parser::parse_endf_with_warnings, resonance::ResonanceData};
use nereids_io::endf::{EndfLibrary, default_cache_file_path};
use nereids_physics::{
    doppler::broaden,
    xs::{CrossSectionPlan, CrossSections},
};
use serde::Serialize;

#[derive(Serialize)]
pub struct LibraryComparison {
    temperature_k: f64,
    pub scattering_limit: Option<ScatteringLimit>,
    members: Vec<Member>,
}

#[derive(Serialize)]
struct Member {
    fitted: MemberEvaluation,
    matching_libraries: Vec<String>,
    cached: Vec<Evaluation>,
    missing: Vec<String>,
    errors: Vec<String>,
    warnings: Vec<String>,
    comparisons: Vec<Pair>,
}

#[derive(Serialize)]
struct Pair {
    first: String,
    second: String,
    cold_peaks: Option<Spread>,
    cold_wings: Option<Spread>,
    doppler_at_centres: Spread,
}

#[derive(Serialize)]
struct Spread {
    points: usize,
    total: Difference,
    capture: Difference,
}

#[derive(Serialize)]
struct Difference {
    energy_ev: f64,
    first_b: f64,
    second_b: f64,
    second_minus_first_b: f64,
    absolute_difference_b: f64,
}

fn spread(grid: &[f64], a: &[CrossSections], b: &[CrossSections]) -> Spread {
    let largest = |channel: fn(&CrossSections) -> f64| {
        grid.iter()
            .zip(a)
            .zip(b)
            .map(|((&energy_ev, x), y)| {
                let (first_b, second_b) = (channel(x), channel(y));
                let second_minus_first_b = second_b - first_b;
                Difference {
                    energy_ev,
                    first_b,
                    second_b,
                    second_minus_first_b,
                    absolute_difference_b: second_minus_first_b.abs(),
                }
            })
            .max_by(|x, y| x.absolute_difference_b.total_cmp(&y.absolute_difference_b))
            .unwrap()
    };
    Spread {
        points: grid.len(),
        total: largest(|s| s.total),
        capture: largest(|s| s.capture),
    }
}

fn ordered(mut grid: Vec<f64>) -> Vec<f64> {
    grid.sort_unstable_by(f64::total_cmp);
    grid.dedup();
    grid
}

struct Sample {
    name: String,
    peaks: Vec<CrossSections>,
    wings: Vec<CrossSections>,
    centres: Vec<CrossSections>,
}

impl Member {
    fn load(&mut self, library: EndfLibrary) -> Result<Option<ResonanceData>, String> {
        let isotope = self.fitted.isotope;
        let path = default_cache_file_path(&isotope, library);
        let name = library.name();
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.missing.push(name.into());
                return Ok(None);
            }
            Err(e) => return Err(e.to_string()),
        };
        let mut rd = parse_endf_with_warnings(&text, |w| self.warnings.push(format!("{name} {w}")))
            .map_err(|e| e.to_string())?;
        if rd.isotope != isotope {
            return Err(format!("Expected {isotope}, found {}", rd.isotope));
        }
        let e = &mut rd.evaluation;
        if e.liso.is_some_and(|state| state != 0)
            || self.fitted.evaluation.liso.is_some_and(|state| state != 0)
        {
            return Err("Ground-state cache cannot compare isomers".into());
        }
        e.source = EvaluationSource::Library;
        e.library = Some(name.into());
        if e.sha256.is_some() && e.sha256 == self.fitted.evaluation.sha256 {
            self.matching_libraries.push(name.into());
        }
        self.cached.push(e.clone());
        Ok(Some(rd))
    }

    fn compare(
        fitted: MemberEvaluation,
        centres: &[f64],
        ranges: &[(f64, f64)],
        temperature: f64,
    ) -> Self {
        let mut out = Self {
            fitted,
            matching_libraries: vec![],
            cached: vec![],
            missing: vec![],
            errors: vec![],
            warnings: vec![],
            comparisons: vec![],
        };
        let mut data = vec![];
        for lib in EndfLibrary::ALL {
            match out.load(lib) {
                Ok(Some(rd)) => data.push((lib.name(), rd)),
                Ok(None) => (),
                Err(message) => out.errors.push(format!("{} {message}", lib.name())),
            }
        }
        if out.fitted.evaluation.sha256.is_none() {
            out.warnings.push(
                "The fitted evaluation has no recorded digest. Cache identity is unknown.".into(),
            );
        } else if out.matching_libraries.is_empty() {
            let library = out
                .fitted
                .evaluation
                .library
                .as_deref()
                .unwrap_or("unspecified library");
            out.warnings.push(format!("The fitted evaluation ({library}) is absent from the readable cache. No file matches its digest."));
        }
        if data.len() < 2 {
            return out;
        }
        let mut plans = vec![];
        let mut peaks = vec![];
        let mut wings = vec![];
        let inside = |e: f64| ranges.iter().any(|&(lo, hi)| (lo..=hi).contains(&e));
        for (name, rd) in &data {
            match CrossSectionPlan::new(rd).and_then(|p| Ok((p.resolved_poles()?, p))) {
                Ok((lines, plan)) => {
                    for (e, w) in lines {
                        if w > 0. && inside(e) {
                            peaks.push(e);
                            wings.extend(
                                [-1., -0.5, 0.5, 1.]
                                    .map(|s| e + s * w)
                                    .into_iter()
                                    .filter(|x| inside(*x)),
                            );
                        }
                    }
                    plans.push((*name, plan));
                }
                Err(e) => out.errors.push(format!("{name} {e}")),
            }
        }
        let peaks = ordered(peaks);
        let wings = ordered(wings);
        let mut samples: Vec<Sample> = vec![];
        for (name, plan) in plans {
            let sample = || -> Result<_, nereids_physics::xs::CrossSectionError> {
                Ok(Sample {
                    name: name.into(),
                    peaks: plan.evaluate(&peaks)?,
                    wings: plan.evaluate(&wings)?,
                    centres: if temperature == 0. {
                        plan.evaluate(centres)?
                    } else {
                        broaden(&plan, centres, temperature)?.sigma
                    },
                })
            };
            match sample() {
                Err(e) => out.errors.push(format!("{name} {e}")),
                Ok(b) => {
                    for a in &samples {
                        out.comparisons.push(Pair {
                            first: a.name.clone(),
                            second: b.name.clone(),
                            cold_peaks: (!peaks.is_empty())
                                .then(|| spread(&peaks, &a.peaks, &b.peaks)),
                            cold_wings: (!wings.is_empty())
                                .then(|| spread(&wings, &a.wings, &b.wings)),
                            doppler_at_centres: spread(centres, &a.centres, &b.centres),
                        });
                    }
                    samples.push(b);
                }
            }
        }
        out
    }
}

/// Compares cached cross sections at fitted energies and on cold resonance lines.
pub fn compare_libraries(
    p: &Provenance,
    retained: &[bool],
    temperature_k: f64,
    time_zero_us: Option<f64>,
    flight_path_m: Option<f64>,
) -> Result<LibraryComparison, AnalysisError> {
    let nominal = crate::energy_scale(p.geometry, false)?;
    let cal = p.calibration.as_ref();
    let scale = EnergyScale {
        t0_us: time_zero_us
            .or_else(|| cal.map(|c| c.time_zero_us))
            .unwrap_or(nominal.t0_us),
        flight_path_m: flight_path_m
            .or_else(|| cal.map(|c| c.flight_path_m))
            .unwrap_or(nominal.flight_path_m),
    };
    let grid = if p.axis.unit == crate::SpectrumUnit::TofMicroseconds
        && p.axis.kind == crate::SpectrumValueKind::BinCenters
    {
        p.axis
            .values
            .iter()
            .map(|&t| ScatteringLimit::energy_at(scale, t))
            .collect()
    } else if scale == nominal && p.axis.kind == crate::SpectrumValueKind::BinCenters {
        p.axis.energies(scale)?
    } else {
        p.axis
            .detector_times(nominal)?
            .into_iter()
            .map(|t| ScatteringLimit::energy_at(scale, t))
            .collect()
    };
    if grid.len() != retained.len()
        || !temperature_k.is_finite()
        || temperature_k < 0.
        || p.evaluations.is_empty()
    {
        return Err(AnalysisError::Input(
            "Supply a fit with a temperature, evaluation records and a residual per bin.".into(),
        ));
    }
    let mut energies = vec![];
    let mut ranges = vec![];
    for (i, (&e, &keep)) in grid.iter().zip(retained).enumerate() {
        if !keep {
            continue;
        }
        if !e.is_finite() || e <= 0. {
            return Err(AnalysisError::Input(
                "Invalid energy in retained bins.".into(),
            ));
        }
        if i == 0 || !retained[i - 1] {
            ranges.push((e, e));
        }
        let last = ranges.last_mut().unwrap();
        *last = (last.0.min(e), last.1.max(e));
        energies.push(e);
    }
    let grid = ordered(energies);
    let low = grid
        .first()
        .ok_or_else(|| AnalysisError::Input("No retained bins.".into()))?;
    let mut seen = std::collections::BTreeSet::new();
    let members = p
        .evaluations
        .iter()
        .filter(|m| seen.insert((m.isotope.z(), m.isotope.a())))
        .map(|m| Member::compare(m.clone(), &grid, &ranges, temperature_k))
        .collect();
    Ok(LibraryComparison {
        temperature_k,
        scattering_limit: ScatteringLimit::at(*low),
        members,
    })
}
