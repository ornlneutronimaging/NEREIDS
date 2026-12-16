use crate::{run::Inputs, *};
use nereids_endf::parser::parse_endf_with_warnings;
use nereids_io::endf::{EndfLibrary, default_cache_dir};
use nereids_physics::xs::CrossSectionPlan;
use serde::Serialize;
use std::fs;

pub(super) fn scale(input: &Inputs<'_>, fit: &FitReport) -> nereids_core::units::EnergyScale {
    let mut scale = input.calibration.map_or(input.scale, |c| c.energy_scale);
    for e in &fit.estimates {
        match e.name.as_str() {
            "time origin" => scale.t0_us = e.value,
            "flight path" => scale.flight_path_m = e.value,
            _ => (),
        }
    }
    scale
}

pub(super) fn screen(input: &Inputs<'_>, fit: &FitReport) -> ResidualScreen {
    let mut result = ResidualScreen {
        status: "No four consecutive retained bins. False-alarm level unassessed.".into(),
        ..Default::default()
    };
    let scale = scale(input, fit);
    let energy = |i: usize| ScatteringLimit::energy_at(scale, input.times[i]);
    let residuals = fit
        .standardized_residuals
        .as_ref()
        .unwrap_or(&fit.residuals);
    let known = fit.standardized_residuals.is_some() && !fit.errors_scaled_by_residual_variance;
    result.units = match (fit.counts.is_some(), fit.standardized_residuals.is_some()) {
        (true, _) => "signed deviance",
        (_, true) if known => "reported standard deviations",
        (_, true) => "estimated standard deviations",
        _ => "transmission",
    }
    .into();
    let n = input.times.len();
    let step = |i: usize| (energy(i) - energy(i - 1)).abs();
    let mut segment = vec![0; n];
    if input.edges.is_none() {
        for i in 2..n.saturating_sub(1) {
            segment[i] = segment[i - 1] + usize::from(step(i) > 3. * step(i - 1).max(step(i + 1)));
        }
        if n >= 2 {
            segment[n - 1] = segment[n - 2];
        }
    }
    let mut best = 0.;
    for bins in [4, 8, 16, 32, 64] {
        for (start, window) in residuals.values.windows(bins).enumerate() {
            if segment.get(start) != segment.get(start + bins - 1) {
                continue;
            }
            let Some(sum) = window.iter().copied().sum::<Option<f64>>() else {
                continue;
            };
            result.trials += 1;
            let score = -sum / (bins as f64).sqrt();
            if score <= best {
                continue;
            }
            let end = start + bins - 1;
            let mut a = energy(start);
            let mut b = energy(end);
            if let Some(edges) = &input.edges {
                a = ScatteringLimit::energy_at(scale, edges[start]);
                b = ScatteringLimit::energy_at(scale, edges[end + 1]);
            }
            if ![a, b, score].iter().all(|x| x.is_finite() && *x > 0.) {
                continue;
            }
            best = score;
            result.deficit = Some(Deficit {
                first_bin: start,
                bins,
                interval_ev: [a.min(b), a.max(b)],
                score,
                mean: sum / bins as f64,
                response_ev: None,
            });
        }
    }
    if result.trials > 0 {
        result.status = "Descriptive only. False-alarm level unassessed. A residual cannot identify or exclude an absorber.".into();
    }
    if let Some(d) = &mut result.deficit {
        let [low, high] = d.interval_ev;
        if !fit
            .estimates
            .iter()
            .any(|p| p.name.starts_with("resolution parameter") && p.bound != Bound::Fixed)
            && let Ok(c) = input.counts_calibration()
            && c.energy_scale.flight_path_m == scale.flight_path_m
            && let Ok((lo, hi)) = c.resolution.energy_bounds(low, high)
            && lo.is_finite()
            && hi.is_finite()
        {
            d.response_ev = Some([lo.min(low), hi.max(high)]);
        }
        if known && !fit.errors_conditional() && fit.undetermined.is_empty() {
            // An orthogonal residual projection of a unit window has L1 norm at most sqrt(n).
            let n = residuals.values.iter().flatten().count() as f64;
            result.linear_gaussian_union_bound =
                Some((result.trials as f64 * (-best * best / (2. * n)).exp()).min(1.));
        }
    }
    result
}

#[derive(Serialize)]
pub struct Coincidences {
    pub result_notes: Vec<String>,
    scope: &'static str,
    evaluations: usize,
    diagnostics: Vec<String>,
    lines: Vec<Line>,
    control_upper_rank: Option<f64>,
}

#[derive(Serialize)]
struct Line {
    library: String,
    isotope: String,
    energy_ev: f64,
    width_ev: f64,
    separation_ev: f64,
    in_fit: bool,
}

/// Lists cached lines overlapping the largest residual deficit.
///
/// Controls must be independent null maxima with the same fit, sampling, masks and scan.
pub fn coincidences(p: &Provenance, controls: &[f64]) -> Result<Coincidences, AnalysisError> {
    let d = p
        .residual_screen
        .deficit
        .as_ref()
        .ok_or_else(|| AnalysisError::Input("No retained deficit to compare.".into()))?;
    if controls.iter().any(|x| !x.is_finite() || *x < 0.) {
        return Err(AnalysisError::Input(
            "Control maxima must be finite and nonnegative.".into(),
        ));
    }
    let mut result = Coincidences {
        result_notes: vec![],
        scope: "Local cache only. Line coincidences are not identifications. Control rank requires exchangeable null spectra.",
        evaluations: 0,
        diagnostics: vec![],
        lines: vec![],
        control_upper_rank: (!controls.is_empty()).then(|| {
            (1 + controls.iter().filter(|&&x| x >= d.score).count()) as f64
                / (1 + controls.len()) as f64
        }),
    };
    if d.response_ev.is_none() {
        result
            .diagnostics
            .push("Response envelope unavailable. Comparing the measured interval only.".into());
    }
    let [lo, hi] = d.response_ev.unwrap_or(d.interval_ev);
    for library in EndfLibrary::ALL {
        let label = library.name();
        let entries = match fs::read_dir(default_cache_dir(library)) {
            Ok(e) => e,
            Err(e) => {
                result
                    .diagnostics
                    .push(format!("{label} cache unavailable ({})", e.kind()));
                continue;
            }
        };
        for entry in entries {
            let Ok(entry) = entry else {
                result.diagnostics.push(format!("Unreadable {label} entry"));
                continue;
            };
            let path = entry.path();
            if path.extension().is_none_or(|ext| ext != "endf")
                || !entry.file_type().is_ok_and(|t| t.is_file())
            {
                continue;
            }
            let mut read = || -> Result<_, String> {
                let text = fs::read_to_string(&path).map_err(|e| e.to_string())?;
                let data = parse_endf_with_warnings(&text, |w| {
                    result.diagnostics.push(format!("{label} {w}"))
                })
                .map_err(|e| e.to_string())?;
                let features = CrossSectionPlan::new(&data)
                    .and_then(|plan| plan.features())
                    .map_err(|e| e.to_string())?;
                Ok((data.isotope, features))
            };
            match read() {
                Ok((isotope, features)) => {
                    result.evaluations += 1;
                    for (e, w) in features {
                        if e > 0. && w >= 0. && e + w * 0.5 >= lo && e - w * 0.5 <= hi {
                            result.lines.push(Line {
                                library: label.into(),
                                isotope: format!(
                                    "{}-{}",
                                    isotope.element_symbol().unwrap_or("?"),
                                    isotope.a()
                                ),
                                energy_ev: e,
                                width_ev: w,
                                separation_ev: (d.interval_ev[0] - e)
                                    .max(e - d.interval_ev[1])
                                    .max(0.),
                                in_fit: p.evaluations.iter().any(|m| m.isotope == isotope),
                            });
                        }
                    }
                }
                Err(reason) => result
                    .diagnostics
                    .push(format!("{label} {:?}: {reason}", entry.file_name())),
            }
        }
    }
    result.lines.sort_by(|a, b| {
        a.energy_ev
            .total_cmp(&b.energy_ev)
            .then(a.isotope.cmp(&b.isotope))
    });
    result.diagnostics.sort();
    let notes = &mut result.result_notes;
    let count = result.evaluations;
    notes.push(format!(
        "Cached evaluations checked · {count}. Compare line centres inside the measured window."
    ));
    for line in &result.lines {
        // Energy conversion can move a window edge by one representable step.
        let position = if line.separation_ev <= f64::EPSILON * line.energy_ev {
            "inside"
        } else {
            "outside, with overlapping width or response"
        };
        let included = if line.in_fit { ", used in fit" } else { "" };
        let energy = crate::presentation::number(6, line.energy_ev);
        notes.push(format!(
            "{} · {energy} eV ({position}{included}, {}).",
            line.isotope, line.library
        ));
    }
    if result.lines.is_empty() {
        notes.push("No overlapping lines in the evaluations checked.".into());
    }
    if d.response_ev.is_none() {
        notes.push("Instrument response unavailable. Only the measured window was checked.".into());
    }
    let issues = result.diagnostics.len() - usize::from(d.response_ev.is_none());
    if issues > 0 {
        notes.push(format!("Cache or data warnings ({issues}). Check the local evaluations before drawing conclusions."));
    }
    Ok(result)
}
