use super::*;

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ErrorSummary {
    pub counts: BTreeMap<String, BTreeMap<String, usize>>,
    pub lines: Vec<String>,
    pub low_count_warning: Option<String>,
}

fn label(name: &str) -> String {
    match name {
        "background coefficient 1" => "background floor".into(),
        _ => name
            .strip_prefix("density of ")
            .map_or_else(|| name.into(), |s| format!("{s} density")),
    }
}

fn pixels(n: usize) -> String {
    if n == 1 {
        "1 pixel".into()
    } else {
        format!("{n} pixels")
    }
}

fn limit(name: &str, value: Option<f64>) -> String {
    match (name, value) {
        ("temperature", Some(t)) => format!("the {t} K temperature limit"),
        ("background coefficient 1", Some(0.)) => "the zero background floor".into(),
        _ => format!("the limit on {}", label(name)),
    }
}

fn withheld(name: &str, sensitive: &[String], uncertain: &[String]) -> String {
    let mut reasons = Vec::new();
    if !sensitive.is_empty() {
        reasons.push(format!(
            "it depended too strongly on {}",
            sensitive.join(" and ")
        ));
    }
    if !uncertain.is_empty() {
        reasons.push(format!(
            "the effect of releasing {} could not be determined",
            uncertain.join(" and ")
        ));
    }
    format!(
        "the {} error was withheld because {}.",
        label(name),
        reasons.join(" and ")
    )
}

fn shape(why: &str) -> &'static str {
    match why {
        "large rise" => "the range appears narrower than the error suggests",
        "small rise" => "the range appears wider than the error suggests",
        "one-sided at the limit" => "a limit prevents checking this side",
        "better fit at probe" => "the check found a better fit",
        _ => "the shape check was unavailable",
    }
}

pub fn pixel_error_notes(fit: &FitReport) -> Vec<String> {
    let Some(checks) = &fit.pixel_checks else {
        return vec!["Pixel error checks not evaluated.".into()];
    };
    let mut notes = vec![];
    for (i, p) in fit.estimates.iter().enumerate() {
        if let Some(sentence) = cause(&p.name, i, &checks.bound_effects, |term| {
            fit.estimates
                .iter()
                .find(|q| q.name == term)
                .map(|q| q.value)
        }) {
            notes.push(format!("For this pixel, {sentence}"));
        }
    }
    if let Some(probes) = &checks.shape {
        for c in probes {
            if let Some(p) = fit.estimates.get(c.target) {
                for (side, probe) in [("lower", &c.lower), ("upper", &c.upper)] {
                    if let Some(why) = probe.warning() {
                        notes.push(format!(
                            "On the {side} side of {}, {}. {SHAPE_NOTE}",
                            label(&p.name),
                            shape(why)
                        ));
                    }
                }
            }
        }
    } else {
        notes.push("Likelihood shape not evaluated.".into());
    }
    if let RetryStatus::Attempted(r) = &checks.temperature {
        let result = match &r.second {
            Err(e) => format!("failed ({e})"),
            Ok(_) if r.replaced => "replaced the first fit".into(),
            Ok(t) if t.level != r.first.level => "different grid, first fit retained".into(),
            Ok(_) if r.variance.is_none() => "variance unavailable, first fit retained".into(),
            Ok(_) => "first fit retained".into(),
        };
        notes.push(format!(
            "Extra temperature start at {} K, {result}.",
            r.effective_k
        ));
    }
    notes
}

fn cause(
    name: &str,
    i: usize,
    effects: &[BoundEffect],
    value: impl Fn(&str) -> Option<f64>,
) -> Option<String> {
    let (mut sensitive, mut uncertain) = (vec![], vec![]);
    for e in effects.iter().filter(|e| e.target == i) {
        let phrase = limit(&e.term, value(&e.term));
        match e.reason {
            ReleaseFailure::Sensitive => sensitive.push(phrase),
            ReleaseFailure::Indeterminate => uncertain.push(phrase),
        }
    }
    (!sensitive.is_empty() || !uncertain.is_empty()).then(|| withheld(name, &sensitive, &uncertain))
}

pub fn map_error_summary(map: &MapReport) -> ErrorSummary {
    let mut out = ErrorSummary {
        low_count_warning: weights::map_warning(map),
        ..Default::default()
    };
    out.lines.extend(out.low_count_warning.iter().cloned());
    let mut reasons = BTreeMap::<String, BTreeMap<String, usize>>::new();
    let mut retry = BTreeMap::<String, usize>::new();
    for (p, &s) in map.status.indexed_iter() {
        if s != FITTED {
            continue;
        }
        let checks = map.checks(p.0, p.1);
        if checks.is_some_and(|c| matches!(c.temperature, RetryStatus::Attempted(_))) {
            *retry.entry("attempted".into()).or_default() += 1;
        }
        let status = match checks.map(|c| &c.temperature) {
            None => "not evaluated",
            Some(RetryStatus::Held) => "held",
            Some(RetryStatus::Attempted(r)) if r.replaced => "replaced",
            Some(RetryStatus::Attempted(r)) if r.second.is_err() => "failed",
            Some(RetryStatus::Attempted(_)) => "retained",
        };
        *retry.entry(status.into()).or_default() += 1;
        for (i, name) in map.names.iter().enumerate() {
            let m = &map.estimates[name];
            if m.bound[p] == 3 && name != "temperature" && !name.starts_with("density of ") {
                continue;
            }
            let row = out.counts.entry(name.clone()).or_default();
            let effects = checks.map_or(&[][..], |c| c.bound_effects.as_slice());
            for effect in effects.iter().filter(|e| e.target == i) {
                *row.entry(format!("withheld for {}", effect.term))
                    .or_default() += 1;
            }
            let reason = match m.bound[p] {
                1 | 2 => Some(format!(
                    "{} was reached, so no error is available for {}.",
                    limit(name, Some(m.value[p])),
                    label(name)
                )),
                _ => cause(name, i, effects, |term| {
                    map.estimates.get(term).map(|v| v.value[p])
                }),
            };
            if let Some(sentence) = reason {
                *reasons
                    .entry(name.clone())
                    .or_default()
                    .entry(sentence)
                    .or_default() += 1;
            }
            let available = m.standard_error[p].is_finite() && m.standard_error[p] > 0.;
            if let Some(c) = checks
                .and_then(|c| c.shape.as_ref())
                .and_then(|s| s.iter().find(|c| c.target == i))
            {
                for (side, probe) in [("lower", &c.lower), ("upper", &c.upper)] {
                    if let Some(why) = probe.warning() {
                        *row.entry(format!("{side} side ({why})")).or_default() += 1;
                    }
                }
            } else if checks.is_none_or(|c| c.shape.is_none())
                && (name == "temperature" || name.starts_with("density of "))
                && m.bound[p] != 3
            {
                *row.entry("shape not evaluated".into()).or_default() += 1;
            }
            let class = match m.bound[p] {
                3 => "fixed",
                1 | 2 => "at limit",
                _ if checks.is_none() => "not evaluated",
                _ if effects
                    .iter()
                    .any(|e| e.target == i && e.reason == ReleaseFailure::Indeterminate) =>
                {
                    "release indeterminate"
                }
                _ if effects.iter().any(|e| e.target == i) => "sensitive to a limit",
                _ if !available => "unavailable",
                _ => "reported",
            };
            *row.entry(class.into()).or_default() += 1;
            if map.termination[p] != ROUNDOFF_CODE && m.value[p].is_finite() {
                *row.entry("in mean".into()).or_default() += 1;
                *row.entry("without usable error".into()).or_default() += usize::from(!available);
            }
        }
    }
    if !retry.is_empty() {
        out.counts.insert("temperature starts".into(), retry);
    }
    let selected = map
        .status
        .iter()
        .filter(|&&s| s != pixel_status::MASKED)
        .count();
    let fitted = map.status.iter().filter(|&&s| s == FITTED).count();
    out.lines.push(format!(
        "Fits returned values for {fitted} of {}.",
        pixels(selected)
    ));
    let mut shapes = vec![];
    for (name, row) in &out.counts {
        if name == "temperature starts" {
            for (class, &n) in row {
                let text = match class.as_str() {
                    "replaced" => "the second temperature start gave a better fit",
                    "retained" => "the first fit was kept after a second temperature start",
                    "failed" => "the second temperature start failed and the first fit was kept",
                    "held" => "temperature was fixed",
                    "not evaluated" => "the second temperature start was not evaluated",
                    _ => continue,
                };
                out.lines.push(format!("In {}, {text}.", pixels(n)));
            }
            continue;
        }
        let term = label(name);
        if let Some(&n) = row.get("in mean") {
            let missing = row["without usable error"];
            out.lines.push(format!("The mean for {term} includes {}, {} with a usable error and {missing} without one.", pixels(n), n-missing));
        }
        if let Some(group) = reasons.get(name) {
            for (text, &n) in group {
                out.lines.push(format!("In {}, {text}", pixels(n)));
            }
        }
        for (class, &n) in row {
            let text = match class.as_str() {
                "not evaluated" => "limit sensitivity was not evaluated",
                "shape not evaluated" => "likelihood shape was not evaluated",
                "fixed" if name != "temperature" => "the value was fixed",
                "unavailable" => "no error was available",
                _ => {
                    if let Some((side, why)) = class.split_once(" side (") {
                        shapes.push(format!(
                            "On the {side} side of {term}, {1} in {0}.",
                            pixels(n),
                            shape(why.trim_end_matches(')'))
                        ));
                    }
                    continue;
                }
            };
            out.lines
                .push(format!("For {term}, {text} in {}.", pixels(n)));
        }
    }
    if !shapes.is_empty() {
        out.lines.push(SHAPE_NOTE.into());
        out.lines.extend(shapes);
    }
    out
}

const SHAPE_NOTE: &str = "approximate: the likelihood is not symmetric over this range. This describes shape and does not mean the error is wrong.";
