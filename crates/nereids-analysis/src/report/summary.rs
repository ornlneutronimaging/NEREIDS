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

pub fn pixel_error_notes(fit: &FitReport) -> Vec<String> {
    scale_notes(
        if fit.pixel_checks.is_none() && missing_residual_scale(fit) {
            Vec::new()
        } else {
            error_notes(fit.pixel_checks.as_ref(), &fit.estimates)
        },
        missing_residual_scale(fit),
    )
}

pub fn missing_residual_scale(fit: &FitReport) -> bool {
    fit.errors_scaled_by_residual_variance
        && fit
            .statistic
            .reduced(fit.degrees_of_freedom)
            .is_none_or(|x| !x.is_finite() || x <= 0.)
}

const NO_SCALE: &str = "No usable residual scale. Standard errors and covariance are unavailable.";

fn scale_notes(mut notes: Vec<String>, missing: bool) -> Vec<String> {
    if missing {
        notes.push(NO_SCALE.into());
    }
    notes
}

fn missing_scale(map: &MapReport, p: (usize, usize)) -> bool {
    map.unweighted
        && (map.degrees_of_freedom[p] == 0
            || !(map.statistic[p].is_finite() && map.statistic[p] > 0.))
}

const CONDITIONAL: &str = "The remaining errors assume that terms at a limit stay there.";

pub fn saved_pixel_notes(map: &MapReport, (row, col): (usize, usize)) -> Vec<String> {
    match map.pixel(row, col) {
        Some(Ok(estimates)) => {
            let mut notes = scale_notes(
                error_notes(map.checks(row, col), &estimates),
                missing_scale(map, (row, col)),
            );
            if let Some(note) = weights::replay(map, (row, col)) {
                notes.push(note);
            }
            if estimates
                .iter()
                .any(|e| matches!(e.bound, Bound::Lower | Bound::Upper))
                && estimates
                    .iter()
                    .any(|e| e.standard_error.is_some_and(|s| s > 0.))
            {
                notes.push(CONDITIONAL.into());
            }
            notes
        }
        _ => Vec::new(),
    }
}

fn error_notes(checks: Option<&PixelChecks>, estimates: &[Estimate]) -> Vec<String> {
    let Some(checks) = checks else {
        return vec!["Pixel error checks not evaluated.".into()];
    };
    let mut notes = vec![];
    for (i, p) in estimates.iter().enumerate() {
        if let Some(sentence) = cause(&p.name, i, &checks.bound_effects, |term| {
            estimates.iter().find(|q| q.name == term).map(|q| q.value)
        }) {
            notes.push(format!("For this pixel, {sentence}"));
        }
    }
    if estimates
        .iter()
        .any(|p| matches!(p.bound, Bound::Lower | Bound::Upper))
    {
        notes.push(
            "Limits were checked one at a time. Their combined effect was not tested.".into(),
        );
    }
    if let Some(shape) = &checks.shape {
        for c in shape {
            if let Some(p) = estimates.get(c.target) {
                notes.extend(shape_notes(&label(&p.name), c));
            }
        }
    } else {
        notes.push("Likelihood shape not evaluated.".into());
    }
    if matches!(checks.temperature, RetryStatus::Unavailable) {
        notes.push("Second temperature start not evaluated.".into());
    }
    if matches!(checks.temperature, RetryStatus::TooNarrow) {
        notes.push("Temperature range too narrow for a second start.".into());
    }
    if let RetryStatus::Attempted(r) = &checks.temperature {
        let result = match &r.second {
            Err(e) => format!("failed ({e})"),
            Ok(_) if r.first.is_err() => "used after the first start failed".into(),
            Ok(_) if r.replaced => "the second fit was selected".into(),
            Ok(_) if r.compared_losses.is_none() => {
                "could not compare the starts on the finer grid, first fit retained".into()
            }
            Ok(_) if r.variance.is_none() => {
                "no comparison was possible without a residual variance, first fit retained".into()
            }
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
    let mut missing = 0;
    let mut reasons = BTreeMap::<String, BTreeMap<String, usize>>::new();
    let mut shapes = BTreeMap::<String, usize>::new();
    let mut conditional = false;
    let mut tested_limits = false;
    let mut retry = BTreeMap::<String, usize>::new();
    for (p, &s) in map.status.indexed_iter() {
        if s != FITTED {
            continue;
        }
        missing += usize::from(missing_scale(map, p));
        let checks = map.checks(p.0, p.1);
        if checks.is_some_and(|c| matches!(c.temperature, RetryStatus::Attempted(_))) {
            *retry.entry("attempted".into()).or_default() += 1;
        }
        let status = match checks.map(|c| &c.temperature) {
            None | Some(RetryStatus::Unavailable) => "not evaluated",
            Some(RetryStatus::Held) => "held",
            Some(RetryStatus::TooNarrow) => "skipped",
            Some(RetryStatus::Attempted(r)) if r.first.is_err() => "recovered",
            Some(RetryStatus::Attempted(r)) if r.replaced => "replaced",
            Some(RetryStatus::Attempted(r)) if r.second.is_err() => "failed",
            Some(RetryStatus::Attempted(r))
                if r.variance.is_none() || r.compared_losses.is_none() =>
            {
                "not comparable"
            }
            Some(RetryStatus::Attempted(_)) => "retained",
        };
        *retry.entry(status.into()).or_default() += 1;
        let mut limited = false;
        let mut usable = false;
        for (i, name) in map.names.iter().enumerate() {
            let m = &map.estimates[name];
            if m.bound[p] == 3 && name != "temperature" && !name.starts_with("density of ") {
                continue;
            }
            limited |= matches!(m.bound[p], 1 | 2);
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
            usable |= m.bound[p] == 0 && available;
            if let Some(c) = checks
                .and_then(|c| c.shape.as_ref())
                .and_then(|s| s.iter().find(|c| c.target == i))
            {
                for sentence in shape_notes(&label(name), c) {
                    *shapes.entry(sentence).or_default() += 1;
                }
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
                _ if checks.is_none() && !available => "unavailable",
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
            if m.bound[p] != 3
                && (name.starts_with("density of ") || name == "temperature")
                && converged(map, p)
                && m.value[p].is_finite()
            {
                *row.entry("in mean".into()).or_default() += 1;
                *row.entry("without usable error".into()).or_default() += usize::from(!available);
            }
        }
        conditional |= limited && usable;
        tested_limits |= limited && checks.is_some();
    }
    if conditional {
        out.lines.push(CONDITIONAL.into());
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
    for (name, row) in &out.counts {
        if name == "temperature starts" {
            for (class, &n) in row {
                let text = match class.as_str() {
                    "recovered" => "the second temperature start succeeded after the first failed",
                    "not comparable" => {
                        "the two temperature starts could not be compared, so the first fit was kept"
                    }
                    "replaced" => "the second fit was selected",
                    "retained" => "the first fit was kept after a second temperature start",
                    "failed" => "the second temperature start failed and the first fit was kept",
                    "held" => "temperature was fixed",
                    "skipped" => "the temperature range was too narrow for a second start",
                    "not evaluated" => "the second temperature start was not evaluated",
                    _ => continue,
                };
                let unit = if n == 1 { "pixel" } else { "pixels" };
                out.lines.push(format!("In {n} fitted {unit}, {text}."));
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
                _ => continue,
            };
            out.lines
                .push(format!("For {term}, {text} in {}.", pixels(n)));
        }
    }
    if missing > 0 {
        out.lines
            .push(format!("Fitted pixels without a residual scale ({missing}). Standard errors and covariance are unavailable for these pixels."));
    }
    for (sentence, n) in shapes {
        out.lines.push(format!(
            "{} in {}.",
            sentence.trim_end_matches('.'),
            pixels(n)
        ));
    }
    if tested_limits {
        out.lines.push(
            "Limits were checked one at a time. Their combined effect was not tested.".into(),
        );
    }
    out
}

fn shape_notes(name: &str, c: &ShapeCheck) -> Vec<String> {
    let mut messages = vec![];
    let lower = c.lower.warning();
    let upper = c.upper.warning();
    let sides = if lower == upper {
        [("both sides", lower), ("", None)]
    } else {
        [("the lower side", lower), ("the upper side", upper)]
    };
    for (side, reason) in sides {
        let Some(why) = reason else {
            continue;
        };
        let text = match why {
            "large rise" => {
                "the rise is larger than expected, so the range appears narrower than the error suggests"
            }
            "small rise" => {
                "the rise is smaller than expected, so the range appears wider than the error suggests"
            }
            "one-sided at the limit" => "a limit prevents the check",
            "better fit at probe" => {
                "a better fit was found nearby, so the fit did not end at the best solution"
            }
            _ => "the shape check was unavailable",
        };
        messages.push(format!("On {side} of {name}, {text}."));
    }
    messages
}
