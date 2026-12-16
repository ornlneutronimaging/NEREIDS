use super::*;

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ErrorSummary {
    pub counts: BTreeMap<String, BTreeMap<String, usize>>,
    pub lines: Vec<String>,
}

fn reason(reason: &ReleaseFailure) -> &'static str {
    match reason {
        ReleaseFailure::Sensitive => "sensitive to a limit",
        ReleaseFailure::Indeterminate => "release indeterminate",
    }
}

pub fn pixel_error_notes(fit: &FitReport) -> Vec<String> {
    let Some(checks) = &fit.pixel_checks else {
        return vec!["Pixel error checks not evaluated.".into()];
    };
    let mut notes = vec![];
    for e in &checks.bound_effects {
        if let Some(p) = fit.estimates.get(e.target) {
            notes.push(format!(
                "{} error withheld ({} for {}).",
                p.name,
                reason(&e.reason),
                e.term
            ));
        }
    }
    if let Some(shape) = &checks.shape {
        for c in shape {
            if let Some(p) = fit.estimates.get(c.target) {
                for (side, probe) in [("lower", &c.lower), ("upper", &c.upper)] {
                    if let Some(why) = probe.warning() {
                        notes.push(format!("{} ({side} side, {why}) · {SHAPE_NOTE}", p.name));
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

pub fn map_error_summary(map: &MapReport) -> ErrorSummary {
    let mut out = ErrorSummary::default();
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
    if out
        .counts
        .values()
        .any(|row| row.keys().any(|k| k.contains(" side (")))
    {
        out.lines.push(SHAPE_NOTE.into());
    }
    for (name, row) in &out.counts {
        let mut classes: Vec<_> = row
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "in mean" | "without usable error"))
            .map(|(k, n)| format!("{n} {k}"))
            .collect();
        if let Some(n) = row.get("in mean") {
            classes.push(format!(
                "pixels in the mean without a usable error {} of {n}",
                row["without usable error"]
            ));
        }
        out.lines.push(format!("{name} · {}", classes.join(", ")));
    }
    out
}

const SHAPE_NOTE: &str = "approximate: the likelihood is not symmetric over this range. This describes shape and does not mean the error is wrong.";
