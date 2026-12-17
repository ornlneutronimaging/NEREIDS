use crate::*;

pub fn estimate(digits_limit: usize, value: f64, error: Option<f64>, error_only: bool) -> String {
    let Some(error) = error.filter(|x| x.is_finite() && *x > 0. && value.is_finite()) else {
        let error = error
            .filter(|x| x.is_finite() && *x > 0.)
            .map_or_else(|| "—".into(), |x| number(digits_limit, x));
        if error_only {
            return error;
        }
        return format!("{} ± {error}", number(digits_limit, value));
    };
    let rounded = format!("{error:.1e}");
    let scientific = || {
        if error_only {
            rounded.clone()
        } else {
            format!("{value:e} ± {rounded}")
        }
    };
    let (mantissa, power) = rounded.split_once('e').unwrap();
    let error_digits = mantissa.replace('.', "");
    let place = power.parse::<i32>().unwrap() - 1;
    let digits = if place > 0 {
        let places = place as usize;
        let integer = format!("{:0width$.0}", value.abs().trunc(), width = places + 1);
        let (kept, tail) = integer.split_at(integer.len() - places);
        if kept.len() > 17 {
            return scientific();
        }
        let n = kept.parse::<u64>().unwrap();
        let up = match tail.as_bytes()[0] {
            b'5' => n % 2 != 0 || value.fract() != 0. || tail[1..].bytes().any(|d| d != b'0'),
            d => d > b'5',
        };
        (n + u64::from(up)).to_string()
    } else {
        format!("{:.*}", (-place) as usize, value.abs()).replace('.', "")
    };
    let digits = digits.trim_start_matches('0');
    if digits.len() > 17 {
        return scientific();
    }
    let magnitude = place + digits.len().max(2) as i32 - 1;
    let exponent = if place > 0 || !(-2..digits_limit as i32).contains(&magnitude) {
        magnitude
    } else {
        0
    };
    let decimals = (exponent - place) as usize;
    let decimal = |s: &str| {
        let mut text = format!("{s:0>width$}", width = decimals + 1);
        if decimals > 0 {
            text.insert(text.len() - decimals, '.');
        }
        text
    };
    let sign = if value < 0. && !digits.is_empty() {
        "-"
    } else {
        ""
    };
    let suffix = if exponent == 0 {
        String::new()
    } else {
        format!("e{exponent}")
    };
    let error = format!("{}{suffix}", decimal(&error_digits));
    if error_only {
        error
    } else {
        format!("{sign}{}{suffix} ± {error}", decimal(digits))
    }
}
pub fn number(digits_limit: usize, x: f64) -> String {
    if !x.is_finite() {
        return "—".into();
    }
    if x == 0. {
        return "0".into();
    }
    let decimals = digits_limit - 1;
    let scientific = format!("{x:.decimals$e}");
    let power = scientific
        .split_once('e')
        .unwrap()
        .1
        .parse::<i32>()
        .unwrap();
    if power < -2 || power >= digits_limit as i32 {
        return scientific;
    }
    let places = (decimals as i32 - power) as usize;
    let value = format!("{x:.places$}");
    if places == 0 {
        value
    } else {
        value.trim_end_matches('0').trim_end_matches('.').into()
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ResultNotes {
    pub cautions: Vec<String>,
    pub details: Vec<String>,
    #[serde(skip)]
    pub visible: usize,
}

impl ResultNotes {
    fn show(&mut self, line: String) {
        self.details.insert(self.visible, line);
        self.visible += 1;
    }
}

fn ranges(intervals: &[[f64; 2]]) -> String {
    intervals
        .iter()
        .map(|[a, b]| {
            let (lo, hi) = (number(6, *a), number(6, *b));
            if lo == hi && a != b {
                format!("{a}–{b}")
            } else {
                format!("{lo}–{hi}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub mod separation;

pub fn instrument_result(c: &nereids_physics::calibration::Calibration) -> ResultNotes {
    let roles = c
        .covariance_roles
        .iter()
        .map(|r| format!("{r:?}"))
        .collect::<Vec<_>>();
    let terms = c
        .covariance_roles
        .iter()
        .zip(&c.values)
        .zip(&c.active_bounds)
        .map(|((r, &v), b)| (r.to_string(), v, b.is_none()))
        .collect();
    let mut notes = calibration(c.reference_support.as_ref(), &roles);
    notes.cautions.extend(separation::cautions(terms, |i, j| {
        *c.covariance.get(i)?.get(j)?
    }));
    notes
}

pub fn calibration_result(c: &SavedCalibration) -> ResultNotes {
    let mut notes = calibration(c.reference_support.as_ref(), &c.roles);
    notes.cautions.extend(separation::calibration(c));
    notes
}

pub fn calibration(reference: Option<&ReferenceSupport>, roles: &[String]) -> ResultNotes {
    let mut notes = ResultNotes::default();
    match reference {
        Some(s) => notes.show(format!(
            "Reference measured over {} eV.",
            ranges(&s.window.intervals_ev)
        )),
        None => notes
            .cautions
            .push("Reference range unknown. Check the original calibration.".into()),
    }
    if let Some(s) = reference {
        for term in &s.terms {
            reference_probe(&mut notes, term, roles);
        }
    }
    notes
}

fn coverage(p: &Provenance) -> ResultNotes {
    let mut notes = ResultNotes::default();
    let reference = p
        .calibration
        .as_ref()
        .and_then(|c| c.reference_support.as_ref());
    match (&p.calibration_coverage, reference) {
        (
            CalibrationCoverage::Compared {
                sample,
                extrapolated,
            },
            Some(s),
        ) => {
            let mut line = format!(
                "Sample {} eV. Reference {} eV.",
                ranges(&sample.intervals_ev),
                ranges(&s.window.intervals_ev)
            );
            if *extrapolated {
                if ranges(&sample.intervals_ev) == ranges(&s.window.intervals_ev)
                    && ranges(&sample.response_ev) == ranges(&s.window.response_ev)
                {
                    line += " The difference is smaller than the displayed precision.";
                }
                if sample.response_ev != sample.intervals_ev
                    || s.window.response_ev != s.window.intervals_ev
                {
                    line += &format!(
                        " Including instrument response, sample {} eV and reference {} eV.",
                        ranges(&sample.response_ev),
                        ranges(&s.window.response_ev)
                    );
                }
                line += " The sample extends beyond calibration coverage. Check the reference near the sample energies.";
                notes.cautions.push(line);
            } else {
                notes.details.push(line);
            }
        }
        (CalibrationCoverage::Unused, _) => (),
        (_, None) if p.calibration.is_some() => notes
            .cautions
            .push("Reference range unknown. Check the original calibration.".into()),
        (_, Some(s)) => notes.cautions.push(format!(
            "Sample coverage unknown. Check against the reference at {} eV.",
            ranges(&s.window.intervals_ev)
        )),
        _ => (),
    }
    notes
}

pub fn map(map: &MapReport) -> ResultNotes {
    let mut notes = coverage(&map.provenance);
    acquisition(
        &mut notes,
        &map.provenance,
        map.reference_ev.iter().copied(),
    );
    let counts = map.provenance.settings.path == FitPath::Counts;
    let high = map
        .status
        .indexed_iter()
        .filter(|&(p, &status)| {
            if status != FITTED || map.termination[p] == ROUNDOFF_CODE {
                return false;
            }
            if counts {
                map.checks(p.0, p.1).and_then(|c| c.high_deviance) == Some(true)
            } else {
                !map.unweighted
                    && high_chi_square(
                        Statistic::ChiSquare(map.statistic[p]),
                        map.degrees_of_freedom[p],
                    )
            }
        })
        .count();
    if high != 0 {
        let metric = if counts { "deviance" } else { "χ²" };
        let noun = if high == 1 { "pixel" } else { "pixels" };
        notes.cautions.insert(0, format!("High {metric} in {high} {noun}. Check the residuals for a pattern near the resonance lines."));
    }
    spread(&mut notes, &map.provenance.thickness);
    if map.provenance.calibration.is_some() {
        notes.details.push("Calibration error not included in pixel errors. Replay a pixel with its data to check the effect.".into());
    }
    notes
}

fn quantity(name: &str) -> (usize, &'static str) {
    if name == "temperature" {
        (5, "K")
    } else {
        (4, "atoms/barn")
    }
}

fn high_chi_square(statistic: Statistic, n: usize) -> bool {
    statistic_reference(statistic, n).is_some_and(|r| r.distance > 3.)
}

pub(crate) fn high_deviance(fit: &FitReport) -> Option<bool> {
    let Statistic::Deviance(value) = fit.statistic else {
        return None;
    };
    let r = deviance_reference(fit).ok()?;
    (r.spread > 0.).then_some(value > r.mean + 3. * r.spread)
}

pub(crate) fn quality_caution(fit: &FitReport) -> Option<String> {
    if fit.termination == ROUNDOFF {
        return None;
    }
    let n = fit.degrees_of_freedom;
    let reduced = fit.statistic.reduced(n);
    match fit.statistic {
        Statistic::Deviance(_) => {
            if !fit
                .pixel_checks
                .as_ref()
                .and_then(|c| c.high_deviance)
                .or_else(|| high_deviance(fit))?
            {
                return None;
            }
            let ratio = reduced
                .map(|x| format!("Deviance per degree of freedom is {x:.2}."))
                .unwrap_or_else(|| "No degrees of freedom remain.".into());
            Some(format!(
                "High deviance. {ratio} Counts may depend on each other, or the model may not describe the spectrum. Check the residuals near the resonance lines. The errors do not account for model bias."
            ))
        }
        Statistic::ChiSquare(_)
            if !fit.errors_scaled_by_residual_variance && high_chi_square(fit.statistic, n) =>
        {
            Some(format!(
                "High χ² per degree of freedom ({}). The data errors may be too small, or the model may not describe the spectrum. Check the residuals near the resonance lines. The errors do not account for model bias.",
                number(4, reduced?)
            ))
        }
        _ => None,
    }
}

fn contribution(fit: &FitReport, name: &str, error: f64) -> String {
    let (digits, unit) = quantity(name);
    let e = fit.estimates.iter().find(|e| e.name == name);
    if let Some(se) = e
        .and_then(|e| e.standard_error)
        .filter(|se| se.is_finite() && *se > 0.)
    {
        let share = error.abs() / se;
        if share < 0.01 {
            return "below 1 % of the statistical error".into();
        }
        if share < 0.1 {
            return format!("about {:.0} % of the statistical error", 100. * share);
        }
    }
    format!(
        "{} {unit}",
        estimate(digits, e.map_or(error, |e| e.value), Some(error), true)
    )
}

pub fn fit(fit: &FitReport) -> ResultNotes {
    let p = &fit.provenance;
    let mut notes = coverage(p);
    notes.cautions.extend(separation::fit(fit));
    acquisition(&mut notes, p, [fit.reference_energy_ev]);
    let transfer = &p.calibration_transfer;
    if transfer.errors.is_empty() {
        let line = format!("Calibration error {}.", omission(&transfer.status));
        if p.calibration.is_some() {
            notes.cautions.push(line);
        } else {
            notes.details.push(line);
        }
    }
    for err in &transfer.errors {
        let error = contribution(fit, &err.name, err.standard_error);
        let method = if err.shifts.is_empty() {
            ""
        } else {
            " (root mean square)"
        };
        notes.show(format!(
            "Calibration error for {}{method} · {error}.",
            err.name
        ));
    }
    if !transfer.errors.is_empty() {
        notes.details.push(
            "For a counts reference, calibration errors assume independent reference counts."
                .into(),
        );
    }
    refits(&mut notes, fit);
    if p.calibration.is_some() {
        reference_errors(&mut notes, fit);
    }
    if !matches!(fit.selection, Selection::Pixel(..)) {
        spread(&mut notes, &p.thickness);
    }
    let quality = quality_caution(fit);
    spectrum_checks(&mut notes, p, quality.is_some());
    if let Some(line) = quality {
        notes.cautions.insert(0, line);
    }
    notes
}

fn source(term: &str) -> String {
    if term == "reference temperature per K" {
        "Per +1 K of reference temperature".into()
    } else if let Some(label) = term.strip_suffix(" per 1%") {
        format!("Per +1% of {label}")
    } else {
        "Reference".into()
    }
}

fn signed(x: f64, digits: usize) -> String {
    let prefix = if x > 0. { "+" } else { "" };
    format!("{prefix}{}", number(digits, x))
}

fn omitted(notes: &mut ResultNotes, status: &str) -> bool {
    if status != "not computed" {
        return false;
    }
    let line = "Request reference sensitivities to see shifts per 1% of reference density and 1 K of reference temperature.".to_string();
    if !notes.details.contains(&line) {
        notes.details.push(line);
    }
    true
}

fn reference_probe(notes: &mut ResultNotes, t: &ReferenceSensitivity, roles: &[String]) {
    if omitted(notes, &t.status) {
        return;
    }
    let heading = source(&t.source);
    if !t.status.is_empty() {
        notes
            .details
            .push(format!("{heading} · shift {}.", omission(&t.status)));
        return;
    }
    let error = match t.uncertainty {
        None => "Standard uncertainty not supplied.".into(),
        Some(v) => {
            let unit = if t.source.ends_with("per K") {
                "K"
            } else {
                "atoms/barn"
            };
            format!("Standard uncertainty {} {unit}.", number(4, v))
        }
    };
    notes.details.push(format!("{heading} · {error}"));
    for ((role, a), b) in roles.iter().zip(&t.minus).zip(&t.plus) {
        let Some((label, unit)) = calibration_quantity(role) else {
            continue;
        };
        notes.details.push(format!(
            "Estimated {label} shift {}{unit}.",
            signed((b - a) * 0.5, 7)
        ));
    }
}

fn reference_errors(notes: &mut ResultNotes, fit: &FitReport) {
    let transfer = &fit.provenance.calibration_transfer;
    let mut missing: Vec<(&str, Vec<String>)> = vec![];
    for t in &transfer.reference_terms {
        if omitted(notes, &t.status) || (t.status == transfer.status && transfer.errors.is_empty())
        {
            continue;
        }
        let heading = source(&t.source);
        let Some(shift) = t.shift else {
            let line = format!("{heading} · shift {}.", omission(&t.status));
            if !notes.details.contains(&line) {
                notes.details.push(line);
            }
            continue;
        };
        let (digits, unit) = quantity(&t.name);
        let error = match t.standard_error {
            None => {
                let reason = omission(&t.status);
                let label = format!("{heading} · {}", t.name);
                if let Some((_, labels)) = missing.iter_mut().find(|(why, _)| *why == reason) {
                    labels.push(label);
                } else {
                    missing.push((reason, vec![label]));
                }
                String::new()
            }
            Some(v) => format!(" Error from this source {}.", contribution(fit, &t.name, v)),
        };
        notes.details.push(format!(
            "{heading} · estimated shift in {} {} {unit}.{error}",
            t.name,
            signed(shift, digits)
        ));
    }
    for (reason, labels) in missing {
        if labels.len() == transfer.reference_terms.len() {
            notes.details.push(format!("Reference error {reason}."));
        } else {
            notes
                .details
                .push(format!("{} · error {reason}.", labels.join(", ")));
        }
    }
}

fn spread(notes: &mut ResultNotes, t: &Thickness) {
    for d in &t.density_sd {
        notes.details.push(format!(
            "Observed spread in {} · {} atoms/barn (standard deviation, {} fitted {}). Excess after subtracting measurement variance · {} atoms/barn.",
            d.name,
            number(4, d.sd),
            t.pixels,
            if t.pixels == 1 { "pixel" } else { "pixels" },number(4,d.excess_sd)
        ));
    }
    for b in &t.shifts {
        let (digits, unit) = quantity(&b.name);
        let mut line = format!(
            "Possible pooled shift in {} · {} {unit} ({} statistical errors).",
            b.name,
            signed(b.shift, digits),
            number(3, b.shift.abs() / b.statistical_sd)
        );
        if b.flagged {
            line += " Compare smaller regions.";
            notes.cautions.push(line);
        } else {
            notes.details.push(line);
        }
    }
    if !t.shifts.is_empty() {
        notes.details.push("A shared open beam can hide real differences. Blur between pixels can exaggerate the evidence for uneven thickness.".into());
    }
    let reason = t.status.split(". Flag above").next().unwrap_or_default();
    if !reason.is_empty() {
        let reason = reason.replace(
            "mixture refitted with excess spread",
            "One refit of the pooled spectrum uses the excess spread",
        );
        notes
            .details
            .push(format!("{}.", reason.trim_end_matches('.')));
    }
}

fn acquisition(notes: &mut ResultNotes, p: &Provenance, actual: impl IntoIterator<Item = f64>) {
    if let Some(note) = &p.light_time_note {
        notes.cautions.push(note.clone());
    }
    let Some(wanted) = p.settings.spectrum.reference_ev else {
        return;
    };
    let mut changed = actual
        .into_iter()
        .filter(|&v| v.is_finite() && v > 0. && v != wanted);
    if let Some(first) = changed.next() {
        let (lo, hi) = changed.fold((first, first), |(a, b), v| (a.min(v), b.max(v)));
        let used = if lo == hi {
            number(8, lo)
        } else {
            format!("{}–{}", number(8, lo), number(8, hi))
        };
        notes.cautions.push(format!(
            "Normalization used {used} eV in place of the requested {} eV.",
            number(8, wanted)
        ));
    }
}

fn refits(notes: &mut ResultNotes, fit: &FitReport) {
    let transfer = &fit.provenance.calibration_transfer;
    let mut paired = false;
    for e in &transfer.errors {
        if e.shifts.is_empty() {
            continue;
        }
        paired = true;
        let (digits, unit) = quantity(&e.name);
        let signed_value = |v| signed(v, digits);
        let shifts = e
            .shifts
            .iter()
            .map(|&[a, b]| format!("{} / {}", signed_value(a), signed_value(b)))
            .collect::<Vec<_>>()
            .join(", ");
        notes.details.push(format!(
            "Shifts in {} for each pair of refits (− / +) · {shifts} {unit}. Estimated mean shift {} {unit}.",
            e.name, signed_value(e.mean_shift)
        ));
        if e.mean_shift.abs() > 0.5 * e.standard_error {
            notes.cautions.push(format!(
                "The estimated mean shift in {} exceeds half the calibration error.",
                e.name
            ));
        }
    }
    if paired {
        if transfer.status.contains("asymmetric shifts") {
            notes
                .cautions
                .push("Opposite calibration changes give uneven shifts. Check both sides.".into());
        }
        if transfer.status.contains("sample at a bound") {
            notes
                .cautions
                .push("A sample parameter reached a limit during the calibration check.".into());
        }
        notes.details.push("Both signs count equally. The errors from separate directions add in quadrature. The refits vary one direction at a time and miss interactions. This gives no confidence interval.".into());
    }
    if !transfer.errors.is_empty() {
        notes.details.push("Combine statistical and calibration errors in quadrature only for independent data. A shared open beam makes them dependent.".into());
    }
}

fn spectrum_checks(notes: &mut ResultNotes, p: &Provenance, high: bool) {
    let screen = &p.residual_screen;
    if let Some(d) = &screen.deficit {
        let window = format!(
            "Data below model over {} eV. Mean residual {} {} across {} bins. Inspect this window first.",
            ranges(&[d.interval_ev]),
            number(4, d.mean),
            screen.units,
            d.bins
        );
        if high {
            notes.cautions.insert(0, window);
        } else {
            notes.details.push(window);
        }
        let risk = match screen.independent_gaussian_union_bound {
            None => "This is a descriptive check. The false-alarm rate is unknown.".to_owned(),
            Some(b) => {
                let value = if b == 0. {
                    "below numerical precision".into()
                } else {
                    number(4, b)
                };
                format!(
                    "For independent Gaussian errors, the approximate upper bound on the false-alarm probability is {value}. Shared calibration errors can invalidate it."
                )
            }
        };
        notes.details.push(format!("Largest deficit in {} windows. {risk} A line here cannot identify or rule out an absorber.", screen.trials));
    }
    let Some(inventory) = &p.first_collision else {
        return;
    };
    if let Some(peak) = &inventory.max_incident_fraction {
        notes.details.push(format!(
            "At {} eV, {}% of incident neutrons scatter elastically first (peak fraction).",
            number(6, peak.energy_ev),
            number(4, 100. * peak.value)
        ));
        notes.details.push("Uniform sample at bin centres before instrument averaging. This does not predict the scattered signal at the detector. No correction applied.".into());
    } else if !inventory.scope.is_empty() {
        notes.details.push(inventory.scope.clone());
    }
}

fn omission(status: &str) -> &str {
    match status.strip_prefix("not included: ").unwrap_or(status) {
        "unreliable, zero reference density" => {
            "not included. A percentage change from zero cannot measure the effect"
        }
        "unreliable, calibration at a bound" => "not included. Check the calibration limits",
        "unreliable, reference perturbation failed"
        | "unreliable, different fitted calibration parameters"
        | "unreliable, nonfinite reference sensitivity"
        | "invalid reference sensitivity" => {
            "not included. Changing the reference did not give comparable fits"
        }
        "unreliable perturbation outside the model domain"
        | "unreliable calibration perturbation" => {
            "not included. Check the allowed range of the calibration settings"
        }
        "unreliable, negative reference perturbation" => {
            "not included. The lower reference value would be negative"
        }
        "unreliable linear estimate from the two sample refits" => {
            "not included. Refitting the sample gave inconsistent shifts"
        }
        "unreliable linear estimate crossing a sample bound" => {
            "not included. The shift crosses a fit limit"
        }
        "unreliable linear estimate with asymmetric reference response" => {
            "not included. Raising and lowering the reference gave unequal shifts"
        }
        "unreliable sample Jacobian rank" | "unreliable sample at a bound or deficient rank" => {
            "not included. Check the sample fit limits and whether the data separate the parameters"
        }
        "unreliable calibration at a bound or deficient rank"
        | "unreliable calibration covariance rank" => {
            "not included. Check the calibration limits and whether the reference constrains all fitted parameters"
        }
        "reference uncertainty not supplied" => {
            "not included. Enter the reference uncertainty and recalibrate"
        }
        "missing calibration covariance" => {
            "not included. Recalibrate to supply the missing covariance"
        }
        "regional nuisance parameters held between fits" => {
            "not included. Some settings were held at the values fitted to the region"
        }
        "no stored reference sensitivities" => {
            "not included. Recalibrate to estimate the reference effects"
        }
        _ => status,
    }
}

pub fn calibration_quantity(role: &str) -> Option<(&'static str, &'static str)> {
    Some(match role {
        "TimeZero" => ("time origin", " µs"),
        "FlightPath" => ("flight path", " m"),
        "TimingWidth" => ("timing width", " µs"),
        "PathWidth" => ("path width", " m"),
        "DecayTime" => ("decay time", " µs"),
        "WidthScale" => ("width scale", ""),
        "WidthExponent" => ("width exponent", ""),
        "AlphaSqrt" => ("slowing-down rate slope", " /µs/√eV"),
        "AlphaConstant" => ("slowing-down rate intercept", " /µs"),
        "Beta" => ("storage decay rate", " /µs"),
        "StorageFraction" => ("storage fraction", ""),
        "BurstSigma" => ("burst width", " µs"),
        "ChannelFwhm" => ("channel width", " µs"),
        _ => return None,
    })
}
