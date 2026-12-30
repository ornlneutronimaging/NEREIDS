use crate::{FitGroup, FitSettings, Param};
use nereids_io::settings::FitPath;

struct Policy {
    temperature: f64,
    density: f64,
    amplitude: Param,
    slope_limit: f64,
    calibration_time_span: f64,
    calibration_length_fraction: f64,
    transmission_iterations: usize,
    counts_iterations: usize,
    omission_limit: f64,
    explicit_unweighted: bool,
    mask_rule: &'static str,
    window_rule: &'static str,
    energy_scale_rule: &'static str,
}

const fn policy() -> Policy {
    Policy {
        temperature: 293.6,
        density: 1e-3,
        amplitude: Param::Free {
            start: 1.,
            lower: Some(0.5),
            upper: Some(1.5),
        },
        slope_limit: 0.05,
        calibration_time_span: 10.,
        calibration_length_fraction: 0.05,
        transmission_iterations: 500,
        counts_iterations: 200,
        omission_limit: 1e-6,
        explicit_unweighted: true,
        mask_rule: "detected and declared masks combined and applied in every front end",
        window_rule: "a bin is in the window if the energy of its time on the scale in use is inside it",
        energy_scale_rule: "absolute time origin and flight path",
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PulseFamily {
    None,
    Gaussian,
    Tabulated,
    Moderator,
}

pub const PULSE_FAMILIES: [PulseFamily; 4] = [
    PulseFamily::None,
    PulseFamily::Gaussian,
    PulseFamily::Tabulated,
    PulseFamily::Moderator,
];
pub const MODERATOR_GRID: (f64, f64, usize, usize) = (0.001, 1000., 64, 600);
pub const MIN_TEMPERATURE_K: f64 = 1.;
pub const DETECT_PIXELS: bool = true;
pub const TEMPERATURE_K: f64 = policy().temperature;
pub const INITIAL_DENSITY: f64 = policy().density;
pub(crate) const TRANSMISSION_ITERATIONS: usize = policy().transmission_iterations;
pub const COUNTS_ITERATIONS: usize = policy().counts_iterations;
pub(crate) const PRE_ORIGIN_LIMIT: f64 = policy().omission_limit;
pub(crate) const EXPLICIT_UNWEIGHTED: bool = policy().explicit_unweighted;

pub(crate) fn free(start: f64, lower: Option<f64>, upper: Option<f64>) -> Param {
    Param::Free {
        start,
        lower,
        upper,
    }
}

pub fn density(start: f64) -> Param {
    free(start, None, None)
}

pub fn temperature(start: f64, vary: bool) -> Param {
    if vary {
        free(start, Some(MIN_TEMPERATURE_K), None)
    } else {
        Param::Fixed(start)
    }
}

pub fn normalization(amplitude: bool, baseline: bool) -> [Param; 3] {
    let a = if amplitude {
        policy().amplitude
    } else {
        Param::Fixed(1.)
    };
    let slope = if baseline {
        free(0., Some(-policy().slope_limit), Some(policy().slope_limit))
    } else {
        Param::Fixed(0.)
    };
    [a, slope, slope]
}

pub fn background(start: f64, vary: bool) -> Param {
    if vary {
        free(start, None, None)
    } else {
        Param::Fixed(start)
    }
}

pub(crate) fn calibration(time: f64, path: f64) -> (Param, Param) {
    let p = policy();
    (
        free(
            time,
            Some(time - p.calibration_time_span),
            Some(time + p.calibration_time_span),
        ),
        free(
            path,
            Some(path * (1. - p.calibration_length_fraction)),
            Some(path * (1. + p.calibration_length_fraction)),
        ),
    )
}

pub fn fit(mut groups: Vec<FitGroup>, path: FitPath) -> FitSettings {
    let mut settings = FitSettings::empty(path);
    settings.spectrum.calibrate_time_zero = true;
    settings.spectrum.calibrate_flight_path = true;
    settings.background = [background(0., false); 5];
    settings.background_scales = [Param::Fixed(1.); 2];
    settings.nodes_per_bin = 4;
    settings.pre_origin_limit = PRE_ORIGIN_LIMIT;
    settings.max_iterations = match path {
        FitPath::Counts => COUNTS_ITERATIONS,
        FitPath::Transmission => TRANSMISSION_ITERATIONS,
    };
    for group in &mut groups {
        group.density = density(INITIAL_DENSITY);
    }
    settings.spectrum.groups = groups;
    settings.spectrum.normalization = normalization(true, false);
    settings
}

type Bounds = (Option<f64>, Option<f64>);
const GAUSSIAN_TIME: Bounds = (Some(0.), Some(20.));
pub const IMAGE_INPUT: &str = "Supply unmasked count images divisible into whole square blocks.";
pub const COUNTS_INPUT: &str =
    "Supply finite nonnegative whole counts that sum exactly in double precision.";
pub const SHAPE_INPUT: &str = "Check the image shape, block masks and time edges for each pair.";
pub const BLOCK_INPUT: &str = "Supply a positive integer block width.";
pub const GAUSSIAN_INPUT: &str = "Supply starting Gaussian widths using delta_t_us (µs), delta_l_m (m) or delta_e_us (µs). At least one must be positive.";
pub const MODERATOR_INPUT: &str = "Supply moderator shape as alpha_sqrt (µs⁻¹ eV⁻½), alpha_constant (µs⁻¹), beta (µs⁻¹), storage_fraction (dimensionless), burst_sigma_us (µs) and channel_fwhm_us (µs), in that order.";
const TABLE_BOUNDS: [Bounds; 2] = [(Some(0.1), Some(10.)), (Some(-1.), Some(1.))];
const MODERATOR_BOUNDS: [Bounds; 6] = [
    (Some(0.), None),
    (Some(0.), None),
    (Some(f64::MIN_POSITIVE), None),
    (Some(0.), Some(1.)),
    (Some(0.), None),
    (Some(0.), None),
];

pub(crate) fn validate_geometry(
    dataset: &crate::Dataset,
    settings: &FitSettings,
) -> Result<(), crate::AnalysisError> {
    use crate::AnalysisError::Geometry;
    let g = dataset.geometry;
    for (param, measured, name, tolerance) in [
        (settings.time_zero_us, g.time_zero_us, "time origin", 0.),
        (settings.flight_path_m, g.flight_path_m, "flight path", 1e-6),
    ] {
        if let Some(param) = param
            && !measured.is_some_and(|value| {
                let start = param.start();
                value == start || (value - start).abs() < tolerance * value.abs().max(start.abs())
            })
        {
            return Err(Geometry(
                format!("Use the dataset {name} as the fixed value or starting point.").into(),
            ));
        }
    }
    // With incomplete geometry, detector times use a nominal 1 m path and zero origin.
    if settings.path == FitPath::Transmission && dataset.axis.unit == crate::SpectrumUnit::EnergyEv
    {
        let overrides = |param, nominal| matches!(param, Some(Param::Fixed(v)) if v != nominal);
        let missing = match (g.flight_path_m, g.time_zero_us) {
            (Some(_), None) if overrides(settings.flight_path_m, 1.) => "t0_us",
            (None, Some(_)) if overrides(settings.time_zero_us, 0.) => "flight_path_m",
            _ => return Ok(()),
        };
        return Err(Geometry(
            format!("Supply {missing} for the dataset as well.").into(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_pulse(settings: &FitSettings) -> Result<(), crate::AnalysisError> {
    use crate::TransmissionInstrument::{Gaussian, Moderator};
    let message = match &settings.instrument {
        Some(Gaussian(p)) if p.iter().all(|v| v.start() == 0.) => GAUSSIAN_INPUT,
        Some(Moderator { shape, .. }) if shape.iter().all(|v| v.start() == 0.) => MODERATOR_INPUT,
        _ => return Ok(()),
    };
    Err(crate::AnalysisError::Input(message.into()))
}

pub fn reference(
    mut settings: FitSettings,
    geometry: crate::Geometry,
) -> Result<FitSettings, crate::AnalysisError> {
    use crate::AnalysisError::Input;
    use crate::TransmissionInstrument::{Gaussian, Moderator, Tabulated};
    validate_pulse(&settings)?;
    let scale = crate::energy_scale(geometry, true)?;
    let (time, path) = calibration(scale.t0_us, scale.flight_path_m);
    let is_free = |p: &Param| matches!(p, Param::Free { .. });
    let mut explicit = settings.time_zero_us.is_some() || settings.flight_path_m.is_some();
    let widths: &mut [Param] = match &mut settings.instrument {
        Some(Gaussian(p)) => {
            explicit |= p.iter().any(is_free);
            if !explicit {
                p[0] = free(p[0].start(), GAUSSIAN_TIME.0, GAUSSIAN_TIME.1);
            }
            p
        }
        Some(Tabulated { width, .. }) => {
            explicit |= width.iter().any(is_free);
            if !explicit {
                for (p, (lo, hi)) in width.iter_mut().zip(TABLE_BOUNDS) {
                    *p = free(p.start(), lo, hi);
                }
            }
            width
        }
        Some(Moderator {
            shape,
            energy_bounds: [low, high],
            ..
        }) => {
            explicit |= shape.iter().any(is_free);
            if !explicit {
                let mut bounds = MODERATOR_BOUNDS;
                let [a, b, ..] = shape.map(Param::start);
                // A signed start constrains the opposite coefficient at the limiting grid endpoint.
                if a < 0. {
                    bounds[0].0 = Some(a);
                    bounds[1].0 = Some((-a * high.sqrt()).next_up().min(b));
                } else if b < 0. {
                    bounds[0].0 = Some((-b / low.sqrt()).next_up().min(a));
                    bounds[1].0 = Some(b);
                } else if a > 0. {
                    bounds[0].0 = Some(f64::MIN_POSITIVE.min(a));
                } else {
                    bounds[1].0 = Some(f64::MIN_POSITIVE.min(b));
                }
                for (p, (lo, hi)) in shape.iter_mut().zip(bounds) {
                    *p = free(p.start(), lo, hi);
                }
            }
            shape
        }
        _ => &mut [],
    };
    let pinned = |p| match p {
        Param::Free {
            start,
            lower: Some(lo),
            upper: Some(hi),
        } if lo == start && hi == start => Param::Fixed(start),
        _ => p,
    };
    for p in widths.iter_mut() {
        *p = pinned(*p);
    }
    let mut varied = widths.iter().any(is_free);
    if let Some(Gaussian(p)) = &settings.instrument
        && is_free(&p[0])
        && p[0].start() <= 0.
    {
        return Err(Input(
            "Supply a positive starting Gaussian time width in microseconds.".into(),
        ));
    }
    let spec = &mut settings.spectrum;
    for (slot, vary, default) in [
        (&mut settings.time_zero_us, spec.calibrate_time_zero, time),
        (
            &mut settings.flight_path_m,
            spec.calibrate_flight_path,
            path,
        ),
    ] {
        let fixed = Param::Fixed(default.start());
        let p = if !vary {
            fixed
        } else if explicit {
            pinned(slot.unwrap_or(fixed))
        } else {
            default
        };
        varied |= is_free(&p);
        *slot = Some(p);
    }
    if !varied {
        return Err(Input(
            "Free at least one geometry or pulse parameter for calibration.".into(),
        ));
    }
    Ok(settings)
}

pub fn edit_parameter(old: Param, start: f64, vary: bool, default: Param) -> Param {
    if !vary {
        return Param::Fixed(start);
    }
    match old {
        Param::Free { lower, upper, .. } => free(start, lower, upper),
        _ => default,
    }
}
pub fn sync_geometry(panel: &mut FitSettings, fit: bool, t: f64, l: f64) {
    let free = |p| matches!(p, Some(Param::Free { .. }));
    let both = !free(panel.time_zero_us) && !free(panel.flight_path_m);
    let (time, path) = calibration(t, l);
    let setting = |old, range: Param| {
        if !t.is_finite() || !l.is_finite() || l <= 0. {
            None
        } else if fit && (both || free(old)) {
            Some(range)
        } else if matches!(old, Some(Param::Fixed(_))) {
            Some(Param::Fixed(range.start()))
        } else {
            None
        }
    };
    panel.time_zero_us = setting(panel.time_zero_us, time);
    panel.flight_path_m = setting(panel.flight_path_m, path);
}

pub fn markdown() -> String {
    let example = FitGroup {
        subset: None,
        name: String::new(),
        members: vec![],
        density: Param::Fixed(0.),
    };
    let fit = fit(vec![example], FitPath::Transmission);
    let status = |p| match p {
        Param::Free { .. } => "free",
        Param::Fixed(_) => "fixed",
    };
    let bound = |n: Option<f64>| n.map(|v| v.to_string()).unwrap_or_else(|| "none".into());
    let bounds = |p| match p {
        Param::Free { lower, upper, .. } => (lower, upper),
        Param::Fixed(n) => (Some(n), Some(n)),
    };
    let (temp_low, temp_high) = bounds(temperature(TEMPERATURE_K, true));
    let density = fit.spectrum.groups[0].density;
    let (density_low, density_high) = bounds(density);
    let [amp, slope, _] = fit.spectrum.normalization;
    let (amp_low, amp_high) = bounds(amp);
    let (_, slope_limit) = bounds(normalization(true, true)[1]);
    let (time, path) = calibration(0., 100.);
    let t_radius = bounds(time).1.unwrap() - time.start();
    let l_percent = bounds(path).1.unwrap() - path.start();
    let geometry = if [fit.time_zero_us, fit.flight_path_m]
        .iter()
        .flatten()
        .any(|p| matches!(p, Param::Free { .. }))
    {
        "free"
    } else {
        "fixed"
    };
    let input_geometry = if fit.time_zero_us.is_none() && fit.flight_path_m.is_none() {
        "no default"
    } else {
        "preset"
    };
    let resolution = if fit.instrument.is_none() {
        "required for fits, maps and calibration. Select None for no broadening"
    } else {
        "preset instrument"
    };
    let baseline = fit.background[0];
    let policy = policy();
    let uncertainty_rule = if policy.explicit_unweighted {
        "must be supplied, or the user chooses \"unweighted\", in which case reported errors are scaled by the residual standard deviation and labelled so"
    } else {
        "must be supplied"
    };
    let range = |(lo, hi): Bounds| match (lo, hi) {
        (None, None) => "unbounded".to_owned(),
        (Some(x), None) if x == f64::MIN_POSITIVE => "positive".to_owned(),
        (Some(x), None) => format!("≥ {x}"),
        (lo, hi) => format!("[{}, {}]", bound(lo), bound(hi)),
    };
    let [scale, exponent] = TABLE_BOUNDS.map(range);
    let [slope_rate, intercept, beta, fraction, burst, channel] = MODERATOR_BOUNDS.map(range);
    let rows = [
        (
            "Counts exposure",
            "Supply both proton charges or the sample-to-open-beam ratio, including 1 for equal exposures".into(),
            "Equal if omitted",
        ),
        (
            "Counts response weighting",
            "Measured open rate, pooled across mapped pixels".into(),
            "—",
        ),
        (
            "Iteration limit",
            format!("Transmission {TRANSMISSION_ITERATIONS}, counts {COUNTS_ITERATIONS}"),
            "—",
        ),
        (
            "Counts convergence",
            "Fisher-scaled score norm ≤ 1e-4. A full step at deviance round-off before this test passes returns `roundoff`.".into(),
            "—",
        ),
        (
            "Transmission convergence",
            "The statistical test requires a predicted change in chi-square within 1e-8 times local residual variance. Its loss limit is the smaller of that threshold and 1e-4 in chi-square (5e-5 in half chi-square), plus rounding. A larger overshoot requires a shorter downhill trial with gain within rounding. The small-step test requires each free displacement ≤ √ε × max(1, absolute parameter value), absolute predicted change ≤ 5e-5 in half chi-square and loss within 64 times the sum of the rounding estimate and machine epsilon times trial cost. Each test must satisfy its own loss limit.".into(),
            "—",
        ),
        (
            "Stalled search",
            "Both paths can return `roundoff` with estimates and covariance when the remaining gain is at most 5e-5 in half the statistic and the trial passes the validity and loss checks. This does not count as convergence.".into(),
            "—",
        ),
        (
            "Free-gas effective temperature",
            format!(
                "for fits, maps and calibration, supply a value in K, fixed unless varied, with free bounds [{} K, {}]. If a free temperature ends at or within one standard error of its lower limit, the fit retries once from 293.6 K within the supplied bounds using the remaining iterations and keeps the retry only if it fits the data better.",
                bound(temp_low),
                bound(temp_high)
            ),
            "0.3.0 fixed 296 K on the desktop and 293.6 K in Python",
        ),
        (
            "Density",
            format!(
                "{}, start {:e} atoms/barn, bounds [{}, {}]. Negative estimates can reflect noise near zero or a poor fit. Select ≥ 0 in Analyze with Expert enabled to impose a zero lower bound.",
                status(density),
                density.start(),
                bound(density_low),
                bound(density_high)
            ),
            "lower 0",
        ),
        (
            "Normalization",
            format!(
                "amplitude {} in [{}, {}]; slope terms {} at {} unless \"baseline\" is on, then ±{}",
                status(amp),
                bound(amp_low),
                bound(amp_high),
                status(slope),
                slope.start(),
                bound(slope_limit)
            ),
            "GUI and Python fixed at 1",
        ),
        (
            "Background",
            format!(
                "{} at {}; each term freed individually",
                status(baseline),
                baseline.start()
            ),
            "GUI froze D and F and tied the rest to the amplitude",
        ),
        (
            "Time origin and flight path in a fit",
            geometry.into(),
            "same",
        ),
        (
            "Calibration",
            format!(
                "The desktop uses the drawn regions or, if none, the selected pixel. Time origin {} within ±{t_radius} µs of the entered value; flight path within ±{l_percent} %; pulse family as chosen with its documented bounds; enter reference free-gas effective temperature and each density separately and hold them fixed",
                status(time)
            ),
            "GUI only",
        ),
        (
            "Gaussian calibration",
            format!(
                "timing width {} µs, path width and decay time held",
                range(GAUSSIAN_TIME)
            ),
            "—",
        ),
        (
            "Tabulated calibration",
            format!("scale {scale}, exponent {exponent}"),
            "—",
        ),
        (
            "Moderator calibration",
            format!(
                "The desktop holds the entered shape unless **Also fit the pulse shape** is selected. Python and MCP free all six by default unless geometry parameters or free shape parameters are specified explicitly. When fitted, prompt slope {slope_rate}, intercept {intercept}, positive prompt rate throughout the grid, storage rate {beta}, fraction {fraction}, burst σ {burst} µs, channel FWHM {channel} µs"
            ),
            "—",
        ),
        (
            "Moderator grid",
            format!(
                "{} to {} eV, {} energies, {} delay samples, omission limit {:e}",
                MODERATOR_GRID.0,
                MODERATOR_GRID.1,
                MODERATOR_GRID.2,
                MODERATOR_GRID.3,
                PRE_ORIGIN_LIMIT
            ),
            "—",
        ),
        (
            "Resolution",
            resolution.into(),
            "GUI starts with no selection",
        ),
        (
            "Predictions and detectability",
            format!("default {TEMPERATURE_K} K for `forward_model` and `trace_detectability`. Choose an instrument response, including `resolution=\"none\"` for no instrument broadening."),
            "none unless chosen",
        ),
        (
            "Flight path, time origin",
            format!(
                "{input_geometry}; supply both for measured times, broadening, calibration or an energy-scale fit"
            ),
            "25 m in places",
        ),
        (
            "Uncertainty of pre-normalized transmission",
            uncertainty_rule.into(),
            "GUI 1.0, MCP 0.01",
        ),
        (
            "Degrees of freedom",
            "Included bins minus all parameters declared free, floored at zero. Counts use informative bin pairs.".into(),
            "Transmission subtracted only sensitive interior parameters",
        ),
        (
            "Errors at bounds",
            "A fitted parameter at either bound has no standard error. Remaining errors condition on its fitted value. Unweighted transmission scales covariance by the reported reduced chi-square.".into(),
            "Transmission used the interior count for scaling",
        ),
        (
            "Region transmission",
            "Sum both count arms before normalization. Without counts, warn about unchecked low-count bias when averaging multiple pixel transmissions.".into(),
            "Map nuisance fits averaged pixel transmissions",
        ),
        (
            "Dead and hot pixels",
            policy.mask_rule.into(),
            "MCP never applied them",
        ),
        ("Fit window mask", policy.window_rule.into(), "two rules"),
        (
            "Reported energy scale",
            policy.energy_scale_rule.into(),
            "GUI reported offset and ratio",
        ),
    ];
    let mut text = String::from("| Quantity | Default from 0.4.0 | Was |\n|---|---|---|\n");
    for (quantity, rule, history) in rows {
        use std::fmt::Write;
        writeln!(&mut text, "| {quantity} | {rule} | {history} |").unwrap();
    }
    text
}

pub fn recorded_origin(applied_offset_us: Option<f64>) -> Option<f64> {
    applied_offset_us.map(|_| 0.)
}

pub const TOOL_ENERGY_RANGE: (f64, f64) = (1., 100.);
pub const TOOL_GRID_POINTS: usize = 2000;
pub const TRACE_THRESHOLD: f64 = 3.;
pub const INCIDENT_COUNTS: f64 = 100_000.;
pub const REFERENCE_ENERGY_EV: f64 = 1.;

pub fn full_window(energies: &[f64]) -> Option<(f64, f64)> {
    let mut usable = energies.iter().copied().filter(|e| e.is_finite());
    let first = usable.next()?;
    Some(usable.fold((first, first), |(lo, hi), e| (lo.min(e), hi.max(e))))
}

pub fn edited_normalization(old: [Param; 3], amplitude: bool, baseline: bool) -> [Param; 3] {
    let was_baseline = old[1..].iter().any(|p| matches!(p, Param::Free { .. }));
    let was_amplitude = matches!(old[0], Param::Free { .. });
    if was_baseline != baseline || (!baseline && was_amplitude != amplitude) {
        normalization(amplitude || baseline, baseline)
    } else {
        old
    }
}

pub const TABLE_WIDTHS: [f64; 2] = [1., 0.];
pub const GAUSSIAN_WIDTHS: [f64; 3] = [0.; 3];
pub const REGION_PARAMETERS: [&str; 2] = ["normalization", "background"];
