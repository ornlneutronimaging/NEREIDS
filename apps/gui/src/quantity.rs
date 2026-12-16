use nereids_analysis::defaults;
use std::ops::RangeInclusive;

#[derive(Clone, Copy)]
pub(crate) struct Quantity {
    pub(crate) name: &'static str,
    pub(crate) unit: &'static str,
    digits: usize,
    lower: f64,
}

const fn quantity(name: &'static str, unit: &'static str, digits: usize, lower: f64) -> Quantity {
    Quantity {
        name,
        unit,
        digits,
        lower,
    }
}
pub(crate) const ATOMIC_NUMBER: RangeInclusive<u32> = 1..=118;
pub(crate) const MASS_NUMBER: RangeInclusive<u32> = 1..=999;
pub(crate) const CHARGE_RANGE: RangeInclusive<f64> = f64::MIN_POSITIVE..=f64::MAX;
const CONCENTRATION_PPM: RangeInclusive<f64> = 0.1..=1e6;
pub(crate) const SIGNAL_TO_NOISE: RangeInclusive<f64> = 0.1..=10.;
pub(crate) const INCIDENT_RANGE: RangeInclusive<f64> = 1.0..=1e8;
pub(crate) const ENERGY_POINT_RANGE: RangeInclusive<usize> = 100..=50_000;
pub(crate) const FLIGHT_TIME: &str = "time of flight";
pub(crate) const INVALID_TIME: &str =
    "Enter a whole bin count from 1 to 10000 and a start time before the end time.";
pub(crate) const DENSITY: Quantity = quantity("Density", "atoms/barn", 4, 0.);
pub(crate) const TEMPERATURE: Quantity = quantity(
    "Free-gas effective temperature",
    "K",
    5,
    defaults::MIN_TEMPERATURE_K,
);
pub(crate) const ORIGIN: Quantity = quantity("Time origin", "µs", 7, f64::MIN);
pub(crate) const PATH: Quantity = quantity("Flight path", "m", 7, f64::MIN_POSITIVE);
pub(crate) const ENERGY: Quantity = quantity("Energy", "eV", 5, f64::MIN_POSITIVE);
pub(crate) const QUALITY: Quantity = quantity("Fit statistic", "", 4, 0.);
pub(crate) const NUMBER: Quantity = quantity("Value", "", 4, f64::MIN);
pub(crate) const VIEW: &str = "View";
pub(crate) const SINGLE_FIT: &str = "Single fit";
pub(crate) const MAP: &str = "Map";
pub(crate) const COUNTS: &str = "Counts";
pub(crate) const TRANSMISSION: &str = "Transmission";
pub(crate) const MARKERS: &str = "Resonance markers";
pub(crate) const ENERGY_AXIS: &str = "Energy (eV)";
pub(crate) const TIME_AXIS: &str = "Time (µs)";
pub(crate) const MISSING_PATH: &str = "A flight path is required. Enter it in Set up.";
pub(crate) const CALIBRATE_ORIGIN: &str = "Calibrate time origin";
pub(crate) const CALIBRATE_PATH: &str = "Calibrate flight path";
pub(crate) const FIT_TEMPERATURE: &str = "Fit free-gas effective temperature";

pub(crate) const SIMULATED: &str = "Simulated transmission";
pub(crate) const COUNTS_CONVERGED: &str = "Counts fit converged";
pub(crate) const DENSITY_MAP: &str = "Density map";
pub(crate) const OPEN_BEAM_REQUIRED: &str =
    " — An open beam is required to normalize and fit counts.";
pub(crate) const PREPARE: &str = "Prepare transmission";
pub(crate) const PREVIEW: &str = "Transmission preview";
pub(crate) const PREVIEW_SPECTRUM: &str = "Transmission preview spectrum";
pub(crate) const UNWEIGHTED: &str =
    "Unweighted transmission ready. Reported errors use the residual variance.";
pub(crate) const WEIGHTED: &str = "Transmission ready with supplied uncertainties.";
pub(crate) const MISSING_LABEL: &str = "Every density map requires a fit-result label";
pub(crate) const RELOAD_COUNTS: &str = "Reload files on Load to inspect the measured counts.";
pub(crate) const SAMPLE_BIN: &str = "Sample counts at the selected time bin";
pub(crate) const TRANSMISSION_BIN: &str = "Transmission at the selected time bin";
pub(crate) const SUMMED: &str = "Preview (summed counts)";
pub(crate) const FIT_DIRECT: &str =
    "Fit transmission directly. Counts need raw sample and open beam data.";
pub(crate) const FIT_PAIRED: &str =
    "Fit the sample and open beam counts together, including their counting noise.";
pub(crate) const CHI_SQUARE: &str = "chi-square";
pub(crate) const DEVIANCE: &str = "deviance";
pub(crate) const INCIDENT: &str = "Incident counts";
pub(crate) const PER_BIN: &str = "counts/bin";
pub(crate) const INCIDENT_HINT: &str = "More counts per bin lower the detection threshold.";
pub(crate) const DIFFERENCE: &str = "Transmission difference per trace";
pub(crate) const PRE_NORMALIZED: &str = "Pre-normalized transmission";
pub(crate) const SUPPLY_ERRORS: &str =
    "Supply transmission uncertainties or choose an unweighted fit.";
pub(crate) const REDUCE: &str = "reduce matrix density";

pub(crate) const FIT_ENERGY: &str = "Fit energy scale";
pub(crate) const AXIS_ERROR: &str = "Check the energy axis and detector geometry.";
pub(crate) const AXIS_UNAVAILABLE: &str = "Energy axis unavailable.";
pub(crate) const RESIDUAL_LENGTH: &str = "Residuals and energy bins have different lengths.";
pub(crate) const MIN_ENERGY: &str = "Minimum energy";
pub(crate) const MAX_ENERGY: &str = "Maximum energy";
pub(crate) const ENERGY_POINTS: &str = "Energy points";
pub(crate) const PEAK: &str = "Peak energy";
pub(crate) const ENERGY_BINS: &str = "Energy bins";
pub(crate) const BIN_INDEX: &str = "Time bin index";
pub(crate) const GRID: &str = "Energy grid";
pub(crate) const REFERENCE: &str = "Reference energy";
pub(crate) const DELTA_PPM: &str = "ΔT/ppm";
pub(crate) const CONCENTRATION: Quantity =
    quantity("Concentration", "ppm", 4, *CONCENTRATION_PPM.start());
pub(crate) fn concentration_input(value: &mut f64) -> egui::DragValue<'_> {
    CONCENTRATION
        .bounded_input(value, CONCENTRATION_PPM)
        .speed(10.)
        .max_decimals(1)
}

pub(crate) const BEAM_FAILURE: &str =
    "The open beam could not be paired. Choose a beam with matching dimensions and time bins.";
pub(crate) const NORMALIZATION_FAILURE: &str =
    "Normalization failed. Check the sample, open beam and exposure values.";
pub(crate) const BEAM_SHAPE: &str =
    "Sample and open beam dimensions differ. Supply matching stacks.";
pub(crate) const REBIN_COUNTS: &str = "Sample and open-beam counts are required. Load both stacks.";
pub(crate) const REBIN_SHAPE: &str =
    "Check that sample, open beam and bin edges have matching dimensions.";
pub(crate) const TRACE_FAILURE: &str =
    "Some trace concentrations could not be evaluated. Check the isotope data and energy range.";
pub(crate) const MISSING_BEAM: &str =
    "An open beam is required to normalize and fit counts. Load an open beam.";
pub(crate) const MISSING_WIDTHS: &str =
    "Enter both timing and path widths (µs and m) in Set up. At least one must be positive.";
pub(crate) fn dimensions(shape: &[usize]) -> String {
    if shape.is_empty() {
        "scalar".into()
    } else {
        shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" × ")
    }
}

pub(crate) fn beam_dimensions(sample: &[usize], beam: &[usize]) -> String {
    format!(
        "Sample dimensions {} differ from open-beam dimensions {}.",
        dimensions(sample),
        dimensions(beam)
    )
}
pub(crate) fn invalid_bin_count(bins: usize, frames: usize) -> String {
    format!(
        "The energy grid has {bins} points for {frames} frames. Check the spectrum units and bin edges."
    )
}

pub(crate) const CALIBRATION_FAILURE: &str =
    "Calibration failed. Check the reference pixel, flight path and time origin.";

pub(crate) const PULSE_FAILURE: &str =
    "The pulse could not be loaded. Check the pulse file and flight path.";

pub(crate) const DETECT_FAILURE: &str =
    "Detectability could not be calculated. Check the trace data and energy range.";

impl Quantity {
    pub(crate) fn range(self) -> RangeInclusive<f64> {
        self.lower..=f64::MAX
    }
    pub(crate) fn input<N: egui::emath::Numeric>(self, value: &mut N) -> egui::DragValue<'_> {
        egui::DragValue::new(value).custom_formatter(move |v, _| {
            if N::INTEGRAL {
                v.to_string()
            } else {
                self.editable(v)
            }
        })
    }
    pub(crate) fn bounded_input<N: egui::emath::Numeric>(
        self,
        value: &mut N,
        range: RangeInclusive<N>,
    ) -> egui::DragValue<'_> {
        // Losing focus parses and clamps even unedited text. Include the imported value.
        let current = value.to_f64();
        let low = range.start().to_f64().min(current);
        let high = range.end().to_f64().max(current);
        self.input(value).range(low..=high)
    }
    pub(crate) fn editable(self, x: f64) -> String {
        let text = self.value(x);
        if !x.is_finite() || text.parse::<f64>() == Ok(x) {
            text
        } else {
            x.to_string()
        }
    }
    pub(crate) fn estimate(self, value: f64, error: Option<f64>) -> String {
        self.rounded_estimate(value, error, false)
    }
    pub(crate) fn uncertainty(self, value: f64, error: f64) -> String {
        self.rounded_estimate(value, Some(error), true)
    }
    fn rounded_estimate(self, value: f64, error: Option<f64>, error_only: bool) -> String {
        let Some(error) = error.filter(|x| x.is_finite() && *x > 0. && value.is_finite()) else {
            let error = error
                .filter(|x| x.is_finite() && *x > 0.)
                .map_or_else(|| "—".into(), |x| self.value(x));
            if error_only {
                return error;
            }
            return format!("{} ± {error}", self.value(value));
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
        let exponent = if place > 0 || !(-2..self.digits as i32).contains(&magnitude) {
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
        let pair = if error_only {
            decimal(&error_digits)
        } else {
            format!("{sign}{} ± {}", decimal(digits), decimal(&error_digits))
        };
        if exponent == 0 {
            pair
        } else {
            format!("({pair}) × 10^{exponent}")
        }
    }
    pub(crate) fn value(self, x: f64) -> String {
        if !x.is_finite() {
            return "—".into();
        }
        if x == 0. {
            return "0".into();
        }
        let decimals = self.digits - 1;
        let scientific = format!("{x:.decimals$e}");
        let power = scientific
            .split_once('e')
            .unwrap()
            .1
            .parse::<i32>()
            .unwrap();
        if power < -2 || power >= self.digits as i32 {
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
    pub(crate) fn with_unit(self, x: f64) -> String {
        format!("{} {}", self.value(x), self.unit)
    }
    pub(crate) fn heading(self) -> String {
        format!("{} ({})", self.name, self.unit)
    }
}
pub(crate) fn for_unit(unit: &str) -> Quantity {
    [DENSITY, TEMPERATURE, ORIGIN, PATH, ENERGY]
        .into_iter()
        .find(|q| q.unit == unit)
        .unwrap_or(NUMBER)
}

pub(crate) fn temperature_input(value: &mut f64) -> egui::DragValue<'_> {
    TEMPERATURE
        .input(value)
        .range(TEMPERATURE.range())
        .speed(0.1)
}

pub(crate) fn saved_metric(kind: nereids_io::project::settings::SavedMetric) -> &'static str {
    use nereids_io::project::settings::SavedMetric::*;
    match kind {
        Unknown => "Fit statistic per degree of freedom",
        Deviance => metric(true),
        _ => metric(false),
    }
}

pub(crate) fn metric(counts: bool) -> &'static str {
    if counts {
        "deviance per degree of freedom"
    } else {
        "χ² per degree of freedom"
    }
}
pub(crate) fn quality(report: &nereids_analysis::FitReport) -> String {
    let n = report.degrees_of_freedom;
    let degrees = if n == 1 { "degree" } else { "degrees" };
    if let nereids_analysis::Statistic::Deviance(value) = report.statistic {
        if !value.is_finite() || value < 0. {
            return "deviance unavailable".into();
        }
        let summary = format!(
            "deviance {} · {n} {degrees} of freedom",
            QUALITY.value(value)
        );
        if nereids_analysis::stopped_early(&report.termination) {
            return summary;
        }
        let nereids_analysis::DevianceReference {
            mean: m,
            spread: sd,
        } = match nereids_analysis::deviance_reference(report) {
            Ok(reference) => reference,
            Err(reason) => return format!("{summary} · No reference ({reason})"),
        };
        let distance = if sd == 0. {
            "zero spread".to_string()
        } else {
            let z = (value - m) / sd;
            let side = if z < 0. { "below" } else { "above" };
            if z == 0. {
                "at the mean".to_string()
            } else {
                format!("{} SD {side}", QUALITY.value(z.abs()))
            }
        };
        return format!(
            "{summary} · conditional mean {}, SD {} · {distance} · no correction for fitting",
            QUALITY.value(m),
            QUALITY.value(sd)
        );
    }
    let Some(value) = report.statistic.reduced(n) else {
        return format!("{} unavailable", metric(false));
    };
    let measure = format!("{} {}", metric(false), QUALITY.value(value));
    if nereids_analysis::stopped_early(&report.termination) {
        return format!("{measure} · Stopped at round-off, no reference");
    }
    if report.errors_scaled_by_residual_variance {
        return format!("{measure} · Unweighted, no reference");
    }
    let Some(nereids_analysis::GaussianReference { spread, distance }) =
        nereids_analysis::statistic_reference(report.statistic, n)
    else {
        return format!("{measure} · reference unavailable");
    };
    let offset = if !distance.is_finite() {
        "distance exceeds numeric range".to_owned()
    } else if distance == 0. {
        "at the expected value".to_owned()
    } else if format!("{:.3}", distance.abs()) == "0.000" {
        "at the expected value to displayed precision".to_owned()
    } else {
        let direction = if distance < 0. { "below" } else { "above" };
        let number = QUALITY.value(distance.abs());
        let unit = if number == "1" {
            "standard deviation"
        } else {
            "standard deviations"
        };
        format!("{number} {unit} {direction} 1")
    };
    format!(
        "{measure} · approximate reference 1 ± {} ({n} {degrees} of freedom) · {offset}",
        QUALITY.value(spread)
    )
}

pub(crate) fn abundance(fraction: f64) -> String {
    format!("{}%", NUMBER.value(fraction * 100.))
}

#[derive(Clone, Copy)]
pub(crate) enum Series<'a> {
    Measured,
    Transmission,
    Fit,
    Beam,
    Bin,
    Threshold,
    Combined,
    Isotope(&'a str, usize),
    Unknown(&'a str),
    Minimum,
    Maximum,
    Residual,
    Zero,
    Band,
}
impl<'a> Series<'a> {
    pub(crate) fn name(self) -> &'a str {
        match self {
            Self::Measured => "Measured",
            Self::Transmission => TRANSMISSION,
            Self::Fit => "Fit",
            Self::Beam => "Open beam (scaled)",
            Self::Bin => "Selected time bin",
            Self::Threshold => "Threshold",
            Self::Combined => "Combined",
            Self::Isotope(name, _) | Self::Unknown(name) => name,
            Self::Minimum => "Fit min",
            Self::Maximum => "Fit max",
            Self::Residual => "Residual",
            Self::Zero => "Zero",
            Self::Band => "Within two standard deviations",
        }
    }
    pub(crate) fn style(self) -> egui_plot::LineStyle {
        use egui_plot::LineStyle::*;
        match self {
            Self::Beam | Self::Threshold => Dashed { length: 8. },
            Self::Bin | Self::Zero => Dashed { length: 3. },
            Self::Minimum | Self::Maximum => Dotted { spacing: 4. },
            Self::Unknown(_) => Dotted { spacing: 3. },
            Self::Isotope(_, i) => match i % 7 {
                0 => Dashed { length: 11. },
                1 => Dotted { spacing: 6. },
                2 => Dashed { length: 2. },
                3 => Dotted { spacing: 9. },
                4 => Dashed { length: 14. },
                5 => Dotted { spacing: 15. },
                _ => Dashed { length: 5. },
            },
            _ => Solid,
        }
    }
}
