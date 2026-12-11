use crate::{FitGroup, FitSettings, Param};
use nereids_io::settings::FitPath;

pub const TEMPERATURE_K: f64 = 293.6;
const AMPLITUDE: Param = Param::Free {
    start: 1.,
    lower: Some(0.5),
    upper: Some(1.5),
};

pub(crate) const TRANSMISSION_ITERATIONS: usize = 500;
pub const COUNTS_ITERATIONS: usize = 200;
pub(crate) const PRE_ORIGIN_LIMIT: f64 = 1e-6;
pub const INITIAL_DENSITY: f64 = 1e-3;

pub(crate) fn free(start: f64, lower: Option<f64>, upper: Option<f64>) -> Param {
    Param::Free {
        start,
        lower,
        upper,
    }
}

pub fn density(start: f64) -> Param {
    free(start, Some(0.), None)
}

pub fn temperature(start: f64, vary: bool) -> Param {
    if vary {
        free(start, Some(1.), None)
    } else {
        Param::Fixed(start)
    }
}

pub fn normalization(amplitude: bool, baseline: bool) -> [Param; 3] {
    let a = if amplitude {
        AMPLITUDE
    } else {
        Param::Fixed(1.)
    };
    let slope = if baseline {
        free(0., Some(-0.05), Some(0.05))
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

pub fn calibration(time: f64, path: f64) -> (Param, Param) {
    (
        free(time, Some(time - 10.), Some(time + 10.)),
        free(path, Some(path * 0.95), Some(path * 1.05)),
    )
}

pub fn fit(mut groups: Vec<FitGroup>, path: FitPath) -> FitSettings {
    let mut settings = FitSettings::empty(path);
    settings.spectrum.calibrate_time_zero = true;
    settings.spectrum.calibrate_flight_path = true;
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
    settings.spectrum.temperature = temperature(TEMPERATURE_K, false);
    settings.spectrum.normalization = normalization(true, false);
    settings
}

pub(crate) fn gaussian_calibration(time: f64, path: f64, decay: f64) -> [Param; 3] {
    [
        if time > 0. {
            free(time, Some(0.), Some(20.))
        } else {
            Param::Fixed(time)
        },
        Param::Fixed(path),
        Param::Fixed(decay),
    ]
}

pub(crate) fn table_calibration() -> [Param; 2] {
    [
        free(1., Some(0.1), Some(10.)),
        free(0., Some(-1.), Some(1.)),
    ]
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
    let Param::Free {
        lower: Some(lower),
        upper: Some(upper),
        ..
    } = normalization(true, false)[0]
    else {
        unreachable!()
    };
    let Param::Free {
        upper: Some(slope), ..
    } = normalization(true, true)[1]
    else {
        unreachable!()
    };
    let Param::Free {
        upper: Some(time_span),
        ..
    } = calibration(0., 1.).0
    else {
        unreachable!()
    };
    let temperature = TEMPERATURE_K;
    let density = INITIAL_DENSITY;
    format!(
        "| Quantity | Default from 0.4.0 | Was |\n|---|---|---|\n| Temperature | {temperature} K fixed; when free, bounds [1 K, none] | GUI 296 K; Python lower bound 0 |\n| Density | free, start {density:e} atoms/barn, lower 0, no upper | same |\n| Normalization | amplitude free in [{lower}, {upper}]; slope terms fixed at 0 unless \"baseline\" is on, then ±{slope} | GUI and Python fixed at 1 |\n| Background | fixed at 0; each term freed individually | GUI froze D and F and tied the rest to the amplitude |\n| Time origin and flight path in a fit | fixed | same |\n| Calibration | time origin free within ±{time_span} µs of the entered value; flight path within ±5 %; pulse family as chosen with its documented bounds; density and temperature held at the reference values | GUI only |\n| Resolution | none unless chosen; no family or width is preset | GUI preset 1 µs and 0.01 m |\n| Flight path, time origin | no default; required as section 3.2 says | 25 m in places |\n| Uncertainty of pre-normalized transmission | must be supplied, or the user chooses \"unweighted\", in which case reported errors are scaled by the residual variance and labelled so | GUI 1.0, MCP 0.01 |\n| Dead and hot pixels | detected and declared masks combined and applied in every front end | MCP never applied them |\n| Fit window mask | a bin is in the window if the energy of its time on the scale in use is inside it | two rules |\n| Reported energy scale | absolute time origin and flight path | GUI reported offset and ratio |\n"
    )
}
