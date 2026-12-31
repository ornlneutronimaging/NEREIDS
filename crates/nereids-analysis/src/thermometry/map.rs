use super::{Calibration, Pair, Reading, Result, Spectrum, read};
use crate::{
    AnalysisError, Param, RunControl,
    background::{input, paired},
    calibration, counts, run,
};
use ndarray::{Array1, Array2, Array3, s};
use nereids_counts::{CountsData, CountsFit, CountsTermination, fit_counts_with_control};
use nereids_io::reduce::pool_counts_masked;
use std::sync::Arc;

/// Sample kelvin on detector-aligned squares, with NaN for unavailable values.
pub struct TemperatureMap {
    /// Whole-foil reading including the shared error components in effective kelvin.
    pub whole: Reading,
    pub sample_k: Array2<f64>,
    pub counting_error_k: Array2<f64>,
    /// Local error including excess disagreement between informative dips.
    pub scatter_error_k: Array2<f64>,
    /// Masked, unvisited, stationary or a failure explanation.
    pub status: Array2<String>,
    pub complete: bool,
    /// Sample standard deviation over stationary squares with counting errors.
    pub spread_between_squares_k: Option<f64>,
    /// Root mean square counting error over the same squares.
    pub rms_counting_error_k: Option<f64>,
    pub ratio: Option<f64>,
}

impl TemperatureMap {
    fn summarize(&mut self) {
        let mut temperatures = Vec::new();
        let mut norm = 0_f64;
        for (&sample, &error) in self.sample_k.iter().zip(&self.counting_error_k) {
            if sample.is_finite() && error.is_finite() {
                temperatures.push(sample);
                norm = norm.hypot(error);
            }
        }
        let n = temperatures.len();
        if n == 0 {
            return;
        }
        let rms = norm / (n as f64).sqrt();
        self.rms_counting_error_k = Some(rms);
        if n > 1 {
            let spread = Array1::from(temperatures).std(1.);
            self.spread_between_squares_k = Some(spread);
            self.ratio = (rms > 0.).then(|| spread / rms);
        }
    }
}

fn square(
    cal: &Calibration,
    fit: CountsFit,
) -> std::result::Result<(f64, f64, f64), AnalysisError> {
    if fit.termination != CountsTermination::Stationary {
        return Err(input("Sample fit was not stationary."));
    }
    let error = fit
        .temperature_error
        .filter(|_| !fit.errors_conditional())
        .ok_or_else(|| input("Sample fit at a bound or undetermined."))?;
    let t = fit.temperature_k;
    let convert = |k| {
        cal.convert(k)
            .map(|v| v.sample_k)
            .map_err(|e| input(&e.to_string()))
    };
    let sample = convert(t)?;
    let step = 0.1_f64.min((t - 0.375 * cal.debye_k) / 2.);
    let slope = (convert(t + step)? - convert(t - step)?) / (2. * step);
    let counting = error * slope;
    if !counting.is_finite() {
        return Err(input("Cannot determine a counting error in sample kelvin."));
    }
    let scatter = fit
        .sensitivity
        .and_then(|s| s.temperature_error_with_scatter);
    Ok((sample, counting, scatter.unwrap_or(f64::NAN) * slope))
}

/// Fit full squares of `side` blocks in the original pair, using each square's own beam.
///
/// Progress stays at zero during the whole-foil reading, then counts visited squares.
pub fn map<'a>(
    run: &Spectrum,
    pair: &Pair,
    cal: &Calibration,
    side: usize,
    temperature: Param,
    control: impl Into<RunControl<'a>>,
) -> Result<TemperatureMap> {
    if side == 0 {
        return Err(input("Supply a positive square side in blocks.").into());
    }
    let control = control.into();
    let project = run.projector(pair)?;
    let (rows, cols) = pair.foil.dim();
    let shape = (rows.div_ceil(side), cols.div_ceil(side));
    let mut status = Array2::from_elem(shape, String::from("masked"));
    let mut cells = Vec::new();
    for ((y, x), state) in status.indexed_iter_mut() {
        let (i, j) = (y * side, x * side);
        if side <= rows - i
            && side <= cols - j
            && pair
                .foil
                .slice(s![i..i + side, j..j + side])
                .iter()
                .all(|&v| v)
        {
            *state = "unvisited".into();
            cells.push((y, x));
        }
    }
    let total = cells.len();
    let progress = |done| (control.progress)(done, total, None);
    let whole = read(
        run,
        cal,
        temperature,
        RunControl {
            progress: &|_, _, _| progress(0),
            ..control
        },
    )?;
    let blank = || Array2::from_elem(shape, f64::NAN);
    let mut out = TemperatureMap {
        whole,
        sample_k: blank(),
        counting_error_k: blank(),
        scatter_error_k: blank(),
        status,
        complete: false,
        spread_between_squares_k: None,
        rms_counting_error_k: None,
        ratio: None,
    };
    let instrument = calibration::load(cal.report.calibration.clone())?;
    let settings = cal.settings(temperature);
    let inputs = run::Inputs::new(&run.data, &cal.isotopes, &settings, Some(&instrument))?;
    let config = counts::config(&inputs)?;
    let edges = Arc::from(run.data.axis.values.as_slice());
    let excluded = Arc::from(inputs.excluded);
    let ([sample, open], exposure) = paired(&pair.data)?;
    let mut workers = run::parallel_control(&settings, &|_, _, _| false);
    workers.stop = control.stop;
    let mut done = 0;
    workers.visit_pixels(
        total,
        progress,
        |i, _: &mut (), local| -> std::result::Result<_, AnalysisError> {
            let (y, x) = cells[i];
            let pixels = (y * side..(y + 1) * side)
                .flat_map(|row| (x * side..(x + 1) * side).map(move |col| (row, col)))
                .collect::<Vec<_>>();
            let pool = |cube: &Array3<f64>| {
                pool_counts_masked(cube.slice(s![run.bins.clone(), .., ..]), &pixels, &excluded)
            };
            let data = CountsData {
                bin_edges_us: Arc::clone(&edges),
                excluded: Some(Arc::clone(&excluded)),
                exposure_ratio: exposure.ratio(),
                sample: pool(sample)?,
                open: pool(open)?,
                background: project(&pixels).map(|v| Some(v.into())),
            };
            let fit = fit_counts_with_control(&data, &instrument, &config, local)
                .map_err(counts::error)?;
            square(cal, fit)
        },
        |i, result| {
            let p = cells[i];
            done += 1;
            out.status[p] = match result {
                Ok((sample, counting, scatter)) => {
                    out.sample_k[p] = sample;
                    out.counting_error_k[p] = counting;
                    out.scatter_error_k[p] = scatter;
                    "stationary".into()
                }
                Err(e) => e.explanation(),
            };
        },
    );
    out.complete = done == total;
    if out.complete {
        progress(total);
    }
    out.summarize();
    Ok(out)
}
