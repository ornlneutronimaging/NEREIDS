//! Resonance thermometry from raw runs: a foil's pooled counts, the instrument's calibration and a temperature.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::{Array2, Array3, ArrayView2};
use nereids_core::types::Isotope;
use nereids_endf::parser::parse_endf_file2;
use nereids_endf::resonance::ResonanceData;
use nereids_endf::retrieval::{EndfLibrary, EndfRetrievalError, EndfRetriever, mat_number};
use nereids_io::error::IoError;
use nereids_io::fits_stack::{FitsRun, fits_run_chunks, load_fits_run};
use nereids_io::pixels::{HOT_PIXEL_K_MAD, detect_bad_pixels};
use nereids_io::runlog::{RunLog, read_run_log};
use nereids_pipeline::error::PipelineError;
use nereids_pipeline::live::Shutter;
use nereids_pipeline::thermometry::calibration::{
    self, DENSITY_SD, FlightPathRule, FoilCalibration, Progress, READ_UPPER_ENERGY_EV, Rules,
    UPPER_ENERGY_EV,
};
use nereids_pipeline::thermometry::foil;
use nereids_pipeline::thermometry::pool::{self, Pooled, Run};
use nereids_pipeline::thermometry::reading::{
    self, Evaluation, HeldInstrument, InstrumentCovariance, Nearby, PULL_WARNING, Reading,
};
use nereids_pipeline::thermometry::region::{self, DEFAULT_TOLERANCE, FoilRegion};
use nereids_pipeline::thermometry::runs::{self, Loaded, NoMean};

/// A raw frame-mode run on disk.
#[derive(Debug, Clone, PartialEq)]
pub struct RawRun {
    /// The folder of the run's frames.
    pub frames: PathBuf,
    /// The NeXus file that holds the run's logs.
    pub log: PathBuf,
}

/// What a beamline names its logs, and where its flight path starts.
#[derive(Debug, Clone, PartialEq)]
pub struct Beamline {
    /// SNS accelerator pulse period, s.
    pub pulse_period_s: f64,
    /// Name of the proton-charge log, one entry per accelerator pulse.
    pub charge_log: String,
    /// Name of the camera acquisition-state log.
    pub acquisition_state_log: String,
    /// Name of the camera acquisition-counter log.
    pub acquisition_counter_log: String,
    /// DASlogs name of the camera's triggers per acquisition setting, or `None` when run files omit it.
    pub acquisition_triggers_log: Option<String>,
    /// Names of the foil thermocouples' logs; fewer than two give the reference temperature no sd.
    pub foil_thermocouples: Vec<String>,
    /// Start of the fitted flight path in m, where a calibration's options give none.
    pub flight_path_m: f64,
}

impl Beamline {
    /// VENUS at the SNS, with the four foil thermocouples of its furnace.
    pub fn venus() -> Self {
        Self {
            pulse_period_s: 1.0 / 60.0,
            charge_log: "proton_charge".into(),
            acquisition_state_log: "BL10:Det:PIXELMAN:ACQ:ACTIVE".into(),
            acquisition_counter_log: "BL10:Det:PIXELMAN:ACQ:NUM".into(),
            acquisition_triggers_log: None,
            foil_thermocouples: (0..4)
                .map(|i| format!("BL10:CS:GenIO2:E1262:TC{i}User"))
                .collect(),
            flight_path_m: 25.0,
        }
    }
}

/// Where the workflow reads a run's logs and frames and an isotope's evaluation.
pub trait Source: Sync {
    /// The log `pv` of the NeXus file `log`.
    fn run_log(&self, log: &Path, pv: &str) -> Result<RunLog, IoError>;
    /// The chunks of the frame folder `frames`, sorted as text.
    fn chunks(&self, frames: &Path) -> Result<Vec<String>, IoError>;
    /// The first chunk of the frame folder `frames`.
    fn frames(&self, frames: &Path) -> Result<FitsRun, IoError>;
    /// The text of the evaluation file of `isotope`, material `mat`, in `library`.
    fn endf_file(
        &self,
        isotope: &Isotope,
        library: EndfLibrary,
        mat: u32,
    ) -> Result<String, EndfRetrievalError>;
    /// Where that evaluation file is kept, for a message.
    fn endf_cache_path(&self, isotope: &Isotope, library: EndfLibrary) -> PathBuf;
}

/// The files on disk and the ENDF cache, downloading an evaluation the cache lacks.
#[derive(Debug, Clone, Copy, Default)]
pub struct Files;

impl Source for Files {
    fn run_log(&self, log: &Path, pv: &str) -> Result<RunLog, IoError> {
        read_run_log(log, pv)
    }

    fn chunks(&self, frames: &Path) -> Result<Vec<String>, IoError> {
        fits_run_chunks(frames)
    }

    fn frames(&self, frames: &Path) -> Result<FitsRun, IoError> {
        load_fits_run(frames, None)
    }

    fn endf_file(
        &self,
        isotope: &Isotope,
        library: EndfLibrary,
        mat: u32,
    ) -> Result<String, EndfRetrievalError> {
        let (_, text) = EndfRetriever::new().get_endf_file(isotope, library, mat)?;
        Ok(text)
    }

    fn endf_cache_path(&self, isotope: &Isotope, library: EndfLibrary) -> PathBuf {
        EndfRetriever::new().cache_file_path(isotope, library)
    }
}

/// Why an isotope's evaluation could not be had.
#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    /// The library names no material for the isotope.
    #[error("MAT number not found for Z={z} A={a}; provide mat= explicitly")]
    NoMaterial {
        /// The isotope's atomic number.
        z: u32,
        /// The isotope's mass number.
        a: u32,
    },
    /// The file could not be read or downloaded.
    #[error("{source}")]
    Retrieval {
        /// Where the file is kept.
        cache_path: PathBuf,
        /// The retrieval's error.
        source: EndfRetrievalError,
    },
    /// The file's resonance data could not be parsed.
    #[error("ENDF parse error: {0}")]
    Parse(String),
    /// The file holds another isotope's data.
    #[error(
        "ENDF data mismatch: requested Z={} A={} but file contains Z={} A={}",
        requested.0, requested.1, found.0, found.1
    )]
    Mismatch {
        /// Atomic and mass number of the isotope the caller named.
        requested: (u32, u32),
        /// Atomic and mass number the file holds.
        found: (u32, u32),
    },
}

/// Why a raw-run workflow did not finish.
#[derive(Debug, thiserror::Error)]
pub enum WorkflowError {
    /// A log could not be read.
    #[error("the exposure cannot be placed in {log}: cannot read {pv}: {source}")]
    Log {
        /// The NeXus file.
        log: PathBuf,
        /// The log's name.
        pv: String,
        /// The reader's error.
        source: IoError,
    },
    /// A run's frames or chunks could not be read.
    #[error("{source}")]
    Frames {
        /// The frame folder.
        frames: PathBuf,
        /// The reader's error.
        source: IoError,
    },
    /// The pair's bad pixels could not be found.
    #[error("{0}")]
    BadPixels(IoError),
    /// A foil thermocouple's log could not be read, and no sd was given for the reference temperature.
    #[error("{log} has no foil thermocouple log {pv}; pass temperature_sd_k")]
    NoThermocouple {
        /// The NeXus file.
        log: String,
        /// The thermocouple's log.
        pv: String,
        /// The reader's error.
        source: IoError,
    },
    /// Fewer than two foil thermocouple logs were named, so they give the reference temperature no sd.
    #[error(
        "the reference temperature's sd needs two foil thermocouple logs or more, got {0}; pass temperature_sd_k"
    )]
    FewThermocouples(usize),
    /// A foil thermocouple's log gives no mean over its run.
    #[error("{}", no_mean(log, why))]
    NoMean {
        /// The log as a message names it.
        log: String,
        /// What the log lacks.
        why: NoMean,
    },
    /// A foil thermocouple's mean over its run lies outside the range of every thermocouple type.
    #[error(
        "the log {log} reads {mean_c} °C over the run, outside the {} to {} °C that any \
         thermocouple reads, so it holds no reading; {OTHER_WAY}",
        THERMOCOUPLE_RANGE_C.0, THERMOCOUPLE_RANGE_C.1
    )]
    NoReading {
        /// The log as a message names it.
        log: String,
        /// The log's mean over the run in °C.
        mean_c: f64,
    },
    /// The foil thermocouples' mean disagrees with the reference temperature given.
    #[error(
        "the foil thermocouples of {log} read {level_k:.2} K over the run and the given reference \
         temperature is {given_k} K, more than their tolerance of {tolerance_k:.2} K apart; give \
         the temperature they read, or {OTHER_WAY}"
    )]
    Disagreeing {
        /// The NeXus file.
        log: String,
        /// The mean of the thermocouples' means over the run, in K.
        level_k: f64,
        /// The reference temperature given, in K.
        given_k: f64,
        /// The larger of a thermocouple's tolerance at that mean and the means' sd, in K.
        tolerance_k: f64,
    },
    /// An isotope's evaluation could not be had.
    #[error(transparent)]
    Fetch(#[from] FetchError),
    /// A rule of the pipeline refused what was read or given.
    #[error("{}", bare(.0))]
    Refused(PipelineError),
    /// The energy grid of the reading's window was refused.
    #[error("{0}")]
    Grid(PipelineError),
    /// The cancel flag was set.
    #[error("the workflow was cancelled")]
    Cancelled,
}

fn no_mean(log: &str, why: &NoMean) -> String {
    let advice = match why {
        NoMean::Late(_) => "; pass temperature_sd_k",
        _ => "",
    };
    why.text(log) + advice
}

/// A refusal's own text, without the name of its kind.
fn bare(error: &PipelineError) -> String {
    match error {
        PipelineError::InvalidParameter(text) | PipelineError::ShapeMismatch(text) => text.clone(),
        other => other.to_string(),
    }
}

impl From<PipelineError> for WorkflowError {
    fn from(error: PipelineError) -> Self {
        match error {
            PipelineError::Cancelled => Self::Cancelled,
            other => Self::Refused(other),
        }
    }
}

/// A step of a raw-run workflow.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// A run's charge log and frames are read.
    Loading(PathBuf),
    /// The pixels behind the foil are found.
    FindingRegion,
    /// The region's counts are pooled.
    Pooling,
    /// An isotope's evaluation is read from the cache or downloaded.
    Fetching(String),
    /// A step of the calibration; its report of a trial's reading follows that reading.
    Calibration(Progress),
    /// The sample is read with the instrument held.
    Reading,
}

/// How a caller follows a workflow and stops it.
#[derive(Clone, Copy, Default)]
pub struct Hooks<'a> {
    /// Called at each step; `None` for no report.
    pub progress: Option<&'a (dyn Fn(Step) + Sync)>,
    /// Checked at each step, before its report and after it; `None` for a workflow that runs to its end.
    pub cancel: Option<&'a AtomicBool>,
    /// Called with each note when it is made; `None` leaves the notes to the result.
    pub note: Option<&'a (dyn Fn(&Note) + Sync)>,
}

impl Hooks<'_> {
    /// Reports `step` unless the workflow is cancelled, and refuses to do its work once it is.
    fn step(&self, step: Step) -> Result<(), WorkflowError> {
        self.cancelled()?;
        if let Some(report) = self.progress {
            report(step);
        }
        self.cancelled()
    }

    /// Gives `note` to the caller, then refuses to go on once the workflow is cancelled.
    fn noted(&self, note: &Note) -> Result<(), WorkflowError> {
        if let Some(tell) = self.note {
            tell(note);
        }
        self.cancelled()
    }

    // The caller's other thread may set the flag during a step's work; a report or a note may set it too.
    fn cancelled(&self) -> Result<(), WorkflowError> {
        if self.cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(WorkflowError::Cancelled);
        }
        Ok(())
    }
}

/// Something a caller may want to tell its user, which stops nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum Note {
    /// Other chunks of a run's folder hold the same frames as the chunk loaded.
    DuplicateChunks {
        /// The frame folder.
        frames: String,
        /// The chunk loaded.
        chunk: String,
        /// The chunks that equal it.
        duplicates: Vec<String>,
    },
    /// Bounds on pulses and charge when individual triggers cannot be placed.
    UnplacedBeamEntries(String),
    /// Ranges of an isotope's evaluation that are parsed and not evaluated.
    UnevaluatedRanges {
        /// Atomic number.
        z: u32,
        /// Mass number.
        a: u32,
        /// How many resonance ranges the evaluation holds.
        ranges: usize,
        /// Each range left out, described.
        left_out: Vec<String>,
    },
    /// A reading's fitted density lies more than the core's `PULL_WARNING` prior sd from its prior's centre.
    PulledDensity {
        /// The isotope, as the foil names it.
        isotope: String,
        /// The fitted density less the prior's centre, in prior sd.
        pull: f64,
    },
}

/// The pooled counts of a raw pair.
#[derive(Debug, Clone)]
pub struct Pooling {
    /// The region's counts with their live fractions.
    pub pooled: Pooled,
    /// The region found; `None` where the caller gave one.
    pub region: Option<FoilRegion>,
    /// What the loads noted.
    pub notes: Vec<Note>,
}

fn text(path: &Path) -> String {
    path.display().to_string()
}

struct LoadedRun {
    counts: Array3<f64>,
    edges_us: Vec<f64>,
    shutters: Vec<Shutter>,
    charge: f64,
    chunk: String,
}

impl LoadedRun {
    fn shape(&self) -> [usize; 3] {
        let (bins, rows, columns) = self.counts.dim();
        [bins, rows, columns]
    }

    fn loaded<'a>(&'a self, shape: &'a [usize]) -> Loaded<'a> {
        Loaded {
            shape,
            time_edges_us: &self.edges_us,
            charge: self.charge,
        }
    }

    fn run(&self) -> Run<'_> {
        Run {
            counts: self.counts.view(),
            shutters: &self.shutters,
        }
    }
}

fn timed(record: &RunLog) -> runs::TimedLog<'_> {
    runs::TimedLog {
        times: &record.times,
        values: &record.values,
        dropped: record.n_dropped_corrupt,
    }
}

/// Reads the beam and camera logs and returns the exposure rule for the run's FITS shutters.
///
/// # Errors
/// Returns a log error if any record cannot be read, or a refusal if the exposure cannot be placed.
pub fn read_exposure(
    source: &dyn Source,
    run: &RawRun,
    beamline: &Beamline,
) -> Result<
    impl FnOnce(&[nereids_io::fits_stack::Shutter]) -> Result<runs::Exposure, WorkflowError> + use<>,
    WorkflowError,
> {
    let read = |pv: &str| {
        source
            .run_log(&run.log, pv)
            .map_err(|source| WorkflowError::Log {
                log: run.log.clone(),
                pv: pv.to_owned(),
                source,
            })
    };
    let log = text(&run.log);
    let frames = text(&run.frames);
    let record = read(&beamline.charge_log)?;
    let charge = runs::ChargeLog::new(&log, record.times, record.values, record.n_dropped_corrupt)?;
    let state = read(&beamline.acquisition_state_log)?;
    let counter = read(&beamline.acquisition_counter_log)?;
    let acquisition_triggers = beamline
        .acquisition_triggers_log
        .as_deref()
        .map(read)
        .transpose()?;
    let pulse_period_s = beamline.pulse_period_s;
    Ok(move |shutters: &[nereids_io::fits_stack::Shutter]| {
        let camera: Vec<_> = shutters
            .iter()
            .map(|s| Shutter {
                start_us: s.start_us,
                end_us: s.end_us,
                triggers: s.triggers,
            })
            .collect();
        Ok(runs::place_exposure(
            &log,
            &frames,
            &charge,
            timed(&state),
            timed(&counter),
            &camera,
            pulse_period_s,
            acquisition_triggers.as_ref().map(timed),
        )?)
    })
}

fn load(
    source: &dyn Source,
    run: &RawRun,
    beamline: &Beamline,
    hooks: Hooks<'_>,
    notes: &mut Vec<Note>,
) -> Result<LoadedRun, WorkflowError> {
    hooks.step(Step::Loading(run.frames.clone()))?;
    let (log, frames) = (text(&run.log), text(&run.frames));
    let place = read_exposure(source, run, beamline)?;
    let unread = |source| WorkflowError::Frames {
        frames: run.frames.clone(),
        source,
    };
    // The listing gives a folder without frames its own refusal; the chunk kept is the one loaded.
    if source.chunks(&run.frames).map_err(unread)?.is_empty() {
        let refusal = format!("{frames} holds no FITS frames");
        return Err(PipelineError::InvalidParameter(refusal).into());
    }
    let fits = source.frames(&run.frames).map_err(unread)?;
    if !fits.duplicate_chunks.is_empty() {
        let note = Note::DuplicateChunks {
            frames: frames.clone(),
            chunk: fits.chunk.clone(),
            duplicates: fits.duplicate_chunks.clone(),
        };
        hooks.noted(&note)?;
        notes.push(note);
    }
    let exposure = place(&fits.shutters)?;
    if let Some(message) = exposure.ambiguity(&log, &frames) {
        let note = Note::UnplacedBeamEntries(message);
        hooks.noted(&note)?;
        notes.push(note);
    }
    Ok(LoadedRun {
        counts: fits.counts,
        edges_us: fits.edges_us,
        shutters: exposure.shutters,
        charge: exposure.charge,
        chunk: fits.chunk,
    })
}

/// Pools the counts of the pixels behind the foil in a raw sample and open-beam pair.
///
/// The camera logs place the run's exposure within its charge log. A run's load, of
/// its log and its frames, has no cancel check inside.
///
/// # Arguments
/// * `source` — Where the logs and frames are read.
/// * `sample`, `open` — The two runs.
/// * `region` — The pixels to pool, in (row, column); `None` finds them from the pair.
/// * `beamline` — Names of the beam and camera logs.
/// * `hooks` — Progress, cancel and notes.
///
/// # Errors
/// [`WorkflowError::Log`] or [`WorkflowError::Frames`] if a file cannot be read;
/// [`WorkflowError::BadPixels`] if the pair's bad pixels cannot be found;
/// [`WorkflowError::Refused`] if a charge log, the pair, the region or the pooling is refused;
/// [`WorkflowError::Cancelled`] once the cancel flag is set.
pub fn pool(
    source: &dyn Source,
    sample: &RawRun,
    open: &RawRun,
    region: Option<ArrayView2<'_, bool>>,
    beamline: &Beamline,
    hooks: Hooks<'_>,
) -> Result<Pooling, WorkflowError> {
    let mut notes = Vec::new();
    let sample = load(source, sample, beamline, hooks, &mut notes)?;
    let open = load(source, open, beamline, hooks, &mut notes)?;
    let (sample_shape, open_shape) = (sample.shape(), open.shape());
    let charge_ratio = runs::charge_ratio(sample.loaded(&sample_shape), open.loaded(&open_shape))?;
    let bad = detect_bad_pixels(&sample.counts, Some(&open.counts), Some(HOT_PIXEL_K_MAD))
        .map_err(WorkflowError::BadPixels)?;
    let pooled = |mask: ArrayView2<'_, bool>| {
        pool::pool(
            sample.run(),
            open.run(),
            &sample.edges_us,
            charge_ratio,
            bad.view(),
            mask,
            Some((sample.chunk.clone(), open.chunk.clone())),
        )
    };
    let (pooled, region) = match region {
        Some(mask) => {
            hooks.step(Step::Pooling)?;
            (pooled(mask)?, None)
        }
        None => {
            hooks.step(Step::FindingRegion)?;
            let found = region::foil_region(
                sample.counts.view(),
                open.counts.view(),
                charge_ratio,
                Some(bad.view()),
                DEFAULT_TOLERANCE,
            )?;
            hooks.step(Step::Pooling)?;
            (pooled(found.pixels.view())?, Some(found))
        }
    };
    Ok(Pooling {
        pooled,
        region,
        notes,
    })
}

/// 0 °C in K.
const CELSIUS_ZERO_K: f64 = 273.15;

/// The span in °C outside which no thermocouple type reads.
const THERMOCOUPLE_RANGE_C: (f64, f64) = (-270.0, 2500.0);

/// What a refusal of the thermocouples tells a caller whose reference temperature has another source.
const OTHER_WAY: &str =
    "pass temperature_sd_k if the reference temperature was measured another way";

/// The tolerance in K of a thermocouple that reads `celsius` °C: 2.5 or 0.75 % of the reading, whichever is greater.
///
/// The sensors are assumed to be type K of tolerance class 2.
fn thermocouple_tolerance_k(celsius: f64) -> f64 {
    (0.0075 * celsius.abs()).max(2.5)
}

/// The sd, n − 1 weighted, of the time-weighted means over a run of the two or more logs `pvs`,
/// once their mean is checked against the reference temperature.
///
/// The logs are in °C. Their mean must lie within `temperature_k` ± the larger of 2.5 K, 0.75 %
/// of that mean in °C, and the means' sd.
///
/// # Errors
/// [`WorkflowError::FewThermocouples`] for fewer than two logs, before one is read;
/// [`WorkflowError::NoThermocouple`] if a log cannot be read; [`WorkflowError::NoMean`] if one
/// gives no mean over its run; [`WorkflowError::NoReading`] if a mean lies outside −270 to
/// 2500 °C; [`WorkflowError::Disagreeing`] if the logs' mean and
/// `temperature_k` are farther apart than the tolerance, or `temperature_k` is not a number.
pub fn thermocouple_sd(
    source: &dyn Source,
    log: &Path,
    pvs: &[String],
    temperature_k: f64,
) -> Result<f64, WorkflowError> {
    if pvs.len() < 2 {
        return Err(WorkflowError::FewThermocouples(pvs.len()));
    }
    let mut means = Vec::with_capacity(pvs.len());
    for pv in pvs {
        let record = (source.run_log(log, pv)).map_err(|source| WorkflowError::NoThermocouple {
            log: text(log),
            pv: pv.clone(),
            source,
        })?;
        let named = || format!("{pv} of {}", text(log));
        let mean = runs::run_mean(
            &record.times,
            &record.values,
            record.duration_s,
            record.n_dropped_corrupt,
        )
        .map_err(|why| WorkflowError::NoMean { log: named(), why })?;
        let (low, high) = THERMOCOUPLE_RANGE_C;
        if !(low..=high).contains(&mean) {
            return Err(WorkflowError::NoReading {
                log: named(),
                mean_c: mean,
            });
        }
        means.push(mean);
    }
    let spread = runs::spread(&means);
    let level_c = means.iter().sum::<f64>() / means.len() as f64;
    let level_k = level_c + CELSIUS_ZERO_K;
    let tolerance_k = thermocouple_tolerance_k(level_c).max(spread);
    // A given temperature that is not a number is refused too.
    let gap_k = (level_k - temperature_k).abs();
    if gap_k.is_nan() || gap_k > tolerance_k {
        return Err(WorkflowError::Disagreeing {
            log: text(log),
            level_k,
            given_k: temperature_k,
            tolerance_k,
        });
    }
    Ok(spread)
}

fn endf_text(
    source: &dyn Source,
    isotope: &Isotope,
    library: EndfLibrary,
) -> Result<String, FetchError> {
    let (z, a) = (isotope.z(), isotope.a());
    let mat = mat_number(isotope, library).ok_or(FetchError::NoMaterial { z, a })?;
    (source.endf_file(isotope, library, mat)).map_err(|error| FetchError::Retrieval {
        cache_path: source.endf_cache_path(isotope, library),
        source: error,
    })
}

/// The resonance data of `isotope` in `library`.
///
/// # Errors
/// [`FetchError::NoMaterial`] if the library names no material for the isotope;
/// [`FetchError::Retrieval`] if the file cannot be read or downloaded; [`FetchError::Parse`] if
/// its resonance data cannot be parsed; [`FetchError::Mismatch`] if it holds another isotope.
pub fn resonances(
    source: &dyn Source,
    isotope: &Isotope,
    library: EndfLibrary,
) -> Result<ResonanceData, FetchError> {
    let file = endf_text(source, isotope, library)?;
    let data = parse_endf_file2(&file).map_err(|error| FetchError::Parse(error.to_string()))?;
    if data.isotope != *isotope {
        return Err(FetchError::Mismatch {
            requested: (isotope.z(), isotope.a()),
            found: (data.isotope.z(), data.isotope.a()),
        });
    }
    Ok(data)
}

/// The choices of a calibration on raw runs.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrateOptions {
    /// The pixels behind the foil alone; `None` finds them from the pair.
    pub region: Option<Array2<bool>>,
    /// Start of the fitted flight path in m, which also places the window; `None` takes the beamline's.
    pub flight_path_m: Option<f64>,
    /// How the calibrated flight path is set.
    pub rule: FlightPathRule,
    /// The sd of the reference temperature in K; `None` reads the foil thermocouples under the zero-gap rule and is 0 under the fitted one.
    pub temperature_sd_k: Option<f64>,
    /// The library of the resonance data.
    pub library: EndfLibrary,
}

impl Default for CalibrateOptions {
    /// The zero-gap rule on JENDL-5, starting at the beamline's flight path, with the region found.
    fn default() -> Self {
        Self {
            region: None,
            flight_path_m: None,
            rule: FlightPathRule::ZeroGap,
            temperature_sd_k: None,
            library: EndfLibrary::Jendl5,
        }
    }
}

/// A calibration made on raw runs.
#[derive(Debug, Clone)]
pub struct Calibrated {
    /// The calibration, usable or not.
    pub calibration: FoilCalibration,
    /// What the loads and the fetches noted.
    pub notes: Vec<Note>,
}

/// Calibrates the instrument on a raw reference pair of a foil of known temperature.
///
/// The rules, the foil and the flight path's start are checked before a file is read. Where the
/// foil thermocouples give the reference sd, their mean must agree with `temperature_k`, before
/// the pair is read. A run's load has no cancel check inside, and no fit has one.
///
/// # Arguments
/// * `source` — Where logs, frames and evaluations are read.
/// * `reference`, `open` — The reference run and its open-beam run.
/// * `material` — Element symbol of the foil.
/// * `thickness_mm` — Foil thickness in mm.
/// * `temperature_k` — The foil's temperature in K.
/// * `options` — The region, the flight path's start and rule, the reference sd and the library.
/// * `beamline` — The names of the charge log, the camera logs and the foil thermocouples' logs, and the flight path's start where `options` give none.
/// * `hooks` — Progress, cancel and notes.
///
/// # Errors
/// [`WorkflowError::Refused`] if the rules, the foil, the flight path's start or the
/// calibration's fits are refused; [`WorkflowError::Fetch`] if an isotope's evaluation cannot be
/// had; [`WorkflowError::Cancelled`] once the cancel flag is set.
///
/// Where the reference temperature's sd is read from the thermocouples, each error of
/// [`thermocouple_sd`]. From the pair, [`WorkflowError::Log`], [`WorkflowError::Frames`] and
/// [`WorkflowError::BadPixels`], as [`pool()`] gives them.
#[allow(clippy::too_many_arguments)]
pub fn calibrate(
    source: &dyn Source,
    reference: &RawRun,
    open: &RawRun,
    material: &str,
    thickness_mm: f64,
    temperature_k: f64,
    options: &CalibrateOptions,
    beamline: &Beamline,
    hooks: Hooks<'_>,
) -> Result<Calibrated, WorkflowError> {
    let start_m = options.flight_path_m.unwrap_or(beamline.flight_path_m);
    let rules = |temperature_sd_k| Rules {
        flight_path_m: start_m,
        upper_energy_ev: UPPER_ENERGY_EV,
        read_upper_energy_ev: READ_UPPER_ENERGY_EV,
        density_sd: DENSITY_SD,
        flight_path_rule: options.rule,
        temperature_sd_k,
        search_start_m: None,
    };
    if let Some(given) = options.temperature_sd_k {
        rules(given).check()?;
    }
    let plan = foil::plan(material, thickness_mm)?;
    // The fit window refuses such a start in these words, once the runs are pooled.
    if !(start_m.is_finite() && start_m > 0.0) {
        let refusal = format!("flight_path_m must be positive and finite, got {start_m}");
        return Err(PipelineError::InvalidParameter(refusal).into());
    }
    let temperature_sd_k = match (options.temperature_sd_k, options.rule) {
        (Some(given), _) => given,
        (None, FlightPathRule::ZeroGap) => {
            // These logs are read before the first step's report.
            hooks.cancelled()?;
            let pvs = &beamline.foil_thermocouples;
            thermocouple_sd(source, &reference.log, pvs, temperature_k)?
        }
        (None, FlightPathRule::Fitted) => 0.0,
    };
    let rules = rules(temperature_sd_k);
    rules.check()?;
    let region = options.region.as_ref().map(|mask| mask.view());
    let Pooling {
        pooled,
        region,
        mut notes,
    } = pool(source, reference, open, region, beamline, hooks)?;
    let mut data = Vec::with_capacity(plan.isotopes.len());
    for (isotope, name, _) in &plan.isotopes {
        hooks.step(Step::Fetching(name.clone()))?;
        let found = resonances(source, isotope, options.library)?;
        let left_out: Vec<String> = (found.unevaluated_ranges().iter())
            .map(|range| range.skip_description())
            .collect();
        if !left_out.is_empty() {
            let note = Note::UnevaluatedRanges {
                z: isotope.z(),
                a: isotope.a(),
                ranges: found.ranges.len(),
                left_out,
            };
            hooks.noted(&note)?;
            notes.push(note);
        }
        data.push(found);
    }
    let foil = plan.with_data(data)?;
    let report = |step: Progress| {
        if let Some(report) = hooks.progress {
            report(Step::Calibration(step));
        }
    };
    let calibration = calibration::calibrate_pooled(
        &pooled,
        &foil,
        options.library,
        temperature_k,
        &rules,
        region,
        Some(&report),
        hooks.cancel,
    )?;
    Ok(Calibrated { calibration, notes })
}

/// What a reading holds of a calibration.
#[derive(Debug, Clone)]
pub struct Held {
    /// The calibrated instrument and its foil.
    pub instrument: HeldInstrument,
    /// The calibration fit's instrument covariance; `None` for none.
    pub covariance: Option<InstrumentCovariance>,
    /// The instrument of the calibration at a nearby flight path, with the flight path's sd; `None` for none.
    pub nearby: Option<Nearby>,
    /// The pixels the calibration pooled, where it found them.
    pub region: Option<Array2<bool>>,
}

impl Held {
    /// What a reading holds of `calibration`.
    pub fn of(calibration: &FoilCalibration) -> Self {
        let covariance = (calibration.instrument_covariance.as_ref())
            .filter(|_| !calibration.instrument_names.is_empty())
            .map(|matrix| InstrumentCovariance {
                names: calibration.instrument_names.clone(),
                covariance: matrix.data.clone(),
            });
        let nearby = (calibration.nearby.as_deref())
            .zip(calibration.sd_of("flight_path_m"))
            .map(|(there, flight_path_sd_m)| Nearby {
                instrument: there.values.instrument,
                unusable: (!there.usable).then(|| there.unusable()),
                flight_path_sd_m,
            });
        Self {
            instrument: calibration.held(),
            covariance,
            nearby,
            region: calibration
                .region
                .as_ref()
                .map(|found| found.pixels.clone()),
        }
    }
}

/// A temperature read from raw runs.
#[derive(Debug, Clone)]
pub struct Read {
    /// The temperature and its sd, the fit's convergence, bounds, pulls and deviance, and the region found with its shift.
    pub reading: Reading,
    /// What the loads and the reading noted.
    pub notes: Vec<Note>,
}

/// Reads the foil's temperature from a raw sample pair with the calibrated instrument held.
///
/// A calibration that does not fix the instrument is refused before a file is read. A pulled
/// density is noted before the reads for the sd's other shares. A run's load has no cancel
/// check inside, and no fit has one.
///
/// # Arguments
/// * `source` — Where logs, frames and evaluations are read.
/// * `held` — What the reading holds of a usable calibration of the same instrument and foil.
/// * `sample`, `open` — The sample run and its open-beam run.
/// * `region` — The pixels behind the foil alone; `None` finds them from the pair.
/// * `beamline` — Names of the beam and camera logs.
/// * `hooks` — Progress, cancel and notes.
///
/// # Errors
/// [`WorkflowError::Refused`] if the calibration, the window or a fit is refused;
/// [`WorkflowError::Grid`] if the window's energy grid is refused before the fit;
/// [`WorkflowError::Fetch`] if an evaluation the library names cannot be read;
/// [`WorkflowError::Cancelled`] once the cancel flag is set.
///
/// From the pair, [`WorkflowError::Log`], [`WorkflowError::Frames`] and
/// [`WorkflowError::BadPixels`], as [`pool()`] gives them.
pub fn read_temperature(
    source: &dyn Source,
    held: &Held,
    sample: &RawRun,
    open: &RawRun,
    region: Option<ArrayView2<'_, bool>>,
    beamline: &Beamline,
    hooks: Hooks<'_>,
) -> Result<Read, WorkflowError> {
    reading::fixed(&held.instrument)?;
    let pooling = pool(source, sample, open, region, beamline, hooks)?;
    let (pooled, instrument) = (&pooling.pooled, &held.instrument);
    reading::window(
        pooled,
        instrument.read_upper_energy_ev,
        instrument.window_flight_path_m,
    )?;
    reading::readable(instrument, pooled).map_err(WorkflowError::Grid)?;
    let mut evaluations = Vec::with_capacity(held.instrument.isotopes.len());
    for isotope in &held.instrument.isotopes {
        hooks.step(Step::Fetching(isotope.name.clone()))?;
        let of = &isotope.data.isotope;
        evaluations.push(match endf_text(source, of, held.instrument.library) {
            Ok(file) => Evaluation::Text(file),
            Err(none @ FetchError::NoMaterial { .. }) => Evaluation::Unreadable(none.to_string()),
            Err(other) => return Err(other.into()),
        });
    }
    hooks.step(Step::Reading)?;
    let pulled = Mutex::new(Vec::new());
    let central = |central: &Reading| {
        for (isotope, pull) in held.instrument.isotopes.iter().zip(&central.density_pulls) {
            if pull.abs() > PULL_WARNING {
                let note = Note::PulledDensity {
                    isotope: isotope.name.clone(),
                    pull: *pull,
                };
                let heard = hooks.noted(&note);
                if let Ok(mut pulled) = pulled.lock() {
                    pulled.push(note);
                }
                heard.map_err(|_| PipelineError::Cancelled)?;
            }
        }
        Ok(())
    };
    let region_shift = (pooling.region.as_ref())
        .zip(held.region.as_ref())
        .map(|(found, calibrated)| runs::region_shift(found.pixels.view(), calibrated.view()))
        .transpose()?;
    let mut reading = reading::read_pooled(
        &held.instrument,
        &pooling.pooled,
        &evaluations,
        held.covariance.as_ref(),
        held.nearby.as_ref(),
        Some(&central),
    )?;
    reading.region_shift = region_shift;
    reading.region = pooling.region;
    let mut notes = pooling.notes;
    notes.extend(pulled.into_inner().unwrap_or_default());
    Ok(Read { reading, notes })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use nereids_pipeline::thermometry::reading::Instrument;

    use super::*;

    /// Logs, runs and an evaluation held in memory, with each read noted in order.
    #[derive(Default)]
    struct Prepared {
        logs: HashMap<(String, String), RunLog>,
        runs: HashMap<String, (Vec<String>, FitsRun)>,
        evaluation: Option<String>,
        seen: Mutex<Vec<String>>,
        /// A read during which the flag is set, as a caller's other thread would set it.
        stop_during: Option<(String, Arc<AtomicBool>)>,
    }

    impl Prepared {
        fn note(&self, read: String) {
            if let Some((_, cancel)) = self.stop_during.as_ref().filter(|(at, _)| *at == read) {
                cancel.store(true, Ordering::Relaxed);
            }
            self.seen.lock().unwrap().push(read);
        }

        fn seen(&self) -> Vec<String> {
            std::mem::take(&mut *self.seen.lock().unwrap())
        }

        fn log(&mut self, file: &str, pv: &str, times: &[f64], values: &[f64]) {
            let log = RunLog {
                times: times.to_vec(),
                values: values.to_vec(),
                duration_s: 10.0,
                offset_iso: None,
                n_dropped_corrupt: 0,
            };
            self.logs.insert((file.into(), pv.into()), log);
        }

        fn charge(&mut self, file: &str, values: &[f64]) {
            let times: Vec<f64> = (0..values.len()).map(|k| k as f64 / 60.0).collect();
            self.log(file, "proton_charge", &times, values);
            let venus = Beamline::venus();
            self.log(file, &venus.acquisition_state_log, &[0.0], &[1.0]);
            self.log(file, &venus.acquisition_counter_log, &[1.0], &[1.0]);
        }

        fn run(&mut self, frames: &str, counts: Array3<f64>, triggers: f64, chunks: &[&str]) {
            self.run_on(frames, counts, (100.0, 10.0), triggers, chunks);
        }

        /// A run whose bins start at `first_us` and are `width_us` wide.
        fn run_on(
            &mut self,
            frames: &str,
            counts: Array3<f64>,
            (first_us, width_us): (f64, f64),
            triggers: f64,
            chunks: &[&str],
        ) {
            let bins = counts.dim().0;
            let fits = FitsRun {
                counts,
                edges_us: (0..=bins).map(|k| first_us + width_us * k as f64).collect(),
                shutters: vec![nereids_io::fits_stack::Shutter {
                    start_us: first_us,
                    end_us: first_us + width_us * bins as f64,
                    triggers,
                }],
                chunk: chunks.first().copied().unwrap_or("114").to_string(),
                duplicate_chunks: chunks.iter().skip(1).map(|c| c.to_string()).collect(),
            };
            let chunks = chunks.iter().map(|c| c.to_string()).collect();
            self.runs.insert(frames.into(), (chunks, fits));
        }
    }

    impl Source for Prepared {
        fn run_log(&self, log: &Path, pv: &str) -> Result<RunLog, IoError> {
            self.note(format!("{pv} of {}", log.display()));
            let key = (text(log), pv.to_string());
            (self.logs.get(&key).cloned())
                .ok_or_else(|| IoError::InvalidParameter(format!("no log {pv}")))
        }

        fn chunks(&self, frames: &Path) -> Result<Vec<String>, IoError> {
            self.note(format!("chunks of {}", frames.display()));
            (self.runs.get(&text(frames)))
                .map(|(chunks, _)| chunks.clone())
                .ok_or_else(|| IoError::NotADirectory(text(frames)))
        }

        fn frames(&self, frames: &Path) -> Result<FitsRun, IoError> {
            self.note(format!("frames of {}", frames.display()));
            (self.runs.get(&text(frames)))
                .map(|(_, fits)| fits.clone())
                .ok_or_else(|| IoError::NotADirectory(text(frames)))
        }

        fn endf_file(
            &self,
            isotope: &Isotope,
            _: EndfLibrary,
            _: u32,
        ) -> Result<String, EndfRetrievalError> {
            self.note(format!("evaluation of Z={} A={}", isotope.z(), isotope.a()));
            (self.evaluation.clone())
                .ok_or_else(|| EndfRetrievalError::NetworkError("no route".into()))
        }

        fn endf_cache_path(&self, _: &Isotope, _: EndfLibrary) -> PathBuf {
            "cache/JENDL-5/Ta-181.endf".into()
        }
    }

    fn raw(name: &str) -> RawRun {
        RawRun {
            frames: name.into(),
            log: format!("{name}.nxs.h5").into(),
        }
    }

    fn said<T: std::fmt::Debug>(result: Result<T, WorkflowError>) -> String {
        match result {
            Err(error) => error.to_string(),
            Ok(found) => panic!("not refused: {found:?}"),
        }
    }

    #[test]
    fn a_raw_pair_is_read_in_order_and_what_cannot_be_pooled_is_refused() {
        let venus = Beamline::venus();
        let mut source = Prepared::default();
        let counts = || {
            Array3::from_shape_fn((4, 3, 3), |(bin, row, column)| {
                ((bin + row + column) % 3) as f64
            })
        };
        // 1100 entries, 1000 with charge, against the camera's 1000 triggers.
        let mut charge = vec![2.0; 1000];
        charge.extend([0.0; 100]);
        source.charge("sample.nxs.h5", &charge);
        source.log(
            "sample.nxs.h5",
            "BL10:Det:PIXELMAN:ACQ:ACTIVE",
            &[0.0, 1.0],
            &[0.0, 1.0],
        );
        source.charge("open.nxs.h5", &vec![1.0; 1060]);
        source.log("open.nxs.h5", &venus.acquisition_state_log, &[1.0], &[1.0]);
        source.run("sample", counts(), 1000.0, &["114", "116"]);
        source.run("open", counts(), 1000.0, &["118"]);
        let mask = Array2::from_elem((3, 3), true);
        let steps = Mutex::new(Vec::new());
        let report = |step: Step| steps.lock().unwrap().push(step);
        let told = Mutex::new(Vec::new());
        let tell = |note: &Note| {
            let reads = source.seen.lock().unwrap().len();
            told.lock().unwrap().push((note.clone(), reads));
        };
        let hooks = Hooks {
            progress: Some(&report),
            cancel: None,
            note: Some(&tell),
        };
        let (sample, open) = (raw("sample"), raw("open"));
        let pooling = pool(&source, &sample, &open, Some(mask.view()), &venus, hooks).unwrap();
        assert_eq!(pooling.pooled.charge_ratio, 1.88);
        assert_eq!(pooling.pooled.pixels, 9.0);
        assert_eq!(pooling.pooled.chunks, Some(("114".into(), "118".into())));
        assert_eq!(pooling.pooled.sample_counts.len(), 4);
        assert!(pooling.region.is_none());
        let duplicate = Note::DuplicateChunks {
            frames: "sample".into(),
            chunk: "114".into(),
            duplicates: vec!["116".into()],
        };
        let Note::UnplacedBeamEntries(message) = &pooling.notes[1] else {
            panic!("expected exposure bounds")
        };
        assert_eq!(
            message,
            "sample.nxs.h5, frames sample: 40 entries of the charge window carry no camera \
             trigger, and the logs do not say which. Up to 999 exposed pulses may be missing from \
             the charge log: 0 pulse slots inside the window have no entry. The camera's triggers \
             per acquisition are not logged, so these are worst-case bounds: one acquisition may \
             hold up to 999 triggers, and at most one may run past the last entry. The fit uses \
             940 beam pulses and the window charge; beam pulses lie in [0, 1000]; \
             the charge lies in [0, 2.06277] of the window charge."
        );
        let ambiguity = pooling.notes[1].clone();
        let open_note = |name| {
            Note::UnplacedBeamEntries(format!(
                "{name}.nxs.h5, frames {name}: Up to 999 exposed pulses may be missing from the charge \
             log: 0 pulse slots inside the window have no entry. The camera's triggers per acquisition \
             are not logged, so these are worst-case bounds: one acquisition may hold up to 999 triggers, \
             and at most one may run past the last entry. The fit uses 1000 beam pulses and the window \
             charge; beam pulses lie in [1, 1000]; the charge lies in [0.001, 1.999] of the window charge."
            ))
        };
        assert_eq!(
            pooling.notes,
            [duplicate.clone(), ambiguity.clone(), open_note("open")]
        );
        assert_eq!(
            *told.lock().unwrap(),
            [
                (duplicate.clone(), 5),
                (ambiguity.clone(), 5),
                (open_note("open"), 10)
            ]
        );
        assert_eq!(
            *steps.lock().unwrap(),
            [
                Step::Loading("sample".into()),
                Step::Loading("open".into()),
                Step::Pooling
            ]
        );
        let reads = [
            "proton_charge of sample.nxs.h5",
            "BL10:Det:PIXELMAN:ACQ:ACTIVE of sample.nxs.h5",
            "BL10:Det:PIXELMAN:ACQ:NUM of sample.nxs.h5",
            "chunks of sample",
            "frames of sample",
            "proton_charge of open.nxs.h5",
            "BL10:Det:PIXELMAN:ACQ:ACTIVE of open.nxs.h5",
            "BL10:Det:PIXELMAN:ACQ:NUM of open.nxs.h5",
            "chunks of open",
            "frames of open",
        ];
        assert_eq!(source.seen(), reads);

        let setting = "camera_triggers";
        source.log(
            "open.nxs.h5",
            setting,
            &[0.0, 1.0, 2.0],
            &[600.0, 500.0, 450.0],
        );
        let configured = Beamline {
            acquisition_triggers_log: Some(setting.into()),
            ..venus.clone()
        };
        let place = read_exposure(&source, &open, &configured).unwrap();
        let placed = place(&source.frames(&open.frames).unwrap().shutters).unwrap();
        assert_eq!(placed.acquisition_size, runs::AcquisitionSize::Setting);
        assert_eq!(placed.acquisition_max, 500.0);
        assert_eq!(placed.pulse_bounds, [500.0, 1000.0]);
        assert_eq!(placed.charge_bounds, [500.0, 1500.0]);
        source.seen();

        let pooled = |source: &Prepared, sample: &str, open: &str, mask: &Array2<bool>| {
            let (sample, open) = (raw(sample), raw(open));
            let none = Hooks::default();
            said(pool(
                source,
                &sample,
                &open,
                Some(mask.view()),
                &venus,
                none,
            ))
        };
        // A charge log that is refused is refused before the run's frames are read.
        source.charge("dark.nxs.h5", &[0.0; 1000]);
        source.run("dark", counts(), 1000.0, &["114"]);
        assert_eq!(
            pooled(&source, "dark", "open", &mask),
            "the exposure cannot be placed in dark.nxs.h5: the log holds no proton charge"
        );
        assert_eq!(source.seen(), ["proton_charge of dark.nxs.h5"]);
        // The log and the frames are named as the caller named them.
        source.charge("short.nxs.h5", &vec![1.0; 900]);
        source.run("short", counts(), 1000.0, &["114"]);
        assert_eq!(
            pooled(&source, "short", "open", &mask),
            "the exposure cannot be placed in short.nxs.h5: the window holds 900 proton-charge entries for 1000 camera triggers in short"
        );
        source.charge("empty.nxs.h5", &vec![1.0; 1000]);
        source.run("empty", counts(), 1000.0, &[]);
        assert_eq!(
            pooled(&source, "empty", "open", &mask),
            "empty holds no FITS frames"
        );
        assert_eq!(source.seen().last().unwrap(), "chunks of empty");
        // The chunk kept is the one whose counts were loaded, where the listing names another.
        source.charge("moved.nxs.h5", &vec![1.0; 1000]);
        source.run("moved", counts(), 1000.0, &["114"]);
        source.runs.get_mut("moved").unwrap().1.chunk = "113".into();
        let (moved, open) = (raw("moved"), raw("open"));
        let none = Hooks::default();
        let kept = pool(&source, &moved, &open, Some(mask.view()), &venus, none).unwrap();
        assert_eq!(kept.pooled.chunks, Some(("113".into(), "118".into())));
        source.charge("wide.nxs.h5", &vec![1.0; 1000]);
        source.run("wide", Array3::zeros((4, 3, 4)), 1000.0, &["114"]);
        assert_eq!(
            pooled(&source, "sample", "wide", &mask),
            "the sample and open-beam runs do not share time bins and pixels"
        );
        let other = Array2::from_elem((2, 3), true);
        assert_eq!(
            pooled(&source, "sample", "open", &other),
            "region is (2, 3) and the detector (3, 3)"
        );
        // What cannot be read keeps the reader's error.
        let (sample, missing) = (raw("sample"), raw("missing"));
        let unread = pool(
            &source,
            &missing,
            &sample,
            Some(mask.view()),
            &venus,
            Hooks::default(),
        );
        assert!(matches!(unread, Err(WorkflowError::Log { ref pv, .. }) if pv == "proton_charge"));
        source.charge("inactive.nxs.h5", &[1.0; 1000]);
        source.run("inactive", counts(), 1000.0, &["114"]);
        source.logs.remove(&(
            "inactive.nxs.h5".into(),
            venus.acquisition_state_log.clone(),
        ));
        assert!(
            matches!(pool(&source, &raw("inactive"), &sample, Some(mask.view()), &venus, Hooks::default()),
            Err(WorkflowError::Log {pv, ..}) if pv == venus.acquisition_state_log)
        );
        source.charge("unframed.nxs.h5", &vec![1.0; 1000]);
        let unframed = raw("unframed");
        let unread = pool(
            &source,
            &unframed,
            &sample,
            Some(mask.view()),
            &venus,
            Hooks::default(),
        );
        assert!(matches!(unread, Err(WorkflowError::Frames { .. })));

        // A cancel set in a step's report stops the workflow before that step's work.
        source.seen();
        let stopped_at = |at: Step| {
            let cancel = AtomicBool::new(false);
            let stop = |step: Step| {
                if step == at {
                    cancel.store(true, Ordering::Relaxed);
                }
            };
            let hooks = Hooks {
                progress: Some(&stop),
                cancel: Some(&cancel),
                note: None,
            };
            let stopped = pool(
                &source,
                &sample,
                &raw("open"),
                Some(mask.view()),
                &venus,
                hooks,
            );
            assert!(matches!(stopped, Err(WorkflowError::Cancelled)), "{at:?}");
            source.seen().len()
        };
        assert_eq!(stopped_at(Step::Loading("sample".into())), 0);
        assert_eq!(stopped_at(Step::Loading("open".into())), 5);
        assert_eq!(stopped_at(Step::Pooling), 10);

        // A reading cancelled at its last step makes no fit: with no isotope the fit is refused.
        let held = Held {
            instrument: HeldInstrument {
                instrument: Instrument {
                    t0_us: 1.0,
                    flight_path_m: 25.0,
                    alpha0: 0.7,
                    beta0: 0.05,
                    r: 0.5,
                    fwhm_squared_us2: 0.3,
                },
                temperature_k: 300.0,
                isotopes: Vec::new(),
                lattice: None,
                library: EndfLibrary::Jendl5,
                density_sd: DENSITY_SD,
                read_upper_energy_ev: 1000.0,
                window_flight_path_m: 25.0,
                unusable: None,
            },
            covariance: None,
            nearby: None,
            region: None,
        };
        // 120 bins of two counts a pixel, from 100 µs: every bin lies below the reading energy.
        for name in ["long", "long_open"] {
            source.charge(&format!("{name}.nxs.h5"), &vec![1.0; 1000]);
            source.run(name, Array3::from_elem((120, 3, 3), 2.0), 1000.0, &["114"]);
        }
        let read_with = |hooks: Hooks<'_>| {
            let (long, open) = (raw("long"), raw("long_open"));
            read_temperature(
                &source,
                &held,
                &long,
                &open,
                Some(mask.view()),
                &venus,
                hooks,
            )
        };
        assert_eq!(
            said(read_with(Hooks::default())),
            "the material of region 0 has no isotopes"
        );
        let cancel = AtomicBool::new(false);
        let stop = |step: Step| {
            if step == Step::Reading {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        let hooks = Hooks {
            progress: Some(&stop),
            cancel: Some(&cancel),
            note: None,
        };
        assert!(matches!(read_with(hooks), Err(WorkflowError::Cancelled)));

        // A note outlives a later refusal, and a cancel set in it stops the workflow there.
        source.seen();
        let noted_with = |open: &str, cancel_at_note: bool| {
            let cancel = AtomicBool::new(false);
            let told = Mutex::new(Vec::new());
            let tell = |note: &Note| {
                told.lock().unwrap().push(note.clone());
                cancel.store(cancel_at_note, Ordering::Relaxed);
            };
            let hooks = Hooks {
                progress: None,
                cancel: Some(&cancel),
                note: Some(&tell),
            };
            let result = pool(
                &source,
                &sample,
                &raw(open),
                Some(mask.view()),
                &venus,
                hooks,
            );
            (
                said(result),
                told.into_inner().unwrap(),
                source.seen().len(),
            )
        };
        assert_eq!(
            noted_with("wide", false),
            (
                "the sample and open-beam runs do not share time bins and pixels".to_string(),
                vec![duplicate.clone(), ambiguity, open_note("wide")],
                10
            )
        );
        assert_eq!(
            noted_with("open", true),
            ("the workflow was cancelled".to_string(), vec![duplicate], 5)
        );

        // An evaluation's ranges that are not evaluated are noted when it is fetched, before a fit.
        source.evaluation =
            Some(include_str!("../../../tests/data/sammy-ta181/Ta-181-mf2.endf").to_string());
        let cancel = AtomicBool::new(false);
        let told = Mutex::new(Vec::new());
        let tell = |note: &Note| {
            told.lock().unwrap().push(note.clone());
            cancel.store(
                matches!(note, Note::UnevaluatedRanges { .. }),
                Ordering::Relaxed,
            );
        };
        let hooks = Hooks {
            progress: None,
            cancel: Some(&cancel),
            note: Some(&tell),
        };
        let options = CalibrateOptions {
            region: Some(mask.clone()),
            temperature_sd_k: Some(0.4),
            ..CalibrateOptions::default()
        };
        let (long, long_open) = (raw("long"), raw("long_open"));
        let stopped = calibrate(
            &source, &long, &long_open, "Ta", 0.127, 300.0, &options, &venus, hooks,
        );
        assert!(matches!(stopped, Err(WorkflowError::Cancelled)));
        let told = told.into_inner().unwrap();
        assert_eq!(told[..2], [open_note("long"), open_note("long_open")]);
        let [
            Note::UnevaluatedRanges {
                z: 73,
                a: 181,
                ranges: 2,
                left_out,
            },
        ] = &told[2..]
        else {
            panic!("{told:?}")
        };
        assert_eq!(left_out.len(), 1, "{left_out:?}");
        assert!(left_out[0].starts_with("LRU=2 (URR)"), "{left_out:?}");
    }

    #[test]
    fn a_flag_set_before_a_call_or_during_a_step_s_work_lets_no_further_step_be_reported() {
        let venus = Beamline::venus();
        let mut source = Prepared::default();
        for name in ["sample", "open"] {
            source.charge(&format!("{name}.nxs.h5"), &vec![1.0; 1000]);
            source.run(name, Array3::from_elem((4, 3, 3), 2.0), 1000.0, &["114"]);
        }
        let (sample, open) = (raw("sample"), raw("open"));
        let mask = Array2::from_elem((3, 3), true);
        let held = Held {
            instrument: HeldInstrument {
                instrument: Instrument {
                    t0_us: 1.0,
                    flight_path_m: 25.0,
                    alpha0: 0.7,
                    beta0: 0.05,
                    r: 0.5,
                    fwhm_squared_us2: 0.3,
                },
                temperature_k: 300.0,
                isotopes: Vec::new(),
                lattice: None,
                library: EndfLibrary::Jendl5,
                density_sd: DENSITY_SD,
                read_upper_energy_ev: READ_UPPER_ENERGY_EV,
                window_flight_path_m: 25.0,
                unusable: None,
            },
            covariance: None,
            nearby: None,
            region: None,
        };
        // The thermocouples' sd is not given, so a calibration's first read is of their logs.
        let options = CalibrateOptions::default();
        type Call<'a> = &'a dyn Fn(&Prepared, Hooks<'_>) -> Result<(), WorkflowError>;
        let pooled: Call<'_> = &|source, hooks| {
            pool(source, &sample, &open, Some(mask.view()), &venus, hooks).map(|_| ())
        };
        let calibrated: Call<'_> = &|source, hooks| {
            calibrate(
                source, &sample, &open, "Ta", 0.127, 300.0, &options, &venus, hooks,
            )
            .map(|_| ())
        };
        let read: Call<'_> = &|source, hooks| {
            read_temperature(source, &held, &sample, &open, None, &venus, hooks).map(|_| ())
        };
        let followed = |source: &Prepared, call: Call<'_>, cancel: &AtomicBool| {
            let steps = Mutex::new(Vec::new());
            let report = |step: Step| steps.lock().unwrap().push(step);
            let hooks = Hooks {
                progress: Some(&report),
                cancel: Some(cancel),
                note: None,
            };
            let stopped = call(source, hooks);
            assert!(
                matches!(stopped, Err(WorkflowError::Cancelled)),
                "{stopped:?}"
            );
            (steps.into_inner().unwrap(), source.seen())
        };
        for (name, call) in [("pool", pooled), ("calibrate", calibrated), ("read", read)] {
            let (steps, reads) = followed(&source, call, &AtomicBool::new(true));
            assert!(
                steps.is_empty() && reads.is_empty(),
                "{name}: {steps:?} {reads:?}"
            );
        }
        // The flag is set while the sample's frames are read: the open run's load is not reported.
        let cancel = Arc::new(AtomicBool::new(false));
        source.stop_during = Some(("frames of sample".into(), cancel.clone()));
        let (steps, reads) = followed(&source, pooled, &cancel);
        assert_eq!(steps, [Step::Loading("sample".into())]);
        assert_eq!(reads.len(), 5);
    }

    #[test]
    fn a_calibration_starts_at_the_beamline_s_flight_path_unless_its_options_give_one() {
        let mut source = Prepared::default();
        for name in ["sample", "open"] {
            source.charge(&format!("{name}.nxs.h5"), &vec![1.0; 1000]);
            source.run(name, Array3::from_elem((4, 3, 3), 2.0), 1000.0, &["114"]);
        }
        source.evaluation =
            Some(include_str!("../../../tests/data/sammy-ta181/Ta-181-mf2.endf").to_string());
        let (sample, open) = (raw("sample"), raw("open"));
        // Four bins are too few for a fit, and the window's refusal names the flight path it was placed with.
        let started = |beamline_m: f64, options: CalibrateOptions| {
            let beamline = Beamline {
                flight_path_m: beamline_m,
                ..Beamline::venus()
            };
            let options = CalibrateOptions {
                region: Some(Array2::from_elem((3, 3), true)),
                temperature_sd_k: Some(0.4),
                ..options
            };
            let none = Hooks::default();
            let refused = calibrate(
                &source, &sample, &open, "Ta", 0.127, 300.0, &options, &beamline, none,
            );
            (said(refused), source.seen().len())
        };
        let window =
            |metres: &str| format!("0 time bins lie below 200 eV at {metres} m; a fit needs 100");
        let given = |metres: f64| CalibrateOptions {
            flight_path_m: Some(metres),
            ..CalibrateOptions::default()
        };
        assert_eq!(
            started(31.0, CalibrateOptions::default()),
            (window("31"), 11)
        );
        // A start the options give is the one used, whatever the beamline's is.
        assert_eq!(started(31.0, given(27.0)), (window("27"), 11));
        assert_eq!(started(f64::NAN, given(27.0)), (window("27"), 11));
        // The start used is checked before a file is read, the beamline's as the options'.
        let words = |got: &str| format!("flight_path_m must be positive and finite, got {got}");
        assert_eq!(started(-1.0, CalibrateOptions::default()), (words("-1"), 0));
        assert_eq!(
            started(f64::INFINITY, CalibrateOptions::default()),
            (words("inf"), 0)
        );
        assert_eq!(started(31.0, given(0.0)), (words("0"), 0));
    }

    /// Counts of a square foil in a frame with open beam around it, in 2 µs bins from 500 µs.
    ///
    /// The foil's one line is at 561.6 µs, where the 10.36 eV line of Ta-181 arrives over 25 m.
    fn scene(sample: bool) -> Array3<f64> {
        const SIZE: usize = 64;
        const OPEN: f64 = 1600.0;
        Array3::from_shape_fn((120, SIZE, SIZE), |(bin, row, column)| {
            if !sample {
                return OPEN;
            }
            let within = |edge: usize| {
                (edge..SIZE - edge).contains(&row) && (edge..SIZE - edge).contains(&column)
            };
            let from_line_us = 501.0 + 2.0 * bin as f64 - 561.6;
            let depth = 1.1 * (-(from_line_us / 2.5).powi(2)).exp();
            // The frame and the open beam step at the line's two bins, as a thick absorber's line would.
            let on = bin == 30 || bin == 31;
            let level = match (within(SIZE / 4), within(SIZE / 9), on) {
                (true, _, _) => 0.97 * (-depth).exp(),
                (false, true, true) => 0.10,
                (false, true, false) => 0.85,
                (false, false, true) => 0.90,
                (false, false, false) => 0.97,
            };
            (OPEN * level).round()
        })
    }

    #[test]
    fn a_reading_from_raw_runs_carries_its_found_region_and_its_shift() {
        let venus = Beamline::venus();
        let mut source = Prepared::default();
        for (name, sample) in [("foil", true), ("beam", false)] {
            // A pixel counts at most once a trigger: 192,000 open-beam counts a pixel.
            source.charge(&format!("{name}.nxs.h5"), &vec![1.0; 400_000]);
            source.run_on(name, scene(sample), (500.0, 2.0), 400_000.0, &["114"]);
        }
        source.evaluation =
            Some(include_str!("../../../tests/data/sammy-ta181/Ta-181-mf2.endf").to_string());
        let (foil, beam) = (raw("foil"), raw("beam"));
        let none = Hooks::default();
        let found = (pool(&source, &foil, &beam, None, &venus, none)
            .unwrap()
            .region)
            .unwrap();
        // The calibration's region is the found one, two rows up and three columns right.
        let (rows, columns) = found.pixels.dim();
        let calibrated = Array2::from_shape_fn((rows, columns), |(row, column)| {
            row + 2 < rows && column >= 3 && found.pixels[(row + 2, column - 3)]
        });
        assert_eq!(
            calibrated.iter().filter(|inside| **inside).count(),
            found.pixels.iter().filter(|inside| **inside).count()
        );
        let ta181 = Isotope::new(73, 181).unwrap();
        let held = Held {
            instrument: HeldInstrument {
                instrument: Instrument {
                    t0_us: 1.0,
                    flight_path_m: 25.0,
                    alpha0: 0.7,
                    beta0: 0.05,
                    r: 0.5,
                    fwhm_squared_us2: 0.3,
                },
                temperature_k: 300.0,
                isotopes: vec![foil::FoilIsotope {
                    name: "Ta-181".into(),
                    data: resonances(&source, &ta181, EndfLibrary::Jendl5).unwrap(),
                    stated_density: 2.0e-4,
                }],
                lattice: None,
                library: EndfLibrary::Jendl5,
                density_sd: DENSITY_SD,
                read_upper_energy_ev: 13.5,
                window_flight_path_m: 25.0,
                unusable: None,
            },
            covariance: None,
            nearby: None,
            region: Some(calibrated),
        };
        let read = read_temperature(&source, &held, &foil, &beam, None, &venus, none).unwrap();
        assert_eq!(read.reading.region.as_ref(), Some(&found));
        let shift = read.reading.region_shift.unwrap();
        assert!(
            (shift.0 - 2.0).abs() < 1e-9 && (shift.1 + 3.0).abs() < 1e-9,
            "{shift:?}"
        );
        // A calibration's region of another detector gives no shift.
        let other = Held {
            region: Some(Array2::from_elem((rows, columns + 1), true)),
            ..held
        };
        assert_eq!(
            said(read_temperature(
                &source, &other, &foil, &beam, None, &venus, none
            )),
            format!(
                "the found region is of ({rows}, {columns}) pixels and the calibration's of ({rows}, {})",
                columns + 1
            )
        );
    }

    #[test]
    fn the_thermocouples_are_read_only_where_their_sd_is_needed_and_refusals_come_before_the_files()
    {
        let venus = Beamline::venus();
        let pvs = &venus.foil_thermocouples;
        let mut source = Prepared::default();
        // Over the 10 s run: 27 for 2 s then 29; 0 before the run counts for nothing; 30; 31 until 9 s, then 41.
        source.log("reference.nxs.h5", &pvs[0], &[0.0, 2.0], &[27.0, 29.0]);
        source.log("reference.nxs.h5", &pvs[1], &[-10.0, 0.0], &[0.0, 29.0]);
        source.log("reference.nxs.h5", &pvs[2], &[0.0], &[30.0]);
        source.log("reference.nxs.h5", &pvs[3], &[0.0, 9.0], &[31.0, 41.0]);
        let log = Path::new("reference.nxs.h5");
        let sd = thermocouple_sd(&source, log, pvs, 303.05).unwrap();
        assert!((sd - (6.92_f64 / 3.0).sqrt()).abs() < 1e-12);
        source.log("reference.nxs.h5", &pvs[2], &[3.0], &[30.0]);
        assert_eq!(
            said(thermocouple_sd(&source, log, pvs, 303.05)),
            format!(
                "the log {} of reference.nxs.h5 starts 3 s after the run, so its mean misses the \
                 start; pass temperature_sd_k",
                pvs[2]
            )
        );
        source
            .logs
            .remove(&("reference.nxs.h5".to_string(), pvs[2].clone()));
        assert_eq!(
            said(thermocouple_sd(&source, log, pvs, 303.05)),
            format!(
                "reference.nxs.h5 has no foil thermocouple log {}; pass temperature_sd_k",
                pvs[2]
            )
        );
        source.log("reference.nxs.h5", &pvs[2], &[0.0], &[30.0]);
        source.seen();
        // Fewer than two logs give no sd, and none is read.
        let (reference, open) = (raw("reference"), raw("open"));
        for few in 0..2 {
            let words = format!(
                "the reference temperature's sd needs two foil thermocouple logs or more, got \
                 {few}; pass temperature_sd_k"
            );
            assert_eq!(
                said(thermocouple_sd(&source, log, &pvs[..few], 303.05)),
                words
            );
            let beamline = Beamline {
                foil_thermocouples: pvs[..few].to_vec(),
                ..venus.clone()
            };
            let options = CalibrateOptions::default();
            let none = Hooks::default();
            let refused = calibrate(
                &source, &reference, &open, "Ta", 0.127, 300.0, &options, &beamline, none,
            );
            assert_eq!(said(refused), words);
            assert!(source.seen().is_empty());
        }

        // The frames are not there, so each calibration ends at its first run's charge log.
        // The four means, 28.6, 29, 30 and 32 °C, read 303.05 K.
        let calibrate_with = |source: &Prepared, material: &str, options: &CalibrateOptions| {
            let none = Hooks::default();
            let result = calibrate(
                source, &reference, &open, material, 0.127, 303.0, options, &venus, none,
            );
            (result.map(|found| found.calibration.usable), source.seen())
        };
        let options = CalibrateOptions::default();
        assert_eq!(
            (options.flight_path_m, options.rule),
            (None, FlightPathRule::ZeroGap)
        );
        let (unread, seen) = calibrate_with(&source, "Ta", &options);
        assert!(matches!(unread, Err(WorkflowError::Log { .. })));
        let thermocouples: Vec<String> = pvs
            .iter()
            .map(|pv| format!("{pv} of reference.nxs.h5"))
            .collect();
        assert_eq!(seen[..4], thermocouples[..]);
        assert_eq!(seen[4..], ["proton_charge of reference.nxs.h5"]);
        let given = CalibrateOptions {
            temperature_sd_k: Some(0.4),
            ..options.clone()
        };
        let fitted = CalibrateOptions {
            rule: FlightPathRule::Fitted,
            ..options.clone()
        };
        for options in [&given, &fitted] {
            let (unread, seen) = calibrate_with(&source, "Ta", options);
            assert!(matches!(unread, Err(WorkflowError::Log { .. })));
            assert_eq!(seen, ["proton_charge of reference.nxs.h5"]);
        }
        // Rules no calibration can follow and a foil that cannot be planned are refused before a file is read.
        let negative = CalibrateOptions {
            temperature_sd_k: Some(-1.0),
            ..options.clone()
        };
        for (material, options) in [("Ta", &negative), ("Xx", &options)] {
            let (refused, seen) = calibrate_with(&source, material, options);
            assert!(
                matches!(refused, Err(WorkflowError::Refused(_))),
                "{material}"
            );
            assert!(seen.is_empty(), "{material}: {seen:?}");
        }
        // So is a flight path's start that no window can use, in the window's words.
        let backwards = CalibrateOptions {
            flight_path_m: Some(-1.0),
            ..options.clone()
        };
        let (refused, seen) = calibrate_with(&source, "Ta", &backwards);
        let words = "flight_path_m must be positive and finite, got -1";
        assert_eq!((said(refused).as_str(), seen.len()), (words, 0));

        // A calibration that does not fix the instrument is refused before a file is read.
        let instrument = HeldInstrument {
            instrument: Instrument {
                t0_us: 1.0,
                flight_path_m: 25.0,
                alpha0: 0.7,
                beta0: 0.05,
                r: 0.5,
                fwhm_squared_us2: 0.3,
            },
            temperature_k: 300.0,
            isotopes: Vec::new(),
            lattice: None,
            library: EndfLibrary::Jendl5,
            density_sd: DENSITY_SD,
            read_upper_energy_ev: READ_UPPER_ENERGY_EV,
            window_flight_path_m: 25.0,
            unusable: Some(" on a bound: r;".into()),
        };
        let held = Held {
            instrument,
            covariance: None,
            nearby: None,
            region: None,
        };
        let read = read_temperature(
            &source,
            &held,
            &reference,
            &open,
            None,
            &venus,
            Hooks::default(),
        );
        assert_eq!(
            said(read),
            "the calibration does not fix the instrument: on a bound: r;"
        );
        assert!(source.seen().is_empty());

        // An evaluation that cannot be had names where its file is kept; one that is no evaluation is a parse error.
        let ta181 = Isotope::new(73, 181).unwrap();
        let unreachable = resonances(&source, &ta181, EndfLibrary::Jendl5);
        assert!(matches!(
            unreachable,
            Err(FetchError::Retrieval { ref cache_path, .. }) if cache_path.ends_with("Ta-181.endf")
        ));
        source.evaluation = Some("no evaluation".into());
        let unparsed = resonances(&source, &ta181, EndfLibrary::Jendl5);
        assert!(matches!(unparsed, Err(FetchError::Parse(_))));
        assert_eq!(source.seen().len(), 2);
    }

    #[test]
    fn foil_thermocouples_that_disagree_with_the_given_temperature_are_refused_before_the_pair_is_read()
     {
        let venus = Beamline::venus();
        let pvs = &venus.foil_thermocouples;
        let log = Path::new("reference.nxs.h5");
        let mut source = Prepared::default();
        let steady = |source: &mut Prepared, values: [f64; 4]| {
            for (pv, value) in pvs.iter().zip(values) {
                source.log("reference.nxs.h5", pv, &[0.0], &[value]);
            }
        };
        let read = |source: &Prepared, given: f64| thermocouple_sd(source, log, pvs, given);
        let apart = |level: &str, given: &str, tolerance: &str| {
            format!(
                "the foil thermocouples of reference.nxs.h5 read {level} K over the run and the \
                 given reference temperature is {given} K, more than their tolerance of \
                 {tolerance} K apart; give the temperature they read, or pass temperature_sd_k if \
                 the reference temperature was measured another way"
            )
        };
        // At 26.65 °C, 299.80 K, the class 2 tolerance of 2.5 K exceeds the means' sd.
        let room = [26.5, 26.6, 26.7, 26.8];
        steady(&mut source, room);
        for given in [299.8, 297.35, 302.25] {
            assert!(
                (read(&source, given).unwrap() - runs::spread(&room)).abs() < 1e-12,
                "{given}"
            );
        }
        for (given, text) in [(297.25, "297.25"), (302.35, "302.35"), (f64::NAN, "NaN")] {
            assert_eq!(said(read(&source, given)), apart("299.80", text, "2.50"));
        }
        // At 823.27 °C, the April 800C run's means, it is 0.75 % of the reading, 6.17 K.
        let hot = [823.57, 823.16, 822.31, 824.05];
        steady(&mut source, hot);
        for given in [1093.0, 1102.5] {
            assert!(
                (read(&source, given).unwrap() - runs::spread(&hot)).abs() < 1e-12,
                "{given}"
            );
        }
        assert_eq!(
            said(read(&source, 1090.0)),
            apart("1096.42", "1090", "6.17")
        );
        // Means that spread wider than a thermocouple's tolerance widen it to their sd.
        let wide = [10.0, 20.0, 30.0, 40.0];
        steady(&mut source, wide);
        assert!((read(&source, 310.0).unwrap() - runs::spread(&wide)).abs() < 1e-12);
        assert_eq!(said(read(&source, 312.0)), apart("298.15", "312", "12.91"));

        // A mean no thermocouple can read is no reading, whatever the temperature given.
        let none = |pv: &str, mean: &str| {
            format!(
                "the log {pv} of reference.nxs.h5 reads {mean} °C over the run, outside the -270 \
                 to 2500 °C that any thermocouple reads, so it holds no reading; pass \
                 temperature_sd_k if the reference temperature was measured another way"
            )
        };
        for (value, mean) in [(-300.0, "-300"), (2600.0, "2600")] {
            steady(&mut source, [26.5, value, 26.7, 26.8]);
            assert_eq!(said(read(&source, 299.8)), none(&pvs[1], mean));
        }
        steady(&mut source, [26.5, f64::NAN, 26.7, 26.8]);
        let corrupt = format!("the log {} of reference.nxs.h5 is empty or corrupt", pvs[1]);
        assert_eq!(said(read(&source, 299.8)), corrupt);

        // A dead channel's placeholder, 2^31, is refused before the pair's first file is read.
        steady(&mut source, [2_147_483_648.0; 4]);
        source.seen();
        let (reference, open) = (raw("reference"), raw("open"));
        let calibrated = |source: &Prepared, options: &CalibrateOptions| {
            let none = Hooks::default();
            let result = calibrate(
                source, &reference, &open, "Ta", 0.127, 300.0, options, &venus, none,
            );
            (said(result), source.seen())
        };
        let thermocouples: Vec<String> = pvs
            .iter()
            .map(|pv| format!("{pv} of reference.nxs.h5"))
            .collect();
        let (refused, seen) = calibrated(&source, &CalibrateOptions::default());
        assert_eq!(refused, none(&pvs[0], "2147483648"));
        assert_eq!(seen, thermocouples[..1]);
        steady(&mut source, room.map(|celsius| celsius + 10.0));
        let (refused, seen) = calibrated(&source, &CalibrateOptions::default());
        assert_eq!(refused, apart("309.80", "300", "2.50"));
        assert_eq!(seen, thermocouples);
        // A reference sd given leaves the logs unread.
        let given = CalibrateOptions {
            temperature_sd_k: Some(0.4),
            ..CalibrateOptions::default()
        };
        let (_, seen) = calibrated(&source, &given);
        assert_eq!(seen, ["proton_charge of reference.nxs.h5"]);
    }
}
