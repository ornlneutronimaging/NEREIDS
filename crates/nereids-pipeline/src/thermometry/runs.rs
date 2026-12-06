//! Rules on what a caller read of a raw run: its proton-charge log, its shutters and a logged value.

use std::fmt;

use ndarray::ArrayView2;

use super::{general, pairwise_sum, plain};
use crate::error::PipelineError;
use crate::live::Shutter;

/// The beam a run's proton-charge log records.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamCharge {
    /// Entries of the log, one per accelerator pulse.
    pub entries: usize,
    /// Entries with charge: the pulses that carried beam.
    pub pulses: f64,
    /// Sum of the entries' charge, in the log's unit.
    pub total: f64,
}

fn refusal(text: String) -> PipelineError {
    PipelineError::InvalidParameter(text)
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// `x` rounded to a whole number, as text.
fn whole(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.0}")
    } else {
        plain(x)
    }
}

/// Counts the pulses with beam and sums the charge of a run's proton-charge log.
///
/// # Arguments
/// * `log` — What a refusal calls the log.
/// * `charge` — The log's entries, one per pulse, in time order.
/// * `dropped` — Entries the reader dropped as corrupt.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] if an entry was dropped, an entry is negative or not
/// finite, or no entry holds charge.
pub fn beam_charge(log: &str, charge: &[f64], dropped: usize) -> Result<BeamCharge, PipelineError> {
    if dropped != 0 {
        return Err(refusal(format!(
            "{log} lost {dropped} corrupt proton-charge entries"
        )));
    }
    if charge.iter().any(|c| !c.is_finite() || *c < 0.0) {
        return Err(refusal(format!(
            "{log} holds a proton charge that is negative or not finite"
        )));
    }
    let pulses = charge.iter().filter(|c| **c > 0.0).count() as f64;
    let total = pairwise_sum(charge);
    if !(pulses > 0.0 && total > 0.0) {
        return Err(refusal(format!("{log} holds no proton charge")));
    }
    Ok(BeamCharge {
        entries: charge.len(),
        pulses,
        total,
    })
}

/// Gives each camera shutter of a run the pulses that carried beam as its triggers.
///
/// The charge log opens before the camera and closes after it, so it may hold more
/// entries than the camera has triggers, and it may not hold fewer.
///
/// # Arguments
/// * `log`, `frames` — What a refusal calls the charge log and the frames.
/// * `beam` — The run's beam, of [`beam_charge`].
/// * `camera` — The shutters as the camera recorded them.
///
/// # Errors
/// [`PipelineError::InvalidParameter`] if `camera` is empty, the beam's pulses, its charge or
/// a shutter's triggers are not positive and finite, the log holds fewer entries than a
/// shutter has triggers, or more pulses carried beam than a shutter has triggers.
pub fn exposed_shutters(
    log: &str,
    frames: &str,
    beam: &BeamCharge,
    camera: &[Shutter],
) -> Result<Vec<Shutter>, PipelineError> {
    let mut triggers = camera.iter().map(|shutter| shutter.triggers);
    let first = triggers
        .next()
        .ok_or_else(|| refusal(format!("{frames} holds no shutter")))?;
    let (least, most) = triggers.fold((first, first), |(least, most), count| {
        (
            if count < least { count } else { least },
            if count > most { count } else { most },
        )
    });
    if (beam.entries as f64) < most {
        return Err(refusal(format!(
            "{log} holds {} proton-charge entries for {} camera triggers in {frames}",
            beam.entries,
            whole(most)
        )));
    }
    if beam.pulses > least {
        return Err(refusal(format!(
            "{log} holds {} charged pulses for {} camera triggers in {frames}",
            whole(beam.pulses),
            whole(least)
        )));
    }
    if !(positive(beam.pulses) && positive(beam.total)) {
        return Err(refusal(format!(
            "{log} must give charged pulses and a charge that are positive and finite, got {} and {}",
            plain(beam.pulses),
            plain(beam.total)
        )));
    }
    if let Some(odd) = camera.iter().find(|shutter| !positive(shutter.triggers)) {
        return Err(refusal(format!(
            "{frames} holds a shutter of {} camera triggers; they must be positive and finite",
            plain(odd.triggers)
        )));
    }
    let exposed = |shutter: &Shutter| Shutter {
        triggers: beam.pulses,
        ..*shutter
    };
    Ok(camera.iter().map(exposed).collect())
}

/// Why a logged value gives no mean over its run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NoMean {
    /// The log is empty, lost entries, or holds a time or value that is not finite.
    Corrupt,
    /// The times go backwards, or the run's duration is not finite and above 0.
    Disordered,
    /// The first value is logged this many seconds after the run's start.
    Late(f64),
    /// No value holds during the run.
    Outside,
}

impl NoMean {
    /// The refusal's text for the log that a caller names `log`.
    pub fn text(&self, log: &str) -> String {
        format!("the log {log} {self}")
    }
}

impl fmt::Display for NoMean {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NoMean::Corrupt => write!(f, "is empty or corrupt"),
            NoMean::Disordered => write!(f, "is out of order or its run has no duration"),
            NoMean::Late(seconds) => write!(
                f,
                "starts {} s after the run, so its mean misses the start",
                general(*seconds, 3)
            ),
            NoMean::Outside => write!(f, "records nothing during the run"),
        }
    }
}

/// The time-weighted mean of a logged value over its run.
///
/// Each value holds from its time to the next one's, the last to the run's end, and only
/// the part between 0 and `duration_s` counts.
///
/// # Arguments
/// * `times_s` — Times of the values, in s after the run's start.
/// * `values` — The logged values, one per time.
/// * `duration_s` — The run's duration in s.
/// * `dropped` — Entries the reader dropped as corrupt.
///
/// # Errors
/// [`NoMean`] names what the log lacks.
pub fn run_mean(
    times_s: &[f64],
    values: &[f64],
    duration_s: f64,
    dropped: usize,
) -> Result<f64, NoMean> {
    let finite = |numbers: &[f64]| numbers.iter().all(|x| x.is_finite());
    if dropped != 0
        || values.is_empty()
        || times_s.len() != values.len()
        || !finite(values)
        || !finite(times_s)
    {
        return Err(NoMean::Corrupt);
    }
    if !(duration_s.is_finite() && duration_s > 0.0)
        || times_s.windows(2).any(|pair| pair[1] - pair[0] < 0.0)
    {
        return Err(NoMean::Disordered);
    }
    if times_s[0] > 0.0 {
        return Err(NoMean::Late(times_s[0]));
    }
    let inside = |time: f64| time.max(0.0).min(duration_s);
    let ends = times_s[1..].iter().copied().chain([duration_s]);
    let spans: Vec<f64> = ends
        .zip(times_s)
        .map(|(end, start)| inside(end) - inside(*start))
        .collect();
    let covered = pairwise_sum(&spans);
    if covered.is_nan() || covered <= 0.0 {
        return Err(NoMean::Outside);
    }
    let weighted: Vec<f64> = values.iter().zip(&spans).map(|(v, s)| v * s).collect();
    Ok(pairwise_sum(&weighted) / covered)
}

/// The standard deviation, n − 1 weighted, of `means`; not a number for fewer than two.
pub fn spread(means: &[f64]) -> f64 {
    let mean = pairwise_sum(means) / means.len() as f64;
    let squares: Vec<f64> = means.iter().map(|m| (m - mean) * (m - mean)).collect();
    (pairwise_sum(&squares) / (means.len() as f64 - 1.0).max(0.0)).sqrt()
}

/// What the pair's rule reads of one loaded run.
#[derive(Debug, Clone, Copy)]
pub struct Loaded<'a> {
    /// Shape of the run's counts.
    pub shape: &'a [usize],
    /// Time-bin edges in µs.
    pub time_edges_us: &'a [f64],
    /// Total proton charge, of [`beam_charge`].
    pub charge: f64,
}

/// The proton charge of the sample run over that of its open-beam run.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] if the two runs differ in the shape of their counts or
/// in any time-bin edge; [`PipelineError::InvalidParameter`] if a run's charge is not
/// positive and finite.
pub fn charge_ratio(sample: Loaded<'_>, open: Loaded<'_>) -> Result<f64, PipelineError> {
    if sample.shape != open.shape || sample.time_edges_us != open.time_edges_us {
        return Err(PipelineError::ShapeMismatch(
            "the sample and open-beam runs do not share time bins and pixels".into(),
        ));
    }
    if !(positive(sample.charge) && positive(open.charge)) {
        return Err(refusal(format!(
            "the proton charges of the sample and open-beam runs must be positive and finite, got {} and {}",
            plain(sample.charge),
            plain(open.charge)
        )));
    }
    Ok(sample.charge / open.charge)
}

/// The mean row and the mean column of the pixels of `found`, less those of `calibrated`.
///
/// A mask without pixels gives numbers that are not numbers.
///
/// # Errors
/// [`PipelineError::ShapeMismatch`] if the two masks differ in shape.
pub fn region_shift(
    found: ArrayView2<'_, bool>,
    calibrated: ArrayView2<'_, bool>,
) -> Result<(f64, f64), PipelineError> {
    if found.dim() != calibrated.dim() {
        return Err(PipelineError::ShapeMismatch(format!(
            "the found region is of {:?} pixels and the calibration's of {:?}",
            found.dim(),
            calibrated.dim()
        )));
    }
    let centre = |mask: ArrayView2<'_, bool>| {
        let (mut rows, mut columns, mut pixels) = (0_u64, 0_u64, 0_u64);
        for ((row, column), _) in mask.indexed_iter().filter(|(_, inside)| **inside) {
            rows += row as u64;
            columns += column as u64;
            pixels += 1;
        }
        (rows as f64 / pixels as f64, columns as f64 / pixels as f64)
    };
    let (here, there) = (centre(found), centre(calibrated));
    Ok((here.0 - there.0, here.1 - there.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Times, values, duration, entries dropped, the refusal and words of its text.
    type Refused<'a> = (&'a [f64], &'a [f64], f64, usize, NoMean, &'a str);

    fn text(result: Result<impl fmt::Debug, PipelineError>) -> String {
        match result {
            Err(PipelineError::InvalidParameter(text) | PipelineError::ShapeMismatch(text)) => text,
            other => panic!("not refused: {other:?}"),
        }
    }

    #[test]
    fn a_run_s_beam_is_its_charged_pulses_and_a_log_that_cannot_give_it_is_refused() {
        let camera = [
            Shutter {
                start_us: 1.0,
                end_us: 300.0,
                triggers: 1000.0,
            },
            Shutter {
                start_us: 310.0,
                end_us: 600.0,
                triggers: 990.0,
            },
        ];
        // The log holds entries from before and after the camera's 1000 triggers.
        for extra in [0, 120] {
            let mut charge = vec![2.5; 900];
            charge.extend(vec![0.0; 100 + extra]);
            let beam = beam_charge("run.nxs.h5", &charge, 0).unwrap();
            let expected = BeamCharge {
                entries: 1000 + extra,
                pulses: 900.0,
                total: 2250.0,
            };
            assert_eq!(beam, expected);
            let exposed = exposed_shutters("run.nxs.h5", "frames", &beam, &camera).unwrap();
            assert_eq!(exposed.len(), 2);
            for (shutter, seen) in exposed.iter().zip(&camera) {
                assert_eq!(shutter.triggers, 900.0);
                assert_eq!(
                    (shutter.start_us, shutter.end_us),
                    (seen.start_us, seen.end_us)
                );
            }
        }
        let refused = |charge: &[f64], dropped| text(beam_charge("run.nxs.h5", charge, dropped));
        for (charge, dropped, message) in [
            (vec![2.0, -1.0], 0, "negative or not finite"),
            (vec![2.0, f64::NAN], 0, "negative or not finite"),
            (vec![2.0, f64::INFINITY], 0, "negative or not finite"),
            (
                vec![2.0, 3.0],
                4,
                "run.nxs.h5 lost 4 corrupt proton-charge entries",
            ),
            (vec![], 0, "run.nxs.h5 holds no proton charge"),
            (vec![0.0, 0.0], 0, "run.nxs.h5 holds no proton charge"),
        ] {
            let said = refused(&charge, dropped);
            assert!(said.contains(message), "{charge:?}: {said}");
        }
        let beam = |entries: usize| beam_charge("run.nxs.h5", &vec![1.0; entries], 0).unwrap();
        assert_eq!(
            text(exposed_shutters(
                "run.nxs.h5",
                "frames",
                &beam(900),
                &camera
            )),
            "run.nxs.h5 holds 900 proton-charge entries for 1000 camera triggers in frames"
        );
        // 995 pulses are more than the second shutter's 990 triggers.
        let mut charge = vec![1.0; 995];
        charge.extend([0.0; 5]);
        let late = beam_charge("run.nxs.h5", &charge, 0).unwrap();
        assert_eq!(
            text(exposed_shutters("run.nxs.h5", "frames", &late, &camera)),
            "run.nxs.h5 holds 995 charged pulses for 990 camera triggers in frames"
        );
        assert_eq!(
            text(exposed_shutters("run.nxs.h5", "frames", &beam(900), &[])),
            "frames holds no shutter"
        );
        // Triggers, pulses or a charge that are not positive and finite give no exposure.
        let full = BeamCharge {
            entries: 1000,
            pulses: 900.0,
            total: 2250.0,
        };
        for at in 0..2 {
            for triggers in [f64::NAN, f64::INFINITY, 0.0, -5.0] {
                let mut odd = camera;
                odd[at].triggers = triggers;
                let said = text(exposed_shutters("run.nxs.h5", "frames", &full, &odd));
                let expected = match triggers {
                    t if t.is_nan() => {
                        "frames holds a shutter of nan camera triggers; they must be positive and finite"
                    }
                    t if t > 0.0 => {
                        "run.nxs.h5 holds 1000 proton-charge entries for inf camera triggers in frames"
                    }
                    0.0 => "run.nxs.h5 holds 900 charged pulses for 0 camera triggers in frames",
                    _ => "run.nxs.h5 holds 900 charged pulses for -5 camera triggers in frames",
                };
                assert_eq!(said, expected, "{triggers} at {at}");
            }
        }
        for (pulses, total) in [
            (f64::NAN, 2250.0),
            (0.0, 2250.0),
            (-3.0, 2250.0),
            (900.0, f64::NAN),
            (900.0, f64::INFINITY),
            (900.0, -1.0),
        ] {
            let odd = BeamCharge {
                entries: 1000,
                pulses,
                total,
            };
            let said = text(exposed_shutters("run.nxs.h5", "frames", &odd, &camera));
            let expected = "run.nxs.h5 must give charged pulses and a charge that are positive and finite, got ";
            assert!(said.starts_with(expected), "{pulses} {total}: {said}");
        }
        // Two pixels of rows 1 and 2 in column 3, against one at row 0, column 1.
        let mut found = ndarray::Array2::from_elem((4, 5), false);
        found[[1, 3]] = true;
        found[[2, 3]] = true;
        let mut calibrated = ndarray::Array2::from_elem((4, 5), false);
        calibrated[[0, 1]] = true;
        let shift =
            |calibrated: &ndarray::Array2<bool>| region_shift(found.view(), calibrated.view());
        assert_eq!(shift(&calibrated).unwrap(), (1.5, 2.0));
        let none = shift(&ndarray::Array2::from_elem((4, 5), false)).unwrap();
        assert!(none.0.is_nan() && none.1.is_nan());
        let other = shift(&ndarray::Array2::from_elem((5, 4), true));
        assert!(matches!(other, Err(PipelineError::ShapeMismatch(_))));
        assert_eq!(
            text(other),
            "the found region is of (4, 5) pixels and the calibration's of (5, 4)"
        );
        let edges = [0.0, 1.0, 2.0];
        let loaded = |shape, time_edges_us, charge| Loaded {
            shape,
            time_edges_us,
            charge,
        };
        let sample = loaded(&[2, 3, 3], &edges, 5.0);
        assert_eq!(
            charge_ratio(sample, loaded(&[2, 3, 3], &edges, 4.0)).unwrap(),
            1.25
        );
        for other in [
            loaded(&[2, 3, 4], &edges, 4.0),
            loaded(&[2, 3, 3], &[0.0, 1.0, 2.5], 4.0),
            loaded(&[2, 3, 3], &[0.0, 1.0], 4.0),
            loaded(&[2, 3, 3], &[0.0, 1.0, f64::NAN], 4.0),
        ] {
            let refused = charge_ratio(sample, other);
            assert!(matches!(refused, Err(PipelineError::ShapeMismatch(_))));
            assert_eq!(
                text(refused),
                "the sample and open-beam runs do not share time bins and pixels"
            );
        }
        for charges in [
            (f64::NAN, 4.0),
            (5.0, 0.0),
            (5.0, f64::INFINITY),
            (-5.0, 4.0),
        ] {
            let sample = loaded(&[2, 3, 3], &edges, charges.0);
            let refused = charge_ratio(sample, loaded(&[2, 3, 3], &edges, charges.1));
            assert!(matches!(refused, Err(PipelineError::InvalidParameter(_))));
            let expected = "the proton charges of the sample and open-beam runs must be positive and finite, got ";
            assert!(text(refused).starts_with(expected), "{charges:?}");
        }
    }

    #[test]
    fn a_logged_value_s_mean_weights_each_value_by_the_time_it_holds_within_the_run() {
        // Over a 10 s run: 27 for 2 s then 29 for 8 s; 0 before the run counts for nothing;
        // one value holds throughout; 31 until 9 s, then 41.
        let logs: [(&[f64], &[f64], f64); 5] = [
            (&[0.0, 2.0], &[27.0, 29.0], 28.6),
            (&[-10.0, 0.0], &[0.0, 29.0], 29.0),
            (&[0.0], &[30.0], 30.0),
            (&[-5.0], &[30.0], 30.0),
            (&[0.0, 9.0], &[31.0, 41.0], 32.0),
        ];
        for (times, values, mean) in logs {
            let found = run_mean(times, values, 10.0, 0).unwrap();
            assert!((found - mean).abs() < 1e-12, "{times:?}: {found}");
        }
        // A value logged after the run's end holds for no time.
        assert_eq!(run_mean(&[0.0, 12.0], &[30.0, 99.0], 10.0, 0), Ok(30.0));
        let means = [28.6, 29.0, 30.0, 32.0];
        // The mean is 29.9 and the squared deviations sum to 6.92.
        assert!((spread(&means) - (6.92_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert!(spread(&[30.0]).is_nan() && spread(&[]).is_nan());
        assert_eq!(spread(&[30.0, 30.0]), 0.0);
        let refused: [Refused<'_>; 11] = [
            (&[], &[], 10.0, 0, NoMean::Corrupt, "is empty or corrupt"),
            (&[0.0], &[30.0], 10.0, 2, NoMean::Corrupt, ""),
            (&[0.0], &[f64::NAN], 10.0, 0, NoMean::Corrupt, ""),
            (&[f64::INFINITY], &[30.0], 10.0, 0, NoMean::Corrupt, ""),
            (&[0.0, 1.0], &[30.0], 10.0, 0, NoMean::Corrupt, ""),
            (
                &[0.0, 5.0, 4.0],
                &[1.0, 2.0, 3.0],
                10.0,
                0,
                NoMean::Disordered,
                "is out of order or its run has no duration",
            ),
            (&[0.0], &[30.0], 0.0, 0, NoMean::Disordered, ""),
            (&[0.0], &[30.0], f64::NAN, 0, NoMean::Disordered, ""),
            (
                &[3.0],
                &[30.0],
                10.0,
                0,
                NoMean::Late(3.0),
                "starts 3 s after the run, so its mean misses the start",
            ),
            (
                &[12.0],
                &[30.0],
                10.0,
                0,
                NoMean::Late(12.0),
                "starts 12 s after the run, so its mean misses the start",
            ),
            (
                &[1234.5],
                &[30.0],
                10.0,
                0,
                NoMean::Late(1234.5),
                "starts 1.23e+03 s after the run, so its mean misses the start",
            ),
        ];
        for (times, values, duration, dropped, why, said) in refused {
            let found = run_mean(times, values, duration, dropped);
            assert_eq!(found, Err(why), "{times:?} {values:?} {duration}");
            assert!(why.to_string().contains(said));
        }
        assert_eq!(
            NoMean::Outside.text("TC2 of run.nxs.h5"),
            "the log TC2 of run.nxs.h5 records nothing during the run"
        );
    }
}
