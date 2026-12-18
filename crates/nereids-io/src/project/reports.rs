use super::*;
use crate::records::{
    CalibrationReport, CountSpectra, Estimate, FitReport, GridDiagnostics, MapReport, Provenance,
    Residuals, Selection, Statistic,
};
use serde::{Serialize, de::DeserializeOwned};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Serialize, serde::Deserialize)]
pub enum PulseInput {
    Moderator([Option<f64>; 6], (f64, f64, usize, usize)),
    Gaussian(Option<f64>, Option<f64>),
    Tabulated(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, serde::Deserialize)]
pub struct FitContext {
    pub pulse: Option<PulseInput>,
    pub unweighted: bool,
    pub uncertainty_revision: u64,
}

#[derive(Debug, Default, Serialize, serde::Deserialize)]
pub struct ResultInputs {
    pub selected_pixel: Option<(usize, usize)>,
    pub uncertainty_revision: u64,
    pub single: Option<FitContext>,
    pub map: Option<FitContext>,
}

#[derive(Debug, Default)]
pub struct ProjectReports {
    pub inputs: Option<ResultInputs>,
    pub fit: Option<Arc<FitReport>>,
    pub map: Option<Arc<MapReport>>,
    pub map_rois: Option<Vec<[u64; 4]>>,
    pub calibration: Option<CalibrationReport>,
}

mod checks;

fn valid_fit(f: &FitReport) -> bool {
    let bins = f.predicted.len();
    let expected_bins = f.provenance.axis.values.len().checked_sub(usize::from(
        f.provenance.axis.kind == crate::spectrum::SpectrumValueKind::BinEdges,
    ));
    expected_bins == Some(bins)
        && (f.low_count_warning.is_none()
            || (f.provenance.settings.path == crate::settings::FitPath::Transmission
                && !f.errors_scaled_by_residual_variance))
        && checks::diagnostics(f) == [true, true]
        && f.residuals.values.len() == bins
        && match (&f.counts, f.provenance.settings.path) {
            (Some(c), crate::settings::FitPath::Counts) => {
                let observed = [
                    c.open.len(),
                    c.sample.len(),
                    c.scaled_open.len(),
                    c.observed_transmission.len(),
                ];
                c.expected_open.len() == bins
                    && c.expected_sample.len() == bins
                    && (observed == [bins; 4]
                        || (observed == [0; 4] && f.residuals.values.iter().any(Option::is_none)))
            }
            (None, crate::settings::FitPath::Transmission) => true,
            _ => false,
        }
}

fn validate_fit(fit: Option<&FitReport>) -> Result<(), IoError> {
    if fit.is_some_and(|f| !valid_fit(f)) {
        return Err(hdf5_err(
            "results/fit_report",
            "inconsistent spectrum dimensions, fit path or diagnostics",
        ));
    }
    Ok(())
}

fn validate_map(map: Option<&MapReport>) -> Result<(), IoError> {
    if let Some(m) = map {
        if !m.planes_match()
            || m.estimates
                .values()
                .any(|e| e.determined.iter().any(|&v| v > 1) || e.bound.iter().any(|&v| v > 3))
            || m.status
                .iter()
                .any(|&v| crate::records::pixel_status::decode(v).is_err())
            || m.pixel_checks.iter().any(|(&i, c)| !checks::map(m, i, c))
            || m.complete != (!m.status.iter().any(|&s| s == 8))
        {
            return Err(hdf5_err(
                "results/map_report",
                "inconsistent detector dimensions, pixel identities, diagnostics or fit counts",
            ));
        }
    }
    Ok(())
}

fn validate_calibration(calibration: Option<&CalibrationReport>) -> Result<(), IoError> {
    if let Some(r) = calibration {
        let n = r.calibration.roles.len();
        if r.standard_errors.len() != n
            || r.calibration.values.len() != n
            || r.calibration.bounds.len() != n
            || r.calibration.covariance.len() != n
            || r.calibration.covariance.iter().any(|row| row.len() != n)
        {
            return Err(hdf5_err(
                "results/calibration_report",
                "inconsistent calibration dimensions",
            ));
        }
    }
    Ok(())
}
fn write<T: Serialize>(file: &hdf5::File, path: &str, value: Option<&T>) -> Result<(), IoError> {
    if let Some(v) = value {
        super::fields::write(file, path, v)?;
    }
    Ok(())
}

#[derive(serde::Deserialize)]
#[serde(remote = "FitReport")]
struct TextFields {
    #[serde(default)]
    pixel_checks: Option<crate::records::PixelChecks>,
    #[serde(default)]
    default_bound_parameters: Vec<String>,
    #[serde(default)]
    region_warning: Option<String>,
    #[serde(default)]
    weight_warning: Option<String>,
    #[serde(default)]
    low_count_warning: Option<String>,
    #[serde(default)]
    fitted_calibration: Option<SavedCalibration>,
    #[serde(default)]
    parameter_names: Vec<String>,
    selection: Selection,
    provenance: Arc<Provenance>,
    estimates: Vec<Estimate>,
    statistic: Statistic,
    degrees_of_freedom: usize,
    termination: String,
    #[serde(default)]
    stop_message: Option<String>,
    iterations: usize,
    grid: GridDiagnostics,
    undetermined: Vec<String>,
    dropped_bins: usize,
    predicted: Vec<f64>,
    residuals: Residuals,
    #[serde(default)]
    standardized_residuals: Option<Residuals>,
    #[serde(default)]
    covariance_names: Vec<String>,
    covariance: Vec<Vec<Option<f64>>>,
    reference_energy_ev: f64,
    errors_scaled_by_residual_variance: bool,
    counts: Option<Arc<CountSpectra>>,
}

#[derive(serde::Deserialize)]
#[serde(transparent)]
struct TextFit(#[serde(with = "TextFields")] FitReport);

fn read<T: DeserializeOwned>(file: &hdf5::File, path: &str) -> Result<Option<T>, IoError> {
    read_with(file, path, |bytes| ron::de::from_bytes(bytes))
}

fn read_with<T: DeserializeOwned>(
    file: &hdf5::File,
    path: &str,
    decode: impl FnOnce(&[u8]) -> ron::error::SpannedResult<T>,
) -> Result<Option<T>, IoError> {
    if !file.link_exists(path) {
        return Ok(None);
    }
    if file.loc_type_by_name(path).map_err(|e| hdf5_err(path, e))? == hdf5::LocationType::Group {
        return super::fields::read(file, path).map(Some);
    }
    let bytes = file
        .dataset(path)
        .and_then(|ds| ds.read_raw::<u8>())
        .map_err(|e| hdf5_err(path, e))?;
    decode(&bytes).map(Some).map_err(|e| hdf5_err(path, e))
}

pub(super) fn validate(r: &ProjectReports) -> Result<(), IoError> {
    validate_fit(r.fit.as_deref())?;
    validate_map(r.map.as_deref())?;
    validate_calibration(r.calibration.as_ref())
}

pub(super) fn save(file: &hdf5::File, r: &ProjectReports) -> Result<(), IoError> {
    write(file, "results/inputs", r.inputs.as_ref())?;
    write(file, "results/fit_report", r.fit.as_deref())?;
    if let Some(map) = &r.map {
        super::map::save(file, map)?;
    }
    write(file, "results/map_rois", r.map_rois.as_ref())?;
    write(file, "results/calibration_report", r.calibration.as_ref())
}

fn recover<T>(
    notice: &mut Option<String>,
    result: Result<Option<T>, IoError>,
    validate: fn(Option<&T>) -> Result<(), IoError>,
) -> Option<T> {
    match result.and_then(|value| {
        validate(value.as_ref())?;
        Ok(value)
    }) {
        Ok(value) => value,
        Err(error) => {
            let notice = notice.get_or_insert_with(String::new);
            if !notice.is_empty() {
                notice.push(' ');
            }
            notice.push_str(&format!(
                "Saved analysis results could not be read. {error}"
            ));
            None
        }
    }
}

pub(super) fn source_notice(notice: &mut Option<String>, name: &str) {
    if name == "Unknown" {
        return;
    }
    let detail = notice.get_or_insert_with(String::new);
    let message =
        format!("Unrecognized evaluation source {name:?}. A new copy will record it as Unknown.");
    if !detail.contains(&message) {
        if !detail.is_empty() {
            detail.push(' ');
        }
        detail.push_str(&message);
    }
}

pub(super) fn load(file: &hdf5::File, notice: &mut Option<String>) -> ProjectReports {
    let fit = read_with(
        file,
        "results/fit_report",
        |bytes| match ron::de::from_bytes(bytes) {
            Err(e) if e.code == ron::error::Error::ExpectedMap => ron::Options::default()
                .with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME)
                .from_bytes::<TextFit>(bytes)
                .map(|v| v.0),
            other => other,
        },
    );
    let mut dropped = 0;
    let fit = fit.map(|mut f: Option<FitReport>| {
        if let Some(f) = &mut f
            && f.errors_scaled_by_residual_variance
            && f.statistic
                .reduced(f.degrees_of_freedom)
                .is_none_or(|v| v <= 0.)
        {
            for e in &mut f.estimates {
                e.standard_error = None;
            }
            for row in &mut f.covariance {
                row.fill(None);
            }
            f.standardized_residuals = None;
            if let Some(c) = &mut f.pixel_checks {
                c.interior.clear();
                c.conditional_covariance.clear();
            }
        }
        if let Some(f) = &mut f {
            if (f.provenance.settings.path != crate::settings::FitPath::Transmission
                || f.errors_scaled_by_residual_variance)
                && f.low_count_warning.take().is_some()
            {
                dropped += 1;
            }
            if let Some(c) = &mut f.pixel_checks
                && !checks::weight(&f.provenance, f.errors_scaled_by_residual_variance, c)
            {
                c.weight_counts = None;
                dropped += 1;
            }
        }
        if let Some(f) = &mut f {
            if let Some(c) = &mut f.counts
                && let Some(s) = &mut Arc::make_mut(c).sensitivity
            {
                s.complete();
            }
            let [pixel, scores] = checks::diagnostics(f);
            if !pixel {
                f.pixel_checks = None;
                dropped += 1;
            }
            if !scores && let Some(c) = &mut f.counts {
                Arc::make_mut(c).sensitivity = None;
                dropped += 1;
            }
        }
        f
    });
    let map = super::map::read(file, &mut dropped).and_then(|mut m| {
        if let Some(m) = &mut m {
            let mut records = std::mem::take(&mut m.pixel_checks);
            validate_map(Some(m))?;
            if m.unweighted {
                for (p, &s) in m.status.indexed_iter() {
                    if s == crate::records::pixel_status::FITTED
                        && (m.degrees_of_freedom[p] == 0
                            || !(m.statistic[p].is_finite() && m.statistic[p] > 0.))
                    {
                        for e in m.estimates.values_mut() {
                            e.standard_error[p] = f64::NAN;
                        }
                        if let Some(c) = records.get_mut(&(p.0 * m.status.ncols() + p.1)) {
                            c.interior.clear();
                            c.conditional_covariance.clear();
                        }
                    }
                }
            }
            let size = records.len();
            records.retain(|&i, c| {
                if !checks::weight(&m.provenance, m.unweighted, c) {
                    c.weight_counts = None;
                    dropped += 1;
                }
                let width = m.status.ncols();
                if i < m.status.len()
                    && let Some(Ok(terms)) = m.pixel(i / width, i % width)
                    && !checks::retry(&m.provenance, c, &terms)
                {
                    c.temperature = crate::records::RetryStatus::Unavailable;
                    dropped += 1;
                }
                checks::map(m, i, c)
            });
            dropped += size - records.len();
            m.pixel_checks = records;
        }
        Ok(m)
    });
    if dropped > 0 {
        let s = notice.get_or_insert_with(String::new);
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str("Some saved diagnostics were unreadable or inconsistent and have been omitted.");
    }
    let reports = ProjectReports {
        inputs: recover(notice, read(file, "results/inputs"), |_| Ok(())),
        fit: recover(notice, fit, validate_fit).map(Arc::new),
        map: recover(notice, map, |_| Ok(())).map(Arc::new),
        map_rois: recover(notice, read(file, "results/map_rois"), |_| Ok(())),
        calibration: recover(
            notice,
            read(file, "results/calibration_report"),
            validate_calibration,
        ),
    };
    let sources = [
        reports.fit.as_ref().map(|f| &f.provenance),
        reports.map.as_ref().map(|m| &m.provenance),
        reports
            .calibration
            .as_ref()
            .and_then(|c| c.provenance.as_ref()),
    ];
    for (kind, provenance) in ["fit", "map", "calibration"].into_iter().zip(sources) {
        let Some(provenance) = provenance else {
            continue;
        };
        for (i, member) in provenance.evaluations.iter().enumerate() {
            if member.evaluation.source != crate::records::EvaluationSource::Unknown {
                continue;
            }
            let path =
                format!("results/{kind}_report/provenance/evaluations/{i}/evaluation/source");
            if file.link_exists(&path)
                && let Ok(group) = file.group(&path)
                && let Ok(name) = read_str_attr(&group, "value")
            {
                source_notice(notice, &name);
            }
        }
    }
    if sources
        .into_iter()
        .flatten()
        .any(|p| p.exposure == Some(crate::records::RecordedExposure::Equal))
    {
        let detail = notice.get_or_insert_with(String::new);
        if !detail.is_empty() {
            detail.push(' ');
        }
        detail.push_str(
            "A saved analysis assumed equal exposure. Check the exposure before fitting again.",
        );
    }
    reports
}
