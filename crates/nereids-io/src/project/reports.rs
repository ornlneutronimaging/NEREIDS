use super::*;
use crate::records::{CalibrationReport, FitReport, MapReport};
use serde::{Serialize, de::DeserializeOwned};
use std::sync::Arc;

#[derive(Debug, Default)]
pub struct ProjectReports {
    pub fit: Option<Arc<FitReport>>,
    pub map: Option<Arc<MapReport>>,
    pub calibration: Option<CalibrationReport>,
}

fn valid_fit(f: &FitReport) -> bool {
    let bins = f.predicted.len();
    let expected_bins = f.provenance.axis.values.len().checked_sub(usize::from(
        f.provenance.axis.kind == crate::spectrum::SpectrumValueKind::BinEdges,
    ));
    expected_bins == Some(bins)
        && f.residuals.values.len() == bins
        && match (&f.counts, f.provenance.settings.path) {
            (Some(c), crate::settings::FitPath::Counts) => [
                c.open.len(),
                c.sample.len(),
                c.expected_open.len(),
                c.expected_sample.len(),
                c.scaled_open.len(),
                c.observed_transmission.len(),
                c.open_residuals.values.len(),
                c.sample_residuals.values.len(),
            ]
            .into_iter()
            .all(|len| len == bins),
            (None, crate::settings::FitPath::Transmission) => true,
            _ => false,
        }
}

fn validate(reports: &ProjectReports) -> Result<(), IoError> {
    if reports.fit.as_deref().is_some_and(|f| !valid_fit(f)) {
        return Err(hdf5_err(
            "results/fit_report",
            "inconsistent spectrum dimensions or fit path",
        ));
    }
    if let Some(m) = &reports.map {
        let shape = m.pixels.dim();
        let masked = m.pixels.iter().filter(|p| p.is_none()).count();
        let fitted = m.pixels.iter().flatten().filter(|r| r.is_ok()).count();
        if m.statistic.dim() != shape
            || m.degrees_of_freedom.dim() != shape
            || m.estimates
                .values()
                .any(|e| e.value.dim() != shape || e.standard_error.dim() != shape)
            || m.status_counts.get("masked").copied().unwrap_or(0) != masked
            || m.status_counts.get("fitted").copied().unwrap_or(0) != fitted
            || m.pixels.indexed_iter().any(|(p, r)| {
                r.as_ref().and_then(|r| r.as_ref().ok()).is_some_and(|f| {
                    !valid_fit(f)
                        || f.provenance.settings.path != m.provenance.settings.path
                        || !matches!(f.selection,crate::records::Selection::Pixel(y,x) if (y,x)==p)
                })
            })
        {
            return Err(hdf5_err(
                "results/map_report",
                "inconsistent detector dimensions, pixel identities or fit counts",
            ));
        }
    }
    if let Some(r) = &reports.calibration {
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
        let bytes = ron::ser::to_string(v).map_err(|e| hdf5_err(path, e))?;
        file.new_dataset_builder()
            .with_data(bytes.as_bytes())
            .deflate(4)
            .create(path)
            .map_err(|e| hdf5_err(path, e))?;
    }
    Ok(())
}

fn read<T: DeserializeOwned>(file: &hdf5::File, path: &str) -> Result<Option<T>, IoError> {
    if !file.link_exists(path) {
        return Ok(None);
    }
    let bytes = file
        .dataset(path)
        .and_then(|ds| ds.read_raw::<u8>())
        .map_err(|e| hdf5_err(path, e))?;
    ron::de::from_bytes(&bytes)
        .map(Some)
        .map_err(|e| hdf5_err(path, e))
}

pub(super) fn save(file: &hdf5::File, r: &ProjectReports) -> Result<(), IoError> {
    validate(r)?;
    write(file, "results/fit_report", r.fit.as_deref())?;
    write(file, "results/map_report", r.map.as_deref())?;
    write(file, "results/calibration_report", r.calibration.as_ref())
}

pub(super) fn load(file: &hdf5::File) -> Result<ProjectReports, IoError> {
    let reports = ProjectReports {
        fit: read(file, "results/fit_report")?,
        map: read(file, "results/map_report")?,
        calibration: read(file, "results/calibration_report")?,
    };
    validate(&reports)?;
    Ok(reports)
}
