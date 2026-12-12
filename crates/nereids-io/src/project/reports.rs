use super::*;
use crate::records::{CalibrationReport, FitReport, MapReport};
use serde::{Serialize, de::DeserializeOwned};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Serialize, serde::Deserialize)]
pub enum PulseInput {
    Moderator([Option<f64>; 6], (f64, f64, usize, usize)),
    Gaussian(Option<f64>, Option<f64>),
    Tabulated(String),
}

#[derive(Clone, Debug, Serialize, serde::Deserialize)]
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
        let shape = m.status.dim();
        if m.estimates.len() != m.names.len()
            || m.names.iter().any(|name| !m.estimates.contains_key(name))
            || [
                m.statistic.dim(),
                m.degrees_of_freedom.dim(),
                m.iterations.dim(),
                m.termination.dim(),
                m.dropped_bins.dim(),
                m.reference_ev.dim(),
                m.max_shift.dim(),
                m.refinement_level.dim(),
            ]
            .iter()
            .any(|d| *d != shape)
            || m.estimates.values().any(|e| {
                e.value.dim() != shape
                    || e.standard_error.dim() != shape
                    || e.bound.dim() != shape
                    || e.determined.dim() != shape
                    || e.determined.iter().any(|&v| v > 1)
                    || e.bound.iter().any(|&v| v > 3)
            })
            || m.max_pre_origin_fraction
                .as_ref()
                .is_some_and(|v| v.dim() != shape)
            || m.status.iter().any(|&v| v > 8)
            || m.complete != (!m.status.iter().any(|&s| s == 8))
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
        super::fields::write(file, path, v)?;
    }
    Ok(())
}

fn read<T: DeserializeOwned>(file: &hdf5::File, path: &str) -> Result<Option<T>, IoError> {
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
    ron::de::from_bytes(&bytes)
        .map(Some)
        .map_err(|e| hdf5_err(path, e))
}

pub(super) fn save(file: &hdf5::File, r: &ProjectReports) -> Result<(), IoError> {
    validate(r)?;
    write(file, "results/inputs", r.inputs.as_ref())?;
    write(file, "results/fit_report", r.fit.as_deref())?;
    if let Some(map) = &r.map {
        super::map::save(file, map)?;
    }
    write(file, "results/map_rois", r.map_rois.as_ref())?;
    write(file, "results/calibration_report", r.calibration.as_ref())
}

pub(super) fn load(file: &hdf5::File) -> Result<ProjectReports, IoError> {
    let reports = ProjectReports {
        inputs: read(file, "results/inputs")?,
        fit: read(file, "results/fit_report")?,
        map: super::map::read(file)?.map(Arc::new),
        map_rois: read(file, "results/map_rois")?,
        calibration: read(file, "results/calibration_report")?,
    };
    validate(&reports)?;
    Ok(reports)
}
