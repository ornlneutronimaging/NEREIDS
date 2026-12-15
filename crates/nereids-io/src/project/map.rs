use super::{IoError, hdf5_err, read_str_attr, write_str_attr};
use crate::records::{EstimateMap, MapReport, Provenance};
use hdf5::{Group, H5Type};
use ndarray::Array2;
use std::collections::BTreeMap;

fn error(e: impl std::fmt::Display) -> IoError {
    hdf5_err("results/map_report", e)
}
fn store<T: H5Type + Clone>(g: &Group, name: &str, values: &Array2<T>) -> Result<(), IoError> {
    let values = values.as_standard_layout();
    g.new_dataset::<T>()
        .shape(values.dim())
        .deflate(4)
        .create(name)
        .and_then(|d| d.write_raw(values.as_slice().unwrap()))
        .map_err(error)
}
fn load<T: H5Type>(
    g: &Group,
    name: &str,
    expected: Option<(usize, usize)>,
) -> Result<Array2<T>, IoError> {
    let ds = g.dataset(name).map_err(error)?;
    let dims = ds.shape();
    let [h, w] = dims.as_slice() else {
        return Err(error("expected a two-dimensional detector plane"));
    };
    if expected.is_some_and(|shape| shape != (*h, *w)) {
        return Err(error("inconsistent detector plane dimensions"));
    }
    Array2::from_shape_vec((*h, *w), ds.read_raw().map_err(error)?).map_err(error)
}

pub(super) fn save(file: &hdf5::File, m: &MapReport) -> Result<(), IoError> {
    if !m.planes_match() {
        return Err(error("inconsistent detector dimensions"));
    }
    let totals = crate::records::counts_by_status(&m.status).map_err(error)?;
    let g = file.create_group("results/map_report").map_err(error)?;
    super::write_bool_attr(&g, "complete", m.complete)?;
    if let Some(warning) = &m.weight_warning {
        write_str_attr(&g, "weight_warning", warning)?;
    }
    if let Some(warning) = &m.region_warning {
        write_str_attr(&g, "region_warning", warning)?;
    }
    if let Some(workers) = m.threads_used {
        super::write_u64_attr(&g, "threads_used", workers as u64)?;
    }
    super::write_bool_attr(&g, "unweighted", m.unweighted)?;
    super::fields::write(&g, "provenance", &m.provenance)?;
    super::fields::write(&g, "default_bound_parameters", &m.default_bound_parameters)?;
    super::fields::write(
        &g,
        "held_default_bound_parameters",
        &m.held_default_bound_parameters,
    )?;
    super::fields::write(&g, "held_bound_parameters", &m.held_bound_parameters)?;
    store(&g, "uniform_fallback_bins", &m.uniform_fallback_bins)?;
    g.new_dataset_builder()
        .with_data(
            &m.domain_excluded
                .iter()
                .copied()
                .map(u8::from)
                .collect::<Vec<_>>(),
        )
        .create("domain_excluded")
        .map_err(error)?;
    if !m.pixel_checks.is_empty() {
        let data = serde_json::to_vec(&m.pixel_checks).map_err(error)?;
        g.new_dataset_builder()
            .with_data(&data)
            .deflate(4)
            .create("pixel_checks")
            .map_err(error)?;
    }
    if !m.parameter_names.is_empty() {
        let data = serde_json::to_vec(&m.parameter_names).map_err(error)?;
        g.new_dataset_builder()
            .with_data(&data)
            .create("parameter_names")
            .map_err(error)?;
    }
    if !m.solver_failures.is_empty() {
        let data = serde_json::to_vec(&m.solver_failures).map_err(error)?;
        g.new_dataset_builder()
            .with_data(&data)
            .create("solver_failures")
            .map_err(error)?;
    }
    if !m.stop_messages.is_empty() {
        let data = serde_json::to_vec(&m.stop_messages).map_err(error)?;
        g.new_dataset_builder()
            .with_data(&data)
            .create("stop_messages")
            .map_err(error)?;
    }
    if !m.failure_messages.is_empty() {
        let messages = serde_json::to_vec(&m.failure_messages).map_err(error)?;
        g.new_dataset_builder()
            .with_data(&messages)
            .create("failure_messages")
            .map_err(error)?;
    }
    let counts = g.create_group("status_counts").map_err(error)?;
    for (key, &n) in &totals {
        super::write_u64_attr(&counts, key, n as u64)?;
    }
    let params = g.create_group("parameters").map_err(error)?;
    for (i, name) in m.names.iter().enumerate() {
        let p = params.create_group(&i.to_string()).map_err(error)?;
        write_str_attr(&p, "name", name)?;
        let v = &m.estimates[name];
        store(&p, "value", &v.value)?;
        store(&p, "standard_error", &v.standard_error)?;
        store(&p, "bound", &v.bound)?;
        store(&p, "determined", &v.determined)?;
    }
    store(&g, "status", &m.status)?;
    store(&g, "statistic", &m.statistic)?;
    store(&g, "degrees_of_freedom", &m.degrees_of_freedom)?;
    store(&g, "iterations", &m.iterations)?;
    store(&g, "refinement_level", &m.refinement_level)?;
    store(&g, "termination", &m.termination)?;
    store(&g, "dropped_bins", &m.dropped_bins)?;
    store(&g, "max_shift", &m.max_shift)?;
    if let Some(values) = &m.max_pre_origin_fraction {
        store(&g, "max_pre_origin_fraction", values)?;
    }
    store(&g, "reference_ev", &m.reference_ev)
}

pub(super) fn read(file: &hdf5::File, dropped: &mut usize) -> Result<Option<MapReport>, IoError> {
    if !file.link_exists("results/map_report") {
        return Ok(None);
    }
    if file.loc_type_by_name("results/map_report").map_err(error)? == hdf5::LocationType::Dataset {
        return Err(error(
            "Could not read the saved text map. Keep the original file and rerun the map under a new name.",
        ));
    }
    let g = file.group("results/map_report").map_err(error)?;
    let provenance: Provenance = super::fields::read(&g, "provenance")?;
    let status = load(&g, "status", None)?;
    let dim = Some(status.dim());
    let params = g.group("parameters").map_err(error)?;
    let mut names = Vec::new();
    let mut estimates = BTreeMap::new();
    for i in 0..params.len() {
        let p = params.group(&i.to_string()).map_err(error)?;
        let name = read_str_attr(&p, "name")?;
        names.push(name.clone());
        let map = EstimateMap {
            value: load(&p, "value", dim)?,
            standard_error: load(&p, "standard_error", dim)?,
            bound: load(&p, "bound", dim)?,
            determined: load(&p, "determined", dim)?,
        };
        if estimates.insert(name, map).is_some() {
            return Err(error("duplicate estimate name"));
        }
    }
    let status_counts = crate::records::counts_by_status(&status).map_err(error)?;
    Ok(Some(MapReport {
        pixel_checks: if g.link_exists("pixel_checks") {
            g.dataset("pixel_checks")
                .and_then(|d| d.read_raw::<u8>())
                .ok()
                .and_then(|bytes| serde_json::from_slice(&bytes).ok())
                .unwrap_or_else(|| {
                    *dropped += 1;
                    BTreeMap::new()
                })
        } else {
            BTreeMap::new()
        },
        default_bound_parameters: if g.link_exists("default_bound_parameters") {
            super::fields::read(&g, "default_bound_parameters")?
        } else {
            vec![]
        },
        weight_warning: super::optional_attr(&g, "weight_warning", read_str_attr)?,
        region_warning: super::optional_attr(&g, "region_warning", read_str_attr)?,
        complete: super::read_bool_attr(&g, "complete")?,
        threads_used: super::optional_attr(&g, "threads_used", super::read_u64_attr)?
            .map(usize::try_from)
            .transpose()
            .map_err(error)?,
        unweighted: super::read_bool_attr(&g, "unweighted")?,
        provenance: provenance.into(),
        names,
        estimates,
        status,
        status_counts,
        held_bound_parameters: if g.link_exists("held_bound_parameters") {
            super::fields::read(&g, "held_bound_parameters")?
        } else {
            vec![]
        },
        held_default_bound_parameters: if g.link_exists("held_default_bound_parameters") {
            super::fields::read(&g, "held_default_bound_parameters")?
        } else {
            vec![]
        },
        parameter_names: if g.link_exists("parameter_names") {
            let data = g
                .dataset("parameter_names")
                .and_then(|d| d.read_raw::<u8>())
                .map_err(error)?;
            serde_json::from_slice(&data).map_err(error)?
        } else {
            vec![]
        },
        uniform_fallback_bins: if g.link_exists("uniform_fallback_bins") {
            load(&g, "uniform_fallback_bins", dim)?
        } else {
            Array2::zeros(dim.unwrap())
        },
        solver_failures: if g.link_exists("solver_failures") {
            let data = g
                .dataset("solver_failures")
                .and_then(|d| d.read_raw::<u8>())
                .map_err(error)?;
            serde_json::from_slice(&data).map_err(error)?
        } else {
            BTreeMap::new()
        },
        failure_messages: if g.link_exists("failure_messages") {
            let data = g
                .dataset("failure_messages")
                .and_then(|d| d.read_raw::<u8>())
                .map_err(error)?;
            serde_json::from_slice(&data).map_err(error)?
        } else {
            BTreeMap::new()
        },
        statistic: load(&g, "statistic", dim)?,
        degrees_of_freedom: load(&g, "degrees_of_freedom", dim)?,
        iterations: load(&g, "iterations", dim)?,
        refinement_level: load(&g, "refinement_level", dim)?,
        termination: load(&g, "termination", dim)?,
        stop_messages: if g.link_exists("stop_messages") {
            let data = g
                .dataset("stop_messages")
                .and_then(|d| d.read_raw::<u8>())
                .map_err(error)?;
            serde_json::from_slice(&data).map_err(error)?
        } else {
            BTreeMap::new()
        },
        dropped_bins: load(&g, "dropped_bins", dim)?,
        max_shift: load(&g, "max_shift", dim)?,
        max_pre_origin_fraction: if g.link_exists("max_pre_origin_fraction") {
            Some(load(&g, "max_pre_origin_fraction", dim)?)
        } else {
            None
        },
        reference_ev: load(&g, "reference_ev", dim)?,
        domain_excluded: g
            .dataset("domain_excluded")
            .and_then(|ds| ds.read_raw::<u8>())
            .map_err(error)?
            .into_iter()
            .map(|v| v != 0)
            .collect(),
    }))
}
