//! Export spatial mapping results to TIFF, HDF5, and Markdown formats.

use std::path::Path;

use ndarray::Array2;

use crate::error::IoError;

pub const SCHEMA_VERSION: &str = "2.2";

fn escape_md_cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

/// Write areal density in atoms/barn as a float32 TIFF image.
///
/// An existing `{label}_density.tiff` in `path` is replaced.
pub fn export_density_tiff(path: &Path, data: &Array2<f64>, label: &str) -> Result<(), IoError> {
    export_map_tiff(path, data, &format!("{label}_density"))
}

/// Export a single 2D map as a 32-bit float TIFF file.
///
/// The file is named `{name}.tiff` inside `path`.
/// An existing file at that destination is replaced.
pub fn export_map_tiff(path: &Path, data: &Array2<f64>, name: &str) -> Result<(), IoError> {
    let filename = path.join(format!("{name}.tiff"));
    let file = std::fs::File::create(&filename)
        .map_err(|e| IoError::TiffEncode(format!("cannot create {}: {e}", filename.display())))?;
    let mut encoder =
        tiff::encoder::TiffEncoder::new(file).map_err(|e| IoError::TiffEncode(e.to_string()))?;

    let (height, width) = (data.shape()[0] as u32, data.shape()[1] as u32);

    let pixels: Vec<f32> = data.iter().map(|&v| v as f32).collect();
    encoder
        .write_image::<tiff::encoder::colortype::Gray32Float>(width, height, &pixels)
        .map_err(|e| IoError::TiffEncode(e.to_string()))?;

    Ok(())
}

fn map_keys(labels: &[String], max_bytes: usize) -> Vec<String> {
    let mut reserved = std::collections::HashSet::new();
    let keep: Vec<_> = labels
        .iter()
        .map(|name| {
            name.len() <= max_bytes
                && !matches!(name.as_str(), "" | "." | "..")
                && !name.contains(['/', '\\'])
                && !name.chars().any(char::is_control)
                && reserved.insert(name.to_lowercase())
        })
        .collect();
    let mut next = 0;
    labels
        .iter()
        .zip(keep)
        .map(|(label, keep)| {
            if keep {
                return label.clone();
            }
            loop {
                next += 1;
                let key = format!("group-{next}");
                if reserved.insert(key.clone()) {
                    return key;
                }
            }
        })
        .collect()
}

/// Return distinct label keys that leave room for the TIFF density suffix.
pub fn density_tiff_keys(labels: &[String]) -> Vec<String> {
    map_keys(labels, 255 - "_density.tiff".len())
}

/// Write fitted maps and named statistics to an HDF5 file.
///
/// Density and uncertainty datasets carry a `label` attribute. Unsafe or
/// colliding names use numbered keys. Convergence is stored as zero or one.
/// Optional free-gas effective temperatures are in kelvin.
/// An existing file at `path` is replaced.
#[cfg(feature = "hdf5")]
pub fn export_fit_maps_hdf5(
    path: &Path,
    density_maps: &[Array2<f64>],
    uncertainty_maps: &[Array2<f64>],
    statistics: &[(&str, &Array2<f64>)],
    converged_map: &Array2<bool>,
    labels: &[String],
    temperature_map: Option<&Array2<f64>>,
) -> Result<(), IoError> {
    export_labeled_maps_hdf5(
        path,
        density_maps,
        uncertainty_maps,
        statistics,
        converged_map,
        labels,
        temperature_map.map(|map| (map, nereids_core::records::TEMPERATURE_MODEL)),
    )
}

/// Write maps with the temperature model recorded by the fit.
///
/// An existing file at `path` is replaced.
#[cfg(feature = "hdf5")]
pub fn export_labeled_maps_hdf5(
    path: &Path,
    density_maps: &[Array2<f64>],
    uncertainty_maps: &[Array2<f64>],
    statistics: &[(&str, &Array2<f64>)],
    converged_map: &Array2<bool>,
    labels: &[String],
    temperature_map: Option<(&Array2<f64>, &str)>,
) -> Result<(), IoError> {
    check_shapes(
        density_maps
            .iter()
            .chain(uncertainty_maps)
            .chain(statistics.iter().map(|(_, data)| *data))
            .chain(temperature_map.map(|(data, _)| data)),
        converged_map,
    )?;
    let names: Vec<_> = (0..density_maps.len().max(uncertainty_maps.len()))
        .map(|i| {
            labels
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("isotope_{i}"))
        })
        .collect();
    let keys = map_keys(&names, usize::MAX);
    let labels = names
        .iter()
        .zip(&keys)
        .map(|(name, key)| {
            name.parse::<hdf5::types::VarLenUnicode>()
                .map_err(|e| IoError::Hdf5Error(format!("invalid label for {key}: {e}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let file = hdf5::File::create(path).map_err(|e| IoError::Hdf5Error(format!("create: {e}")))?;
    for (kind, maps) in [("density", density_maps), ("uncertainty", uncertainty_maps)] {
        let group = file
            .create_group(kind)
            .map_err(|e| IoError::Hdf5Error(format!("create group /{kind}: {e}")))?;
        for (i, map) in maps.iter().enumerate() {
            let key = &keys[i];
            let data: Vec<f64> = map.iter().copied().collect();
            group
                .new_dataset::<f64>()
                .shape(map.dim())
                .create(key.as_str())
                .and_then(|ds| {
                    ds.write_raw(&data)?;
                    ds.new_attr::<hdf5::types::VarLenUnicode>()
                        .shape(())
                        .create("label")?
                        .write_scalar(&labels[i])
                })
                .map_err(|e| IoError::Hdf5Error(format!("write /{kind}/{key}: {e}")))?;
        }
    }

    for &(name, map) in statistics {
        let data: Vec<f64> = map.iter().copied().collect();
        file.new_dataset::<f64>()
            .shape(map.dim())
            .create(name)
            .and_then(|ds| ds.write_raw(&data))
            .map_err(|e| IoError::Hdf5Error(format!("write /{name}: {e}")))?;
    }

    {
        let shape = [converged_map.shape()[0], converged_map.shape()[1]];
        let data: Vec<u8> = converged_map.iter().map(|&b| u8::from(b)).collect();
        file.new_dataset::<u8>()
            .shape(shape)
            .create("converged")
            .and_then(|ds| ds.write_raw(&data))
            .map_err(|e| IoError::Hdf5Error(format!("write /converged: {e}")))?;
    }

    if let Some((t_map, model)) = temperature_map {
        let model = model
            .parse::<hdf5::types::VarLenUnicode>()
            .map_err(|e| IoError::Hdf5Error(format!("invalid temperature model: {e}")))?;
        let shape = [t_map.shape()[0], t_map.shape()[1]];
        let data: Vec<f64> = t_map.iter().copied().collect();
        file.new_dataset::<f64>()
            .shape(shape)
            .create("temperature")
            .and_then(|ds| {
                ds.write_raw(&data)?;
                ds.new_attr::<hdf5::types::VarLenUnicode>()
                    .shape(())
                    .create("temperature_model")?
                    .write_scalar(&model)
            })
            .map_err(|e| IoError::Hdf5Error(format!("write /temperature: {e}")))?;
    }

    Ok(())
}

/// Export a Markdown summary report of the spatial mapping results.
///
/// An existing file at `path` is replaced.
pub fn export_markdown_report(
    path: &Path,
    labels: &[String],
    density_maps: &[Array2<f64>],
    converged_map: &Array2<bool>,
    n_converged: usize,
    n_total: usize,
    provenance: &[(String, String)],
) -> Result<(), IoError> {
    export_markdown_summary(
        path,
        labels,
        density_maps,
        converged_map,
        PixelSummary::Saved {
            converged: Some(n_converged),
            total: (n_total > 0).then_some(n_total),
            failed: None,
        },
        provenance,
    )
}

/// Counts available from individual fits or from a saved summary.
#[derive(Clone, Copy, Debug)]
pub enum PixelSummary {
    Detailed(crate::records::PixelCounts),
    Saved {
        converged: Option<usize>,
        total: Option<usize>,
        failed: Option<usize>,
    },
}

pub fn saved_total(
    total: Option<usize>,
    converged: Option<usize>,
    failed: Option<usize>,
) -> Option<usize> {
    let known = converged
        .unwrap_or_default()
        .checked_add(failed.unwrap_or_default())?;
    total.filter(|&n| n > 0 && n >= known)
}

impl std::fmt::Display for PixelSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Detailed(c) => write!(
                f,
                "Optimizer converged: {} · stopped at round-off: {} · failed: {} · masked: {} · cancelled or unvisited: {}\nAmong converged and round-off fits: {} on a bound · {} with undetermined parameters. These counts can overlap.",
                c.converged,
                c.roundoff,
                c.failed,
                c.masked,
                c.unfinished,
                c.on_bound,
                c.not_estimable
            ),
            Self::Saved {
                converged,
                total,
                failed,
            } => {
                if let Some(n) = converged {
                    write!(f, "Optimizer converged: {n}")?;
                } else {
                    f.write_str("Optimizer converged: unknown")?;
                }
                if let Some(n) = saved_total(*total, *converged, *failed) {
                    write!(f, " / {n}")?;
                }
                if let Some(n) = failed {
                    write!(f, " · failed: {n}")?;
                }
                f.write_str(". Other pixel outcomes unavailable.")
            }
        }
    }
}

/// Population and weighting of the density statistics.
pub const MAP_STATISTICS: &str = "Equal-weight statistics use finite values from converged pixels, including those on a bound and excluding stops at round-off. Pixel errors may be correlated.";

fn check_shapes<'a>(
    maps: impl Iterator<Item = &'a Array2<f64>>,
    converged: &Array2<bool>,
) -> Result<(), IoError> {
    let mut shape = (converged.dim() != (0, 0)).then_some(converged.dim());
    for map in maps {
        if *shape.get_or_insert(map.dim()) != map.dim() {
            return Err(IoError::InvalidParameter(
                "Detector dimensions do not match.".into(),
            ));
        }
    }
    Ok(())
}

/// Write pixel outcomes and density statistics to a Markdown report.
///
/// An existing file at `path` is replaced.
pub fn export_markdown_summary(
    path: &Path,
    labels: &[String],
    density_maps: &[Array2<f64>],
    converged_map: &Array2<bool>,
    outcomes: PixelSummary,
    provenance: &[(String, String)],
) -> Result<(), IoError> {
    check_shapes(density_maps.iter(), converged_map)?;
    let outcomes = outcomes.to_string().replace('\n', "\n- ");
    let mut report = format!(
        "# NEREIDS Spatial Mapping Report\n\nSchema {SCHEMA_VERSION} · NEREIDS {}\n\n## Pixel counts\n\n- {outcomes}\n\n{MAP_STATISTICS}\n\n",
        env!("CARGO_PKG_VERSION")
    );

    report.push_str("## Bulk areal density by fit group\n\n");
    report.push_str("| Fit group | Mean bulk density (atoms/barn) | Std Dev |\n");
    report.push_str("|---------|--------------------------|----------|\n");
    for (i, map) in density_maps.iter().enumerate() {
        let label = escape_md_cell(labels.get(i).map_or("unknown", |s| s.as_str()));
        let conv_vals: Vec<f64> = map
            .iter()
            .zip(converged_map.iter())
            .filter(|&(_, &conv)| conv)
            .map(|(&d, _)| d)
            .filter(|d| d.is_finite())
            .collect();
        if conv_vals.is_empty() {
            report.push_str(&format!("| {label} | N/A | N/A |\n"));
        } else {
            let mean: f64 = conv_vals.iter().sum::<f64>() / conv_vals.len() as f64;
            let variance: f64 =
                conv_vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / conv_vals.len() as f64;
            let std_dev = variance.sqrt();
            report.push_str(&format!("| {label} | {mean:.6e} | {std_dev:.6e} |\n"));
        }
    }
    report.push('\n');

    if !provenance.is_empty() {
        report.push_str("## Provenance Log\n\n");
        report.push_str("| Time | Event |\n");
        report.push_str("|------|-------|\n");
        for (timestamp, message) in provenance {
            let ts = escape_md_cell(timestamp);
            let msg = escape_md_cell(message);
            report.push_str(&format!("| {ts} | {msg} |\n"));
        }
        report.push('\n');
    }

    std::fs::write(path, report).map_err(|e| {
        IoError::WriteError(format!("cannot write report to {}: {e}", path.display()))
    })?;

    Ok(())
}

/// Attach fitted error classifications to the HDF5 map export.
///
/// Names and checks are JSON byte arrays. Target indices refer to the names in order.
/// Bound planes use zero for free, one for lower, two for upper and three for a held value.
#[cfg(feature = "hdf5")]
pub fn export_error_records(
    path: &Path,
    map: &crate::records::MapReport,
    summary: &[u8],
) -> Result<(), IoError> {
    let failure = |e: hdf5::Error| IoError::Hdf5Error(e.to_string());
    let file = hdf5::File::open_rw(path).map_err(failure)?;
    let group = file.create_group("errors").map_err(failure)?;
    let write = |name: &str, bytes: &[u8]| {
        group
            .new_dataset_builder()
            .with_data(bytes)
            .deflate(4)
            .create(name)
            .map_err(failure)
    };
    let json = |e: serde_json::Error| IoError::WriteError(e.to_string());
    write("summary", summary)?;
    write("names", &serde_json::to_vec(&map.names).map_err(json)?)?;
    write(
        "pixel_checks",
        &serde_json::to_vec(&map.pixel_checks).map_err(json)?,
    )?;
    let plane = |name: &str, values: &Array2<u8>| {
        group
            .new_dataset::<u8>()
            .shape(values.dim())
            .create(name)
            .and_then(|ds| ds.write_raw(&values.iter().copied().collect::<Vec<_>>()))
            .map_err(failure)
    };
    plane("status", &map.status)?;
    for (i, name) in map.names.iter().enumerate() {
        plane(&format!("bound_{i}"), &map.estimates[name].bound)?;
    }
    Ok(())
}
