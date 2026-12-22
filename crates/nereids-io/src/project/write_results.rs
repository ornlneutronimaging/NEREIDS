use super::*;

fn plane(group: &hdf5::Group, name: &str, map: &Array2<f64>) -> Result<(), IoError> {
    let shape = [map.nrows(), map.ncols()];
    let data: Vec<_> = map.iter().copied().collect();
    group
        .new_dataset::<f64>()
        .shape(shape)
        .chunk(shape)
        .deflate(4)
        .create(name)
        .and_then(|ds| ds.write_raw(&data))
        .map_err(|e| hdf5_err(&format!("{}/{name}", group.name()), e))
}

pub(super) fn write_results(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let results = file
        .create_group("results")
        .map_err(|e| hdf5_err("create /results", e))?;

    for (key, maps) in [
        ("density", &snap.density_maps),
        ("uncertainty", &snap.uncertainty_maps),
    ] {
        let Some(maps) = maps else { continue };
        let group = results
            .create_group(key)
            .map_err(|e| hdf5_err(&format!("create /results/{key}"), e))?;
        let labels = snap.result_isotope_labels.as_deref().unwrap_or_default();
        for (i, map) in maps.iter().enumerate() {
            let name = labels
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("isotope_{i}"));
            plane(&group, &name, map)?;
        }
    }
    if let Some(map) = &snap.chi_squared_map {
        plane(&results, "chi_squared", map)?;
    }

    if let Some(ref conv) = snap.converged_map {
        let shape = [conv.shape()[0], conv.shape()[1]];
        let data: Vec<u8> = conv.iter().map(|&b| u8::from(b)).collect();
        results
            .new_dataset::<u8>()
            .shape(shape)
            .chunk(shape)
            .deflate(4)
            .create("converged")
            .and_then(|ds| ds.write_raw(&data))
            .map_err(|e| hdf5_err("/results/converged", e))?;
    }

    for (name, map) in [
        ("temperature", &snap.temperature_map),
        ("temperature_uncertainty", &snap.temperature_uncertainty_map),
        ("anorm", &snap.anorm_map),
    ] {
        if let Some(map) = map {
            plane(&results, name, map)?;
        }
    }
    let coefficients =
        |key: &str, labels: [&str; 3], maps: &[Array2<f64>]| -> Result<(), IoError> {
            let group = results
                .create_group(key)
                .map_err(|e| hdf5_err(&format!("create /results/{key}"), e))?;
            for (i, label) in labels.into_iter().enumerate() {
                plane(&group, label, &maps[i])?;
            }
            Ok(())
        };
    if let Some(maps) = &snap.background_maps {
        coefficients("background", ["back_a", "back_b", "back_c"], maps)?;
    }

    if let Some(bl) = snap.baseline_global {
        results
            .new_dataset::<f64>()
            .shape([3])
            .create("baseline_global")
            .and_then(|ds| ds.write_raw(&bl))
            .map_err(|e| hdf5_err("/results/baseline_global", e))?;
    }
    if let Some(e_ref) = snap.baseline_e_ref_ev {
        write_attr::<f64>(&results, "baseline_e_ref_ev", e_ref)?;
    }

    if let Some(maps) = &snap.baseline_maps {
        coefficients("baseline", ["b0", "b1", "b2"], maps)?;
    }

    if let Some(nc) = snap.n_converged {
        write_attr::<u64>(&results, "n_converged", nc as u64)?;
    }
    if let Some(nt) = snap.n_total {
        write_attr::<u64>(&results, "n_total", nt as u64)?;
    }
    if let Some(nf) = snap.n_failed {
        write_attr::<u64>(&results, "n_failed", nf as u64)?;
    }

    if let Some(ref labels) = snap.result_isotope_labels
        && !labels.is_empty()
    {
        let vlu: Vec<VarLenUnicode> = labels
            .iter()
            .map(|s| {
                s.parse()
                    .map_err(|e| hdf5_err("parse VarLenUnicode label", e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        results
            .new_dataset::<VarLenUnicode>()
            .shape([labels.len()])
            .create("result_isotopes")
            .and_then(|ds| ds.write_raw(&vlu))
            .map_err(|e| hdf5_err("/results/result_isotopes", e))?;
    }

    if let Some(ref densities) = snap.single_fit_densities {
        let sf = results
            .create_group("single_fit")
            .map_err(|e| hdf5_err("create /results/single_fit", e))?;
        sf.new_dataset::<f64>()
            .shape([densities.len()])
            .create("densities")
            .and_then(|ds| ds.write_raw(densities))
            .map_err(|e| hdf5_err("/results/single_fit/densities", e))?;
        if let Some(ref unc) = snap.single_fit_uncertainties {
            sf.new_dataset::<f64>()
                .shape([unc.len()])
                .create("uncertainties")
                .and_then(|ds| ds.write_raw(unc))
                .map_err(|e| hdf5_err("/results/single_fit/uncertainties", e))?;
        }
        if let Some(chi2) = snap.single_fit_chi_squared {
            write_attr::<f64>(&sf, "chi_squared", chi2)?;
        }
        if let Some(temp) = snap.single_fit_temperature {
            write_attr::<f64>(&sf, "temperature_k", temp)?;
        }
        if let Some(temp_unc) = snap.single_fit_temperature_unc {
            write_attr::<f64>(&sf, "temperature_k_unc", temp_unc)?;
        }
        if let Some(iterations) = snap.single_fit_iterations {
            write_attr::<u32>(&sf, "iterations", iterations as u32)?;
        }
        if let Some(conv) = snap.single_fit_converged {
            write_bool_attr(&sf, "converged", conv)?;
        }
        if let Some((py, px)) = snap.single_fit_pixel {
            write_attr::<u32>(&sf, "pixel_y", py as u32)?;
            write_attr::<u32>(&sf, "pixel_x", px as u32)?;
        }
        if let Some(ref labels) = snap.single_fit_labels {
            let vlu: Vec<VarLenUnicode> = labels
                .iter()
                .map(|s| s.parse().map_err(|e| hdf5_err("parse single_fit label", e)))
                .collect::<Result<Vec<_>, _>>()?;
            sf.new_dataset::<VarLenUnicode>()
                .shape([labels.len()])
                .create("isotope_labels")
                .and_then(|ds| ds.write_raw(&vlu))
                .map_err(|e| hdf5_err("/results/single_fit/isotope_labels", e))?;
        }
        if let Some(anorm) = snap.single_fit_anorm {
            write_attr::<f64>(&sf, "anorm", anorm)?;
        }
        if let Some(bg) = snap.single_fit_background {
            sf.new_dataset::<f64>()
                .shape([3])
                .create("background")
                .and_then(|ds| ds.write_raw(&bg))
                .map_err(|e| hdf5_err("/results/single_fit/background", e))?;
        }
        if let Some(bl) = snap.single_fit_baseline {
            sf.new_dataset::<f64>()
                .shape([3])
                .create("baseline")
                .and_then(|ds| ds.write_raw(&bl))
                .map_err(|e| hdf5_err("/results/single_fit/baseline", e))?;
        }
        if let Some(e_ref) = snap.single_fit_baseline_e_ref_ev {
            write_attr::<f64>(&sf, "baseline_e_ref_ev", e_ref)?;
        }
    }

    Ok(())
}
