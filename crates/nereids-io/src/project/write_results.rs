use super::*;
pub(super) fn write_results(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    let results = file
        .create_group("results")
        .map_err(|e| hdf5_err("create /results", e))?;

    if snap.density_maps.is_some() {
        let metric =
            ron::to_string(&snap.saved_map_metric).map_err(|e| hdf5_err("saved map metric", e))?;
        write_str_attr(&results, "saved_map_metric", &metric)?;
    }
    if snap.single_fit_densities.is_some() {
        let metric = ron::to_string(&snap.saved_metric).map_err(|e| hdf5_err("saved metric", e))?;
        write_str_attr(&results, "saved_metric", &metric)?;
    }
    if let Some(ref maps) = snap.density_maps {
        let density = results
            .create_group("density")
            .map_err(|e| hdf5_err("create /results/density", e))?;
        let labels = snap.result_isotope_labels.as_deref().unwrap_or_default();
        for (i, map) in maps.iter().enumerate() {
            let name = labels
                .get(i)
                .map_or_else(|| format!("isotope_{i}"), |s| s.clone());
            let shape = [map.shape()[0], map.shape()[1]];
            let data: Vec<f64> = map.iter().copied().collect();
            density
                .new_dataset::<f64>()
                .shape(shape)
                .chunk(shape)
                .deflate(4)
                .create(name.as_str())
                .and_then(|ds| ds.write_raw(&data))
                .map_err(|e| hdf5_err(&format!("/results/density/{name}"), e))?;
        }
    }

    if let Some(ref maps) = snap.uncertainty_maps {
        let unc = results
            .create_group("uncertainty")
            .map_err(|e| hdf5_err("create /results/uncertainty", e))?;
        let labels = snap.result_isotope_labels.as_deref().unwrap_or_default();
        for (i, map) in maps.iter().enumerate() {
            let name = labels
                .get(i)
                .map_or_else(|| format!("isotope_{i}"), |s| s.clone());
            let shape = [map.shape()[0], map.shape()[1]];
            let data: Vec<f64> = map.iter().copied().collect();
            unc.new_dataset::<f64>()
                .shape(shape)
                .chunk(shape)
                .deflate(4)
                .create(name.as_str())
                .and_then(|ds| ds.write_raw(&data))
                .map_err(|e| hdf5_err(&format!("/results/uncertainty/{name}"), e))?;
        }
    }

    if let Some(ref chi2) = snap.chi_squared_map {
        let shape = [chi2.shape()[0], chi2.shape()[1]];
        let data: Vec<f64> = chi2.iter().copied().collect();
        results
            .new_dataset::<f64>()
            .shape(shape)
            .chunk(shape)
            .deflate(4)
            .create("chi_squared")
            .and_then(|ds| ds.write_raw(&data))
            .map_err(|e| hdf5_err("/results/chi_squared", e))?;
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

    if let Some(ref t_map) = snap.temperature_map {
        let shape = [t_map.shape()[0], t_map.shape()[1]];
        let data: Vec<f64> = t_map.iter().copied().collect();
        results
            .new_dataset::<f64>()
            .shape(shape)
            .chunk(shape)
            .deflate(4)
            .create("temperature")
            .and_then(|ds| ds.write_raw(&data))
            .map_err(|e| hdf5_err("/results/temperature", e))?;
    }

    if let Some(ref tu_map) = snap.temperature_uncertainty_map {
        let shape = [tu_map.shape()[0], tu_map.shape()[1]];
        let data: Vec<f64> = tu_map.iter().copied().collect();
        results
            .new_dataset::<f64>()
            .shape(shape)
            .chunk(shape)
            .deflate(4)
            .create("temperature_uncertainty")
            .and_then(|ds| ds.write_raw(&data))
            .map_err(|e| hdf5_err("/results/temperature_uncertainty", e))?;
    }

    if let Some(ref a_map) = snap.anorm_map {
        let shape = [a_map.shape()[0], a_map.shape()[1]];
        let data: Vec<f64> = a_map.iter().copied().collect();
        results
            .new_dataset::<f64>()
            .shape(shape)
            .chunk(shape)
            .deflate(4)
            .create("anorm")
            .and_then(|ds| ds.write_raw(&data))
            .map_err(|e| hdf5_err("/results/anorm", e))?;
    }

    if let Some(ref bg_maps) = snap.background_maps {
        let bg_grp = results
            .create_group("background")
            .map_err(|e| hdf5_err("create /results/background", e))?;
        for (i, &label) in ["back_a", "back_b", "back_c"].iter().enumerate() {
            let m = &bg_maps[i];
            let shape = [m.shape()[0], m.shape()[1]];
            let data: Vec<f64> = m.iter().copied().collect();
            bg_grp
                .new_dataset::<f64>()
                .shape(shape)
                .chunk(shape)
                .deflate(4)
                .create(label)
                .and_then(|ds| ds.write_raw(&data))
                .map_err(|e| hdf5_err(&format!("/results/background/{label}"), e))?;
        }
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
        write_f64_attr(&results, "baseline_e_ref_ev", e_ref)?;
    }
    if let Some(ref bl_maps) = snap.baseline_maps {
        let bl_grp = results
            .create_group("baseline")
            .map_err(|e| hdf5_err("create /results/baseline", e))?;
        for (i, &label) in ["b0", "b1", "b2"].iter().enumerate() {
            let m = &bl_maps[i];
            let shape = [m.shape()[0], m.shape()[1]];
            let data: Vec<f64> = m.iter().copied().collect();
            bl_grp
                .new_dataset::<f64>()
                .shape(shape)
                .chunk(shape)
                .deflate(4)
                .create(label)
                .and_then(|ds| ds.write_raw(&data))
                .map_err(|e| hdf5_err(&format!("/results/baseline/{label}"), e))?;
        }
    }

    if let Some(nc) = snap.n_converged {
        write_u64_attr(&results, "n_converged", nc as u64)?;
    }
    if let Some(nt) = snap.n_total {
        write_u64_attr(&results, "n_total", nt as u64)?;
    }
    if let Some(nf) = snap.n_failed {
        write_u64_attr(&results, "n_failed", nf as u64)?;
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
            write_f64_attr(&sf, "chi_squared", chi2)?;
        }
        if let Some(temp) = snap.single_fit_temperature {
            write_f64_attr(&sf, "temperature_k", temp)?;
        }
        if let Some(temp_unc) = snap.single_fit_temperature_unc {
            write_f64_attr(&sf, "temperature_k_unc", temp_unc)?;
        }
        if let Some(iterations) = snap.single_fit_iterations {
            write_u32_attr(&sf, "iterations", iterations as u32)?;
        }
        if let Some(conv) = snap.single_fit_converged {
            write_bool_attr(&sf, "converged", conv)?;
        }
        if let Some((py, px)) = snap.single_fit_pixel {
            write_u32_attr(&sf, "pixel_y", py as u32)?;
            write_u32_attr(&sf, "pixel_x", px as u32)?;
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
            write_f64_attr(&sf, "anorm", anorm)?;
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
            write_f64_attr(&sf, "baseline_e_ref_ev", e_ref)?;
        }
    }

    Ok(())
}
