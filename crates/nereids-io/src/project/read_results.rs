use super::*;
pub(super) fn read_results(file: &hdf5::File, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    let results = file
        .group("results")
        .map_err(|e| hdf5_err("open /results", e))?;

    let estimated = snap.uncertainty_is_estimated.unwrap_or(false);
    snap.saved_metric = if let Some(name) = optional_attr(&results, "saved_metric", read_str_attr)?
    {
        ron::from_str(&name).map_err(|e| hdf5_err("saved metric", e))?
    } else if snap.schema_version == "1.0" {
        let solver = file
            .group("config/solver")
            .map_err(|e| hdf5_err("solver", e))?;
        let method = optional_attr(&solver, "method", read_str_attr)?
            .or(optional_attr(&solver, "solver_method", read_str_attr)?)
            .unwrap_or_default();
        let beam = snap.open_beam_data.is_some()
            || [&snap.open_beam_path, &snap.hdf5_ob_path]
                .into_iter()
                .any(|p| p.as_ref().is_some_and(|s| !s.is_empty()));
        match method.as_str() {
            "poisson_kl" if estimated => settings::SavedMetric::Unscaled,
            "poisson_kl" if beam => settings::SavedMetric::Deviance,
            "poisson_kl" => settings::SavedMetric::ChiSquare,
            _ => settings::SavedMetric::from_solver(&method, estimated),
        }
    } else {
        settings::SavedMetric::Unknown
    };
    snap.saved_map_metric =
        if let Some(name) = optional_attr(&results, "saved_map_metric", read_str_attr)? {
            ron::from_str(&name).map_err(|e| hdf5_err("saved map metric", e))?
        } else if snap.schema_version != "1.0"
            && results.link_exists("single_fit")
            && results.link_exists("density")
        {
            settings::SavedMetric::Unknown
        } else {
            snap.saved_metric
        };

    if results.link_exists("result_isotopes") {
        let labels_ds = results
            .dataset("result_isotopes")
            .map_err(|e| hdf5_err("result_isotopes", e))?;
        let labels_vlu: Vec<VarLenUnicode> = labels_ds
            .read_raw()
            .map_err(|e| hdf5_err("/results/result_isotopes", e))?;
        let labels: Vec<String> = labels_vlu.iter().map(|v| v.as_str().to_string()).collect();
        snap.result_isotope_labels = Some(labels);
    }

    if results.link_exists("density") {
        let density_grp = results
            .group("density")
            .map_err(|e| hdf5_err("density", e))?;
        let names = density_grp
            .member_names()
            .map_err(|e| hdf5_err("/results/density member_names", e))?;

        let ordered: Vec<String> = if let Some(ref labels) = snap.result_isotope_labels {
            let mut ordered: Vec<String> = labels
                .iter()
                .filter(|l| names.contains(l))
                .cloned()
                .collect();
            let mut remaining: Vec<String> =
                names.into_iter().filter(|n| !labels.contains(n)).collect();
            remaining.sort();
            ordered.extend(remaining);
            ordered
        } else {
            let mut sorted = names;
            sorted.sort();
            sorted
        };

        let mut maps = Vec::with_capacity(ordered.len());
        for name in &ordered {
            let ds = density_grp
                .dataset(name)
                .map_err(|e| hdf5_err(&format!("/results/density/{name}"), e))?;
            let shape = ds.shape();
            if shape.len() == 2 {
                let data: Vec<f64> = ds
                    .read_raw()
                    .map_err(|e| hdf5_err(&format!("/results/density/{name}"), e))?;
                maps.push(
                    Array2::from_shape_vec((shape[0], shape[1]), data)
                        .map_err(|e| hdf5_err(&format!("/results/density/{name} reshape"), e))?,
                );
            } else {
                return Err(hdf5_err(
                    "project dataset",
                    format!("unexpected shape {}", format_shape(&shape)),
                ));
            }
        }
        if !maps.is_empty() {
            snap.density_maps = Some(maps);
        }
    }

    if results.link_exists("uncertainty") {
        let unc_grp = results
            .group("uncertainty")
            .map_err(|e| hdf5_err("uncertainty", e))?;
        let names = unc_grp
            .member_names()
            .map_err(|e| hdf5_err("/results/uncertainty member_names", e))?;

        let ordered: Vec<String> = if let Some(ref labels) = snap.result_isotope_labels {
            let mut ordered: Vec<String> = labels
                .iter()
                .filter(|l| names.contains(l))
                .cloned()
                .collect();
            let mut remaining: Vec<String> =
                names.into_iter().filter(|n| !labels.contains(n)).collect();
            remaining.sort();
            ordered.extend(remaining);
            ordered
        } else {
            let mut sorted = names;
            sorted.sort();
            sorted
        };

        let mut maps = Vec::with_capacity(ordered.len());
        for name in &ordered {
            let ds = unc_grp
                .dataset(name)
                .map_err(|e| hdf5_err(&format!("/results/uncertainty/{name}"), e))?;
            let shape = ds.shape();
            if shape.len() == 2 {
                let data: Vec<f64> = ds
                    .read_raw()
                    .map_err(|e| hdf5_err(&format!("/results/uncertainty/{name}"), e))?;
                maps.push(
                    Array2::from_shape_vec((shape[0], shape[1]), data).map_err(|e| {
                        hdf5_err(&format!("/results/uncertainty/{name} reshape"), e)
                    })?,
                );
            } else {
                return Err(hdf5_err(
                    "project dataset",
                    format!("unexpected shape {}", format_shape(&shape)),
                ));
            }
        }
        if !maps.is_empty() {
            snap.uncertainty_maps = Some(maps);
        }
    }

    if results.link_exists("chi_squared") {
        let chi2_ds = results
            .dataset("chi_squared")
            .map_err(|e| hdf5_err("chi_squared", e))?;
        let shape = chi2_ds.shape();
        if shape.len() == 2 {
            let data: Vec<f64> = chi2_ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/chi_squared", e))?;
            snap.chi_squared_map = Some(
                Array2::from_shape_vec((shape[0], shape[1]), data)
                    .map_err(|e| hdf5_err("/results/chi_squared reshape", e))?,
            );
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    if results.link_exists("converged") {
        let conv_ds = results
            .dataset("converged")
            .map_err(|e| hdf5_err("converged", e))?;
        let shape = conv_ds.shape();
        if shape.len() == 2 {
            let data: Vec<u8> = conv_ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/converged", e))?;
            snap.converged_map = Some(
                Array2::from_shape_vec(
                    (shape[0], shape[1]),
                    data.iter().map(|&v| v != 0).collect(),
                )
                .map_err(|e| hdf5_err("/results/converged reshape", e))?,
            );
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    if results.link_exists("temperature") {
        let t_ds = results
            .dataset("temperature")
            .map_err(|e| hdf5_err("temperature", e))?;
        let shape = t_ds.shape();
        if shape.len() == 2 {
            let data: Vec<f64> = t_ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/temperature", e))?;
            snap.temperature_map = Some(
                Array2::from_shape_vec((shape[0], shape[1]), data)
                    .map_err(|e| hdf5_err("/results/temperature reshape", e))?,
            );
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    if results.link_exists("temperature_uncertainty") {
        let tu_ds = results
            .dataset("temperature_uncertainty")
            .map_err(|e| hdf5_err("temperature_uncertainty", e))?;
        let shape = tu_ds.shape();
        if shape.len() == 2 {
            let data: Vec<f64> = tu_ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/temperature_uncertainty", e))?;
            snap.temperature_uncertainty_map = Some(
                Array2::from_shape_vec((shape[0], shape[1]), data)
                    .map_err(|e| hdf5_err("/results/temperature_uncertainty reshape", e))?,
            );
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    if results.link_exists("anorm") {
        let a_ds = results.dataset("anorm").map_err(|e| hdf5_err("anorm", e))?;
        let shape = a_ds.shape();
        if shape.len() == 2 {
            let data: Vec<f64> = a_ds.read_raw().map_err(|e| hdf5_err("/results/anorm", e))?;
            snap.anorm_map = Some(
                Array2::from_shape_vec((shape[0], shape[1]), data)
                    .map_err(|e| hdf5_err("/results/anorm reshape", e))?,
            );
        } else {
            return Err(hdf5_err(
                "project dataset",
                format!("unexpected shape {}", format_shape(&shape)),
            ));
        }
    }

    if results.link_exists("background") {
        let bg_grp = results
            .group("background")
            .map_err(|e| hdf5_err("background", e))?;
        let mut maps: [Option<Array2<f64>>; 3] = [None, None, None];
        for (i, &label) in ["back_a", "back_b", "back_c"].iter().enumerate() {
            let ds = bg_grp.dataset(label).map_err(|e| {
                hdf5_err(
                    &format!(
                        "/results/background exists but /results/background/{label} is missing \
                         (truncated or corrupted project file)"
                    ),
                    e,
                )
            })?;
            let shape = ds.shape();
            if shape.len() != 2 {
                return Err(IoError::Hdf5Error(format!(
                    "/results/background/{label}: expected a 2-D map, got {} dimension(s) \
                     (corrupted project file)",
                    shape.len()
                )));
            }
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err(&format!("/results/background/{label}"), e))?;
            maps[i] = Some(
                Array2::from_shape_vec((shape[0], shape[1]), data)
                    .map_err(|e| hdf5_err(&format!("/results/background/{label} reshape"), e))?,
            );
        }
        snap.background_maps = Some([
            maps[0].take().unwrap(),
            maps[1].take().unwrap(),
            maps[2].take().unwrap(),
        ]);
    }

    if results.link_exists("baseline_global") {
        let ds = results
            .dataset("baseline_global")
            .map_err(|e| hdf5_err("baseline_global", e))?;
        let data: Vec<f64> = ds
            .read_raw()
            .map_err(|e| hdf5_err("/results/baseline_global", e))?;
        if data.len() != 3 {
            return Err(IoError::Hdf5Error(format!(
                "/results/baseline_global: expected 3 coefficients, got {} \
                 (corrupted project file)",
                data.len()
            )));
        }
        snap.baseline_global = Some([data[0], data[1], data[2]]);
    }
    if results.link_exists("baseline") {
        let bl_grp = results
            .group("baseline")
            .map_err(|e| hdf5_err("baseline", e))?;
        let mut maps: [Option<Array2<f64>>; 3] = [None, None, None];
        for (i, &label) in ["b0", "b1", "b2"].iter().enumerate() {
            let ds = bl_grp.dataset(label).map_err(|e| {
                hdf5_err(
                    &format!(
                        "/results/baseline exists but /results/baseline/{label} is missing \
                         (truncated or corrupted project file)"
                    ),
                    e,
                )
            })?;
            let shape = ds.shape();
            if shape.len() != 2 {
                return Err(IoError::Hdf5Error(format!(
                    "/results/baseline/{label}: expected a 2-D map, got {} dimension(s) \
                     (corrupted project file)",
                    shape.len()
                )));
            }
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err(&format!("/results/baseline/{label}"), e))?;
            maps[i] = Some(
                Array2::from_shape_vec((shape[0], shape[1]), data)
                    .map_err(|e| hdf5_err(&format!("/results/baseline/{label} reshape"), e))?,
            );
        }
        snap.baseline_maps = Some([
            maps[0].take().unwrap(),
            maps[1].take().unwrap(),
            maps[2].take().unwrap(),
        ]);
    }
    snap.baseline_e_ref_ev = optional_attr(&results, "baseline_e_ref_ev", read_f64_attr)?;

    if (snap.baseline_global.is_some() || snap.baseline_maps.is_some())
        && snap.baseline_e_ref_ev.is_none()
    {
        return Err(IoError::Hdf5Error(
            "baseline coefficients are present but the baseline_e_ref_ev \
             attribute is missing — B(E) cannot be reconstructed (corrupted \
             project file)"
                .into(),
        ));
    }

    if let Some(nc) = optional_attr(&results, "n_converged", read_u64_attr)? {
        snap.n_converged = Some(nc as usize);
    }
    if let Some(nt) = optional_attr(&results, "n_total", read_u64_attr)? {
        snap.n_total = Some(nt as usize);
    }
    if let Some(nf) = optional_attr(&results, "n_failed", read_u64_attr)? {
        snap.n_failed = Some(nf as usize);
    }

    if results.link_exists("single_fit") {
        let sf = results
            .group("single_fit")
            .map_err(|e| hdf5_err("single_fit", e))?;
        if sf.link_exists("densities") {
            let ds = sf
                .dataset("densities")
                .map_err(|e| hdf5_err("densities", e))?;
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/densities", e))?;
            snap.single_fit_densities = Some(data);
        }
        if sf.link_exists("uncertainties") {
            let ds = sf
                .dataset("uncertainties")
                .map_err(|e| hdf5_err("uncertainties", e))?;
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/uncertainties", e))?;
            snap.single_fit_uncertainties = Some(data);
        }
        snap.single_fit_chi_squared = optional_attr(&sf, "chi_squared", read_f64_attr)?;
        snap.single_fit_temperature = optional_attr(&sf, "temperature_k", read_f64_attr)?;
        snap.single_fit_temperature_unc = optional_attr(&sf, "temperature_k_unc", read_f64_attr)?;
        snap.single_fit_converged = optional_attr(&sf, "converged", read_bool_attr)?;
        snap.single_fit_iterations =
            optional_attr(&sf, "iterations", read_u32_attr)?.map(|v| v as usize);
        if let (Ok(py), Ok(px)) = (read_u32_attr(&sf, "pixel_y"), read_u32_attr(&sf, "pixel_x")) {
            snap.single_fit_pixel = Some((py as usize, px as usize));
        }
        if sf.link_exists("isotope_labels") {
            let ds = sf
                .dataset("isotope_labels")
                .map_err(|e| hdf5_err("isotope_labels", e))?;
            let vlu: Vec<VarLenUnicode> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/isotope_labels", e))?;
            snap.single_fit_labels = Some(vlu.iter().map(|v| v.as_str().to_string()).collect());
        }
        snap.single_fit_anorm = optional_attr(&sf, "anorm", read_f64_attr)?;
        if sf.link_exists("background") {
            let ds = sf
                .dataset("background")
                .map_err(|e| hdf5_err("background", e))?;
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/background", e))?;
            snap.single_fit_background =
                Some(data.try_into().map_err(|_| {
                    hdf5_err("single fit background", "expected three coefficients")
                })?);
        }
        if sf.link_exists("baseline") {
            let ds = sf
                .dataset("baseline")
                .map_err(|e| hdf5_err("baseline", e))?;
            let data: Vec<f64> = ds
                .read_raw()
                .map_err(|e| hdf5_err("/results/single_fit/baseline", e))?;
            if data.len() != 3 {
                return Err(IoError::Hdf5Error(format!(
                    "/results/single_fit/baseline: expected 3 coefficients, got {} \
                     (corrupted project file)",
                    data.len()
                )));
            }
            snap.single_fit_baseline = Some([data[0], data[1], data[2]]);
        }
        snap.single_fit_baseline_e_ref_ev = optional_attr(&sf, "baseline_e_ref_ev", read_f64_attr)?;
        if snap.single_fit_baseline.is_some() && snap.single_fit_baseline_e_ref_ev.is_none() {
            return Err(IoError::Hdf5Error(
                "/results/single_fit/baseline is present but its baseline_e_ref_ev \
                 attribute is missing — B(E) cannot be reconstructed (corrupted \
                 project file)"
                    .into(),
            ));
        }
    }

    Ok(())
}
