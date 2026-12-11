use serde::{Serialize, de::DeserializeOwned};

use super::{IoError, ProjectSnapshot, hdf5_err, read_str_attr, write_str_attr};

pub use crate::settings::*;

fn store<T: Serialize>(file: &hdf5::File, path: &str, value: &T) -> Result<(), IoError> {
    let group = file.create_group(path).map_err(|e| hdf5_err(path, e))?;
    let json = serde_json::to_string(value).map_err(|e| hdf5_err(path, e))?;
    write_str_attr(&group, "settings", &json)
}

fn read<T: DeserializeOwned>(file: &hdf5::File, path: &str) -> Result<T, IoError> {
    let group = file.group(path).map_err(|e| hdf5_err(path, e))?;
    serde_json::from_str(&read_str_attr(&group, "settings")?).map_err(|e| hdf5_err(path, e))
}

pub(super) fn write_analysis(file: &hdf5::File, snap: &ProjectSnapshot) -> Result<(), IoError> {
    validate(snap)?;
    store(file, "config/fit", &[&snap.transmission, &snap.counts])?;
    if let Some(cal) = &snap.calibration {
        store(file, "calibration", cal)?;
    }
    if let Some(edges) = &snap.measured_edges_us {
        validate_edges(edges)?;
        file.new_dataset_builder()
            .with_data(edges)
            .create("data/bin_edges_us")
            .map_err(|e| hdf5_err("data/bin_edges_us", e))?;
    }
    Ok(())
}

fn validate_edges(edges: &[f64]) -> Result<(), IoError> {
    if edges.len() < 2
        || edges.iter().any(|e| !e.is_finite())
        || edges.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(hdf5_err(
            "data/bin_edges_us",
            "expected finite increasing bin edges",
        ));
    }
    Ok(())
}

pub(super) fn read_analysis(file: &hdf5::File, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    if snap.schema_version == "2.0" {
        let t = read(file, "config/transmission")?;
        let c = read(file, "config/counts")?;
        snap.transmission =
            FitSettings::from_panels(FitPath::Transmission, &t, &CountsSettings::default());
        snap.counts =
            FitSettings::from_panels(FitPath::Counts, &TransmissionSettings::default(), &c);
    } else {
        let [t, c]: [FitSettings; 2] = read(file, "config/fit")?;
        if t.path != FitPath::Transmission || c.path != FitPath::Counts {
            return Err(hdf5_err(
                "config/fit",
                "expected transmission and counts settings",
            ));
        }
        snap.transmission = t;
        snap.counts = c;
        let active = if snap.fit_input == "raw_counts" {
            &snap.counts.spectrum
        } else {
            &snap.transmission.spectrum
        };
        snap.max_iter = u32::try_from(snap.counts.max_iterations)
            .map_err(|e| hdf5_err("iteration limit", e))?;
        snap.temperature_k = active.temperature.start();
        snap.fit_temperature = matches!(active.temperature, FitParameter::Free { .. });
        snap.fit_energy_range = active.energy_range_ev;
        snap.baseline_enabled = Some(
            active.normalization[1..]
                .iter()
                .any(|p| matches!(p, FitParameter::Free { .. })),
        );
    }
    if file.link_exists("calibration") {
        let cal: SavedCalibration = if snap.schema_version == "2.0" {
            #[derive(serde::Deserialize)]
            struct LegacyCalibration {
                time_zero_us: f64,
                flight_path_m: f64,
                resolution_path_m: f64,
                resolution: SavedResolution,
                roles: Vec<String>,
                values: Vec<f64>,
                bounds: Vec<Option<String>>,
                covariance: Vec<Vec<Option<f64>>>,
            }
            let c: LegacyCalibration = read(file, "calibration")?;
            SavedCalibration {
                time_zero_us: c.time_zero_us,
                flight_path_m: c.flight_path_m,
                resolution_path_m: c.resolution_path_m,
                resolution: c.resolution,
                roles: c.roles,
                values: c.values,
                bounds: c.bounds,
                covariance: c.covariance,
            }
        } else {
            read(file, "calibration")?
        };
        snap.calibration = Some(cal);
    }
    if file.link_exists("data/bin_edges_us") {
        let ds = file
            .dataset("data/bin_edges_us")
            .map_err(|e| hdf5_err("data/bin_edges_us", e))?;
        let edges = ds
            .read_1d::<f64>()
            .map_err(|e| hdf5_err("data/bin_edges_us", e))?
            .to_vec();
        validate_edges(&edges)?;
        snap.measured_edges_us = Some(edges);
    }
    validate(snap)
}

pub(super) fn migrate(file: &hdf5::File, snap: &mut ProjectSnapshot) -> Result<(), IoError> {
    let group = file
        .group("config/solver")
        .map_err(|e| hdf5_err("config/solver", e))?;
    let attrs = group
        .attr_names()
        .map_err(|e| hdf5_err("config/solver", e))?;
    let dropped: Vec<_> = [
        ("method", "solver_method"),
        ("lm_background_enabled", "lm_background_enabled"),
        ("kl_background_enabled", "kl_background_enabled"),
        ("kl_c_ratio", "kl_c_ratio"),
        ("kl_polish_override", "kl_enable_polish_override"),
    ]
    .into_iter()
    .filter(|(key, name)| attrs.iter().any(|a| a == key || a == name))
    .map(|(_, name)| name)
    .collect();
    if !dropped.is_empty() {
        snap.load_notice = Some(format!("Ignored retired settings: {}", dropped.join(", ")));
    }
    if snap.fit_input.is_empty() {
        snap.fit_input = if snap.open_beam_path.is_some()
            || snap.hdf5_ob_path.is_some()
            || snap.open_beam_data.is_some()
        {
            "raw_counts"
        } else {
            "normalized_transmission"
        }
        .into();
    }
    let temperature = if snap.fit_temperature {
        FitParameter::Free {
            start: snap.temperature_k,
            lower: Some(1.),
            upper: None,
        }
    } else {
        FitParameter::Fixed(snap.temperature_k)
    };
    let mut spectrum = SpectrumSettings {
        normalization: [
            FitParameter::Fixed(1.),
            FitParameter::Fixed(0.),
            FitParameter::Fixed(0.),
        ],
        temperature,
        energy_range_ev: snap.fit_energy_range,
        ..Default::default()
    };
    if snap.baseline_enabled == Some(true) {
        spectrum.normalization = [
            FitParameter::Free {
                start: 1.,
                lower: Some(0.9),
                upper: Some(1.1),
            },
            FitParameter::Free {
                start: 0.,
                lower: Some(-0.05),
                upper: Some(0.05),
            },
            FitParameter::Free {
                start: 0.,
                lower: Some(-0.05),
                upper: Some(0.05),
            },
        ];
    }
    let density = |start| FitParameter::Free {
        start,
        lower: Some(0.),
        upper: None,
    };
    for i in 0..snap.isotope_z.len() {
        if snap.isotope_enabled[i] {
            spectrum.groups.push(FitGroup {
                name: snap.isotope_symbol[i].clone(),
                members: vec![(snap.isotope_z[i], snap.isotope_a[i], 1.)],
                density: density(snap.isotope_density[i]),
            });
        }
    }
    for (i, members) in snap.isotope_compositions()?.into_iter().enumerate() {
        if snap.isotope_group_enabled[i] {
            let total: f64 = members.iter().map(|m| m.ratio).sum();
            if (total - 1.).abs() > 1e-6 {
                return Err(hdf5_err("isotope group", "fractions must sum to one"));
            }
            spectrum.groups.push(FitGroup {
                name: snap.isotope_group_names[i].clone(),
                members: members
                    .into_iter()
                    .map(|m| (m.z.unwrap_or(snap.isotope_group_z[i]), m.a, m.ratio / total))
                    .collect(),
                density: density(snap.isotope_group_density[i]),
            });
        }
    }
    snap.transmission.spectrum = spectrum.clone();
    snap.counts.spectrum = spectrum;
    if snap.max_iter > 0 {
        snap.counts.max_iterations = snap.max_iter as usize;
    }
    if snap.fit_energy_scale == Some(true) {
        let t = snap.delay_us;
        let l = snap.flight_path_m;
        snap.transmission.time_zero_us = Some(FitParameter::Free {
            start: t,
            lower: Some(t - 10.),
            upper: Some(t + 10.),
        });
        snap.transmission.flight_path_m = Some(FitParameter::Free {
            start: l,
            lower: Some(l * 0.95),
            upper: Some(l * 1.05),
        });
    }
    if snap.spectrum_kind == "bin_edges" && snap.spectrum_unit == "tof_us" {
        snap.measured_edges_us.clone_from(&snap.spectrum_values);
    }
    validate(snap)
}

fn validate(snap: &ProjectSnapshot) -> Result<(), IoError> {
    for spec in [&snap.transmission.spectrum, &snap.counts.spectrum] {
        if !FitParameter::is_valid(spec.temperature)
            || !spec
                .normalization
                .iter()
                .copied()
                .all(FitParameter::is_valid)
            || spec
                .reference_ev
                .is_some_and(|e| !(e.is_finite() && e > 0.))
            || spec
                .energy_range_ev
                .is_some_and(|(lo, hi)| !(lo.is_finite() && hi.is_finite() && lo > 0. && lo <= hi))
            || spec.groups.iter().enumerate().any(|(i, g)| {
                g.name.is_empty()
                    || spec.groups[..i].iter().any(|prior| prior.name == g.name)
                    || g.members.is_empty()
                    || !FitParameter::is_valid(g.density)
                    || g.members.iter().any(|&(z, a, f)| {
                        nereids_core::types::Isotope::new(z, a).is_err() || !f.is_finite() || f < 0.
                    })
                    || (g.members.iter().map(|m| m.2).sum::<f64>() - 1.).abs() > 1e-10
            })
        {
            return Err(hdf5_err(
                "fit settings",
                "invalid parameter, isotope fraction or energy range",
            ));
        }
    }
    if !snap
        .transmission
        .background
        .into_iter()
        .chain(snap.transmission.time_zero_us)
        .chain(snap.transmission.flight_path_m)
        .chain(snap.counts.background_scales)
        .all(FitParameter::is_valid)
    {
        return Err(hdf5_err(
            "fit settings",
            "invalid geometry or background parameter",
        ));
    }
    if let Some(edges) = &snap.measured_edges_us {
        validate_edges(edges)?;
        let n = edges.len() - 1;
        if snap
            .sample_data
            .iter()
            .chain(&snap.open_beam_data)
            .any(|v| v.dim().0 != n)
            || [&snap.counts.spectrum, &snap.transmission.spectrum]
                .iter()
                .any(|s| !s.excluded.is_empty() && s.excluded.len() != n)
            || snap
                .counts
                .background_shapes
                .iter()
                .flatten()
                .any(|b| b.len() != n)
        {
            return Err(hdf5_err(
                "bin_edges_us",
                "inconsistent count or exclusion axes",
            ));
        }
    }
    if let Some(c) = &snap.calibration {
        let n = c.roles.len();
        let roles = [
            "TimeZero",
            "FlightPath",
            "TimingWidth",
            "PathWidth",
            "DecayTime",
            "WidthScale",
            "WidthExponent",
            "AlphaSqrt",
            "AlphaConstant",
            "Beta",
            "StorageFraction",
            "BurstSigma",
            "ChannelFwhm",
        ];
        if !c.time_zero_us.is_finite()
            || !(c.flight_path_m.is_finite() && c.flight_path_m > 0.)
            || !(c.resolution_path_m.is_finite() && c.resolution_path_m > 0.)
            || c.roles
                .iter()
                .enumerate()
                .any(|(i, r)| !roles.contains(&r.as_str()) || c.roles[..i].contains(r))
            || c.bounds
                .iter()
                .flatten()
                .any(|s| s != "Lower" && s != "Upper")
            || c.values.len() != n
            || c.bounds.len() != n
            || c.covariance.len() != n
            || c.values.iter().any(|x| !x.is_finite())
            || c.covariance
                .iter()
                .any(|row| row.len() != n || row.iter().flatten().any(|x| !x.is_finite()))
        {
            return Err(hdf5_err("calibration", "invalid geometry or covariance"));
        }
    }
    Ok(())
}
