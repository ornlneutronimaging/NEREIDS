use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::{IoError, ProjectSnapshot, hdf5_err, read_str_attr, write_str_attr};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FitParameter {
    Fixed(f64),
    Free {
        start: f64,
        lower: Option<f64>,
        upper: Option<f64>,
    },
}

impl FitParameter {
    pub fn start(self) -> f64 {
        match self {
            Self::Fixed(x) | Self::Free { start: x, .. } => x,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitGroup {
    pub name: String,
    pub members: Vec<(u32, u32, f64)>,
    pub density: FitParameter,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectrumSettings {
    pub groups: Vec<FitGroup>,
    pub temperature: FitParameter,
    pub normalization: [FitParameter; 3],
    pub reference_ev: Option<f64>,
    pub energy_range_ev: Option<(f64, f64)>,
    pub excluded: Vec<bool>,
    pub calibrate_time_zero: bool,
    pub calibrate_flight_path: bool,
}

impl Default for SpectrumSettings {
    fn default() -> Self {
        use FitParameter::Fixed;
        Self {
            groups: Vec::new(),
            temperature: Fixed(293.6),
            normalization: [Fixed(1.), Fixed(0.), Fixed(0.)],
            reference_ev: None,
            energy_range_ev: None,
            excluded: Vec::new(),
            calibrate_time_zero: true,
            calibrate_flight_path: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransmissionSettings {
    pub instrument: Option<TransmissionInstrument>,
    pub spectrum: SpectrumSettings,
    pub background: [FitParameter; 5],
    pub time_zero_us: Option<FitParameter>,
    pub flight_path_m: Option<FitParameter>,
}

impl Default for TransmissionSettings {
    fn default() -> Self {
        Self {
            spectrum: SpectrumSettings::default(),
            instrument: None,
            background: [FitParameter::Fixed(0.); 5],
            time_zero_us: None,
            flight_path_m: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TransmissionInstrument {
    Measured(SavedResolution),
    Gaussian([FitParameter; 3]),
    Tabulated {
        energies: Vec<f64>,
        kernels: Vec<(Vec<f64>, Vec<f64>)>,
        reference_ev: f64,
        width: [FitParameter; 2],
    },
    Moderator {
        energy_bounds: [f64; 2],
        grid_shape: [usize; 2],
        shape: [FitParameter; 6],
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CountsSettings {
    pub spectrum: SpectrumSettings,
    pub background_scales: [FitParameter; 2],
    pub background: [Option<Vec<f64>>; 2],
    #[serde(default, deserialize_with = "read_beam_shape")]
    pub beam_shape: Option<nereids_core::types::BeamShape>,
    pub shared_beam_shape: bool,
    pub interior_knots: usize,
    pub nodes_per_bin: usize,
    pub max_iterations: usize,
}

fn read_beam_shape<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<nereids_core::types::BeamShape>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Stored {
        Spline(nereids_core::types::BeamShape),
        Coefficients(Vec<f64>),
    }
    Ok(Option::<Stored>::deserialize(d)?.map(|s| match s {
        Stored::Spline(shape) => shape,
        Stored::Coefficients(coefficients) => nereids_core::types::BeamShape {
            knots_us: vec![],
            coefficients,
        },
    }))
}

impl Default for CountsSettings {
    fn default() -> Self {
        Self {
            spectrum: SpectrumSettings::default(),
            background_scales: [FitParameter::Fixed(1.); 2],
            background: [None, None],
            beam_shape: None,
            shared_beam_shape: false,
            interior_knots: 0,
            nodes_per_bin: 4,
            max_iterations: 200,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SavedResolution {
    Gaussian {
        widths: [f64; 3],
    },
    Tabulated {
        energies: Vec<f64>,
        kernels: Vec<(Vec<f64>, Vec<f64>)>,
    },
    Moderator {
        alpha: SavedLaw,
        beta: f64,
        storage: SavedLaw,
        burst_sigma_us: Option<f64>,
        channel_fwhm_us: Option<f64>,
        energy_bounds: [f64; 2],
        grid_shape: [usize; 2],
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SavedLaw {
    Constant(f64),
    SqrtE(f64, f64),
    InverseLambda(f64, f64),
    ExpMilliEv(f64),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedCalibration {
    pub time_zero_us: f64,
    pub flight_path_m: f64,
    pub resolution_path_m: f64,
    pub resolution: SavedResolution,
    pub roles: Vec<String>,
    pub values: Vec<f64>,
    pub bounds: Vec<Option<String>>,
    pub covariance: Vec<Vec<Option<f64>>>,
}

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
    store(file, "config/transmission", &snap.transmission)?;
    store(file, "config/counts", &snap.counts)?;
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
    snap.transmission = read(file, "config/transmission")?;
    snap.counts = read(file, "config/counts")?;
    if snap
        .counts
        .beam_shape
        .as_ref()
        .is_some_and(|shape| shape.knots_us.is_empty())
    {
        snap.counts.beam_shape = None;
        let notice = snap.load_notice.get_or_insert_with(String::new);
        if !notice.is_empty() {
            notice.push(' ');
        }
        notice.push_str("The saved beam has no flight-time knots. Run the counts fit to estimate a new beam shape.");
    }
    if file.link_exists("calibration") {
        let cal: SavedCalibration = read(file, "calibration")?;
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

fn validate_parameter(p: FitParameter) -> bool {
    match p {
        FitParameter::Fixed(x) => x.is_finite(),
        FitParameter::Free {
            start,
            lower,
            upper,
        } => {
            start.is_finite()
                && lower.is_none_or(|l| l.is_finite() && l <= start)
                && upper.is_none_or(|u| u.is_finite() && u >= start)
                && lower.zip(upper).is_none_or(|(l, u)| l < u)
        }
    }
}

fn validate(snap: &ProjectSnapshot) -> Result<(), IoError> {
    for spec in [&snap.transmission.spectrum, &snap.counts.spectrum] {
        if !validate_parameter(spec.temperature)
            || !spec.normalization.iter().copied().all(validate_parameter)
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
                    || !validate_parameter(g.density)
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
        .all(validate_parameter)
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
                .background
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
