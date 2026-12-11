use crate::fit_display::{MapDisplay, SpectrumDisplay};
use crate::state::AppState;
use ndarray::{Array2, Array3};
use nereids_counts::{
    Calibration, CountsConfig, CountsCube, CountsData, CountsError, CountsFit, CountsGroup,
    EnergyScale, GaussianParams, Parameter, Resolution, fit_counts, map_counts,
};
use nereids_io::project::settings::FitParameter;
use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
use std::sync::Arc;

pub(crate) struct Acquisition {
    sample: Arc<Array3<f64>>,
    open: Arc<Array3<f64>>,
    pub(crate) template: CountsData,
    config: CountsConfig,
    calibration: Calibration,
    names: Vec<String>,
    free_t0: bool,
    free_path: bool,
}

pub(crate) type PixelFits = Array2<Option<Result<CountsFit, CountsError>>>;

fn parameter(p: FitParameter) -> Parameter {
    match p {
        FitParameter::Fixed(x) => Parameter::fixed(x),
        FitParameter::Free {
            start,
            lower,
            upper,
        } => Parameter {
            initial: start,
            lower: lower.unwrap_or(f64::NEG_INFINITY),
            upper: upper.unwrap_or(f64::INFINITY),
        },
    }
}
impl Acquisition {
    pub(crate) fn new(state: &AppState) -> Result<Self, String> {
        if !matches!(
            (state.spectrum_unit, state.spectrum_kind),
            (SpectrumUnit::TofMicroseconds, SpectrumValueKind::BinEdges)
        ) {
            return Err(CountsError::EdgesRequired.to_string());
        }
        let edges = state
            .spectrum_values
            .as_ref()
            .ok_or_else(|| CountsError::EdgesRequired.to_string())?;
        let (Some(sample), Some(open)) = (&state.sample_data, &state.open_beam_data) else {
            return Err("Raw counts require both sample and open beam".into());
        };
        if sample.dim() != open.dim() || sample.dim().0.checked_add(1) != Some(edges.len()) {
            return Err("Measured edges and paired counts have inconsistent dimensions".into());
        }
        let path = state.beamline.flight_path_m;
        let resolution = match crate::widgets::design::build_resolution_function(
            state.resolution_enabled,
            &state.resolution_mode,
            path,
        )? {
            Some(r) => r,
            None => Resolution::Gaussian(
                GaussianParams::new(path, 0.0, 0.0, 0.0).map_err(|e| e.to_string())?,
            ),
        };
        let calibration = Calibration::new(
            EnergyScale {
                t0_us: state.beamline.delay_us,
                flight_path_m: path,
            },
            resolution,
        );
        let calibration = state.calibration.clone().unwrap_or(calibration);
        let panel = crate::panel_settings::counts(state);
        let spec = panel.spectrum;
        let mut config = CountsConfig {
            reference_energy_ev: spec.reference_ev,
            max_iterations: panel.max_iterations,
            temperature: parameter(spec.temperature),
            normalization: spec.normalization.map(parameter),
            background_scales: panel.background_scales.map(parameter),
            beam: panel
                .beam_shape
                .map_or(nereids_counts::Beam::Free, nereids_counts::Beam::FixedShape),
            shared_beam_shape: panel.shared_beam_shape,
            interior_knots: panel.interior_knots,
            nodes_per_bin: panel.nodes_per_bin,
            ..Default::default()
        };
        let mut names = vec![];
        for group in spec.groups {
            names.push(group.name);
            let members = group
                .members
                .into_iter()
                .map(|(z, a, f)| {
                    Ok((
                        Arc::new(crate::panel_settings::member(state, z, a)?.clone()),
                        f,
                    ))
                })
                .collect::<Result<Vec<_>, String>>()?;
            config.groups.push(CountsGroup {
                members,
                density: parameter(group.density),
            });
        }
        if names.is_empty() {
            return Err("Select a loaded isotope or group".into());
        }
        if spec
            .energy_range_ev
            .is_some_and(|(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo <= 0. || hi < lo)
        {
            return Err("Invalid fit energy range".into());
        }
        if !spec.excluded.is_empty() && spec.excluded.len() != edges.len() - 1 {
            return Err("Counts exclusion mask length differs from the data".into());
        }
        let excluded = (!spec.excluded.is_empty() || spec.energy_range_ev.is_some()).then(|| {
            edges
                .windows(2)
                .enumerate()
                .map(|(i, w)| {
                    spec.excluded.get(i) == Some(&true)
                        || spec.energy_range_ev.is_some_and(|(lo, hi)| {
                            !(lo..=hi)
                                .contains(&calibration.energy_scale.energy_ev(w[0].midpoint(w[1])))
                        })
                })
                .collect()
        });
        let template = CountsData {
            bin_edges_us: edges.to_vec(),
            exposure_ratio: state.counts_charge_ratio(),
            excluded,
            background: panel.background,
            ..CountsData::default()
        };
        Ok(Self {
            sample: Arc::clone(sample),
            open: Arc::clone(open),
            template,
            calibration,
            config,
            names,
            free_t0: spec.calibrate_time_zero,
            free_path: spec.calibrate_flight_path,
        })
    }

    fn region(&self, pixels: &[(usize, usize)]) -> Result<CountsData, String> {
        let mut d = self.template.clone();
        let (bins, height, width) = self.sample.dim();
        if pixels.iter().any(|&(y, x)| y >= height || x >= width) {
            return Err("Pixel outside detector".into());
        }
        for (arm, dest) in [(&self.sample, &mut d.sample), (&self.open, &mut d.open)] {
            for k in 0..bins {
                let mut sum = 0u64;
                for &(y, x) in pixels {
                    let v = arm[[k, y, x]];
                    if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v >= u64::MAX as f64 {
                        return Err(
                            "Raw counts must be nonnegative integers in the uint64 range".into(),
                        );
                    }
                    sum = sum.checked_add(v as u64).ok_or("ROI counts overflow")?;
                }
                dest.push(sum);
            }
        }
        Ok(d)
    }

    pub(crate) fn calibrate(&self, y: usize, x: usize) -> Result<Calibration, String> {
        use nereids_counts::{CalibrationKernel, Reference, calibrate_counts};
        let data = self.region(&[(y, x)])?;
        let scale = self.calibration.energy_scale;
        let free = |initial, lower, upper| Parameter {
            initial,
            lower,
            upper,
        };
        let kernel = match &self.calibration.resolution {
            Resolution::Gaussian(g) => CalibrationKernel::Gaussian([
                if g.delta_t_us() > 0. {
                    free(g.delta_t_us(), 0., 20.)
                } else {
                    Parameter::fixed(0.)
                },
                Parameter::fixed(g.delta_l_m()),
                Parameter::fixed(g.delta_e_us()),
            ]),
            Resolution::Tabulated(table) => CalibrationKernel::Tabulated {
                table: table.clone(),
                reference_ev: self
                    .config
                    .reference_energy_ev
                    .unwrap_or_else(|| table.ref_energies()[0]),
                widths: [free(1., 0.1, 10.), free(0., -1., 1.)],
            },
            Resolution::IkedaCarpenter(_) => {
                return Err("Select a Gaussian or tabulated reference kernel".into());
            }
        };
        let mut composition = self.config.groups.clone();
        for group in &mut composition {
            group.density = Parameter::fixed(group.density.initial);
        }
        let reference = Reference {
            composition,
            temperature_k: self.config.temperature.initial,
            t0_us: if self.free_t0 {
                free(scale.t0_us, scale.t0_us - 10., scale.t0_us + 10.)
            } else {
                Parameter::fixed(scale.t0_us)
            },
            flight_path_m: if self.free_path {
                free(
                    scale.flight_path_m,
                    scale.flight_path_m * 0.95,
                    scale.flight_path_m * 1.05,
                )
            } else {
                Parameter::fixed(scale.flight_path_m)
            },
            kernel,
        };
        calibrate_counts(&data, &reference, &self.config).map_err(|e| e.to_string())
    }
    pub(crate) fn map(
        &self,
        mask: Option<&Array2<bool>>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<(MapDisplay, PixelFits), String> {
        let (_, h, w) = self.sample.dim();
        if mask.is_some_and(|m| m.dim() != (h, w)) {
            return Err("Dead-pixel mask has incorrect dimensions".into());
        }
        let coords: Vec<_> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (y, x)))
            .filter(|p| mask.is_none_or(|m| !m[*p]))
            .collect();
        let cube = CountsCube {
            regions: coords
                .iter()
                .map(|p| self.region(std::slice::from_ref(p)))
                .collect::<Result<_, _>>()?,
        };
        let fitted = map_counts(&cube, &self.calibration, &self.config, progress)
            .map_err(|e| e.to_string())?;
        let empty = || Array2::from_elem((h, w), f64::NAN);
        let mut results = Array2::from_elem((h, w), None);
        let mut spatial = MapDisplay {
            density_maps: vec![empty(); self.names.len()],
            uncertainty_maps: vec![empty(); self.names.len()],
            chi_squared_map: empty(),
            converged_map: Array2::from_elem((h, w), false),
            temperature_map: Some(empty()),
            temperature_uncertainty_map: Some(empty()),
            isotope_labels: self.names.clone(),
            anorm_map: Some(empty()),
            background_maps: None,
            back_d_map: None,
            back_f_map: None,
            t0_us_map: None,
            l_scale_map: None,
            energy_scale_flight_path_m: None,
            baseline_global: None,
            baseline_e_ref_ev: None,
            baseline_maps: Some(std::array::from_fn(|_| empty())),
            warnings: vec![],
            n_total: coords.len(),
            n_converged: 0,
            n_failed: 0,
        };
        for (p, fit) in coords.into_iter().zip(fitted.fits) {
            if let Ok(f) = &fit {
                spatial.converged_map[p] = true;
                spatial.n_converged += 1;
                for (i, &value) in f.densities.iter().enumerate() {
                    spatial.density_maps[i][p] = value;
                    spatial.uncertainty_maps[i][p] = f.density_errors[i].unwrap_or(f64::NAN);
                }
                spatial.temperature_map.as_mut().unwrap()[p] = f.temperature_k;
                spatial.temperature_uncertainty_map.as_mut().unwrap()[p] =
                    f.temperature_error.unwrap_or(f64::NAN);
                spatial.anorm_map.as_mut().unwrap()[p] = f.normalization[0];
                spatial.baseline_e_ref_ev = Some(f.reference_energy_ev);
                for (map, &v) in spatial
                    .baseline_maps
                    .as_mut()
                    .unwrap()
                    .iter_mut()
                    .zip(&f.normalization)
                {
                    map[p] = v;
                }
            } else {
                spatial.n_failed += 1;
            }
            results[p] = Some(fit);
        }
        Ok((spatial, results))
    }
}

pub(crate) fn single(state: &mut AppState, pixels: &[(usize, usize)]) {
    let result = Acquisition::new(state).and_then(|a| {
        let region = a.region(pixels)?;
        let fit = fit_counts(&region, &a.calibration, &a.config).map_err(|e| e.to_string())?;
        Ok((fit, region, a.names))
    });
    match result {
        Err(e) => {
            state.status_message = e.clone();
            state.last_fit_feedback = Some(crate::state::FitFeedback {
                success: false,
                summary: e,
                densities: vec![],
                temperature_k: None,
                warnings: vec![],
            });
        }
        Ok((f, region, names)) => {
            state.status_message = format!(
                "Half deviance {:.4}, {} degrees of freedom",
                f.half_deviance, f.degrees_of_freedom
            );
            state.last_fit_feedback = Some(crate::state::FitFeedback {
                success: true,
                summary: state.status_message.clone(),
                densities: names.into_iter().zip(f.densities.iter().copied()).collect(),
                temperature_k: Some(f.temperature_k),
                warnings: vec![],
            });
            state.pixel_fit_result = Some(SpectrumDisplay {
                densities: f.densities.clone(),
                uncertainties: Some(
                    f.density_errors
                        .iter()
                        .map(|v| v.unwrap_or(f64::NAN))
                        .collect(),
                ),
                reduced_chi_squared: f64::NAN,
                converged: true,
                iterations: f.iterations,
                temperature_k: Some(f.temperature_k),
                temperature_k_unc: f.temperature_error,
                anorm: f.normalization[0],
                background: [0.0; 3],
                back_d: None,
                back_f: None,
                t0_us: None,
                l_scale: None,
                energy_scale_flight_path_m: None,
                baseline: Some(f.normalization),
                baseline_e_ref_ev: Some(f.reference_energy_ev),
                warnings: vec![],
            });
            state.counts_pixel = Some(f);
            state.counts_observed = Some(region);
            state.fit_result_gen = state.fit_result_gen.wrapping_add(1);
        }
    }
}
