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

pub(crate) fn controls(ui: &mut egui::Ui, state: &mut AppState) {
    if ui
        .checkbox(
            &mut state.counts_fit_anorm,
            "Fit sample normalization constant",
        )
        .changed()
    {
        state.clear_analyze_downstream();
    }
    ui.horizontal(|ui| {
        ui.label("Sample / open-beam exposure");
        let mut ratio = state.counts_charge_ratio();
        if ui
            .add(
                egui::DragValue::new(&mut ratio)
                    .speed(0.01)
                    .range(f64::MIN_POSITIVE..=f64::MAX),
            )
            .changed()
        {
            state.set_counts_charge_ratio_override(Some(ratio));
        }
        if ui
            .add_enabled(
                state.counts_charge_ratio_override.is_some(),
                egui::Button::new("Use default"),
            )
            .clicked()
        {
            state.set_counts_charge_ratio_override(None);
        }
    });
}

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
        let calibration = if let Some(calibration) = &state.calibration {
            calibration.clone()
        } else {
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
            Calibration::new(
                EnergyScale {
                    t0_us: state.beamline.delay_us,
                    flight_path_m: path,
                },
                resolution,
            )
        };
        let panel =
            if state.panels_initialized && state.fit_input != crate::state::FitInput::RawCounts {
                state.counts_settings.clone()
            } else {
                crate::panel_settings::counts(state)
            };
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
            bin_edges_us: edges.to_vec().into(),
            exposure_ratio: state.counts_charge_ratio(),
            excluded,
            background: panel.background.map(|v| v.map(Arc::from)),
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

    pub(crate) fn shape(&self) -> (usize, usize) {
        let (_, h, w) = self.sample.dim();
        (h, w)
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
        for background in d
            .background
            .iter_mut()
            .flatten()
            .filter(|_| pixels.len() != 1)
        {
            for b in Arc::make_mut(background) {
                *b *= pixels.len() as f64;
            }
        }
        Ok(d)
    }

    pub(crate) fn calibrate(
        &self,
        y: usize,
        x: usize,
    ) -> Result<
        (
            Calibration,
            nereids_physics::calibration::CalibrationStatistics,
        ),
        String,
    > {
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
        progress: &dyn Fn(usize, usize) -> bool,
    ) -> Result<(MapDisplay, PixelFits), String> {
        let (_, h, w) = self.sample.dim();
        if mask.is_some_and(|m| m.dim() != (h, w)) {
            return Err("Dead-pixel mask has incorrect dimensions".into());
        }
        let coords: Vec<_> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (y, x)))
            .filter(|p| mask.is_none_or(|m| !m[*p]))
            .collect();
        let mut config = self.config.clone();
        if coords.is_empty() {
            return Err("No usable detector pixels".into());
        }
        let shared = config.shared_beam_shape && matches!(config.beam, nereids_counts::Beam::Free);
        let total = coords.len();
        if shared {
            if progress(0, total) {
                return Err("Map cancelled".into());
            }
            let pooled = self.region(&coords)?;
            let shape = nereids_counts::fit_open_beam_shape(pooled, &self.calibration, &config)
                .map_err(|e| e.to_string())?;
            config.beam = nereids_counts::Beam::FixedShape(shape);
        }
        let mut fits = Vec::with_capacity(coords.len());
        for chunk in coords.chunks(8) {
            let cube = CountsCube {
                regions: chunk
                    .iter()
                    .map(|p| self.region(std::slice::from_ref(p)))
                    .collect::<Result<_, _>>()?,
            };
            let base = fits.len();
            let part = map_counts(&cube, &self.calibration, &config, &|i, chunk_total| {
                let done = base + i;
                (i < chunk_total || done == total) && progress(done, total)
            })
            .map_err(|e| e.to_string())?;
            if !part.complete {
                return Err("Map cancelled".into());
            }
            fits.extend(part.fits);
        }
        let empty = || Array2::from_elem((h, w), f64::NAN);
        let mut results = Array2::from_elem((h, w), None);
        let mut spatial = MapDisplay {
            density_maps: vec![empty(); self.names.len()],
            uncertainty_maps: vec![empty(); self.names.len()],
            chi_squared_map: empty(),
            converged_map: Array2::from_elem((h, w), false),
            grid: Array2::from_elem((h, w), None),
            termination_map: Default::default(),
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
        for (p, fit) in coords.into_iter().zip(fits) {
            if let Ok(f) = &fit {
                spatial.grid[p] = Some(crate::fit_display::GridDiagnostics {
                    bin_averaged: true,
                    level: f.refinement_level,
                    max_shift: f.max_grid_shift,
                });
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

impl Acquisition {
    pub(crate) fn single(self, state: &mut AppState, pixels: &[(usize, usize)]) {
        let result = self.region(pixels).and_then(|region| {
            let fit =
                fit_counts(&region, &self.calibration, &self.config).map_err(|e| e.to_string())?;
            Ok((fit, region, self.names))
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
                    grid: Some(crate::fit_display::GridDiagnostics {
                        bin_averaged: true,
                        level: f.refinement_level,
                        max_shift: f.max_grid_shift,
                    }),
                    termination: Some("Stationary Poisson score"),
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{EndfStatus, IsotopeEntry};
    use nereids_endf::resonance::ResonanceData;
    use nereids_io::project::settings::FitParameter::{Fixed, Free};

    #[test]
    fn counts_configuration_from_panel() {
        let mut state = AppState {
            spectrum_values: Some(Arc::new(vec![100., 101., 105.])),
            spectrum_unit: SpectrumUnit::TofMicroseconds,
            spectrum_kind: SpectrumValueKind::BinEdges,
            sample_data: Some(Arc::new(Array3::ones((2, 1, 1)))),
            open_beam_data: Some(Arc::new(Array3::ones((2, 1, 1)))),
            isotope_entries: vec![IsotopeEntry {
                z: 26,
                a: 56,
                symbol: "Fe-56".into(),
                initial_density: 0.125,
                enabled: true,
                endf_status: EndfStatus::Loaded,
                resonance_data: Some(ResonanceData {
                    isotope: nereids_core::types::Isotope::new(26, 56).unwrap(),
                    za: 26056,
                    awr: 55.,
                    ranges: vec![],
                    smooth: Default::default(),
                }),
            }],
            ..Default::default()
        };
        state.beamline.flight_path_m = 15.;
        state.counts_settings.spectrum.temperature = Free {
            start: 350.,
            lower: Some(200.),
            upper: Some(500.),
        };
        state
            .counts_settings
            .spectrum
            .groups
            .push(nereids_io::project::settings::FitGroup {
                name: "Fe-56".into(),
                members: vec![(26, 56, 1.)],
                density: Fixed(0.125),
            });
        state.counts_settings.spectrum.excluded = vec![true, false];
        state.counts_settings.spectrum.reference_ev = Some(5.);
        state.counts_settings.background_scales = [Fixed(1.5), Fixed(2.)];
        state.counts_settings.beam_shape = Some(nereids_core::types::BeamShape {
            knots_us: vec![1., 7.],
            coefficients: vec![1., 2., 2., 1.],
        });
        state.counts_settings.nodes_per_bin = 8;
        state.transmission_settings.spectrum.temperature = Fixed(777.);
        crate::panel_settings::apply(&mut state);
        let mut a = Acquisition::new(&state).unwrap();
        state.beamline.flight_path_m = 17.;
        state.beamline.delay_us = 4.;
        let edited = Acquisition::new(&state).unwrap();
        assert_eq!(
            edited.calibration.energy_scale,
            EnergyScale {
                flight_path_m: 17.,
                t0_us: 4.
            }
        );
        assert_eq!(
            (
                a.config.temperature.initial,
                a.config.temperature.lower,
                a.config.temperature.upper
            ),
            (350., 200., 500.)
        );
        assert_eq!(a.config.groups[0].density.lower, 0.125);
        assert_eq!(a.config.groups[0].density.upper, 0.125);
        assert_eq!(a.config.nodes_per_bin, 8);
        assert_eq!(a.config.reference_energy_ev, Some(5.));
        assert_eq!(a.template.excluded, Some([true, false].into()));
        assert_eq!(a.config.background_scales.map(|p| p.initial), [1.5, 2.]);
        assert!(
            matches!(a.config.beam,nereids_counts::Beam::FixedShape(ref b) if b.knots_us == [1.,7.] && b.coefficients == [1.,2.,2.,1.])
        );

        a.sample = Arc::new(Array3::ones((8, 1, 9)));
        a.open = Arc::clone(&a.sample);
        a.template.bin_edges_us = (100..=108).map(f64::from).collect();
        a.template.excluded = None;
        a.config = CountsConfig::default();
        for pooled in [false, true] {
            a.config.shared_beam_shape = pooled;
            let calls = std::cell::RefCell::new(Vec::new());
            let (map, _) = a
                .map(None, &|done, total| {
                    calls.borrow_mut().push((done, total));
                    done == total
                })
                .unwrap();
            assert_eq!(map.n_converged, 9);
            let expected: Vec<_> = pooled
                .then_some((0, 9))
                .into_iter()
                .chain((0..=9).map(|i| (i, 9)))
                .collect();
            assert_eq!(calls.into_inner(), expected);
        }
    }
}
