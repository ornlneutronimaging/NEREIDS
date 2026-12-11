mod errors;
pub(crate) use errors::fit_error;

use crate::fit_display::{MapDisplay, SpectrumDisplay};
use crate::state::AppState;
use Parameter::{Fixed, Free};
use ndarray::{Array2, ArrayView3};
use nereids_core::units::EnergyScale;
use nereids_endf::resonance::ResonanceData;
use nereids_io::project::settings::{FitParameter, TransmissionInstrument};
use nereids_physics::resolution::Resolution;
use nereids_transmission::fit::*;
use nereids_transmission::{Instrument, Layout, Normalization, Parameter, Role};

pub(crate) struct Settings {
    names: Vec<String>,
    members: Vec<Vec<(ResonanceData, f64)>>,
    times: Vec<f64>,
    edges: Option<Vec<f64>>,
    excluded: Vec<bool>,
    layout: Layout,
    scale: EnergyScale,
    physical_path_m: Option<f64>,
}
pub(crate) fn controls(ui: &mut egui::Ui, state: &mut AppState) {
    let geometry_changed = state.calibration.is_none()
        && ui
            .checkbox(
                &mut state.fit_energy_scale,
                "Fit detector time offset and flight path",
            )
            .changed();
    let background_changed = ui
        .checkbox(
            &mut state.transmission_background,
            "Fit normalization constant and additive background",
        )
        .changed();
    if geometry_changed || background_changed {
        state.clear_analyze_downstream();
    }
}

fn parameter(p: FitParameter) -> Parameter {
    match p {
        FitParameter::Fixed(x) => Fixed(x),
        FitParameter::Free {
            start,
            lower,
            upper,
        } => free(
            start,
            lower.unwrap_or(f64::NEG_INFINITY),
            upper.unwrap_or(f64::INFINITY),
        ),
    }
}
fn instrument(saved: TransmissionInstrument, path: f64) -> Result<Instrument, String> {
    use nereids_physics::resolution::{TabulatedResolution, ikeda_carpenter::SynthesisGrid};
    Ok(match saved {
        TransmissionInstrument::Measured(res) => {
            Instrument::Fixed(crate::project_calibration::resolution(res, path)?)
        }
        TransmissionInstrument::Gaussian(p) => Instrument::Gaussian(p.map(parameter)),
        TransmissionInstrument::Tabulated {
            energies,
            kernels,
            reference_ev,
            width,
        } => Instrument::Tabulated {
            base: TabulatedResolution::from_kernels(energies, kernels, path)
                .map_err(|e| e.to_string())?
                .into(),
            reference_ev,
            width: width.map(parameter),
        },
        TransmissionInstrument::Moderator {
            energy_bounds: [e_min_ev, e_max_ev],
            grid_shape: [n_energies, n_tau],
            shape,
        } => Instrument::Moderator {
            grid: SynthesisGrid {
                e_min_ev,
                e_max_ev,
                n_energies,
                n_tau,
            },
            shape: shape.map(parameter),
        },
    })
}

fn free(start: f64, lower: f64, upper: f64) -> Parameter {
    Free {
        start,
        lower,
        upper,
    }
}
fn value(p: Parameter) -> f64 {
    match p {
        Fixed(x) | Free { start: x, .. } => x,
    }
}
fn blank_layout(scale: EnergyScale, temperature: f64, resolution: Option<Resolution>) -> Layout {
    Layout {
        densities: vec![],
        temperature_k: Fixed(temperature),
        normalization: Normalization {
            reference_ev: 1.,
            coefficients: [Fixed(1.), Fixed(0.), Fixed(0.)],
        },
        background: [Fixed(0.); 5],
        time_zero_us: Fixed(scale.t0_us),
        path_m: Fixed(scale.flight_path_m),
        instrument: resolution.map_or(Instrument::Gaussian([Fixed(0.); 3]), Instrument::Fixed),
    }
}
impl Settings {
    pub(crate) fn new(
        state: &AppState,
        energies: &[f64],
        edges: Option<Vec<f64>>,
        resolution: Option<Resolution>,
    ) -> Result<Self, String> {
        let scale = fit_clock(state)?;
        let times = measured_times(state, energies, scale)?;
        let panel = crate::panel_settings::transmission(state);
        let spectrum = panel.spectrum;
        if !spectrum.excluded.is_empty() && spectrum.excluded.len() != times.len() {
            return Err("Transmission exclusion mask length differs from the data".into());
        }
        let excluded: Vec<_> = energies
            .iter()
            .enumerate()
            .map(|(i, e)| {
                spectrum.excluded.get(i) == Some(&true)
                    || spectrum
                        .energy_range_ev
                        .is_some_and(|(lo, hi)| !(lo..=hi).contains(e))
            })
            .collect();
        let mut layout = blank_layout(scale, spectrum.temperature.start(), resolution);
        let mut names = Vec::new();
        let mut members = Vec::new();
        for group in spectrum.groups {
            names.push(group.name);
            members.push(
                group
                    .members
                    .into_iter()
                    .map(|(z, a, f)| Ok((crate::panel_settings::member(state, z, a)?.clone(), f)))
                    .collect::<Result<Vec<_>, String>>()?,
            );
            layout.densities.push(parameter(group.density));
        }
        if members.is_empty() {
            return Err("Select a loaded isotope or group".into());
        }
        if let Some(saved) = panel.instrument {
            layout.instrument = instrument(saved, scale.flight_path_m)?;
        }
        layout.temperature_k = parameter(spectrum.temperature);
        if let Some(p) = panel.time_zero_us {
            layout.time_zero_us = parameter(p);
        }
        if let Some(p) = panel.flight_path_m {
            layout.path_m = parameter(p);
        }
        layout.background = panel.background.map(parameter);
        let coeff = spectrum.normalization.map(parameter);
        let measured_scale = state.calibration.as_ref().map_or(scale, |c| c.energy_scale);
        layout.normalization = Normalization::new(
            coeff,
            spectrum.reference_ev,
            &times,
            measured_scale,
            Some(&excluded),
        )
        .map_err(errors::model_error)?;
        if let Some(c) = &state.calibration {
            layout.apply_calibration(c);
        }
        Ok(Self {
            names,
            members,
            times,
            edges,
            excluded,
            layout,
            scale,
            physical_path_m: state.require_flight_path().ok(),
        })
    }
    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }
    fn groups(&self) -> Vec<Vec<(&ResonanceData, f64)>> {
        self.members
            .iter()
            .map(|g| g.iter().map(|(r, f)| (r, *f)).collect())
            .collect()
    }
    fn data<'a>(&'a self, y: &'a [f64], sigma: &'a [f64]) -> TransmissionData<'a> {
        TransmissionData {
            times_us: &self.times,
            bin_edges_us: self.edges.as_deref(),
            incident_flux: None,
            transmission: y,
            sigma,
            excluded: Some(&self.excluded),
        }
    }
    pub(crate) fn single(&self, y: &[f64], sigma: &[f64]) -> Result<SpectrumDisplay, String> {
        let groups = self.groups();
        let config = TransmissionConfig {
            groups: &groups,
            layout: self.layout.clone(),
        };
        fit_transmission(&self.data(y, sigma), &config)
            .map(|f| self.display(&f))
            .map_err(fit_error)
    }
    pub(crate) fn calibrate(
        &self,
        y: &[f64],
        sigma: &[f64],
        state: &AppState,
    ) -> Result<
        (
            Calibration,
            nereids_physics::calibration::CalibrationStatistics,
        ),
        String,
    > {
        let groups = self.groups();
        let densities: Vec<_> = self.layout.densities.iter().copied().map(value).collect();
        let reference = Reference {
            densities: &densities,
            temperature_k: value(self.layout.temperature_k),
        };
        let mut layout = self.layout.clone();
        let scale = state
            .calibration
            .as_ref()
            .map_or(self.scale, |c| c.energy_scale);
        let t = scale.t0_us;
        let path = scale.flight_path_m;
        layout.time_zero_us = if state.transmission_settings.spectrum.calibrate_time_zero {
            free(t, t - 10., t + 10.)
        } else {
            Fixed(t)
        };
        layout.path_m = if state.transmission_settings.spectrum.calibrate_flight_path {
            free(path, path * 0.95, path * 1.05)
        } else {
            Fixed(path)
        };
        if state.resolution_enabled || state.calibration.is_some() {
            layout.instrument = match layout.instrument {
                Instrument::Fixed(Resolution::Gaussian(g)) => Instrument::Gaussian([
                    if g.delta_t_us() > 0. {
                        free(g.delta_t_us(), 0., 20.)
                    } else {
                        Fixed(0.)
                    },
                    Fixed(g.delta_l_m()),
                    Fixed(g.delta_e_us()),
                ]),
                Instrument::Fixed(Resolution::Tabulated(base)) => Instrument::Tabulated {
                    base,
                    reference_ev: layout.normalization.reference_ev,
                    width: [free(1., 0.1, 10.), free(0., -1., 1.)],
                },
                other => other,
            };
        }
        calibrate_transmission(
            &self.data(y, sigma),
            &reference,
            &TransmissionConfig {
                groups: &groups,
                layout,
            },
        )
        .map_err(fit_error)
    }
    fn display(&self, f: &TransmissionFit) -> SpectrumDisplay {
        let mut coeff = [0.; 3];
        let mut errors = vec![];
        let mut out = SpectrumDisplay {
            converged: true,
            grid: Some(crate::fit_display::GridDiagnostics {
                bin_averaged: f.bin_averaged,
                level: f.refinement_level,
                max_shift: f.max_grid_shift,
            }),
            iterations: f.iterations,
            termination: Some(match f.termination {
                Termination::Statistical => "Statistical convergence",
                Termination::StepSize => "Step-size convergence",
            }),
            reduced_chi_squared: if f.degrees_of_freedom == 0 {
                f64::NAN
            } else {
                f.chi_square / f.degrees_of_freedom as f64
            },
            anorm: 1.,
            baseline_e_ref_ev: Some(f.reference_energy_ev),
            energy_scale_flight_path_m: self.physical_path_m,
            ..Default::default()
        };
        for p in &f.parameters {
            match p.role {
                Role::Density(_) => {
                    out.densities.push(p.value);
                    errors.push(p.standard_error.unwrap_or(f64::NAN));
                }
                Role::Normalization(i) => coeff[i] = p.value,
                Role::Background(i) if i < 3 => out.background[i] = p.value,
                Role::Background(3) => out.back_d = Some(p.value),
                Role::Background(4) => out.back_f = Some(p.value),
                Role::Temperature => {
                    out.temperature_k = Some(p.value);
                    out.temperature_k_unc = p.standard_error;
                }
                Role::TimeZero if self.physical_path_m.is_some() => {
                    out.t0_us = Some(p.value - self.scale.t0_us)
                }
                Role::FlightPath if self.physical_path_m.is_some() => {
                    out.l_scale = Some(p.value / self.scale.flight_path_m)
                }
                _ => {}
            }
        }
        out.uncertainties = Some(errors);
        out.baseline = Some(coeff);
        out
    }
    pub(crate) fn map(
        &self,
        y: ArrayView3<'_, f64>,
        sigma: ArrayView3<'_, f64>,
        dead: Option<&Array2<bool>>,
        progress: &dyn Fn(usize, usize) -> bool,
    ) -> Result<MapDisplay, String> {
        if y.dim() != sigma.dim() {
            return Err("Transmission and sigma cube dimensions differ".into());
        }
        let (n, h, w) = y.dim();
        let coords: Vec<_> = (0..h)
            .flat_map(|i| (0..w).map(move |j| (i, j)))
            .filter(|p| dead.is_none_or(|m| !m[*p]))
            .collect();
        let empty = || Array2::from_elem((h, w), f64::NAN);
        let mut out = MapDisplay {
            density_maps: vec![empty(); self.names.len()],
            uncertainty_maps: vec![empty(); self.names.len()],
            chi_squared_map: empty(),
            converged_map: Array2::from_elem((h, w), false),
            grid: Array2::from_elem((h, w), None),
            termination_map: Array2::from_elem((h, w), None),
            temperature_map: Some(empty()),
            temperature_uncertainty_map: Some(empty()),
            isotope_labels: self.names.clone(),
            baseline_maps: Some(std::array::from_fn(|_| empty())),
            background_maps: Some(std::array::from_fn(|_| empty())),
            back_d_map: Some(empty()),
            back_f_map: Some(empty()),
            t0_us_map: self.physical_path_m.map(|_| empty()),
            l_scale_map: self.physical_path_m.map(|_| empty()),
            energy_scale_flight_path_m: self.physical_path_m,
            baseline_e_ref_ev: Some(self.layout.normalization.reference_ev),
            n_total: coords.len(),
            ..Default::default()
        };
        if coords.is_empty() {
            return Ok(out);
        }
        let pack = |cube: ArrayView3<'_, f64>| {
            coords
                .iter()
                .flat_map(|&(i, j)| (0..n).map(move |k| cube[[k, i, j]]))
                .collect::<Vec<_>>()
        };
        let values = pack(y);
        let errors = pack(sigma);
        let mask = self.excluded.repeat(coords.len());
        let cube = TransmissionCube {
            times_us: &self.times,
            bin_edges_us: self.edges.as_deref(),
            incident_flux: None,
            rows: 1,
            columns: coords.len(),
            transmission: &values,
            sigma: &errors,
            excluded: Some(&mask),
        };
        let groups = self.groups();
        let result = map_transmission(
            &cube,
            &TransmissionConfig {
                groups: &groups,
                layout: self.layout.clone(),
            },
            &Progress { cancel: progress },
        )
        .map_err(fit_error)?;
        for (xy, fit) in coords.into_iter().zip(result.pixels) {
            let Ok(f) = fit else {
                out.n_failed += 1;
                continue;
            };
            out.n_converged += 1;
            out.converged_map[xy] = true;
            let display = self.display(&f);
            out.grid[xy] = display.grid;
            out.termination_map[xy] = display.termination.map(|reason| (reason, f.iterations));
            out.chi_squared_map[xy] = display.reduced_chi_squared;
            for (i, v) in display.densities.into_iter().enumerate() {
                out.density_maps[i][xy] = v;
                out.uncertainty_maps[i][xy] = display.uncertainties.as_ref().unwrap()[i];
            }
            for i in 0..3 {
                out.baseline_maps.as_mut().unwrap()[i][xy] = display.baseline.unwrap()[i];
                out.background_maps.as_mut().unwrap()[i][xy] = display.background[i];
            }
            out.temperature_map.as_mut().unwrap()[xy] = display.temperature_k.unwrap();
            out.temperature_uncertainty_map.as_mut().unwrap()[xy] =
                display.temperature_k_unc.unwrap_or(f64::NAN);
            out.back_d_map.as_mut().unwrap()[xy] = display.back_d.unwrap();
            out.back_f_map.as_mut().unwrap()[xy] = display.back_f.unwrap();
            if let (Some(map), Some(value)) = (&mut out.t0_us_map, display.t0_us) {
                map[xy] = value;
            }
            if let (Some(map), Some(value)) = (&mut out.l_scale_map, display.l_scale) {
                map[xy] = value;
            }
        }
        Ok(out)
    }
}
pub(crate) fn preview(
    energies: &[f64],
    materials: &[(ResonanceData, f64)],
    temp: f64,
    resolution: Option<&Resolution>,
) -> Result<Vec<f64>, String> {
    let scale = EnergyScale::nominal(resolution.map_or(1., Resolution::flight_path_m));
    let times = energies
        .iter()
        .map(|&e| scale.tof_us(e))
        .collect::<Vec<_>>();
    let groups = materials
        .iter()
        .map(|(r, _)| vec![(r, 1.)])
        .collect::<Vec<_>>();
    let mut layout = blank_layout(scale, temp, resolution.cloned());
    layout.densities = materials.iter().map(|(_, n)| Fixed(*n)).collect();
    predict_transmission(
        &times,
        &TransmissionConfig {
            groups: &groups,
            layout,
        },
    )
    .map_err(fit_error)
}

fn fit_clock(state: &AppState) -> Result<EnergyScale, &'static str> {
    if let Some(reason) = state.fit_path_requirement() {
        return Err(reason);
    }
    Ok(match state.require_flight_path() {
        Ok(path) => EnergyScale {
            t0_us: state.beamline.delay_us,
            flight_path_m: path,
        },
        // For an energy-only fit the coordinate scale cancels in the inverse conversion.
        Err(_) => EnergyScale::nominal(1.),
    })
}

fn measured_times(
    state: &AppState,
    energies: &[f64],
    scale: EnergyScale,
) -> Result<Vec<f64>, String> {
    use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
    if state.spectrum_unit == SpectrumUnit::TofMicroseconds
        && let Some(values) = &state.spectrum_values
    {
        let times: Vec<f64> = match state.spectrum_kind {
            SpectrumValueKind::BinCenters => values.as_ref().clone(),
            SpectrumValueKind::BinEdges => values.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect(),
        };
        if times.len() != energies.len() {
            return Err("Measured time axis and transmission dimensions differ".into());
        }
        return Ok(times);
    }
    Ok(energies.iter().map(|&e| scale.tof_us(e)).collect())
}

pub(crate) fn measured_edges(state: &AppState, n: usize) -> Result<Option<Vec<f64>>, String> {
    use nereids_io::spectrum::{SpectrumUnit, SpectrumValueKind};
    Ok(
        match (
            &state.spectrum_values,
            state.spectrum_unit,
            state.spectrum_kind,
        ) {
            (Some(values), unit, SpectrumValueKind::BinEdges) => {
                if values.len() != n + 1 {
                    return Err("Energy grid and measured bin edges differ in length".into());
                }
                let clock: Vec<_> = match unit {
                    SpectrumUnit::TofMicroseconds => values.as_ref().clone(),
                    SpectrumUnit::EnergyEv => {
                        let scale = fit_clock(state)?;
                        values.iter().map(|&e| scale.tof_us(e)).collect()
                    }
                };
                Some(clock)
            }
            _ => None,
        },
    )
}

pub(crate) fn fitted_spectrum(
    state: &AppState,
    result: &SpectrumDisplay,
    energies: &[f64],
) -> Option<Vec<f64>> {
    let (materials, indices, fractions) =
        crate::widgets::design::collect_all_resonance_data_with_mapping(state);
    if materials.is_empty() || !result.converged {
        return None;
    }
    let mut clock = fit_clock(state).ok()?;
    if let Some(path) = result.energy_scale_flight_path_m {
        clock.flight_path_m = path;
    }
    let times: Vec<_> = measured_times(state, energies, clock)
        .ok()?
        .into_iter()
        .map(|t| t - clock.t0_us)
        .collect();
    let path = clock.flight_path_m * result.l_scale.unwrap_or(1.);
    let instrument = if let Some(c) = &state.calibration {
        Some(c.resolution.clone())
    } else {
        crate::widgets::design::build_resolution_function(
            state.resolution_enabled,
            &state.resolution_mode,
            path,
        )
        .ok()?
    };
    let scale = EnergyScale {
        flight_path_m: path,
        t0_us: result.t0_us.unwrap_or(0.),
    };
    let mut layout = blank_layout(
        scale,
        result.temperature_k.unwrap_or(state.temperature_k),
        instrument,
    );
    layout.densities = indices
        .iter()
        .zip(fractions)
        .map(|(&i, f)| result.densities.get(i).map(|n| Fixed(n * f)))
        .collect::<Option<_>>()?;
    layout.normalization = Normalization {
        reference_ev: result.baseline_e_ref_ev.unwrap_or(1.),
        coefficients: result.baseline.unwrap_or([result.anorm, 0., 0.]).map(Fixed),
    };
    for (p, b) in layout.background.iter_mut().zip(
        result
            .background
            .into_iter()
            .chain([result.back_d.unwrap_or(0.), result.back_f.unwrap_or(0.)]),
    ) {
        *p = Fixed(b);
    }
    let groups = materials.iter().map(|r| vec![(r, 1.)]).collect::<Vec<_>>();
    let edges = measured_edges(state, times.len()).ok()?.map(|edges| {
        edges
            .into_iter()
            .map(|t| t - clock.t0_us)
            .collect::<Vec<_>>()
    });
    predict_sampled_transmission(
        &times,
        edges.as_deref(),
        None,
        &TransmissionConfig {
            groups: &groups,
            layout,
        },
    )
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{EndfStatus, IsotopeEntry};
    use nereids_core::types::Isotope;

    #[test]
    fn fit_options_from_settings() {
        let data = ResonanceData {
            isotope: Isotope::new(26, 56).unwrap(),
            za: 26056,
            awr: 55.,
            ranges: vec![],
            smooth: Default::default(),
        };
        let mut state = AppState {
            temperature_k: 310.,
            fit_temperature: true,
            fit_energy_scale: true,
            fit_energy_range: Some((4., 16.)),
            baseline_enabled: true,
            transmission_background: true,
            isotope_entries: vec![IsotopeEntry {
                z: 26,
                a: 56,
                symbol: "Fe-56".into(),
                enabled: true,
                initial_density: 0.015,
                endf_status: EndfStatus::Loaded,
                resonance_data: Some(data),
            }],
            ..Default::default()
        };
        state.transmission_settings.instrument = Some(TransmissionInstrument::Gaussian([
            FitParameter::Fixed(1.5),
            FitParameter::Fixed(0.03),
            FitParameter::Fixed(0.),
        ]));
        crate::panel_settings::initialize(&mut state);
        for panel in [
            crate::state::FitInput::RawCounts,
            crate::state::FitInput::NormalizedTransmission,
        ] {
            state.set_fit_input(panel);
            let snapshot = crate::project::snapshot_from_state(&state);
            assert_eq!(
                (
                    snapshot.transmission.time_zero_us,
                    snapshot.transmission.flight_path_m
                ),
                (None, None)
            );
            assert_eq!(snapshot.fit_energy_scale, Some(true));
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join("unset-path.h5");
            nereids_io::project::save_project(&file, &snapshot).unwrap();
            let saved = nereids_io::project::load_project(&file).unwrap();
            assert_eq!(saved.transmission.flight_path_m, None);
            assert_eq!(saved.fit_energy_scale, Some(true));
        }
        state.beamline.flight_path_m = 20.;
        state.beamline.delay_us = 2.;
        let config = Settings::new(&state, &[1., 4., 9., 16., 25.], None, None).unwrap();
        assert!(matches!(
            config.layout.instrument,
            Instrument::Gaussian([Fixed(1.5), Fixed(0.03), Fixed(0.)])
        ));
        state.spectrum_unit = nereids_io::spectrum::SpectrumUnit::TofMicroseconds;
        state.spectrum_kind = nereids_io::spectrum::SpectrumValueKind::BinCenters;
        let measured = vec![1050., 850., 740., 620., 540.];
        state.spectrum_values = Some(std::sync::Arc::new(measured.clone()));
        crate::panel_settings::capture(&mut state);
        state.set_fit_input(crate::state::FitInput::RawCounts);
        for path in [20., 30.] {
            state.beamline.flight_path_m = path;
            state.beamline.delay_us = path / 10.;
            let fit = Settings::new(&state, &[1., 4., 9., 16., 25.], None, None).unwrap();
            assert_eq!(fit.times, measured);
            for (parameter, expected) in [
                (fit.layout.path_m, [path, 0.95 * path, 1.05 * path]),
                (
                    fit.layout.time_zero_us,
                    [path / 10., path / 10. - 10., path / 10. + 10.],
                ),
            ] {
                let Free {
                    start,
                    lower,
                    upper,
                } = parameter
                else {
                    panic!("Expected free geometry");
                };
                assert_eq!([start, lower, upper], expected);
            }
            let snapshot = crate::project::snapshot_from_state(&state);
            assert_eq!(snapshot.transmission.flight_path_m.unwrap().start(), path);
        }
        state.fit_energy_scale = false;
        state.spectrum_unit = nereids_io::spectrum::SpectrumUnit::EnergyEv;
        state.beamline.flight_path_m = 0.;
        state.transmission_settings.instrument = None;
        state.transmission_settings.time_zero_us = Some(FitParameter::Fixed(17.));
        state.transmission_settings.flight_path_m = Some(FitParameter::Fixed(30.));
        let energy_only = Settings::new(&state, &[1., 4., 9.], None, None).unwrap();
        assert!(energy_only.physical_path_m.is_none());
        let scale = EnergyScale {
            t0_us: value(energy_only.layout.time_zero_us),
            flight_path_m: value(energy_only.layout.path_m),
        };
        for (t, e) in energy_only.times.iter().zip([1., 4., 9.]) {
            assert!((scale.energy_ev(*t) - e).abs() < 1e-12);
        }
        state.beamline.flight_path_m = 20.;
        state.spectrum_values = None;
        assert_eq!(config.names, ["Fe-56"]);
        assert_eq!(config.excluded, [true, false, false, false, true]);
        assert!(matches!(
            config.layout.densities[0],
            Free {
                start: 0.015,
                lower: 0.,
                upper: f64::INFINITY
            }
        ));
        assert!(matches!(
            config.layout.temperature_k,
            Free {
                start: 310.,
                lower: 1.,
                upper: f64::INFINITY
            }
        ));
        assert!(matches!(
            config.layout.path_m,
            Free {
                start: 20.,
                lower: 19.,
                upper: 21.
            }
        ));
        assert!(matches!(
            config.layout.time_zero_us,
            Free {
                start: 2.,
                lower: -8.,
                upper: 12.
            }
        ));
        assert!((config.layout.normalization.reference_ev - 8.).abs() < 1e-12);
        assert!(matches!(
            config.layout.normalization.coefficients[2],
            Free {
                start: 0.,
                lower: -0.05,
                upper: 0.05
            }
        ));
        assert!(matches!(
            config.layout.background,
            [Free { .. }, Free { .. }, Free { .. }, Fixed(0.), Fixed(0.)]
        ));
    }
}
