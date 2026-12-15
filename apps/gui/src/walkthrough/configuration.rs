use super::*;

pub(super) fn estimate_labels() {
    use nereids_core::units::EnergyScale;
    use nereids_physics::calibration::{Calibration, CalibrationRole};
    use nereids_physics::resolution::{GaussianParams, Resolution};
    let (mut gui, _dir) = fitted_project();
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    fit.report = None;
    fit.densities = vec![0.0006492];
    fit.uncertainties = Some(vec![0.000001733]);
    gui.run_steps(2);
    gui.get_by_label("(6.492 ± 0.017) × 10^-4");

    step(&mut gui, GuidedStep::Configure);
    let mut cal = Calibration::new(
        EnergyScale {
            t0_us: -0.0001,
            flight_path_m: 25.1234,
        },
        Resolution::Gaussian(GaussianParams::new(25.1234, 1., 0., 0.).unwrap()),
    );
    cal.covariance_roles = vec![CalibrationRole::TimeZero, CalibrationRole::FlightPath];
    cal.values = vec![-0.0001, 25.1234];
    cal.active_bounds = vec![None; 2];
    cal.covariance = vec![vec![Some(0.0004), Some(0.)], vec![Some(0.), Some(0.01)]];
    gui.state_mut().state.calibration = Some(cal);
    gui.get_by_label("Calibrate from a reference sample")
        .click_accesskit();
    gui.run_steps(12);
    gui.get_by_label("Time origin: 0.000 ± 0.020 µs");
    gui.get_by_label("Flight path: 25.12 ± 0.10 m");
}

pub(super) fn bound_parameter(gui: &mut Gui) {
    let original = gui.state().state.pixel_fit_result.clone().unwrap();
    let mut report = original.report.as_deref().unwrap().clone();
    let estimate = report
        .estimates
        .iter_mut()
        .find(|e| e.name == "normalization coefficient 1")
        .unwrap();
    estimate.bound = nereids_analysis::Bound::Upper;
    estimate.standard_error = None;
    let serialized = serde_json::to_value(&report).unwrap();
    assert_eq!(
        serialized["bound_parameters"],
        serde_json::json!(["normalization coefficient 1"])
    );
    assert_eq!(serialized["errors_conditional"], true);
    gui.state_mut().state.pixel_fit_result = Some(
        crate::fit_display::SpectrumDisplay::from_report(report.into()),
    );
    gui.run_steps(2);
    gui.get_by_label_contains("Parameters at a bound (normalization coefficient 1)");
    gui.state_mut().state.pixel_fit_result = Some(original);
    gui.run_steps(2);
}

fn select_material(gui: &mut Gui, z: u32, a: u32, submit: &str, target: crate::state::FetchTarget) {
    finish_selection(gui, submit, target, fixture::material(z, a));
}

pub(super) fn finish_selection(
    gui: &mut Gui,
    submit: &str,
    target: crate::state::FetchTarget,
    material: nereids_endf::resonance::ResonanceData,
) {
    use crate::state::EndfFetchResult;
    let (z, a) = (material.isotope.z(), material.isotope.a());
    gui.get(By::new().role(Role::Button).label(submit))
        .click_accesskit();
    gui.step();
    let state = &mut gui.state_mut().state;
    crate::jobs::receive(
        state,
        EndfFetchResult {
            z,
            a,
            symbol: format!("{}-{a}", endf_mat::element_symbol(z).unwrap()),
            target,
            result: Ok(material),
        },
    );
    gui.run_steps(2);
}

pub(super) fn add_iron(gui: &mut Gui) {
    press(gui, "Add Isotope...");
    press(gui, "Fe");
    press(gui, "Fe-56");
    select_material(
        gui,
        26,
        56,
        "Add selected",
        crate::state::FetchTarget::Configure,
    );
}

pub(super) fn configure(gui: &mut Gui) {
    use crate::state::FetchTarget;
    step(gui, GuidedStep::Configure);
    number(gui, "Flight path", fixture::PATH_M);
    number(gui, "Time origin", fixture::T0_US);
    combo(gui, "Family", "Gaussian");
    for name in ["Timing width", "Path width"] {
        assert_eq!(
            gui.get(By::new().role(Role::SpinButton).label(name))
                .value()
                .as_deref(),
            Some("Enter value")
        );
    }
    shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowRight);
    assert!(
        gui.state()
            .state
            .notices
            .latest
            .detail
            .contains("both timing and path widths")
    );
    press(gui, "Dismiss message");
    number(gui, "Timing width", 1.);
    number(gui, "Path width", 0.01);
    if !gui.state().state.expert {
        activate(gui, Role::CheckBox, "Expert");
    }
    press(gui, "Add Isotope...");
    press(gui, "Fe");
    press(gui, "Fe-56");
    select_material(gui, 26, 56, "Add selected", FetchTarget::Configure);
    press(gui, "Add Element...");
    press(gui, "F");
    select_material(gui, 9, 19, "Add F Group", FetchTarget::Configure);
    let s = &gui.state().state;
    assert_eq!(s.geometry.time_zero_us.unwrap_or(f64::NAN), fixture::T0_US);
    assert_eq!(
        s.geometry.flight_path_m.unwrap_or_default(),
        fixture::PATH_M
    );
    assert_eq!(s.isotope_entries[0].symbol, "Fe-56");
    assert_eq!(s.isotope_groups[0].members[0].ratio, 1.);
    assert!(
        s.isotope_entries[0].resonance_data.is_some()
            && s.isotope_groups[0].members[0].resonance_data.is_some()
    );
    assert!(s.resolution_enabled);

    assert!(matches!(
        s.resolution_mode,
        crate::state::ResolutionMode::Gaussian {
            delta_t_us: Some(1.0),
            delta_l_m: Some(0.01)
        }
    ));
}
