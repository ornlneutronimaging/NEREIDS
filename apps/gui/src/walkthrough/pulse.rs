use super::*;

pub(super) fn calibrated_pulse() {
    use crate::state::ResolutionMode;
    use nereids_physics::{calibration::Calibration, resolution::Resolution};
    let (mut gui, _dir) = fitted_project();
    step(&mut gui, GuidedStep::Configure);
    let path = gui.state().state.geometry.flight_path_m.unwrap();
    let scale = nereids_core::units::EnergyScale {
        t0_us: 0.,
        flight_path_m: path,
    };
    let shape = [0.48, 0.27, 0.1, 0.13, 0., 0.];
    let pulse = nereids_analysis::calibration::moderator(path, shape, [3., 30.], [8, 600]).unwrap();
    let Resolution::IkedaCarpenter(ic) = &pulse else {
        unreachable!()
    };
    let table = std::sync::Arc::new(ic.tabulated().unwrap());
    let state = &mut gui.state_mut().state;
    state.resolution_enabled = true;
    state.resolution_mode = ResolutionMode::Tabulated {
        path: "pulse.dat".into(),
        data: Some(table.clone()),
        source: None,
        error: None,
    };
    state.calibration = Some(Calibration::new(scale, Resolution::Tabulated(table)));
    state.pixel_changed = Ok(false);
    gui.run_steps(3);
    dispatch(
        &mut gui,
        Role::CheckBox,
        "Use nearest kernel outside the table",
    );
    let state = &mut gui.state_mut().state;
    assert!(state.calibration.is_some() && matches!(state.pixel_changed, Ok(true)));
    assert!(crate::panel_settings::transmission(state).extend_response_nearest);
    assert!(crate::panel_settings::counts(state).extend_response_nearest);

    combo(&mut gui, "Family", "Moderator");
    let state = &mut gui.state_mut().state;
    state.resolution_mode = ResolutionMode::Moderator {
        shape: shape.map(Some),
        grid: (3., 30., 8, 600),
        automatic: false,
        nearest: false,
    };
    state.calibration = Some(Calibration::new(scale, pulse));
    state.pixel_changed = Ok(false);
    gui.run_steps(3);
    dispatch(
        &mut gui,
        Role::CheckBox,
        "Use nearest pulse outside the grid",
    );
    let state = &mut gui.state_mut().state;
    assert!(state.calibration.is_some() && matches!(state.pixel_changed, Ok(true)));
    assert!(crate::panel_settings::transmission(state).extend_response_nearest);
    assert!(crate::panel_settings::counts(state).extend_response_nearest);

    combo(&mut gui, "Family", "Gaussian");
    let state = &gui.state().state;
    assert!(state.calibration.is_none());
    assert!(
        state
            .notices
            .latest
            .summary
            .contains("Reference calibration removed")
    );
}
