use crate::app::NereidsApp;
use crate::guided::analyze::{Selection, run};
use crate::state::FitInput;

#[test]
fn fits_embedded_project_in_both_panels() {
    let mut app = NereidsApp::new(&egui::Context::default(), None);
    let state = &mut app.state;
    let temp = tempfile::tempdir().unwrap();
    let fixture = crate::walkthrough::copy_fixture(temp.path(), "single-pixel.h5");
    crate::project::load_project_from_path(state, &fixture);
    crate::jobs::wait(state);
    assert_eq!(state.fit_input, FitInput::NormalizedTransmission);
    state.selected_pixel = Some((0, 0));
    run(state, Selection::Pixel);
    crate::jobs::wait(state);
    let result = state
        .pixel_fit_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail));
    let transmission = result.report.clone().unwrap();
    assert!(result.converged, "{result:?}");
    assert!(
        (result.densities[0] - std::f64::consts::LN_2).abs() < 1e-5,
        "{result:?}"
    );
    state.transmission_settings.spectrum.calibrate_time_zero = false;
    state.transmission_settings.spectrum.calibrate_flight_path = false;
    let calibration = crate::guided::analyze::calibrate_pixel(state).unwrap_err();
    assert_eq!(
        calibration,
        "Free at least one geometry or pulse parameter for calibration."
    );
    state.normalization_reference_ev = Some(-1.);
    run(state, Selection::Pixel);
    crate::jobs::wait(state);
    assert_eq!(
        state.notices.latest.detail,
        "Supply a positive normalization reference energy or include an energy bin."
    );
    state.normalization_reference_ev = None;
    state.set_fit_input(FitInput::RawCounts);
    run(state, Selection::Pixel);
    crate::jobs::wait(state);
    let result = state
        .counts_pixel
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail));
    assert!(
        (result.densities[0] - std::f64::consts::LN_2).abs() < 1e-5,
        "{result:?}"
    );
    if let Some(path) = std::env::var_os("NEREIDS_GUI_REPORTS") {
        let counts = state
            .pixel_fit_result
            .as_ref()
            .unwrap()
            .report
            .as_ref()
            .unwrap();
        let reports = serde_json::to_vec(&[transmission.as_ref(), counts.as_ref()]).unwrap();
        std::fs::write(path, reports).unwrap();
    }
    assert_eq!(result.expected_sample.len(), 16);
    assert_eq!(result.expected_open.len(), 16);
    for (&sample, &open) in result.expected_sample.iter().zip(&result.expected_open) {
        assert!((sample - 50.).abs() < 1e-3 && (open - 100.).abs() < 1e-3);
    }
}
