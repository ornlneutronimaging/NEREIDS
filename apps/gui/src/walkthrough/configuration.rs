use super::*;

pub(super) fn endf_warning(gui: &mut Gui) {
    let mut warnings = Vec::new();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data/endf/sections/K-40.endf");
    nereids_io::endf::EndfRetriever::read_local_with_warnings(&path, |w| warnings.push(w)).unwrap();
    let notices = &mut gui.state_mut().state.notices;
    notices.endf_warnings(&warnings);
    assert!(notices.latest.detail.contains("K-40 MF=2 MT=151"));
    gui.run_steps(2);
    gui.get_by_label(&warnings[0]);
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
        empty_number(gui, name);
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

pub(super) fn pulse_edit(gui: &mut Gui, file: &std::path::Path) {
    use crate::state::{AppState, ResolutionMode, SaveDataMode};
    step(gui, GuidedStep::Configure);
    let s = &mut gui.state_mut().state;
    s.before_calibration.as_mut().unwrap().flight_path_m = None;
    s.file_geometry.flight_path_m = None;
    s.resolution_enabled = true;
    s.resolution_mode = ResolutionMode::Gaussian {
        delta_t_us: Some(1.),
        delta_l_m: Some(0.01),
    };
    gui.run_steps(2);
    gui.get(By::new().role(Role::SpinButton).label("Path width"))
        .click();
    gui.run_steps(2);
    for digit in ["0", ".", "0", "2"] {
        gui.event(egui::Event::Text(digit.into()));
        gui.run_steps(2);
    }
    gui.key_press(egui::Key::Enter);
    gui.run_steps(2);
    let check = |s: &AppState| {
        let ResolutionMode::Gaussian {
            delta_t_us,
            delta_l_m,
        } = s.resolution_mode
        else {
            panic!()
        };
        assert_eq!((delta_t_us, delta_l_m), (Some(1.), Some(0.02)));
    };
    let s = &mut gui.state_mut().state;
    check(s);
    crate::project::on_save_project_picked(s, file.to_owned(), SaveDataMode::Embedded);
    crate::jobs::wait(s);
    let mut fresh = AppState::default();
    crate::project::load_project_from_path(&mut fresh, file);
    crate::jobs::wait(&mut fresh);
    check(&fresh);
}

pub(super) fn moderator_refit(
    mut page: Harness<crate::state::AppState>,
    fit: impl Fn(&mut Harness<crate::state::AppState>),
) {
    use nereids_analysis::{Param, TransmissionInstrument::Moderator};
    let first = page.state().calibration_report.as_ref().unwrap();
    let entered = first.calibration.resolution.clone();
    let path = page.state().fit_geometry().flight_path_m.unwrap();
    let toggle = |page: &mut Harness<crate::state::AppState>, label: &str| {
        page.get_by_label(label).click_accesskit();
        page.run_steps(2);
    };
    let shape_box = "Also fit the pulse shape";
    toggle(&mut page, "Calibrate flight path");
    toggle(&mut page, shape_box);
    fit(&mut page);
    let r = page.state().calibration_report.as_ref().unwrap();
    let settings = &r.provenance.as_ref().unwrap().settings;
    assert_eq!(settings.flight_path_m, Some(Param::Fixed(path)));
    assert_eq!(r.calibration.flight_path_m, path);
    assert!(matches!(settings.time_zero_us, Some(Param::Free { .. })));
    assert!(
        matches!(&settings.instrument, Some(Moderator { shape, .. }) if shape.iter().all(|p| matches!(p, Param::Free { .. })))
    );

    // The flat fixture cannot move the pulse. Give the previous calibration
    // a distinct storage rate so reusing its kernel would fail the test.
    let s = page.state_mut();
    let prior = &mut s.calibration_report.as_mut().unwrap().calibration;
    let nereids_analysis::SavedResolution::Moderator { beta, .. } = &mut prior.resolution else {
        panic!()
    };
    *beta = 0.2;
    let i = prior.roles.iter().position(|role| role == "Beta").unwrap();
    prior.values[i] = *beta;
    s.calibration = Some(crate::project_calibration::load(prior.clone()).unwrap());
    toggle(&mut page, shape_box);
    let shown = [
        "Prompt slope",
        "Prompt intercept",
        "Storage rate",
        "Storage fraction",
        "Burst σ",
        "Channel FWHM",
    ]
    .map(|label| {
        page.get(By::new().role(Role::SpinButton).label(label))
            .accesskit_node()
            .numeric_value()
            .unwrap()
    });
    assert_eq!(shown, [0.48, 0.27, 0.1, 0.13, 0., 0.]);
    fit(&mut page);
    let r = page.state().calibration_report.as_ref().unwrap();
    assert_eq!(r.calibration.resolution, entered);
    assert_eq!(r.calibration.roles, ["TimeZero"]);

    toggle(&mut page, shape_box);
    page.state_mut().dead_pixels = Some(ndarray::array![[true, true, true]]);
    page.run_steps(2);
    fit(&mut page);
    let msg = &page.state().notices.latest.summary;
    assert!(msg.contains("more counts"), "{msg}");
}

fn type_three(gui: &mut Gui, field: &str) {
    gui.get(By::new().role(Role::SpinButton).label(field))
        .click();
    gui.run_steps(2);
    gui.key_press(egui::Key::Num3);
    gui.event(egui::Event::Text("3".into()));
    gui.run_steps(2);
}

pub(super) fn undo_next_field(gui: &mut Gui) {
    type_three(gui, "Time origin");
    assert_eq!(gui.state().state.geometry.time_zero_us, Some(3.));
    gui.key_press(egui::Key::Enter);
    gui.run_steps(3);
    shortcut(gui, egui::Modifiers::COMMAND, egui::Key::Z);
    let s = &gui.state().state;
    assert_eq!(s.geometry.time_zero_us, Some(0.));
    assert_eq!(s.geometry.flight_path_m, Some(26.));
}

pub(super) fn undo_checkbox(gui: &mut Gui) {
    use crate::quantity as q;
    let fit = gui.state().state.fit_temperature;
    type_three(gui, q::TEMPERATURE.name);
    gui.get(By::new().role(Role::CheckBox).label(q::FIT_TEMPERATURE))
        .click();
    gui.run_steps(3);
    assert_ne!(gui.state().state.fit_temperature, fit);
    shortcut(gui, egui::Modifiers::COMMAND, egui::Key::Z);
    assert_eq!(gui.state().state.fit_temperature, fit);
    assert_eq!(gui.state().state.temperature_k, Some(3.));
    shortcut(gui, egui::Modifiers::COMMAND, egui::Key::Z);

    let limit = "Limit fit window";
    gui.get_by_label(limit).click();
    gui.run_steps(3);
    let original = gui.state().state.fit_energy_range.unwrap();
    type_three(gui, "Min");
    let edited = (3., original.1);
    assert_ne!(original, edited);
    assert_eq!(gui.state().state.fit_energy_range, Some(edited));
    gui.get_by_label(limit).click();
    gui.run_steps(3);
    assert_eq!(gui.state().state.fit_energy_range, None);
    shortcut(gui, egui::Modifiers::COMMAND, egui::Key::Z);
    assert_eq!(gui.state().state.fit_energy_range, Some(edited));
    shortcut(gui, egui::Modifiers::COMMAND, egui::Key::Z);
    assert_eq!(gui.state().state.fit_energy_range, Some(original));
}
