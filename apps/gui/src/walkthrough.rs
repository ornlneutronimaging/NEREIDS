use crate::app::NereidsApp;
use crate::state::GuidedStep;
use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{By, NodeT, Queryable},
};
use std::time::{Duration, Instant};

type Gui = Harness<'static, NereidsApp>;

pub(crate) fn copy_fixture(root: &std::path::Path, name: &str) -> std::path::PathBuf {
    let file = root.join(name);
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(name),
        &file,
    )
    .unwrap();
    file
}

fn start() -> Gui {
    Harness::builder()
        .with_size([1440., 1000.])
        .build_eframe(app)
}
fn app(cc: &mut eframe::CreationContext<'_>) -> NereidsApp {
    egui_extras::install_image_loaders(&cc.egui_ctx);
    crate::theme::configure_fonts(&cc.egui_ctx);
    let mut app = NereidsApp::new(&cc.egui_ctx, None);
    app.state.file_dialogs.test_picks = Some(Default::default());
    app
}

#[track_caller]
fn press(gui: &mut Gui, label: &str) {
    activate(gui, Role::Button, label);
}

#[track_caller]
fn activate(gui: &mut Gui, role: Role, label: &str) {
    dispatch(gui, role, label);
    check_status(gui);
}

fn check_status(gui: &Gui) {
    let s = &gui.state().state;
    let text = s.status_message.to_ascii_lowercase();
    assert!(
        s.native_dialog_warning.is_none(),
        "{:?}",
        s.native_dialog_warning
    );
    assert!(
        !s.load_error
            && s.last_fit_feedback.as_ref().is_none_or(|f| f.success)
            && !text.contains("failed")
            && !text.contains("error:"),
        "{}",
        s.status_message
    );
}

#[track_caller]
fn dispatch(gui: &mut Gui, role: Role, label: &str) {
    let since = Instant::now();
    gui.get(By::new().role(role).label(label)).click_accesskit();
    gui.run_steps(4);
    eprintln!("Action {label}: {:?}", since.elapsed());
    assert!(
        since.elapsed() < Duration::from_secs(2),
        "{label} exceeded two seconds"
    );
}

fn step(gui: &mut Gui, step: GuidedStep) {
    if gui.state().state.guided_step == step {
        return;
    }
    let label = if step == GuidedStep::Landing {
        "Home".into()
    } else {
        format!("{}  {}", step as usize, step.label())
    };
    let selector = By::new().role(Role::Button);
    gui.get(if step == GuidedStep::Landing {
        selector.label(&label)
    } else {
        selector.label_contains(&label)
    })
    .click_accesskit();
    gui.run_steps(3);
    assert_eq!(
        gui.state().state.guided_step,
        step,
        "{}",
        gui.state().state.status_message
    );
}

fn combo(gui: &mut Gui, label: &str, value: &str) {
    gui.get(By::new().role(Role::ComboBox).label(label))
        .click_accesskit();
    gui.run_steps(2);
    press(gui, value);
    if gui
        .query(By::new().role(Role::Button).label(value))
        .is_some()
    {
        gui.key_press(egui::Key::Escape);
    }
    gui.run_steps(2);
}

fn shortcut(gui: &mut Gui, modifier: egui::Modifiers, key: egui::Key) {
    gui.key_press_modifiers(modifier, key);
    gui.run_steps(3);
}

#[test]
fn accessible_workflow_steps() {
    surface::defaults(2);
    let mut gui = start();
    assert!(!gui.state().state.expert);
    shortcut(&mut gui, egui::Modifiers::COMMAND, egui::Key::S);
    assert!(gui.state().state.status_message.contains("Finish Load"));
    shortcut(&mut gui, egui::Modifiers::ALT, egui::Key::ArrowRight);
    assert_eq!(gui.state().state.guided_step, GuidedStep::Load);
    shortcut(&mut gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
    assert_eq!(gui.state().state.guided_step, GuidedStep::Landing);
    let data = tempfile::tempdir().unwrap();
    let histogram = copy_fixture(data.path(), "offset-histogram.h5");
    pick(&mut gui, "Open data", &histogram);
    assert!(gui.state().state.normalized.is_none());
    pick(&mut gui, "Choose open beam", &histogram);
    press(&mut gui, "Continue to Set up");
    gui.get(By::new().role(Role::SpinButton).label("Flight path"))
        .click();
    gui.run_steps(4);
    assert!(
        gui.state()
            .state
            .egui_ctx
            .as_ref()
            .unwrap()
            .text_edit_focused()
    );
    shortcut(&mut gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
    assert_eq!(gui.state().state.guided_step, GuidedStep::Configure);
    shortcut(&mut gui, egui::Modifiers::NONE, egui::Key::Escape);
    assert!(
        !gui.state()
            .state
            .egui_ctx
            .as_ref()
            .unwrap()
            .text_edit_focused()
    );
    add_iron(&mut gui);
    press(&mut gui, "Continue to Normalize");
    press(&mut gui, "Normalize");
    let s = &gui.state().state;
    assert_eq!(s.geometry.time_zero_us.unwrap_or(f64::NAN), 0.);
    assert_eq!(s.spectrum_values().unwrap().as_slice(), [0.75, 2.75, 8.75]);
    let e = |raw: f64| 0.5 * 1.67492749804e-27 * (20e6 / (raw - 0.25)).powi(2) / 1.602176634e-19;
    for (&actual, (lo, hi)) in s
        .energies
        .as_ref()
        .unwrap()
        .iter()
        .zip([(1., 3.), (3., 9.)])
    {
        assert!((actual / e((lo + hi) / 2.) - 1.).abs() < 1e-8);
    }
    assert_eq!(s.geometry.flight_path_m.unwrap_or_default(), 20.);
    missing_flight_path(&mut gui);
    surface::preferences();
}

fn missing_flight_path(gui: &mut Gui) {
    use crate::guided::analyze::{Selection, run};
    use crate::state::{FitInput, InputMode};
    let dir = tempfile::tempdir().unwrap();
    let file = copy_fixture(dir.path(), "missing-flight-path.h5");
    pick(
        gui,
        "Open project",
        &copy_fixture(dir.path(), "single-pixel.h5"),
    );
    for mode in [InputMode::Hdf5Histogram, InputMode::Hdf5Event] {
        let s = &mut gui.state_mut().state;
        s.event_tof_min_us = 400.;
        s.event_tof_max_us = 560.;
        s.event_n_bins = 16;
        s.event_height = 1;
        s.event_width = 1;
        step(gui, GuidedStep::Load);
        pick(gui, "Choose sample", &file);
        if mode == InputMode::Hdf5Event {
            combo(gui, "Input kind", "Event file");
        }
        pick(gui, "Choose open beam", &file);
        if mode == InputMode::Hdf5Event {
            press(gui, "Bin events");
        }
        press(gui, "Continue to Set up");
        shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowRight);
        let s = &gui.state().state;
        assert!(s.sample_data.is_some() && s.open_beam_data.is_some());
        assert!(s.energies.is_none() && s.normalized.is_none());
        assert!(s.status_message.contains("flight path is required"));
        let s = &mut gui.state_mut().state;
        for input in [FitInput::NormalizedTransmission, FitInput::RawCounts] {
            s.set_fit_input(input);
            for selection in [Selection::Pixel, Selection::Region, Selection::Map] {
                run(s, selection);
                assert!(
                    s.status_message.contains("flight path is required"),
                    "{}",
                    s.status_message
                );
                assert!(
                    !s.is_fitting && s.pixel_fit_result.is_none() && s.spatial_result.is_none()
                );
            }
        }
        s.clear_analyze_downstream();
        step(gui, GuidedStep::Configure);
        assert_eq!(
            gui.get(By::new().role(Role::SpinButton).label("Flight path"))
                .value()
                .as_deref(),
            Some("Enter value")
        );
        number(gui, "Flight path", 12.5);
        assert!(gui.state().state.geometry.time_zero_us.is_none());
        number(gui, "Time origin", 0.);
        press(gui, "Continue to Normalize");
        press(gui, "Normalize");
        let s = &gui.state().state;
        assert!(s.normalized.is_some());
        let energies = s.energies.as_ref().unwrap();
        assert_eq!(energies.len(), 16);
        let e = |t: f64| 0.5 * 1.67492749804e-27 * (12.5e6 / t).powi(2) / 1.602176634e-19;
        assert!((energies[0] / e(405.) - 1.).abs() < 1e-8);
        step(gui, GuidedStep::Analyze);
        choose_panel(gui, "Normalized transmission");
        press(gui, "Fit pixel");
        assert!(
            gui.state()
                .state
                .pixel_fit_result
                .as_ref()
                .unwrap()
                .converged
        );
    }
}

mod fixture;

fn pick(gui: &mut Gui, label: &str, path: &std::path::Path) {
    pick_path(gui, label, path);
    check_status(gui);
}

fn pick_path(gui: &mut Gui, label: &str, path: &std::path::Path) {
    gui.state_mut()
        .state
        .file_dialogs
        .test_picks
        .as_mut()
        .unwrap()
        .push_back(path.to_owned());
    if label == "Open project" && gui.state().state.guided_step != GuidedStep::Landing {
        shortcut(gui, egui::Modifiers::COMMAND, egui::Key::O);
    } else {
        dispatch(gui, Role::Button, label);
    }
    assert!(
        gui.state()
            .state
            .file_dialogs
            .test_picks
            .as_ref()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn measured_tiff_axis_and_normalization() {
    surface::defaults(3);
    let mut gui = start();
    let state = &mut gui.state_mut().state;
    state.fitting_type = Some(crate::state::FittingType::Spatial);
    state.data_type = Some(crate::state::DataType::PreNormalized);

    for mode in [
        crate::state::InputMode::Hdf5Histogram,
        crate::state::InputMode::Hdf5Event,
    ] {
        let state = &mut gui.state_mut().state;
        state.invalidate_results();
        state.geometry.flight_path_m = None;
        state.guided_step = GuidedStep::Normalize;
        state.input_mode = mode;
        state.sample_data = Some(std::sync::Arc::new(ndarray::Array3::from_elem(
            (2, 1, 1),
            7.,
        )));
        state.axis.values = vec![100., 200., 300.];
        crate::guided::normalize::prepare_transmission(state);
        gui.run_steps(2);
        assert!(gui.state().state.normalized.is_none());
        assert!(
            gui.state()
                .state
                .status_message
                .contains("open beam is required")
        );
        shortcut(&mut gui, egui::Modifiers::ALT, egui::Key::ArrowRight);
        assert!(gui.state().state.normalized.is_none());
        assert!(gui.state().state.pixel_fit_result.is_none());
        let state = &mut gui.state_mut().state;
        assert!(state.preparation_error.is_some());
        if mode == crate::state::InputMode::Hdf5Histogram {
            step(&mut gui, GuidedStep::Load);
            combo(&mut gui, "Input kind", "Pre-normalized transmission");
            let state = &mut gui.state_mut().state;
            assert!(state.sample_data.is_none() && state.preparation_error.is_none());
            state.sample_data = Some(std::sync::Arc::new(ndarray::Array3::from_elem(
                (2, 1, 1),
                0.5,
            )));
            state.axis.values = vec![100., 200., 300.];
        } else {
            let mut session = crate::state::SessionCache::from_state(state).unwrap();
            session.input_mode = crate::state::InputMode::TransmissionTiff;
            session.flight_path_m = 15.;
            session.delay_us = Some(0.);
            session.apply_to(state);
        }
        let state = &mut gui.state_mut().state;
        assert!(state.preparation_error.is_none());
        state.unweighted = true;
        crate::guided::normalize::prepare_transmission(state);
        if mode == crate::state::InputMode::Hdf5Histogram {
            assert!(state.status_message.contains("flight path is required"));
        } else {
            assert!(state.normalized.is_some());
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let edges = fixture::normalization_files(dir.path());
    let wrong = dir.path().join("wrong.txt");
    std::fs::write(&wrong, "221\n222\n223\n").unwrap();
    step(&mut gui, GuidedStep::Load);
    combo(&mut gui, "Input kind", "Image stack");
    combo(&mut gui, "Input kind", "Pre-normalized transmission");
    pick(&mut gui, "Choose sample", &dir.path().join("sample.tif"));
    assert_eq!(
        gui.state().state.input_mode,
        crate::state::InputMode::TransmissionTiff
    );
    combo(&mut gui, "Input kind", "Image stack");
    pick(&mut gui, "Choose sample", &dir.path().join("sample.tif"));
    pick(&mut gui, "Choose open beam", &dir.path().join("open.tif"));
    pick_path(&mut gui, "Spectrum file", &wrong);
    assert!(gui.state().state.load_error);
    let rejection = "Failed to parse spectrum: Shape mismatch: Spectrum has 3 rows for 4 frames";
    assert_eq!(gui.state().state.status_message, rejection);
    assert!(gui.query_all_by_label(rejection).next().is_some());
    pick(&mut gui, "Spectrum file", &edges);
    assert!(!gui.state().state.load_error);
    let sample = gui.state().state.sample_data.clone().unwrap();
    pick_path(
        &mut gui,
        "Choose open beam",
        &dir.path().join("missing.tif"),
    );
    assert!(gui.state().state.load_error);
    assert!(std::sync::Arc::ptr_eq(
        &sample,
        gui.state().state.sample_data.as_ref().unwrap()
    ));
    pick(
        &mut gui,
        "Choose open beam",
        &dir.path().join("reference-open.tif"),
    );
    assert_eq!(
        gui.state()
            .state
            .open_beam_path
            .as_ref()
            .unwrap()
            .file_name()
            .unwrap(),
        "reference-open.tif"
    );
    assert!(gui.state().state.open_beam_data.is_some());
    press(&mut gui, "Clear open beam");
    assert!(gui.state().state.open_beam_data.is_none() && gui.state().state.sample_data.is_some());
    pick(&mut gui, "Choose open beam", &dir.path().join("open.tif"));
    press(&mut gui, "Continue to Set up");
    number(&mut gui, "Flight path", fixture::PATH_M);
    number(&mut gui, "Time origin", 0.);
    add_iron(&mut gui);
    step(&mut gui, GuidedStep::Normalize);
    press(&mut gui, "Normalize");
    let data = gui.state().state.normalized.clone().unwrap();
    let events = gui.state().state.provenance_log.len();
    step(&mut gui, GuidedStep::Load);
    step(&mut gui, GuidedStep::Normalize);
    gui.run_steps(3);
    let state = &gui.state().state;
    let norm = state.normalized.as_ref().unwrap();
    assert!(std::sync::Arc::ptr_eq(norm, &data));
    assert_eq!(state.provenance_log.len(), events);
    assert!(gui.query_by_label("Spatial Binning").is_none());
    assert!(gui.query_by_label("ROI → Single Spectrum").is_none());
    let energy = |t: f64| 0.5 * 1.67492749804e-27 * (25e6 / t).powi(2) / 1.602176634e-19;
    for (i, &actual) in state.energies.as_ref().unwrap().iter().enumerate() {
        let expected = energy((fixture::edge(i) + fixture::edge(i + 1)) / 2.);
        assert!(
            (actual / expected - 1.).abs() < 1e-8,
            "frame {i}: {actual} vs {expected} eV"
        );
    }
    let s = state.sample_data.as_ref().unwrap()[[0, 2, 2]];
    let o = state.open_beam_data.as_ref().unwrap()[[0, 2, 2]];
    assert_eq!(norm.transmission.dim(), (4, 4, 4));
    assert!((norm.transmission[[0, 2, 2]] - s / o).abs() < 1e-12);
    assert!((norm.uncertainty[[0, 2, 2]] - s / o * (1. / s + 1. / o).sqrt()).abs() < 1e-12);
    eprintln!(
        "bin 0 pixel (2,2): {s}/{o}, T={} ± {}",
        norm.transmission[[0, 2, 2]],
        norm.uncertainty[[0, 2, 2]]
    );
    number(&mut gui, "Open beam charge", 2.);
    assert!(gui.state().state.normalized.is_none());
    press(&mut gui, "Normalize");
    assert!(
        (gui.state().state.normalized.as_ref().unwrap().transmission[[0, 2, 2]] - 2. * s / o).abs()
            < 1e-12
    );
    number(&mut gui, "Sample charge", 4.);
    assert!(gui.state().state.normalized.is_none());
    gui.state_mut().state.input_mode = crate::state::InputMode::Hdf5Histogram;
    press(&mut gui, "Normalize");
    let state = &gui.state().state;
    assert!(
        (state.normalized.as_ref().unwrap().transmission[[0, 2, 2]] - 0.5 * s / o).abs() < 1e-12
    );
    assert_eq!(state.counts_charge_ratio(), 2.);
    let times = state.axis.values.clone();
    let energy = state.energies.as_ref().unwrap()[0];
    step(&mut gui, GuidedStep::Configure);
    number(&mut gui, "Flight path", 50.);
    assert_eq!(gui.state().state.spectrum_values().unwrap(), &times);
    assert!((gui.state().state.energies.as_ref().unwrap()[0] / energy - 4.).abs() < 1e-10);
    step(&mut gui, GuidedStep::Analyze);
    experiment::region(&mut gui);
    let selected = gui.state().state.rois[0];
    gui.state_mut().state.rois.push(selected);
    gui.run_steps(2);
    gui.get_by_label("Union of 2 regions");
    experiment::energy_axis_without_path(&mut gui, dir.path());
}

fn number(gui: &mut Gui, label: &str, value: f64) {
    use egui::accesskit::{Action, ActionData, ActionRequest};
    let (target_node, target_tree) = gui
        .get(By::new().role(Role::SpinButton).label(label))
        .accesskit_node()
        .locate();
    gui.event(egui::Event::AccessKitActionRequest(ActionRequest {
        target_node,
        target_tree,
        action: Action::SetValue,
        data: Some(ActionData::NumericValue(value)),
    }));
    gui.run_steps(2);
}

fn select_material(gui: &mut Gui, z: u32, a: u32, submit: &str, target: crate::state::FetchTarget) {
    finish_selection(gui, submit, target, fixture::material(z, a));
}

fn finish_selection(
    gui: &mut Gui,
    submit: &str,
    target: crate::state::FetchTarget,
    material: nereids_endf::resonance::ResonanceData,
) {
    use crate::state::{EndfFetchResult, FetchTarget};
    let (z, a) = (material.isotope.z(), material.isotope.a());
    gui.get(By::new().role(Role::Button).label(submit))
        .click_accesskit();
    gui.step();
    let (tx, rx) = std::sync::mpsc::channel();
    let state = &mut gui.state_mut().state;
    match target {
        FetchTarget::Configure => state.pending_endf = Some(rx),
        FetchTarget::DetectTrace | FetchTarget::DetectMatrix => {
            state.pending_detect_endf = Some(rx)
        }
        FetchTarget::ForwardModel => state.pending_fm_endf = Some(rx),
    }
    tx.send(EndfFetchResult {
        z,
        a,
        symbol: format!("{}-{a}", endf_mat::element_symbol(z).unwrap()),
        target,
        result: Ok(material),
    })
    .unwrap();
    drop(tx);
    gui.run_steps(2);
}

fn add_iron(gui: &mut Gui) {
    press(gui, "Add Isotope...");
    press(gui, "Fe");
    press(gui, "Fe-56 (91.75%)");
    select_material(
        gui,
        26,
        56,
        "Add Selected (1)",
        crate::state::FetchTarget::Configure,
    );
}

fn configure(gui: &mut Gui) {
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
            .status_message
            .contains("both timing and path widths")
    );
    number(gui, "Timing width", 1.);
    number(gui, "Path width", 0.01);
    if !gui.state().state.expert {
        activate(gui, Role::CheckBox, "Expert");
    }
    press(gui, "Add Isotope...");
    press(gui, "Fe");
    press(gui, "Fe-56 (91.75%)");
    select_material(gui, 26, 56, "Add Selected (1)", FetchTarget::Configure);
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

#[test]
fn configured_single_and_natural_group() {
    surface::defaults(0);
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let path = fixture::normalization_files(dir.path());
    pick(&mut gui, "Open data", &dir.path().join("sample.tif"));
    pick(&mut gui, "Choose open beam", &dir.path().join("open.tif"));
    pick(&mut gui, "Spectrum file", &path);
    configure(&mut gui);
    gui.set_size(egui::vec2(1024., 700.));
    activate(&mut gui, Role::CheckBox, "Expert");
    surface::layout(&gui);
    press(&mut gui, "Continue to Normalize");
    press(&mut gui, "Normalize");
    press(&mut gui, "Continue to Analyze");
    surface::layout(&gui);
    experiment::set_temperature(&mut gui, 299.);
    gui.set_size(egui::vec2(1440., 1000.));
    activate(&mut gui, Role::CheckBox, "Expert");
    step(&mut gui, GuidedStep::Configure);
    press(&mut gui, "Add Element...");
    press(&mut gui, "He");
    gui.get(By::new().role(Role::Button).label("Add He Group"))
        .click_accesskit();
    gui.step();
    let he = gui.state().state.isotope_groups.last().unwrap();
    assert_eq!(he.z, 2);
    assert!((he.members.iter().map(|m| m.ratio).sum::<f64>() - 1.).abs() < 1e-10);
    for z in 1..=118 {
        let raw = nereids_core::types::Isotope::natural_isotopes(z);
        let group = nereids_core::types::IsotopeGroup::natural(z);
        if raw.is_empty() {
            assert!(group.is_err());
        } else {
            let group = group.unwrap();
            assert_eq!(group.n_members(), raw.len());
            assert!(
                (group.members().iter().map(|(_, r)| r).sum::<f64>() - 1.).abs() < 1e-10,
                "Z={z}"
            );
        }
    }
}

fn choose_panel(gui: &mut Gui, panel: &str) {
    let item = By::new().role(Role::Button).label(panel);
    if gui.query(item.clone()).is_none() {
        gui.get(By::new().role(Role::ComboBox).label("Fit path"))
            .click_accesskit();
        gui.run_steps(2);
    }
    press(gui, panel);
    if gui.query(item).is_some() {
        gui.key_press(egui::Key::Escape);
        gui.run_steps(2);
    }
    assert_eq!(
        gui.get(By::new().role(Role::ComboBox).label("Fit path"))
            .value()
            .as_deref(),
        Some(panel)
    );
}

fn save(gui: &mut Gui, saved: &std::path::Path) {
    press(gui, "Save");
    activate(gui, Role::RadioButton, "Embed all data (for sharing)");
    let label = gui
        .get(By::new().role(Role::Button).label_contains("Save (~"))
        .accesskit_node()
        .label()
        .unwrap();
    pick(gui, &label, saved);
    let start_time = Instant::now();
    while gui.state().state.is_saving {
        assert!(start_time.elapsed() < Duration::from_secs(2));
        gui.step();
    }
    assert!(saved.is_file(), "{}", gui.state().state.status_message);
}

#[test]
fn both_panels_fit_and_restore_a_pixel() {
    surface::defaults(1);
    let mut gui = start();
    let data = tempfile::tempdir().unwrap();
    let path = copy_fixture(data.path(), "single-pixel.h5");
    pick(&mut gui, "Open project", &path);
    step(&mut gui, GuidedStep::Analyze);
    for panel in ["Normalized transmission", "Raw counts"] {
        if panel == "Raw counts" {
            step(&mut gui, GuidedStep::Analyze);
            choose_panel(&mut gui, panel);
        }
        shortcut(&mut gui, egui::Modifiers::COMMAND, egui::Key::Enter);
        let s = &gui.state().state;
        let fit = s
            .pixel_fit_result
            .as_ref()
            .unwrap_or_else(|| panic!("{}", s.status_message));
        let error = fit.uncertainties.as_ref().unwrap()[0];
        assert!(error.is_finite() && error > 0.);
        assert!((fit.densities[0] - std::f64::consts::LN_2).abs() < 3. * error);
        let reason = fit.termination.unwrap();
        let grid = fit.grid.unwrap();
        eprintln!("{panel}: {} ± {error}, {reason}", fit.densities[0]);
        assert_eq!(gui.state().state.guided_step, GuidedStep::Results);
        assert!(gui.query_by_label(reason).is_none());
        activate(&mut gui, Role::CheckBox, "Expert");
        gui.get_by_label(reason);
        experiment::check_grid(&gui, grid);
        activate(&mut gui, Role::CheckBox, "Expert");
    }
    let dir = tempfile::tempdir().unwrap();
    tools::tool_round_trip(&mut gui, |_, _| {});
    let saved = dir.path().join("pixel.nrd.h5");
    gui.state_mut().state.resolution_enabled = false;
    gui.state_mut().state.resolution_mode = crate::state::ResolutionMode::Gaussian {
        delta_t_us: Some(2.5),
        delta_l_m: Some(0.014),
    };
    save(&mut gui, &saved);
    let before = gui.state().state.pixel_fit_result.as_ref().unwrap().clone();
    if gui.query_by_label("Close window").is_some() {
        press(&mut gui, "Close window");
    }
    step(&mut gui, GuidedStep::Analyze);
    press(&mut gui, "Sample counts at the selected time bin");
    let state = &gui.state().state;
    assert!(state.pixel_fit_result.is_none() && state.counts_pixel.is_none());
    drop(gui);
    let mut gui = start();
    pick(&mut gui, "Open project", &saved);
    assert!(!gui.state().state.resolution_enabled);
    assert!(matches!(
        gui.state().state.resolution_mode,
        crate::state::ResolutionMode::Gaussian {
            delta_t_us: Some(2.5),
            delta_l_m: Some(0.014)
        }
    ));
    let restored = gui.state().state.pixel_fit_result.as_ref().unwrap();
    assert_eq!(restored.densities, before.densities);
    assert_eq!(restored.uncertainties, before.uncertainties);
    assert_eq!(
        gui.state().state.fit_input,
        crate::state::FitInput::RawCounts
    );
    experiment::zero_open_beam_map(&mut gui);
    let state = &mut gui.state_mut().state;
    state.export_directory = Some(dir.path().to_owned());
    state.spatial_result = Some(crate::fit_display::MapDisplay {
        isotope_labels: ["Hf", "Fe-56", "W"].map(String::from).to_vec(),
        density_maps: [1., 2., 3.].map(|v| ndarray::arr2(&[[v]])).to_vec(),
        uncertainty_maps: vec![ndarray::arr2(&[[0.1]]); 3],
        chi_squared_map: ndarray::arr2(&[[1.]]),
        converged_map: ndarray::arr2(&[[true]]),
        ..Default::default()
    });
    crate::guided::result_widgets::run_export(state);
    for (label, expected) in [("Hf", 1.), ("Fe-56", 2.), ("W", 3.)] {
        let file = std::fs::File::open(dir.path().join(format!("{label}_density.tiff"))).unwrap();
        let mut decoder = tiff::decoder::Decoder::new(file).unwrap();
        let tiff::decoder::DecodingResult::F32(values) = decoder.read_image().unwrap() else {
            panic!()
        };
        assert_eq!(values, [expected]);
    }
    let existing = dir.path().join("W_density.tiff");
    std::fs::write(&existing, b"keep").unwrap();
    crate::guided::result_widgets::run_export(state);
    assert!(state.export_status.as_ref().unwrap().starts_with("Error:"));
    assert_eq!(std::fs::read(existing).unwrap(), b"keep");
    state.export_format = crate::state::ExportFormat::Markdown;
    crate::guided::result_widgets::run_export(state);
    let report = std::fs::read_to_string(dir.path().join("nereids_report.md")).unwrap();
    assert!(report.contains("| Hf | 1.000000e0 |"));
    assert!(report.contains("| Fe-56 | 2.000000e0 |"));
    assert!(report.contains("| W | 3.000000e0 |"));
    state.export_format = crate::state::ExportFormat::Hdf5;
    crate::guided::result_widgets::run_export(state);
    let tree =
        nereids_io::nexus::list_hdf5_tree(&dir.path().join("nereids_results.hdf5"), 2).unwrap();
    for label in ["Hf", "Fe-56", "W"] {
        for group in ["density", "uncertainty"] {
            assert!(
                tree.iter()
                    .any(|entry| entry.path == format!("/{group}/{label}"))
            );
        }
    }
    state.spatial_result.as_mut().unwrap().isotope_labels[1] = "Hf".into();
    state.export_format = crate::state::ExportFormat::Tiff;
    let clean = tempfile::tempdir().unwrap();
    state.export_directory = Some(clean.path().to_owned());
    crate::guided::result_widgets::run_export(state);
    assert!(state.export_status.as_ref().unwrap().contains("duplicate"));
    assert_eq!(std::fs::read_dir(clean.path()).unwrap().count(), 0);
}

mod experiment;
mod gallery;

pub(crate) mod surface;
mod tools;
