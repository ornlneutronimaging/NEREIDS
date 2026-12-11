use crate::app::NereidsApp;
use crate::state::GuidedStep;
use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{By, Queryable},
};
use std::time::{Duration, Instant};

type Gui = Harness<'static, NereidsApp>;

fn start() -> Gui {
    Harness::builder()
        .with_size([1440., 1000.])
        .build_eframe(|cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);
            crate::theme::configure_fonts(&cc.egui_ctx);
            let mut app = NereidsApp::new(&cc.egui_ctx, None);
            app.state.file_dialogs.test_picks = Some(Default::default());
            app
        })
}

#[track_caller]
fn press(gui: &mut Gui, label: &str) {
    activate(gui, Role::Button, label);
}

#[track_caller]
fn activate(gui: &mut Gui, role: Role, label: &str) {
    let since = Instant::now();
    gui.get(By::new().role(role).label(label)).click_accesskit();
    gui.run_steps(2);
    assert!(
        since.elapsed() < Duration::from_secs(2),
        "{label} exceeded two seconds"
    );
}

fn start_pair(gui: &mut Gui) {
    for label in [
        "Load & Fit Data",
        "Spatially Resolved Mapping",
        "Histogram, Pre-Normalization",
        "Start →",
    ] {
        press(gui, label);
    }
    activate(gui, Role::Link, "Load");
    assert_eq!(gui.state().state.guided_step, GuidedStep::Load);
}

#[test]
fn accessible_workflow_cards() {
    let mut gui = start();
    start_pair(&mut gui);
    for label in [
        "Click to select Sample...",
        "Click to select Open Beam...",
        "Click to select spectrum file...",
    ] {
        gui.get(By::new().role(Role::Button).label(label));
    }
}

mod fixture;

fn pick(gui: &mut Gui, label: &str, path: &std::path::Path) {
    gui.state_mut()
        .state
        .file_dialogs
        .test_picks
        .as_mut()
        .unwrap()
        .push_back(path.to_owned());
    press(gui, label);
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
    let dir = tempfile::tempdir().unwrap();
    let edges = fixture::generate(dir.path());
    let wrong = dir.path().join("wrong.txt");
    std::fs::write(&wrong, "221\n222\n223\n").unwrap();
    let mut gui = start();
    start_pair(&mut gui);
    pick(
        &mut gui,
        "Click to select Sample...",
        &dir.path().join("sample.tif"),
    );
    pick(
        &mut gui,
        "Click to select Open Beam...",
        &dir.path().join("open.tif"),
    );
    pick(&mut gui, "Click to select spectrum file...", &wrong);
    assert!(gui.state().state.load_error);
    let rejection = "Failed to parse spectrum: Shape mismatch: Spectrum has 3 rows for 240 frames";
    assert_eq!(gui.state().state.status_message, rejection);
    assert!(gui.query_all_by_label(rejection).next().is_some());
    pick(&mut gui, "wrong.txt", &edges);
    assert!(!gui.state().state.load_error);
    activate(&mut gui, Role::Link, "Normalize");
    press(&mut gui, "Normalize");
    let state = &gui.state().state;
    let norm = state.normalized.as_ref().unwrap();
    let energy = |t: f64| 0.5 * 1.67492749804e-27 * (25e6 / t).powi(2) / 1.602176634e-19;
    for (i, &actual) in state.energies.as_ref().unwrap().iter().enumerate() {
        let expected = (energy(fixture::edge(i)) * energy(fixture::edge(i + 1))).sqrt();
        assert!(
            (actual / expected - 1.).abs() < 1e-8,
            "frame {i}: {actual} vs {expected} eV"
        );
    }
    let s = state.sample_data.as_ref().unwrap()[[0, 8, 8]];
    let o = state.open_beam_data.as_ref().unwrap()[[0, 8, 8]];
    assert_eq!(
        norm.transmission.dim(),
        (fixture::BINS, fixture::SIDE, fixture::SIDE)
    );
    assert!((norm.transmission[[0, 8, 8]] - s / o).abs() < 1e-12);
    assert!((norm.uncertainty[[0, 8, 8]] - s / o * (1. / s + 1. / o).sqrt()).abs() < 1e-12);
    eprintln!(
        "bin 0 pixel (8,8): {s}/{o}, T={} ± {}",
        norm.transmission[[0, 8, 8]],
        norm.uncertainty[[0, 8, 8]]
    );
}

fn number(gui: &mut Gui, label: &str, value: f64) {
    use egui::accesskit::{Action, ActionData, ActionRequest};
    use egui_kittest::kittest::NodeT;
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
    use crate::state::{EndfFetchResult, FetchTarget};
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
        result: Ok(fixture::material(z, a)),
    })
    .unwrap();
    drop(tx);
    gui.run_steps(2);
}

fn configure(gui: &mut Gui) {
    use crate::state::FetchTarget;
    activate(gui, Role::Link, "Configure");
    number(gui, "Delay (μs):", fixture::T0_US);
    activate(gui, Role::CheckBox, "Enable broadening");
    press(gui, "Add Isotope...");
    press(gui, "Fe");
    press(gui, "Fe-56 (91.75%)");
    select_material(gui, 26, 56, "Add Selected (1)", FetchTarget::Configure);
    press(gui, "Add Element...");
    press(gui, "F");
    select_material(gui, 9, 19, "Add F Group", FetchTarget::Configure);
    let s = &gui.state().state;
    assert_eq!(s.beamline.delay_us, fixture::T0_US);
    assert_eq!(s.beamline.flight_path_m, fixture::PATH_M);
    assert_eq!(s.isotope_entries[0].symbol, "Fe-56");
    assert_eq!(s.isotope_groups[0].members[0].ratio, 1.);
    assert!(
        s.isotope_entries[0].resonance_data.is_some()
            && s.isotope_groups[0].members[0].resonance_data.is_some()
    );
    assert!(s.resolution_enabled);
}

#[test]
fn configured_single_and_natural_group() {
    let mut gui = start();
    start_pair(&mut gui);
    configure(&mut gui);
}
