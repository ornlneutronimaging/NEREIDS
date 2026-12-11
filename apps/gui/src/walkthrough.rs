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
        let expected = (energy(fixture::edge(i)) * energy(fixture::edge(i+1))).sqrt();
        assert!((actual / expected - 1.).abs() < 1e-8, "frame {i}: {actual} vs {expected} eV");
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
