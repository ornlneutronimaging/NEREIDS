use crate::app::NereidsApp;
use crate::state::GuidedStep;
use egui::accesskit::Role;
use egui_kittest::{
    Harness,
    kittest::{By, NodeT, Queryable},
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
    gui.run_steps(2);
    eprintln!("Action {label}: {:?}", since.elapsed());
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
    gui.state_mut().state.input_mode = crate::state::InputMode::Hdf5Histogram;
    gui.run_steps(2);
    let histogram =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/offset-histogram.h5");
    pick(&mut gui, "Click to select NeXus/HDF5 file...", &histogram);
    assert!(gui.state().state.normalized.is_none());
    pick(&mut gui, "Click to select open beam...", &histogram);
    activate(&mut gui, Role::Link, "Normalize");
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
}

fn missing_flight_path(gui: &mut Gui) {
    use crate::guided::analyze::{Selection, run};
    use crate::state::{DataType, FitInput, InputMode};
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let file = dir.join("missing-flight-path.h5");
    pick(gui, "📂 Open", &dir.join("single-pixel.h5"));
    for mode in [InputMode::Hdf5Histogram, InputMode::Hdf5Event] {
        let s = &mut gui.state_mut().state;
        s.input_mode = mode;
        s.data_type = Some(if mode == InputMode::Hdf5Event {
            DataType::Events
        } else {
            DataType::PreNormalized
        });
        s.rebuild_pipeline();
        s.event_tof_min_us = 400.;
        s.event_tof_max_us = 560.;
        s.event_n_bins = 16;
        s.event_height = 1;
        s.event_width = 1;
        activate(gui, Role::Link, "Load");
        let label = gui
            .state()
            .state
            .hdf5_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("Click to select NeXus/HDF5 file...")
            .to_owned();
        pick(gui, &label, &file);
        pick(gui, "Click to select open beam...", &file);
        if mode == InputMode::Hdf5Event {
            activate(gui, Role::Link, "Bin");
            press(gui, "Histogram Events");
        }
        activate(gui, Role::Link, "Normalize");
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
        activate(gui, Role::Link, "Configure");
        assert_eq!(
            gui.get(By::new().role(Role::SpinButton).label("Flight Path (m):"))
                .value()
                .as_deref(),
            Some("")
        );
        number(gui, "Flight Path (m):", 12.5);
        assert!(gui.state().state.geometry.time_zero_us.is_none());
        number(gui, "Delay (μs):", 0.);
        activate(gui, Role::Link, "Normalize");
        let s = &gui.state().state;
        assert!(s.normalized.is_some());
        let energies = s.energies.as_ref().unwrap();
        assert_eq!(energies.len(), 16);
        let e = |t: f64| 0.5 * 1.67492749804e-27 * (12.5e6 / t).powi(2) / 1.602176634e-19;
        assert!((energies[0] / e(405.) - 1.).abs() < 1e-8);
        activate(gui, Role::Link, "Analyze");
        choose_panel(gui, "Normalized transmission");
        press(gui, "●");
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
    dispatch(gui, Role::Button, label);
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
    let mut gui = start();
    let state = &mut gui.state_mut().state;
    state.fitting_type = Some(crate::state::FittingType::Spatial);
    state.data_type = Some(crate::state::DataType::PreNormalized);
    state.rebuild_pipeline();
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
        gui.run_steps(2);
        assert!(gui.state().state.normalized.is_none());
        assert!(
            gui.state()
                .state
                .status_message
                .contains("open beam is required")
        );
        activate(&mut gui, Role::Link, "Analyze");
        assert!(gui.state().state.normalized.is_none());
        assert!(gui.state().state.pixel_fit_result.is_none());
        let state = &mut gui.state_mut().state;
        assert!(state.preparation_error.is_some());
        if mode == crate::state::InputMode::Hdf5Histogram {
            state.guided_step = GuidedStep::Wizard;
            state.wizard_step = 1;
            gui.run_steps(2);
            press(&mut gui, "Transmission (Already Normalized)");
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
    let state = &mut gui.state_mut().state;
    state.invalidate_results();
    state.input_mode = crate::state::InputMode::TiffPair;
    state.data_type = Some(crate::state::DataType::PreNormalized);
    state.rebuild_pipeline();
    state.sample_data = None;
    state.guided_step = GuidedStep::Configure;
    gui.run_steps(2);
    number(&mut gui, "Flight Path (m):", fixture::PATH_M);
    number(&mut gui, "Delay (μs):", 0.);
    activate(&mut gui, Role::Link, "Load");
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
    pick_path(&mut gui, "Click to select spectrum file...", &wrong);
    assert!(gui.state().state.load_error);
    let rejection = "Failed to parse spectrum: Shape mismatch: Spectrum has 3 rows for 4 frames";
    assert_eq!(gui.state().state.status_message, rejection);
    assert!(gui.query_all_by_label(rejection).next().is_some());
    pick(&mut gui, "wrong.txt", &edges);
    assert!(!gui.state().state.load_error);
    pick(&mut gui, "open.tif", &dir.path().join("reference-open.tif"));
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
    pick(&mut gui, "reference-open.tif", &dir.path().join("open.tif"));
    activate(&mut gui, Role::Link, "Normalize");
    press(&mut gui, "Normalize");
    let state = &gui.state().state;
    let norm = state.normalized.as_ref().unwrap();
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
    number(&mut gui, "PC open beam:", 2.);
    assert!(gui.state().state.normalized.is_none());
    press(&mut gui, "Normalize");
    assert!(
        (gui.state().state.normalized.as_ref().unwrap().transmission[[0, 2, 2]] - 2. * s / o).abs()
            < 1e-12
    );
    activate(&mut gui, Role::Link, "Configure");
    number(&mut gui, "PC sample:", 4.);
    assert!(gui.state().state.normalized.is_none());
    gui.state_mut().state.input_mode = crate::state::InputMode::Hdf5Histogram;
    activate(&mut gui, Role::Link, "Normalize");
    let state = &gui.state().state;
    assert!(
        (state.normalized.as_ref().unwrap().transmission[[0, 2, 2]] - 0.5 * s / o).abs() < 1e-12
    );
    assert_eq!(state.counts_charge_ratio(), 2.);
    let times = state.axis.values.clone();
    let energy = state.energies.as_ref().unwrap()[0];
    activate(&mut gui, Role::Link, "Configure");
    number(&mut gui, "Flight Path (m):", 50.);
    assert_eq!(gui.state().state.spectrum_values().unwrap(), &times);
    assert!((gui.state().state.energies.as_ref().unwrap()[0] / energy - 4.).abs() < 1e-10);
    activate(&mut gui, Role::Link, "Analyze");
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

fn configure(gui: &mut Gui) {
    use crate::state::FetchTarget;
    activate(gui, Role::Link, "Configure");
    number(gui, "Flight Path (m):", fixture::PATH_M);
    number(gui, "Delay (μs):", fixture::T0_US);
    number(gui, "Temperature (K):", fixture::TEMPERATURE_K);
    activate(gui, Role::CheckBox, "Enable broadening");
    number(gui, "Timing W (µs)", 1.);
    number(gui, "Path W (m)", 0.01);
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
    assert_eq!(s.temperature_k, fixture::TEMPERATURE_K);
    assert!(matches!(
        s.resolution_mode,
        crate::state::ResolutionMode::Gaussian {
            delta_t_us: 1.0,
            delta_l_m: 0.01
        }
    ));
}

#[test]
fn configured_single_and_natural_group() {
    let mut gui = start();
    start_pair(&mut gui);
    configure(&mut gui);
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
        gui.get(By::new().role(Role::ComboBox).label("Fit input:"))
            .click_accesskit();
        gui.run_steps(2);
    }
    press(gui, panel);
    if gui.query(item).is_some() {
        gui.key_press(egui::Key::Escape);
        gui.run_steps(2);
    }
    assert_eq!(
        gui.get(By::new().role(Role::ComboBox).label("Fit input:"))
            .value()
            .as_deref(),
        Some(panel)
    );
}

fn save(gui: &mut Gui, saved: &std::path::Path) {
    press(gui, "💾 Save");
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
    let mut gui = start();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/single-pixel.h5");
    pick(&mut gui, "📂 Open", &path);
    activate(&mut gui, Role::Link, "Analyze");
    for panel in ["Normalized transmission", "Raw counts"] {
        if panel == "Raw counts" {
            choose_panel(&mut gui, panel);
        }
        press(&mut gui, "●");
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
        press(&mut gui, "i");
        gui.get_by_label(reason);
        experiment::check_grid(&gui, grid);
    }
    let dir = tempfile::tempdir().unwrap();
    let saved = dir.path().join("pixel.nrd.h5");
    gui.state_mut().state.resolution_enabled = false;
    gui.state_mut().state.resolution_mode = crate::state::ResolutionMode::Gaussian {
        delta_t_us: 2.5,
        delta_l_m: 0.014,
    };
    save(&mut gui, &saved);
    let before = gui.state().state.pixel_fit_result.as_ref().unwrap().clone();
    if gui.query_by_label("Close window").is_some() {
        press(&mut gui, "Close window");
    }
    press(&mut gui, "Sample counts (TOF slice):");
    let state = &gui.state().state;
    assert!(state.pixel_fit_result.is_none() && state.counts_pixel.is_none());
    drop(gui);
    let mut gui = start();
    pick(&mut gui, "📂 Open", &saved);
    assert!(!gui.state().state.resolution_enabled);
    assert!(matches!(
        gui.state().state.resolution_mode,
        crate::state::ResolutionMode::Gaussian {
            delta_t_us: 2.5,
            delta_l_m: 0.014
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

#[test]
fn forward_and_trace_tools() {
    use crate::state::FetchTarget;
    let mut gui = start();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/single-pixel.h5");
    pick(&mut gui, "📂 Open", &path);
    let fe = gui.state().state.isotope_entries[0]
        .resonance_data
        .clone()
        .unwrap();
    activate(&mut gui, Role::Link, "Forward Model");
    press(&mut gui, "Copy from Config");
    let state = &gui.state().state;
    assert_eq!(state.fm_isotope_entries[0].initial_density, 0.4);
    let curve = state.fm_spectrum.as_ref().unwrap();
    assert_eq!(curve.len(), 16, "{}", state.status_message);
    let sigma = |mass: f64, temperature: f64, energy: f64| {
        1. + 8.617333262e-5 * temperature / (2. * mass * energy)
    };
    for (&v, &e) in curve.iter().zip(state.fm_energies.as_ref().unwrap()) {
        let expected = (-0.4 * sigma(fe.awr, state.fm_temperature_k, e)).exp();
        assert!(
            (v - expected).abs() < 1e-9,
            "forward {v}, expected {expected}"
        );
    }
    eprintln!("Forward transmission = {}", curve[0]);
    let group = crate::state::IsotopeGroupEntry {
        z: 26,
        name: "mixture".into(),
        initial_density: 0.25,
        enabled: true,
        members: [(26, 56, 0.4), (9, 19, 0.6)]
            .map(|(z, a, ratio)| {
                let mut material = fe.clone();
                material.isotope = nereids_core::types::Isotope::new(z, a).unwrap();
                if z == 9 {
                    for (_, value) in &mut material.smooth.get_mut(&1).unwrap().points {
                        *value *= 2.;
                    }
                }
                crate::state::GroupMemberState {
                    z,
                    a,
                    ratio,
                    symbol: format!("{}-{a}", endf_mat::element_symbol(z).unwrap()),
                    endf_status: crate::state::EndfStatus::Loaded,
                    resonance_data: Some(material),
                }
            })
            .to_vec(),
    };
    gui.state_mut().state.isotope_groups.push(group);
    press(&mut gui, "Copy from Config");
    let state = &gui.state().state;
    for (&v, &e) in state
        .fm_spectrum
        .as_ref()
        .unwrap()
        .iter()
        .zip(state.fm_energies.as_ref().unwrap())
    {
        assert!((v - (-0.8 * sigma(fe.awr, state.fm_temperature_k, e)).exp()).abs() < 1e-9);
    }
    press(&mut gui, "Push to Config");
    assert_eq!(gui.state().state.isotope_groups[0].members[1].ratio, 0.6);
    activate(&mut gui, Role::Link, "Detectability");
    press(&mut gui, "Copy matrix from Config");
    assert_eq!(gui.state().state.detect_groups[0].members[0].ratio, 0.4);
    press(&mut gui, "Add Trace...");
    press(&mut gui, "F");
    press(&mut gui, "F-19 (100.00%)");
    let mut f = fixture::material(9, 19);
    f.ranges.clear();
    f.smooth = fe.smooth;
    finish_selection(&mut gui, "Add Selected (1)", FetchTarget::DetectTrace, f);
    gui.get_by_label("Advanced").click_accesskit();
    gui.run_steps(3);
    number(&mut gui, "Energy points:", 100.);
    press(&mut gui, "Run Analysis");
    let s = &gui.state().state;
    assert_eq!(s.status_message, "Detectability analysis complete");
    let (symbol, report) = &s.detect_results[0];
    assert_eq!(symbol, "F-19");
    assert_eq!(report.energies.len(), 100);
    let matrix = 0.65_f64;
    let ppm = 1000.;
    let base = (-0.8 * sigma(fe.awr, s.detect_temperature_k, 1.)).exp();
    let contrast =
        base * (-(-ppm * 1e-6 * matrix * sigma(19., s.detect_temperature_k, 1.)).exp_m1());
    let snr = contrast * (s.detect_i0 / base).sqrt();
    assert!((report.peak_snr - snr).abs() < 1e-9);
    assert!((report.peak_delta_t_per_ppm * ppm - contrast).abs() < 1e-11);
    eprintln!("Trace contrast = {contrast}, SNR = {}", report.peak_snr);
    activate(&mut gui, Role::Link, "Forward Model");
    activate(&mut gui, Role::CheckBox, "Enable broadening");
    activate(&mut gui, Role::RadioButton, "From file");
    assert!(gui.state().state.fm_spectrum.is_none());
    assert_eq!(
        gui.state().state.status_message,
        "Resolution file not loaded"
    );
    activate(&mut gui, Role::Link, "Configure");
    number(&mut gui, "Flight Path (m):", 0.);
    activate(&mut gui, Role::Link, "Detectability");
    activate(&mut gui, Role::CheckBox, "Enable broadening");
    press(&mut gui, "Run Analysis");
    assert_eq!(
        gui.state().state.status_message,
        crate::state::BROADENING_PATH_REQUIRED
    );
    assert!(gui.state().state.detect_results.is_empty());
    activate(&mut gui, Role::Link, "Forward Model");
    assert!(gui.state().state.fm_spectrum.is_none());
    assert_eq!(
        gui.state().state.status_message,
        crate::state::BROADENING_PATH_REQUIRED
    );
}
