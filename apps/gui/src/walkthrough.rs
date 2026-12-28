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
    let text = s.notices.latest.detail.to_ascii_lowercase();

    assert!(
        !s.load_error
            && s.last_fit_feedback.as_ref().is_none_or(|f| f.success)
            && !text.contains("failed")
            && !text.contains("error:"),
        "{}",
        s.notices.latest.detail
    );
}

#[track_caller]
fn dispatch(gui: &mut Gui, role: Role, label: &str) {
    gui.get(By::new().role(role).label(label)).click_accesskit();
    gui.run_steps(3);
    if label != "Fit map" {
        feedback::settle(gui);
    }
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
        gui.state().state.notices.latest.detail
    );
}

fn replace_kind(gui: &mut Gui, name: &str) {
    combo(gui, "Input kind", name);
    gui.get_by_label_contains(&format!("switch to {name}?"));
    press(gui, "Replace");
    if gui
        .query(By::new().role(Role::Button).label(name))
        .is_some()
    {
        gui.key_press(egui::Key::Escape);
        gui.run_steps(3);
    }
}

fn combo(gui: &mut Gui, label: &str, value: &str) {
    gui.get(By::new().role(Role::ComboBox).label(label))
        .click_accesskit();
    gui.run_steps(2);
    press(gui, value);
    if gui.state().state.confirm.is_none()
        && gui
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
    if key == egui::Key::Enter {
        feedback::settle(gui);
    }
}

#[test]
fn accessible_workflow_steps() {
    access::contracts();
    let mut gui = start();
    assert!(!gui.state().state.expert);
    shortcut(&mut gui, egui::Modifiers::COMMAND, egui::Key::S);
    assert!(
        gui.state()
            .state
            .notices
            .latest
            .detail
            .contains("Finish Load")
    );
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
    feedback::focused_escape(&mut gui);
    assert!(
        !gui.state()
            .state
            .egui_ctx
            .as_ref()
            .unwrap()
            .text_edit_focused()
    );
    add_iron(&mut gui);
    gui.get_by_label("Choose an instrument response in Set up.");
    combo(&mut gui, "Family", "None");
    press(&mut gui, "Continue to Normalize");
    for label in ["Sample charge", "Open beam charge", "Exposure ratio"] {
        assert_eq!(
            gui.get_by_label(label).value().as_deref(),
            Some("Enter value")
        );
    }
    gui.get_by_label("Enter both proton charges or an exposure ratio in Normalize.");
    assert!(gui.state().state.exposure().is_err());
    number(&mut gui, "Exposure ratio", 1.);
    press(&mut gui, "Normalize");
    let s = &gui.state().state;
    assert_eq!(
        s.exposure().unwrap(),
        nereids_analysis::Exposure::Override(1.)
    );
    assert_eq!(s.geometry.time_zero_us.unwrap_or(f64::NAN), 0.);
    assert_eq!(s.spectrum_values().unwrap().as_slice(), [0.75, 2.75, 8.75]);
    let e = |raw: f64| fixture::reference_energy(20., raw - 0.25);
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
    failures::missing_flight_path(&mut gui);
    access::preferences();
}

pub(crate) mod configuration;
pub(crate) mod fixture;

use configuration::{add_iron, configure, finish_selection};
use feedback::{pick, pick_path};

#[test]
fn measured_tiff_axis_and_normalization() {
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let edges = fixture::normalization_files(dir.path());
    let sample = dir.path().join("normalized.tif");
    std::fs::copy(dir.path().join("sample.tif"), &sample).unwrap();
    for (name, units, values) in [
        (
            "times_Spectra.txt",
            "frame starts in seconds",
            "5 bin edges from 97000000 to 101000000 µs",
        ),
        (
            "times.txt",
            "Using microseconds for a plain list",
            "4 bin centres from 97 to 100 µs",
        ),
    ] {
        let mut test = start();
        let times = dir.path().join(name);
        std::fs::write(&times, "97\n98\n99\n100\n").unwrap();
        step(&mut test, GuidedStep::Load);
        pick(&mut test, "Choose sample", &sample);
        test.get_by_label_contains("name contains ‘normalized’");
        pick(&mut test, "Spectrum file", &times);
        test.get_by_label_contains(units);
        test.get_by_label(values);
        if name == "times.txt" {
            activate(&mut test, Role::RadioButton, "Energy (eV)");
            test.get_by_label("4 bin centres from 97 to 100 eV");
            activate(&mut test, Role::RadioButton, "Time (µs)");
            pick(
                &mut test,
                "Supply uncertainties",
                &dir.path().join("open.tif"),
            );
            step(&mut test, GuidedStep::Configure);
            number(&mut test, "Flight path", 25.);
            number(&mut test, "Time origin", 100.);
            step(&mut test, GuidedStep::Load);
            test.get_by_label_contains("No bin starts after light arrives");
            test.state_mut().state.expert = true;
            activate(&mut test, Role::RadioButton, "Energy (eV)");
            std::fs::write(&times, "97\n98\n99\n").unwrap();
            press(&mut test, "Reload files");
            dispatch(&mut test, Role::Button, "Replace");
            test.get_by_label_contains("times.txt has the wrong number of rows. Use one centre");
        }
    }
    let mut refused = start();
    step(&mut refused, GuidedStep::Load);
    pick(&mut refused, "Choose sample", &sample);
    let wrong = dir.path().join("run_Spectra.txt");
    std::fs::copy(&edges, &wrong).unwrap();
    feedback::pick_path(&mut refused, "Spectrum file", &wrong);
    refused.get_by_label_contains(
        "run_Spectra.txt has the wrong number of rows. Assumed frame starts in seconds",
    );
    refused.get_by_label_contains("choose a copy named run.txt");
    assert!(refused.state().state.load_error);
    step(&mut gui, GuidedStep::Load);
    pick(&mut gui, "Choose sample", &dir.path().join("sample.tif"));
    pick(&mut gui, "Choose open beam", &dir.path().join("open.tif"));
    pick(&mut gui, "Spectrum file", &edges);
    gui.get_by_label_contains("Assumed counts");
    gui.get_by_label_contains("Assumed microseconds for a plain list");
    gui.get_by_label_contains("5 bin edges from");
    assert!(!gui.state().state.load_error);
    press(&mut gui, "Continue to Set up");
    number(&mut gui, "Flight path", fixture::PATH_M);
    number(&mut gui, "Time origin", 0.);
    add_iron(&mut gui);
    combo(&mut gui, "Family", "None");
    step(&mut gui, GuidedStep::Normalize);
    number(&mut gui, "Sample charge", 1.);
    number(&mut gui, "Open beam charge", 1.);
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
    let energy = |t: f64| fixture::reference_energy(25., t);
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
    let expected = fixture::reference_energy(50., fixture::edge(0).midpoint(fixture::edge(1)));
    step(&mut gui, GuidedStep::Configure);
    number(&mut gui, "Flight path", 50.);
    assert_eq!(gui.state().state.spectrum_values().unwrap(), &times);
    assert!((gui.state().state.energies.as_ref().unwrap()[0] / expected - 1.).abs() < 1e-10);
    step(&mut gui, GuidedStep::Analyze);
    experiment::region(&mut gui);
    let selected = gui.state().state.rois[0];
    gui.state_mut().state.rois.push(selected);
    gui.run_steps(2);
    gui.get_by_label("Union of 2 regions");
    configuration::preview_round_trip(&mut gui);
    experiment::energy_axis_without_path(&mut gui, dir.path());
}

fn empty_number(gui: &Gui, label: &str) {
    let field = gui.get(By::new().role(Role::SpinButton).label(label));
    assert_eq!(field.value().as_deref(), Some("Enter value"), "{label}");
}

fn pixel_fit(gui: &Gui) -> &crate::fit_display::SpectrumDisplay {
    let state = &gui.state().state;
    state
        .pixel_fit_result
        .as_ref()
        .unwrap_or_else(|| panic!("{}", state.notices.latest.detail))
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

#[test]
fn configured_single_and_natural_group() {
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let path = fixture::normalization_files(dir.path());
    pick(&mut gui, "Open data", &dir.path().join("sample.tif"));
    pick(&mut gui, "Choose open beam", &dir.path().join("open.tif"));
    pick(&mut gui, "Spectrum file", &path);
    step(&mut gui, GuidedStep::Configure);
    combo(&mut gui, "Family", "Moderator");
    assert_eq!(
        gui.state().state.resolution_mode,
        crate::state::ResolutionMode::moderator()
    );
    for label in [
        "Prompt slope",
        "Prompt intercept",
        "Storage rate",
        "Storage fraction",
        "Burst σ",
        "Channel FWHM",
    ] {
        empty_number(&gui, label);
    }
    configure(&mut gui);
    configuration::check_help(&mut gui);
    gui.set_size(egui::vec2(1024., 700.));
    activate(&mut gui, Role::CheckBox, "Expert");
    access::walk(&mut gui);
    press(&mut gui, "Continue to Normalize");
    number(&mut gui, "Exposure ratio", 1.);
    press(&mut gui, "Normalize");
    configuration::check_help(&mut gui);
    press(&mut gui, "Continue to Analyze");
    access::walk(&mut gui);
    experiment::set_temperature(&mut gui, 299.);
    gui.set_size(egui::vec2(1440., 1000.));
    activate(&mut gui, Role::CheckBox, "Expert");
    configuration::check_help(&mut gui);
    for expected in [Some(0.), None] {
        activate(&mut gui, Role::CheckBox, "Nonnegative Fe-56 density");
        let panel = surface::panel(&gui);
        let nereids_analysis::Param::Free { lower, .. } = panel.spectrum.groups[0].density else {
            panic!()
        };
        assert_eq!(lower, expected);
    }
    step(&mut gui, GuidedStep::Configure);
    configuration::endf_warning(&mut gui);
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

pub(crate) fn undo_rebin(state: &mut crate::state::AppState) {
    let mut gui = start();
    std::mem::swap(&mut gui.state_mut().state, state);
    gui.state_mut().state.expert = true;
    gui.run_steps(3);
    press(&mut gui, "Undo");
    press(&mut gui, "Replace");
    std::mem::swap(&mut gui.state_mut().state, state);
    assert!(!state.rebin_applied);
    assert!(state.sample_data.is_some());
}

pub(crate) fn transmission_file(
    state: &crate::state::AppState,
    root: &std::path::Path,
) -> std::path::PathBuf {
    use nereids_io::project::{EmbeddedData, save_project_with_data};
    let mut snap = crate::project::snapshot_from_state(state);
    snap.input_mode = "transmission_tiff".into();
    snap.data_type = "transmission".into();
    snap.fit_input = "normalized_transmission".into();
    snap.uncertainty_is_estimated = Some(false);
    snap.transmission.spectrum.temperature = snap.counts.spectrum.temperature;
    let file = root.join("transmission.nrd.h5");
    let data = EmbeddedData {
        sample: snap.normalized.as_ref(),
        open_beam: None,
        spectrum: state.spectrum_values().map(Vec::as_slice),
    };
    save_project_with_data(&file, &snap, Some(&data)).unwrap();
    file
}

fn open_transmission(gui: &Gui) -> Gui {
    let dir = tempfile::tempdir().unwrap();
    let file = transmission_file(&gui.state().state, dir.path());
    let mut tx = start();
    pick(&mut tx, "Open project", &file);
    step(&mut tx, GuidedStep::Analyze);
    tx.get_by_label(crate::quantity::FIT_DIRECT);
    tx
}

fn pick_save(gui: &mut Gui, saved: &std::path::Path) {
    press(gui, "Save");
    activate(gui, Role::RadioButton, "Embed all data (for sharing)");
    let label = gui
        .get(By::new().role(Role::Button).label("Save project"))
        .accesskit_node()
        .label()
        .unwrap();
    pick(gui, &label, saved);
}

fn save(gui: &mut Gui, saved: &std::path::Path) {
    pick_save(gui, saved);
    feedback::settle(gui);
    assert!(
        saved.is_file(),
        "{}",
        gui.state().state.notices.latest.detail
    );
}

#[test]
fn both_panels_fit_and_restore_a_pixel() {
    let mut plot = Harness::builder().with_size([640., 300.]).build_ui(|ui| {
        crate::widgets::design::plot(ui, "transmission scale")
            .height(240.)
            .include_y(0.)
            .include_y(1.)
            .include_x(100.)
            .show(ui, |_| {});
    });
    plot.run_steps(4);
    assert!(
        plot.output()
            .shapes
            .iter()
            .any(|s| matches!(&s.shape,egui::Shape::Text(t) if t.galley.text()=="0.5"))
    );

    let mut gui = start();
    let data = tempfile::tempdir().unwrap();
    let path = copy_fixture(data.path(), "single-pixel.h5");
    pick(&mut gui, "Open project", &path);
    select_no_broadening(&mut gui);
    step(&mut gui, GuidedStep::Normalize);
    number(&mut gui, "Exposure ratio", 1.);
    press(&mut gui, "Normalize");
    step(&mut gui, GuidedStep::Analyze);
    gui.get_by_label(crate::quantity::FIT_PAIRED);
    let mut tx = open_transmission(&gui);
    for gui in [&mut tx, &mut gui] {
        shortcut(gui, egui::Modifiers::COMMAND, egui::Key::Enter);
        let fit = pixel_fit(gui);
        let error = fit.uncertainties.as_ref().unwrap()[0];
        assert!(error.is_finite() && error > 0.);
        assert!((fit.densities[0] - std::f64::consts::LN_2).abs() < 3. * error);
        let dof = fit.report.as_ref().unwrap().degrees_of_freedom;
        gui.get_by_label_contains(&format!("· {dof} degrees of freedom"));
        if gui.state().state.fit_input == crate::state::FitInput::NormalizedTransmission {
            let mut view = fit.clone();
            let r = std::sync::Arc::make_mut(view.report.as_mut().unwrap());
            r.degrees_of_freedom = 0;
            r.errors_scaled_by_residual_variance = true;
            let mut h = Harness::builder().build_ui(|ui| {
                crate::guided::analyze::results::fit_results_panel(ui, &gui.state().state, &view);
            });
            h.run_steps(2);
            h.get_by_label("No scaled errors are available with zero degrees of freedom.");
        }
        let reason = fit.termination.unwrap();
        let grid = fit.grid.unwrap();
        assert_eq!(gui.state().state.guided_step, GuidedStep::Results);
        assert!(gui.query_by_label(reason).is_none());
        activate(gui, Role::CheckBox, "Expert");
        gui.get_by_label(reason);
        experiment::check_grid(gui, grid);
        activate(gui, Role::CheckBox, "Expert");
    }
    let dir = tempfile::tempdir().unwrap();
    tools::tool_round_trip(&mut gui, |_, _| {});
    let saved = dir.path().join("pixel.nrd.h5");
    gui.state_mut().state.resolution_enabled = false;
    gui.state_mut().state.resolution_mode = crate::state::ResolutionMode::Gaussian {
        delta_t_us: Some(2.5),
        delta_l_m: Some(0.014),
    };
    gui.state_mut().state.uncertainty_is_estimated = true;
    std::fs::write(&saved, b"earlier document").unwrap();
    for (name, key) in [
        ("pixel", Some(egui::Key::Enter)),
        ("pixel.h5", Some(egui::Key::Enter)),
        ("pixel.h5", Some(egui::Key::Escape)),
        ("pixel.hdf5", None),
    ] {
        let typed = dir.path().join(name);
        pick_save(&mut gui, &typed);
        gui.get_by_label_contains("pixel.nrd.h5?");
        assert_eq!(std::fs::read(&saved).unwrap(), b"earlier document");
        assert!(
            gui.get(By::new().role(Role::Button).label("Cancel"))
                .is_focused()
        );
        if name == "pixel" {
            gui.get_by_label("Replace").focus();
            gui.step();
            assert!(gui.get_by_label("Replace").is_focused());
            gui.input_mut()
                .viewports
                .get_mut(&egui::ViewportId::ROOT)
                .unwrap()
                .events
                .push(egui::ViewportEvent::Close);
            gui.run_steps(3);
            gui.get_by_label("Close project?");
            assert!(gui.get_by_label("Cancel").is_focused());
        }
        if let Some(key) = key {
            gui.state_mut().state.close_after_save = true;
            gui.key_press(key);
            gui.step();
            assert!(!gui.state().state.close_after_save);
            gui.run_steps(2);
            assert!(gui.state().state.confirm.is_none());
            assert!(gui.state().state.job.is_none());
            assert_eq!(std::fs::read(&saved).unwrap(), b"earlier document");
        } else {
            press(&mut gui, "Replace");
        }
        assert!(!typed.exists());
    }
    let before = pixel_fit(&gui).clone();
    if gui.query_by_label("Close window").is_some() {
        press(&mut gui, "Close window");
    }
    step(&mut gui, GuidedStep::Analyze);
    press(&mut gui, "Sample counts at the selected time bin");
    let state = &gui.state().state;
    assert!(state.pixel_fit_result.is_some() && state.counts_pixel.is_some());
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
    gui.get_by_label_contains("deviance per degree of freedom");
    assert!(gui.query_by_label_contains("Unweighted").is_none());
    let restored = pixel_fit(&gui);
    assert_eq!(restored.densities, before.densities);
    assert_eq!(restored.uncertainties, before.uncertainties);
    assert_eq!(
        gui.state().state.fit_input,
        crate::state::FitInput::RawCounts
    );
    configuration::bound_parameter(&mut gui);
    gui.state_mut().state.clear_analyze_downstream();
    experiment::zero_open_beam_map(&mut gui);
    let state = &gui.state().state;
    assert!(state.pixel_fit_result.is_none());
    assert_eq!(state.display_pixel(), Some((0, 0)));
    let label = state.spatial_result.as_ref().unwrap().isotope_labels[0].clone();
    surface::loading(&mut gui);
    press(&mut gui, &label);
    assert_eq!(gui.state().state.display_pixel(), Some((0, 1)));
    gui.get_by_label("Pixel (0, 1) · Fitted");
    step(&mut gui, GuidedStep::Analyze);
    let state = &gui.state().state;
    assert_eq!(state.display_pixel(), Some((0, 1)));
    assert!(state.selected_roi.is_none());
    assert!(crate::guided::analyze::selected_pixel_fit_result_for_overlay(state, 0, 1).is_some());
    surface::off_page_refit(&mut gui);
    step(&mut gui, GuidedStep::Results);
    tools::density_exports(&mut gui, &dir);
}

fn select_no_broadening(gui: &mut Gui) {
    step(gui, GuidedStep::Configure);
    combo(gui, "Family", "None");
}

mod access;
mod experiment;
mod failures;
mod feedback;
mod gallery;

pub(crate) mod surface;
mod tools;

fn check_job_wake() {
    let ctx = egui::Context::default();
    let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
    let worker = gate.clone();
    ctx.set_request_repaint_callback(move |_| {
        worker.wait();
        worker.wait();
    });
    let mut state = crate::state::AppState {
        egui_ctx: Some(ctx),
        guided_step: GuidedStep::Analyze,
        ..Default::default()
    };
    crate::jobs::start(&mut state, crate::notice::Operation::Pixel, |s| {
        s.guided_step = GuidedStep::Results;
    });
    gate.wait();
    crate::jobs::poll(&mut state);
    let pending = state.job.is_some();
    gate.wait();
    assert!(pending);
    crate::jobs::wait(&mut state);
    assert_eq!(state.guided_step, GuidedStep::Results);
}

fn fitted_project() -> (Gui, tempfile::TempDir) {
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(dir.path(), "single-pixel.h5");
    pick(&mut gui, "Open project", &path);
    select_no_broadening(&mut gui);
    step(&mut gui, GuidedStep::Normalize);
    number(&mut gui, "Exposure ratio", 1.);
    press(&mut gui, "Normalize");
    step(&mut gui, GuidedStep::Analyze);
    gui.get_by_label(crate::quantity::FIT_PAIRED);
    press(&mut gui, "Fit pixel");
    (gui, dir)
}

fn calibration_edit(gui: &mut Gui) {
    use nereids_physics::resolution::{GaussianParams, Resolution};
    step(gui, GuidedStep::Analyze);
    configuration::undo_checkbox(gui);
    step(gui, GuidedStep::Configure);
    let s = &mut gui.state_mut().state;
    s.geometry.time_zero_us = Some(0.);
    s.apply_calibration(
        nereids_physics::calibration::Calibration::new(
            nereids_core::units::EnergyScale {
                flight_path_m: 20.20000000000003,
                t0_us: -1.50000000000001,
            },
            Resolution::Gaussian(GaussianParams::new(20.2, 0., 0., 0.).unwrap()),
        ),
        None,
    );
    gui.run_steps(2);
    gui.get(By::new().role(Role::SpinButton).label("Flight path"))
        .click();
    gui.run_steps(2);
    for (key, digit, expected) in [(egui::Key::Num2, "2", 2.), (egui::Key::Num6, "6", 26.)] {
        gui.key_press(key);
        gui.event(egui::Event::Text(digit.into()));
        gui.run_steps(2);
        assert_eq!(gui.state().state.geometry.flight_path_m, Some(expected));
        assert!(gui.state().state.calibration.is_none());
        gui.get_by_label_contains(&format!("Now: flight path {expected} m, time origin 0 µs"));
    }
    let notice = gui.state().state.notices.latest.clone();
    configuration::undo_next_field(gui);
    shortcut(
        gui,
        egui::Modifiers::COMMAND | egui::Modifiers::MAC_CMD,
        egui::Key::Z,
    );
    let s = &gui.state().state;
    assert!(s.calibration.is_some());
    assert_eq!(s.geometry.flight_path_m, Some(20.20000000000003));
    assert_eq!(s.geometry.time_zero_us, Some(-1.50000000000001));
    assert_eq!(notice.summary, "Reference calibration cleared.");
    assert!(
        notice
            .detail
            .contains("flight path 20.2 m, time origin -1.5 µs")
    );
    number(gui, "Time origin", 2.);
    step(gui, GuidedStep::Analyze);
    step(gui, GuidedStep::Results);
    gui.get_by_label("Reference calibration cleared.");
    gui.get_by_label_contains("time origin 2 µs");
    press(gui, "Dismiss message");
    let s = &mut gui.state_mut().state;
    let text = s
        .notices
        .active
        .iter()
        .find(|n| matches!(n.action, Some(crate::notice::Action::Fit(_))))
        .unwrap()
        .summary
        .clone();
    crate::edits::dismiss(s, text.clone());
    assert!(!s.notices.active.iter().any(|n| n.summary == text));
    shortcut(
        gui,
        egui::Modifiers::COMMAND | egui::Modifiers::CTRL,
        egui::Key::Z,
    );
    assert!(gui.state().state.calibration.is_some());
}
