use super::*;
mod close;
mod preview;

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

pub(super) fn fresh_pair(gui: &mut Gui) {
    number(gui, "Sample charge", 1.);
    number(gui, "Open beam charge", 1.);
    assert!(gui.query_by_label_contains("Exposure changed.").is_none());
    let mut s = crate::jobs::snapshot(&gui.state().state)();
    assert!(s.exposure().is_ok() && s.geometry.flight_path_m.is_some());
    let reason = |s: &crate::state::AppState| crate::guided::blocked(s, GuidedStep::Analyze);
    assert_eq!(reason(&s), Some("Normalize the data first."));
    s.axis.unit = nereids_analysis::SpectrumUnit::EnergyEv;
    crate::guided::normalize::beamline_changed(&mut s);
    assert_eq!(reason(&s), Some("Normalize the data first."));
    press(gui, "Normalize");
    super::zoom::file_path(&gui.state().state);
    preview::fixed_ratio(gui);
}

pub(super) fn region_revisit(s: &mut crate::state::AppState) {
    use crate::guided::analyze::Selection;
    let original = s.rois.clone();
    s.target = Selection::Region;
    s.selected_roi = Some(0);
    s.rois[0].x_end = 1;
    let mut counts = Vec::new();
    for step in [GuidedStep::Results, GuidedStep::Analyze].repeat(2) {
        s.guided_step = step;
        let page = Harness::builder().build_ui(|ui| crate::guided::guided_content(ui, s));
        let refit = page.get_by_label("Refit region");
        assert!(!refit.accesskit_node().is_disabled());
        drop(page);
        counts.push(s.preview_spectrum.borrow().as_ref().unwrap().scans);
    }
    assert_eq!(counts, [1, 2, 2, 2]);
    s.rois.clear();
    for step in [GuidedStep::Analyze, GuidedStep::Results] {
        s.guided_step = step;
        let page = Harness::builder().build_ui(|ui| crate::guided::guided_content(ui, s));
        let disabled = |label: &str| page.get_by_label(label).accesskit_node().is_disabled();
        assert!(disabled("Refit region"));
        assert_eq!(page.query_all_by_label_contains("Shift-drag").count(), 1);
        if step == GuidedStep::Analyze {
            assert!(disabled("Fit region"));
        } else {
            page.get_by_label("In Analyze, Shift-drag on the image to draw a region.");
        }
    }
    s.target = Selection::Pixel;
    s.guided_step = GuidedStep::Analyze;
    let page = Harness::builder().build_ui(|ui| crate::guided::guided_content(ui, s));
    assert_eq!(page.query_all_by_label_contains("Shift-drag").count(), 1);
    drop(page);
    preview::drawing(s);
    s.rois = original;
    s.set_counts_charge_ratio_override(Some(2.));
    let hint = "Exposure changed. Run Normalize again to enable Analyze.";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("changed.nrd.h5");
    crate::project::on_save_project_picked(s, path.clone(), crate::state::SaveDataMode::Embedded);
    crate::jobs::wait(s);
    let mut opened = crate::state::AppState::default();
    crate::project::load_project_from_path(&mut opened, &path);
    crate::jobs::wait(&mut opened);
    for state in [&mut *s, &mut opened] {
        let reason = crate::guided::blocked(state, GuidedStep::Analyze);
        assert_eq!(reason, Some(hint));
        for step in [GuidedStep::Normalize, GuidedStep::Results] {
            state.guided_step = step;
            let page = Harness::builder().build_ui(|ui| crate::guided::guided_content(ui, state));
            page.get_by_label(hint);
            assert!(
                page.query_by_label_contains("changed since this fit")
                    .is_none()
            );
        }
    }
    preview::export(&mut opened);
}

pub(super) fn map_disabled(gui: &Gui, expected: bool) {
    let button = gui.get(By::new().role(Role::Button).label("Fit map"));
    assert_eq!(button.accesskit_node().is_disabled(), expected);
    assert!(crate::jobs::blocked(&gui.state().state, crate::notice::Operation::Pixel).is_none());
}

pub(super) fn preview_round_trip(gui: &mut Gui) {
    let scans = |s: &crate::state::AppState| s.preview_spectrum.borrow().as_ref().unwrap().scans;
    let last = gui.state_mut().state.rois.pop().unwrap();
    gui.run_steps(2);
    gui.state_mut().state.rois.push(last);
    gui.run_steps(2);
    step(gui, GuidedStep::Normalize);
    let warm = scans(&gui.state().state);
    press(gui, "Continue to Analyze");
    assert_eq!(gui.state().state.guided_step, GuidedStep::Analyze);
    press(gui, "Previous step");
    assert_eq!(gui.state().state.guided_step, GuidedStep::Normalize);
    assert_eq!(scans(&gui.state().state), warm);
    step(gui, GuidedStep::Analyze);
    let last = gui.state_mut().state.rois.pop().unwrap();
    gui.run_steps(2);
    assert_eq!(scans(&gui.state().state), warm);
    gui.state_mut().state.rois.push(last);
    gui.run_steps(2);
    for (item, keyboard) in [("Pixel", false), ("Region", true)] {
        gui.get(By::new().role(Role::ComboBox).label("Fit target"))
            .click_accesskit();
        gui.run_steps(2);
        let option = || gui.get(By::new().role(Role::Button).label(item));
        if keyboard {
            option().focus();
            gui.step();
            gui.key_press(egui::Key::Enter);
        } else {
            option().click_accesskit();
        }
        gui.run_steps(3);
        assert!(
            gui.query(By::new().role(Role::Button).label(item))
                .is_none(),
            "{item}"
        );
        gui.get_by_label(&format!("Fit {}", item.to_lowercase()));
    }
}

pub(super) fn check_help(gui: &mut Gui) {
    use crate::theme::TextSize;
    let state = &gui.state().state;
    let original = state.egui_ctx.as_ref().unwrap().content_rect().size();
    let setup = state.guided_step == GuidedStep::Configure;
    let label = "Calibrate from a reference sample";
    if setup {
        gui.get_by_label(label).click_accesskit();
        gui.run_steps(10);
    }
    for size in [TextSize::Default, TextSize::Large] {
        gui.state_mut().state.display.size = size;
        for width in [1024., 1280., 1440.] {
            gui.set_size(egui::vec2(width, 1100.));
            gui.run_steps(3);
            if setup {
                gui.get_by_label_contains("A thermometer measures");
                for node in gui.query_all(By::new().role(Role::Label)) {
                    assert!(
                        node.rect().right() <= width,
                        "{} {:?}",
                        access::name(&node),
                        node.rect()
                    );
                }
            } else {
                let hint = gui.get_by_label("Sample / open beam").rect();
                assert!(
                    hint.width() > 100. && hint.height() < 30. && hint.right() <= width,
                    "{width} {size:?} {hint:?}"
                );
            }
        }
    }
    gui.state_mut().state.display.size = TextSize::Default;
    gui.set_size(original);
    if setup {
        gui.get_by_label(label).click_accesskit();
    }
    gui.run_steps(10);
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
    let s = page.state_mut();
    // Unit cross section and transmission 1/2 keep the test independent of solver progress.
    s.reference.densities = vec![Some(std::f64::consts::LN_2)];
    s.axis.unit = nereids_analysis::SpectrumUnit::EnergyEv;
    s.axis.kind = nereids_analysis::SpectrumValueKind::BinCenters;
    // The first fifteen centres are in the calibrated window, the last one only in the raw window.
    s.axis.values = (0..15)
        .map(|i| 10. + i as f64 * 0.005)
        .chain([10.2])
        .collect();
    s.before_calibration.as_mut().unwrap().flight_path_m = Some(20.);
    let refit = |page: &mut Harness<crate::state::AppState>, df| {
        let s = page.state_mut();
        s.geometry.flight_path_m = Some(20.2);
        s.calibration.as_mut().unwrap().energy_scale.flight_path_m = 20.2;
        crate::guided::normalize::beamline_changed(s);
        let displayed = s.energies.clone().unwrap();
        assert!((displayed[0] - 10.201).abs() < 1e-8 && displayed[15] > 10.4);
        s.fit_energy_range = Some((10.15, 10.30));
        fit(page);
        let report = page.state().calibration_report.as_ref().unwrap();
        let p = report.provenance.as_ref().unwrap();
        assert_eq!(p.settings.spectrum.energy_range_ev, Some((10.15, 10.30)));
        assert_eq!(p.geometry.flight_path_m, Some(20.));
        assert_eq!(report.degrees_of_freedom, df);
        assert_eq!(nereids_analysis::result_energies(p).unwrap(), displayed);
    };
    let toggle = |page: &mut Harness<crate::state::AppState>, label: &str| {
        page.get_by_label(label).click_accesskit();
        page.run_steps(2);
    };
    let shape_box = "Also fit the pulse shape";
    toggle(&mut page, "Calibrate flight path");
    toggle(&mut page, shape_box);
    refit(&mut page, 8);
    let r = page.state().calibration_report.as_ref().unwrap();
    let settings = &r.provenance.as_ref().unwrap().settings;
    assert_eq!(settings.flight_path_m, Some(Param::Fixed(20.)));
    assert_eq!(r.calibration.flight_path_m, 20.);
    assert!(matches!(settings.time_zero_us, Some(Param::Free { .. })));
    assert!(
        matches!(&settings.instrument, Some(Moderator { shape, .. }) if shape.iter().all(|p| matches!(p, Param::Free { .. })))
    );

    // The flat fixture cannot move the pulse. Give the previous calibration
    // a distinct storage rate so reusing its kernel would fail the test.
    let s = page.state_mut();
    let prior = &mut std::sync::Arc::make_mut(s.calibration_report.as_mut().unwrap()).calibration;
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
    refit(&mut page, 14);
    let r = page.state().calibration_report.as_ref().unwrap();
    assert_eq!(r.calibration.resolution, entered);
    assert_eq!(r.calibration.roles, ["TimeZero"]);

    toggle(&mut page, shape_box);
    page.state_mut().fit_energy_range = Some((5000., 6000.));
    page.run_steps(2);
    fit(&mut page);
    let n = &page.state().notices.latest;
    assert!(
        n.action == Some(crate::notice::Action::FullRange),
        "{}",
        n.summary
    );
    assert!(!n.summary.contains("more counts"));
    let s = page.state_mut();
    s.input_mode = crate::state::InputMode::TiffPair;
    s.open_beam_data = s.sample_data.clone();
    s.clear_exposure();
    fit(&mut page);
    let n = &page.state().notices.latest;
    assert!(
        n.summary.contains("Normalize") && n.action.is_none(),
        "{}",
        n.summary
    );
    assert!(!n.summary.contains("more counts"));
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

fn hold_job(
    s: &mut crate::state::AppState,
    op: crate::notice::Operation,
) -> std::sync::mpsc::Sender<()> {
    let (tx, rx) = std::sync::mpsc::channel();
    let (started, ready) = std::sync::mpsc::channel();
    crate::jobs::start(s, op, move |_| {
        started.send(()).unwrap();
        let _ = rx.recv_timeout(Duration::from_secs(2));
    });
    ready.recv().unwrap();
    tx
}

pub(super) fn save_questions() {
    use crate::{
        edits::Confirm,
        jobs,
        notice::Operation::{Export, Fetch, Save},
    };
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(dir.path(), "single-pixel.h5");
    close::after_export(&path);
    pick(&mut gui, "Open project", &path);
    let s = &mut gui.state_mut().state;
    s.unsaved = true;
    s.pause_publish = true;
    jobs::start(s, crate::notice::Operation::Normalize, |_| {});
    s.confirm = Some(Confirm::Close);
    gui.run_steps(3);
    gui.query_all(By::new().role(Role::Button).label("Save"))
        .last()
        .unwrap()
        .click();
    gui.run_steps(3);
    assert!(
        gui.query_all(By::new().role(Role::Button).label("Cancel"))
            .last()
            .unwrap()
            .is_focused()
    );
    gui.key_press(egui::Key::Enter);
    gui.run_steps(2);
    let s = &mut gui.state_mut().state;
    assert!(s.confirm.is_none() && s.unsaved && !s.allow_close && s.job.is_some());
    s.pause_publish = false;
    assert!(jobs::cancel(s));
    jobs::wait(s);
    let tx = hold_job(s, Fetch);
    s.progress.publish().unwrap();
    s.confirm = Some(Confirm::Close);
    gui.run_steps(3);
    assert!(gui.get_by_label("Discard").accesskit_node().is_disabled());
    gui.key_press(egui::Key::Tab);
    gui.run_steps(2);
    tx.send(()).unwrap();
    jobs::wait(&mut gui.state_mut().state);
    gui.run_steps(2);
    assert!(gui.get_by_label("Cancel").is_focused());
    gui.key_press(egui::Key::Enter);
    gui.run_steps(2);
    let s = &mut gui.state_mut().state;
    assert!(s.confirm.is_none() && s.unsaved && !s.allow_close);
    let tx = hold_job(s, Save);
    assert!(crate::jobs::cancel(s));
    s.notices.route(crate::notice::Notice {
        operation: Some(crate::notice::Operation::Save),
        severity: crate::notice::Severity::Warning,
        step: s.guided_step,
        action: None,
        ..s.notices.latest.clone()
    });
    gui.run_steps(2);
    assert!(!gui.get_by_label("Show log").accesskit_node().is_disabled());
    let s = &mut gui.state_mut().state;
    s.unsaved = true;
    s.confirm = Some(crate::edits::Confirm::Close);
    gui.run_steps(3);
    gui.get_by_label("Waiting for the cancelled save to finish.");
    tx.send(()).unwrap();
    feedback::settle(&mut gui);
    gui.run_steps(2);
    gui.key_press(egui::Key::Enter);
    gui.run_steps(2);
    let s = &gui.state().state;
    assert!(
        s.confirm.is_none() && s.unsaved && !s.allow_close && !s.is_saving && !s.close_after_save
    );
    let s = &mut gui.state_mut().state;
    let mut home = start();
    home.state_mut().state.cached_session = crate::state::SessionCache::from_state(s);
    home.run_steps(2);
    home.get_by_label_contains("Resume settings").click();
    home.run_steps(2);
    assert!(home.state().state.guided_step == GuidedStep::Load && !home.state().state.unsaved);
    s.unsaved = false;
    s.guided_step = GuidedStep::Normalize;
    s.notices = Default::default();
    let mut other = fixture::material(26, 56);
    s.isotope_entries[0].resonance_data = Some(other.clone().into());
    gui.run_steps(3);
    number(&mut gui, "Exposure ratio", 2.);
    assert!(gui.state().state.unsaved);
    other.awr += 1.;
    gui.state_mut().state.isotope_entries[0].resonance_data = Some(other.into());
    press(&mut gui, "Clear ratio");
    assert!(gui.state().state.unsaved);
    gui.state_mut().state.unsaved = false;
    step(&mut gui, GuidedStep::Configure);
    gui.state_mut().state.selected_pixel = None;
    press(&mut gui, "Calibrate from a reference sample");
    gui.run_steps(12);
    assert!(!gui.state().state.unsaved);
    press(&mut gui, "Use center pixel");
    let s = &mut gui.state_mut().state;
    assert!(s.unsaved && s.selected_pixel == Some((0, 0)));
    s.unsaved = false;
    check_settings(s);
    number(&mut gui, "Reference free-gas effective temperature", 321.);
    let s = &mut gui.state_mut().state;
    assert!(s.unsaved);
    let tx = hold_job(s, Save);
    s.progress.update(45, 100);
    s.progress.publish().unwrap();
    s.confirm = Some(Confirm::Close);
    gui.run_steps(3);
    gui.get_by_label("Wait for the file to finish writing.");
    assert!(gui.query_all(By::new().label("Saving 45 %")).count() >= 2);
    tx.send(()).unwrap();
    feedback::settle(&mut gui);
    let s = &mut gui.state_mut().state;
    assert!(!s.allow_close && !s.unsaved && s.confirm.is_none());
    jobs::start(s, Export, |w| {
        w.notices.error(Export, "Failed".into(), "".into(), None)
    });
    s.confirm = Some(Confirm::Close);
    jobs::wait(s);
    gui.run_steps(2);
    gui.get_by_label("Close project?");
    gui.key_press(egui::Key::Escape);
    gui.run_steps(2);
    let s = &mut gui.state_mut().state;
    assert!(!s.allow_close && s.confirm.is_none());
    s.unsaved = true;
    s.guided_step = GuidedStep::Normalize;
    s.close_after_save = true;
    let tx = hold_job(s, Save);
    s.periodic_table_open = true;
    s.periodic_table_selected_z = Some(26);
    s.periodic_table_selected_isotopes.push((26, 57));
    gui.run_steps(4);
    gui.get_by_label("Add selected").click_accesskit();
    gui.run_steps(2);
    let s = &mut gui.state_mut().state;
    assert!(s.isotope_entries.iter().any(|e| e.symbol == "Fe-57"));
    tx.send(()).unwrap();
    crate::jobs::wait(s);
    gui.run_steps(2);
    let s = &gui.state().state;
    assert!(s.unsaved && !s.allow_close && !s.close_after_save);
    gui.get_by_label("Close project?");
}

fn check_settings(s: &mut crate::state::AppState) {
    use crate::project::settings;
    use crate::state::{FitInput, ResolutionMode, RoiSelection};
    let before = settings(s);
    macro_rules! check {
        ($($field:expr => $value:expr),+ $(,)?) => { $({
            let value = $value;
            let old = std::mem::replace(&mut $field, value);
            assert!(before != settings(s), stringify!($field));
            $field = old;
        })+ };
    }
    check! {
        s.reference.densities[0] => Some(0.003), s.fit_input => FitInput::NormalizedTransmission,
        s.temperature_k => Some(432.), s.fit_temperature => !s.fit_temperature,
        s.fit_energy_scale => !s.fit_energy_scale, s.fit_energy_range => Some((1., 10.)),
        s.baseline_enabled => !s.baseline_enabled, s.counts_fit_anorm => !s.counts_fit_anorm,
        s.counts_max_iterations => 123, s.transmission_settings.max_iterations => 321,
        s.geometry.flight_path_m => Some(19.), s.geometry.time_zero_us => Some(1.5),
        s.resolution_enabled => !s.resolution_enabled, s.resolution_mode => ResolutionMode::moderator(),
        s.endf_library => nereids_io::endf::EndfLibrary::Jeff3_3,
        s.isotope_entries[0].enabled => false, s.isotope_entries[0].initial_density => 0.123,
        s.proton_charge_sample => Some(2.), s.proton_charge_ob => Some(3.),
        s.rebin_factor => 2, s.event_n_bins => 77, s.event_tof_min_us => 42., s.event_tof_max_us => 99.,
        s.event_height => 42, s.event_width => 99, s.normalization_reference_ev => Some(5.),
        s.axis.unit => nereids_io::spectrum::SpectrumUnit::EnergyEv, s.unweighted => !s.unweighted,
        s.rois => vec![RoiSelection { y_start: 0, y_end: 0, x_start: 0, x_end: 0 }],
    }
}

pub(crate) fn shift_scale(source: &crate::state::AppState) -> (crate::state::AppState, f64) {
    let mut s = crate::jobs::snapshot(source)();
    let fit = s.pixel_fit_result.as_mut().unwrap();
    let r = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
    for (name, value) in [("time origin", 2.), ("flight path", 10.1)] {
        let e = r.estimates.iter_mut().find(|e| e.name == name).unwrap();
        e.bound = nereids_analysis::Bound::Free;
        e.value = value;
    }
    let fitted = nereids_core::units::EnergyScale {
        t0_us: 2.,
        flight_path_m: 10.1,
    };
    let mut panel = crate::jobs::snapshot(&s)();
    let report = |state: &mut crate::state::AppState, time| {
        let fit = state.pixel_fit_result.as_mut().unwrap();
        let r = std::sync::Arc::make_mut(fit.report.as_mut().unwrap());
        r.estimates
            .iter_mut()
            .find(|e| e.name == "time origin")
            .unwrap()
            .value = time;
        let p = std::sync::Arc::make_mut(&mut r.provenance);
        let start = nereids_core::units::EnergyScale::nominal(10.05);
        p.calibration = Some(nereids_analysis::calibration::save(
            &nereids_physics::calibration::Calibration::new(
                start,
                nereids_analysis::calibration::gaussian(10.05, 0., 0.).unwrap(),
            ),
        ));
        p.settings.spectrum.energy_range_ev = Some((start.energy_ev(507.), start.energy_ev(433.)));
    };
    report(&mut panel, 2.);
    panel.geometry.flight_path_m = Some(13.);
    panel.guided_step = GuidedStep::Results;
    let mut view = Harness::builder().build_ui_state(crate::guided::results::results_step, panel);
    let markers = |ctx: &egui::Context| {
        ctx.data(|d| {
            d.get_temp::<([Option<f64>; 2], Option<nereids_analysis::Geometry>)>(egui::Id::new(
                "spectrum markers",
            ))
            .unwrap()
        })
    };
    let [lo, hi] = markers(&view.ctx).0.map(Option::unwrap);
    assert!(
        (lo - fitted.energy_ev(507.)).abs() < 1e-12 && (hi - fitted.energy_ev(433.)).abs() < 1e-12
    );
    let zoom = super::zoom::manual(&view.ctx, true);
    report(view.state_mut(), 3.);
    view.run_steps(2);
    assert_eq!(super::zoom::bounds(&view.ctx).range_x(), zoom.range_x());
    use std::sync::Arc;
    let fit = view.state_mut().pixel_fit_result.as_mut().unwrap();
    let r = Arc::make_mut(fit.report.as_mut().unwrap());
    Arc::make_mut(&mut r.provenance)
        .settings
        .spectrum
        .energy_range_ev = Some((48., 1e6));
    view.step();
    let time = nereids_core::units::EnergyScale::nominal(10.05).tof_us(48.);
    let shifted = nereids_core::units::EnergyScale {
        t0_us: 3.,
        ..fitted
    };
    assert_eq!(markers(&view.ctx).0, [Some(shifted.energy_ev(time)), None]);
    view.state_mut().analyze_spectrum_axis = crate::state::SpectrumAxis::TofMicroseconds;
    view.step();
    let time =
        nereids_analysis::detector_time(fitted.energy_ev(405.), markers(&view.ctx).1.unwrap())
            .unwrap();
    assert!((time - 406.).abs() < 1e-10);
    view.state_mut().results_tab = 2;
    view.step();
    view.get_by_label_contains("Calibrated · flight path");
    (s, fitted.energy_ev(405.))
}

pub(crate) fn replay_warning(mut s: crate::state::AppState) {
    s.selected_pixel = Some((0, 0));
    s.map_cursor = s.selected_pixel;
    s.fit_input = crate::state::FitInput::NormalizedTransmission;
    s.pixel_fit_result = None;
    let pixel = &mut s.map_pixel_cache.get_mut().as_mut().unwrap().2;
    let pulse = "Pulse outside the tabulated range.";
    std::sync::Arc::make_mut(&mut std::sync::Arc::make_mut(pixel).provenance)
        .warnings
        .push(pulse.into());
    std::sync::Arc::make_mut(s.spatial_result.as_mut().unwrap())
        .warnings
        .push(pulse.into());
    let mut gui = start();
    gui.state_mut().state = s;
    for step in [GuidedStep::Results, GuidedStep::Analyze] {
        gui.state_mut().state.guided_step = step;
        gui.run_steps(3);
        gui.get_by_label_contains("nuclear data for this curve cannot be checked");
    }
    gui.state_mut().state.show_analyze_fit_info = true;
    gui.run_steps(3);
    let details = gui.get_by_label("Fit Details");
    details.get_by_label_contains("nuclear data for this curve cannot be checked");
    assert_eq!(details.query_all_by_label_contains(pulse).count(), 1);
}
