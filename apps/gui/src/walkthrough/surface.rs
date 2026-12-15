use super::*;
use crate::state::{FitInput, InputMode};
use std::path::Path;
use tiff::encoder::{TiffEncoder, colortype::Gray32Float};

const KINDS: [InputMode; 4] = [
    InputMode::TiffPair,
    InputMode::TransmissionTiff,
    InputMode::Hdf5Histogram,
    InputMode::Hdf5Event,
];

#[test]
#[ignore = "slow: layout, fits and project round trips for all four input kinds"]
fn default_layout_for_all_inputs() {
    for kind in KINDS {
        let mut gui = start();
        gui.set_size(egui::vec2(1024., 700.));
        flow(&mut gui, kind);
        if matches!(kind, InputMode::TiffPair | InputMode::Hdf5Histogram) {
            extras(&mut gui);
        }
    }
}

pub(super) fn layout(gui: &Gui) {
    let state = &gui.state().state;
    assert!(!state.expert);
    let step = state.guided_step;
    let metrics = state
        .egui_ctx
        .as_ref()
        .unwrap()
        .data(|d| d.get_temp::<Layout>(egui::Id::new("layout")))
        .unwrap();
    let (title, action) = metrics.title.unwrap();
    assert!(
        (title.center().y - action.center().y).abs() <= 6. && title.right() < action.left(),
        "{step:?} title {title:?} action {action:?}"
    );
    for (label, field) in &metrics.fields {
        assert!(
            label.right() <= field.left() && (label.center().y - field.center().y).abs() < 10.,
            "{step:?} label {label:?} field {field:?}"
        );
    }
    if matches!(
        step,
        GuidedStep::Configure | GuidedStep::Load | GuidedStep::Normalize
    ) {
        assert!(!metrics.cards.is_empty());
        for card in &metrics.cards {
            assert!(
                (card.right() - action.right()).abs() < 2.
                    && (card.left() - title.left()).abs() < 2.,
                "{step:?} {card:?} vs {title:?} and {action:?}"
            );
        }
    }
    if step == GuidedStep::Analyze {
        for (l, r) in &metrics.fields {
            assert!(
                (l.center().y - r.center().y).abs() < 1.
                    && (r.height() - 25. * state.display.size.scale()).abs() < 1.,
                "{l:?} {r:?}"
            );
        }
        let ctx = state.egui_ctx.as_ref().unwrap();
        let status = ctx.data(|d| {
            d.get_temp::<egui::Rect>(egui::Id::new("status bounds"))
                .unwrap()
        });
        let rect = metrics.plot.unwrap();
        eprintln!("Spectrum {rect:?}");
        assert!(
            rect.height() >= 240. && rect.bottom() <= status.top(),
            "plot {rect:?}"
        );
        let image = gui
            .get(
                By::new()
                    .role(Role::Button)
                    .label_contains("at the selected time bin"),
            )
            .rect();
        assert!(
            image.top() > action.bottom()
                && image.bottom() <= status.top()
                && if ctx.content_rect().width() < 1100. {
                    image.bottom() <= rect.top()
                } else {
                    image.right() <= rect.left()
                }
                && image.height() >= 120.,
            "{image:?}"
        );
    }
    let ctx = state.egui_ctx.as_ref().unwrap();
    let screen = ctx.content_rect();
    let accent = crate::theme::ThemeColors::from_ctx(ctx).accent;
    let filled = gui
        .output()
        .shapes
        .iter()
        .filter(
            |s| matches!(&s.shape,egui::Shape::Rect(r) if r.fill==accent && r.rect.height()>10.),
        )
        .count();
    assert!(filled <= 1, "{step:?}: {filled} filled actions");
    let mut controls: Vec<(String, egui::Rect)> = Vec::new();
    for node in gui.query_all(By::new()) {
        let n = node.accesskit_node();
        if !matches!(
            n.role(),
            Role::Button
                | Role::CheckBox
                | Role::ComboBox
                | Role::RadioButton
                | Role::Slider
                | Role::SpinButton
                | Role::Link
                | Role::TextInput
                | Role::Switch
                | Role::DisclosureTriangle
        ) {
            continue;
        }
        let rect = node.rect();
        let name = access::name(&node);
        assert!(
            screen.contains_rect(rect) && rect.is_positive(),
            "{step:?}: {name} clipped {rect:?}"
        );
        for (other, b) in &controls {
            assert!(
                !rect.shrink(0.5).intersects(b.shrink(0.5)),
                "{step:?}: {name} {rect:?} overlaps {other} {b:?}"
            );
        }
        if matches!(n.role(), Role::SpinButton | Role::ComboBox) {
            assert!(
                metrics
                    .fields
                    .iter()
                    .any(|(_, f)| f.contains(rect.center())),
                "{step:?} unlabelled field {name} {rect:?}"
            );
        }
        controls.push((name, rect));
    }
    if step == GuidedStep::Analyze {
        let mut rows = vec![];
        for (_, r) in &controls {
            if metrics.cards.iter().any(|card| card.contains(r.center()))
                && rows.iter().all(|y: &f32| (r.center().y - *y).abs() > 10.)
            {
                rows.push(r.center().y);
            }
        }
        let wrapped = screen.width() < 1100.
            && state.display.size.scale() > 1.
            && gui
                .query(
                    By::new()
                        .role(Role::Button)
                        .label("Free-gas effective temperature"),
                )
                .is_some();
        let limit = if wrapped { 3 } else { 2 };
        assert!(
            (1..=limit).contains(&rows.len()),
            "Analyze rows {rows:?} {controls:?}"
        );
    }
    let nav = ctx
        .data(|d| d.get_temp::<std::ops::Range<f32>>(egui::Id::new("navigation")))
        .unwrap();
    let count = controls
        .iter()
        .filter(|(_, r)| r.top() >= 48. || !nav.contains(&r.center().x))
        .count();
    assert_eq!(controls.len() - count, 6);
    assert!((1..=14).contains(&count), "{step:?}: {count} {controls:?}");
    eprintln!(
        "{:?} {step:?} controls={count} filled={filled}",
        state.input_mode
    );
}

fn flow(gui: &mut Gui, kind: InputMode) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = copy_fixture(root, "missing-flight-path.h5");
    let is_transmission = kind == InputMode::TransmissionTiff;
    let stack = |name: &str, value: f32| {
        let file = root.join(name);
        let mut writer = TiffEncoder::new(std::fs::File::create(&file).unwrap()).unwrap();
        let mut pixels = [value; 64];
        if name == "sample.tif" {
            for (i, pixel) in pixels.iter_mut().enumerate() {
                let (x, y) = (i % 8, i / 8);
                if x < 2 || y < 2 || x > 5 || y > 5 {
                    *pixel = 80.;
                }
                if x == 2 || y == 2 {
                    *pixel = 30.;
                }
            }
            pixels[63] = 0.;
        }
        for bin in 0..16 {
            let frame = if bin == 7 && name == "transmission.tif" {
                [0.45; 64]
            } else {
                pixels
            };
            writer.write_image::<Gray32Float>(8, 8, &frame).unwrap();
        }
        file
    };
    let sample = match kind {
        InputMode::TiffPair => stack("sample.tif", 50.),
        InputMode::TransmissionTiff => stack("transmission.tif", 0.95),
        _ => {
            let sample = root.join("sample.h5");
            std::fs::copy(&path, &sample).unwrap();
            let file = hdf5::File::open_rw(&sample).unwrap();
            let mut counts = [52.; 16];
            counts[7] = 20.;
            file.dataset("entry/histogram/counts")
                .unwrap()
                .write_raw(&counts)
                .unwrap();
            let events = file.dataset("entry/neutrons/event_time_offset").unwrap();
            let times: Vec<_> = counts
                .iter()
                .enumerate()
                .flat_map(|(bin, n)| std::iter::repeat_n(405. + bin as f64 * 10., *n as usize))
                .collect();
            events.write_raw(&times).unwrap();
            sample
        }
    };
    let axis = root.join("edges.txt");
    std::fs::write(
        &axis,
        (0..=16)
            .map(|i| format!("{}\n", 400 + i * 10))
            .collect::<String>(),
    )
    .unwrap();
    gui.run_steps(3);
    access::walk(gui);
    pick(gui, "Open data", &sample);
    if kind == InputMode::Hdf5Event {
        replace_kind(gui, "Event file");
        configuration::event_window(gui);
        if access::matrix() {
            number(gui, "Start", 400.123456789);
            number(gui, "End", 560.987654321);
            access::focus(gui);
        }
        number(gui, "Bins", 16.);
        number(gui, "Start", 400.);
        number(gui, "End", 560.);
    }
    if matches!(kind, InputMode::TransmissionTiff | InputMode::TiffPair) {
        configuration::tiff_kind(gui, !is_transmission);
        configuration::axis(gui, &axis);
    }
    if is_transmission {
        let error = stack("uncertainty.tif", 0.01);
        pick(gui, "Supply uncertainties", &error);
        activate(gui, Role::CheckBox, "Expert");
        press(gui, "Reload files");
        press(gui, "Replace");
        assert!(gui.state().state.uncertainties.is_none());
        assert!(!crate::guided::load::has_required_data(&gui.state().state));
        activate(gui, Role::CheckBox, "Expert");
        pick(gui, "Supply uncertainties", &error);
    } else {
        let open = if kind == InputMode::TiffPair {
            stack("beam.tif", 100.)
        } else {
            path
        };
        pick(gui, "Choose open beam", &open);
        if kind == InputMode::Hdf5Event {
            press(gui, "Bin events");
            let sample = gui.state().state.sample_data.clone().unwrap();
            number(gui, "Bins", 24.);
            assert!(std::sync::Arc::ptr_eq(
                &sample,
                gui.state().state.sample_data.as_ref().unwrap()
            ));
            assert!(gui.state().state.open_beam_data.is_some());
            number(gui, "Start", 410.);
            press(gui, "Clear open beam");
            press(gui, "Replace");
            pick(gui, "Choose open beam", &open);
            assert!(gui.state().state.open_beam_data.is_some());
            let snap = crate::project::snapshot_from_state(&gui.state().state);
            assert_eq!((snap.event_n_bins, snap.event_tof_min_us), (16, 400.));
        }
    }
    assert_eq!(gui.state().state.input_mode, kind);
    access::walk(gui);
    press(gui, "Continue to Set up");
    access::walk(gui);
    add_iron(gui);
    number(
        gui,
        "Flight path",
        if kind == InputMode::TiffPair {
            12.5
        } else {
            45.5
        },
    );
    number(gui, "Time origin", 0.);
    access::walk(gui);
    {
        shortcut(gui, egui::Modifiers::COMMAND, egui::Key::S);
        assert!(gui.state().state.show_save_modal);
        press(gui, "Cancel");
        if access::matrix() && !is_transmission {
            let s = &mut gui.state_mut().state;
            (s.proton_charge_sample, s.proton_charge_ob) = (Some(2e12), Some(3e12));
        }
        let saved = root.join("setup.nrd.h5");
        save(gui, &saved);
        pick(gui, "Open project", &saved);
        assert_eq!(gui.state().state.guided_step, GuidedStep::Configure);
        assert!(!gui.state().state.has_results());
    }
    let pulse = root.join("pulse.txt");
    if is_transmission {
        std::fs::write(&pulse, "delay\n----\n1 0\n-1 0\n1 1\n3 0").unwrap();
        combo(gui, "Family", "From file");
        pick(gui, "Load resolution file…", &pulse);
    } else {
        combo(gui, "Family", "None");
    }
    let set_temperature = kind == InputMode::Hdf5Histogram;
    if set_temperature {
        configuration::reference_inputs(gui);
    }
    press(gui, "Continue to Normalize");
    if access::matrix() && !is_transmission {
        access::charges(gui);
    } else if !is_transmission {
        number(gui, "Exposure ratio", 1.);
    }
    access::walk(gui);
    press(
        gui,
        if is_transmission {
            "Prepare transmission"
        } else {
            "Normalize"
        },
    );
    access::walk(gui);
    press(gui, "Continue to Analyze");
    let expected = if is_transmission {
        FitInput::NormalizedTransmission
    } else {
        FitInput::RawCounts
    };
    assert_eq!(gui.state().state.fit_input, expected);
    check_defaults(gui);
    if set_temperature {
        experiment::set_temperature(gui, 305.);
    } else {
        experiment::set_temperature(gui, 293.6);
    }
    access::walk(gui);
    let preview = |gui: &Gui| {
        gui.output()
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::Shape::Mesh(mesh) if mesh.texture_id != egui::TextureId::default() => {
                    Some(mesh.texture_id)
                }
                _ => None,
            })
            .expect("Analyze preview texture")
    };
    let texture = preview(gui);
    gui.run_steps(2);
    assert_eq!(preview(gui), texture);
    press(gui, "Fit pixel");
    assert_eq!(
        gui.state().state.guided_step,
        GuidedStep::Results,
        "{}",
        gui.state().state.notices.latest.detail
    );
    access::walk(gui);
    if set_temperature && access::matrix() {
        access::analysis_dialogs(gui);
    }
    if set_temperature {
        let fit = gui.state().state.pixel_fit_result.as_ref().unwrap();
        assert_eq!(
            fit.report
                .as_ref()
                .unwrap()
                .provenance
                .settings
                .spectrum
                .temperature
                .unwrap()
                .start(),
            305.
        );
    }
    if is_transmission {
        std::fs::write(root.join("fit.json"), b"existing report").unwrap();
        std::fs::write(root.join("fit-2.json"), b"another report").unwrap();
    }
    round_trip(gui, root);
    check_unchanged_fit(&gui.state().state);
    if kind == InputMode::Hdf5Event {
        let saved = root.join("edited.nrd.h5");
        shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
        number(gui, "Free-gas effective temperature", 311.);
        save(gui, &saved);
        pick(gui, "Open project", &saved);
        gui.get_by_label("Free-gas effective temperature changed since this fit.");
        assert_eq!(gui.state().state.temperature_k, Some(311.));
        let roi = crate::state::RoiSelection {
            y_start: 0,
            y_end: 1,
            x_start: 0,
            x_end: 1,
        };
        let state = &mut gui.state_mut().state;
        state.rois = vec![roi];
        crate::guided::analyze::run(state, crate::guided::analyze::Selection::Map);
        assert!(state.is_fitting, "{}", state.notices.latest.detail);
        state.rois.clear();
        state.settings_changed();
        feedback::settle(gui);
        gui.run_steps(3);
        let state = &gui.state().state;
        assert_eq!(state.spatial_result.as_ref().unwrap().rois, [roi]);
        assert_eq!(state.map_changed, Ok(true));
        let state = &mut gui.state_mut().state;
        state.endf_library = nereids_io::endf::EndfLibrary::Jeff3_3;
        let saved = root.join("library.nrd.h5");
        save(gui, &saved);
        pick(gui, "Open project", &saved);
        let state = &gui.state().state;
        assert_eq!(state.map_changed, Ok(true));
        assert!(state.rois.is_empty());
        assert_eq!(state.spatial_result.as_ref().unwrap().rois, [roi]);
        press(gui, "Forward model");
        press(gui, "Copy from Set up");
        press(gui, "Apply to Set up");
        press(gui, "Replace");
        press(gui, "Back to Set up");
        assert_eq!(gui.state().state.guided_step, GuidedStep::Configure);
        assert!(gui.state().state.has_results());
        let closing = root.join("exit.nrd.h5");
        crate::project::on_save_project_picked(
            &mut gui.state_mut().state,
            closing.clone(),
            crate::state::SaveDataMode::Embedded,
        );
        let start = Instant::now();
        eframe::App::on_exit(gui.state_mut(), None);
        eprintln!("Headless exit with active save: {:?}", start.elapsed());
        assert!(gui.state().state.save_join_handle.is_none());
        assert!(nereids_analysis::load_project(&closing).is_ok());
    }
    if kind == InputMode::TransmissionTiff {
        let linked = root.join("linked.nrd.h5");
        crate::project::on_save_project_picked(
            &mut gui.state_mut().state,
            linked.clone(),
            crate::state::SaveDataMode::Linked,
        );
        feedback::settle(gui);
        std::fs::rename(&sample, root.join("moved.tif")).unwrap();
        pick(gui, "Open project", &linked);
        assert_eq!(gui.state().state.pixel_changed, Ok(false));
        std::fs::remove_file(&pulse).unwrap();
        pick(gui, "Open project", &linked);
        gui.get_by_label_contains("Could not check this result against the current settings");
        let state = &gui.state().state;
        assert!(state.has_results() && state.sample_data.is_none());
        let result = state
            .pixel_fit_result
            .as_ref()
            .unwrap()
            .report
            .clone()
            .unwrap();
        gui.set_size(egui::vec2(1440., 900.));
        gui.run_steps(3);
        step(gui, GuidedStep::Configure);
        combo(gui, "Family", "Gaussian");
        step(gui, GuidedStep::Results);
        assert!(crate::guided::blocked(&gui.state().state, GuidedStep::Analyze).is_some());
        shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
        assert_eq!(gui.state().state.guided_step, GuidedStep::Configure);
        shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
        assert_eq!(gui.state().state.guided_step, GuidedStep::Load);
        gui.get_by_label("Reload files");
        dispatch(gui, Role::Button, "Reload files");
        dispatch(gui, Role::Button, "Replace");
        let state = &gui.state().state;
        assert_eq!(
            state.notices.latest.summary,
            "The file could not be found. Check the location or choose another file."
        );
        let norm = state.normalized.clone().unwrap();
        let mut writer = TiffEncoder::new(std::fs::File::create(&sample).unwrap()).unwrap();
        for _ in 0..16 {
            writer.write_image::<Gray32Float>(2, 2, &[0.5; 4]).unwrap();
        }
        drop(writer);
        dispatch(gui, Role::Button, "Reload files");
        dispatch(gui, Role::Button, "Replace");
        dispatch(gui, Role::Button, "Axis values");
        assert!(
            gui.state()
                .state
                .notices
                .latest
                .detail
                .contains("dimensions changed")
        );
        std::fs::write(&sample, b"invalid TIFF").unwrap();
        dispatch(gui, Role::Button, "Reload files");
        dispatch(gui, Role::Button, "Replace");
        dispatch(gui, Role::Button, "Axis values");
        let state = &gui.state().state;
        assert!(state.notices.latest.operation == Some(crate::notice::Operation::Tiff));
        assert!(std::sync::Arc::ptr_eq(
            &norm,
            state.normalized.as_ref().unwrap()
        ));
        assert!(std::sync::Arc::ptr_eq(
            &result,
            state
                .pixel_fit_result
                .as_ref()
                .unwrap()
                .report
                .as_ref()
                .unwrap()
        ));
    }
}

pub(super) fn round_trip(gui: &mut Gui, root: &Path) {
    let before = gui
        .state()
        .state
        .pixel_fit_result
        .as_ref()
        .unwrap()
        .densities
        .clone();
    press(gui, "Export");
    pick(gui, "Choose export folder", root);
    let original = root.join("fit.json");
    let earlier = std::fs::read(&original).ok();
    let count = || std::fs::read_dir(root).unwrap().count();
    let before_export = count();
    press(gui, "Export results");
    let file = if let Some(earlier) = earlier {
        gui.get_by_label("Nothing was exported because fit.json already exists.");
        access::walk(gui);
        assert_eq!(std::fs::read(&original).unwrap(), earlier);
        assert_eq!(count(), before_export);
        let alternate = if root.join("fit-2.json").exists() {
            "fit-3.json"
        } else {
            "fit-2.json"
        };
        press(gui, &format!("Export as {alternate}"));
        if alternate == "fit-3.json" {
            assert_eq!(
                std::fs::read(root.join("fit-2.json")).unwrap(),
                b"another report"
            );
        }
        assert_eq!(std::fs::read(&original).unwrap(), earlier);
        root.join(alternate)
    } else {
        original
    };
    assert_eq!(count(), before_export + 1);
    let exported: serde_json::Value =
        serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let fit = gui
        .state()
        .state
        .pixel_fit_result
        .as_ref()
        .unwrap()
        .report
        .as_ref()
        .unwrap();
    assert_eq!(
        exported["provenance"]["settings"]["path"],
        match fit.provenance.settings.path {
            nereids_analysis::FitPath::Counts => "Counts",
            nereids_analysis::FitPath::Transmission => "Transmission",
        }
    );
    assert_eq!(
        exported["provenance"]["endf_library"],
        crate::widgets::design::library_name(gui.state().state.endf_library)
    );
    let estimates = exported["estimates"].as_array().unwrap();
    assert!(!fit.provenance.settings.spectrum.groups.is_empty());
    for group in &fit.provenance.settings.spectrum.groups {
        let density = fit
            .estimate(nereids_analysis::EstimateRole::Density(group))
            .unwrap();
        let row = estimates
            .iter()
            .find(|e| e["name"] == density.name)
            .unwrap();
        assert_eq!(row["value"].as_f64(), Some(density.value));
        assert_eq!(row["bound"], serde_json::to_value(density.bound).unwrap());
        if density.bound == nereids_analysis::Bound::Lower {
            assert_eq!(density.value, 0.);
            assert_eq!(density.standard_error, None);
            assert!(row["standard_error"].is_null());
        } else {
            assert_eq!(
                row["standard_error"].as_f64().unwrap(),
                density.standard_error.unwrap()
            );
        }
    }
    let saved = root.join("fit.nrd.h5");
    save(gui, &saved);
    for _ in 0..5 {
        shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
    }
    press(gui, "fit.nrd.h5");
    let state = &gui.state().state;
    assert_eq!(state.guided_step, GuidedStep::Results);
    assert_eq!(state.pixel_fit_result.as_ref().unwrap().densities, before);
}

pub(super) fn check_defaults(gui: &Gui) {
    use nereids_analysis::defaults;
    let state = &gui.state().state;
    assert!(state.temperature_k.is_none());
    assert!(!state.fit_temperature);
    let panel = match state.fit_input {
        FitInput::RawCounts => crate::panel_settings::counts(state),
        FitInput::NormalizedTransmission => crate::panel_settings::transmission(state),
    };
    assert_eq!(
        panel.spectrum.normalization,
        defaults::normalization(true, false)
    );
    assert!(!panel.spectrum.groups.is_empty());
    for group in &panel.spectrum.groups {
        assert_eq!(group.density, defaults::density(defaults::INITIAL_DENSITY));
    }
}

#[test]
#[ignore = "slow: physical counts and transmission fits with optional gallery rendering"]
fn input_round_trips() {
    gallery::capture();
}

fn extras(gui: &mut Gui) {
    for name in ["Residuals", "Provenance", "Export"] {
        press(gui, name);
        access::walk(gui);
    }
    press(gui, "Fit");
    tools::tool_round_trip(gui, |_, _| {});
    access::opener(gui, "Save");
    press(gui, "Save");
    access::dialog(gui);
    access::dismiss(gui, "Cancel", "Save");
    let prev = |gui: &mut Gui| shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
    prev(gui);
    activate(gui, Role::CheckBox, "Expert");
    if access::matrix() {
        access::exposure(gui);
    }
    activate(gui, Role::CheckBox, "Expert");
    combo(gui, "Fit target", "Map");
    press(gui, "Fit map");
    feedback::settle(gui);
    gui.run_steps(3);
    assert_eq!(gui.state().state.guided_step, GuidedStep::Results);
    access::walk(gui);
    combo(gui, "Map", "Fit statistic");
    if access::matrix() {
        access::walk(gui);
    }
    combo(gui, "Map", "Fit status");
    access::walk(gui);
    if gui.state().state.input_mode == InputMode::TiffPair {
        gui.get_by_label("0.000 ± 0.013");
    }
    access::pixels(gui);
    for name in ["Residuals", "Provenance", "Export", "Summary"] {
        press(gui, name);
        access::walk(gui);
    }
    prev(gui);
    number(gui, "Free-gas effective temperature", 315.);
    let label = "Free-gas effective temperature changed since this fit.";
    gui.get_by_label(label);
    assert!(gui.state().state.spatial_result.is_some());
    shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowRight);
    gui.get_by_label(label);
    prev(gui);
    combo(gui, "Fit target", "Pixel");
    press(gui, "Fit pixel");
    assert!(gui.query_by_label(label).is_none());
    combo(gui, "View", "Map");
    gui.get_by_label(label);
    assert!(gui.state().state.inspecting_map());
    combo(gui, "View", "Single fit");
    assert!(!gui.state().state.inspecting_map());
    assert!(gui.state().state.pixel_fit_result.is_some());
    if gui.state().state.input_mode == InputMode::TiffPair {
        failures::check_reopened_marks(gui);
    }
    if gui.state().state.input_mode == InputMode::Hdf5Histogram {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("fit.json"), b"original").unwrap();
        press(gui, "Export");
        pick(gui, "Choose export folder", root);
        press(gui, "Export results");
        gui.get_by_label("Export as fit-2.json");
        failures::missing_report(gui);
        press(gui, "Export");
        gui.get_by_label("Export results");
        let density = "Fe-56_density.tiff";
        std::fs::write(root.join(density), b"original").unwrap();
        std::fs::create_dir(root.join("maps-2")).unwrap();
        press(gui, "Export results");
        gui.get_by_label(&format!(
            "Nothing was exported because {density} already exists."
        ));
        assert_eq!(std::fs::read_dir(root).unwrap().count(), 3);
        press(gui, "Export to maps-3/");
        assert!(root.join("maps-3").join(density).is_file());
        assert_eq!(std::fs::read(root.join(density)).unwrap(), b"original");
        combo(gui, "View", "Single fit");
    }
    prev(gui);
    prev(gui);
    activate(gui, Role::CheckBox, "Expert");
    prev(gui);
    gui.get_by_label("Calibrate from a reference sample")
        .click_accesskit();
    gui.run_steps(16);
    prev(gui);
    activate(gui, Role::CheckBox, "Expert");
    prev(gui);
    press(gui, "Periodic table");
    press(gui, "Close");
    tools::tool_round_trip(gui, |_, _| {});
}

#[derive(Clone, Default)]
pub(super) struct Layout {
    title: Option<(egui::Rect, egui::Rect)>,
    pub(super) fields: Vec<(egui::Rect, egui::Rect)>,
    cards: Vec<egui::Rect>,
    plot: Option<egui::Rect>,
}

fn record(ctx: &egui::Context, apply: impl FnOnce(&mut Layout)) {
    ctx.data_mut(|d| apply(d.get_temp_mut_or_default(egui::Id::new("layout"))));
}

pub(crate) fn record_title(ctx: &egui::Context, label: egui::Rect, control: egui::Rect) {
    record(ctx, |m| {
        *m = Layout {
            title: Some((label, control)),
            ..Default::default()
        }
    });
}
pub(crate) fn record_field(ctx: &egui::Context, label: egui::Rect, control: egui::Rect) {
    record(ctx, |m| m.fields.push((label, control)));
}
pub(crate) fn record_card(ctx: &egui::Context, card: egui::Rect) {
    record(ctx, |m| m.cards.push(card));
}
pub(crate) fn record_plot(ctx: &egui::Context, rect: egui::Rect) {
    record(ctx, |m| m.plot = Some(rect));
}
