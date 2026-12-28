use super::*;
use crate::state::FitInput;
use std::path::Path;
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
}
pub(super) fn round_trip(gui: &mut Gui, root: &Path) {
    let before = pixel_fit(gui).densities.clone();
    press(gui, "Export");
    pick(gui, "Choose export folder", root);
    let names = ["fit.json", "fit-2.json", "fit-3.json"];
    let attempts = match gui.state().state.fit_input {
        FitInput::RawCounts => 0..1,
        FitInput::NormalizedTransmission => 1..3,
    };
    let count = || std::fs::read_dir(root).unwrap().count();
    let read = |name: &str| std::fs::read(root.join(name)).unwrap();
    for i in attempts {
        let name = names[i];
        let prior = || names[..i].iter().map(|n| read(n)).collect::<Vec<_>>();
        let previous = prior();
        let before_export = count();
        assert!(!root.join(name).exists());
        press(gui, "Export results");
        if i > 0 {
            gui.get_by_label("Nothing was exported because fit.json already exists.");
            access::walk(gui);
            assert_eq!(count(), before_export);
            assert_eq!(prior(), previous);
            press(gui, &format!("Export as {name}"));
        }
        assert_eq!(count(), before_export + 1);
        assert_eq!(prior(), previous);
        check_export(gui, &read(name));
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

fn check_export(gui: &Gui, bytes: &[u8]) {
    let exported: serde_json::Value = serde_json::from_slice(bytes).unwrap();
    let fit = pixel_fit(gui).report.as_ref().unwrap();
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
    let grid = nereids_analysis::fitted_energies(fit).unwrap();
    assert_eq!(exported["energies_ev"], serde_json::json!(grid));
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
}

pub(super) fn panel(gui: &Gui) -> nereids_analysis::FitSettings {
    let state = &gui.state().state;
    match state.fit_input {
        FitInput::RawCounts => crate::panel_settings::counts(state),
        FitInput::NormalizedTransmission => crate::panel_settings::transmission(state),
    }
}

pub(super) fn check_defaults(gui: &Gui) {
    use nereids_analysis::defaults;
    let state = &gui.state().state;
    assert!(state.temperature_k.is_none());
    assert!(!state.fit_temperature);
    let panel = panel(gui);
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

pub(crate) fn window(mut s: crate::state::AppState) {
    use crate::guided::analyze::{Selection, run};
    use crate::state::{
        GuidedStep::{Analyze, Results},
        SpectrumAxis::{EnergyEv, TofMicroseconds},
    };
    let e = s.energies.as_ref().unwrap();
    let window = (e[11].min(e[4]), e[11].max(e[4]));
    s.fit_energy_range = Some(window);
    std::sync::Arc::make_mut(s.sample_data.as_mut().unwrap())[[0, 0, 0]] = 1e10;
    run(&mut s, Selection::Pixel);
    crate::jobs::wait(&mut s);
    assert!(s.pixel_fit_result.is_some(), "{}", s.notices.latest.detail);
    for step in [Analyze, Results] {
        for axis in [EnergyEv, TofMicroseconds] {
            s.guided_step = step;
            s.analyze_spectrum_axis = axis;
            let mut view = Harness::builder().build_ui(|ui| {
                if step == Results {
                    crate::guided::results::results_step(ui, &mut s)
                } else {
                    crate::guided::analyze::analyze_step(ui, &mut s)
                }
            });
            let bounds = || {
                view.ctx
                    .data(|d| d.get_temp::<egui_plot::PlotBounds>(egui::Id::new("spectrum bounds")))
                    .unwrap()
            };
            let b = bounds();
            let width = if axis == EnergyEv {
                window.1 - window.0
            } else {
                70.
            };
            assert!(
                b.width() < width * 1.3 && b.height() < 1e9,
                "{step:?} {b:?}"
            );
            view.get_by_label("Full range").click_accesskit();
            view.run_steps(2);
            let full = view
                .ctx
                .data(|d| d.get_temp::<egui_plot::PlotBounds>(egui::Id::new("spectrum bounds")))
                .unwrap();
            assert!(
                full.width() > b.width() && full.height() > 1e9,
                "{step:?} {full:?}"
            );
        }
    }
    s.guided_step = Analyze;
    s.analyze_spectrum_axis = TofMicroseconds;
    s.fit_energy_range = None;
    let mut view = Harness::builder()
        .with_step_dt(0.02)
        .build_ui_state(crate::guided::analyze::analyze_step, s);
    view.get_by_label("Measured spectrum").click();
    view.get_by_label("Measured spectrum").click();
    view.step();
    view.get_by_label("Limit fit window").click_accesskit();
    view.step();
    assert!(view.state().fit_energy_range.is_some());
    view.state_mut().fit_energy_range = Some(window);
    view.run_steps(2);
    let bounds = view
        .ctx
        .data(|d| d.get_temp::<egui_plot::PlotBounds>(egui::Id::new("spectrum bounds")))
        .unwrap();
    assert!(bounds.width() < 100. && bounds.height() < 1e9, "{bounds:?}");
    view.get_by_label("Full range").click_accesskit();
    view.step();
    for _ in 0..2 {
        view.get_by_label("Limit fit window").click_accesskit();
        view.run_steps(2);
    }
    view.get_by_label("Fit window");
}

pub(super) fn loading(gui: &mut Gui) {
    use crate::notice::Operation::Inspect;
    let s = &mut gui.state_mut().state;
    s.rois.push(crate::state::RoiSelection {
        y_start: 0,
        y_end: 1,
        x_start: 0,
        x_end: 1,
    });
    s.map_cursor = Some((0, 1));
    s.paused.insert(Inspect);
    for tab in [1, 0, 0] {
        s.results_tab = tab;
        let retry = s.paused.contains(&Inspect);
        let view = Harness::builder().build_ui(|ui| {
            crate::guided::results::results_step(ui, s);
            if tab == 0 {
                assert!(!curve(ui) && samples(ui).0[0].is_finite());
            }
        });
        view.get_by_label_contains("Pixel (0, 1)");
        view.get_by_label(if retry {
            "Select the pixel again to retry inspection."
        } else {
            "Loading spectrum…"
        });
        if tab == 0 {
            view.get_by_label("Current data only.");
        } else {
            assert!(view.query_by_label("Current data only.").is_none());
        }
        assert!(
            view.query_by_label("No fit report for this pixel.")
                .is_none()
        );
        drop(view);
        if tab == 0 {
            s.paused.remove(&Inspect);
        }
    }
    feedback::settle(gui);
    gui.run_steps(3);
    gui.get_by_label_contains("· Regions changed since this fit.");
    let s = &mut gui.state_mut().state;
    let view = Harness::builder().build_ui(|ui| {
        crate::guided::results::results_step(ui, s);
        assert!(curve(ui));
    });
    drop(view);
    s.rois.pop();
    s.map_cursor = Some((0, 0));
    gui.run_steps(2);
    feedback::settle(gui);
}

pub(super) fn off_page_refit(gui: &mut Gui) {
    use crate::guided::analyze::{Selection, run};
    let s = &mut gui.state_mut().state;
    s.notices = Default::default();
    s.rois.push(crate::state::RoiSelection {
        y_start: 0,
        y_end: 1,
        x_start: 0,
        x_end: 2,
    });
    gui.run_steps(2);
    let warning = "Analyze · Regions changed since this fit.";
    gui.get_by_label_contains(warning);
    step(gui, GuidedStep::Configure);
    let s = &gui.state().state;
    assert!(s.calibration.is_none() && s.pixel_fit_result.is_none());
    let path = s.geometry.flight_path_m.unwrap();
    number(gui, "Flight path", path + 1.);
    assert_eq!(crate::edits::stale(&gui.state().state), Some("Flight path"));
    gui.get_by_label_contains("Analyze · Flight path changed since this fit.");
    number(gui, "Flight path", path);
    gui.get_by_label_contains(warning);
    step(gui, GuidedStep::Analyze);
    let s = &mut gui.state_mut().state;
    run(s, Selection::Map);
    assert!(s.is_fitting);
    s.guided_step = GuidedStep::Configure;
    feedback::settle(gui);
    gui.run_steps(2);
    assert_eq!(gui.state().state.guided_step, GuidedStep::Configure);
    assert_eq!(crate::edits::stale(&gui.state().state), None);
    assert!(gui.query_by_label_contains(warning).is_none());
}

pub(super) fn refit_warning(gui: &mut Gui) {
    use crate::{edits, guided::analyze::Selection};
    let s = &mut gui.state_mut().state;
    s.rois.push(crate::state::RoiSelection {
        y_start: 0,
        y_end: 1,
        x_start: 0,
        x_end: 1,
    });
    s.guided_step = GuidedStep::Analyze;
    edits::banner(s);
    s.guided_step = GuidedStep::Results;
    gui.run_steps(3);
    press(gui, "Refit map");
    gui.run_steps(3);
    assert!(gui.query_by_label_contains("Analyze · Free-gas").is_none());
    let s = &mut gui.state_mut().state;
    assert!(s.target == Selection::Map);
    s.guided_step = GuidedStep::Analyze;
    s.target = Selection::Pixel;
    edits::banner(s);
    s.guided_step = GuidedStep::Results;
    gui.run_steps(3);
    gui.get_by_label_contains("Analyze · Free-gas");
    gui.state_mut().state.target = Selection::Map;
}
pub(crate) fn regional(mut s: crate::state::AppState, dir: &Path) {
    use crate::state::{GuidedStep::*, SaveDataMode};
    use egui_kittest::kittest::Queryable;
    use std::sync::Arc;
    let pair = |a: &ndarray::Array3<f64>, v: f64| {
        let b = ndarray::Array3::from_elem(a.dim(), v);
        Arc::new(ndarray::concatenate(ndarray::Axis(2), &[a.view(), b.view()]).unwrap())
    };
    s.spatial_result = None;
    s.counts_spatial = None;
    s.map_cursor = None;
    s.rois[0].x_end = 2;
    let region = s.rois[0];
    s.sample_data = Some(pair(s.sample_data.as_ref().unwrap(), 40.));
    let sample = Arc::make_mut(s.sample_data.as_mut().unwrap());
    sample.slice_mut(ndarray::s![.., 0, 0]).fill(10.);
    sample[[6, 0, 1]] = 0.;
    s.open_beam_data = Some(pair(s.open_beam_data.as_ref().unwrap(), 60.));
    Arc::make_mut(s.open_beam_data.as_mut().unwrap())
        .slice_mut(ndarray::s![.., 0, 0])
        .fill(40.);
    Arc::make_mut(s.sample_data.as_mut().unwrap())[[6, 0, 0]] = 0.;
    s.detect_pixels = false;
    crate::guided::normalize::normalize_data(&mut s);
    let e = s.energies.as_ref().unwrap();
    s.fit_energy_range = Some((e[4].min(e[11]), e[4].max(e[11])));
    crate::guided::analyze::run(&mut s, crate::guided::analyze::Selection::Region);
    crate::jobs::wait(&mut s);
    super::configuration::region_revisit(&mut s);
    crate::guided::normalize::normalize_data(&mut s);
    use FitInput::{NormalizedTransmission, RawCounts};
    for (step, input, value, beam) in [
        (Results, RawCounts, 50., Some(100.)),
        (Analyze, RawCounts, 50., Some(200.)),
        (Analyze, NormalizedTransmission, 0.25, None),
        (Analyze, RawCounts, 50., Some(200.)),
    ] {
        s.fit_input = input;
        s.guided_step = step;
        let _page = egui_kittest::Harness::builder().build_ui(|ui| {
            crate::guided::guided_content(ui, &mut s);
            let (a, b) = samples(ui);
            assert_eq!(a[7], value);
            assert_eq!(b.get(7).copied(), beam);
            assert!(s.preview_spectrum.borrow().is_some());
        });
    }
    s.set_counts_charge_ratio_override(Some(1.));
    crate::guided::normalize::normalize_data(&mut s);
    s.rois.clear();
    s.selected_roi = None;
    s.selected_pixel = Some((0, 1));
    for reopen in [false, true] {
        if reopen {
            let edited = dir.join("edited.nrd.h5");
            crate::project::on_save_project_picked(&mut s, edited.clone(), SaveDataMode::Embedded);
            crate::jobs::wait(&mut s);
            s = Default::default();
            crate::project::load_project_from_path(&mut s, &edited);
            crate::jobs::wait(&mut s);
            assert!(s.rois.is_empty());
            s.selected_pixel = Some((0, 1));
        }
        s.guided_step = Results;
        s.show_analyze_fit_info = true;
        for tab in [0, 1, 2, 3, 4] {
            s.results_tab = tab;
            let page = egui_kittest::Harness::builder().build_ui(|ui| {
                crate::guided::guided_content(ui, &mut s);
                if tab == 0 {
                    let (a, b) = samples(ui);
                    assert_eq!((a[0], b[0], a[6], b[6]), (50., 100., 0., 100.));
                    assert!(curve(ui));
                    assert!(!s.show_analyze_fit_info);
                }
            });
            page.get_by_label("Fitted · Region y:0-0 x:0-1");
        }
        assert_eq!(s.results_tab, 0);
        s.guided_step = Analyze;
        let next = std::cell::Cell::new(false);
        let page = std::cell::Cell::new(Analyze);
        let reload = std::cell::Cell::new(false);
        let mut view = egui_kittest::Harness::builder().build_ui(|ui| {
            s.guided_step = page.get();
            if reload.replace(false) {
                crate::guided::normalize::normalize_data(&mut s);
            }
            if page.get() == Results {
                crate::guided::results::results_step(ui, &mut s);
                return;
            }
            if next.get() {
                s.selected_pixel = Some((0, 0));
            }
            crate::guided::analyze::analyze_step(ui, &mut s);
            assert!(!curve(ui));
            assert_eq!(samples(ui).0[0], if next.get() { 10. } else { 40. });
        });
        let id = egui::Id::new(("spectrum range", false));
        let mut mem = egui_plot::PlotMemory::load(&view.ctx, id).unwrap();
        let mut zoom = *mem.bounds();
        zoom.expand_x(-zoom.width() * 0.1);
        mem.set_bounds(zoom);
        mem.store(&view.ctx, id);
        next.set(true);
        view.run_steps(3);
        let moved = egui_plot::PlotMemory::load(&view.ctx, id).unwrap();
        assert_eq!(moved.bounds().range_x(), zoom.range_x());
        assert_ne!(moved.bounds().range_y(), zoom.range_y());
        view.get_by_label("Full range").click_accesskit();
        view.run_steps(2);
        page.set(Results);
        view.run_steps(3);
        view.get_by_label("Full range");
        page.set(Analyze);
        view.run_steps(3);
        view.get_by_label("Fit window");
        reload.set(true);
        view.run_steps(3);
        view.get_by_label("Full range");
    }
    s.guided_step = Results;
    s.sample_data = None;
    s.open_beam_data = None;
    s.analyze_spectrum_axis = crate::state::SpectrumAxis::TofMicroseconds;
    s.analyze_tof_slice_index = 7;
    let mut page = Harness::builder().with_step_dt(0.02).build_ui(|ui| {
        crate::guided::results::results_step(ui, &mut s);
        let (a, b) = samples(ui);
        assert!(a[0].is_nan() && b[0].is_nan());
        assert_eq!(a[6], 0.);
    });
    page.get_by_label("Full range");
    page.get_by_label("Measured spectrum").click();
    page.get_by_label("Measured spectrum").click();
    page.run_steps(3);
    page.get_by_label("Fit window");
    let full = page
        .ctx
        .data(|d| d.get_temp::<egui_plot::PlotBounds>(egui::Id::new("spectrum bounds")))
        .unwrap();
    assert!(full.min()[0] <= 405. && full.max()[0] >= 555., "{full:?}");
    drop(page);
    // Linked transmission keeps the normalized cube but loses the raw pair.
    let r = Arc::make_mut(
        s.pixel_fit_result
            .as_mut()
            .unwrap()
            .report
            .as_mut()
            .unwrap(),
    );
    Arc::make_mut(&mut r.provenance).settings.path = nereids_analysis::FitPath::Transmission;
    r.counts = None;
    r.predicted.fill(0.4);
    r.residuals.values.fill(Some(0.1));
    r.residuals.values[0] = None;
    let page = egui_kittest::Harness::builder().build_ui(|ui| {
        crate::guided::results::results_step(ui, &mut s);
        let (a, _) = samples(ui);
        assert!(a[0].is_nan() && (a[7] - 0.5).abs() < 1e-12 && curve(ui));
    });
    drop(page);
    s.rois.push(region);
    s.selected_roi = Some(0);
    s.guided_step = Analyze;
    s.fit_input = FitInput::NormalizedTransmission;
    let page = egui_kittest::Harness::builder().build_ui(|ui| {
        crate::guided::analyze::analyze_step(ui, &mut s);
        assert!(!curve(ui));
        assert!((samples(ui).0[7] - (0.25 + 40. / 60.) / 2.).abs() < 1e-12);
    });
    drop(page);
    s.guided_step = Results;
    s.pixel_fit_result.as_mut().unwrap().report = None;
    s.last_fit_feedback = None;
    assert!(
        crate::project::snapshot_from_state(&s)
            .single_fit_labels
            .is_none()
    );
    s.results_tab = 1;
    let page = egui_kittest::Harness::builder()
        .build_ui(|ui| crate::guided::results::results_step(ui, &mut s));
    page.get_by_label("Residuals unavailable for this fit.");
}
fn curve(ui: &egui::Ui) -> bool {
    ui.data(|d| d.get_temp::<(f64, usize, bool)>(egui::Id::new("spectrum grid")))
        .unwrap()
        .2
}
fn samples(ui: &egui::Ui) -> (Vec<f64>, Vec<f64>) {
    ui.data(|d| d.get_temp(egui::Id::new("samples"))).unwrap()
}

pub(crate) fn fit_text(mut s: crate::state::AppState) {
    use crate::notice::Operation::Calibrate;
    use nereids_physics::resolution::ResolutionError;
    let mut input = crate::jobs::snapshot(&s)();
    input.set_counts_charge_ratio_override(Some(2.5));
    crate::guided::normalize::normalize_data(&mut input);
    let history = input
        .provenance_log
        .iter()
        .any(|e| e.message.contains("sample/open beam exposure ratio = 2.5"));
    input.set_counts_charge_ratio_override(None);
    let err = crate::guided::analyze::calibrate_reference(&input).unwrap_err();
    let missing = err.summary();
    input.notices.analysis_with_advice(
        Calibrate,
        ResolutionError::PreOrigin {
            low: 1.,
            high: 2.,
            energy: 123.25,
            fraction: 0.1,
            limit: 1e-6,
            cutoff: 2.,
            remedy: "Narrow the pulse",
        }
        .into(),
        Some("Hold the shape."),
    );
    let pre = &input.notices.latest.summary;
    s.guided_step = GuidedStep::Results;
    s.results_tab = 0;
    s.map_cursor = None;
    assert_eq!(crate::edits::refit_label(&s), "Refit region");
    for (bins, robust) in [(12., Some(0.00000234)), (9., None)] {
        let result = s.pixel_fit_result.as_mut().unwrap();
        let report = std::sync::Arc::make_mut(result.report.as_mut().unwrap());
        let counts = std::sync::Arc::make_mut(report.counts.as_mut().unwrap());
        let e = &mut report.estimates[0];
        e.value = 0.000321;
        e.standard_error = Some(0.0000012);
        let mut targets = vec![
            nereids_analysis::SensitivityError {
                effective_bins: None,
                robust_se: None,
                reason: None,
            };
            report.estimates.len()
        ];
        targets[0].effective_bins = Some(bins);
        targets[0].robust_se = robust;
        counts.sensitivity = Some(nereids_analysis::CountSensitivity {
            bins: 16,
            pairs: [1, 1],
            note: "Uncertainties".into(),
            targets,
        });
        let view = Harness::builder().build_ui(|ui| {
            ui.set_width(420.);
            let result = s.pixel_fit_result.as_ref().unwrap();
            crate::guided::analyze::results::fit_results_panel(ui, &s, result)
        });
        if robust.is_some() {
            view.get_by_label_contains("Poisson SE 0.012 × 10^-4");
            view.get_by_label_contains("Robust SE 0.0234 × 10^-4");
            assert!(view.output().shapes.iter().any(|shape| matches!(&shape.shape,
                egui::Shape::Text(t) if t.galley.text().contains("Robust SE") && t.galley.rows.len() == 3)));
        } else {
            view.get_by_label("Value ± Poisson SE");
            view.get_by_label("Effective bins 9.0");
            assert!(view.query_by_label_contains("Robust SE").is_none());
        }
    }
    assert!(
        history
            && missing.contains("Normalize")
            && pre.ends_with("Hold the shape.")
            && pre.contains("123.25")
            && pre.contains("Analyze → Limit fit window"),
        "history {history}, {missing}, {pre}"
    );
}
pub(crate) fn map_exposure(input: &crate::state::AppState) {
    use crate::guided::analyze::{Selection, run::inspect};
    use crate::state::GuidedStep::{Analyze, Results};
    use std::sync::Arc;
    for counts in [true, false] {
        let mut s = crate::jobs::snapshot(input)();
        if !counts {
            Arc::make_mut(s.sample_data.as_mut().unwrap()).fill(50.25);
            Arc::make_mut(s.open_beam_data.as_mut().unwrap()).fill(100.5);
            s.fit_input = s.estimator();
            crate::guided::normalize::normalize_data(&mut s);
        }
        assert_eq!(s.fit_input == FitInput::RawCounts, counts);
        for target in [Selection::Pixel, Selection::Map] {
            crate::guided::analyze::run(&mut s, target);
            crate::jobs::wait(&mut s);
            s.set_counts_charge_ratio_override(Some(2.));
            crate::guided::normalize::normalize_data(&mut s);
            if target == Selection::Map {
                s.map_cursor = Some((0, 0));
                s.map_inputs = None;
                *s.map_pixel_cache.get_mut() = None;
                inspect(&mut s, 0, 0).unwrap();
            }
            for step in [Results, Analyze] {
                s.guided_step = step;
                s.results_tab = 0;
                assert_eq!(
                    s.inspecting_map(),
                    step == Results && target == Selection::Map
                );
                let _view = egui_kittest::Harness::builder().build_ui(|ui| {
                    crate::guided::guided_content(ui, &mut s);
                    let (sample, beam) = samples(ui);
                    if step == Results {
                        assert!(curve(ui));
                    }
                    if counts {
                        assert_eq!(beam[7], if step == Results { 100. } else { 200. });
                    } else {
                        assert_eq!(sample[7], if step == Results { 0.5 } else { 0.25 });
                    }
                });
            }
            s.set_counts_charge_ratio_override(Some(1.));
            crate::guided::normalize::normalize_data(&mut s);
        }
    }
}

pub(crate) fn reference_selection(mut s: crate::state::AppState) {
    use crate::guided::analyze::calibrate_reference;
    use std::sync::Arc;
    s.resolution_mode = crate::state::ResolutionMode::Moderator {
        shape: [0.48, 0.27, 0.1, 0.13, 0., 0.].map(Some),
        grid: (0.001, 1000., 4, 16),
    };
    s.set_response(Some(true));

    s.selected_pixel = None;
    assert!(
        calibrate_reference(&s)
            .unwrap_err()
            .summary()
            .contains("region or select a pixel")
    );
    let n = s.normalized.as_ref().unwrap();
    let expand =
        |a: &ndarray::Array3<f64>| Arc::new(a.broadcast((a.dim().0, 1, 3)).unwrap().to_owned());
    s.sample_data = Some(expand(&n.transmission));
    s.normalized = Some(Arc::new(crate::state::NormalizedData {
        transmission: s.sample_data.clone().unwrap(),
        uncertainty: expand(&n.uncertainty),
    }));
    s.selected_pixel = Some((0, 0));
    s.dead_pixels = Some(ndarray::array![[true, false, false]]);
    s.rois = vec![
        crate::state::RoiSelection {
            y_start: 0,
            y_end: 1,
            x_start: 0,
            x_end: 3
        };
        2
    ];
    s.transmission_settings.spectrum.calibrate_flight_path = true;
    let mut page = Harness::builder()
        .with_size([1440., 1800.])
        .build_ui_state(crate::guided::configure::configure_step, s);
    page.get_by_label("Calibrate from a reference sample")
        .click_accesskit();
    page.run_steps(12);
    page.get_by_label("Use · Union of 2 regions (2 pixels)");
    let fit = |page: &mut Harness<crate::state::AppState>| {
        page.get_by_label("Calibrate reference").click_accesskit();
        page.run_steps(2);
        crate::jobs::wait(page.state_mut());
        page.run_steps(2);
    };
    fit(&mut page);
    let s = page.state_mut();
    let r = s.calibration_report.as_ref().unwrap();
    assert!(r.region_warning.is_some());
    assert_eq!(
        r.provenance.as_ref().unwrap().settings.instrument,
        s.resolution_mode.instrument()
    );
    s.rois.clear();
    s.selected_pixel = Some((0, 1));
    page.run_steps(2);
    page.get_by_label("Use · Pixel (0, 1)");
    page.get_by_label("Calibrated · Union of 2 regions (2 pixels)");
    super::configuration::moderator_refit(page, fit);
}
