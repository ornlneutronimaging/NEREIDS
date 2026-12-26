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
    // Counts outside the fit window are zeroed in the report. Give the saved
    // series its own outlier to test vertical zoom on both pages.
    let report = s
        .pixel_fit_result
        .as_mut()
        .unwrap()
        .report
        .as_mut()
        .unwrap();
    let counts = std::sync::Arc::make_mut(report).counts.as_mut().unwrap();
    std::sync::Arc::make_mut(counts).sample[0] = 10_000_000_000;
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
}

pub(super) fn loading(gui: &mut Gui) {
    let s = &mut gui.state_mut().state;
    s.notices.source = GuidedStep::Analyze;
    s.notices.warn(
        "Regions changed since this fit.",
        String::new(),
        crate::notice::Action::Fit,
    );
    s.map_cursor = Some((0, 1));
    let view = Harness::builder().build_ui(|ui| crate::guided::results::results_step(ui, s));
    let pending = view.query_by_label("Loading spectrum…").is_some();
    let missing = view
        .query_by_label("No fit report for this pixel.")
        .is_some();
    drop(view);
    feedback::settle(gui);
    gui.run_steps(2);
    let reason = gui
        .query_by_label_contains("Analyze · Regions changed since this fit.")
        .is_some();
    assert!(
        pending && !missing && reason,
        "loading {pending}, missing {missing}, reason {reason}"
    );
    let s = &mut gui.state_mut().state;
    s.notices
        .clear_where(|n| n.action == Some(crate::notice::Action::Fit));
    s.map_cursor = Some((0, 0));
    gui.run_steps(2);
    feedback::settle(gui);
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
    let err = crate::guided::analyze::calibrate_pixel(&input).unwrap_err();
    let missing = err.summary();
    input.notices.analysis(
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
    );
    let pre = &input.notices.latest.summary;
    s.guided_step = GuidedStep::Results;
    s.results_tab = 0;
    s.map_cursor = None;
    assert_eq!(crate::edits::refit_label(&s), "Refit region");
    let report = std::sync::Arc::make_mut(
        s.pixel_fit_result
            .as_mut()
            .unwrap()
            .report
            .as_mut()
            .unwrap(),
    );
    let counts = std::sync::Arc::make_mut(report.counts.as_mut().unwrap());
    let e = &mut report.estimates[0];
    e.value = 0.000321;
    e.standard_error = Some(0.0000012);
    counts.sensitivity = Some(nereids_analysis::CountSensitivity {
        bins: 16,
        pairs: [1, 1],
        note: "Uncertainties".into(),
        targets: vec![nereids_analysis::SensitivityError {
            effective_bins: None,
            robust_se: Some(0.00000234),
            reason: None,
        }],
    });
    let view = Harness::builder().build_ui(|ui| crate::guided::results::results_step(ui, &mut s));
    let labelled = view
        .query_by_label_contains("Poisson SE 0.012 × 10^-4")
        .is_some()
        && view
            .query_by_label_contains("Robust SE 0.0234 × 10^-4")
            .is_some();
    assert!(
        labelled
            && history
            && missing.contains("Normalize")
            && pre.contains("123.25")
            && pre.contains("Analyze → Limit fit window"),
        "labelled {labelled}, history {history}, {missing}, {pre}"
    );
}
