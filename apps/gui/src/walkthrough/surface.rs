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
