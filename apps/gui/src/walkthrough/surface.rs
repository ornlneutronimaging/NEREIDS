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

pub(super) fn defaults(index: usize) {
    let kind = KINDS[index];
    if kind == InputMode::TransmissionTiff {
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
    }

    let mut gui = start();
    gui.set_size(egui::vec2(1024., 700.));
    flow(&mut gui, kind);
    if index == 0 || index == 2 {
        extras(&mut gui);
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
        let rect = metrics.plot.unwrap();
        eprintln!("Spectrum {rect:?}");
        assert!(
            rect.height() >= 240. && rect.bottom() <= 672.,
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
            image.top() > action.bottom() && image.bottom() <= rect.top() && image.height() >= 120.,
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
        let name = n.label().unwrap_or_else(|| format!("{:?}", n.role()));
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
        assert!(
            (1..=2).contains(&rows.len()),
            "Analyze rows {rows:?} {controls:?}"
        );
    }
    let count = controls
        .iter()
        .filter(|(name, r)| {
            !(r.top() < 48. && (name == "Home" || name.chars().any(|c| c.is_ascii_digit())))
        })
        .count();
    assert!((1..=14).contains(&count), "{step:?}: {count} {controls:?}");
    eprintln!(
        "{:?} {step:?} controls={count} filled={filled}",
        state.input_mode
    );
}

fn flow(gui: &mut Gui, kind: InputMode) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = fixtures.join("missing-flight-path.h5");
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
        }
        for _ in 0..16 {
            writer.write_image::<Gray32Float>(8, 8, &pixels).unwrap();
        }
        file
    };
    let sample = match kind {
        InputMode::TiffPair => stack("sample.tif", 50.),
        InputMode::TransmissionTiff => stack("transmission.tif", 0.5),
        _ => path.clone(),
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
    layout(gui);
    pick(gui, "Open data", &sample);
    if kind == InputMode::Hdf5Event {
        combo(gui, "Input kind", "Event file");
        number(gui, "Bins", 16.);
        number(gui, "Start", 400.);
        number(gui, "End", 560.);
    }
    if matches!(kind, InputMode::TransmissionTiff | InputMode::TiffPair) {
        pick(gui, "Spectrum file", &axis);
    }
    if is_transmission {
        pick(gui, "Supply uncertainties", &stack("uncertainty.tif", 0.01));
    } else {
        let open = if kind == InputMode::TiffPair {
            stack("beam.tif", 100.)
        } else {
            path
        };
        pick(gui, "Choose open beam", &open);
        if kind == InputMode::Hdf5Event {
            press(gui, "Bin events");
        }
    }
    assert_eq!(gui.state().state.input_mode, kind);
    layout(gui);
    press(gui, "Continue to Set up");
    layout(gui);
    add_iron(gui);
    number(gui, "Flight path", 12.5);
    number(gui, "Time origin", 0.);
    layout(gui);
    {
        shortcut(gui, egui::Modifiers::COMMAND, egui::Key::S);
        assert!(gui.state().state.show_save_modal);
        press(gui, "Cancel");
        let saved = root.join("setup.nrd.h5");
        save(gui, &saved);
        pick(gui, "Open project", &saved);
        assert_eq!(gui.state().state.guided_step, GuidedStep::Configure);
        assert!(!gui.state().state.has_results());
    }
    press(gui, "Continue to Normalize");
    layout(gui);
    press(
        gui,
        if is_transmission {
            "Prepare transmission"
        } else {
            "Normalize"
        },
    );
    layout(gui);
    press(gui, "Continue to Analyze");
    let expected = if is_transmission {
        FitInput::NormalizedTransmission
    } else {
        FitInput::RawCounts
    };
    assert_eq!(gui.state().state.fit_input, expected);
    check_defaults(gui);
    layout(gui);
    press(gui, "Fit pixel");
    assert_eq!(
        gui.state().state.guided_step,
        GuidedStep::Results,
        "{}",
        gui.state().state.status_message
    );
    layout(gui);
    round_trip(gui, root);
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
    press(gui, "Export results");
    assert!(root.join("fit.json").is_file());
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
    assert_eq!(state.temperature_k, defaults::TEMPERATURE_K);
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
    }
    press(gui, "Fit");
    tools::tool_round_trip(gui, |_, _| {});
    press(gui, "Save");
    press(gui, "Cancel");
    let prev = |gui: &mut Gui| shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowLeft);
    prev(gui);
    activate(gui, Role::CheckBox, "Expert");
    activate(gui, Role::CheckBox, "Expert");
    combo(gui, "Fit target", "Map");
    press(gui, "Fit map");
    let start = Instant::now();
    while gui.state().state.is_fitting {
        assert!(start.elapsed() < Duration::from_secs(2));
        gui.step();
    }
    gui.run_steps(3);
    assert_eq!(gui.state().state.guided_step, GuidedStep::Results);
    layout(gui);
    combo(gui, "Map", "Fit quality");
    press(gui, "Summary");
    prev(gui);
    combo(gui, "Fit target", "Pixel");
    press(gui, "Fit pixel");
    press(gui, "Inspect map");
    assert!(gui.state().state.inspecting_map());
    press(gui, "Single fit");
    assert!(!gui.state().state.inspecting_map());
    assert!(gui.state().state.pixel_fit_result.is_some());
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

pub(super) fn preferences() {
    use crate::state::ThemePreference;
    struct Storage(std::collections::HashMap<String, String>);
    impl eframe::Storage for Storage {
        fn get_string(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }
        fn set_string(&mut self, key: &str, value: String) {
            self.0.insert(key.into(), value);
        }
        fn flush(&mut self) {}
    }
    let mut storage = Storage(Default::default());
    let mut gui = start();
    activate(&mut gui, Role::CheckBox, "Expert");
    press(&mut gui, "Help");
    press(&mut gui, "Dark");
    eframe::App::save(gui.state_mut(), &mut storage);
    let saved = NereidsApp::new(&egui::Context::default(), Some(&storage));
    assert!(saved.state.expert);
    assert_eq!(saved.state.theme_preference, ThemePreference::Dark);
}

#[derive(Clone, Default)]
struct Layout {
    title: Option<(egui::Rect, egui::Rect)>,
    fields: Vec<(egui::Rect, egui::Rect)>,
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
