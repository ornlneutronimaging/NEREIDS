use super::*;
use crate::state::ThemePreference;
use crate::theme::{TextSize, ThemeColors};
use egui::accesskit::Action;

pub(super) fn contracts() {
    crate::theme::contrast();
    let cff = "title: Example\ndate-released: 2026-01-01\nversion: 2.1\nauthors:\n  - name: Team\ndoi: 10.1000/release";
    let concept = format!(
        "{cff}\nidentifiers:\n  - type: doi\n    description: Concept DOI\n    value: 10.1000/project"
    );
    assert!(crate::citation::format("").is_none());
    assert_eq!(
        crate::citation::format(cff),
        crate::citation::format(&format!("{cff} # DOI"))
    );
    for bad in ["title: |", "title: >", "authors: [{name: Team}]"] {
        assert!(crate::citation::format(&format!("{cff}\n{bad}")).is_none());
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../CITATION.cff");
    if root.exists() || root.with_file_name(".git").exists() {
        let text = std::fs::read_to_string(root).unwrap();
        let expected = "Chen Zhang, Jean-Christophe Bilheux, Shiming Tang, Hassina Bilheux (2026). NEREIDS: Neutron Resonance Resolved Imaging Data Analysis System. https://doi.org/10.5281/zenodo.18973054";
        assert_eq!(crate::citation::format(&text).as_deref(), Some(expected));
        assert_eq!(env!("NEREIDS_CITATION"), expected);
    }
    assert_eq!(
        crate::citation::format(cff).unwrap(),
        "Team (2026). Example. https://doi.org/10.1000/release"
    );
    assert_eq!(
        crate::citation::format(&concept).unwrap(),
        "Team (2026). Example. https://doi.org/10.1000/project (version 2.1)"
    );
    let version = concept
        .replace("Concept DOI", "Version DOI")
        .replace("1000/release", "1000/main");
    assert_eq!(
        crate::citation::format(&version).unwrap(),
        "Team (2026). Example. https://doi.org/10.1000/main (version 2.1)"
    );
    use crate::quantity as q;
    assert_eq!(q::DENSITY.with_unit(0.0006491667), "6.492e-4 atoms/barn");
    assert_eq!(q::ORIGIN.with_unit(-1.2345678), "-1.234568 µs");
    assert_eq!(q::PATH.with_unit(25.), "25 m");
    assert_eq!(q::TEMPERATURE.value(f64::NAN), "—");
    for (value, error, expected) in [
        (
            -1.9407833702811745e-17,
            Some(0.013061009210389857),
            "0.000 ± 0.013",
        ),
        (123.45674, Some(0.00123), "123.4567 ± 0.0012"),
        (0.00001, Some(0.42), "0.00 ± 0.42"),
        (-12.3456, Some(0.0674), "-12.346 ± 0.067"),
        (0.0006491667, None, "6.492e-4 ± —"),
        (0.0006491667, Some(0.0000123), "(6.49 ± 0.12) × 10^-4"),
        (123456., Some(3456.), "(1.235 ± 0.035) × 10^5"),
        (1.234, Some(0.0999), "1.23 ± 0.10"),
        (2., Some(0.), "2 ± 0"),
        (1.25, Some(1e-300), "1.25e0 ± 1.0e-300"),
        (-1e308, Some(f64::from_bits(1)), "-1e308 ± 4.9e-324"),
    ] {
        assert_eq!(q::DENSITY.estimate(value, error), expected);
    }
    assert_eq!(q::CONCENTRATION.editable(12346.), "12346");
    assert!(q::ORIGIN.range().contains(&-1.) && !q::PATH.range().contains(&0.));
    assert!(q::TEMPERATURE.range().contains(&5001.));
    use crate::notice::Severity::*;
    let mut gui = start();
    if matrix() {
        rendered_names();
        for (severity, label) in [(Error, "⚠ Error"), (Warning, "⚠ Check"), (Info, "✓ Ready")]
        {
            gui.state_mut().state.notices.latest.severity = severity;
            gui.run_steps(2);
            gui.get_by_label(label);
        }
    }
    for reduced in [false, true] {
        gui.state_mut().state.display.reduced_motion = reduced;
        gui.run_steps(8);
        assert_eq!(
            gui.output().viewport_output[&egui::ViewportId::ROOT].repaint_delay,
            Duration::MAX
        );
    }
    gui.key_press(egui::Key::Tab);
    gui.run_steps(2);
    assert!(
        gui.query_all(By::new())
            .any(|n| n.is_focused() && n.accesskit_node().role() == Role::Button)
    );
    if matrix() {
        let trigger = By::new().role(Role::Button).label("Periodic table");
        gui.get(trigger.clone()).focus();
        gui.step();
        assert!(gui.get(trigger.clone()).is_focused());
        gui.key_press(egui::Key::Enter);
        gui.run_steps(4);
        assert!(gui.state().state.periodic_table_open);
        table_layout(&mut gui);
        for _ in 0..4 {
            gui.key_press(egui::Key::Tab);
            gui.run_steps(2);
            let ctx = gui.state().state.egui_ctx.as_ref().unwrap();
            let r = ctx
                .read_response(ctx.memory(|m| m.focused()).expect("dialog focus"))
                .unwrap();
            assert_eq!(Some(r.layer_id), ctx.memory(|m| m.top_modal_layer()));
        }
        press(&mut gui, "Close");
        assert!(gui.get(trigger).is_focused(), "return focus to opener");
        opener(&mut gui, "Help");
        press(&mut gui, "Help");
        idle(&mut gui);
        dialog(&mut gui);
        gui.key_press(egui::Key::Escape);
        gui.run_steps(5);
        assert!(gui.get_by_label("Help").is_focused());
        press(&mut gui, "Help");
        press(&mut gui, "About NEREIDS");
        idle(&mut gui);
        dialog(&mut gui);
        gui.get_by_label(concat!("NEREIDS ", env!("CARGO_PKG_VERSION")));
        gui.get_by_label(concat!(env!("CARGO_PKG_LICENSE"), " License"));
        if env!("NEREIDS_CITATION").is_empty() {
            gui.get_by_label(env!("CARGO_PKG_DESCRIPTION"));
            gui.get_by_label("Citation unavailable in this build.");
            assert!(gui.query_by_label("Copy citation").is_none());
        } else {
            gui.get_by_label(env!("NEREIDS_CITATION"));
            press(&mut gui, "Copy citation");
        }
        dismiss(&mut gui, "Close", "Help");
    }
}

fn table_layout(gui: &mut Gui) {
    let ctx = gui.state().state.egui_ctx.clone().unwrap();
    let initial = ctx.content_rect().size();
    let theme = gui.state().state.theme_preference;
    for preference in [ThemePreference::Light, ThemePreference::Dark] {
        gui.state_mut().state.theme_preference = preference;
        for size in [TextSize::Default, TextSize::Large, TextSize::Larger] {
            gui.state_mut().state.display.size = size;
            for dims in [egui::vec2(1440., 900.), egui::vec2(1024., 700.)] {
                gui.set_size(dims);
                gui.run_steps(5);
                let (viewport, content, offset) = ctx
                    .data(|d| {
                        d.get_temp::<(egui::Rect, egui::Vec2, egui::Vec2)>(egui::Id::new(
                            "table viewport",
                        ))
                    })
                    .unwrap();
                let layer = ctx.memory(|m| m.top_modal_layer().unwrap());
                let window = ctx.memory(|m| m.area_rect(layer.id).unwrap());
                assert!(ctx.content_rect().contains_rect(window) && window.contains_rect(viewport));
                let bounds = egui::Rect::from_min_size(viewport.min - offset, content);
                let border = ThemeColors::from_ctx(&ctx).fg;
                for axis in 0..2 {
                    if content[axis] > viewport.size()[axis] {
                        let cross = 1 - axis;
                        let thumb = gui.output().shapes.iter().any(|s| {
                            let egui::Shape::Rect(r) = &s.shape else {
                                return false;
                            };
                            r.fill == border
                                && window.contains_rect(r.rect)
                                && r.rect.min[cross] >= viewport.max[cross]
                                && r.rect.size()[axis] > 30.
                                && r.rect.size()[cross] >= 3.
                        });
                        assert!(thumb, "missing scrollbar on axis {axis} at {size:?}");
                    }
                }
                for z in 1..=118 {
                    let symbol = endf_mat::element_symbol(z).unwrap();
                    let rect = gui.get(By::new().role(Role::Button).label(symbol)).rect();
                    assert!(
                        rect.is_positive() && bounds.expand(1.).contains_rect(rect),
                        "{symbol} {rect:?} outside {bounds:?}"
                    );
                    if size == TextSize::Default {
                        assert!(
                            viewport.contains_rect(rect),
                            "{symbol} {rect:?} outside {viewport:?}"
                        );
                    }
                }
                if size != TextSize::Default {
                    for symbol in ["Og", "H"] {
                        let button = By::new().role(Role::Button).label(symbol);
                        gui.get(button.clone()).focus();
                        gui.run_steps(6);
                        let rect = gui.get(button).rect();
                        assert!(
                            viewport.expand(1.).contains_rect(rect),
                            "focused {symbol} {rect:?} outside {viewport:?}"
                        );
                    }
                }
            }
        }
    }
    gui.state_mut().state.theme_preference = theme;
    gui.set_size(initial);
    gui.state_mut().state.display.size = TextSize::Default;
    gui.run_steps(4);
}

pub(super) fn name(node: &egui_kittest::Node<'_>) -> String {
    let n = node.accesskit_node();
    let label = n
        .label()
        .or_else(|| (n.role() == Role::Label).then(|| node.value()).flatten())
        .unwrap_or_default();
    assert!(
        label.chars().any(char::is_alphabetic),
        "{:?} unnamed at {:?}",
        n.role(),
        node.rect()
    );
    if let Some(value) = n.numeric_value() {
        assert!(
            !label
                .split_whitespace()
                .any(|s| s.parse::<f64>() == Ok(value)),
            "{label} includes {value}"
        );
    }
    if let Some(value) = node.value()
        && value.contains(char::is_numeric)
    {
        assert!(!label.contains(&value), "{label} includes {value}");
    }
    label
}

mod navigation;
pub(super) use navigation::focus;

pub(super) fn charges(gui: &mut Gui) {
    let check = |gui: &mut Gui, sample: f64, beam: f64| {
        for (name, expected) in [("Sample charge", sample), ("Open beam charge", beam)] {
            let field = gui.get_by_label(name);
            assert_eq!(field.accesskit_node().numeric_value(), Some(expected));
        }
        focus(gui);
        let s = &gui.state().state;
        assert_eq!(
            (s.proton_charge_sample, s.proton_charge_ob),
            (Some(sample), Some(beam))
        );
        assert_eq!(s.counts_charge_ratio(), sample / beam);
    };
    check(gui, 2e12, 3e12);
    let s = &mut gui.state_mut().state;
    (s.proton_charge_sample, s.proton_charge_ob) = (Some(0.0009), Some(1_000_001.));
    gui.run_steps(3);
    check(gui, 0.0009, 1_000_001.);
    number(gui, "Sample charge", 2. / 3.);
    number(gui, "Open beam charge", 5. / 7.);
    focus(gui);
    number(gui, "Sample charge", 2.);
    number(gui, "Open beam charge", 2.);
}

pub(super) fn exposure(gui: &mut Gui) {
    let s = &mut gui.state_mut().state;
    let old = (
        s.proton_charge_sample,
        s.proton_charge_ob,
        s.counts_charge_ratio_override,
    );
    s.proton_charge_sample = Some(2.);
    s.proton_charge_ob = Some(3.);
    s.counts_charge_ratio_override = None;
    gui.run_steps(4);
    gui.get_by_label("Exposure ratio");
    focus(gui);
    let s = &mut gui.state_mut().state;
    assert_eq!(s.counts_charge_ratio(), 2. / 3.);
    assert!(s.counts_charge_ratio_override.is_none());
    s.counts_charge_ratio_override = Some(1e-308);
    gui.run_steps(4);
    let field = gui.get_by_label("Exposure ratio");
    assert_eq!(field.accesskit_node().numeric_value(), Some(1e-308));
    focus(gui);
    let s = &mut gui.state_mut().state;
    assert_eq!(s.counts_charge_ratio_override, Some(1e-308));
    (
        s.proton_charge_sample,
        s.proton_charge_ob,
        s.counts_charge_ratio_override,
    ) = old;
    gui.run_steps(2);
}

pub(super) fn walk(gui: &mut Gui) {
    surface::layout(gui);
    let state = &gui.state().state;
    for (i, step) in GuidedStep::STEPS.into_iter().enumerate().skip(1) {
        let reason = crate::guided::blocked(state, step);
        let status = if state.guided_step == step {
            "Current"
        } else if reason.is_some() {
            "Unavailable"
        } else if GuidedStep::STEPS
            .get(i + 1)
            .is_some_and(|&s| crate::guided::blocked(state, s).is_none())
        {
            "Done"
        } else {
            "Available"
        };
        gui.get(
            By::new()
                .role(Role::Button)
                .label(&format!("{i}  {} · {status}", step.label())),
        );
    }
    if !matrix() {
        return;
    }
    let s = &gui.state().state;
    let original = s.egui_ctx.as_ref().unwrap().content_rect().size();
    let preference = s.theme_preference;
    let motion = s.display.reduced_motion;
    for reduced in [true, false] {
        gui.state_mut().state.display.reduced_motion = reduced;
        idle(gui);
    }
    gui.state_mut().state.display.reduced_motion = motion;
    focus(gui);
    for size in [TextSize::Default, TextSize::Large, TextSize::Larger] {
        for theme in [ThemePreference::Light, ThemePreference::Dark] {
            for dims in [egui::vec2(1440., 900.), egui::vec2(1024., 700.)] {
                gui.set_size(dims);
                gui.state_mut().state.theme_preference = theme;
                gui.state_mut().state.display.size = size;
                gui.state().state.egui_ctx.as_ref().unwrap().data_mut(|d| {
                    d.remove::<(egui::Rect, [egui::Rect; 2])>(egui::Id::new("map label bounds"))
                });
                gui.run_steps(4);
                surface::layout(gui);
                if size == TextSize::Default && theme == ThemePreference::Light && dims.x == 1440. {
                    focus(gui);
                }
                let ctx = gui.state().state.egui_ctx.as_ref().unwrap();
                let (page, content) = ctx
                    .data(|d| {
                        d.get_temp::<(egui::Rect, egui::Vec2)>(egui::Id::new("page viewport"))
                    })
                    .unwrap();
                if content.y > page.height() {
                    let ink = ThemeColors::from_ctx(ctx).fg;
                    assert!(gui.output().shapes.iter().any(|shape| matches!(&shape.shape,egui::Shape::Rect(r)
                        if r.fill == ink && r.rect.left() >= page.right() && r.rect.height() >= 12. && r.rect.width() >= 3. && ctx.content_rect().contains_rect(r.rect))), "no page scrollbar {:?} {page:?} {content:?}",gui.state().state.guided_step);
                }
                let state = &gui.state().state;
                if state.guided_step == GuidedStep::Results
                    && state.inspecting_map()
                    && state.results_tab <= 1
                    && gui.query_by_label("fit-status").is_none()
                    && gui.query_by_label("Map").is_some()
                {
                    let (bar, labels) = ctx
                        .data(|d| {
                            d.get_temp::<(egui::Rect, [egui::Rect; 2])>(egui::Id::new(
                                "map label bounds",
                            ))
                        })
                        .expect("map scale endpoints");
                    let widest = labels[0].right().max(labels[1].right());
                    assert!(
                        (1.9..=3.1).contains(&(bar.right() - widest)),
                        "bar {bar:?} endpoints {labels:?}"
                    );
                    for label in labels {
                        assert!(
                            bar.contains_rect(label) && label.right() <= page.right(),
                            "{label:?} outside {bar:?} or {page:?}"
                        );
                    }
                }
                if gui.state().state.guided_step == GuidedStep::Analyze {
                    spectrum_labels(gui);
                }
            }
        }
    }
    gui.state_mut().state.display.size = TextSize::Default;
    gui.state_mut().state.theme_preference = preference;
    gui.set_size(original);
    gui.run_steps(2);
}

pub(super) fn preferences() {
    struct Storage(std::collections::HashMap<String, String>, bool);
    impl eframe::Storage for Storage {
        fn get_string(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }
        fn set_string(&mut self, key: &str, value: String) {
            self.0.insert(key.into(), value);
        }
        fn flush(&mut self) {
            self.1 = true;
        }
    }
    let mut storage = Storage(Default::default(), false);
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    gui.state_mut().state.remember(dir.path().join("gone.h5"));
    gui.run_steps(2);
    gui.get_by_label("gone.h5 · File missing");
    press(&mut gui, "Remove");
    assert!(gui.state().state.recent.is_empty());
    activate(&mut gui, Role::CheckBox, "Expert");
    press(&mut gui, "Help");
    press(&mut gui, "Dark");
    gui.state_mut().state.display.size = crate::theme::TextSize::Large;
    eframe::App::save(gui.state_mut(), &mut storage);
    assert!(storage.1);
    let saved = NereidsApp::new(&egui::Context::default(), Some(&storage));
    assert!(saved.state.expert);
    assert_eq!(saved.state.display.size, crate::theme::TextSize::Large);
    assert_eq!(saved.state.theme_preference, ThemePreference::Dark);
    let paths = vec![dir.path().join("legacy.h5")];
    eframe::set_value(
        &mut storage,
        "preferences",
        &(true, ThemePreference::Light, &paths),
    );
    let old = NereidsApp::new(&egui::Context::default(), Some(&storage));
    assert!(old.state.expert);
    assert_eq!(old.state.theme_preference, ThemePreference::Light);
    assert_eq!(old.state.recent, paths);
}

fn spectrum_labels(gui: &Gui) {
    use crate::quantity as q;
    let state = &gui.state().state;
    let menu = gui.query(By::new().role(Role::Button).label(q::TEMPERATURE.name));
    if state.isotope_entries.len() + state.isotope_groups.len() > 1 {
        assert!(menu.is_some(), "missing temperature menu");
    }
    let mut caption = menu.is_none();
    let mut x_axis = false;
    let mut y_axis = false;
    for shape in &gui.output().shapes {
        let egui::Shape::Text(t) = &shape.shape else {
            continue;
        };
        let text = t.galley.text();
        if let Some(ref menu) = menu
            && text.starts_with(q::TEMPERATURE.name)
        {
            let value = menu.value().expect("temperature setting");
            let setting = if state.fit_temperature {
                "Free"
            } else {
                "Fixed"
            };
            assert!(value.contains(setting));
            let temperature = state
                .temperature_k
                .map_or_else(|| "Enter value".into(), |t| q::TEMPERATURE.with_unit(t));
            assert!(
                value.contains(&temperature) && text.contains(&value) && !t.galley.elided,
                "Temperature caption {text} missing {value}"
            );
            caption = true;
        } else if matches!(text, q::ENERGY_AXIS | q::TIME_AXIS | "Frame index") {
            x_axis = true;
        } else if matches!(text, q::COUNTS | q::TRANSMISSION) && t.angle != 0. {
            y_axis = true;
        } else {
            continue;
        }
        let ink = t.visual_bounding_rect();
        assert!(
            shape.clip_rect.contains_rect(ink),
            "{text} {ink:?} clip {:?}",
            shape.clip_rect
        );
    }
    assert!(
        x_axis && y_axis && caption,
        "x {x_axis} y {y_axis} temperature {caption}"
    );
}

pub(super) fn idle(gui: &mut Gui) {
    gui.remove_cursor();
    gui.run_steps(10);
    assert!(gui.state().state.job.is_none());
    assert_eq!(
        gui.output().viewport_output[&egui::ViewportId::ROOT].repaint_delay,
        Duration::MAX,
        "idle {:?}",
        gui.state().state.guided_step
    );
}

pub(super) fn matrix() -> bool {
    std::env::var_os("NEREIDS_DISPLAY_MATRIX").is_some()
}

pub(super) fn opener(gui: &mut Gui, label: &str) {
    if matrix() {
        gui.get_by_label(label).focus();
        gui.step();
        assert!(gui.get_by_label(label).is_focused(), "{label}");
    }
}

pub(super) fn dismiss(gui: &mut Gui, button: &str, opener: &str) {
    dispatch(gui, Role::Button, button);
    if matrix() {
        gui.run_steps(3);
        assert!(
            gui.get_by_label(opener).is_focused(),
            "return focus to {opener}"
        );
    }
}

pub(super) fn dialog(gui: &mut Gui) {
    if !matrix() {
        return;
    }
    gui.run_steps(4);
    let ctx = gui.state().state.egui_ctx.clone().unwrap();
    let modal = ctx.memory(|m| m.top_modal_layer());
    let mut controls = Vec::new();
    for n in gui.query_all(By::new()) {
        let a = n.accesskit_node();
        if a.data().supports_action(Action::Focus)
            || matches!(
                a.role(),
                Role::Button | Role::RadioButton | Role::CheckBox | Role::Link
            )
        {
            if a.role() != Role::Unknown {
                name(&n);
            }
            if !a.is_disabled() {
                controls.push(a.locate());
            }
        }
    }
    let mut seen = Vec::new();
    let mut visited = Vec::new();
    let mut positions = Vec::new();
    for _ in 0..controls.len() + 1 {
        gui.key_press(egui::Key::Tab);
        gui.run_steps(5);
        let focused = ctx.memory(|m| m.focused());
        let r = ctx.read_response(focused.expect("dialog focus")).unwrap();
        assert_eq!(Some(r.layer_id), modal, "Tab escaped");
        let n = gui
            .query_all(By::new())
            .find(|n| n.is_focused())
            .expect("focused node");
        let label = name(&n);
        if seen.first() == Some(&label) {
            break;
        }
        visited.push(
            controls
                .iter()
                .position(|id| *id == n.accesskit_node().locate())
                .expect("reachable focus target"),
        );
        positions.push((visited.len() - 1, label.clone(), n.rect()));
        assert_ring(gui, &label, n.rect());
        assert!(!seen.contains(&label), "{seen:?} {label}");
        seen.push(label);
    }
    assert!(!seen.is_empty());
    navigation::reading_order(&mut positions);
    let first = positions[0].0;
    for (i, (index, _, _)) in positions.iter().enumerate() {
        assert_eq!(
            *index,
            (first + i) % positions.len(),
            "Dialog tab order {positions:?}"
        );
    }
    visited.sort_unstable();
    assert!(
        visited
            .iter()
            .copied()
            .eq(controls.len() - visited.len()..controls.len()),
        "dialog order {seen:?}"
    );
}

fn rendered_names() {
    use crate::state::{Colormap, EndfStatus::*, RoiSelection};
    use crate::widgets::{design, image_view};
    for original in [12346., 0.0009, 1_000_001.] {
        let mut value = original;
        let mut form = Harness::builder().build_ui(|ui| {
            design::field(ui, "Concentration", "ppm", "", |ui| {
                ui.add(crate::quantity::concentration_input(&mut value))
            });
            let _ = ui.button("Next");
        });
        form.run_steps(2);
        form.get_by_label("Concentration").click();
        form.run_steps(3);
        form.get_by_label("Next").click();
        form.run_steps(3);
        drop(form);
        assert_eq!(value, original);
    }
    let ctx = egui::Context::default();
    let unknown = crate::theme::Curve::new("Fe-56", 26, 56);
    assert!(matches!(
        unknown.style(&ctx).1,
        crate::quantity::Series::Unknown(_)
    ));
    let fe = crate::theme::ordinal(&ctx, 26, 56);
    assert_eq!(fe, 0);
    assert_eq!(crate::theme::ordinal(&ctx, 9, 19), 1);
    assert_eq!(crate::theme::ordinal(&ctx, 26, 56), fe);
    let same_label = crate::theme::Curve::new("Fe-56", 9, 19);
    assert!(matches!(
        same_label.style(&ctx).1,
        crate::quantity::Series::Isotope(_, 1)
    ));
    assert!(matches!(
        unknown.style(&ctx).1,
        crate::quantity::Series::Isotope(_, 0)
    ));
    for (status, word) in [
        (Pending, "Pending"),
        (Fetching, "Loading"),
        (Loaded, "Loaded"),
        (Failed, "Failed"),
    ] {
        let mut h = Harness::builder().build_ui(move |ui| {
            design::isotope_chip(ui, "Fe-56", 0.001, status, true, ui.id());
        });
        h.run_steps(2);
        h.get(
            By::new()
                .role(Role::Button)
                .label(&format!("Fe-56 · {word}")),
        );
    }
    for (selected, word) in [(None, "No region selected"), (Some(0), "Region 1 selected")] {
        let mut h = Harness::builder().build_ui(move |ui| {
            let roi = RoiSelection {
                y_start: 0,
                y_end: 1,
                x_start: 0,
                x_end: 1,
            };
            image_view::show_image_with_roi_editor(
                ui,
                &ndarray::arr2(&[[1.]]),
                "Sample",
                Colormap::Viridis,
                &[roi],
                selected,
                None,
            );
        });
        h.run_steps(2);
        assert_eq!(h.get_by_label("Sample").value().as_deref(), Some(word));
    }
    for (reduced, estimated, word) in [
        (1., false, "1 · degrees of freedom unknown"),
        (3., false, "3 · degrees of freedom unknown"),
        (7., false, "7 · degrees of freedom unknown"),
        (f64::NAN, false, "unavailable"),
        (1., true, "1 · Unweighted, no reference"),
    ] {
        let mut state = crate::state::AppState::default();
        state.set_fit_input(crate::state::FitInput::NormalizedTransmission);
        state.uncertainty_is_estimated = estimated;
        let mut h = Harness::builder().build_ui(move |ui| {
            let fit = crate::fit_display::SpectrumDisplay {
                reduced_chi_squared: reduced,
                converged: true,
                ..Default::default()
            };
            crate::guided::analyze::results::fit_results_panel(ui, &state, &fit);
        });
        h.run_steps(2);
        h.get_by_label_contains(&format!("χ² per degree of freedom {word}"));
    }
}
pub(super) fn pixels(gui: &Gui) {
    use nereids_analysis::pixel_status;
    if !matrix() {
        return;
    }
    for (code, word) in [
        (pixel_status::FITTED, "Fitted"),
        (pixel_status::UNVISITED, "Unfitted"),
        (pixel_status::MASKED, "Masked"),
        (pixel_status::INPUT, "Failed"),
    ] {
        let mut map = gui.state().state.spatial_result.as_deref().unwrap().clone();
        std::sync::Arc::make_mut(map.report.as_mut().unwrap()).status[[0, 0]] = code;
        let mut h = Harness::builder().build_ui(move |ui| {
            crate::widgets::image_view::show_colormapped_image_with_roi(
                ui,
                &map.chi_squared_map,
                "Map",
                crate::state::Colormap::Viridis,
                &map,
                Some((0, 0)),
                &[],
            );
        });
        h.run_steps(2);
        assert_eq!(
            h.get_by_label("Map").value().unwrap(),
            format!("Pixel (0, 0) · {word}")
        );
    }
}

pub(super) fn running(gui: &mut Gui) {
    let ctx = gui.state().state.egui_ctx.clone().unwrap();
    let old = gui.state().state.display;
    gui.state_mut().state.display.size = TextSize::Large;
    for reduced in [true, false] {
        gui.state_mut().state.display.reduced_motion = reduced;
        gui.run_steps(6);
        assert!(
            gui.output().viewport_output[&egui::ViewportId::ROOT].repaint_delay
                <= Duration::from_millis(60)
        );
        let bounds = ctx
            .data(|d| d.get_temp::<egui::Rect>(egui::Id::new("status bounds")))
            .unwrap();
        assert!(
            ctx.content_rect().contains_rect(bounds),
            "{bounds:?} vs {:?}",
            ctx.content_rect()
        );
        let text = gui.state().state.job.as_ref().unwrap().text();
        assert!(gui.output().shapes.iter().any(|shape|matches!(&shape.shape,egui::Shape::Text(t) if t.galley.text()==text && bounds.contains_rect(t.visual_bounding_rect()))),"{text} {bounds:?}");
    }
    gui.state_mut().state.display = old;
    gui.run_steps(3);
}

pub(super) fn analysis_dialogs(gui: &mut Gui) {
    step(gui, GuidedStep::Analyze);
    activate(gui, Role::CheckBox, "Expert");
    let bin = gui.state().state.analyze_tof_slice_index;
    number(gui, crate::quantity::BIN_INDEX, 2.);
    assert_eq!(gui.state().state.analyze_tof_slice_index, 2);
    number(gui, crate::quantity::BIN_INDEX, bin as f64);
    opener(gui, "Fit details");
    press(gui, "Fit details");
    dialog(gui);
    dismiss(gui, "Close", "Fit details");
    let state = &mut gui.state_mut().state;
    let old = state.show_resonance_dips;
    state.show_resonance_dips = true;
    let e = &state.isotope_entries[0];
    state.hidden_isotope_tracks.insert((e.z, e.a));
    gui.run_steps(4);
    let label = name(&gui.get(By::new().role(Role::Button).label_contains("pick…")));
    opener(gui, &label);
    press(gui, &label);
    dialog(gui);
    dismiss(gui, "Close", &label);
    let state = &mut gui.state_mut().state;
    state.show_resonance_dips = old;
    state.hidden_isotope_tracks.clear();
    activate(gui, Role::CheckBox, "Expert");
    step(gui, GuidedStep::Results);
}

fn assert_ring(gui: &Gui, label: &str, rect: egui::Rect) {
    let accent = ThemeColors::from_ctx(gui.state().state.egui_ctx.as_ref().unwrap()).accent;
    let painted = gui.output().shapes.iter().any(|s| {
        let egui::Shape::Rect(r) = &s.shape else {
            return false;
        };
        r.stroke.width >= 2.
            && r.stroke.color == accent
            && r.rect.contains(rect.center())
            && r.rect.width() <= rect.width() + 6.
            && r.rect.height() <= rect.height() + 6.
    });
    assert!(painted, "No focus ring for {label} {rect:?}");
}
