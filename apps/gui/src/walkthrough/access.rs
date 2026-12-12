use super::*;
use crate::state::ThemePreference;
use crate::theme::{TextSize, ThemeColors};
use egui::accesskit::Action;
use std::collections::HashSet;

pub(super) fn contracts() {
    crate::theme::contrast();
    use crate::quantity as q;
    assert_eq!(q::DENSITY.with_unit(0.0006491667), "6.492e-4 atoms/barn");
    assert_eq!(q::ORIGIN.with_unit(-1.2345678), "-1.234568 µs");
    assert_eq!(q::PATH.with_unit(25.), "25 m");
    assert_eq!(q::TEMPERATURE.value(f64::NAN), "—");
    assert!(q::ORIGIN.range().contains(&-1.) && !q::PATH.range().contains(&0.));
    assert!(q::TEMPERATURE.range().contains(&5001.));
    use crate::guided::step_mark;
    use crate::notice::Severity::*;
    use crate::state::EndfStatus::*;
    use crate::widgets::{design::fetch_label, image_view::*};
    use nereids_analysis::Quality::*;
    fn distinct<const N: usize>(words: [&str; N]) {
        assert_eq!(words.into_iter().collect::<HashSet<_>>().len(), N);
    }
    distinct([
        step_mark(true, false, false),
        step_mark(false, true, false),
        step_mark(false, false, true),
        step_mark(false, false, false),
    ]);
    distinct([Loaded, Pending, Fetching, Failed].map(|s| fetch_label(s, true)));
    distinct([Info, Warning, Error].map(|s| s.label()));
    distinct([Good, Caution, Poor, Unknown, Unweighted].map(crate::quantity::judgement));
    distinct([Some(FAILED), Some(UNFITTED), Some(MASKED), None].map(pixel_word));
    assert_ne!(region_state(None), region_state(Some(0)));
    let mut gui = start();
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
    if std::env::var_os("NEREIDS_DISPLAY_MATRIX").is_some() {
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
        press(&mut gui, "Help");
        press(&mut gui, "About NEREIDS");
        press(&mut gui, "Copy citation");
        press(&mut gui, "Close");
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
                let border = ThemeColors::from_ctx(&ctx).border;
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

pub(super) fn focus(gui: &mut Gui) {
    let ctx = gui.state().state.egui_ctx.clone().unwrap();
    let accent = ThemeColors::from_ctx(&ctx).accent;
    let controls: Vec<_> = gui
        .query_all(By::new())
        .filter_map(|n| {
            let a = n.accesskit_node();
            if !a.data().supports_action(Action::Focus) || a.is_disabled() {
                return None;
            }
            Some((a.locate(), name(&n), n.rect()))
        })
        .collect();
    assert!(!controls.is_empty());
    for ((target_node, target_tree), label, rect) in controls {
        gui.event(egui::Event::AccessKitActionRequest(
            egui::accesskit::ActionRequest {
                target_node,
                target_tree,
                action: Action::Focus,
                data: None,
            },
        ));
        gui.step();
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
    ctx.memory_mut(|m| {
        if let Some(id) = m.focused() {
            m.surrender_focus(id)
        }
    });
    gui.run_steps(2);
}

pub(super) fn walk(gui: &mut Gui) {
    surface::layout(gui);
    if std::env::var_os("NEREIDS_DISPLAY_MATRIX").is_none() {
        return;
    }
    let s = &gui.state().state;
    let original = s.egui_ctx.as_ref().unwrap().content_rect().size();
    let preference = s.theme_preference;
    focus(gui);
    for size in [TextSize::Default, TextSize::Large] {
        for theme in [ThemePreference::Light, ThemePreference::Dark] {
            for dims in [egui::vec2(1440., 900.), egui::vec2(1024., 700.)] {
                gui.set_size(dims);
                gui.state_mut().state.theme_preference = theme;
                gui.state_mut().state.display.size = size;
                gui.run_steps(2);
                surface::layout(gui);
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
            assert!(
                value.contains(&q::TEMPERATURE.with_unit(state.temperature_k))
                    && text.contains(&value)
                    && !t.galley.elided,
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
