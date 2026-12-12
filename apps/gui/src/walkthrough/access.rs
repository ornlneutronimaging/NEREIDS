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
                    for shape in &gui.output().shapes {
                        if let egui::Shape::Text(t) = &shape.shape
                            && (t.galley.text() == crate::quantity::ENERGY_AXIS
                                || t.galley.text() == crate::quantity::TIME_AXIS)
                        {
                            let ink = t.visual_bounding_rect();
                            assert!(
                                shape.clip_rect.contains_rect(ink),
                                "axis {ink:?} clip {:?}",
                                shape.clip_rect
                            );
                        }
                    }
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
