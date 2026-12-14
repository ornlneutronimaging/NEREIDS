use super::*;
pub(crate) fn focus(gui: &mut Gui) {
    let ctx = gui.state().state.egui_ctx.clone().unwrap();

    let (viewport, _) = ctx
        .data(|d| d.get_temp::<(egui::Rect, egui::Vec2)>(egui::Id::new("page viewport")))
        .unwrap();
    let mut controls: Vec<_> = gui
        .query_all(By::new())
        .filter_map(|n| {
            let a = n.accesskit_node();
            if !a.data().supports_action(Action::Focus) {
                return None;
            }
            let label = name(&n);
            let rect = n.rect();
            let visible = if viewport.intersects(rect) {
                rect.intersect(viewport)
            } else {
                rect
            };
            (!a.is_disabled()).then(|| (a.locate(), label, visible))
        })
        .collect();
    assert!(!controls.is_empty());
    reading_order(&mut controls);
    let snapshot = |gui: &Gui| {
        let s = &gui.state().state;
        (
            crate::edits::Inputs::read(s),
            (
                s.proton_charge_sample,
                s.proton_charge_ob,
                s.counts_charge_ratio_override,
            ),
            (
                s.event_tof_min_us,
                s.event_tof_max_us,
                s.event_n_bins,
                s.event_height,
                s.event_width,
            ),
            (
                s.unsaved,
                s.dirty_from,
                s.fm_stale,
                s.detect_stale,
                s.pending_changed,
                s.pixel_changed.clone(),
                s.map_changed.clone(),
            ),
            gui.query_all(By::new())
                .filter_map(|n| {
                    n.accesskit_node()
                        .numeric_value()
                        .map(|v| (name(&n), v.to_bits()))
                })
                .collect::<Vec<_>>(),
        )
    };
    let initial = snapshot(gui);
    ctx.memory_mut(|m| {
        if let Some(id) = m.focused() {
            m.surrender_focus(id);
        }
    });
    gui.run_steps(2);
    for (id, label, _) in &controls {
        gui.key_press(egui::Key::Tab);
        gui.run_steps(2);
        let actual = gui.query_all(By::new()).find(|n| n.is_focused());
        assert_eq!(
            actual.as_ref().map(|n| n.accesskit_node().locate()),
            Some(*id),
            "Tab expected {label}, got {:?}, order {controls:?}",
            actual.as_ref().map(name)
        );
    }
    assert!(
        snapshot(gui) == initial,
        "Tab changed {:?} fields or stale state",
        gui.state().state.guided_step
    );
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
        assert_ring(gui, &label, rect);
    }
    ctx.memory_mut(|m| {
        if let Some(id) = m.focused() {
            m.surrender_focus(id)
        }
    });
    gui.run_steps(2);
}

pub(super) fn reading_order<T>(controls: &mut [(T, String, egui::Rect)]) {
    controls.sort_by(|a, b| a.2.top().total_cmp(&b.2.top()));
    let mut rows = controls;
    while let Some(first) = rows.first() {
        let mut bottom = first.2.bottom();
        let mut count = 1;
        while count < rows.len() && rows[count].2.top() + 5. < bottom {
            bottom = bottom.min(rows[count].2.bottom());
            count += 1;
        }
        rows[..count].sort_by(|a, b| a.2.left().total_cmp(&b.2.left()));
        rows = &mut rows[count..];
    }
}
