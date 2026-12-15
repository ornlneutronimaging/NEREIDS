use super::*;

pub(in crate::walkthrough) fn region(gui: &mut Gui) {
    let start = Instant::now();
    let label = match gui.state().state.fit_input {
        FitInput::RawCounts => "Sample counts at the selected time bin",
        FitInput::NormalizedTransmission => "Transmission at the selected time bin",
    };
    let rect = gui.get(By::new().role(Role::Button).label(label)).rect();
    let at = |x, y| rect.min + egui::vec2(x * rect.width(), y * rect.height());
    let a = at(0.12, 0.2);
    let b = at(0.38, 0.6);
    for (pos, pressed) in [
        (a, None),
        (a, Some(true)),
        (a + egui::vec2(8., 0.), None),
        (b, None),
        (b, Some(false)),
    ] {
        let input = gui.input_mut();
        input.modifiers = egui::Modifiers::SHIFT;
        input.events.push(match pressed {
            Some(pressed) => egui::Event::PointerButton {
                pos,
                pressed,
                button: egui::PointerButton::Primary,
                modifiers: egui::Modifiers::SHIFT,
            },
            None => egui::Event::PointerMoved(pos),
        });
        gui.step();
    }
    gui.input_mut().modifiers = egui::Modifiers::NONE;
    gui.step();
    eprintln!("Region selection: {:?}", start.elapsed());
    let roi = gui.state().state.rois.last().unwrap();
    assert!(roi.x_end <= 8 && roi.x_start < roi.x_end && roi.y_start < roi.y_end);
}
