use super::*;
use crate::{
    edits::Confirm,
    jobs,
    notice::Operation::{Export, Save},
};

pub(super) fn after_export(path: &std::path::Path) {
    let mut gui = start();
    pick(&mut gui, "Open project", path);
    let s = &mut gui.state_mut().state;
    s.unsaved = true;
    let save = hold_job(s, Save);
    assert!(jobs::cancel(s));

    for key in [egui::Key::Enter, egui::Key::Space] {
        let s = &mut gui.state_mut().state;
        let export = hold_job(s, Export);
        s.progress.publish().unwrap();
        s.confirm = Some(Confirm::Close);
        gui.run_steps(3);
        assert!(gui.get_by_label("Discard").accesskit_node().is_disabled());
        export.send(()).unwrap();
        jobs::wait(&mut gui.state_mut().state);
        gui.key_press(egui::Key::Tab);
        gui.run_steps(2);
        gui.key_press(key);
        gui.run_steps(2);
        let s = &gui.state().state;
        assert!(!s.allow_close, "{key:?} discarded the project");
        assert!(s.unsaved && s.confirm.is_none());
    }

    gui.state_mut().state.confirm = Some(Confirm::Close);
    gui.run_steps(3);
    gui.get_by_label("Waiting for the cancelled save to finish.");
    gui.key_press(egui::Key::Tab);
    gui.run_steps(2);
    assert!(gui.get_by_label("Discard").is_focused());
    gui.key_press(egui::Key::Enter);
    gui.run_steps(2);
    assert!(gui.state().state.allow_close);
    save.send(()).unwrap();
}
