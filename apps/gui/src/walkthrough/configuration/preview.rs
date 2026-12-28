use super::*;
use crate::state::AppState;

pub(super) fn fixed_ratio(gui: &mut Gui) {
    number(gui, "Exposure ratio", 1.);
    press(gui, "Normalize");
    let normalized = gui.state().state.normalized.clone().unwrap();
    number(gui, "Sample charge", 2.);
    assert!(gui.query_by_label_contains("Exposure changed.").is_none());
    assert!(std::sync::Arc::ptr_eq(
        &normalized,
        gui.state().state.normalized.as_ref().unwrap()
    ));
    number(gui, "Sample charge", 1.);
    press(gui, "Clear ratio");
    press(gui, "Normalize");
}

pub(super) fn drawing(s: &AppState) {
    let mut linked = crate::jobs::snapshot(s)();
    linked.target = crate::guided::analyze::Selection::Region;
    linked.sample_data = None;
    let mut failed = crate::jobs::snapshot(s)();
    failed.notices.source = GuidedStep::Analyze;
    failed.notices.error(
        crate::notice::Operation::Pixel,
        "Fit failed".into(),
        String::new(),
        None,
    );
    for state in [&mut linked, &mut failed] {
        let page = Harness::builder().build_ui(|ui| crate::guided::guided_content(ui, state));
        assert_eq!(page.query_all_by_label_contains("Shift-drag").count(), 1);
    }
}

pub(super) fn export(s: &mut AppState) {
    s.results_tab = 3;
    let page = Harness::builder().build_ui(|ui| crate::guided::guided_content(ui, s));
    page.get_by_label_contains("Export uses the settings saved with this fit.");
    drop(page);
    s.rois.clear();
    let page = Harness::builder().build_ui(|ui| crate::guided::guided_content(ui, s));
    page.get_by_label("Regions changed since this fit.");
    assert!(page.query_by_label_contains("Shift-drag").is_none());
    drop(page);
    s.geometry.flight_path_m = Some(30.);
    let page = Harness::builder().build_ui(|ui| crate::guided::guided_content(ui, s));
    page.get_by_label_contains("Flight path changed since this fit.");
    page.get_by_label("Exposure changed. Run Normalize again to enable Analyze.");
}
