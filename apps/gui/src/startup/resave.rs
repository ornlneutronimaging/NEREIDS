use crate::{
    jobs, project,
    state::{AppState, SaveDataMode},
};
use std::sync::Arc;

pub(super) fn masked_report(state: &AppState) {
    let dir = tempfile::tempdir().unwrap();
    let mut s = jobs::snapshot(state)();
    let excluded = (0..16).map(|i| !(3..13).contains(&i)).collect::<Vec<_>>();
    s.counts_settings.spectrum.excluded = excluded.clone();
    crate::guided::analyze::run::execute(&mut s, super::Selection::Pixel).unwrap();
    let report = Arc::make_mut(
        s.pixel_fit_result
            .as_mut()
            .unwrap()
            .report
            .as_mut()
            .unwrap(),
    );
    let arms = Arc::make_mut(report.counts.as_mut().unwrap());
    assert_eq!(arms.sample, vec![50; 16]);
    assert_eq!(arms.open, vec![100; 16]);
    for (i, &skip) in excluded.iter().enumerate() {
        if skip {
            assert!(report.residuals.values[i].is_none());
            arms.sample[i] = 0;
            arms.open[i] = 0;
            arms.scaled_open[i] = 0.;
            arms.observed_transmission[i] = f64::NAN;
        }
    }
    let expected = report.predicted.clone();
    s.selected_pixel = None;
    s.set_counts_charge_ratio_override(Some(2.));
    let path = dir.path().join("restored.nrd.h5");
    project::on_save_project_picked(&mut s, path.clone(), SaveDataMode::Embedded);
    for quick in [false, true] {
        if quick {
            project::save_project_quick(&mut s);
        }
        jobs::wait(&mut s);
        assert_eq!(
            s.notices.latest.summary, "Project saved",
            "{}",
            s.notices.latest.detail
        );
        let saved = nereids_analysis::load_project(&path).unwrap();
        let fit = saved.reports.fit.unwrap();
        let counts = fit.counts.as_ref().unwrap();
        assert_eq!(counts.sample, vec![50; 16]);
        assert_eq!(counts.open, vec![100; 16]);
        assert_eq!(counts.scaled_open, vec![100.; 16]);
        assert_eq!(fit.predicted, expected);
        assert!(fit.residuals.values[0].is_none());
    }
    s.open_beam_data = None;
    let copy = dir.path().join("missing.nrd.h5");
    project::on_save_project_picked(&mut s, copy.clone(), SaveDataMode::Linked);
    jobs::wait(&mut s);
    let fit = nereids_analysis::load_project(&copy)
        .unwrap()
        .reports
        .fit
        .unwrap();
    let counts = fit.counts.as_ref().unwrap();
    assert!(counts.open.is_empty() && counts.sample.is_empty());
    assert!(counts.scaled_open.is_empty() && counts.observed_transmission.is_empty());
    assert_eq!(fit.predicted, expected);
    assert!(
        s.notices.latest.summary.contains("unavailable"),
        "{:?}",
        s.notices.latest.summary
    );
}
