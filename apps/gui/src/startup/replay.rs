use super::{FitInput, run};

pub(super) fn implicit_exposure(name: &str, counts: bool) {
    let temp = tempfile::tempdir().unwrap();
    let original = crate::walkthrough::copy_fixture(temp.path(), name);
    let saved = temp.path().join("saved.nrd.h5");
    for path in [&original, &saved] {
        let state = &mut crate::state::AppState::default();
        crate::project::load_project_from_path(state, path);
        crate::jobs::wait(state);
        let notice = &state.notices.latest;
        assert!(
            notice.detail.contains("assumed equal exposure"),
            "{}",
            notice.detail
        );
        assert_eq!(state.fit_input, FitInput::RawCounts);
        assert_eq!(
            notice.detail.contains("Saved fit used transmission ratios"),
            !counts
        );
        assert!(state.exposure().is_err());
        let fit = state
            .pixel_fit_result
            .as_ref()
            .unwrap()
            .report
            .as_ref()
            .unwrap();
        let map = state
            .spatial_result
            .as_ref()
            .unwrap()
            .report
            .as_ref()
            .unwrap();
        for provenance in [&fit.provenance, &map.provenance] {
            assert_eq!(
                serde_json::to_value(provenance).unwrap()["exposure"],
                "Equal"
            );
        }
        assert!((fit.estimates[0].value - std::f64::consts::LN_2).abs() < 1e-5);
        assert!((map.estimates[&map.names[0]].value[[0, 0]] - std::f64::consts::LN_2).abs() < 1e-5);
        if path == &saved {
            use std::sync::Arc;
            let display = Arc::make_mut(state.spatial_result.as_mut().unwrap());
            let recorded = Arc::make_mut(display.report.as_mut().unwrap());
            let density = std::f64::consts::LN_2 * 2.;
            recorded
                .estimates
                .get_mut(&recorded.names[0])
                .unwrap()
                .value[[0, 0]] = density;
            recorded.iterations[[0, 0]] = 317;
            assert!(state.map_inputs.is_none());
            run::inspect(state, 0, 0).unwrap();
            let pixel = run::map_pixel(state, 0, 0).unwrap();
            assert_eq!(pixel.estimates[0].value, density);
            assert_eq!(pixel.iterations, 317);
            let original = run::result_spectrum(state, &pixel).unwrap();
            assert_eq!(original.values, vec![0.5; 16]);
            state.counts_charge_ratio_override = Some(2.);
            let live = run::display_spectrum(
                state,
                state.normalized.as_deref().unwrap(),
                pixel.selection.clone(),
            )
            .unwrap();
            assert_eq!(live.values, vec![0.25; 16]);
            let mut region = (*pixel).clone();
            region.selection = nereids_analysis::Selection::Region(vec![nereids_analysis::Rect {
                y_start: 0,
                y_end: 1,
                x_start: 0,
                x_end: 1,
            }]);
            assert_eq!(
                run::result_spectrum(state, &region).unwrap().values,
                original.values
            );
            let restored = run::result_spectrum(state, &pixel).unwrap();
            assert_eq!(restored.values, original.values);
            assert_eq!(restored.axis.values, pixel.provenance.axis.values);
            state.counts_charge_ratio_override = None;
            let beam = state.open_beam_data.take();
            assert!(
                run::result_spectrum(state, &pixel)
                    .unwrap_err()
                    .contains("open-beam")
            );
            state.open_beam_data = beam;
            if counts {
                state.map_cursor = None;
                let display = state.pixel_fit_result.as_mut().unwrap();
                let fit = Arc::make_mut(display.report.as_mut().unwrap());
                let arms = Arc::make_mut(fit.counts.as_mut().unwrap());
                for i in [0, 7, 15] {
                    arms.sample[i] = 0;
                    arms.open[i] = 0;
                    fit.residuals.values[i] = None;
                }
                state.export_directory = Some(temp.path().into());
                crate::jobs::start(
                    state,
                    crate::notice::Operation::Export,
                    crate::guided::result_widgets::run_export,
                );
                crate::jobs::wait(state);
                let file = std::fs::read(temp.path().join("fit.json")).unwrap();
                let saved: serde_json::Value = serde_json::from_slice(&file).unwrap();
                assert_eq!(saved["counts"]["sample"], serde_json::json!(vec![50; 16]));
                assert_eq!(saved["counts"]["open"], serde_json::json!(vec![100; 16]));
                assert!(saved["residuals"]["values"][7].is_null());
            }
            assert_eq!(pixel.counts.is_some(), counts);
            assert_eq!(pixel.predicted.len(), 16);
            assert!(pixel.predicted.iter().all(|v| (v - 0.25).abs() < 1e-6));
            assert!(state.exposure().is_err());
        } else {
            crate::project::on_save_project_picked(
                state,
                saved.clone(),
                crate::state::SaveDataMode::Embedded,
            );
            crate::jobs::wait(state);
        }
    }
}
