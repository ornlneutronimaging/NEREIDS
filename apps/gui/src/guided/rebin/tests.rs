use super::*;
use ndarray::array;
use nereids_io::spectrum::SpectrumUnit;

#[test]
fn raw_counts_and_bin_edges() {
    let mut state = AppState {
        input_mode: InputMode::TransmissionTiff,
        rebin_factor: 2,
        axis: nereids_analysis::Axis {
            kind: SpectrumValueKind::BinEdges,
            unit: SpectrumUnit::EnergyEv,
            values: vec![1., 2., 8.],
        },
        sample_data: Some(Arc::new(array![[[1.]], [[81.]]])),
        open_beam_data: Some(Arc::new(array![[[10.]], [[90.]]])),
        ..Default::default()
    };
    state.axis.unit = SpectrumUnit::TofMicroseconds;
    super::super::normalize::prepare_transmission(&mut state);
    assert!(state.normalized.is_none());
    assert!(
        state
            .preparation_error
            .as_ref()
            .unwrap()
            .contains("flight path is required")
    );
    state.notices.info("Unchanged inputs".into());
    super::super::normalize::prepare_transmission(&mut state);
    assert_eq!(state.notices.latest.detail, "Unchanged inputs");
    state.geometry.flight_path_m = Some(12.);
    state.geometry.time_zero_us = Some(0.);
    super::super::normalize::beamline_changed(&mut state);
    super::super::normalize::prepare_transmission(&mut state);
    assert!(
        state
            .preparation_error
            .as_deref()
            .unwrap()
            .contains("unweighted")
    );
    state.unweighted = true;
    state.fm_stale = false;
    state.preparation_error = None;
    super::super::normalize::prepare_transmission(&mut state);
    assert!(state.normalized.is_some() && state.fm_stale);
    state.axis.unit = SpectrumUnit::EnergyEv;
    assert!(apply_rebin(&mut state).is_err());
    state.input_mode = InputMode::Hdf5Histogram;
    state.set_counts_charge_ratio_override(Some(1.));
    state.axis.kind = SpectrumValueKind::BinCenters;
    assert!(apply_rebin(&mut state).is_err());
    assert!(!state.rebin_applied);
    state.axis.kind = SpectrumValueKind::BinEdges;
    save_rebinned(crate::jobs::snapshot(&state)());
    state.fm_stale = false;
    state.fm_energies = state.energies.clone();
    start(&mut state);
    crate::jobs::wait(&mut state);
    assert!(state.fm_stale && state.energies.is_none());
    {
        use egui_kittest::{Harness, kittest::Queryable};
        let view = Harness::builder()
            .build_ui(|ui| crate::guided::forward_model::fm_spectrum_panel(ui, &mut state));
        view.get_by_label("Prepare the rebinned data in Normalize first.");
        drop(view);
        let mut resumed = AppState {
            rebin_applied: true,
            ..Default::default()
        };
        let view = Harness::builder()
            .build_ui(|ui| crate::guided::forward_model::fm_spectrum_panel(ui, &mut resumed));
        view.get_by_label("Add isotopes and fetch ENDF data to see the forward model.");
    }
    assert_eq!(state.spectrum_values().unwrap(), &[1., 8.]);
    super::super::normalize::prepare_transmission(&mut state);
    let norm = state.normalized.as_ref().unwrap();
    assert_eq!(norm.transmission[[0, 0, 0]], 0.82);
    assert!((norm.uncertainty[[0, 0, 0]] - 0.1221638244326036).abs() < 1e-15);
}

fn save_rebinned(mut state: AppState) {
    use crate::project::{load_project_from_path, on_save_project_picked, save_project_quick};
    use crate::state::SaveDataMode::{Embedded, Linked};
    let dir = tempfile::tempdir().unwrap();
    let original = dir.path().join("fine.nrd.h5");
    let copy = dir.path().join("combined.nrd.h5");
    state.hdf5_path = Some(dir.path().join("missing.h5"));
    state.hdf5_ob_path = Some(dir.path().join("beam.h5"));
    on_save_project_picked(&mut state, original.clone(), Embedded);
    crate::jobs::wait(&mut state);
    let bytes = std::fs::read(&original).unwrap();
    for mode in [Linked, Embedded] {
        let mut state = AppState::default();
        load_project_from_path(&mut state, &original);
        crate::jobs::wait(&mut state);
        crate::project::save_project_dialog(&mut state);
        assert!(state.save_data_mode == Embedded);
        state.show_save_modal = false;
        if mode == Embedded {
            state.rebin_factor = 2;
            start(&mut state);
            crate::jobs::wait(&mut state);
            assert!(state.rebin_applied);
            state.close_after_save = true;
            save_project_quick(&mut state);
        } else {
            on_save_project_picked(&mut state, original.clone(), Linked);
        }
        crate::jobs::wait(&mut state);
        assert_eq!(std::fs::read(&original).unwrap(), bytes);
        assert!(state.notices.latest.detail.contains("Save As"));
        assert!(!state.allow_close && !state.close_after_save);
        if mode == Linked {
            use egui_kittest::{Harness, kittest::Queryable};
            state.guided_step = state.notices.latest.step;
            let mut gui = Harness::builder().build_ui(|ui| {
                crate::guided::load::load_step(ui, &mut state);
                crate::edits::prompts(ui.ctx(), &mut state);
            });
            gui.get_by_label("Save as");
            gui.get_by_label("Clear open beam").click_accesskit();
            gui.run_steps(3);
            gui.get_by_label("Replace").click_accesskit();
            gui.run_steps(3);
            gui.get_by_label("This would remove the original data.");
            assert!(gui.query_by_label("Save as").is_none());
            drop(gui);
            assert!(state.open_beam_data.is_none());
        } else {
            on_save_project_picked(&mut state, copy.clone(), Embedded);
            crate::jobs::wait(&mut state);
            assert_eq!(
                nereids_analysis::load_project(&copy)
                    .unwrap()
                    .sample_data
                    .unwrap()
                    .shape()[0],
                1
            );
        }
    }
}
