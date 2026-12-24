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
    apply_rebin(&mut state).unwrap();
    assert_eq!(state.spectrum_values().unwrap(), &[1., 8.]);
    super::super::normalize::prepare_transmission(&mut state);
    let norm = state.normalized.as_ref().unwrap();
    assert_eq!(norm.transmission[[0, 0, 0]], 0.82);
    assert!((norm.uncertainty[[0, 0, 0]] - 0.1221638244326036).abs() < 1e-15);
}
