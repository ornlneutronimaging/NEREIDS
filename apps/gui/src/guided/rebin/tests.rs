use super::*;
use ndarray::array;
use nereids_io::spectrum::SpectrumUnit;

#[test]
fn raw_counts_and_bin_edges() {
    let mut state = AppState {
        input_mode: InputMode::TransmissionTiff,
        rebin_factor: 2,
        spectrum_kind: SpectrumValueKind::BinEdges,
        spectrum_unit: SpectrumUnit::EnergyEv,
        spectrum_values: Some(Arc::new(vec![1., 2., 8.])),
        sample_data: Some(Arc::new(array![[[1.]], [[81.]]])),
        open_beam_data: Some(Arc::new(array![[[10.]], [[90.]]])),
        ..Default::default()
    };
    assert!(apply_rebin(&mut state).is_err());
    state.input_mode = InputMode::Hdf5Histogram;
    state.spectrum_kind = SpectrumValueKind::BinCenters;
    assert!(apply_rebin(&mut state).is_err());
    assert!(!state.rebin_applied);
    state.spectrum_kind = SpectrumValueKind::BinEdges;
    apply_rebin(&mut state).unwrap();
    assert_eq!(state.spectrum_values.as_deref().unwrap(), &[1., 8.]);
    super::super::normalize::normalize_hdf5_with_ob(&mut state);
    let norm = state.normalized.as_ref().unwrap();
    assert_eq!(norm.transmission[[0, 0, 0]], 0.82);
    assert!((norm.uncertainty[[0, 0, 0]] - 0.1221638244326036).abs() < 1e-15);
}
