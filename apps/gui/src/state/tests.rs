use super::*;

#[test]
fn test_set_detected_dead_pixels_no_accumulation_across_runs() {
    let mut declared = Array2::from_elem((3, 3), false);
    declared[[0, 0]] = true;
    let mut state = AppState {
        file_dead_pixels: Some(declared),
        ..AppState::default()
    };

    let mut det1 = Array2::from_elem((3, 3), false);
    det1[[1, 1]] = true;
    assert!(state.set_detected_dead_pixels(Some(det1)).is_ok());
    let mask = state.dead_pixels.as_ref().unwrap();
    assert!(mask[[0, 0]] && mask[[1, 1]]);
    assert_eq!(mask.iter().filter(|&&m| m).count(), 2);

    let mut det2 = Array2::from_elem((3, 3), false);
    det2[[2, 2]] = true;
    assert!(state.set_detected_dead_pixels(Some(det2)).is_ok());
    let mask = state.dead_pixels.as_ref().unwrap();
    assert!(mask[[0, 0]], "file-declared flag must persist");
    assert!(!mask[[1, 1]], "stale detection must not accumulate");
    assert!(mask[[2, 2]], "fresh detection must be present");
    assert_eq!(mask.iter().filter(|&&m| m).count(), 2);
}

#[test]
fn test_set_detected_dead_pixels_failure_keeps_declared_only() {
    let mut declared = Array2::from_elem((2, 2), false);
    declared[[0, 1]] = true;
    let mut state = AppState {
        file_dead_pixels: Some(declared.clone()),
        ..AppState::default()
    };

    let mut det = Array2::from_elem((2, 2), false);
    det[[1, 0]] = true;
    assert!(state.set_detected_dead_pixels(Some(det)).is_ok());
    assert_eq!(
        state
            .dead_pixels
            .as_ref()
            .unwrap()
            .iter()
            .filter(|&&m| m)
            .count(),
        2
    );

    assert!(state.set_detected_dead_pixels(None).is_ok());
    assert_eq!(state.dead_pixels.as_ref().unwrap(), &declared);

    state.file_dead_pixels = None;
    assert!(state.set_detected_dead_pixels(None).is_ok());
    assert!(state.dead_pixels.is_none());
}

#[test]
fn test_mask_mismatch_keeps_the_active_mask() {
    let mut state = AppState {
        file_dead_pixels: Some(Array2::from_elem((4, 4), true)),
        ..AppState::default()
    };
    state.set_detected_dead_pixels(None).unwrap();
    let det = Array2::from_elem((2, 2), false);
    assert!(state.set_detected_dead_pixels(Some(det.clone())).is_err());
    assert_eq!(state.dead_pixels, state.file_dead_pixels);
    assert!(state.detected_dead_pixels.is_none());

    state.file_dead_pixels = Some(Array2::from_elem((2, 2), false));
    assert!(state.set_detected_dead_pixels(Some(det)).is_ok());
}

#[test]
fn dirty_stages_retain_the_earliest_edit() {
    let mut state = AppState::default();
    state.mark_dirty(GuidedStep::Analyze);
    state.mark_dirty(GuidedStep::Normalize);
    state.mark_dirty(GuidedStep::Analyze);
    assert_eq!(state.dirty_from, Some(GuidedStep::Normalize));
    state.invalidate_results();
    assert!(state.dirty_from.is_none());
}
