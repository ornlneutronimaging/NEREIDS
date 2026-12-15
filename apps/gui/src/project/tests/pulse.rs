use super::*;

pub(super) fn links(dir: &std::path::Path, path: &std::path::Path) {
    let file = dir.join("pulse.txt");
    let write = |v| {
        std::fs::write(
            &file,
            format!("header\n---\n100 0\n0 1\n0.01 {v}\n0.02 1\n"),
        )
        .unwrap()
    };
    write(1);
    let mut initial = AppState::default();
    initial.geometry.flight_path_m = Some(25.);
    initial.resolution_enabled = true;
    crate::widgets::design::apply_resolution_file(&mut initial.resolution_mode, file.clone(), 25.);
    let snap = snapshot_from_state(&initial);
    write(2);
    let mut restored = AppState::default();
    crate::project::restore::state_from_snapshot(snap, &mut restored, path).unwrap();
    assert!(restored.linked_sources().warning(true).is_some());
    let crate::state::ResolutionMode::Tabulated {
        source,
        data: Some(_),
        ..
    } = &restored.resolution_mode
    else {
        panic!()
    };
    let mut current = nereids_io::project::sources::Sources::default();
    current.pulse = source.clone();
    assert!(current.pulse.is_some() && current.warning(true).is_none());
    write(1);
    assert!(current.warning(true).is_some());
    restored.fitted_pulse(false);
    assert!(
        snapshot_from_state(&restored)
            .sources
            .warning(true)
            .is_some()
    );
    write(2);
    assert!(
        snapshot_from_state(&restored)
            .sources
            .warning(true)
            .is_none()
    );
}
