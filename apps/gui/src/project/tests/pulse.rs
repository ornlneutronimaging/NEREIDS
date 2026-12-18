use super::*;

pub(super) fn links(dir: &std::path::Path, path: &std::path::Path) {
    resumed_grid(dir);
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

fn resumed_grid(dir: &Path) {
    use crate::state::{SessionCache, resume_session};
    for (kind, nearest) in [
        (InputMode::TiffPair, true),
        (InputMode::TransmissionTiff, true),
        (InputMode::TransmissionTiff, false),
    ] {
        let mut initial = AppState {
            fitting_type: Some(FittingType::Single),
            data_type: Some(DataType::PreNormalized),
            input_mode: kind,
            resolution_enabled: true,
            resolution_mode: ResolutionMode::Moderator {
                shape: [0.48, 0.27, 0.1, 0.13, 0., 0.].map(Some),
                grid: (0.001, 1., 64, 600),
                automatic: false,
                nearest,
            },
            ..Default::default()
        };
        initial.geometry.flight_path_m = Some(10.);
        initial.set_fit_input(FitInput::from_source(kind));
        initial.transmission_settings.instrument = initial.resolution_mode.instrument();
        initial.counts_settings.instrument = initial.resolution_mode.instrument();
        let mut resumed = resume_session(&SessionCache::from_state(&initial).unwrap());
        assert_eq!(resumed.resolution_mode, initial.resolution_mode);
        let file = dir.join(format!("resumed-{kind:?}-{nearest}.nrd.h5"));
        on_save_project_picked(&mut resumed, file.clone(), SaveDataMode::Linked);
        crate::jobs::wait(&mut resumed);
        assert!(file.exists(), "{}", resumed.notices.latest.detail);
        let mut reopened = AppState::default();
        load_project_from_path(&mut reopened, &file);
        crate::jobs::wait(&mut reopened);
        assert_eq!(reopened.resolution_mode, initial.resolution_mode);
        for panel in [&reopened.counts_settings, &reopened.transmission_settings] {
            assert_eq!(panel.instrument, initial.resolution_mode.instrument());
            assert!(!panel.automatic_moderator_grid);
            assert_eq!(panel.extend_response_nearest, nearest);
        }
    }
}
