use super::*;

fn entry(z: u32, a: u32, symbol: &str) -> IsotopeEntry {
    IsotopeEntry {
        z,
        a,
        symbol: symbol.into(),
        initial_density: 0.001,
        enabled: true,
        endf_status: EndfStatus::Loaded,
        resonance_data: Some(Arc::new(ResonanceData {
            evaluation: Default::default(),
            smooth: Default::default(),
            isotope: nereids_core::types::Isotope::new(z, a).unwrap(),
            za: z * 1000 + a,
            awr: a as f64,
            ranges: vec![],
        })),
    }
}

pub(super) fn save_edits() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("edits.nrd.h5");
    let mut s = AppState {
        input_mode: InputMode::Hdf5Histogram,
        fit_input: FitInput::RawCounts,
        sample_data: Some(Arc::new(Array3::from_elem((2, 2, 2), 50.))),
        open_beam_data: Some(Arc::new(Array3::from_elem((2, 2, 2), 100.))),
        open_beam_path: Some("beam.h5".into()),
        file_dead_pixels: Some(Array2::from_shape_fn((2, 2), |p| p == (1, 1))),
        isotope_entries: vec![entry(74, 182, "W-182")],
        project_file_path: Some(path.clone()),
        last_save_mode: SaveDataMode::Embedded,
        ..Default::default()
    };
    let save = |s: &mut AppState| {
        save_project_quick(s);
        crate::jobs::wait(s);
        assert_eq!(
            s.notices.latest.summary, "Project saved",
            "{}",
            s.notices.latest.detail
        );
        load_project(&path).unwrap()
    };
    let first = save(&mut s);
    assert_eq!(first.endf_cache[0].0, "W-182");
    assert!(first.dead_pixels.is_some() && first.open_beam_data.is_some());
    assert_eq!(first.fit_input, "raw_counts");
    s.isotope_entries[0] = entry(73, 181, "Ta-181");
    save_as(&path);
    let changed = save(&mut s);
    assert_eq!(changed.endf_cache.len(), 1);
    assert_eq!(changed.endf_cache[0].0, "Ta-181");
    assert_eq!(changed.isotope_a, [181]);
    s.set_fit_input(FitInput::NormalizedTransmission);
    assert_eq!(save(&mut s).fit_input, "normalized_transmission");
    s.open_beam_data = None;
    s.open_beam_path = None;
    let next = save(&mut s);
    assert!(next.open_beam_data.is_none() && next.open_beam_path.is_none());
    assert_eq!(next.sample_data.as_ref(), s.sample_data.as_deref());
    s.last_save_mode = SaveDataMode::Linked;
    let linked = save(&mut s);
    assert_eq!(linked.data_mode, "linked");
    assert!(linked.sample_data.is_none());
    assert!(linked.dead_pixels.as_ref().unwrap()[[1, 1]]);
    s.file_dead_pixels = None;
    assert!(save(&mut s).dead_pixels.is_none());
    {
        let f = hdf5::File::open_rw(&path).unwrap();
        if !f.link_exists("results") {
            f.create_group("results").unwrap();
        }
        f.new_dataset_builder()
            .with_data(b"unreadable".as_slice())
            .create("results/map_report")
            .unwrap();
    }
    let original = std::fs::read(&path).unwrap();
    let mut reopened = AppState::default();
    state_from_snapshot(load_project(&path).unwrap(), &mut reopened, &path).unwrap();
    save_project_quick(&mut reopened);
    crate::jobs::wait(&mut reopened);
    assert!(
        std::fs::read(&path).unwrap() == original,
        "{}",
        reopened.notices.latest.detail
    );
    assert!(
        reopened.show_save_modal || reopened.notices.latest.detail.contains("new name"),
        "{:?}",
        reopened.notices.latest.detail
    );

    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/nereids-io/tests/data");
    for name in [
        "project-v1.h5",
        "project-v2.h5",
        "project-v2-beam.h5",
        "project-v21.h5",
    ] {
        std::fs::copy(fixtures.join(name), &path).unwrap();
        upgrade(&path);
    }
}

fn upgrade(path: &Path) {
    let mut state = AppState::default();
    let original = load_project(path).unwrap();
    let version = original.schema_version.clone();
    state_from_snapshot(original, &mut state, path).unwrap();
    assert!(state.project_upgrade);
    save_project_quick(&mut state);
    assert!(state.show_save_modal);
    assert_eq!(load_project(path).unwrap().schema_version, version);
    on_save_project_picked(&mut state, path.to_owned(), SaveDataMode::Embedded);
    crate::jobs::wait(&mut state);
    assert!(
        !state.project_upgrade,
        "{} {}",
        state.notices.latest.summary, state.notices.latest.detail
    );
    assert_eq!(
        load_project(path).unwrap().schema_version,
        PROJECT_SCHEMA_VERSION
    );
}

fn save_as(current: &Path) {
    let s = &mut AppState::default();
    state_from_snapshot(load_project(current).unwrap(), s, current).unwrap();
    s.isotope_entries[0] = entry(73, 181, "Ta-181");
    let target = current.with_file_name("other.nrd.h5");
    std::fs::copy(current, &target).unwrap();
    let original = std::fs::read(&target).unwrap();
    for name in ["other", "other.h5", "other.hdf5"] {
        let typed = current.with_file_name(name);
        assert!(!typed.exists());
        s.file_dialogs.inject(
            crate::file_dialog::DialogIntent::SaveProjectAs {
                mode: SaveDataMode::Embedded,
            },
            typed.clone(),
        );
        crate::file_dialog::dispatch_results(s);
        crate::jobs::wait(s);
        assert!(
            std::fs::read(&target).unwrap() == original,
            "overwrote {name}"
        );
        assert!(!typed.exists());
        assert_eq!(s.project_file_path.as_deref(), Some(current));
        let Some(crate::edits::Confirm::Replace(message, _)) = s.confirm.take() else {
            panic!("missing replacement prompt");
        };
        assert!(message.contains(target.to_str().unwrap()) && message.contains("exists"));
    }
    execute_save(s, &target, SaveDataMode::Embedded, false);
    crate::jobs::wait(s);
    assert!(std::fs::read(&target).unwrap() == original);
    assert!(s.notices.latest.detail.contains(target.to_str().unwrap()));
    on_save_project_picked(s, current.with_file_name("other"), SaveDataMode::Embedded);
    let Some(crate::edits::Confirm::Replace(_, replace)) = s.confirm.take() else {
        panic!("missing replacement prompt");
    };
    replace(s);
    crate::jobs::wait(s);
    let saved = load_project(&target).unwrap();
    assert_eq!(saved.isotope_a, [181]);
    assert!(saved.sample_data.is_some());
    assert_eq!(s.project_file_path.as_ref(), Some(&target));

    let new = current.with_file_name("new");
    on_save_project_picked(s, new.clone(), SaveDataMode::Linked);
    crate::jobs::wait(s);
    assert!(s.confirm.is_none());
    let new = new.with_extension("nrd.h5");
    assert_eq!(load_project(&new).unwrap().data_mode, "linked");
    assert_eq!(s.project_file_path.as_ref(), Some(&new));
    on_save_project_picked(s, new.clone(), SaveDataMode::Embedded);
    crate::jobs::wait(s);
    assert!(s.confirm.is_none());
    assert_eq!(load_project(&new).unwrap().data_mode, "embedded");
}

pub(super) fn map_recovery(project: &mut ProjectSnapshot, path: &Path) {
    use egui_kittest::{Harness, kittest::Queryable};
    use nereids_analysis::{counts_by_status, pixel_status};
    let detail = "First start — iteration limit. Second start — iteration limit.";
    let mut labels = vec![];
    for failed in [false, true] {
        let map = Arc::make_mut(project.reports.map.as_mut().unwrap());
        map.held_bound_parameters = vec!["normalization coefficient 1".into()];
        map.held_default_bound_parameters = map.held_bound_parameters.clone();
        if failed {
            map.status[[0, 0]] = pixel_status::CONVERGENCE;
            map.status_counts = counts_by_status(&map.status).unwrap();
            map.failure_messages.insert(0, detail.into());
        }
        save_project(path, project).unwrap();
        let mut gui = Harness::builder()
            .with_size([1024., 1200.])
            .build_eframe(|cc| crate::app::NereidsApp::new(&cc.egui_ctx, None));
        gui.state_mut().state.recovery = Some(Box::new(
            recovery::Recovery::read(path, "Mask unavailable".into()).unwrap(),
        ));
        gui.run_steps(2);
        gui.get_by_label("Map report").click_accesskit();
        gui.run_steps(5);
        if failed {
            labels.push(gui.query_by_label_contains("Second start").is_some());
        } else {
            labels.push(
                gui.query_by_label_contains("region fit reached a default limit")
                    .is_some(),
            );
            labels.push(gui.query_by_label_contains("(held from region)").is_some());
        }
    }
    assert_eq!(labels, [true; 3]);
}
