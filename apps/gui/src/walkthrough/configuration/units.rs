use super::*;

pub(in crate::walkthrough) fn event_units() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, factor: f64| {
        let path = dir.path().join(name);
        let file = hdf5::File::create(&path).unwrap();
        let group = file.create_group("entry/neutrons").unwrap();
        for (name, values) in [
            (
                "event_time_offset",
                [405. * factor, 415. * factor, 425. * factor],
            ),
            ("x", [0.; 3]),
            ("y", [0.; 3]),
        ] {
            group
                .new_dataset_builder()
                .with_data(&values)
                .create(name)
                .unwrap();
        }
        path
    };
    let sample = write("sample.h5", 1.);
    let beam = write("beam.h5", 1000.);
    let mut gui = start();
    pick(&mut gui, "Open data", &sample);
    let s = &mut gui.state_mut().state;
    s.event_height = 1;
    s.event_width = 1;
    bin_window(&mut gui);
    press(&mut gui, "Bin events");
    press(&mut gui, "µs");
    feedback::pick_path(&mut gui, "Choose open beam", &sample);
    dispatch(&mut gui, Role::Button, "ns");
    let state = &gui.state().state;
    assert!(state.open_beam_data.is_none());
    assert!(state.notices.latest.summary.contains("No open-beam events"));
    let detail = &state.notices.latest.detail;
    assert!(
        detail.contains("Open beam time unit: ns, 0/3 events kept"),
        "{detail}"
    );
    assert!(
        detail.contains("Sample time unit: µs, 3/3 events kept"),
        "{detail}"
    );
    dispatch(&mut gui, Role::Button, "Cancel");
    feedback::pick_path(&mut gui, "Choose open beam", &beam);
    dispatch(&mut gui, Role::Button, "Cancel");
    feedback::pick_path(&mut gui, "Choose open beam", &beam);
    press(&mut gui, "ns");
    let validate = |s: &crate::state::AppState| {
        assert_eq!(s.sample_data.as_ref().unwrap().sum(), 3.);
        assert_eq!(s.open_beam_data.as_ref().unwrap().sum(), 3.);
        assert!(!s.load_error);
    };
    gui.get_by_label_contains("Open beam time unit: ns, 3/3 events kept");
    gui.get_by_label_contains("Sample time unit: µs, 3/3 events kept");
    gui.get_by_label_contains("The sample and beam use different time units");
    let state = &gui.state().state;
    validate(state);
    for (name, unit) in [("sample.h5", "µs"), ("beam.h5", "ns")] {
        assert!(
            state
                .provenance_log
                .iter()
                .any(|e| e.message.contains(name) && e.message.contains(unit))
        );
    }
    let saved = crate::state::SessionCache::from_state(state).unwrap();
    let mut resumed = crate::state::resume_session(&saved);
    crate::guided::load::recognize(&mut resumed, sample.clone());
    resumed.hdf5_ob_path = Some(beam.clone());
    resumed.event_height = 1;
    resumed.event_width = 1;
    resumed.event_n_bins = Some(16.);
    resumed.event_tof_min_us = Some(400.);
    resumed.event_tof_max_us = Some(560.);
    crate::guided::bin::histogram_events(&mut resumed);
    validate(&resumed);
    let project = dir.path().join("linked.nrd.h5");
    nereids_io::project::save_project(&project, &crate::project::snapshot_from_state(state))
        .unwrap();
    let mut opened = start();
    pick(&mut opened, "Open project", &project);
    let restored = &mut opened.state_mut().state;
    crate::guided::bin::histogram_events(restored);
    validate(restored);
    restored.event_tof_min_us = Some(10.);
    restored.event_tof_max_us = Some(40.);
    restored.sample_data = None;
    crate::guided::bin::histogram_events(restored);
    assert!(
        restored.sample_data.is_none(),
        "{}",
        restored.notices.latest.summary
    );
    assert!(restored.notices.latest.summary.contains("No sample events"));

    let entry = hdf5::File::open_rw(&sample)
        .unwrap()
        .group("entry")
        .unwrap();
    entry
        .new_attr::<f64>()
        .create("tof_offset_ns")
        .unwrap()
        .write_scalar(&2000.)
        .unwrap();
    drop(entry);
    resumed.geometry.time_zero_us = None;
    resumed.hdf5_ob_path = None;
    crate::guided::bin::histogram_events(&mut resumed);
    crate::guided::load::units::confirm_sample(&mut resumed);
    assert_eq!(resumed.offset_subtracted, Some(true));
    assert_eq!(resumed.geometry.time_zero_us, Some(0.));
    gui.get_by_label_contains("Sample unit: µs")
        .click_accesskit();
    gui.run_steps(3);
    press(&mut gui, "Replace");
    gui.get_by_label("Entered unit: µs");
    press(&mut gui, "Cancel");
    validate(&gui.state().state);
    let state = &mut gui.state_mut().state;
    let params = state.active_binning().unwrap();
    crate::jobs::start(state, crate::notice::Operation::Beam, move |s| {
        crate::guided::load::on_hdf5_ob_picked(s, sample.clone(), Some(&params));
    });
    feedback::settle(&mut gui);
    press(&mut gui, "Cancel");
    validate(&gui.state().state);
    assert_eq!(gui.state().state.hdf5_ob_path.as_ref(), Some(&beam));
    step(&mut gui, GuidedStep::Configure);
    let s = &mut gui.state_mut().state;
    s.geometry.time_zero_us = Some(0.);
    s.file_geometry.time_zero_us = Some(0.);
    s.offset_subtracted = None;
    gui.run_steps(3);
    gui.get_by_label("saved value");
    gui.state_mut().state.offset_subtracted = Some(true);
    gui.run_steps(3);
    gui.get_by_label("file offset subtracted");
    number(&mut gui, "Time origin", 3.);
    assert_eq!(gui.state().state.offset_subtracted, Some(false));
    let other = write("other.h5", 1.);
    let state = &mut gui.state_mut().state;
    state.hdf5_path = Some(other);
    state.sample_data = None;
    crate::guided::bin::histogram_events(state);
    assert!(state.sample_data.is_none());

    let sample = dir.path().join("sample.h5");
    resumed.hdf5_ob_path = Some(beam.clone());
    hdf5::File::open_rw(&beam)
        .unwrap()
        .group("entry")
        .unwrap()
        .new_attr::<f64>()
        .create("tof_offset_ns")
        .unwrap()
        .write_scalar(&2000.)
        .unwrap();
    for (file, unit) in [(&sample, "us"), (&beam, "ns")] {
        let f = hdf5::File::open_rw(file).unwrap();
        f.dataset("entry/neutrons/event_time_offset")
            .unwrap()
            .new_attr::<hdf5::types::VarLenUnicode>()
            .create("units")
            .unwrap()
            .write_scalar(&unit.parse::<hdf5::types::VarLenUnicode>().unwrap())
            .unwrap();
    }
    for answer in resumed.units.answers.iter_mut().flatten() {
        answer.unit = "ms".into();
        answer.sha256 = nereids_io::project::SuppliedUnit::fingerprint(&answer.path);
    }
    resumed.sample_data = None;
    resumed.open_beam_data = None;
    crate::guided::bin::histogram_events(&mut resumed);
    validate(&resumed);
    assert!(resumed.units.answers.iter().all(Option::is_none));
    let params = resumed.active_binning().unwrap();
    assert!(nereids_io::nexus::load_nexus_events_with_unit(&sample, &params, Some("ms")).is_err());
    for (file, scale) in [(&sample, 1.), (&beam, 1000.)] {
        hdf5::File::open_rw(file)
            .unwrap()
            .dataset("entry/neutrons/event_time_offset")
            .unwrap()
            .write_raw(&[3. * scale, 4. * scale, 5. * scale])
            .unwrap();
    }
    resumed.event_tof_max_us = Some(8.);
    resumed.geometry.time_zero_us = Some(-1.);
    resumed.event_tof_min_us = Some(2.);
    resumed.sample_data = None;
    resumed.open_beam_data = None;
    crate::guided::bin::histogram_events(&mut resumed);
    validate(&resumed);
    assert_eq!(resumed.axis.values[0], 0.);
    assert_eq!(resumed.geometry.time_zero_us, Some(-1.));
}

pub(super) fn interrupt_beam(gui: &mut Gui) {
    let temp = tempfile::tempdir().unwrap();
    let tiff = temp.path().join("sample.tif");
    std::fs::write(&tiff, []).unwrap();
    pick(gui, "Choose sample", &tiff);
    press(gui, "Replace");
    gui.get_by_label("Sample counts");
    press(gui, "Cancel");
    gui.get_by_label("Open beam has 2 rotation angles. Indices start at 0.");
}
pub(super) fn invalid_start(gui: &mut Gui) {
    for (start, origin) in [(1., -1.), (-1., -4.), (2., 0.)] {
        gui.state_mut().state.event_tof_min_us = Some(start);
        gui.state_mut().state.geometry.time_zero_us = Some(origin);
        gui.run_steps(3);
        assert!(
            gui.get_by_label("Bin events")
                .accesskit_node()
                .is_disabled()
        );
    }
    number(gui, "Time origin", -1.);
    assert!(
        !gui.get_by_label("Bin events")
            .accesskit_node()
            .is_disabled()
    );
    assert_eq!(gui.state().state.event_tof_min_us, Some(2.));
}

pub(super) fn unlabelled_angles(path: &std::path::Path) {
    let group = hdf5::File::create(path)
        .unwrap()
        .create_group("entry/histogram")
        .unwrap();
    group
        .new_dataset::<f64>()
        .shape([2, 2, 2, 2])
        .create("counts")
        .unwrap()
        .write_raw(&[
            10., 11., 10., 10., 10., 10., 10., 10., 9., 12., 20., 20., 20., 20., 20., 20.,
        ])
        .unwrap();
    group
        .new_dataset_builder()
        .with_data(&[1., 3., 9.])
        .create("time_of_flight")
        .unwrap();
}

pub(super) fn first_beam(sample: &std::path::Path, beam: &std::path::Path) {
    for labelled in [false, true] {
        if labelled {
            hdf5::File::open_rw(beam)
                .unwrap()
                .dataset("entry/histogram/time_of_flight")
                .unwrap()
                .new_attr::<hdf5::types::VarLenUnicode>()
                .create("units")
                .unwrap()
                .write_scalar(&"us".parse::<hdf5::types::VarLenUnicode>().unwrap())
                .unwrap();
        }
        let mut g = start();
        pick(&mut g, "Open data", sample);
        press(&mut g, "Sum all angles");
        pick(&mut g, "Choose open beam", beam);
        if !labelled {
            press(&mut g, "Sum all angles");
            press(&mut g, "Cancel");
            assert!(g.state().state.angles.prompt.is_none());
            assert!(g.state().state.open_beam_data.is_none());
            pick(&mut g, "Choose open beam", beam);
            press(&mut g, "Sum all angles");
            press(&mut g, "µs");
        } else {
            number(&mut g, "Angle index", 1.);
            press(&mut g, "Use this angle");
        }
        let s = &g.state().state;
        assert!(s.angles.prompt.is_none() && !s.units.asking());
        assert_eq!(
            s.open_beam_data.as_ref().unwrap().sum(),
            if labelled { 141. } else { 222. }
        );
    }
    unlabelled_angles(beam);
}
