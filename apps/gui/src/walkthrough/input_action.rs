use super::*;
use crate::guided::analyze::{Selection, run};
use crate::state::{AppState, DataType, InputMode, SaveDataMode};
use crate::{jobs, project};
use nereids_io::project::{ProjectSnapshot, SuppliedUnit, sources::Source};
use std::path::Path;

fn write(path: &Path, events: bool, scale: f64, counts: usize) {
    let f = hdf5::File::create(path).unwrap();
    if events {
        let g = f.create_group("entry/neutrons").unwrap();
        let t: Vec<_> = (0..16)
            .flat_map(|i| std::iter::repeat_n((405. + 10. * i as f64) * scale, counts))
            .collect();
        for k in ["x", "y"] {
            g.new_dataset_builder()
                .with_data(&vec![0.; t.len()])
                .create(k)
                .unwrap();
        }
        g.new_dataset_builder()
            .with_data(&t)
            .create("event_time_offset")
            .unwrap();
    } else {
        let g = f.create_group("entry/histogram").unwrap();
        g.new_dataset::<f64>()
            .shape([1, 1, 1, 16])
            .create("counts")
            .unwrap()
            .write_raw(&[counts as f64; 16])
            .unwrap();
        let edges: Vec<_> = (0..=16).map(|i| (400. + i as f64 * 10.) * scale).collect();
        g.new_dataset_builder()
            .with_data(&edges)
            .create("time_of_flight")
            .unwrap();
    }
}

fn save(s: &AppState, file: &Path) -> ProjectSnapshot {
    let mut copy = jobs::snapshot(s)();
    project::on_save_project_picked(&mut copy, file.into(), SaveDataMode::Embedded);
    jobs::wait(&mut copy);
    nereids_analysis::load_project(file)
        .unwrap_or_else(|e| panic!("{e}: {}", copy.notices.latest.detail))
}

fn fitted(root: &Path, events: bool) -> Gui {
    let mut g = start();
    let s = &mut g.state_mut().state;
    let fixture = copy_fixture(root, "single-pixel.h5");
    project::load_project_from_path(s, &fixture);
    jobs::wait(s);
    s.sample_path = None;
    s.open_beam_path = None;
    s.spectrum_path = None;
    s.sources = Default::default();
    s.input_mode = if events {
        s.event_height = 1;
        s.event_width = 1;
        s.event_n_bins = Some(16.);
        s.event_tof_min_us = Some(400.);
        s.event_tof_max_us = Some(560.);
        s.applied_event_params = s.draft_binning();
        s.applied_window_entered = true;
        s.data_type = Some(DataType::Events);
        InputMode::Hdf5Event
    } else {
        InputMode::Hdf5Histogram
    };
    for (i, (name, unit, scale, n)) in [("sample.h5", "µs", 1., 50), ("beam.h5", "ns", 1000., 100)]
        .into_iter()
        .enumerate()
    {
        let p = root.join(name);
        write(&p, events, scale, n);
        if i == 0 {
            s.hdf5_path = Some(p.clone());
            Source::record(&mut s.sources.sample, &p, Ok(())).unwrap();
        } else {
            s.hdf5_ob_path = Some(p.clone());
            Source::record(&mut s.sources.beam, &p, Ok(())).unwrap();
        }
        s.units.answers[i] = Some(SuppliedUnit {
            sha256: SuppliedUnit::fingerprint(&p),
            path: p,
            unit: unit.into(),
            events,
        });
    }
    s.set_counts_charge_ratio_override(Some(1.));
    s.transmission_settings.instrument =
        Some(nereids_analysis::TransmissionInstrument::NoBroadening);
    s.counts_settings.instrument = s.transmission_settings.instrument.clone();
    s.selected_pixel = Some((0, 0));
    crate::guided::normalize::normalize_data(s);
    for choice in [Selection::Pixel, Selection::Map] {
        run(s, choice);
        jobs::wait(s);
    }
    let original = root.join("fit.nrd.h5");
    let fit = save(s, &original);
    assert!(
        fit.reports.map.is_some() && fit.reports.fit.is_some(),
        "{}",
        s.notices.latest.detail
    );
    let mut gui = start();
    pick(&mut gui, "Open project", &original);
    step(&mut gui, GuidedStep::Load);
    gui
}

fn equal(a: &ProjectSnapshot, b: &ProjectSnapshot) {
    macro_rules! check {
        ($($key:ident),*) => { $(assert_eq!(a.$key, b.$key, stringify!($key));)* };
    }
    check!(
        hdf5_path,
        hdf5_ob_path,
        input_mode,
        fit_input,
        spectrum_kind,
        spectrum_unit,
        sample_data,
        open_beam_data,
        normalized,
        normalized_uncertainty,
        energies,
        measured_edges_us,
        spectrum_values,
        flight_path_m,
        delay_us,
        offset_subtracted,
        proton_charge_sample,
        proton_charge_ob,
        event_n_bins,
        event_height,
        event_width,
        event_tof_min_us,
        event_tof_max_us,
        dead_pixels,
        detected_dead_pixels,
        density_maps,
        converged_map
    );
    let records = |s: &ProjectSnapshot| {
        serde_json::to_value((
            &s.supplied_units,
            &s.sources,
            &s.reports.inputs,
            &s.reports.fit,
            &s.reports.map,
        ))
        .unwrap()
    };
    assert_eq!(records(a), records(b));
}

#[test]
#[ignore = "slow: round trips fitted input pairs through embedded projects"]
fn cancelled_inputs() {
    for events in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let mut g = fitted(root, events);
        let sample = root.join("sample.h5");
        let beam = root.join("beam.h5");
        let before = save(&g.state().state, &root.join("before.nrd.h5"));
        assert!(
            before.normalized.is_some()
                && before.reports.map.is_some()
                && before.reports.fit.is_some()
        );
        assert_eq!(before.supplied_units[0].as_ref().unwrap().unit, "µs");
        let check = |g: &Gui, name: &str| {
            let s = &g.state().state;
            assert!(
                s.normalized.is_some()
                    && s.pixel_fit_result.is_some()
                    && s.spatial_result.is_some()
            );
            assert!(s.pending_input.is_none() && !s.units.asking());
            assert_eq!(
                serde_json::to_value(&s.units.answers).unwrap(),
                serde_json::to_value(&before.supplied_units).unwrap()
            );
            equal(&before, &save(s, &root.join(format!("{name}.nrd.h5"))));
        };
        write(&beam, events, 1000., 101);
        if events {
            press(&mut g, "Sample unit: µs (entered) · Change");
            press(&mut g, "Replace");
            press(&mut g, "µs");
            g.get_by_label_contains("Open beam time units are missing");
            press(&mut g, "Cancel");
            check(&g, "change");
        }
        write(&sample, events, 1000., 51);
        let begin = |g: &mut Gui| {
            if events {
                let s = &mut g.state_mut().state;
                jobs::start(
                    s,
                    crate::notice::Operation::Events,
                    crate::guided::bin::histogram_events,
                );
                jobs::wait(s);
                g.run_steps(3);
            } else {
                dispatch(g, Role::Button, "Reload files");
                dispatch(g, Role::Button, "Replace");
            }
        };
        for second in [false, true] {
            begin(&mut g);
            g.get_by_label_contains("Sample time units are missing");
            if second {
                press(&mut g, "ns");
                g.get_by_label_contains("Open beam time units are missing");
            }
            press(&mut g, "Cancel");
            check(&g, if second { "second" } else { "first" });
        }
        for is_beam in [true, false] {
            if events && !is_beam {
                continue;
            }
            use crate::file_dialog::{DialogIntent, dispatch_results};
            let s = &mut g.state_mut().state;
            let intent = if is_beam {
                DialogIntent::Hdf5OpenBeam {
                    event_params: s.active_binning(),
                }
            } else {
                DialogIntent::OpenData
            };
            s.file_dialogs.inject(
                intent,
                if is_beam {
                    beam.clone()
                } else {
                    sample.clone()
                },
            );
            dispatch_results(s);
            g.run_steps(3);
            press(&mut g, "Replace");
            press(&mut g, "Cancel");
            check(&g, if is_beam { "beam" } else { "sample" });
        }

        begin(&mut g);
        press(&mut g, "ns");
        dispatch(&mut g, Role::Button, "µs");
        assert!(g.state().state.load_error);
        dispatch(&mut g, Role::Button, "Cancel");
        check(&g, "failed");
        begin(&mut g);
        dispatch(&mut g, Role::Button, "ns");
        dispatch(&mut g, Role::Button, "ns");
        let s = &g.state().state;
        assert_eq!(
            s.sample_data.as_ref().unwrap().sum(),
            51. * 16.,
            "{}",
            s.notices.latest.detail
        );
        assert_eq!(s.open_beam_data.as_ref().unwrap().sum(), 101. * 16.);
        assert!(s.normalized.is_none() && !s.has_results());
        assert!(s.units.answers.iter().all(|a| {
            a.as_ref()
                .is_some_and(|u| u.unit == "ns" && u.matches_file())
        }));
    }
}
#[test]
#[ignore = "slow: opens and fits both input kinds with distinct panel settings"]
fn open_uses_destination_panel() {
    use crate::state::FitInput::{NormalizedTransmission as T, RawCounts as C};
    use nereids_analysis::FitPath::{Counts, Transmission};
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    let mut g = fitted(dir, false);
    let s = &mut g.state_mut().state;
    let path = dir.join("signal.tif");
    {
        let mut file =
            tiff::encoder::TiffEncoder::new(std::fs::File::create(&path).unwrap()).unwrap();
        for _ in 0..16 {
            file.write_image::<tiff::encoder::colortype::Gray32Float>(1, 1, &[0.5])
                .unwrap();
        }
    }
    let axis = dir.join("time.txt");
    std::fs::write(
        &axis,
        (0..=16)
            .map(|i| format!("{}\n", 400 + 10 * i))
            .collect::<String>(),
    )
    .unwrap();
    let geometry = s.geometry;
    s.transmission_settings.spectrum.groups = s.counts_settings.spectrum.groups.clone();
    let settings = |s: &AppState| {
        [Counts, Transmission].map(|p| crate::panel_settings::settings(s, p).unwrap())
    };
    for values in [[412.5, 500.], [500., 412.5]] {
        s.set_fit_input(C);
        s.temperature_k = Some(values[0]);
        s.fit_temperature = false;
        s.counts_max_iterations = 135;
        s.fit_energy_range = Some((0.01, 1000.));
        s.set_fit_input(T);
        s.temperature_k = Some(values[1]);
        s.fit_temperature = false;
        s.fit_energy_range = Some((0.02, 1500.));
        s.transmission_settings.max_iterations = 143;
        crate::panel_settings::capture(s);
        let expected = settings(s);
        for (i, input) in [C, T].into_iter().enumerate() {
            let counts = i == 0;
            let source = if counts {
                dir.join("sample.h5")
            } else {
                path.clone()
            };
            s.kind_override = Some(if counts {
                InputMode::Hdf5Histogram
            } else {
                InputMode::TransmissionTiff
            });
            jobs::start(s, crate::notice::Operation::Nexus, move |w| {
                crate::guided::load::recognize(w, source)
            });
            jobs::wait(s);
            assert_eq!(s.fit_input, input);
            if counts {
                let beam = dir.join("beam.h5");
                jobs::start(s, crate::notice::Operation::Beam, move |w| {
                    crate::guided::load::on_hdf5_ob_picked(w, beam, None)
                });
                jobs::wait(s);
                s.set_counts_charge_ratio_override(Some(1.));
            } else {
                s.select_spectrum(axis.clone());
                crate::guided::load::tiff::confirm_format(
                    s,
                    nereids_io::spectrum::SpectrumFormat::AxisValues,
                );
                jobs::wait(s);
                s.unweighted = true;
            }
            s.geometry = geometry;
            s.selected_pixel = Some((0, 0));
            crate::guided::normalize::prepare_transmission(s);
            assert!(s.normalized.is_some(), "{}", s.notices.latest.detail);
            run(s, Selection::Pixel);
            jobs::wait(s);
            let report = s
                .pixel_fit_result
                .as_ref()
                .unwrap_or_else(|| panic!("{}", s.notices.latest.detail))
                .report
                .as_ref()
                .unwrap();
            let used = &report.provenance.settings;
            assert_eq!(used.spectrum.temperature.unwrap().start(), values[i]);
            assert_eq!(s.temperature_k, Some(values[i]));
            assert_eq!(used, &expected[i]);
            assert_eq!(settings(s), expected);
        }
    }
}
#[test]
#[ignore = "slow: reopens a histogram from both resumed panels"]
fn open_after_resume() {
    use crate::state::{FitInput::*, SessionCache, resume_session};
    let tmp = tempfile::tempdir().unwrap();
    let mut g = fitted(tmp.path(), false);
    let s = &mut g.state_mut().state;
    s.temperature_k = Some(412.5);
    s.set_fit_input(NormalizedTransmission);
    s.temperature_k = Some(500.);
    let saved = SessionCache::from_state(s).unwrap();
    for panel in [RawCounts, NormalizedTransmission] {
        let mut restored = resume_session(&saved);
        restored.set_fit_input(panel);
        crate::guided::load::recognize(&mut restored, tmp.path().join("sample.h5"));
        assert_eq!(restored.temperature_k, Some(412.5));
        restored.set_fit_input(NormalizedTransmission);
        assert_eq!(restored.temperature_k, Some(500.));
    }
}

#[test]
#[ignore = "slow: round trips a held panel through a file replacement"]
fn open_held_temperature() {
    use crate::state::{FitInput::*, SessionCache, resume_session};
    let tmp = tempfile::tempdir().unwrap();
    let mut g = fitted(tmp.path(), false);
    let s = &mut g.state_mut().state;
    s.temperature_k = None;
    s.unconfirmed.temperatures[1] = Some(296.);
    s.set_fit_input(NormalizedTransmission);
    s.temperature_k = Some(500.);
    crate::guided::load::recognize(s, tmp.path().join("sample.h5"));
    let mut restored = resume_session(&SessionCache::from_state(s).unwrap());
    assert_eq!(restored.temperature_k, None);
    assert_eq!(restored.unconfirmed.temperatures[1], Some(296.));
    restored.set_fit_input(NormalizedTransmission);
    assert_eq!(restored.temperature_k, Some(500.));
    restored.set_fit_input(RawCounts);
    restored.temperature_k = Some(412.5);
    assert_eq!(restored.unconfirmed_inputs().temperatures[1], None);
}

#[test]
#[ignore = "slow: fits changed tabulated pulses through background jobs and project files"]
fn refit_identity() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let mut gui = fitted(root, false);
    let s = &mut gui.state_mut().state;
    let path = root.join("pulse.txt");
    let write = |v| {
        std::fs::write(
            &path,
            format!("header\n---\n100 0\n0 1\n0.01 {v}\n0.02 1\n"),
        )
        .unwrap();
        Source::baseline(&path).unwrap()
    };
    let a = write(1);
    s.resolution_enabled = true;
    s.counts_settings.instrument = None;
    s.transmission_settings.instrument = None;
    assert!(crate::widgets::design::apply_resolution_file(
        &mut s.resolution_mode,
        path.clone(),
        25.
    ));
    if let crate::state::ResolutionMode::Tabulated {
        data: Some(tab), ..
    } = &mut s.resolution_mode
    {
        std::sync::Arc::make_mut(tab).coverage =
            nereids_physics::resolution::KernelCoverage::nearest();
    }
    let fit = |state: &mut AppState, selection| {
        state.selected_pixel = Some((0, 0));
        run(state, selection);
        jobs::wait(state);
        assert!(
            !state.notices.latest.detail.contains("failed"),
            "{}",
            state.notices.latest.detail
        );
    };
    fit(s, Selection::Pixel);
    fit(s, Selection::Map);
    let original = root.join("original.nrd.h5");
    let saved = save(s, &original);
    assert!(saved.sources.pulse.as_ref().unwrap().same_files(&a));
    let b = write(2);
    let open = |file: &Path| {
        let mut state = AppState::default();
        project::load_project_from_path(&mut state, file);
        jobs::wait(&mut state);
        assert!(state.has_results(), "{}", state.notices.latest.detail);
        state
    };
    let mut other = open(&original);
    other.rois = vec![crate::state::RoiSelection {
        y_start: 0,
        y_end: 1,
        x_start: 0,
        x_end: 1,
    }];
    fit(&mut other, Selection::Region);
    let region = save(&other, &root.join("region.nrd.h5"));
    assert!(region.sources.fit_pulse.unwrap().same_files(&b));
    assert_eq!(
        region.reports.fit.unwrap().provenance.settings.path,
        nereids_analysis::FitPath::Counts
    );
    let _restore = crate::startup::supplied_transmission(&mut other);
    fit(&mut other, Selection::Region);
    fit(&mut other, Selection::Map);
    let transmission = save(&other, &root.join("transmission.nrd.h5"));
    assert!(transmission.sources.map_pulse.unwrap().same_files(&b));
    let fit_record = transmission.reports.fit.unwrap();
    assert_eq!(
        fit_record.provenance.settings.path,
        nereids_analysis::FitPath::Transmission
    );
    assert!(matches!(
        fit_record.selection,
        nereids_analysis::Selection::Region(_)
    ));
    other.reference.temperature_k = Some(300.);
    other.reference_groups = crate::panel_settings::transmission(&other).spectrum.groups;
    other.reference.densities = vec![Some(0.4)];
    other.transmission_settings.spectrum.calibrate_time_zero = true;
    crate::guided::analyze::calibrate_reference(&mut other);
    jobs::wait(&mut other);
    assert!(
        other.calibration.is_some(),
        "{}",
        other.notices.latest.detail
    );
    let calibrated = save(&other, &root.join("calibrated.nrd.h5"));
    assert!(
        calibrated
            .sources
            .reference
            .as_ref()
            .unwrap()
            .pulse
            .as_ref()
            .unwrap()
            .same_files(&b)
    );
    assert!(calibrated.reports.calibration.unwrap().provenance.is_some());
    assert!(
        calibrated
            .calibration
            .unwrap()
            .bounds
            .iter()
            .flatten()
            .any(|v| v == "Undetermined")
    );
    let mut t = open(&original);
    let no_refit = save(&t, &root.join("no-refit.nrd.h5"));
    assert!(no_refit.sources.fit_pulse.unwrap().same_files(&a));
    assert!(no_refit.sources.map_pulse.unwrap().same_files(&a));
    fit(&mut t, Selection::Pixel);
    let pixel = save(&t, &root.join("pixel.nrd.h5"));
    assert!(
        pixel.sources.fit_pulse.unwrap().same_files(&b),
        "{}",
        t.notices.latest.detail
    );
    assert!(pixel.sources.map_pulse.unwrap().same_files(&a));
    fit(&mut t, Selection::Map);
    let result = root.join("both.nrd.h5");
    let both = save(&t, &result);
    assert!(both.sources.map_pulse.unwrap().same_files(&b));
    assert!(
        !open(&result)
            .notices
            .latest
            .detail
            .contains("Source changed")
    );
    write(1);
    assert!(
        open(&result)
            .notices
            .latest
            .detail
            .contains("Source changed")
    );
}
