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
