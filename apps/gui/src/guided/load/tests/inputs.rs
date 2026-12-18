use super::*;
use crate::jobs::{start, wait};
use crate::notice::Operation;
use std::path::Path;

fn pick(s: &mut AppState, path: &Path, beam: bool) {
    let intent = if beam {
        DialogIntent::Hdf5OpenBeam {
            event_params: s.active_binning(),
        }
    } else {
        DialogIntent::OpenData
    };
    s.file_dialogs.inject(intent, path.into());
    crate::file_dialog::dispatch_results(s);
    if let Some(crate::edits::Confirm::Replace(_, replace)) = s.confirm.take() {
        replace(s);
    }
    wait(s);
}

fn histogram(path: &Path, distance: f64, offset: f64) {
    let g = hdf5::File::create(path)
        .unwrap()
        .create_group("entry")
        .unwrap();
    for (key, value) in [("flight_path_m", distance), ("tof_offset_ns", offset)] {
        g.new_attr::<f64>()
            .create(key)
            .unwrap()
            .write_scalar(&value)
            .unwrap();
    }
    let h = g.create_group("histogram").unwrap();
    h.new_dataset::<f64>()
        .shape([1, 1, 1, 2])
        .create("counts")
        .unwrap()
        .write_raw(&[5., 4.])
        .unwrap();
    labelled(&h, "time_of_flight", &[701., 721., 741.]);
}

fn labelled(group: &hdf5::Group, name: &str, times: &[f64]) {
    let ds = group
        .new_dataset_builder()
        .with_data(times)
        .create(name)
        .unwrap();
    ds.new_attr::<hdf5::types::VarLenUnicode>()
        .create("units")
        .unwrap()
        .write_scalar(&"us".parse::<hdf5::types::VarLenUnicode>().unwrap())
        .unwrap();
}

fn events(path: &Path) {
    let g = hdf5::File::create(path)
        .unwrap()
        .create_group("entry/neutrons")
        .unwrap();
    g.new_dataset_builder()
        .with_data(&[0., 2., 2., 2., 3., 0., 0.])
        .create("x")
        .unwrap();
    g.new_dataset_builder()
        .with_data(&[0.; 7])
        .create("y")
        .unwrap();
    labelled(&g, "event_time_offset", &[2., 4., 5., 6., 7., 8., 8.]);
}

pub(super) fn compare(root: &Path) {
    orders(root);
    let p = root.join("offset.h5");
    events(&p);
    hdf5::File::open_rw(&p)
        .unwrap()
        .group("entry")
        .unwrap()
        .new_attr::<f64>()
        .create("tof_offset_ns")
        .unwrap()
        .write_scalar(&2000.)
        .unwrap();
    let mut state = AppState::default();
    pick(&mut state, &p, false);
    events(&p);
    state.event_tof_min_us = Some(2.);
    state.event_tof_max_us = Some(8.);
    state.event_n_bins = Some(2.);
    state.geometry.time_zero_us = Some(0.);
    start(
        &mut state,
        Operation::Events,
        crate::guided::bin::histogram_events,
    );
    wait(&mut state);
    assert_eq!(state.axis.values, [2., 5., 8.]);
    assert_eq!(state.nexus_metadata.unwrap().tof_offset_ns, None);
    let file = root.join("flight.h5");
    for offset in [1000., 2000.] {
        histogram(&file, 25., 1000.);
        let mut s = AppState::default();
        pick(&mut s, &file, false);
        pick(&mut s, &file, true);
        s.proton_charge_sample = Some(6.);
        s.proton_charge_ob = Some(3.);
        assert_eq!(s.geometry.flight_path_m, Some(25.));
        histogram(&file, 30., offset);
        start(&mut s, Operation::Tiff, tiff::reload);
        wait(&mut s);
        let mut fresh = AppState::default();
        pick(&mut fresh, &file, false);
        pick(&mut fresh, &file, true);
        assert_eq!(
            s.axis.values,
            [701., 721., 741.].map(|t| t - offset / 1000.)
        );
        assert_eq!(s.axis, fresh.axis);
        assert_eq!(s.geometry, fresh.geometry);
        assert_eq!(s.geometry.flight_path_m, Some(30.));
        assert_eq!(s.file_geometry, fresh.file_geometry);
        assert_eq!(
            crate::guided::normalize::compute_energies(&s, 2).unwrap(),
            crate::guided::normalize::compute_energies(&fresh, 2).unwrap()
        );
        assert!(s.exposure().is_err());
        if offset == 1000. {
            continue;
        }
        let event = root.join("positions.h5");
        events(&event);
        for mut state in [s, AppState::default()] {
            pick(&mut state, &event, false);
            state.event_n_bins = Some(2.);
            state.event_tof_min_us = Some(2.);
            state.event_tof_max_us = Some(8.);
            state.geometry.time_zero_us = Some(-1.);
            start(
                &mut state,
                Operation::Events,
                crate::guided::bin::histogram_events,
            );
            wait(&mut state);
            let data = state.sample_data.unwrap();
            assert_eq!(data.dim(), (2, 512, 512));
            assert_eq!(data.sum(), 5.);
        }
    }
}

fn stack(path: &Path, value: u32) {
    let mut stack = tiff_encoder::TiffEncoder::new(std::fs::File::create(path).unwrap()).unwrap();
    for _ in 0..2 {
        stack
            .write_image::<tiff_encoder::colortype::Gray32>(1, 1, &[value])
            .unwrap();
    }
}

use ::tiff::encoder as tiff_encoder;
use InputMode::*;

fn orders(root: &Path) {
    use nereids_io::spectrum::SpectrumFormat;
    let axis = root.join("edges.txt");
    std::fs::write(&axis, "1\n2\n3\n").unwrap();
    for mode in [TiffPair, TransmissionTiff, Hdf5Histogram, Hdf5Event] {
        let tiff = matches!(mode, TiffPair | TransmissionTiff);
        let path = root.join(if tiff { "data.tif" } else { "data.h5" });
        let write = |v| match mode {
            Hdf5Histogram => histogram(&path, v as f64, 1000.),
            Hdf5Event => {
                events(&path);
                hdf5::File::open_rw(&path)
                    .unwrap()
                    .group("entry")
                    .unwrap()
                    .new_attr::<f64>()
                    .create("flight_path_m")
                    .unwrap()
                    .write_scalar(&(v as f64))
                    .unwrap();
            }
            _ => stack(&path, v),
        };
        let bin = |s: &mut AppState| {
            s.event_n_bins = Some(2.);
            s.event_tof_min_us = Some(2.);
            s.event_tof_max_us = Some(8.);
            s.event_width = 4;
            s.event_height = 1;
            start(s, Operation::Events, crate::guided::bin::histogram_events);
            wait(s);
        };
        let load = |s: &mut AppState| {
            s.kind_override = Some(mode);
            pick(s, &path, false);
            if mode == Hdf5Event {
                bin(s);
            }
            if mode == TiffPair {
                s.file_dialogs
                    .inject(DialogIntent::TiffOpenBeam, path.clone());
                crate::file_dialog::dispatch_results(s);
                wait(s);
            } else if mode != TransmissionTiff {
                pick(s, &path, true);
            }
            if tiff {
                s.file_dialogs
                    .inject(DialogIntent::SpectrumFile, axis.clone());
                crate::file_dialog::dispatch_results(s);
                wait(s);
                if let Some((_, unit)) = &mut s.tiff.axis {
                    *unit = Some(nereids_io::spectrum::SpectrumUnit::TofMicroseconds);
                }
                tiff::confirm_format(s, SpectrumFormat::AxisValues);
                wait(s);
            }
            assert!(
                s.sample_data.is_some() && !s.load_error,
                "{:?} {}",
                mode,
                s.notices.latest.detail
            );
        };
        write(30);
        let bytes = std::fs::read(&path).unwrap();
        let mut fresh = AppState::default();
        load(&mut fresh);
        let same = |a: &AppState, b: &AppState| {
            assert_eq!(a.input_mode, b.input_mode);
            assert_eq!(a.sample_data, b.sample_data);
            assert_eq!(a.open_beam_data, b.open_beam_data);
            assert_eq!(a.open_beam_tof_axis, b.open_beam_tof_axis);
            assert_eq!(a.axis, b.axis);
            assert_eq!(a.geometry, b.geometry, "{mode:?}");
            assert_eq!(a.file_geometry, b.file_geometry);
            let path = |s: &AppState| s.nexus_metadata.as_ref().and_then(|m| m.flight_path_m);
            assert_eq!(path(a), path(b));
            assert_eq!(a.dead_pixels, b.dead_pixels);
            assert_eq!(a.applied_event_params, b.applied_event_params);
            assert_eq!(
                serde_json::to_value(&a.sources).unwrap(),
                serde_json::to_value(&b.sources).unwrap()
            );
        };
        for order in ["replace", "reload", "fail", "cancel"] {
            write(25);
            let mut s = AppState::default();
            load(&mut s);
            let original = crate::jobs::snapshot(&s)();
            std::fs::write(&path, &bytes).unwrap();
            match order {
                "reload" if mode == Hdf5Event => bin(&mut s),
                "reload" => {
                    start(&mut s, Operation::Tiff, tiff::reload);
                    wait(&mut s);
                    if s.tiff.choosing() {
                        s.tiff.axis.as_mut().unwrap().1 =
                            Some(nereids_io::spectrum::SpectrumUnit::TofMicroseconds);
                        tiff::confirm_format(&mut s, SpectrumFormat::AxisValues);
                        wait(&mut s);
                    }
                }
                "cancel" => {
                    let p = root.join(format!(
                        "cancel-{mode:?}.{}",
                        if tiff { "tif" } else { "h5" }
                    ));
                    std::fs::write(&p, &bytes).unwrap();
                    start(
                        &mut s,
                        if tiff {
                            Operation::Tiff
                        } else {
                            Operation::Nexus
                        },
                        move |w| recognize(w, p),
                    );
                    assert!(crate::jobs::cancel(&mut s));
                    same(&s, &original);
                    continue;
                }
                _ => {
                    if order == "fail" {
                        s.kind_override = Some(mode);
                        pick(
                            &mut s,
                            &root.join(if tiff { "missing.tif" } else { "missing.h5" }),
                            false,
                        );
                        assert!(s.load_error, "{mode:?} {}", s.notices.latest.detail);
                        same(&s, &original);
                    }
                    load(&mut s);
                }
            }
            same(&s, &fresh);
        }
    }
}
