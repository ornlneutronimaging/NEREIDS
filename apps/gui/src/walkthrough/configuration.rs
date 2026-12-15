use super::*;

pub(super) fn reference_for_failure(gui: &mut Gui) {
    if gui.query_by_label("Calibrate reference pixel").is_none() {
        gui.get_by_label("Calibrate from a reference sample")
            .click_accesskit();
        gui.run_steps(16);
    }
    number(gui, "Reference temperature", 296.);
    for group in gui.state().state.reference_groups.clone() {
        number(gui, &group.name, 0.4);
    }
}

pub(super) fn reference_inputs(gui: &mut Gui) {
    gui.get_by_label("Calibrate from a reference sample")
        .click_accesskit();
    gui.run_steps(12);
    let state = &gui.state().state;
    assert_eq!(state.reference.temperature_k, None);
    assert!(state.reference.densities.iter().all(Option::is_none));
    let name = state.reference_groups[0].name.clone();
    number(gui, "Reference temperature", 305.);
    number(gui, &name, 0.02);
    assert_eq!(gui.state().state.reference.densities[0], Some(0.02));
}

pub(super) fn estimate_labels() {
    use nereids_core::units::EnergyScale;
    use nereids_physics::calibration::{Calibration, CalibrationRole};
    use nereids_physics::resolution::{GaussianParams, Resolution};
    let (mut gui, _dir) = fitted_project();
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    let estimate = std::sync::Arc::make_mut(fit.report.as_mut().unwrap())
        .estimates
        .iter_mut()
        .find(|e| e.name.starts_with("density of "))
        .unwrap();
    estimate.value = -1.9407833702811745e-17;
    estimate.standard_error = Some(0.013061009210389857);
    gui.run_steps(2);
    gui.get_by_label("0.000 ± 0.013");
    let density = crate::quantity::DENSITY;
    assert_eq!(
        density.estimate(1e186, Some(1e170)),
        "(9.9999999999999998 ± 0.0000000000000010) × 10^185"
    );
    for (value, expected) in [(5., "0.0"), (15., "0.2"), (25., "0.2"), (25.01, "0.3")] {
        assert_eq!(
            density.estimate(value, Some(100.)),
            format!("({expected} ± 1.0) × 10^2")
        );
    }
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    fit.report = None;
    fit.densities = vec![0.0006492];
    fit.uncertainties = Some(vec![0.000001733]);
    gui.run_steps(2);
    gui.get_by_label("(6.492 ± 0.017) × 10^-4");

    step(&mut gui, GuidedStep::Configure);
    let mut cal = Calibration::new(
        EnergyScale {
            t0_us: -0.0001,
            flight_path_m: 25.1234,
        },
        Resolution::Gaussian(GaussianParams::new(25.1234, 1., 0., 0.).unwrap()),
    );
    cal.covariance_roles = vec![CalibrationRole::TimeZero, CalibrationRole::FlightPath];
    cal.values = vec![-0.0001, 25.1234];
    cal.active_bounds = vec![None; 2];
    cal.covariance = vec![vec![Some(0.0004), Some(0.)], vec![Some(0.), Some(0.01)]];
    gui.state_mut().state.calibration = Some(cal);
    gui.get_by_label("Calibrate from a reference sample")
        .click_accesskit();
    gui.run_steps(12);
    gui.get_by_label("Time origin: 0.000 ± 0.020 µs");
    gui.get_by_label("Flight path: 25.12 ± 0.10 m");
    if access::matrix() {
        expanded_reference(&mut gui);
    }
}

fn expanded_reference(gui: &mut Gui) {
    use crate::theme::TextSize;
    let ctx = gui.state().state.egui_ctx.clone().unwrap();
    let controls = [
        (Role::Button, "Calibrate from a reference sample"),
        (Role::SpinButton, "Row"),
        (Role::SpinButton, "Column"),
        (Role::ComboBox, "Fit path"),
        (Role::SpinButton, "Reference temperature"),
        (Role::SpinButton, "Fe-56"),
        (Role::CheckBox, "Calibrate time origin"),
        (Role::CheckBox, "Calibrate flight path"),
        (Role::Button, "Calibrate reference pixel"),
        (Role::Button, "Clear reference calibration"),
    ];
    for size in [
        TextSize::Small,
        TextSize::Default,
        TextSize::Large,
        TextSize::Larger,
    ] {
        gui.state_mut().state.display.size = size;
        for dims in [[1440., 1000.], [1440., 900.], [1024., 700.]] {
            gui.set_size(dims.into());
            gui.run_steps(4);
            let page = ctx
                .data(|d| d.get_temp::<egui::Rect>(egui::Id::new("page clip")))
                .unwrap();
            for (role, name) in controls {
                let query = || By::new().role(role).label(name);
                if !page.contains_rect(gui.get(query()).rect()) {
                    gui.get(query()).scroll_to_me();
                    gui.run_steps(3);
                }
                let rect = gui.get(query()).rect();
                let mut bounds = rect;
                if matches!(role, Role::SpinButton | Role::ComboBox) {
                    let layout = ctx
                        .data(|d| d.get_temp::<surface::Layout>(egui::Id::new("layout")))
                        .unwrap();
                    let (label, field) = layout
                        .fields
                        .iter()
                        .find(|(_, f)| f.contains(rect.center()))
                        .unwrap();
                    assert!(label.right() <= field.left());
                    bounds = label.union(*field);
                }
                assert!(
                    rect.is_positive() && page.contains_rect(bounds),
                    "{dims:?} {size:?} {name} {bounds:?} outside {page:?}"
                );
                for (other_role, other) in controls {
                    if other != name {
                        let r = gui.get(By::new().role(other_role).label(other)).rect();
                        assert!(
                            !bounds.shrink(0.5).intersects(r.shrink(0.5)),
                            "{dims:?} {size:?} {name} overlaps {other}"
                        );
                    }
                }
            }
        }
    }
}

pub(super) fn bound_parameter(gui: &mut Gui) {
    let original = gui.state().state.pixel_fit_result.clone().unwrap();
    let mut report = original.report.as_deref().unwrap().clone();
    let estimate = report
        .estimates
        .iter_mut()
        .find(|e| e.name == "normalization coefficient 1")
        .unwrap();
    estimate.bound = nereids_analysis::Bound::Upper;
    estimate.standard_error = None;
    let serialized = serde_json::to_value(&report).unwrap();
    assert_eq!(
        serialized["bound_parameters"],
        serde_json::json!(["normalization coefficient 1"])
    );
    assert_eq!(serialized["errors_conditional"], true);
    gui.state_mut().state.pixel_fit_result = Some(
        crate::fit_display::SpectrumDisplay::from_report(report.into()),
    );
    gui.run_steps(2);
    gui.get_by_label_contains("Parameters at a bound (normalization coefficient 1)");
    gui.state_mut().state.pixel_fit_result = Some(original);
    gui.run_steps(2);
}

fn select_material(gui: &mut Gui, z: u32, a: u32, submit: &str, target: crate::state::FetchTarget) {
    finish_selection(gui, submit, target, fixture::material(z, a));
}

pub(super) fn finish_selection(
    gui: &mut Gui,
    submit: &str,
    target: crate::state::FetchTarget,
    material: nereids_endf::resonance::ResonanceData,
) {
    use crate::state::EndfFetchResult;
    let (z, a) = (material.isotope.z(), material.isotope.a());
    gui.get(By::new().role(Role::Button).label(submit))
        .click_accesskit();
    gui.step();
    let state = &mut gui.state_mut().state;
    crate::jobs::receive(
        state,
        EndfFetchResult {
            z,
            a,
            symbol: format!("{}-{a}", endf_mat::element_symbol(z).unwrap()),
            target,
            result: Ok(material),
        },
    );
    gui.run_steps(2);
}

pub(super) fn add_iron(gui: &mut Gui) {
    press(gui, "Add Isotope...");
    press(gui, "Fe");
    press(gui, "Fe-56");
    select_material(
        gui,
        26,
        56,
        "Add selected",
        crate::state::FetchTarget::Configure,
    );
}

pub(super) fn configure(gui: &mut Gui) {
    use crate::state::FetchTarget;
    step(gui, GuidedStep::Configure);
    number(gui, "Flight path", fixture::PATH_M);
    number(gui, "Time origin", fixture::T0_US);
    combo(gui, "Family", "Gaussian");
    for name in ["Timing width", "Path width"] {
        assert_eq!(
            gui.get(By::new().role(Role::SpinButton).label(name))
                .value()
                .as_deref(),
            Some("Enter value")
        );
    }
    shortcut(gui, egui::Modifiers::ALT, egui::Key::ArrowRight);
    assert!(
        gui.state()
            .state
            .notices
            .latest
            .detail
            .contains("both timing and path widths")
    );
    press(gui, "Dismiss message");
    number(gui, "Timing width", 1.);
    number(gui, "Path width", 0.01);
    if !gui.state().state.expert {
        activate(gui, Role::CheckBox, "Expert");
    }
    press(gui, "Add Isotope...");
    press(gui, "Fe");
    press(gui, "Fe-56");
    select_material(gui, 26, 56, "Add selected", FetchTarget::Configure);
    press(gui, "Add Element...");
    press(gui, "F");
    select_material(gui, 9, 19, "Add F Group", FetchTarget::Configure);
    let s = &gui.state().state;
    assert_eq!(s.geometry.time_zero_us.unwrap_or(f64::NAN), fixture::T0_US);
    assert_eq!(
        s.geometry.flight_path_m.unwrap_or_default(),
        fixture::PATH_M
    );
    assert_eq!(s.isotope_entries[0].symbol, "Fe-56");
    assert_eq!(s.isotope_groups[0].members[0].ratio, 1.);
    assert!(
        s.isotope_entries[0].resonance_data.is_some()
            && s.isotope_groups[0].members[0].resonance_data.is_some()
    );
    assert!(s.resolution_enabled);

    assert!(matches!(
        s.resolution_mode,
        crate::state::ResolutionMode::Gaussian {
            delta_t_us: Some(1.0),
            delta_l_m: Some(0.01)
        }
    ));
}

pub(super) fn angle_selection() {
    let events =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/io/events.h5");
    let mut gui = start();
    pick(&mut gui, "Open data", &events);
    activate(&mut gui, Role::CheckBox, "Expert");
    for (label, value) in [
        ("Bins", 2.),
        ("Start", 1.),
        ("End", 3.),
        ("Height", 1.),
        ("Width", 2.),
    ] {
        number(&mut gui, label, value);
    }
    activate(&mut gui, Role::CheckBox, "Expert");
    press(&mut gui, "Bin events");
    assert!(gui.state().state.sample_data.is_none());
    gui.get_by_label_contains("Sample time units are missing");
    press(&mut gui, "ns");
    assert_eq!(gui.state().state.sample_data.as_ref().unwrap().sum(), 3.);
    pick(&mut gui, "Choose open beam", &events);
    gui.get_by_label_contains("Open beam time units are missing");
    press(&mut gui, "ns");
    assert_eq!(gui.state().state.open_beam_data.as_ref().unwrap().sum(), 3.);
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/io/angles.h5");
    let mut gui = start();
    pick(&mut gui, "Open data", &path);
    assert!(gui.state().state.sample_data.is_none());
    gui.get_by_label("Sample has 2 rotation angles. Indices start at 0.");
    number(&mut gui, "Angle index", 1.);
    press(&mut gui, "Use this angle");
    assert_eq!(
        gui.state().state.sample_data.as_ref().unwrap()[[0, 0, 0]],
        9.
    );
    pick(&mut gui, "Choose open beam", &path);
    assert!(gui.state().state.open_beam_data.is_none());
    gui.get_by_label("Open beam has 2 rotation angles. Indices start at 0.");
    press(&mut gui, "Sum all angles");
    assert_eq!(
        gui.state().state.open_beam_data.as_ref().unwrap()[[0, 0, 0]],
        10.
    );
}

pub(super) fn tiff_choices() {
    use tiff::encoder::{TiffEncoder, colortype::Gray32};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = fixture::normalization_files(root);
    let axis = root.join("counts_spectra.txt");
    std::fs::rename(source, &axis).unwrap();
    let sample = root.join("normalized.tif");
    std::fs::rename(root.join("sample.tif"), &sample).unwrap();
    let mut gui = start();
    pick(&mut gui, "Open data", &sample);
    assert!(gui.state().state.sample_data.is_none());
    press(&mut gui, "Sample counts");
    pick(&mut gui, "Choose open beam", &root.join("open.tif"));
    pick(&mut gui, "Spectrum file", &axis);
    assert!(gui.state().state.spectrum_values().is_none());
    press(&mut gui, "Axis values");
    assert_eq!(
        gui.state().state.axis.values,
        [221., 221.25, 221.5, 221.75, 222.]
    );

    let starts = root.join("times.txt");
    std::fs::write(&starts, "0.001\n0.002\n0.003\n0.004\n").unwrap();
    pick(&mut gui, "Spectrum file", &starts);
    press(&mut gui, "Replace");
    press(&mut gui, "Frame starts in seconds");
    assert_eq!(
        gui.state().state.axis.values,
        [1000., 2000., 3000., 4000., 5000.]
    );

    let folder = root.join("chunks");
    std::fs::create_dir(&folder).unwrap();
    let write = |name: &str, v: u32| {
        TiffEncoder::new(std::fs::File::create(folder.join(name)).unwrap())
            .unwrap()
            .write_image::<Gray32>(1, 1, &[v])
            .unwrap();
    };
    write("sample_1_1.tif", 2);
    write("sample_2_1.tif", 3);
    let mut gui = start();
    step(&mut gui, GuidedStep::Load);
    pick(&mut gui, "Sample folder", &folder);
    press(&mut gui, "Sample counts");
    gui.get_by_label_contains("summed 2 DAQ chunks");
    assert_eq!(
        gui.state().state.sample_data.as_ref().unwrap()[[0, 0, 0]],
        5.
    );
    write("sample_2_2.tif", 4);
    let mut gui = start();
    step(&mut gui, GuidedStep::Load);
    pick(&mut gui, "Sample folder", &folder);
    press(&mut gui, "Pre-normalized transmission");
    gui.get_by_label_contains("internally inconsistent");
}

pub(super) fn counts(gui: &mut Gui, button: &str, path: &std::path::Path) {
    pick_path(gui, button, path);
    dispatch(gui, Role::Button, "Sample counts");
}

pub(super) fn axis(gui: &mut Gui, path: &std::path::Path) {
    pick_path(gui, "Spectrum file", path);
    dispatch(gui, Role::Button, "Axis values");
}

pub(super) fn tiff_kind(gui: &mut Gui, counts: bool) {
    press(
        gui,
        if counts {
            "Sample counts"
        } else {
            "Pre-normalized transmission"
        },
    );
}

pub(super) fn event_window(gui: &mut Gui) {
    let s = &gui.state().state;
    assert!(
        s.event_n_bins.is_none() && s.event_tof_min_us.is_none() && s.event_tof_max_us.is_none()
    );
    let disabled = |gui: &Gui| {
        gui.get_by_label("Bin events")
            .accesskit_node()
            .is_disabled()
    };
    assert!(disabled(gui));
    number(gui, "Start", 1000.);
    number(gui, "End", 20000.);
    number(gui, "Flight path", 25.);
    gui.get_by_label_contains("Energy range 8.1672e-3 to 3.2669 eV");
    assert!(disabled(gui));
    number(gui, "Bins", 1.5);
    assert!(disabled(gui));
    number(gui, "Bins", 500.);
    assert!(!disabled(gui));
    number(gui, "End", 1000.);
    assert!(disabled(gui));
    number(gui, "Flight path", 0.);
}

pub(super) fn bin_window(gui: &mut Gui) {
    number(gui, "Bins", 16.);
    number(gui, "Start", 400.);
    number(gui, "End", 560.);
}

pub(super) fn event_units() {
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
    assert_eq!(resumed.offset_subtracted, Some(true));
    assert_eq!(resumed.geometry.time_zero_us, Some(0.));
    gui.get_by_label_contains("Sample unit: µs")
        .click_accesskit();
    gui.run_steps(3);
    press(&mut gui, "Replace");
    gui.get_by_label("Entered unit: µs");
    press(&mut gui, "Cancel");
    validate(&gui.state().state);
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
}
