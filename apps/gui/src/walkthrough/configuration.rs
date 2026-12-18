use super::*;

pub(super) fn endf_warning(gui: &mut Gui) {
    let mut warnings = Vec::new();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data/endf/sections/K-40.endf");
    nereids_io::endf::EndfRetriever::read_local_with_warnings(&path, |w| warnings.push(w)).unwrap();
    let notices = &mut gui.state_mut().state.notices;
    notices.endf_warnings(&warnings);
    assert!(notices.latest.detail.contains("K-40 MF=2 MT=151"));
    gui.run_steps(2);
    gui.get_by_label(&warnings[0]);
}

pub(super) fn reference_for_failure(gui: &mut Gui) {
    if gui.query_by_label("Calibrate reference pixel").is_none() {
        gui.get_by_label("Calibrate from a reference sample")
            .click_accesskit();
        gui.run_steps(16);
    }
    number(gui, "Reference free-gas effective temperature", 296.);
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
    number(gui, "Reference free-gas effective temperature", 305.);
    number(gui, &name, 0.02);
    let reference = &gui.state().state.reference;
    assert_eq!(reference.temperature_uncertainty_k, None);
    assert!(reference.density_uncertainties.iter().all(Option::is_none));
    number(gui, "Temperature error", 1.25);
    number(gui, &format!("{name} error"), 0.0001);
    let reference = &gui.state().state.reference;
    assert_eq!(reference.temperature_uncertainty_k, Some(1.25));
    assert_eq!(reference.density_uncertainties[0], Some(0.0001));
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
    statistics::fit(&mut gui);
    let density = crate::quantity::DENSITY;
    assert_eq!(
        density.estimate(7.695e141, Some(4e140)),
        "7.70e141 ± 0.40e141"
    );
    assert_eq!(
        density.estimate(1e186, Some(1e170)),
        "9.9999999999999998e185 ± 0.0000000000000010e185"
    );
    for (value, expected) in [(5., "0.0"), (15., "0.2"), (25., "0.2"), (25.01, "0.3")] {
        assert_eq!(
            density.estimate(value, Some(100.)),
            format!("{expected}e2 ± 1.0e2")
        );
    }
    let fit = gui.state_mut().state.pixel_fit_result.as_mut().unwrap();
    fit.report = None;
    fit.densities = vec![0.0006492];
    fit.uncertainties = Some(vec![0.000001733]);
    gui.run_steps(2);
    gui.get_by_label("6.492e-4 ± 0.017e-4");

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
        (Role::SpinButton, "Reference free-gas effective temperature"),
        (Role::SpinButton, "Fe-56"),
        (Role::SpinButton, "Temperature error"),
        (Role::SpinButton, "Fe-56 error"),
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

pub(super) fn check_density_bound(state: &crate::state::AppState, expected: Option<f64>) {
    use crate::state::FitInput;
    let panel = match state.fit_input {
        FitInput::RawCounts => crate::panel_settings::counts(state),
        FitInput::NormalizedTransmission => crate::panel_settings::transmission(state),
    };
    let nereids_analysis::Param::Free {
        lower,
        bound_source,
        ..
    } = panel.spectrum.groups[0].density
    else {
        panic!()
    };
    assert_eq!(lower, expected);
    assert_eq!(bound_source, nereids_analysis::BoundSource::User);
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
    report.default_bound_parameters = vec![estimate.name.clone()];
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
    gui.get_by_label_contains("Held by a default bound: normalization coefficient 1");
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
    units::interrupt_beam(&mut gui);
    press(&mut gui, "Sum all angles");
    assert_eq!(
        gui.state().state.open_beam_data.as_ref().unwrap()[[0, 0, 0]],
        10.
    );
}

pub(crate) fn replace_beam(dir: &std::path::Path) {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/io");
    let sample = data.join("angles.h5");
    let beam = dir.join("beam.h5");
    let other = dir.join("other.h5");
    std::fs::copy(&sample, &beam).unwrap();
    units::unlabelled_angles(&other);
    units::first_beam(&sample, &other);
    let mut gui = start();
    pick(&mut gui, "Open data", &sample);
    press(&mut gui, "Sum all angles");
    pick(&mut gui, "Choose open beam", &beam);
    press(&mut gui, "Sum all angles");
    let s = &mut gui.state_mut().state;
    s.geometry.flight_path_m = Some(25.);
    s.geometry.time_zero_us = Some(0.);
    s.counts_charge_ratio_override = Some(1.);
    crate::guided::normalize::prepare_transmission(s);
    assert_eq!(s.normalized.as_ref().unwrap().transmission[[0, 0, 0]], 1.);
    s.expert = true;
    gui.run_steps(3);
    std::fs::copy(data.join("bad_time.h5"), &beam).unwrap();
    dispatch(&mut gui, Role::Button, "Reload files");
    dispatch(&mut gui, Role::Button, "Replace");
    dispatch(&mut gui, Role::Button, "Sum all angles");
    gui.get_by_label("Keep current data");
    pick_path(&mut gui, "Choose another beam", &other);
    dispatch(&mut gui, Role::Button, "Replace");
    number(&mut gui, "Angle index", 1.);
    dispatch(&mut gui, Role::Button, "Use this angle");
    let pending = &gui.state().state;
    assert_eq!(pending.hdf5_ob_path.as_ref(), Some(&beam));
    assert_eq!(pending.angles.beam, nereids_io::nexus::MultiAngleMode::Sum);
    assert!(pending.normalized.is_some());
    dispatch(&mut gui, Role::Button, "µs");
    let s = &mut gui.state_mut().state;
    assert_eq!(s.hdf5_ob_path.as_ref(), Some(&other));
    assert_eq!(s.open_beam_data.as_ref().unwrap().sum(), 141.);
    assert_eq!(s.open_beam_data.as_ref().unwrap()[[0, 0, 0]], 9.);
    assert_eq!(s.open_beam_tof_axis.as_deref().unwrap(), &[1., 3., 9.]);
    assert!(
        s.provenance_log
            .last()
            .unwrap()
            .message
            .contains("Open beam (rotation angle index 1")
    );
    assert!(s.normalized.is_none());
    assert!(s.counts_charge_ratio_override.is_none());
    s.counts_charge_ratio_override = Some(1.);
    crate::guided::normalize::prepare_transmission(s);
    assert_eq!(
        s.normalized.as_ref().unwrap().transmission[[0, 0, 0]],
        10. / 9.
    );
    let normalized = s.normalized.clone().unwrap();
    s.angles = Default::default();
    s.unsaved = false;
    s.map_changed = Ok(true);
    gui.run_steps(2);
    dispatch(&mut gui, Role::Button, "Reload files");
    dispatch(&mut gui, Role::Button, "Replace");
    dispatch(&mut gui, Role::Button, "Sum all angles");
    gui.get_by_label("Open beam has 2 rotation angles. Indices start at 0.");
    dispatch(&mut gui, Role::Button, "Cancel");
    let s = &gui.state().state;
    assert!(!s.unsaved && s.map_changed == Ok(true));
    assert!(std::sync::Arc::ptr_eq(
        &normalized,
        s.normalized.as_ref().unwrap()
    ));
    assert_eq!(s.angles.sample, nereids_io::nexus::MultiAngleMode::Error);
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
    let state = &mut gui.state_mut().state;
    state.hdf5_path = Some(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/io/angles.h5"),
    );
    crate::guided::load::load_hdf5_histogram(state);
    assert!(state.angles.prompt.is_some());
    pick(&mut gui, "Open data", &sample);
    assert!(gui.state().state.angles.prompt.is_none());
    assert!(gui.state().state.sample_data.is_none());
    press(&mut gui, "Sample counts");
    pick(&mut gui, "Choose open beam", &root.join("open.tif"));
    pick(&mut gui, "Spectrum file", &axis);
    assert!(gui.state().state.spectrum_values().is_none());
    gui.state_mut().state.load_error = true;
    gui.state_mut().state.paused = Some(crate::notice::Operation::Tiff);
    press(&mut gui, "Axis values");
    assert!(!gui.state().state.load_error && gui.state().state.paused.is_none());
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

pub(super) fn linked_axis(result: Option<crate::fit_display::SpectrumDisplay>) {
    let counts = result.is_none();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    use crate::state::{AppState, InputMode, RoiSelection};
    let axis = fixture::normalization_files(root);
    let mut s = AppState {
        sample_path: Some(root.join("sample.tif")),
        ..Default::default()
    };
    s.tiff.format = Some(nereids_io::spectrum::SpectrumFormat::AxisValues);
    if counts {
        s.input_mode = InputMode::TiffPair;
        s.open_beam_path = Some(root.join("open.tif"));
    } else {
        s.input_mode = InputMode::TransmissionTiff;
        std::fs::write(&axis, "221.1\n221.3\n221.6\n221.9\n").unwrap();
    }
    s.spectrum_path = Some(axis);
    crate::guided::load::load_all_data(&mut s);
    if !counts {
        s.unweighted = true;
        s.geometry.flight_path_m = Some(25.);
        s.geometry.time_zero_us = Some(0.);
        crate::guided::normalize::prepare_transmission(&mut s);
        s.rois.push(RoiSelection {
            y_start: 0,
            y_end: 2,
            x_start: 0,
            x_end: 2,
        });
    }
    let project = root.join("linked.nrd.h5");
    nereids_io::project::save_project(&project, &crate::project::snapshot_from_state(&s)).unwrap();
    let mut gui = start();
    pick_path(&mut gui, "Open project", &project);
    if gui.state().state.guided_step != GuidedStep::Load {
        step(&mut gui, GuidedStep::Load);
    }
    if counts {
        assert_eq!(gui.state().state.axis.values.len(), 5);
        press(&mut gui, "Axis values");
        let s = &gui.state().state;
        assert_eq!(s.sample_data.as_ref().unwrap()[[0, 0, 0]], 50.);
        assert_eq!(s.open_beam_data.as_ref().unwrap()[[0, 0, 0]], 100.);
    } else {
        gui.get_by_label("Spectrum units");
        let data = gui.state().state.normalized.clone().unwrap();
        gui.state_mut().state.pixel_fit_result = result;
        gui.state_mut().state.unsaved = false;
        gui.state_mut().state.pixel_changed = Ok(true);
        press(&mut gui, "Reload files");
        press(&mut gui, "Replace");
        press(&mut gui, "Cancel spectrum change");
        assert!(!gui.state().state.unsaved && gui.state().state.pixel_changed == Ok(true));
        dispatch(&mut gui, Role::Button, "Axis values");
        gui.get_by_label("Replace");
        dispatch(&mut gui, Role::Button, "Cancel");
        let s = &gui.state().state;
        assert!(std::sync::Arc::ptr_eq(
            &data,
            s.normalized.as_ref().unwrap()
        ));
        assert_eq!(s.rois.len(), 1);
        assert!(s.pixel_fit_result.is_some());
        assert!(s.tiff.format.is_none());
        press(&mut gui, "Axis values");
        press(&mut gui, "Replace");
        let s = &gui.state().state;
        assert!(s.normalized.is_none() && s.pixel_fit_result.is_none());
        assert_eq!(s.axis.values.len(), 4);
        press(&mut gui, "Change format");
        press(&mut gui, "Frame starts in seconds");
        assert_eq!(gui.state().state.axis.values.len(), 5);
        gui.get_by_label_contains("Format: Frame starts in seconds");
    }
}

pub(super) fn tiff_prompts(root: &std::path::Path) {
    use tiff::encoder::{TiffEncoder, colortype::Gray32};
    let axis = fixture::normalization_files(root);
    let chunks = root.join("chunks");
    std::fs::create_dir(&chunks).unwrap();
    for (i, v) in [2, 3, 4, 5].into_iter().enumerate() {
        let name = format!("data_{}_{}.tif", 1 + i / 2, 1 + i % 2);
        TiffEncoder::new(std::fs::File::create(chunks.join(name)).unwrap())
            .unwrap()
            .write_image::<Gray32>(1, 1, &[v])
            .unwrap();
    }
    let mut gui = start();
    step(&mut gui, GuidedStep::Load);
    gui.state_mut().state.unsaved = false;
    gui.state_mut().state.map_changed = Ok(true);
    pick(&mut gui, "Sample folder", &chunks);
    press(&mut gui, "Cancel");
    assert!(!gui.state().state.unsaved && gui.state().state.map_changed == Ok(true));
    pick(&mut gui, "Sample folder", &chunks);
    press(&mut gui, "Sample counts");
    pick(&mut gui, "Open beam folder", &chunks);
    let edges = root.join("two.txt");
    std::fs::write(&edges, "1\n2\n3\n").unwrap();
    configuration::axis(&mut gui, &edges);
    gui.get_by_label_contains("Open beam, summed 2 DAQ chunks");
    let mut gui = start();
    step(&mut gui, GuidedStep::Load);
    input_axis::energy(root, &chunks);
    pick(&mut gui, "Sample folder", &chunks);
    press(&mut gui, "Pre-normalized transmission");
    configuration::axis(&mut gui, &axis);
    assert_eq!(
        gui.state()
            .state
            .sample_data
            .as_ref()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[2., 3., 4., 5.]
    );
    pick(&mut gui, "Supply uncertainties", &chunks);
    gui.get_by_label_contains("Uncertainties, detected 2 DAQ chunks");
    gui.state_mut().state.unsaved = false;
    gui.state_mut().state.pixel_changed = Ok(true);
    pick(&mut gui, "Spectrum file", &edges);
    press(&mut gui, "Replace");
    gui.get_by_label_contains("Pending spectrum");
    assert_eq!(gui.state().state.spectrum_path.as_ref(), Some(&axis));
    assert!(crate::guided::blocked(&gui.state().state, GuidedStep::Configure).is_some());
    press(&mut gui, "Cancel spectrum change");
    assert!(!gui.state().state.unsaved && gui.state().state.pixel_changed == Ok(true));
    gui.get_by_label_contains("Format: Axis values");
    let s = &mut gui.state_mut().state;
    s.geometry.flight_path_m = Some(25.);
    s.geometry.time_zero_us = Some(0.);
    crate::guided::normalize::prepare_transmission(s);
    assert!(s.normalized.is_some());
    gui.run_steps(3);
    press(&mut gui, "Reload files");
    press(&mut gui, "Replace");
    assert!(gui.state().state.uncertainties.is_none());
    assert!(
        gui.query_by_label_contains("Uncertainties, detected")
            .is_none()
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
    gui.get_by_label("Energy range 8.1672e-3 to 3.2669 eV (nominal time origin 0 µs)");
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

pub(super) fn event_origins(gui: &mut Gui, root: &std::path::Path) {
    let path = copy_fixture(root, "missing-flight-path.h5");
    for (offset, origin, label) in [
        (0., 5., "Energy range 10.606 to 20.938 eV"),
        (2., -5., "Energy range 10.307 to 20.115 eV"),
    ] {
        if offset != 0. {
            let entry = hdf5::File::open_rw(&path).unwrap().group("entry").unwrap();
            for (name, value) in [("tof_offset_ns", 2000.), ("flight_path_m", 21.)] {
                entry
                    .new_attr::<f64>()
                    .create(name)
                    .unwrap()
                    .write_scalar(&value)
                    .unwrap();
            }
        }
        let state = &mut gui.state_mut().state;
        state.input_mode = crate::state::InputMode::Hdf5Event;
        state.guided_step = GuidedStep::Load;
        crate::guided::load::on_hdf5_sample_picked(state, path.clone());
        assert!(state.event_n_bins.is_none());
        gui.run_steps(3);
        if offset == 0. {
            event_window(gui);
        }
        bin_window(gui);
        let state = &mut gui.state_mut().state;
        state.geometry.flight_path_m = Some(25.);
        if offset != 0. {
            gui.run_steps(3);
            gui.get_by_label_contains("file offset subtracted");
            gui.get_by_label_contains("nominal time origin 0 µs");
            units::invalid_start(gui);
            gui.state_mut().state.event_tof_min_us = Some(400.);
        }
        let state = &mut gui.state_mut().state;
        state.geometry.time_zero_us = Some(origin);
        assert!(crate::project::snapshot_from_state(state).event_window_entered);
        gui.run_steps(3);
        gui.get_by_label_contains(label);
        press(gui, "Bin events");
        let state = &gui.state().state;
        assert_eq!(state.geometry.flight_path_m, Some(25.));
        assert_eq!(state.geometry.time_zero_us, Some(origin));
        assert_eq!(state.axis.values[0], 400. - offset);
        assert_eq!(state.axis.values[16], 560. - offset);
        gui.get_by_label_contains(label);
        let state = &mut gui.state_mut().state;
        state.applied_window_entered = false;
        crate::guided::load::choose_beam(state);
        assert!(
            state
                .notices
                .latest
                .detail
                .contains("before adding an open beam")
        );
        state.geometry.time_zero_us = Some(400. - offset);
        gui.run_steps(3);
        gui.get_by_label_contains("positive flight times");
        assert!(
            gui.get_by_label("Bin events")
                .accesskit_node()
                .is_disabled()
        );
    }
}

mod units;
pub(super) use units::event_units;

mod statistics;
pub(super) use statistics::{check_statistics, document, map_outcomes};

pub(super) fn pulse_table(gui: &mut Gui, pulse: &std::path::Path) {
    combo(gui, "Family", "From file");
    pick(gui, "Load resolution file…", pulse);
    activate(gui, Role::CheckBox, "Use nearest kernel outside the table");
}

pub(super) use statistics::fit_input;
