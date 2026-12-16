use super::*;
#[test]
fn forward_and_trace_tools() {
    use crate::state::FetchTarget;
    let mut gui = start();
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(dir.path(), "single-pixel.h5");
    pick(&mut gui, "Open project", &path);
    step(&mut gui, GuidedStep::Landing);
    tool_round_trip(&mut gui, |_, _| {});
    let fe = gui.state().state.isotope_entries[0]
        .resonance_data
        .as_deref()
        .cloned()
        .unwrap();
    step(&mut gui, GuidedStep::Landing);
    activate(&mut gui, Role::Button, "Forward model");
    press(&mut gui, "Copy from Set up");
    assert!(gui.state().state.fm_spectrum.is_none());
    combo(&mut gui, "Family", "None");
    feedback::settle(&mut gui);
    let state = &gui.state().state;
    assert_eq!(state.fm_isotope_entries[0].initial_density, 0.4);
    assert_eq!(
        state.fm_provenance.as_ref().unwrap().instrument,
        nereids_analysis::TransmissionInstrument::NoBroadening
    );
    let curve = state.fm_spectrum.as_ref().unwrap();
    assert_eq!(curve.len(), 16, "{}", state.notices.latest.detail);
    let sigma = |mass: f64, temperature: f64, energy: f64| {
        1. + 8.617333262e-5 * temperature / (2. * mass * energy)
    };
    for (&v, &e) in curve.iter().zip(state.fm_energies.as_ref().unwrap()) {
        let expected = (-0.4 * sigma(fe.awr, state.fm_temperature_k, e)).exp();
        assert!(
            (v - expected).abs() < 1e-9,
            "forward {v}, expected {expected}"
        );
    }
    eprintln!("Forward transmission = {}", curve[0]);
    let group = crate::state::IsotopeGroupEntry {
        subset: None,
        z: 26,
        name: "mixture".into(),
        initial_density: 0.25,
        enabled: true,
        members: [(26, 56, 0.4), (9, 19, 0.6)]
            .map(|(z, a, ratio)| {
                let mut material = fe.clone();
                material.isotope = nereids_core::types::Isotope::new(z, a).unwrap();
                if z == 9 {
                    for (_, value) in &mut material.smooth.get_mut(&1).unwrap().points {
                        *value *= 2.;
                    }
                }
                crate::state::GroupMemberState {
                    z,
                    a,
                    ratio,
                    symbol: format!("{}-{a}", endf_mat::element_symbol(z).unwrap()),
                    endf_status: crate::state::EndfStatus::Loaded,
                    resonance_data: Some((material).into()),
                }
            })
            .to_vec(),
    };
    gui.state_mut().state.isotope_groups.push(group);
    press(&mut gui, "Copy from Set up");
    combo(&mut gui, "Family", "None");
    feedback::settle(&mut gui);
    let state = &gui.state().state;
    for (&v, &e) in state
        .fm_spectrum
        .as_ref()
        .unwrap()
        .iter()
        .zip(state.fm_energies.as_ref().unwrap())
    {
        assert!((v - (-0.8 * sigma(fe.awr, state.fm_temperature_k, e)).exp()).abs() < 1e-9);
    }
    press(&mut gui, "Apply to Set up");
    press(&mut gui, "Replace");
    assert_eq!(gui.state().state.isotope_groups[0].members[1].ratio, 0.6);
    let state = &mut gui.state_mut().state;
    assert!(!state.response_missing());
    state.fm_resolution_enabled = None;
    crate::guided::forward_model::copy_config_to_fm(state);
    assert_eq!(state.fm_resolution_enabled, Some(false));
    step(&mut gui, GuidedStep::Landing);
    activate(&mut gui, Role::Button, "Detectability");
    gui.get_by_label("Choose an instrument response to run.");
    combo(&mut gui, "Family", "None");
    press(&mut gui, "Copy matrix from Set up");
    assert_eq!(gui.state().state.detect_groups[0].members[0].ratio, 0.4);
    press(&mut gui, "Add Trace...");
    press(&mut gui, "F");
    press(&mut gui, "F-19");
    let mut f = fixture::material(9, 19);
    f.ranges.clear();
    f.smooth = fe.smooth;
    finish_selection(&mut gui, "Add selected", FetchTarget::DetectTrace, f);
    activate(&mut gui, Role::CheckBox, "Expert");
    gui.get_by_label("Advanced").click_accesskit();
    gui.run_steps(3);
    number(&mut gui, "Energy points", 100.);
    press(&mut gui, "Run Analysis");
    let s = &gui.state().state;
    assert_eq!(s.notices.latest.detail, "Detectability analysis complete");
    let (symbol, report) = &s.detect_results[0];
    assert_eq!(symbol.name, "F-19");
    assert_eq!(symbol.key, (9, 19));
    assert_eq!(report.energies.len(), 100);
    let matrix = 0.65_f64;
    let ppm = 1000.;
    let base = (-0.8 * sigma(fe.awr, s.detect_temperature_k, 1.)).exp();
    let contrast =
        base * (-(-ppm * 1e-6 * matrix * sigma(19., s.detect_temperature_k, 1.)).exp_m1());
    let snr = contrast * (s.detect_i0 / base).sqrt();
    assert!((report.peak_snr - snr).abs() < 1e-9);
    assert!((report.peak_delta_t_per_ppm * ppm - contrast).abs() < 1e-11);
    eprintln!("Trace contrast = {contrast}, SNR = {}", report.peak_snr);
    step(&mut gui, GuidedStep::Landing);
    activate(&mut gui, Role::Button, "Forward model");
    let state = &mut gui.state_mut().state;
    state.resolution_enabled = true;
    state.resolution_mode = crate::state::ResolutionMode::Moderator {
        shape: [0.48, 0.27, 0.1, 0.13, 0., 0.].map(Some),
        grid: (0.001, 1000., 8, 32),
        nearest: true,
    };
    state.fm_spectrum = None;
    press(&mut gui, "Copy from Set up");
    let state = &gui.state().state;
    assert_eq!(state.fm_resolution_mode, state.resolution_mode);
    assert!(
        state.fm_spectrum.is_some() && !state.fm_stale,
        "{}",
        state.notices.latest.detail
    );
    combo(&mut gui, "Family", "From file");
    assert!(gui.state().state.fm_spectrum.is_some() && gui.state().state.fm_stale);
    assert_eq!(
        gui.state().state.notices.latest.detail,
        "The pulse data are missing. Load a tabulated pulse file."
    );
    step(&mut gui, GuidedStep::Configure);
    number(&mut gui, "Flight path", 0.);
    step(&mut gui, GuidedStep::Landing);
    activate(&mut gui, Role::Button, "Detectability");
    combo(&mut gui, "Family", "Gaussian");
    press(&mut gui, "Run Analysis");
    assert_eq!(
        gui.state().state.notices.latest.detail,
        crate::state::BROADENING_PATH_REQUIRED
    );
    assert!(!gui.state().state.detect_results.is_empty() && gui.state().state.detect_stale);
    step(&mut gui, GuidedStep::Landing);
    activate(&mut gui, Role::Button, "Forward model");
    assert!(gui.state().state.fm_spectrum.is_some() && gui.state().state.fm_stale);
    assert_eq!(
        gui.state().state.notices.latest.detail,
        crate::state::BROADENING_PATH_REQUIRED
    );
}

pub(super) fn tool_round_trip(gui: &mut Gui, mut visit: impl FnMut(&mut Gui, &str)) {
    let origin = gui.state().state.guided_step;
    for tool in [GuidedStep::ForwardModel, GuidedStep::Detectability] {
        press(gui, tool.label());
        assert_eq!(gui.state().state.guided_step, tool);
        visit(gui, tool.label());
        if std::env::var_os("NEREIDS_DISPLAY_MATRIX").is_some() {
            access::focus(gui);
        }
        press(gui, &format!("Back to {}", origin.label()));
        assert_eq!(gui.state().state.guided_step, origin);
    }
}

pub(super) fn density_exports(gui: &mut Gui, dir: &tempfile::TempDir) {
    let state = &mut gui.state_mut().state;
    use nereids_core::types::{IsotopeGroup, SubsetMode};
    use std::sync::Arc;
    let settings = tempfile::tempdir().unwrap();
    state.export_directory = Some(settings.path().into());
    feedback::export(state);
    configuration::document(settings.path(), "fit-settings.json");
    let subset = IsotopeGroup::subset(26, &[56], SubsetMode::Natural).unwrap();
    let map = Arc::make_mut(state.spatial_result.as_mut().unwrap());
    let report = Arc::make_mut(map.report.as_mut().unwrap());
    let groups = &mut Arc::make_mut(&mut report.provenance)
        .settings
        .spectrum
        .groups;
    groups[0].subset = subset.subset_info().cloned();
    report.weight_warning =
        Some("Supplied transmission weights cannot be checked against the original counts.".into());
    Arc::make_mut(&mut report.provenance).scattering_limit =
        nereids_core::records::ScatteringLimit::at(3.);
    Arc::make_mut(&mut report.provenance).temperature_model = "map model".into();
    assert_ne!(state.temperature_model, "map model");
    let mut temperature = report.estimates[&report.names[0]].clone();
    temperature.value.fill(310.);
    report.estimates.insert("temperature".into(), temperature);
    let original = tempfile::tempdir().unwrap();
    state.export_directory = Some(original.path().to_owned());
    state.export_format = crate::state::ExportFormat::Markdown;
    feedback::export(state);
    let archive = tempfile::tempdir().unwrap();
    state.export_directory = Some(archive.path().to_owned());
    state.export_format = crate::state::ExportFormat::Hdf5;
    feedback::export(state);
    {
        let file = hdf5::File::open(archive.path().join("nereids_results.hdf5")).unwrap();
        let model = file
            .dataset("temperature")
            .unwrap()
            .attr("temperature_model")
            .unwrap();
        assert_eq!(
            model
                .read_scalar::<hdf5::types::VarLenUnicode>()
                .unwrap()
                .as_str(),
            "map model"
        );
        let current = state.spatial_result.as_ref().unwrap();
        let records = current.report.as_ref().unwrap();
        let read = |key: &str| file.dataset(key).unwrap().read_raw::<u8>().unwrap();
        assert_eq!(
            read("errors/pixel_checks"),
            serde_json::to_vec(&records.pixel_checks).unwrap()
        );
        assert_eq!(
            read("errors/names"),
            serde_json::to_vec(&records.names).unwrap()
        );
        assert_eq!(
            read("errors/bound_0"),
            records.estimates[&records.names[0]]
                .bound
                .iter()
                .copied()
                .collect::<Vec<_>>()
        );
        assert_eq!(
            read("errors/summary"),
            serde_json::to_vec(&current.error_summary).unwrap()
        );
    }
    let report = std::fs::read_to_string(original.path().join("nereids_report.md")).unwrap();
    assert!(report.contains("(natural, F=0.91754"), "{report}");
    assert_eq!(report.matches("weights cannot be checked").count(), 1);
    assert_eq!(
        report
            .matches("free-atom approximation for solids below 5 eV")
            .count(),
        1
    );
    state.export_format = crate::state::ExportFormat::Tiff;
    state.export_directory = Some(dir.path().to_owned());
    state.spatial_result = Some(std::sync::Arc::new(crate::fit_display::MapDisplay {
        n_converged: 1,
        isotope_labels: ["Hf (nat)", "Fe-56", "W"].map(String::from).to_vec(),
        density_maps: [1., 2., 3.].map(|v| ndarray::arr2(&[[v]])).to_vec(),
        uncertainty_maps: [0.1, 0.2, 0.3].map(|v| ndarray::arr2(&[[v]])).to_vec(),
        temperature_map: Some(ndarray::arr2(&[[310.]])),
        chi_squared_map: ndarray::arr2(&[[1.]]),
        converged_map: ndarray::arr2(&[[true]]),
        ..Default::default()
    }));
    feedback::export(state);
    for (label, expected) in [("Hf (nat)", 1.), ("Fe-56", 2.), ("W", 3.)] {
        let file = std::fs::File::open(dir.path().join(format!("{label}_density.tiff"))).unwrap();
        let mut decoder = tiff::decoder::Decoder::new(file).unwrap();
        let tiff::decoder::DecodingResult::F32(values) = decoder.read_image().unwrap() else {
            panic!()
        };
        assert_eq!(values, [expected]);
    }
    let existing = dir.path().join("W_density.tiff");
    std::fs::write(&existing, b"keep").unwrap();
    feedback::export(state);
    assert!(state.notices.latest.severity == crate::notice::Severity::Warning);
    assert!(matches!(
        state.notices.latest.action,
        Some(crate::notice::Action::ExportAs(_, 2))
    ));
    assert_eq!(std::fs::read(existing).unwrap(), b"keep");
    state.export_format = crate::state::ExportFormat::Markdown;
    feedback::export(state);
    let report = std::fs::read_to_string(dir.path().join("nereids_report.md")).unwrap();
    assert!(report.contains("Mean bulk density (atoms/barn)"));
    assert!(report.contains("Schema 2.2 · NEREIDS "));
    configuration::check_statistics(&report);
    assert!(report.contains("| Fe-56 | 2.000000e0 |"));
    assert!(report.contains("| W | 3.000000e0 |"));
    state.export_format = crate::state::ExportFormat::Hdf5;
    feedback::export(state);
    let tree =
        nereids_io::nexus::list_hdf5_tree(&dir.path().join("nereids_results.hdf5"), 2).unwrap();
    for label in ["Hf (nat)", "Fe-56", "W"] {
        for group in ["density", "uncertainty"] {
            assert!(
                tree.iter()
                    .any(|entry| entry.path == format!("/{group}/{label}"))
            );
        }
    }
    check_model_jobs(state.spatial_result.clone().unwrap());
    let named = tempfile::tempdir().unwrap();
    state.export_directory = Some(named.path().to_owned());
    Arc::make_mut(state.spatial_result.as_mut().unwrap()).isotope_labels =
        ["Hf (nat)", "Fe-54/57", "group-1"]
            .map(String::from)
            .to_vec();
    feedback::export(state);
    state.export_format = crate::state::ExportFormat::Tiff;
    feedback::export(state);
    let json = std::fs::read(named.path().join("tiff-labels.json")).unwrap();
    let names: serde_json::Value = serde_json::from_slice(&json).unwrap();
    let file = hdf5::File::open(named.path().join("nereids_results.hdf5")).unwrap();
    assert_eq!(
        file.dataset("temperature")
            .unwrap()
            .attr("temperature_model")
            .unwrap()
            .read_scalar::<hdf5::types::VarLenUnicode>()
            .unwrap()
            .as_str(),
        "free-gas effective temperature"
    );
    for (key, label, density, uncertainty) in [
        ("Hf (nat)", "Hf (nat)", 1., 0.1),
        ("group-2", "Fe-54/57", 2., 0.2),
        ("group-1", "group-1", 3., 0.3),
    ] {
        let image = std::fs::File::open(named.path().join(format!("{key}_density.tiff"))).unwrap();
        let mut decoder = tiff::decoder::Decoder::new(image).unwrap();
        let tiff::decoder::DecodingResult::F32(values) = decoder.read_image().unwrap() else {
            panic!()
        };
        assert_eq!(values, [density as f32]);
        assert_eq!(names[key], label);
        for (kind, expected) in [("density", density), ("uncertainty", uncertainty)] {
            let ds = file.dataset(&format!("{kind}/{key}")).unwrap();
            assert_eq!(ds.read_raw::<f64>().unwrap(), [expected]);
            let value = ds
                .attr("label")
                .unwrap()
                .read_scalar::<hdf5::types::VarLenUnicode>()
                .unwrap();
            assert_eq!(value.as_str(), label);
        }
    }
    assert_eq!(
        nereids_io::export::density_tiff_keys(&["Fe".into(), "fe".into(), "..".into()]),
        ["Fe", "group-1", "group-2"]
    );
    let invalid = tempfile::tempdir().unwrap();
    state.export_directory = Some(invalid.path().to_owned());
    state.export_format = crate::state::ExportFormat::Hdf5;
    Arc::make_mut(state.spatial_result.as_mut().unwrap()).isotope_labels[1] = "Fe\0".into();
    feedback::export(state);
    let detail = &state.notices.latest.detail;
    assert!(detail.contains("invalid label for group-2"), "{detail}");
    assert!(!invalid.path().join("nereids_results.hdf5").exists());
    let direct = invalid.path().join("direct.h5");
    let maps = state.spatial_result.as_ref().unwrap();
    let error = nereids_io::export::export_fit_maps_hdf5(
        &direct,
        &maps.density_maps,
        &maps.uncertainty_maps,
        &[],
        &maps.converged_map,
        &maps.isotope_labels,
        None,
    )
    .unwrap_err();
    assert!(error.to_string().contains("invalid label for group-2"));
    assert!(!direct.exists());
    let composed = invalid.path().join("é_density.tiff");
    std::fs::write(&composed, []).unwrap();
    if invalid.path().join("e\u{301}_density.tiff").exists() {
        let target = tempfile::tempdir().unwrap();
        state.export_directory = Some(target.path().to_owned());
        state.export_format = crate::state::ExportFormat::Tiff;
        Arc::make_mut(state.spatial_result.as_mut().unwrap()).isotope_labels =
            ["é", "e\u{301}", "W"].map(String::from).to_vec();
        feedback::export(state);
        let detail = &state.notices.latest.detail;
        assert!(detail.contains("Duplicate density filename"), "{detail}");
        assert!(target.path().read_dir().unwrap().next().is_none());
    }
}

fn check_model_jobs(map: std::sync::Arc<crate::fit_display::MapDisplay>) {
    use crate::state::{AppState, ExportFormat, SaveDataMode};
    let dir = tempfile::tempdir().unwrap();
    let path = copy_fixture(dir.path(), "single-pixel.h5");
    let mut project = nereids_analysis::load_project(&path).unwrap();
    project.temperature_model = "lab model".into();
    let original = std::fs::read(&path).unwrap();
    let error = nereids_io::project::save_project(&path, &project).unwrap_err();
    assert!(error.to_string().contains("/config@analysis_mode"));
    assert_eq!(std::fs::read(&path).unwrap(), original);
    let path = dir.path().join("model.nrd.h5");
    nereids_io::project::save_project(&path, &project).unwrap();
    let open = |path: &std::path::Path| {
        let mut state = AppState::default();
        crate::project::load_project_from_path(&mut state, path);
        crate::jobs::wait(&mut state);
        assert_eq!(state.temperature_model, "lab model");
        let detail = &state.notices.latest.detail;
        assert!(
            detail.contains("lab model") && detail.contains(nereids_analysis::TEMPERATURE_MODEL),
            "{detail}"
        );
        state
    };
    let mut state = open(&path);
    let out = dir.path().join("saved.nrd.h5");
    crate::project::on_save_project_picked(&mut state, out.clone(), SaveDataMode::Linked);
    crate::jobs::wait(&mut state);
    let mut state = open(&out);
    assert!(map.report.is_none());
    state.spatial_result = Some(map);
    state.export_directory = Some(dir.path().to_owned());
    for format in [ExportFormat::Tiff, ExportFormat::Hdf5] {
        state.export_format = format;
        feedback::export(&mut state);
    }
    assert_eq!(
        std::fs::read_to_string(dir.path().join("temperature-model.txt")).unwrap(),
        "lab model"
    );
    let file = hdf5::File::open(dir.path().join("nereids_results.hdf5")).unwrap();
    let label = file
        .dataset("temperature")
        .unwrap()
        .attr("temperature_model")
        .unwrap();
    assert_eq!(
        label
            .read_scalar::<hdf5::types::VarLenUnicode>()
            .unwrap()
            .as_str(),
        "lab model"
    );
}
