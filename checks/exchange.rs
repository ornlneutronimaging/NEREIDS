
struct ReviewStore(String);
impl eframe::Storage for ReviewStore {
    fn get_string(&self, _: &str) -> Option<String> { Some(self.0.clone()) }
    fn set_string(&mut self, _: &str, s: String) { self.0 = s; }
    fn flush(&mut self) {}
}

fn review_dump(file: &std::path::Path) -> serde_json::Value {
    match nereids_analysis::load_project(file) {
        Err(e) => serde_json::json!({"load_error": e.to_string()}),
        Ok(snap) => serde_json::json!({
            "fit_input": snap.fit_input,
            "temperature_k": snap.temperature_k,
            "fit_temperature": snap.fit_temperature,
            "load_notice": snap.load_notice,
            "transmission": snap.transmission,
            "counts": snap.counts,
            "fit": snap.reports.fit.as_deref(),
            "map": snap.reports.map.as_deref(),
            "calibration": snap.reports.calibration,
            "inputs": snap.reports.inputs,
            "map_rois": snap.reports.map_rois,
            "calibration_record": snap.calibration,
        }),
    }
}

fn review_gui(state: &crate::state::AppState, root: &str) -> serde_json::Value {
    serde_json::json!({
        "temperature_k": state.temperature_k,
        "fit_temperature": state.fit_temperature,
        "fit_input": format!("{:?}", state.fit_input),
        "transmission_T": state.transmission_settings.spectrum.temperature,
        "counts_T": state.counts_settings.spectrum.temperature,
        "notice_summary": state.notices.latest.summary.replace(root, "<DIR>"),
        "notice_detail": state.notices.latest.detail.replace(root, "<DIR>"),
        "has_pixel_report": state.pixel_fit_result.as_ref().and_then(|r| r.report.clone()).is_some(),
        "has_map_report": state.spatial_result.as_ref().and_then(|r| r.report.clone()).is_some(),
        "density_starts": state.isotope_entries.iter().map(|e| e.initial_density).collect::<Vec<_>>(),
        "has_calibration": state.calibration.is_some(),
        "has_calibration_report": state.calibration_report.is_some(),
        "extra": review_extra(state),
    })
}

fn review_put(dir: &std::path::Path, name: &str, v: &serde_json::Value) {
    std::fs::write(dir.join(name), serde_json::to_vec_pretty(v).unwrap()).unwrap();
}

fn review_load(file: &std::path::Path) -> NereidsApp {
    let mut app = NereidsApp::new(&egui::Context::default(), None);
    crate::project::load_project_from_path(&mut app.state, file);
    crate::jobs::wait(&mut app.state);
    app
}

#[test]
fn review_open_fixtures() {
    let src = std::path::PathBuf::from(std::env::var("REVIEW_IN").unwrap());
    let out = std::path::PathBuf::from(std::env::var("REVIEW_OUT").unwrap());
    let src_s = src.to_str().unwrap().to_owned();
    let out_s = out.to_str().unwrap().to_owned();
    let mut files: Vec<_> = std::fs::read_dir(&src).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    for file in &files {
        let fname = file.file_name().unwrap().to_str().unwrap().to_owned();
        if let Some(name) = fname.strip_suffix(".nrd.h5") {
            review_put(&out, &format!("{name}.lib.json"), &review_dump(file));
            let mut app = review_load(file);
            let state = &mut app.state;
            review_put(&out, &format!("{name}.gui.json"), &review_gui(state, &src_s));
            let resaved = out.join(format!("{name}.resaved.nrd.h5"));

            crate::project::on_save_project_picked(state, resaved.clone(), crate::state::SaveDataMode::Embedded);
            crate::jobs::wait(state);
            if resaved.exists() {
                review_put(&out, &format!("{name}.resaved.lib.json"), &review_dump(&resaved));
                let again = review_load(&resaved);
                review_put(&out, &format!("{name}.resaved.gui.json"), &review_gui(&again.state, &out_s));
            } else {
                review_put(&out, &format!("{name}.resaved.lib.json"), &serde_json::json!({"save_error": state.notices.latest.detail}));
            }
            let mut app = review_load(file);
            let state = &mut app.state;
            review_enter(state);
            let entered = out.join(format!("{name}.entered.nrd.h5"));

            crate::project::on_save_project_picked(state, entered.clone(), crate::state::SaveDataMode::Embedded);
            crate::jobs::wait(state);
            if entered.exists() {
                review_put(&out, &format!("{name}.entered.lib.json"), &review_dump(&entered));
                let again = review_load(&entered);
                review_put(&out, &format!("{name}.entered.gui.json"), &review_gui(&again.state, &out_s));
            }
        } else if fname.starts_with("session") && fname.ends_with(".ron") {
            let name = fname.strip_suffix(".ron").unwrap();
            let store = ReviewStore(std::fs::read_to_string(file).unwrap());
            let v = match eframe::get_value::<crate::state::SessionCache>(&store, "session") {
                None => serde_json::json!({"session": "rejected"}),
                Some(cache) => {
                    let mut state = crate::state::AppState::default();
                    cache.apply_to(&mut state);
                    let mut again = ReviewStore(String::new());
                    let resaved = crate::state::SessionCache::from_state(&state);
                    if let Some(c) = &resaved { eframe::set_value(&mut again, "session", c); }
                    let mut state2 = crate::state::AppState::default();
                    if let Some(c) = eframe::get_value::<crate::state::SessionCache>(&again, "session") { c.apply_to(&mut state2); }
                    serde_json::json!({
                        "decoded": serde_json::to_value(&cache).unwrap(),
                        "temperature_k": state.temperature_k,
                        "notice_summary": state.notices.latest.summary,
                        "notice_detail": state.notices.latest.detail,
                        "extra": review_extra(&state),
                        "resaved_text": again.0,
                        "resaved_temperature_k": state2.temperature_k,
                        "resaved_notice_detail": state2.notices.latest.detail,
                        "resaved_extra": review_extra(&state2),
                    })
                }
            };
            review_put(&out, &format!("{name}.json"), &v);
        }
    }
}

#[test]
fn review_derived_v1() {
    let out = std::path::PathBuf::from(std::env::var("REVIEW_OUT").unwrap());
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/nereids-io/tests/data/project-v1.h5");
    let mut rows = Vec::new();
    for (name, t, free) in [("v1_321_asis", None, None), ("v1_296", Some(296.0f64), None), ("v1_293p6", Some(293.6), None), ("v1_293p6_free", Some(293.6), Some(true)), ("v1_296_free", Some(296.0), Some(true))] {
        let file = out.join(format!("{name}.nrd.h5"));
        std::fs::copy(&src, &file).unwrap();
        {
            let h = hdf5::File::open_rw(&file).unwrap();
            let g = h.group("config/solver").unwrap();
            if let Some(t) = t { g.attr("temperature_k").unwrap().write_scalar(&t).unwrap(); }
            if let Some(f) = free { g.attr("fit_temperature").unwrap().write_scalar(&u8::from(f)).unwrap(); }
        }
        let d = review_dump(&file);
        rows.push(serde_json::json!({"case": name, "temperature_k": d["temperature_k"], "fit_temperature": d["fit_temperature"],
            "counts_T": d["counts"]["spectrum"]["temperature"], "transmission_T": d["transmission"]["spectrum"]["temperature"],
            "load_notice": d["load_notice"], "load_error": d["load_error"]}));
    }
    let base = std::path::PathBuf::from(std::env::var("REVIEW_IN").unwrap()).join("session_293p6.ron");
    if let Ok(text) = std::fs::read_to_string(base) {
        for t in ["296.0", "293.6"] {
            let store = ReviewStore(text.replace("temperature_k:293.6", &format!("temperature_k:{t}")));
            let mut state = crate::state::AppState::default();
            let ok = eframe::get_value::<crate::state::SessionCache>(&store, "session").map(|c| c.apply_to(&mut state)).is_some();
            rows.push(serde_json::json!({"case": format!("session_{t}"), "decoded": ok, "temperature_k": state.temperature_k,
                "notice_detail": state.notices.latest.detail}));
        }
    }
    review_put(&out, "derived.json", &serde_json::Value::Array(rows));
}

fn review_extra(state: &crate::state::AppState) -> serde_json::Value {
    serde_json::json!({"reference": state.reference,
        "reference_groups": state.reference_groups.iter().map(|g| (g.name.clone(), g.members.clone())).collect::<Vec<_>>()})
}
fn review_active_groups(state: &crate::state::AppState) -> Vec<nereids_analysis::FitGroup> {
    match state.fit_input {
        FitInput::RawCounts => crate::panel_settings::counts(state),
        FitInput::NormalizedTransmission => crate::panel_settings::transmission(state),
    }.spectrum.groups
}
fn review_enter(state: &mut crate::state::AppState) {
    state.temperature_k = Some(293.6);
    let groups = review_active_groups(state);
    state.reference.temperature_k = Some(293.6);
    state.reference.densities = vec![Some(1e-3); groups.len()];
    state.reference_groups = groups;
}
#[test]
fn review_session_reference_flow() {
    let src = std::path::PathBuf::from(std::env::var("REVIEW_IN").unwrap()).join("cal_T312_d0p08.nrd.h5");
    let out = std::path::PathBuf::from(std::env::var("REVIEW_OUT").unwrap());
    let mut app = review_load(&src);
    let state = &mut app.state;
    review_enter(state);
    let mut store = ReviewStore(String::new());
    eframe::set_value(&mut store, "session", &crate::state::SessionCache::from_state(state).unwrap());
    std::fs::write(out.join("session_with_reference.ron"), &store.0).unwrap();
    let mut resumed = crate::state::AppState::default();
    eframe::get_value::<crate::state::SessionCache>(&store, "session").unwrap().apply_to(&mut resumed);
    let after_resume = review_extra(&resumed);
    let resume_notice = resumed.notices.latest.detail.clone();
    let matches = resumed.reference_matches(&review_active_groups(&resumed));
    resumed.hdf5_path = Some(out.join("absent-run.nxs.h5"));
    crate::guided::load::load_hdf5_histogram(&mut resumed);
    let after_load = review_extra(&resumed);
    review_put(&out, "session_reference_flow.json", &serde_json::json!({
        "stored_text_has_reference": store.0.contains("reference:"),
        "after_resume": after_resume, "matches_groups_after_resume": matches, "resume_notice": resume_notice,
        "after_load_attempt": after_load, "load_notice": resumed.notices.latest.detail,
    }));
}


#[test]
fn linked_exchange() {
    let input=std::path::PathBuf::from(std::env::var_os("LINKED_FIXTURES").unwrap());
    let dest=std::path::PathBuf::from(std::env::var_os("REVIEW_OUT").unwrap());
    for name in ["counts","transmission"] {
        let path=input.join(format!("{name}.nrd.h5"));
        let mut app=review_load(&path);
        let s=&mut app.state;
        let saved=dest.join(format!("linked-{name}.nrd.h5"));
        crate::project::on_save_project_picked(s,saved.clone(),crate::state::SaveDataMode::Linked);
        crate::jobs::wait(s);
        for f in [&path,&saved] {
            let app=review_load(f);
            let state=&app.state;
            assert!(state.sample_data.is_none());
            assert_eq!(state.sample_path.as_ref().unwrap(),&input.join("sample.tif"));
            if name=="counts" {
                assert_eq!(state.axis.values,[221.,221.25,221.5,221.75,222.]);
                assert!(state.normalized.is_none());
                assert_eq!(state.open_beam_path.as_ref().unwrap(),&input.join("open.tif"));
            } else {
                assert_eq!(state.normalized.as_ref().unwrap().transmission[[0,0,0]],50.);
                assert_eq!(state.spectrum_path.as_ref().unwrap(),&input.join("centers.txt"));
            }
        }
    }
}
