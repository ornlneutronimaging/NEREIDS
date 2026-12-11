fn main() {
    let snap = nereids_io::project::ProjectSnapshot {
        schema_version: "1.0".into(),
        created_utc: "2026-01-01T00:00:00Z".into(),
        software_version: "0.3.0".into(),
        fitting_type: "single".into(),
        data_type: "transmission".into(),
        flight_path_m: 18.,
        endf_library: "ENDF/B-VIII.1".into(),
        solver_method: "lm".into(),
        temperature_k: 321.,
        max_iter: 125,
        lm_background_enabled: Some(true),
        kl_background_enabled: Some(true),
        kl_c_ratio: Some(2.),
        kl_enable_polish_override: Some(Some(true)),
        ..Default::default()
    };
    nereids_io::project::save_project(std::path::Path::new("crates/nereids-io/tests/data/project-v1.h5"), &snap).unwrap();
}
