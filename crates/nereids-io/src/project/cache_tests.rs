use super::tests::load_project;
use super::{PROJECT_SCHEMA_VERSION, ProjectSnapshot, save_project};
use hdf5::types::VarLenUnicode;
use nereids_endf::parser::parse_endf;

#[test]
fn obsolete_rml_cache_drops_only_its_isotope() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed-cache.nrd.h5");
    let iron = parse_endf(include_str!("../../../../tests/data/rml/Fe-56-lrf7.endf")).unwrap();
    let mut expected = serde_json::to_value(&iron).unwrap();
    expected["evaluation"]["embedded"] = true.into();
    let project = ProjectSnapshot {
        schema_version: PROJECT_SCHEMA_VERSION.into(),
        flight_path_m: 15.3,
        isotope_z: vec![74, 26],
        isotope_a: vec![182, 56],
        isotope_symbol: vec!["W-182".into(), "Fe-56".into()],
        isotope_density: vec![0.1, 0.2],
        isotope_enabled: vec![true, true],
        endf_cache: vec![("Fe-56".into(), iron)],
        ..ProjectSnapshot::default()
    };
    save_project(&path, &project).unwrap();
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let group = file.create_group("endf_cache/W-182").unwrap();
        let json: VarLenUnicode = include_str!("../../../../tests/data/rml/W-182-cache.json")
            .parse()
            .unwrap();
        group
            .new_dataset::<VarLenUnicode>()
            .shape(())
            .create("resonance_data")
            .unwrap()
            .write_scalar(&json)
            .unwrap();
    }
    let loaded = load_project(&path).unwrap();
    assert_eq!(loaded.isotope_symbol, project.isotope_symbol);
    assert_eq!(loaded.flight_path_m, project.flight_path_m);
    assert_eq!(
        loaded.endf_cache_notices,
        ["Dropped the obsolete LRF=7 cache for W-182. Its ENDF data will be fetched when needed."]
    );
    assert_eq!(loaded.endf_cache.len(), 1);
    assert_eq!(loaded.endf_cache[0].0, "Fe-56");
    assert_eq!(
        serde_json::to_value(&loaded.endf_cache[0].1).unwrap(),
        expected
    );
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let data = file.dataset("endf_cache/Fe-56/resonance_data").unwrap();
        let original = data.read_scalar::<VarLenUnicode>().unwrap();
        let mut record: serde_json::Value = serde_json::from_str(original.as_str()).unwrap();
        record["evaluation"]["source"] = "FutureLibrary".into();
        data.write_scalar(&record.to_string().parse::<VarLenUnicode>().unwrap())
            .unwrap();
    }
    let reopened = load_project(&path).unwrap();
    assert!(reopened.load_notice.unwrap().contains("FutureLibrary"));
    assert_eq!(
        reopened.endf_cache[0].1.evaluation.source,
        crate::records::EvaluationSource::Unknown
    );
}
