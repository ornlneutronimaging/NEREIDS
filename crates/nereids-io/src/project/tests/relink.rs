use super::*;

pub(super) fn check() {
    let dir = tempfile::tempdir().unwrap();
    let old = dir.path().join("first.dat");
    let new = dir.path().join("second.dat");
    let path = dir.path().join("project.h5");
    std::fs::write(&old, b"a").unwrap();
    std::fs::write(&new, b"a").unwrap();
    let mut s = minimal_snapshot();
    s.data_mode = "linked".into();
    s.input_mode = "hdf5_histogram".into();
    s.sample_path = None;
    s.open_beam_path = None;
    s.spectrum_path = None;
    let name = Some(new.to_string_lossy().into_owned());
    let source = Some(sources::Source::from_bytes(&old, b"a"));
    s.hdf5_path = name.clone();
    s.sources.sample = source.clone();
    save_project(&path, &s).unwrap();
    assert!(load_project(&path).unwrap().load_notice.is_none());
    std::fs::write(&new, b"b").unwrap();
    let warning = load_project(&path).unwrap().load_notice.unwrap();
    assert!(warning.contains("second.dat"));
    for role in 0..3 {
        let mut t = load_project(&path).unwrap();
        t.hdf5_path = None;
        t.sources = Default::default();
        match role {
            0 => {
                t.hdf5_ob_path = name.clone();
                t.sources.beam = source.clone();
            }
            1 => {
                t.spectrum_path = name.clone();
                t.sources.spectrum = source.clone();
            }
            _ => {
                t.tabulated_path = name.clone();
                t.sources.pulse = source.clone();
            }
        }
        assert!(
            sources::Sources::with_baselines(&t)
                .warning(true)
                .unwrap()
                .contains("second.dat")
        );
    }
}
