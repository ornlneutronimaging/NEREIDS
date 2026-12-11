use super::*;
use ndarray::array;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data/io")
        .join(name)
}

#[test]
fn pages_and_frames() {
    let expected = array![
        [[1., 2., 3.], [4., 5., 6.]],
        [[7., 8., 9.], [10., 11., 12.]]
    ];
    for (name, files) in [("pages.tif", 1), ("frames", 2)] {
        let (counts, info) = load(&fixture(name), None, &TiffOptions::default()).unwrap();
        assert_eq!(counts, expected);
        assert_eq!(info.n_files, files);
    }

    let dir = tempfile::tempdir().unwrap();
    for chunk in [2, 7] {
        for index in [2, 10] {
            std::fs::copy(
                fixture(&format!(
                    "frames/scan_1_{}.tif",
                    if chunk == 2 { index } else { 12 - index }
                )),
                dir.path().join(format!("scan_{chunk}_{index}.tif")),
            )
            .unwrap();
        }
    }
    let (counts, info) = load(dir.path(), Some("scan_*.tif"), &TiffOptions::default()).unwrap();
    assert_eq!(
        counts,
        array![
            [[8., 10., 12.], [14., 16., 18.]],
            [[8., 10., 12.], [14., 16., 18.]]
        ]
    );
    assert_eq!(info.chunk_ids, [2, 7]);
    assert!(info.chunks_summed);
}

#[test]
fn invalid_tiff_inputs() {
    for (name, pattern, message) in [
        ("ragged.tif", None, "Dimension mismatch at frame 1"),
        ("bad_pixel.tif", None, "Bad pixel value NaN"),
        ("frames", Some("absent*"), "No files matching"),
    ] {
        let err = load(&fixture(name), pattern, &TiffOptions::default()).unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    }
}

#[test]
fn unsummed_frame_order() {
    let dir = tempfile::tempdir().unwrap();
    for chunk in [2, 10] {
        for frame in [2, 10] {
            std::fs::copy(
                fixture(&format!("frames/scan_1_{frame}.tif")),
                dir.path().join(format!("scan_{chunk}_{frame}.tif")),
            )
            .unwrap();
        }
    }
    let options = TiffOptions {
        sum_chunks: false,
        ..Default::default()
    };
    for expected in [vec![1., 7., 1., 7.], vec![1., 7., 7.]] {
        let (cube, _) = load(dir.path(), None, &options).unwrap();
        assert_eq!(cube.slice(s![.., 0, 0]).to_vec(), expected);
        if expected.len() == 4 {
            std::fs::remove_file(dir.path().join("scan_10_2.tif")).unwrap();
        }
    }
}

#[test]
fn numbered_legacy_frames() {
    let dir = tempfile::tempdir().unwrap();
    for frame in [2, 10] {
        std::fs::copy(
            fixture(&format!("frames/scan_1_{frame}.tif")),
            dir.path().join(format!("img_{frame}.tif")),
        )
        .unwrap();
    }
    let (cube, _) = load(dir.path(), None, &TiffOptions::default()).unwrap();
    assert_eq!(cube.slice(s![.., 0, 0]).to_vec(), [1., 7.]);
    std::fs::copy(
        fixture("frames/scan_1_2.tif"),
        dir.path().join("unknown.tif"),
    )
    .unwrap();
    assert!(load(dir.path(), None, &TiffOptions::default()).is_err());
}
