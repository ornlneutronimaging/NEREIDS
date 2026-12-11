use super::*;
use SpectrumFormat::{AxisValues, FrameStartsSeconds};

#[test]
fn axis_units_and_final_width() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("axis.txt");
    std::fs::write(
        &path,
        "# frame starts\ns,counts\n0,2\n0.000064,3\n0.000192,5\n",
    )
    .unwrap();
    assert_eq!(
        read(&path, FrameStartsSeconds, Some(3)).unwrap(),
        [0., 64., 192., 320.]
    );
    std::fs::write(&path, "1\n4\n9\n").unwrap();
    for frames in [2, 3] {
        assert_eq!(read(&path, AxisValues, Some(frames)).unwrap(), [1., 4., 9.]);
    }
}

#[test]
fn invalid_spectrum_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("axis.txt");
    for (text, format, frames) in [
        ("1\nNaN\n", AxisValues, None),
        ("1\n1\n", AxisValues, None),
        ("1\nbad\n", AxisValues, None),
        ("1\n", AxisValues, None),
        ("-1\n1\n", FrameStartsSeconds, None),
        ("1e302\n1e303\n", FrameStartsSeconds, None),
        ("1e301\n1.2e302\n", FrameStartsSeconds, None),
        (
            "1.5000000000000022\n1.5000000000000024\n",
            FrameStartsSeconds,
            Some(2),
        ),
        ("1\n3\n", FrameStartsSeconds, Some(3)),
    ] {
        std::fs::write(&path, text).unwrap();
        assert!(read(&path, format, frames).is_err(), "{text}");
    }
}
