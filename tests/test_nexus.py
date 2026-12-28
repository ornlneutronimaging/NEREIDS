from pathlib import Path

import numpy as np
import pytest

import nereids as nr

DATA = Path(__file__).parent / "data"


def test_probe_nexus():
    meta = nr.probe_nexus(str(DATA / "io/angles.h5"))
    assert meta.has_histogram and list(meta.histogram_shape) == [2, 2, 2, 2]


def test_load_nexus_histogram(tmp_path):
    data = nr.load_nexus_histogram(str(DATA / "io/angles.h5"), "select", 1)
    np.testing.assert_array_equal(data.counts, np.arange(9, 17).reshape(2, 2, 2).transpose(2, 0, 1))
    np.testing.assert_array_equal(data.tof_edges_us, [1., 3., 9.])
    assert data.flight_path_m == 20.

    import h5py
    path = tmp_path / "centers.h5"
    with h5py.File(path, "w") as f:
        h = f.create_group("entry/histogram")
        h["counts"] = np.ones((1, 1, 1, 2))
        h["time_of_flight"] = [1000., 3000.]
    with pytest.warns(UserWarning, match="Time-of-flight axis unit missing. Read as nanoseconds."):
        data = nr.load_nexus_histogram(str(path))
    assert data.time_note == "Time-of-flight axis unit missing. Read as nanoseconds."
    assert data.tof_axis_kind == "centers"
    assert data.tof_edges_us is None
    np.testing.assert_array_equal(data.tof_centers_us, [1., 3.])
    missing = str(tmp_path / "absent.h5")
    for load, args in [(nr.probe_nexus, ()), (nr.load_nexus_histogram, ()),
                       (nr.load_nexus_events, (2, 1., 3., 1, 2)),
                       (nr.load_nexus_bank_spectrum, ("monitor", 2, 1., 3.))]:
        with pytest.raises(FileNotFoundError):
            load(missing, *args)


@pytest.fixture
def events():
    return str(DATA / "io/events.h5")


def test_load_nexus_events(events, tmp_path):
    import h5py
    import shutil

    with pytest.warns(UserWarning, match="Time-of-flight axis unit missing"):
        data = nr.load_nexus_events(events, 2, 1., 3., 1, 2)
    np.testing.assert_array_equal(data.counts, [[[1, 0]], [[0, 2]]])
    np.testing.assert_array_equal(data.tof_edges_us, [1., 2., 3.])
    path = shutil.copy(events, tmp_path)
    for value in (np.bytes_("12.5"), " 1.25e1 ", [b"12.5"]):
        with h5py.File(path, "r+") as f:
            f["entry"].attrs["flight_path_m"] = value
        assert nr.probe_nexus(path).flight_path_m == 12.5
        with pytest.warns(UserWarning, match="Time-of-flight axis unit missing"):
            assert nr.load_nexus_events(path, 2, 1., 3., 1, 2).flight_path_m == 12.5
    for value in ("NaN", np.bytes_("inf"), "10 20", ["10", "20"]):
        with h5py.File(path, "r+") as f:
            f["entry"].attrs["flight_path_m"] = value
        with pytest.raises(ValueError, match=r"/entry.*flight_path_m.*one finite number"):
            nr.probe_nexus(path)


def test_load_nexus_bank_spectrum(events):
    data = nr.load_nexus_bank_spectrum(events, "monitor", 2, 1., 3., [(0., 1.), (2., 3.)])
    np.testing.assert_array_equal(data.counts, [1, 1])
    assert (data.pulses_total, data.pulses_kept) == (3, 2)


def test_read_run_log(events):
    log = nr.read_run_log(events, "pause")
    np.testing.assert_array_equal(log.times, [0., 1., 2.])
    np.testing.assert_array_equal(log.values, [0., 1., 0.])


def test_run_health(events):
    assert nr.run_health(events).pause_fraction == pytest.approx(1 / 3)


def test_intervals_where():
    assert nr.intervals_where([0., 1., 2.], [0., 1., 0.], 3., min_value=1.) == [(1., 2.)]


def test_intervals_intersect():
    assert nr.intervals_intersect([(0., 2.), (4., 5.)], [(1., 4.)]) == [(1., 2.)]


def test_readers_release_gil(events):
    import sys
    import threading
    import time

    calls = [lambda: nr.nereids._read_tiff(str(DATA / "io/pages.tif"), None, True, "allow"),
             lambda: nr.load_nexus_histogram(str(DATA / "io/angles.h5"), "sum"),
             lambda: nr.load_nexus_events(events, 2, 1., 3., 1, 2),
             lambda: nr.probe_nexus(events),
             lambda: nr.read_run_log(events, "pause"),
             lambda: nr.load_nexus_bank_spectrum(events, "monitor", 2, 1., 3.)]
    previous = sys.getswitchinterval()
    try:
        sys.setswitchinterval(10.)
        for read in calls:
            ready, start, ran = (threading.Event() for _ in range(3))
            def witness():
                ready.set()
                start.wait()
                ran.set()
            thread = threading.Thread(target=witness)
            thread.start()
            ready.wait()
            start.set()
            deadline = time.monotonic() + .2
            while not ran.is_set() and time.monotonic() < deadline:
                read()
            observed = ran.is_set()
            thread.join()
            assert observed
    finally:
        sys.setswitchinterval(previous)
