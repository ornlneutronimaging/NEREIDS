from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent


def histogram(name, counts, axis, mask=None):
    with h5py.File(ROOT / name, "w") as file:
        group = file.create_group("entry/histogram")
        group.attrs["flight_path_m"] = 20.0
        group.create_dataset("counts", data=counts)
        times = group.create_dataset("time_of_flight", data=axis)
        times.attrs["units"] = "ns"
        if mask is not None:
            file.create_dataset("entry/pixel_masks/dead", data=np.asarray(mask, dtype="uint8"))


def write_events(path):
    with h5py.File(path, "w") as file:
        entry = file.create_group("entry")
        entry.attrs["flight_path_m"] = 10.
        event = entry.create_group("neutrons")
        event["event_time_offset"] = np.array([1500, 2500, 2500], dtype="u8")
        event["x"], event["y"] = [0., 1., 1.], [0., 0., 0.]
        entry["duration"] = np.array([3.], dtype="f4")
        log = entry.create_group("DASlogs/pause")
        log["time"], log["value"] = [0., 1., 2.], [0., 1., 0.]
        bank = entry.create_group("monitor")
        bank["event_time_zero"], bank["event_time_offset"] = [0., 1., 2.], [1.5, 2.5, 2.5]
        bank["event_time_zero"].attrs["units"] = np.bytes_("second")
        bank["event_time_offset"].attrs["units"] = np.bytes_("microsecond")
        bank["event_index"] = np.array([0, 1, 2], dtype="u8")


def generate():
    import tifffile

    write_events(ROOT / "events.h5")
    frames = np.arange(1, 13, dtype=np.uint16).reshape(2, 2, 3)
    tifffile.imwrite(ROOT / "pages.tif", frames, photometric="minisblack", metadata=None)
    folder = ROOT / "frames"
    folder.mkdir(exist_ok=True)
    for frame, index in zip(frames, (2, 10), strict=True):
        tifffile.imwrite(folder / f"scan_1_{index}.tif", frame, metadata=None)
    tifffile.imwrite(ROOT / "bad_pixel.tif", [[float("nan")]], dtype="float32", metadata=None)
    with tifffile.TiffWriter(ROOT / "ragged.tif") as writer:
        for width in (2, 3):
            writer.write(np.ones((1, width), dtype=np.uint8), metadata=None)

    counts = np.arange(1, 17, dtype=np.uint16).reshape(2, 2, 2, 2)
    edges = [1000.0, 3000.0, 9000.0]
    histogram("angles.h5", counts, edges, mask=[[0, 1], [0, 0]])
    histogram("bad_mask.h5", counts, edges, mask=[[0, 1]])
    histogram("empty_axis.h5", counts[:, :0], edges)
    histogram("bad_rank.h5", counts[0], edges)
    histogram("bad_axis.h5", counts, edges + [10000.0])
    histogram("bad_time.h5", counts, [1000.0, 3000.0, np.inf])
    invalid = counts.astype(float)
    invalid[0, 0, 0, 1] = np.nan
    histogram("bad_counts.h5", invalid, edges)


if __name__ == "__main__":
    generate()
