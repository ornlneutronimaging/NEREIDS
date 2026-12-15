import h5py
import numpy as np
import pytest

from nereids.mcp import workflow


def check_archive_names(tmp_path, iron):
    path = tmp_path / "paired.NPZ"
    with path.open("wb") as target:
        np.savez(target, sample_counts=np.full((4, 1, 1), 40), open_beam_counts=np.full((4, 1, 1), 100),
                 tof_edges_us=np.arange(100., 105.))
    data = dict(kind="counts", path=path.name, flight_path_m=10., delay_us=0., pc_ratio=1., detect_pixels=False)
    config = dict(data=data, resolution="none", isotopes=[iron], fit=dict(temperature_k=0.))
    manifest = {"frontmatter": {"analysis": config}}
    assert workflow._inputs(tmp_path, manifest, True)[3] == "counts"
    data["mask_path"] = "excluded.npy"
    with pytest.raises(ValueError, match="mask_path"):
        workflow._inputs(tmp_path, manifest, True)
    del data["mask_path"]
    spec = dict(iron["synthetic_resonance"], z=72, a=177, awr=176.)
    config["isotopes"] = [dict(iron, isotope=name, synthetic_resonance=spec) for name in ("Hf 177", "Hf-177")]
    with pytest.raises(ValueError, match="Hf_177"):
        workflow._inputs(tmp_path, manifest, True)


def check_nexus_masks(tmp_path, iron):
    check_archive_names(tmp_path, iron)
    meta = dict(kind="nexus", sample_path="s.h5", open_beam_path="o.h5", flight_path_m=10.,
                delay_us=0., pc_ratio=1., detect_pixels=False)
    fit = dict(fix_densities=True, temperature_k=0., normalization=[(1., .1, 2.), 0., 0.])
    config = dict(data=meta, fit=fit, resolution="none", isotopes=[iron])
    manifest = {"frontmatter": {"analysis": config}}
    for left, right in [(True, False), (False, True), (True, True)]:
        for name, counts, dead in [("s.h5", [40, 90], left), ("o.h5", [100, 100], right)]:
            with h5py.File(tmp_path / name, "w") as f:
                f["entry/histogram/counts"] = np.broadcast_to(np.array(counts)[None, None, :, None], (1, 1, 2, 4))
                axis = "entry/histogram/time_of_flight"
                sample = name == "s.h5"
                f[axis] = np.arange(102., 107.) * 1000 if sample else np.arange(100., 105.)
                f[axis].attrs["units"] = "ns" if sample else "us"
                if sample:
                    f["entry"].attrs["tof_offset_ns"] = 2000.
                f["entry/pixel_masks/dead"] = np.array([[0, dead]], dtype="uint8")
        meta["dead_pixels"] = None
        result = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
        assert result["normalization"][0] == pytest.approx(.4)
        assert result["masked_pixels_on_detector"] == 1
        meta["dead_pixels"] = [[False, False]]
        mapped = workflow._process_density_map(tmp_path, manifest, tmp_path, None)
        assert mapped["status_counts"]["masked"] == 1
        with np.load(mapped["output_npz"]) as archive:
            np.testing.assert_array_equal(archive["status"], [[1, 0]])


def check_roles(tmp_path, iron):
    fit = dict(fix_densities=True, temperature_k=0., normalization=[(1., .1, 2.), 0., 0.])
    meta = dict(kind="transmission_npz", path="input.txt")
    config = dict(data=meta, fit=fit, resolution="none", isotopes=[iron])
    manifest = {"frontmatter": {"analysis": config}}
    np.savetxt(tmp_path / "input.txt", [[52., .6, .01], [51., .75, .02], [50., 1., .01]])
    with pytest.warns(UserWarning, match="transmission_text"):
        result = workflow._process_single_spectrum(tmp_path, manifest, tmp_path)
    assert result["inputs_used"]["data_kind"] == "transmission_text"
    assert result["normalization"][0] == pytest.approx((4 * .6 + .75 + 4 * 1.) / 9)
    meta["kind"] = "transmission_text"
    for key, value in [("transmission_column", -1), ("energy_column", .5), ("uncertainty_column", 4),
                       ("transmission_column", True), ("transmission_column", 2)]:
        meta[key] = value
        with pytest.raises(ValueError, match="column"):
            workflow._inputs(tmp_path, manifest, False)
        del meta[key]
    np.savez(tmp_path / "pair.npz", sample_counts=[40] * 4, open_beam_counts=[100] * 4,
             tof_edges_us=np.arange(100., 105.), pc_ratio=1.)
    meta.update(kind="counts", path="pair.npz", delay_us=0., flight_path_m=10., pc_ratio=1.)
    meta["open_beam_key"] = "sample_counts"
    with pytest.raises(ValueError, match="distinct"):
        workflow._inputs(tmp_path, manifest, False)
    del meta["open_beam_key"]
    for field, key in [(fit, "c"), (meta, "pc_ratio")]:
        field[key] = 2.
        with pytest.raises(ValueError, match="pc_ratio"):
            workflow._inputs(tmp_path, manifest, False)
        field[key] = 1.
    assert workflow._process_single_spectrum(tmp_path, manifest, tmp_path)["normalization"][0] == pytest.approx(.4)
