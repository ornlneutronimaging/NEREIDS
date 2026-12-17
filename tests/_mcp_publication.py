import errno
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from nereids.mcp import server


def check_publication(root, mode, failure, monkeypatch, iron):
    root.mkdir()
    spatial = mode == "density_map"
    archive = "nereids_density_map.npz" if spatial else "nereids_spectrum_fit.npz"
    summary = "nereids_mcp_result.json"
    data = archive if failure == "fit" else "counts.npz"
    calibration = summary if failure != "summary" else "calibration.json"
    shape = (3, 1, 2) if spatial else (3,)
    np.savez(root / data, sample_counts=np.full(shape, 45), open_beam_counts=np.full(shape, 100),
             tof_edges_us=[100., 101., 102., 103.])
    (root / calibration).write_text(json.dumps(dict(t0_us=0., flight_path_m=10., gaussian=[0., 0., 0.],
                                                   covariance_roles=[], values=[], active_bounds=[], covariance=[])))
    isotopes = [iron]
    if spatial:
        (root / archive).write_bytes((Path(__file__).parent / "data/endf/Hf-177.endf").read_bytes())
        isotopes = [dict(endf_file=archive, initial_density=0.)]
    config = dict(mode=mode, output_dir=".", isotopes=isotopes,
                  data=dict(kind="counts", path=data, pc_ratio=1., flight_path_m=10., delay_us=0.),
                  fit=dict(fix_densities=True, temperature_k=0., calibration=calibration,
                           normalization=[[1., .1, 2.], 0., 0.]))
    manifest = root / "analysis.json"
    manifest.write_text(json.dumps(config))

    def run():
        return server.process_resonance_dataset(str(manifest))

    def complete(reply, number):
        assert reply["success"], reply
        folder = root / f"nereids_fit_{number}"
        assert reply["fit_dir"] == str(folder)
        assert reply["summary_json"] == str(folder / summary)
        assert reply["results"]["output_npz"] == str(folder / archive)
        saved = json.loads((folder / summary).read_text())
        assert saved["results"] == reply["results"] | {"output_npz": archive}
        with np.load(folder / archive) as result:
            assert ("status" if spatial else "transmission") in result

    def contents():
        return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    original = contents()
    assert server.validate_resonance_dataset(str(root))["valid"]
    assert server.process_resonance_dataset(str(root), dry_run=True)["success"]
    assert set(root.iterdir()) == set(original)
    complete(run(), 1)
    assert all(p.read_bytes() == value for p, value in original.items())
    if failure == "summary":
        (root / archive).write_bytes((root / "nereids_fit_1" / archive).read_bytes())
        old = json.loads((root / "nereids_fit_1" / summary).read_text())
        old["results"]["output_npz"] = str(root / archive)
        (root / summary).write_text(json.dumps(old))
    (root / "nereids_fit_5").write_bytes(b"existing")
    (root / "nereids_fit_1234567890").touch()
    earlier = contents()
    rename = Path.rename

    def compete(work, target):
        if target.name == "nereids_fit_7":
            code = {"fit": errno.EEXIST, "archive": errno.ENOTDIR, "summary": errno.ENOTEMPTY}
            raise OSError(code[failure], "competitor left")
        if target == root / "nereids_fit_6":
            if spatial:
                target.mkdir()
                (target / "notes").write_bytes(b"other")
            elif failure == "fit":
                target.write_bytes(b"other")
            else:
                with monkeypatch.context() as nested:
                    nested.setattr(Path, "rename", rename)
                    complete(run(), 6)
        rename(work, target)
        raise OSError("lost rename response")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", compete)
        complete(run(), 8)
    if failure != "summary":
        occupant = root / "nereids_fit_6"
        assert (occupant / "notes" if spatial else occupant).read_bytes() == b"other"
    assert all(p.read_bytes() == value for p, value in earlier.items())
    before = contents()
    names = set(root.iterdir())
    original_open = Path.open

    def fail(*args, **kwargs):
        if failure == "archive":
            Path(args[0]).write_bytes(b"partial")
        raise OSError(f"{failure} failed")

    @contextmanager
    def fail_summary(path):
        if step == "open":
            fail()
        with original_open(path, "x") as stream:
            if step == "short":
                write = stream.write
                stream.write = lambda text: write(text[:3])
            yield stream
        fail()

    def intercept(path, mode="r", *args, **kwargs):
        if path.name == summary and mode == "x":
            return fail_summary(path)
        return original_open(path, mode, *args, **kwargs)

    faults = {"fit": (server, "_execute", fail), "archive": (np, "savez_compressed", fail),
              "summary": (Path, "open", intercept)}
    for step in ("open", "short", "close") if failure == "summary" else (failure,):
        with monkeypatch.context() as patch:
            patch.setattr(*faults[failure])
            error = run()["error"]
        reason = "Incomplete summary write" if step == "short" else f"{failure} failed"
        if failure == "fit":
            assert error == reason and set(root.iterdir()) == names
        else:
            work, = set(root.iterdir()) - names
            assert work.name.startswith(".nereids-") and list(work.iterdir()) == [work / archive]
            assert error == f"{reason}. Check {work}."
            names.add(work)
            if failure == "summary":
                with np.load(work / archive) as result:
                    np.testing.assert_allclose(result["transmission"], .45)
            else:
                assert (work / archive).read_bytes() == b"partial"
        assert all(p.read_bytes() == value for p, value in before.items())

    if failure == "fit":
        def deny(*args):
            raise PermissionError("blocked")

        with monkeypatch.context() as patch:
            patch.setattr(Path, "rename", deny)
            failed = run()
        work, = root.glob(".nereids-*")
        assert failed["error"] == (f"blocked. Look for the completed fit in {work} or the newest "
                                   f"nereids_fit folder in {root}.")
        assert set(work.iterdir()) == {work / archive, work / summary}
        with monkeypatch.context() as patch:
            patch.setattr(server, "_execute", fail)
            patch.setattr(Path, "rmdir", deny)
            failed = run()
        empty, = set(root.glob(".nereids-*")) - {work}
        assert failed["error"] == f"fit failed. Check {empty}."
        assert not list(empty.iterdir())
        mkdir = Path.mkdir

        def deny_work(path, *args, **kwargs):
            if path.name.startswith(".nereids-"):
                deny()
            return mkdir(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "mkdir", deny_work)
            patch.setattr(server, "_execute", lambda *args: pytest.fail("fit started before mkdir"))
            assert run()["error"] == "blocked"
            patch.setattr(Path, "mkdir", mkdir)
            patch.setattr(Path, "iterdir", deny)
            assert run()["error"] == "blocked"
