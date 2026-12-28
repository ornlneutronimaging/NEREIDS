import json

import numpy as np

from nereids.mcp import server


def check_map(root, config, arrays, transmission):
    path = root / "analysis.json"
    data = dict(config["data"], path="pixels.npz", detect_pixels=False)
    roi = dict(x0=1, y0=1, width=2, height=1, widht=2)
    arrays = {k: np.pad(v, ((0, 0), (1, 0), (1, 0)), mode="edge") if np.ndim(v) == 3 else v
              for k, v in arrays.items()}
    manifest = dict(config, data=data, roi=roi)
    key = "uncertainty" if transmission else "open_beam_counts"
    for masked, bad in [(True, 0), (False, 1), (False, 2)]:
        data["dead_pixels"] = [[False] * 3, [False, masked, masked]]
        values = arrays[key].copy()
        values[:, 1, 1:1 + bad] = 0 if transmission else -1
        np.savez(root / "pixels.npz", **(arrays | {key: values}))
        path.write_text(json.dumps(manifest))
        validation = server.validate_resonance_dataset(str(path))
        dry = server.process_resonance_dataset(str(path), dry_run=True)
        run = server.process_resonance_dataset(str(path))
        assert validation == dry["validation"] and validation["valid"] and run["success"]
        results = run["results"]
        counts = validation["status_counts"]
        assert counts == results["status_counts"]
        fitted = 0 if masked else 2 - bad
        assert sum(counts.values()) == 2 and "failed" not in counts
        assert validation["n_failed"] == results["n_failed"] == bad
        assert counts.get("fitted", 0) == fitted and counts["masked"] == 2 * masked
        assert counts["unvisited"] == 0
        assert validation["warnings"] == run["validation_warnings"]
        assert any("roi.widht" in w for w in validation["warnings"])
        assert any("No pixels" in w for w in validation["warnings"]) == (fitted == 0)
        if bad:
            first = validation["first_failure"]
            assert first == results["first_failure"] and first["message"]
            assert any(first["message"] in w for w in validation["warnings"])
            assert first["detector"] == dict(row=1, column=1)
            assert first["archive"] == dict(row=0, column=0)
            with np.load(results["output_npz"]) as archive:
                assert first["message"] == archive["fit_errors"][0, 0]
    if transmission:
        member = dict(config["isotopes"][0], fraction=1.)
        for labels in [("Fe-54/57", "Fe-54_57"), ("α", "β")]:
            groups = [dict(name=name, members=[member]) for name in labels]
            path.write_text(json.dumps(dict(config, isotopes=[], groups=groups)))
            failure = server.validate_resonance_dataset(str(path))
            assert not failure["valid"] and "archive names" in failure["errors"][0]
            assert server.process_resonance_dataset(str(path))["error"] == failure["errors"][0]
