import json

import numpy as np

from nereids.mcp import server


def check_map(root, config, arrays, transmission):
    path = root / "analysis.json"
    data = dict(config["data"], path="pixels.npz", detect_pixels=False)
    manifest = dict(config, data=data)
    key = "uncertainty" if transmission else "open_beam_counts"
    for masked, bad in [(True, 0), (False, 1), (False, 2)]:
        data["dead_pixels"] = [[masked, masked]]
        values = arrays[key].copy()
        values[:, :, :bad] = 0 if transmission else -1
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
        totals = [counts[k] for k in ("fitted", "failed", "masked", "unvisited")]
        assert totals == [fitted, bad, 2 * masked, 0], (key, counts)
        assert validation["warnings"] == run["validation_warnings"]
        assert any("No pixels" in w for w in validation["warnings"]) == (fitted == 0)
        if bad:
            first = validation["first_failure"]
            assert first == results["first_failure"] and first["message"]
            assert any(first["message"] in w for w in validation["warnings"])
            with np.load(results["output_npz"]) as archive:
                assert first["message"] == archive["fit_errors"][first["row"], first["column"]]
    if transmission:
        member = dict(config["isotopes"][0], fraction=1.)
        for labels in [("Fe-54/57", "Fe-54_57"), ("α", "β")]:
            groups = [dict(name=name, members=[member]) for name in labels]
            path.write_text(json.dumps(dict(config, isotopes=[], groups=groups)))
            failure = server.validate_resonance_dataset(str(path))
            assert not failure["valid"] and "archive names" in failure["errors"][0]
            assert server.process_resonance_dataset(str(path))["error"] == failure["errors"][0]
