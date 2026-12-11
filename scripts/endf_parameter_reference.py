import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import endf


def samples(size):
    return sorted({0, size // 2, size - 1}) if size else []


def parameter_table(path):
    material = endf.Material(path)
    head = material[2, 151]
    ranges = []
    for region in head["isotopes"][0]["ranges"]:
        groups = []
        if region["LRU"] == 1:
            for group in region["sections"]:
                widths = ["GFA", "GFB"] if region["LRF"] == 3 else ["GF"]
                columns = ["ER", "AJ", "GN", "GG", *widths]
                rows = [[i, *[float(group[k][i]) for k in columns]] for i in samples(group["NRS"])]
                groups.append([group["L"], group["AWRI"], group["NRS"], rows])
        else:
            for group in region["ranges"]:
                for spin in group["parameters"]:
                    columns = ["E", "D", "GX", "GN0", "GG", "GF"]
                    rows = [[i, *[float(spin[k][i]) for k in columns]] for i in samples(spin["NE"])]
                    groups.append([group["L"], spin["AJ"], spin["INT"], rows])
        ranges.append([region["LRU"], region["LRF"], region["EL"], region["EH"], groups])
    capture = material[3, 102]["sigma"]
    return {
        "reader": f"endf {version('endf')}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "ZA": head["ZA"],
        "AWR": head["AWR"],
        "ranges": ranges,
        "capture": [[i, capture.x[i], capture.y[i]] for i in samples(capture.n_pairs)],
        "NBT": capture.breakpoints.tolist(),
        "INT": capture.interpolation.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    table = parameter_table(args.evaluation)
    stem = args.evaluation.stem
    (args.destination / f"{stem}.json").write_text(json.dumps(table, indent=1) + "\n")
    if args.extract:
        lines = args.evaluation.read_text(encoding="ascii").splitlines(keepends=True)
        head = next(line for line in lines if line[70:75] == " 1451")
        selected = [line for line in lines if line[70:75] in {" 2151", " 3102"}]
        (args.destination / f"{stem}.endf").write_text(head + "".join(selected), encoding="ascii")
