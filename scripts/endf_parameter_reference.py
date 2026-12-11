import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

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
                groups.append([group["L"], group["AWRI"], 10 * group.get("APL", 0.0), group.get("QX", 0.0), group.get("LRX", 0), group["NRS"], rows])
        else:
            for group in region["ranges"]:
                for spin in group["parameters"]:
                    columns = ["E", "D", "GX", "GN0", "GG", "GF"]
                    rows = [[i, *[float(spin[k][i]) for k in columns]] for i in samples(spin["NE"])]
                    groups.append([group["L"], group["AWRI"], spin["AJ"], spin["INT"], spin["AMUN"], spin["AMUF"], rows])
        ape = region.get("APE")
        radius = [[ape.x[i], 10 * ape.y[i]] for i in samples(ape.n_pairs)] if ape is not None else None
        ranges.append([region["LRU"], region["LRF"], region["EL"], region["EH"],
                       region["SPI"], 10 * region["AP"], region["NAPS"],
                       bool(region["LSSF"]) if "LSSF" in region else None, radius, groups])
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


def rml_table(path):
    from endf.mf2 import parse_mf2
    with path.open(encoding="ascii") as section:
        header = parse_mf2(section)
    region = header["isotopes"][0]["ranges"][0]
    spin = region["spin_groups"][0]
    return {
        "reader": f"endf {version('endf')}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "KRM": region["KRM"],
        "NPP": region["NPP"],
        "AJ": spin["AJ"],
        "NRS": spin["NRS"],
        "first_energy": spin["ER"][0],
        "first_capture": spin["GAM"][0, 0],
        "channel_radius_fm": 10 * spin["channels"]["APT"][-1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--rml-section", action="store_true")
    parser.add_argument("--zip", action="store_true", help="archive the extracted section")
    args = parser.parse_args()
    table = rml_table(args.evaluation) if args.rml_section else parameter_table(args.evaluation)
    stem = args.evaluation.stem
    (args.destination / f"{stem}.json").write_text(json.dumps(table, indent=1) + "\n")
    if args.extract:
        lines = args.evaluation.read_text(encoding="ascii").splitlines(keepends=True)
        head = next(line for line in lines if line[70:75] == " 1451")
        selected = [line for line in lines if line[70:75] in {" 2151", " 3102"}]
        (args.destination / f"{stem}.endf").write_text(head + "".join(selected), encoding="ascii")
        if args.zip:
            entry = ZipInfo(f"{stem}.endf")
            with ZipFile(args.destination / f"{stem}.zip", "w") as archive:
                archive.writestr(entry, head + "".join(selected), compress_type=ZIP_DEFLATED)
