"""Generate ground-state MAT tables from saved IAEA neutron directory listings."""

import argparse
from pathlib import Path
import re


def materials(path, expected):
    names = re.findall(r'href="(n_[^"]+\.zip)"', path.read_text())
    if len(set(names)) != expected or len(names) != expected:
        raise ValueError(f"{path}: expected {expected} unique neutron archives")
    table = {}
    for name in names:
        if name == "n_NDS148,1_0025.zip":
            table[0, 1] = 25
            continue
        _, left, right = name.removesuffix(".zip").split("_")
        isotope, mat = (right, left) if path.stem == "JEFF-3.3" else (left, right)
        z, symbol, mass = isotope.split("-")
        if mass.endswith(("M", "N")) or mass == "0":
            continue
        key = int(z), int(mass)
        if not (0 < key[0] <= 118 and key[0] <= key[1] <= 999 and symbol.isalpha()
                and 0 < int(mat) < 10000 and key not in table):
            raise ValueError(name)
        table[key] = int(mat)
    return sorted((*key, mat) for key, mat in table.items())


def table(name, rows):
    runs = []
    for z, a, mat in rows:
        if runs:
            prev, start, first, count = runs[-1]
            if (z, a, mat) == (prev, start + count, first + 3 * count):
                runs[-1] = (prev, start, first, count + 1)
                continue
        runs.append((z, a, mat, 1))
    return ("#[rustfmt::skip]\n"
            f"pub static {name}: &[(u32, u32, u32)] = &super::expand::<{len(rows)}>(&[\n"
            + "".join(f"    {run},\n" for run in runs) + "]);\n")


def main():
    import sys
    if sys.argv[1:] in (["CENDL_3_2_MAT_TABLE"], ["TENDL_2023_MAT_TABLE"]):
        print(table(sys.argv[1], [tuple(map(int, line.split())) for line in sys.stdin]), end="")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing <library>.html listings")
    args = parser.parse_args()
    for library, module, expected in [
        ("ENDF-B-VIII.1", "endfb81", 558),
        ("JEFF-3.3", "jeff33", 562),
        ("JENDL-5", "jendl5", 795),
    ]:
        rows = materials(args.directory / f"{library}.html", expected)
        directory = Path(__file__).resolve().parents[1] / "src" / "mat"
        if module == "endfb81":
            if table("ENDF_MAT_TABLE", rows) != (directory / "endfb.rs").read_text():
                raise ValueError("VIII.1 differs from VIII.0 and requires a separate table")
        else:
            (directory / f"{module}.rs").write_text(table(module.upper(), rows))
        print(library, len(rows))


if __name__ == "__main__":
    main()
