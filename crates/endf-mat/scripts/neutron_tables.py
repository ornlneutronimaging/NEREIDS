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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing <library>.html listings")
    args = parser.parse_args()
    for library, module, expected in [
        ("ENDF-B-VIII.1", "endfb81", 558),
        ("JEFF-3.3", "jeff33", 562),
        ("JENDL-5", "jendl5", 795),
    ]:
        rows = materials(args.directory / f"{library}.html", expected)
        dest = Path(__file__).resolve().parents[1] / "src" / "mat" / f"{module}.rs"
        dest.write_text("#[rustfmt::skip]\n"
                        f"pub static {module.upper()}: &[(u32, u32, u32)] = &[\n"
                        + "".join(f"    {row},\n" for row in rows) + "];\n")
        print(library, len(rows))


if __name__ == "__main__":
    main()
