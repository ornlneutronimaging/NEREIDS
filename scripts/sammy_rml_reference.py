"""Write the tr091h LRF=7 section or extract the tr091j alpha cross sections."""

import argparse
from decimal import Decimal
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listing", type=Path)
    args = parser.parse_args()
    if args.listing:
        for line in args.listing.read_text().splitlines():
            energy_kev, _, _, theory = line.split()
            print(f"{Decimal(energy_kev)*1000:f},{theory}")
        return
    inputs = Path(__file__).resolve().parents[1] / "tests/data/rml/tr091"
    names = ["t091h.inp", "t091g.par", "t091g.ndf"]
    with tempfile.TemporaryDirectory() as directory:
        for name in names:
            shutil.copyfile(inputs / name, Path(directory) / name)
        subprocess.run(["sammy"], input="\n".join(names)+"\n\n", cwd=directory,
                       stdout=sys.stderr, text=True, timeout=120, check=True)
        lines = (Path(directory) / "SAMMY.NDF").read_text().splitlines()
        for line in lines:
            if line[70:75] == " 2151":
                print(line)


if __name__ == "__main__":
    main()
