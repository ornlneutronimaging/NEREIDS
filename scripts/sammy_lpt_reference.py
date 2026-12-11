"""Extract printed case conditions at one-based line and field positions."""

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path


FIELDS = ("mass_u", "temperature_k", "thickness_atoms_barn", "delta_l", "delta_g", "delta_e")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listing", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=("tr168c", "tr157a"), default="tr168c")
    parser.add_argument("--sammy-version", required=True)
    for name in FIELDS:
        parser.add_argument("--" + name.replace("_", "-"), metavar="LINE:FIELD", required=True)
    args = parser.parse_args()
    data = args.listing.read_bytes()
    lines = data.decode("ascii").splitlines()
    fields = {}
    for name in FIELDS:
        row, column = map(int, getattr(args, name).split(":"))
        if row < 1 or column < 1:
            parser.error("line and field positions start at one")
        token = lines[row - 1].split()[column - 1]
        number = Decimal(token.upper().replace("D", "E"))
        if not number.is_finite():
            parser.error(f"non-finite {name}")
        fields[name] = {
            "line": row,
            "field": column,
            "printed": token,
            "value": float(number),
            "rounding": float(Decimal("0.5").scaleb(number.as_tuple().exponent)),
        }
    result = {
        "case": args.case,
        "generator": "SAMMY",
        "version": args.sammy_version,
        "listing_sha256": hashlib.sha256(data).hexdigest(),
        "fields": fields,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
