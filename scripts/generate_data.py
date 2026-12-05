"""Generate the paired datasets (about 2 min per setting, 20 min for all ten, on one CPU core).

Usage: python scripts/generate_data.py [--family smooth] [--ell 0.05] [--root data]
Without --family/--ell all ten settings are generated. Settings already on disk are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darcy_regularity.data import FAMILIES, LENGTHS, dataset_path, generate_setting  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--ell", type=float, choices=LENGTHS)
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    for family in [args.family] if args.family else FAMILIES:
        for ell in [args.ell] if args.ell else LENGTHS:
            if dataset_path(args.root, family, ell).exists():
                print(f"skip {family} {ell:g} (exists)")
                continue
            print(f"wrote {generate_setting(family, ell, args.root)}")


if __name__ == "__main__":
    main()
