"""Mean-field baseline and input/output spectra of the generated data.

Usage: python scripts/data_statistics.py [--data data] [--out results]
Writes mean_field.json and spectra.json (both are committed under results/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darcy_regularity.data import (FAMILIES, LENGTHS, N_TEST, TEST_SEED, dataset_path,  # noqa: E402
                                   load_setting, mean_field_error, radial_spectrum, sample)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows, spectra = [], {}
    for family in FAMILIES:
        for ell in LENGTHS:
            d = load_setting(args.data, family, ell)
            rows.append({"family": family, "ell": ell,
                         "mean_field_relative_l2": mean_field_error(d["train_y_64"], d["test_y_64"]),
                         "data_sha256": hashlib.sha256(
                             dataset_path(args.data, family, ell).read_bytes()).hexdigest()})
            # Spectra use full-precision 256-grid test fields, so regenerate them.
            rng = np.random.default_rng(TEST_SEED)
            pairs = [sample(family, ell, rng) for _ in range(N_TEST)]
            spectra[f"{family}_{ell:g}"] = {
                "permeability": radial_spectrum(np.exp([p[0] for p in pairs])).tolist(),
                "pressure": radial_spectrum(np.array([p[1] for p in pairs])).tolist()}
            print(f"{family} {ell:g}: mean field {rows[-1]['mean_field_relative_l2']:.4f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mean_field.json").write_text(json.dumps({"rows": rows}, indent=1) + "\n")
    (args.out / "spectra.json").write_text(json.dumps(
        {"grid": 256, "split": "test", "note": "mean radial energy per integer shell of "
         "Hann-windowed, centered fields", "spectra": spectra}))


if __name__ == "__main__":
    main()
