"""Evaluate trained runs on the 64-grid test set and zero-shot on the 128 and 256 grids.

Usage: python scripts/evaluate.py [--runs runs] [--data data] [--out results_reproduced]
Collects every runs/{family}_{ell}/{model}_seed{seed}/best.pt and writes native64.npz and
zero_shot.npz in the format of the committed results/, so analyze.py can read them.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darcy_regularity.data import load_setting  # noqa: E402
from darcy_regularity.training import evaluate, load_trained  # noqa: E402

PATTERN = re.compile(r"(?P<family>\w+?)_(?P<ell>[\d.]+)/(?P<model>\w+?)_seed(?P<seed>\d+)$")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results_reproduced"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    native = {k: [] for k in ("run_id", "family", "ell", "model", "seed", "relative_l2", "bands")}
    zero = {k: [] for k in ("run_id", "resolution", "relative_l2")}
    cache: dict = {}
    for ck in sorted(args.runs.glob("*/*/best.pt")):
        m = PATTERN.search(str(ck.parent.relative_to(args.runs)))
        if not m:
            continue
        family, ell, model, seed = m["family"], float(m["ell"]), m["model"], int(m["seed"])
        if (family, ell) not in cache:
            cache = {(family, ell): load_setting(args.data, family, ell)}
        d, run_id = cache[(family, ell)], str(ck.parent.relative_to(args.runs))
        net = load_trained(model, ck, args.device)
        r = evaluate(net, d["test_x_64"], d["test_y_64"], args.device)
        for key, value in (("run_id", run_id), ("family", family), ("ell", ell), ("model", model),
                           ("seed", seed), ("relative_l2", r["relative_l2"]), ("bands", r["bands"])):
            native[key].append(value)
        for res in (128, 256):
            e = evaluate(net, d[f"test_x_{res}"], d[f"test_y_{res}"], args.device)["relative_l2"]
            zero["run_id"].append(run_id)
            zero["resolution"].append(res)
            zero["relative_l2"].append(e)
        print(f"{run_id}: native {r['relative_l2'].mean():.5f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "native64.npz", **{k: np.array(v) for k, v in native.items()})
    np.savez_compressed(args.out / "zero_shot.npz", **{k: np.array(v) for k, v in zero.items()})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
