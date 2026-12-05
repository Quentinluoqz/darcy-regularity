"""Train one model on one setting with the study protocol.

Usage: python scripts/train.py --family piecewise --ell 0.05 --model fno12 --seed 0
Writes runs/{family}_{ell}/{model}_seed{seed}/best.pt and history.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darcy_regularity.data import FAMILIES, LENGTHS, fit_validation_indices, load_setting  # noqa: E402
from darcy_regularity.models import MODELS  # noqa: E402
from darcy_regularity.training import train  # noqa: E402


def run_dir(runs: Path, family: str, ell: float, model: str, seed: int) -> Path:
    return runs / f"{family}_{ell:g}" / f"{model}_seed{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--ell", type=float, choices=LENGTHS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    d = load_setting(args.data, args.family, args.ell)
    fit, val = fit_validation_indices()
    x, y = d["train_x_64"], d["train_y_64"]
    out = run_dir(args.runs, args.family, args.ell, args.model, args.seed)
    summary = train(args.model, args.seed, (x[fit], y[fit]), (x[val], y[val]), out, args.device)
    print(f"stopped at epoch {summary['stop_epoch']}, best epoch {summary['best_epoch']} -> {out}")


if __name__ == "__main__":
    main()
