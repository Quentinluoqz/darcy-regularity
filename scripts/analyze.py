"""Compute every number reported in the paper from the committed per-field errors.

Reads   results/native64.npz, results/zero_shot.npz, results/mean_field.json,
        results/spectra.json
Writes  results/summary.json

Usage: python scripts/analyze.py [--results results]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darcy_regularity.data import FAMILIES, LENGTHS  # noqa: E402
from darcy_regularity.models import MODELS  # noqa: E402
from darcy_regularity.stats import hypotheses, paired_gap  # noqa: E402

MAIN_SEEDS = (0, 1, 2)
TEN_SEED_SETTINGS = (("piecewise", 0.1), ("piecewise", 0.05))


def load_native(results: Path) -> dict:
    with np.load(results / "native64.npz") as f:
        z = {k: f[k] for k in f.files}
    index = {(str(f), float(e), str(m), int(s)): k for k, (f, e, m, s) in
             enumerate(zip(z["family"], z["ell"], z["model"], z["seed"]))}
    return {"index": index, "errors": z["relative_l2"], "bands": z["bands"], "run_id": z["run_id"]}


def stack(native: dict, key: str, seeds, families=FAMILIES, lengths=LENGTHS, models=MODELS):
    """Array of shape (family, ell, model, seed, field[, band])."""
    rows = native[key]
    return np.array([[[[rows[native["index"][(f, e, m, s)]] for s in seeds] for m in models]
                      for e in lengths] for f in families])


def run_keys(native: dict) -> dict[str, tuple]:
    """Run id -> (family, ell, model, seed)."""
    return {str(native["run_id"][k]): key for key, k in native["index"].items()}


def win_rates(errors: np.ndarray) -> dict:
    """Share of test fields where U-Net's seed-mean error is below the FNO's."""
    mean = errors.mean(axis=3)  # (family, ell, model, field)
    out = {}
    for i, f in enumerate(FAMILIES):
        out[f] = {f"{e:g}": {m: float((mean[i, j, 2] < mean[i, j, k]).mean())
                             for k, m in enumerate(MODELS[:2])} for j, e in enumerate(LENGTHS)}
    return out


def per_seed(errors: np.ndarray) -> dict:
    out = {}
    for i, f in enumerate(FAMILIES):
        out[f] = {}
        for j, e in enumerate(LENGTHS):
            gap = errors[i, j, :2].mean(axis=-1) - errors[i, j, 2].mean(axis=-1)
            wins = (errors[i, j, 2][None] < errors[i, j, :2]).mean(axis=-1)
            out[f][f"{e:g}"] = {"delta": {m: gap[k].tolist() for k, m in enumerate(MODELS[:2])},
                                "unet_win_rate": {m: wins[k].tolist() for k, m in enumerate(MODELS[:2])}}
    return out


def band_excess(bands: np.ndarray) -> dict:
    """FNO minus U-Net mean squared relative error per radial band at the shortest length."""
    mean = bands[:, -1].mean(axis=(2, 3))  # (family, model, band)
    out = {}
    for i, f in enumerate(FAMILIES):
        out[f] = {}
        for k, m in enumerate(MODELS[:2]):
            excess = mean[i, k] - mean[i, 2]
            out[f][m] = {"excess_by_band": excess.tolist(),
                         "lowest_band_share": float(excess[0] / excess.sum())}
    return out


def ten_seed(native: dict) -> list[dict]:
    rows = []
    for family, ell in TEN_SEED_SETTINGS:
        e = {m: stack(native, "errors", range(10), (family,), (ell,), (m,))[0, 0, 0] for m in MODELS}
        for a, b in (("fno12", "unet"), ("fno32", "unet"), ("fno12", "fno32")):
            rows.append({"family": family, "ell": ell, "a": a, "b": b, **paired_gap(e[a], e[b])})
    return rows


def skill(means: np.ndarray, results: Path) -> dict:
    """Model error relative to the mean-field predictor (exploratory, not preregistered)."""
    base = {(r["family"], r["ell"]): r["mean_field_relative_l2"]
            for r in json.loads((results / "mean_field.json").read_text())["rows"]}
    out = {}
    for i, f in enumerate(FAMILIES):
        b = np.array([base[(f, e)] for e in LENGTHS])
        ratio = {m: (means[i, :, k] / b).tolist() for k, m in enumerate(MODELS)}
        growth = {m: ratio[m][-1] / ratio[m][0] for m in MODELS}
        out[f] = {"mean_field": b.tolist(), "normalized": ratio, "growth_longest_to_shortest": growth}
    return out


def zero_shot(native: dict, results: Path, means: np.ndarray) -> dict:
    """Seed-mean errors (seeds 0-2) of every model evaluated unchanged on the 128 and 256 grids."""
    with np.load(results / "zero_shot.npz") as f:
        z = {k: f[k] for k in f.files}
    key_of = run_keys(native)
    cells: dict = {}
    for r, res, err in zip(z["run_id"], z["resolution"], z["relative_l2"]):
        f, e, m, s = key_of[str(r)]
        if s in MAIN_SEEDS:
            cells.setdefault((f, e, m, int(res)), []).append(float(err.mean()))
    by_cell = {f"{f}|{e:g}|{m}|{res}": float(np.mean(v)) for (f, e, m, res), v in sorted(cells.items())}
    out = {"by_cell": by_cell}
    for arch, members in (("fno", MODELS[:2]), ("unet", MODELS[2:])):
        rows = [(np.mean(v), np.mean(v) / means[FAMILIES.index(f), LENGTHS.index(e), MODELS.index(m)])
                for (f, e, m, _), v in cells.items() if m in members]
        err, ratio = np.array(rows).T
        out[arch] = {"cells": len(rows), "mean_error_range": [float(err.min()), float(err.max())],
                     "ratio_to_native_range": [float(ratio.min()), float(ratio.max())]}
    return out


def spectral_shares(results: Path, cutoff: int = 16) -> dict:
    spectra = json.loads((results / "spectra.json").read_text())["spectra"]
    return {name: {field: float(np.sum(p[cutoff:]) / np.sum(p)) for field, p in s.items()}
            for name, s in spectra.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    native = load_native(args.results)
    errors = stack(native, "errors", MAIN_SEEDS)
    bands = stack(native, "bands", MAIN_SEEDS)
    pre = hypotheses(errors)
    summary = {
        "families": FAMILIES, "lengths": LENGTHS, "models": MODELS, "main_seeds": MAIN_SEEDS,
        "preregistered": pre,
        "ten_seed": ten_seed(native),
        "unet_win_rate": win_rates(errors),
        "per_seed": per_seed(errors),
        "band_excess_shortest_length": band_excess(bands),
        "mean_field_skill": skill(np.array(pre["means"]), args.results),
        "zero_shot": zero_shot(native, args.results, np.array(pre["means"])),
        "energy_share_above_shell_16": spectral_shares(args.results),
    }
    out = args.results / "summary.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")

    h1, h2, h3 = pre["H1"], pre["H2"], pre["H3"]
    print(f"H1 slope {h1['slope']:.5f} CI [{h1['ci95'][0]:.5f}, {h1['ci95'][1]:.5f}]")
    for ell, r in h2.items():
        print(f"H2 ell={ell} recovery {r['fraction']:.3f} CI {np.round(r['ci95'], 3).tolist()}")
    print(f"H3 crossings {h3['crossings']} difference CI {np.round(h3['difference_ci95'], 4).tolist()}")
    for i, f in enumerate(FAMILIES):
        for j, e in enumerate(LENGTHS):
            d, ci = pre["gaps"]["delta"][i][j][0], pre["gaps"]["ci95"][i][j][0]
            w = summary["unet_win_rate"][f][f"{e:g}"]["fno12"]
            print(f"{f:9s} {e:<6g} d12 {d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] U-Net wins {100 * w:.0f}%")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
