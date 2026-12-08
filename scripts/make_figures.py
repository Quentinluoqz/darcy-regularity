"""Draw the paper's figures from results/summary.json.

Usage: python scripts/make_figures.py [--results results] [--out paper/figures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"fno12": "#1f5aa6", "fno32": "#c0611b", "unet": "#2a7a63"}
MARKERS = {"fno12": "o", "fno32": "^", "unet": "s"}
LABELS = {"fno12": "FNO, 12 modes", "fno32": "FNO, 32 modes", "unet": "U-Net"}
TITLES = {"smooth": "Smooth", "piecewise": "Piecewise constant"}
BANDS = ["[0,4)", "[4,8)", "[8,16)", "[16,32)", r"$\geq$32"]


def length_axis(ax, lengths) -> None:
    ax.set_xscale("log")
    ax.set_xlim(0.5, 0.02)
    ax.set_xticks(lengths, [f"{e:g}" for e in lengths])
    ax.minorticks_off()
    ax.set_xlabel(r"Correlation length $\ell$")
    ax.spines[["top", "right"]].set_visible(False)


def reversal(s: dict, out: Path) -> None:
    lengths, means = s["lengths"], np.array(s["preregistered"]["means"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for i, (family, ax) in enumerate(zip(s["families"], axes[:2])):
        for k, m in enumerate(s["models"]):
            ax.plot(lengths, means[i, :, k], marker=MARKERS[m], color=COLORS[m], label=LABELS[m])
        ax.set_title(f"{TITLES[family]} permeability")
        ax.set_ylabel("Mean relative $L^2$ error")
    axes[0].legend(frameon=False, fontsize=8)
    ax = axes[2]
    for family, style in (("smooth", "-"), ("piecewise", "--")):
        wins = [100 * s["unet_win_rate"][family][f"{e:g}"]["fno12"] for e in lengths]
        ax.plot(lengths, wins, style, marker="o", color="0.25", label=TITLES[family])
    ax.axhline(50, color="0.6", lw=0.8)
    ax.set_ylim(-3, 103)
    ax.set_title("Test fields where U-Net beats FNO$_{12}$")
    ax.set_ylabel("Share of 200 paired fields (%)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes:
        length_axis(ax, lengths)
    fig.tight_layout()
    fig.savefig(out / "fig_reversal.pdf")
    fig.savefig(out / "fig_reversal.png", dpi=200)  # README preview
    plt.close(fig)


def bands(s: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), sharey=True)
    x = np.arange(len(BANDS))
    for family, ax in zip(s["families"], axes):
        for k, m in enumerate(s["models"][:2]):
            excess = np.array(s["band_excess_shortest_length"][family][m]["excess_by_band"])
            ax.bar(x + (k - 0.5) * 0.38, excess * 1e5, width=0.38, color=COLORS[m], label=LABELS[m])
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks(x, BANDS)
        ax.set_xlabel("Radial Fourier band")
        ax.set_title(rf"{TITLES[family]}, $\ell={s['lengths'][-1]:g}$")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Excess squared rel. error\nover U-Net" + r" ($\times10^{-5}$)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_bands.pdf")
    plt.close(fig)


def skill(s: dict, out: Path) -> None:
    lengths, sk = s["lengths"], s["mean_field_skill"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for family, ax in zip(s["families"], axes[:2]):
        for m in s["models"]:
            ax.plot(lengths, 100 * np.array(sk[family]["normalized"][m]), marker=MARKERS[m],
                    color=COLORS[m], label=LABELS[m])
        ax.set_title(TITLES[family])
    axes[0].set_ylabel("Model error / mean-field error (%)")
    axes[0].legend(frameon=False, fontsize=8)
    ax = axes[2]
    for family, style in (("smooth", "-"), ("piecewise", "--")):
        ax.plot(lengths, sk[family]["mean_field"], style, marker="o", color="0.3", label=TITLES[family])
    ax.set_title("Mean-field predictor")
    ax.set_ylabel("Relative $L^2$ error")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        length_axis(ax, lengths)
    fig.tight_layout()
    fig.savefig(out / "fig_skill.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "paper" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    summary = json.loads((args.results / "summary.json").read_text())
    for draw in (reversal, bands, skill):
        draw(summary, args.out)
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
