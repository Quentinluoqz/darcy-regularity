# Rough permeability reverses the FNO–U-Net ranking in Darcy flow

Code, per-field results and paper for a paired, preregistered comparison of the Fourier
neural operator (FNO) and U-Net on 2D Darcy flow, as the permeability goes from smooth to
rough.

**Paper:** [paper/paper.pdf](paper/paper.pdf)

![Mean test error of each model and the share of test fields where U-Net beats the FNO, across correlation lengths](paper/figures/fig_reversal.png)

## Findings

Both models learn the map from log permeability to pressure on a 64² grid. Ten input
distributions are compared: two coefficient families (log-normal and two-valued) at five
correlation lengths, ℓ ∈ {0.4, 0.2, 0.1, 0.05, 0.025}. All models are tested on the same
200 fields per distribution.

1. **The ranking reverses.** At ℓ = 0.4 the 12-mode FNO has a third of U-Net's error.
   At ℓ = 0.025 U-Net is more accurate on 199 of 200 (smooth) and 195 of 200 (two-valued) test
   fields. The reversal holds in every training seed.
2. **Spectral truncation is not the main cause.** A 32-mode FNO keeps essentially the
   full spectrum of the training grid. It recovers only 17–35% of the gap, and most of its
   remaining excess error sits in the lowest Fourier band.
3. **Rough inputs make the target easier, but FNO skill collapses faster.** Measured
   against a mean-field predictor, the FNO's normalized error grows 16-fold from ℓ = 0.4
   to 0.025, while U-Net's grows 2.4-fold (smooth inputs).
4. **Only the FNO can be queried directly on finer grids.** Applied unchanged to 128² and
   256² inputs, the FNOs stay within 2.5× of their training-grid error, while U-Net fails
   (errors of 0.45 to 19.7). The paper does not test the simpler alternative of running
   U-Net on the 64² grid and interpolating its output.

## Reproduce the paper's numbers (seconds, CPU)

`results/` holds the per-field test errors of all 132 trained models. Every number and
figure in the paper is computed from these files.

```bash
pip install -e ".[test]"
python scripts/analyze.py        # -> results/summary.json (H1-H3, gaps, win rates, bands, ...)
python scripts/make_figures.py   # -> paper/figures/*.pdf
pytest
```

## Rerun the study from scratch

```bash
python scripts/generate_data.py            # ten settings, about 20 min on one CPU core
python scripts/train.py --family piecewise --ell 0.05 --model fno12 --seed 0
python scripts/evaluate.py                 # native 64² + zero-shot 128²/256² -> results_reproduced/
python scripts/analyze.py --results results_reproduced
python scripts/data_statistics.py          # mean-field baseline and spectra
```

The full study is 132 fits: seeds 0–2 for all 30 setting–model pairs, plus seeds 3–9 at
piecewise ℓ = 0.1 and 0.05. It used about 97 Colab compute units, mostly on Tesla T4s.
Training stops by the rule in [docs/protocol.md](docs/protocol.md); expect 500–1,000
epochs for the FNOs and 500–1,500 for U-Net. GPU nondeterminism means retrained models
will not match the archived errors bit for bit.

## Layout

| Path | Contents |
|---|---|
| `darcy_regularity/data.py` | Gaussian random fields, both coefficient families, finite-volume solver, nested grids, fixed split |
| `darcy_regularity/models.py` | FNO (12 or 32 modes) with unit-Gaussian normalization, U-Net |
| `darcy_regularity/training.py` | Training protocol, stopping rule, relative L² and Fourier-band errors |
| `darcy_regularity/stats.py` | Paired small-seed bootstrap and the preregistered tests H1–H3 |
| `scripts/` | Data generation, training, evaluation, analysis and figures |
| `results/native64.npz` | Per-field errors and band decompositions for the 132 models on the 64² test sets |
| `results/zero_shot.npz` | Per-field errors on the 128² and 256² test sets (264 evaluations) |
| `results/fits.csv` | Stopping epoch, best epoch, GPU and checkpoint SHA-256 for each fit |
| `results/mean_field.json`, `results/spectra.json` | Mean-field baseline and radial spectra of the test data |
| `docs/preregistration.md` | The original preregistration |
| `docs/protocol.md` | Stopping-rule amendment, how the study ran, and how this code was checked against the archive |

## Provenance

The study was first run on [learning-pdes](https://github.com/Quentinluoqz/learning-pdes),
a general toolkit for neural-operator experiments on parametric PDEs (now archived).
This repository is a compact rewrite of that study pipeline, which also handled
Colab and Google Drive orchestration. The rewritten code was checked against the archived
artifacts. It regenerates the stored data to float32 precision. Its models reproduce the
archived per-field errors of all 132 checkpoints, and the analysis reproduces the archived
statistics exactly. Details are in [docs/protocol.md](docs/protocol.md). The checkpoints
themselves (about 7 GB) are not included.

## License

MIT. See [LICENSE](LICENSE).
