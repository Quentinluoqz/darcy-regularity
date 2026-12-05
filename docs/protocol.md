# Protocol as executed

The study followed [the preregistration](preregistration.md) with one amendment to
the stopping rule. This page records the amendment and how the study ran.

## Stopping-rule amendment

The preregistered rule continued training whenever the validation-best epoch fell in the
last 10% of completed epochs. In the six pilot fits (smooth, seed 0, ℓ = 0.4 and 0.025)
this kept extending FNO fits whose validation loss was still improving by fractions of a
percent, so the pilot gate failed as written. Before any main-scan fit started
(2026-12-01 15:16 UTC), the rule was amended to the following, which `window_check` in
`darcy_regularity/training.py` implements.

After E completed epochs, starting at E = 500 and every 100 epochs after that, let
w = ⌈0.1E⌉ and let B(k) be the lowest validation loss in epochs 1…k (ties go to the earliest
epoch). Training stops if either

* (a) the validation-best epoch is earlier than the last w epochs, or
* (b) the relative improvement inside the window is strictly below 1%:
  1 − B(E)/B(E−w) < 0.01.

The caps are 1,000 epochs for both FNOs and 1,500 for U-Net. The FNOs keep their step
schedule (halving every 100 epochs). U-Net keeps its 500-epoch cosine schedule and then
trains at a fixed learning rate of 1e-5. The weights used for testing are always the
validation-best weights up to the stopping epoch. A fit that reaches its cap without
stopping would be kept and flagged. In practice none did: all 132 fits stopped under the
amended rule.

The main scan is therefore a preregistered analysis under the amended rule. The six pilot
fits informed the amendment and were reused in the main scan without retraining.

## Execution

* **Common seeds.** Ten settings × three models × seeds 0–2 make 90 fits. These feed H1–H3
  and every cross-setting figure.
* **Refinement.** The preregistered rule selected the adjacent pair piecewise ℓ = 0.1 and
  0.05, which has the sign change in Δ₁₂. These two settings received seeds 3–9 for all
  three models (42 fits), so they have ten-seed estimates.
* **Hardware.** The six pilot fits ran on an NVIDIA L4 and the other 126 on Tesla T4s,
  all in FP32 with TF32 disabled. Training used 97.33 Colab compute units in total.
* **Zero-shot evaluation.** All 132 validation-selected models were evaluated unchanged on
  the nested 128² and 256² test inputs (264 evaluations). The FNO's normalization
  statistics are bilinearly interpolated to the finer grid.

## Reproducibility checks for this repository

The code here is a compact rewrite of the original study pipeline. It was checked against
the archived artifacts:

* **Data.** `data.sample` reproduces the stored 64-grid test fields to float32 precision,
  and `nested_nodes` reproduces the stored node indices.
* **Models.** All 132 archived checkpoints load into `models.py`. On CPU they reproduce the
  archived per-field test errors to 1e-5 relative for the FNOs and 0.25% for U-Net (GPU
  versus CPU convolution arithmetic). The zero-shot errors at 128² and 256² reproduce to
  the same precision.
* **Stopping rule.** Replaying `window_check` on the archived validation histories gives
  the archived stopping epoch, best epoch and convergence flag for all 131 fits with a
  complete history.
* **Statistics.** `scripts/analyze.py` reproduces the archived H1–H3 values, all
  per-setting gaps with their intervals, and the ten-seed comparisons exactly (bit for bit).
