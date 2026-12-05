"""Paired bootstrap intervals and the preregistered decisions H1-H3."""

from __future__ import annotations

import numpy as np

from .data import LENGTHS

DRAWS, RNG_SEED = 10_000, 42


def small_seed_bootstrap(values: np.ndarray, draws: int = DRAWS, seed: int = RNG_SEED) -> np.ndarray:
    """Bootstrap draws of the mean over (seed, field), shape (..., draws).

    `values` has shape (..., seeds, fields). Test fields are resampled jointly
    for every leading index; seed effects get a Student-t perturbation, which
    keeps intervals calibrated with only three seeds.
    """
    values = np.asarray(values, dtype=float)
    s, n = values.shape[-2:]
    rng = np.random.default_rng(seed)
    multipliers = rng.standard_normal((draws, s))
    multipliers -= multipliers.mean(axis=1, keepdims=True)
    seed_scale = np.sqrt(s * rng.chisquare(s - 1, draws))
    seed_noise = values.mean(axis=-1) @ (multipliers / seed_scale[:, None]).T
    fields = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    return values.mean(axis=-2) @ fields.T + seed_noise


def interval(samples: np.ndarray) -> list[float]:
    return np.quantile(samples, [0.025, 0.975]).tolist()


def crossing(gaps: np.ndarray) -> np.ndarray:
    """First zero crossing from long to short length, interpolated in log(ell); NaN if none."""
    y = np.asarray(gaps)
    out = np.full(y.shape[1:], np.nan)
    for i, (high, low) in enumerate(zip(LENGTHS, LENGTHS[1:])):
        a, b = y[i], y[i + 1]
        change = (np.sign(a) != np.sign(b)) | (a == 0)
        fraction = np.divide(a, a - b, out=np.zeros_like(a), where=a != b)
        estimate = np.exp(np.log(high) + fraction.clip(0, 1) * np.log(low / high))
        out = np.where(np.isnan(out) & change, estimate, out)
    return out


def hypotheses(errors: np.ndarray) -> dict:
    """Preregistered analysis on errors of shape (family=2, ell=5, model=3, seed, field).

    Models are ordered (fno12, fno32, unet); gaps are FNO minus U-Net.
    """
    means = errors.mean(axis=(-2, -1))
    boot = small_seed_bootstrap(errors)
    delta = means[:, :, :2] - means[:, :, 2, None]
    sampled = boot[:, :, :2] - boot[:, :, 2:3]

    log_l = np.log(LENGTHS)
    weights = (log_l - log_l.mean()) / np.sum((log_l - log_l.mean()) ** 2)
    slope_ci = interval(weights @ sampled[0, :, 0])
    h1 = {"slope": float(weights @ delta[0, :, 0]), "ci95": slope_ci, "supported": slope_ci[1] < 0}

    h2 = {}
    for i in (-2, -1):
        den, gains = delta[0, i, 0], sampled[0, i, 0] - sampled[0, i, 1]
        ratios = gains / sampled[0, i, 0]
        den_ci = interval(sampled[0, i, 0])
        ci = interval(ratios) if den_ci[0] > 0 else None
        fraction = float((delta[0, i, 0] - delta[0, i, 1]) / den)
        h2[str(LENGTHS[i])] = {"fraction": fraction, "ci95": ci,
                               "absolute_reduction": float(delta[0, i, 0] - delta[0, i, 1]),
                               "absolute_reduction_ci95": interval(gains),
                               "supported": bool(ci and fraction >= 0.5 and ci[0] > 0)}

    xs = [crossing(row[:, 0]) for row in delta]
    xbs = [crossing(row[:, 0]) for row in sampled]
    diff = xbs[0] - xbs[1]
    valid = np.isfinite(diff)
    diff_ci = interval(diff[valid]) if valid.mean() >= 0.975 and np.isfinite(xs).all() else None
    upper = float(np.quantile(sampled[1, :, 0].max(axis=0), 0.95))
    h3 = {"crossings": {"smooth": float(xs[0]), "piecewise": float(xs[1])},
          "difference_ci95": diff_ci, "fraction_with_both": float(valid.mean()),
          "piecewise_max_gap_upper95": upper,
          "supported": bool((diff_ci and (diff_ci[0] > 0 or diff_ci[1] < 0)) or upper < 0)}

    gaps = {"delta": delta.tolist(), "ci95": [[[interval(sampled[f, i, k]) for k in range(2)]
                                               for i in range(5)] for f in range(2)]}
    return {"means": means.tolist(), "gaps": gaps, "H1": h1, "H2": h2, "H3": h3}


def paired_gap(fno: np.ndarray, unet: np.ndarray) -> dict:
    """Gap and interval for one setting; arrays of shape (seeds, fields)."""
    boot = small_seed_bootstrap(np.stack([fno, unet]))
    return {"delta": float((fno - unet).mean()), "ci95": interval(boot[0] - boot[1]),
            "n_seeds": int(fno.shape[0])}
