"""Paired Darcy datasets across permeability correlation lengths.

For each test index, one realization of latent white noise produces the inputs
of all ten settings (two coefficient families x five correlation lengths).
Every field is solved once on a 256 x 256 grid; the 128 and 64 grids are exact
nested restrictions of that solve.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

FAMILIES = ("smooth", "piecewise")
LENGTHS = (0.4, 0.2, 0.1, 0.05, 0.025)
SOLVE_N = 256
N_TRAIN, N_TEST, N_VALIDATION = 1000, 200, 100
# Generation seeds of the archived study. Reusing the same seed in every setting
# reuses the same white noise, which pairs fields across lengths and families.
TRAIN_SEED, TEST_SEED = 3998948338, 1737779708
SPLIT_SEED = 20260710
SMOOTH_SCALE = np.log(10.0) / 4  # log-field standard deviation of the smooth family
PIECEWISE_LEVELS = (3.0, 12.0)


# ---------------------------------------------------------------- latent field
@lru_cache(maxsize=8)
def _se_filter(intervals: int, ell: float) -> np.ndarray:
    """Square root of the periodized squared-exponential spectrum, unit variance."""
    k = 2 * np.pi * np.fft.fftfreq(2 * intervals, d=1 / intervals)
    root = np.exp(-0.25 * (ell * k) ** 2)
    root /= np.sqrt(np.mean(root**2))
    return root[:, None] * root[None, : intervals + 1]


def latent_field(ell: float, rng: np.random.Generator, n: int = SOLVE_N) -> np.ndarray:
    """Unit-variance Gaussian field on n endpoint-inclusive nodes of [0, 1]^2.

    White noise on a period-two torus is filtered in Fourier space; the unit
    square occupies one quarter, so opposite edges are not correlated.
    """
    from scipy.fft import irfft2, rfft2

    intervals = n - 1
    white = rng.standard_normal((2 * intervals, 2 * intervals))
    return irfft2(rfft2(white) * _se_filter(intervals, ell))[:n, :n]


def log_permeability(latent: np.ndarray, family: str) -> np.ndarray:
    if family == "smooth":
        return SMOOTH_SCALE * latent
    if family == "piecewise":
        low, high = np.log(PIECEWISE_LEVELS)
        return np.where(latent >= 0, high, low)
    raise ValueError(f"Unknown family {family!r}")


# ---------------------------------------------------------------- solver
def assemble(a: np.ndarray, h: float):
    """Five-point stencil for -div(a grad u) with harmonic means at cell faces."""
    from scipy.sparse import diags

    n = a.shape[0] - 2
    inv = 1.0 / a
    horizontal = (2.0 / h**2) / (inv[1:-1, :-1] + inv[1:-1, 1:])
    vertical = (2.0 / h**2) / (inv[:-1, 1:-1] + inv[1:, 1:-1])
    center = horizontal[:, :-1] + horizontal[:, 1:] + vertical[:-1] + vertical[1:]
    right = -horizontal[:, 1:].copy()
    right[:, -1] = 0  # no wrap between rows
    right = right.ravel()[:-1]
    below = -vertical[1:-1].ravel()
    return diags([below, right, center.ravel(), right, below], [-n, -1, 0, 1, n], format="csr")


def solve_pressure(a: np.ndarray, forcing: float = 1.0) -> np.ndarray:
    """Solve -div(a grad u) = forcing on [0,1]^2 with u = 0 on the boundary."""
    from scipy.sparse.linalg import spsolve

    n_full = a.shape[0]
    n = n_full - 2
    interior = spsolve(assemble(a, 1.0 / (n_full - 1)), np.full(n * n, forcing),
                       permc_spec="MMD_AT_PLUS_A")
    u = np.zeros((n_full, n_full))
    u[1:-1, 1:-1] = interior.reshape(n, n)
    return u


def nested_nodes(resolution: int, fine: int = SOLVE_N) -> np.ndarray:
    """Indices of the 256-grid nodes kept on the nested 128 or 64 grid (both ends kept)."""
    if resolution not in (64, 128, 256):
        raise ValueError("Grids are 64, 128 or 256")
    nodes = np.arange(fine)
    while len(nodes) > resolution:
        nodes = nodes[np.rint(np.linspace(0, len(nodes) - 1, len(nodes) // 2)).astype(int)]
    return nodes


def sample(family: str, ell: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One (log permeability, pressure) pair on the 256 grid."""
    log_a = log_permeability(latent_field(ell, rng), family)
    return log_a, solve_pressure(np.exp(log_a))


# ---------------------------------------------------------------- datasets
def dataset_path(root: Path, family: str, ell: float) -> Path:
    return Path(root) / f"{family}_{ell:g}.npz"


def generate_setting(family: str, ell: float, root: Path, progress: bool = True) -> Path:
    """Generate and store one setting: 64-grid training pool, 64/128/256 test grids."""
    arrays = {}
    for split, count, seed in (("train", N_TRAIN, TRAIN_SEED), ("test", N_TEST, TEST_SEED)):
        rng = np.random.default_rng(seed)
        x = np.empty((count, SOLVE_N, SOLVE_N), dtype=np.float32)
        y = np.empty_like(x)
        for i in range(count):
            x[i], y[i] = sample(family, ell, rng)
            if progress and (i + 1) % 100 == 0:
                print(f"{family} {ell:g} {split} {i + 1}/{count}", flush=True)
        for size in (64,) if split == "train" else (64, 128, 256):
            nodes = nested_nodes(size)
            arrays[f"{split}_x_{size}"] = x[:, nodes[:, None], nodes]
            arrays[f"{split}_y_{size}"] = y[:, nodes[:, None], nodes]
    path = dataset_path(root, family, ell)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def fit_validation_indices() -> tuple[list[int], list[int]]:
    """The fixed 900/100 split of the training pool, shared by all settings and models."""
    import torch

    order = torch.randperm(N_TRAIN, generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    return sorted(order[N_VALIDATION:]), sorted(order[:N_VALIDATION])


def load_setting(root: Path, family: str, ell: float) -> dict[str, np.ndarray]:
    with np.load(dataset_path(root, family, ell)) as f:
        return {k: f[k] for k in f.files}


# ---------------------------------------------------------------- dataset statistics
def radial_spectrum(fields: np.ndarray) -> np.ndarray:
    """Mean energy per integer radial shell of centered, Hann-windowed square fields."""
    n = fields.shape[-1]
    k = np.fft.fftfreq(n) * n
    rings = np.rint(np.hypot(k[:, None], k[None, :])).astype(int).ravel()
    window = np.outer(np.hanning(n), np.hanning(n))
    power = np.zeros(rings.max() + 1)
    for field in fields:
        centered = (field - np.sum(field * window) / np.sum(window)) * window
        power += np.bincount(rings, weights=np.abs(np.fft.fft2(centered)).ravel() ** 2,
                             minlength=len(power))
    return power / (len(fields) * n**2 * np.sum(window**2))


def mean_field_error(train_y: np.ndarray, test_y: np.ndarray) -> float:
    """Mean relative L2 error of predicting the mean fitting-split pressure for every input."""
    fit, _ = fit_validation_indices()
    mean = train_y[fit].astype(float).mean(axis=0).ravel()
    t = test_y.astype(float).reshape(len(test_y), -1)
    return float((np.linalg.norm(t - mean, axis=1) / np.linalg.norm(t, axis=1)).mean())
