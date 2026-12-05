"""Training protocol, stopping rule and evaluation used in the study."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from .models import UnitGaussianNormalized, build_model

BAND_EDGES = (0, 4, 8, 16, 32, np.inf)


@dataclass(frozen=True)
class Protocol:
    batch_size: int
    schedule: str          # "step": halve every 100 epochs; "cosine": 500-epoch cosine, then lr/100
    max_epochs: int
    lr: float = 1e-3
    weight_decay: float = 1e-4
    initial_epochs: int = 500
    check_every: int = 100


PROTOCOLS = {
    "fno12": Protocol(batch_size=20, schedule="step", max_epochs=1000),
    "fno32": Protocol(batch_size=20, schedule="step", max_epochs=1000),
    "unet": Protocol(batch_size=32, schedule="cosine", max_epochs=1500),
}


# ---------------------------------------------------------------- metrics
def relative_l2(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    """Per-field relative L2 error, shape (batch,)."""
    p, t = pred.reshape(pred.shape[0], -1), target.reshape(target.shape[0], -1)
    return torch.linalg.norm(p - t, dim=1) / (torch.linalg.norm(t, dim=1) + eps)


def error_bands(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Split each field's squared relative error into radial Fourier bands (Parseval).

    Returns (n_fields, 5); rows sum to the squared relative L2 error.
    """
    nx, ny = truth.shape[-2:]
    radius = np.hypot((np.fft.fftfreq(nx) * nx)[:, None], (np.fft.fftfreq(ny) * ny)[None, :])
    power = np.abs(np.fft.fft2(pred - truth, norm="ortho")) ** 2
    total = (truth**2).sum(axis=(1, 2))
    return np.stack([power[:, (radius >= a) & (radius < b)].sum(axis=1) / total
                     for a, b in zip(BAND_EDGES, BAND_EDGES[1:])], axis=1)


# ---------------------------------------------------------------- stopping rule
def window_check(val: np.ndarray, epoch: int) -> dict:
    """Stopping check after `epoch` completed epochs.

    With w = ceil(0.1 * epoch) and b_E the best validation loss through epoch E,
    stop if the best epoch precedes the last w epochs, or if
    1 - b_E / b_{E-w} < 1%.
    """
    window = (epoch + 9) // 10
    past = float(val[: epoch - window].min())
    index = int(np.argmin(val[:epoch]))
    best = float(val[index])
    early_best = index < epoch - window
    plateau = past == 0 or Decimal(str(best)) * 100 > Decimal(str(past)) * 99
    return dict(completed=epoch, best_epoch=index + 1, best_loss=best, prior_best=past,
                improvement=1 - best / past if past else 0.0, stop=early_best or plateau)


# ---------------------------------------------------------------- training
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def predict(model: torch.nn.Module, x: np.ndarray, device: str, batch: int = 32) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(x[i:i + batch]).float().unsqueeze(1).to(device)).squeeze(1).cpu()
           for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def evaluate(model: torch.nn.Module, x: np.ndarray, y: np.ndarray, device: str) -> dict:
    pred = predict(model, x, device)
    errors = relative_l2(torch.from_numpy(pred), torch.from_numpy(y)).numpy()
    bands = error_bands(pred.astype(float), y.astype(float))
    return {"relative_l2": errors, "bands": bands}


def train(model_name: str, seed: int, fit: tuple[np.ndarray, np.ndarray],
          validation: tuple[np.ndarray, np.ndarray], out_dir: Path, device: str = "cuda",
          log_every: int = 50, protocol: Protocol | None = None) -> dict:
    """Train one fit with the study protocol; keeps the validation-best weights."""
    proto = protocol or PROTOCOLS[model_name]
    seed_everything(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fx, fy = (torch.from_numpy(a).float().unsqueeze(1) for a in fit)
    vx, vy = (torch.from_numpy(a).float().unsqueeze(1) for a in validation)

    model = build_model(model_name)
    if isinstance(model, UnitGaussianNormalized):
        model.fit_statistics(fx[:, 0], fy[:, 0])
    model = model.to(device)
    loader = DataLoader(TensorDataset(fx, fy), batch_size=proto.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=proto.lr, weight_decay=proto.weight_decay)
    if proto.schedule == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=proto.initial_epochs)

    history, decisions, best = [], [], np.inf
    epoch, budget = 0, proto.initial_epochs
    while True:
        while epoch < budget:
            epoch += 1
            after_cosine = proto.schedule == "cosine" and epoch > proto.initial_epochs
            if after_cosine:
                for group in optimizer.param_groups:
                    group["lr"] = proto.lr * 0.01
            model.train()
            total = 0.0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                loss = relative_l2(model(x), y).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(x)
            if not after_cosine:
                scheduler.step()
            model.eval()
            with torch.no_grad():
                val = sum(relative_l2(model(x.to(device)), y.to(device)).sum().item()
                          for x, y in DataLoader(TensorDataset(vx, vy), batch_size=proto.batch_size))
            val /= len(vx)
            history.append({"epoch": epoch, "train_loss": total / len(fx), "val_loss": val,
                            "lr": optimizer.param_groups[0]["lr"]})
            if val < best:
                best = val
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict()},
                           out_dir / "best.pt")
            if log_every and epoch % log_every == 0:
                print(f"[{model_name} seed {seed}] epoch {epoch} train {total / len(fx):.5f} "
                      f"val {val:.5f}", flush=True)
        decision = window_check(np.array([h["val_loss"] for h in history]), epoch)
        decisions.append(decision)
        if decision["stop"] or epoch >= proto.max_epochs:
            break
        budget = min(proto.max_epochs, epoch + proto.check_every)

    summary = {"model": model_name, "seed": seed, "stop_epoch": epoch,
               "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
               "converged": bool(decisions[-1]["stop"]), "decisions": decisions}
    (out_dir / "history.json").write_text(json.dumps({"summary": summary, "history": history}))
    return summary


def load_trained(model_name: str, checkpoint: Path, device: str = "cpu") -> torch.nn.Module:
    model = build_model(model_name)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state))
    return model.to(device).eval()
