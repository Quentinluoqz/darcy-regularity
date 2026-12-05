"""FNO (12 or 32 modes) and U-Net, with state-dict layouts matching the archived weights."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------- FNO
class SpectralConv2d(nn.Module):
    """Complex linear map on the lowest `modes` Fourier modes along each axis."""

    def __init__(self, channels: int, modes: int) -> None:
        super().__init__()
        self.modes = modes
        scale = 1 / (channels * channels)
        shape = (channels, channels, modes, modes)
        self.weights1 = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(*shape, dtype=torch.cfloat))

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, nx, ny = x.shape
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))
        m1, m2 = min(self.modes, nx // 2), min(self.modes, ny // 2 + 1)
        out = torch.zeros(batch, channels, nx, ny // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m1, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out[:, :, -m1:, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(nx, ny), dim=(-2, -1))


class FNOBlock2d(nn.Module):
    def __init__(self, width: int, modes: int, activation: nn.Module) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, modes)
        self.local = nn.Conv2d(width, width, kernel_size=1)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.spectral(x) + self.local(x))


class FNO2d(nn.Module):
    """Four Fourier layers of width 32 with (x, y) coordinate channels (Li et al., 2021)."""

    def __init__(self, modes: int, width: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        act = nn.ReLU()
        self.lift = nn.Conv2d(3, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [FNOBlock2d(width, modes, act if i < n_layers - 1 else nn.Identity())
             for i in range(n_layers)])
        self.project = nn.Sequential(nn.Linear(width, 128), act, nn.Linear(128, 1))

    def forward(self, x: Tensor) -> Tensor:
        gx = torch.linspace(0.0, 1.0, x.shape[-2], dtype=x.dtype, device=x.device)
        gy = torch.linspace(0.0, 1.0, x.shape[-1], dtype=x.dtype, device=x.device)
        mx, my = torch.meshgrid(gx, gy, indexing="xy")
        grid = torch.stack((mx, my)).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
        x = self.lift(torch.cat((x, grid), dim=1))
        for block in self.blocks:
            x = block(x)
        return self.project(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class UnitGaussianNormalized(nn.Module):
    """Normalize inputs and decode outputs with per-node statistics of the fitting split.

    On a different grid the frozen statistics are bilinearly interpolated
    (endpoint aligned), which is how the zero-shot evaluation queries the FNO.
    """

    def __init__(self, operator: nn.Module, resolution: int = 64, eps: float = 1e-5) -> None:
        super().__init__()
        self.operator = operator
        self.eps = eps
        for name, value in (("input_mean", 0.0), ("input_std", 1.0),
                            ("target_mean", 0.0), ("target_std", 1.0)):
            self.register_buffer(name, torch.full((resolution, resolution), value))

    @torch.no_grad()
    def fit_statistics(self, inputs: Tensor, targets: Tensor) -> None:
        self.input_mean.copy_(inputs.float().mean(0))
        self.input_std.copy_((inputs.float().std(0, unbiased=True) + self.eps).clamp_min(self.eps))
        self.target_mean.copy_(targets.float().mean(0))
        self.target_std.copy_((targets.float().std(0, unbiased=True) + self.eps).clamp_min(self.eps))

    @staticmethod
    def _on_grid(stat: Tensor, like: Tensor) -> Tensor:
        if stat.shape != like.shape[-2:]:
            stat = F.interpolate(stat[None, None], size=like.shape[-2:], mode="bilinear",
                                 align_corners=True)[0, 0]
        return stat

    def forward(self, x: Tensor) -> Tensor:
        z = (x - self._on_grid(self.input_mean, x)) / self._on_grid(self.input_std, x)
        y = self.operator(z)
        return y * self._on_grid(self.target_std, y) + self._on_grid(self.target_mean, y)


# ---------------------------------------------------------------- U-Net
class ConvBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, activation: nn.Module) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), activation,
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), activation)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class UNet2d(nn.Module):
    """Four-level encoder-decoder with skip connections, base width 64 (Ronneberger et al., 2015)."""

    def __init__(self, width: int = 64, n_levels: int = 4) -> None:
        super().__init__()
        act = nn.GELU()
        chs = [width * 2**i for i in range(n_levels)]
        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        in_ch = 1
        for ch in chs:
            self.encoder_blocks.append(ConvBlock2d(in_ch, ch, act))
            in_ch = ch
        self.bottleneck = ConvBlock2d(chs[-1], chs[-1], act)
        for i in range(n_levels - 1, -1, -1):
            up = chs[i + 1] if i + 1 < n_levels else chs[-1]
            self.decoder_blocks.append(ConvBlock2d(up + chs[i], chs[i], act))
        self.head = nn.Conv2d(chs[0], 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        skips = []
        for enc in self.encoder_blocks:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for dec, skip in zip(self.decoder_blocks, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)


MODELS = ("fno12", "fno32", "unet")


def build_model(name: str) -> nn.Module:
    if name == "fno12":
        return UnitGaussianNormalized(FNO2d(modes=12))
    if name == "fno32":
        return UnitGaussianNormalized(FNO2d(modes=32))
    if name == "unet":
        return UNet2d()
    raise ValueError(f"Unknown model {name!r}")


def count_parameters(model: nn.Module) -> int:
    """Trainable tensor entries (a complex weight counts once, as in the archived runs)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
