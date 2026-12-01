"""AesDistill Student: teacher-conditioned color transforms."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def _color_summary(image: torch.Tensor) -> torch.Tensor:
    """RGB moments and 16-bin color occupancies on the unnormalized encoder view."""

    pixels = image.flatten(2).float()
    mean = pixels.mean(-1)
    standard_deviation = (pixels.var(-1, unbiased=False) + 1e-8).sqrt()
    indices = (pixels.detach().clamp(0, 1) * 16).long().clamp(max=15)
    histogram = pixels.new_zeros((image.shape[0], 3, 16))
    histogram.scatter_add_(2, indices, torch.ones_like(pixels))
    histogram = histogram / pixels.shape[-1]
    return torch.cat((mean, standard_deviation, histogram.flatten(1)), dim=1)


def _block(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(width, width, 3, padding=1, groups=width),
        nn.GroupNorm(8, width),
        nn.SiLU(),
        nn.Conv2d(width, width, 1),
        nn.SiLU(),
    )


def apply_curves(image: torch.Tensor, curves: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear per-channel monotone curves at unchanged pixel positions."""
    bins = curves.shape[-1] - 1
    coordinate = image.clamp(0, 1).flatten(2) * bins
    lower = coordinate.long().clamp(max=bins - 1)
    fraction = coordinate - lower
    low = curves.gather(2, lower)
    high = curves.gather(2, lower + 1)
    return (low + fraction * (high - low)).reshape_as(image)


def slice_grid(grid: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Trilinear (x,y,source-luminance) lookup in a coefficient volume."""
    batch, _, height, width = source.shape
    # align_corners=False: pixel centers occupy the interior of the unit square.
    y = (torch.arange(height, device=source.device).float() + 0.5) * 2 / height - 1
    x = (torch.arange(width, device=source.device).float() + 0.5) * 2 / width - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    luma = (source * source.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1)
    coordinates = torch.stack(
        (xx.expand(batch, -1, -1), yy.expand(batch, -1, -1), luma.clamp(0, 1) * 2 - 1), dim=-1
    ).unsqueeze(1)
    return F.grid_sample(
        grid, coordinates, mode="bilinear", padding_mode="border", align_corners=False
    ).squeeze(2)


class AesDistillStudent(nn.Module):
    """MobileNetV3-small + global curves + bounded bilateral color transforms."""

    feature_indices = (1, 3, 8, 12)

    def __init__(self, config: dict[str, Any], num_teachers: int = 4, load_pretrained: bool = True):
        super().__init__()
        self.config = dict(config)
        self.encoder_size = int(config.get("encoder_size", 256))
        self.grid_size = int(config.get("grid_size", 16))
        self.grid_depth = int(config.get("grid_depth", 8))
        self.curve_bins = int(config.get("curve_bins", 32))
        self.use_local = bool(config.get("use_local", True))
        width = int(config.get("width", 64))
        if min(self.encoder_size, self.grid_size, self.grid_depth, self.curve_bins) < 2:
            raise ValueError("Encoder, grid and curve dimensions must be positive and >= 2")
        if width % 8 or num_teachers < 1:
            raise ValueError("width must be divisible by 8 and num_teachers must be positive")
        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if (load_pretrained and config.get("pretrained", True))
            else None
        )
        self.encoder = mobilenet_v3_small(weights=weights).features
        # Stable small-batch behavior, retaining the pretrained normalization statistics.
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                module.requires_grad_(False)
        self.teacher_embedding = nn.Embedding(num_teachers, 32)
        self.context = nn.Sequential(
            nn.Linear(576 + 54 + 32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU()
        )
        self.global_head = nn.Linear(128, 3 * self.curve_bins + 12)
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in (16, 24, 48, 576))
        self.refine = nn.ModuleList(_block(width) for _ in range(4))
        self.condition = nn.Linear(128, width * 2)
        self.grid_head = nn.Conv2d(width, 12 * self.grid_depth, 1)
        nn.init.zeros_(self.global_head.weight)
        nn.init.zeros_(self.global_head.bias)
        nn.init.zeros_(self.grid_head.weight)
        nn.init.zeros_(self.grid_head.bias)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def predict(self, source: torch.Tensor, teacher: torch.Tensor) -> dict[str, torch.Tensor]:
        h, w = source.shape[-2:]
        scale = self.encoder_size / max(h, w)
        view = F.interpolate(
            source,
            size=(max(32, round(h * scale)), max(32, round(w * scale))),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        color = _color_summary(view)
        feature, features = (view - self.mean) / self.std, []
        for index, layer in enumerate(self.encoder):
            feature = layer(feature)
            if index in self.feature_indices:
                features.append(feature)
        context = self.context(
            torch.cat((features[-1].mean((-2, -1)), color, self.teacher_embedding(teacher)), dim=1)
        )
        global_parameters = self.global_head(context).float()
        logits = global_parameters[:, : 3 * self.curve_bins].reshape(-1, 3, self.curve_bins)
        # Strictly positive slopes; a 0.1 floor avoids flat, detail-destroying segments.
        increments = 0.9 * logits.softmax(-1) + 0.1 / self.curve_bins
        curves = F.pad(increments.cumsum(-1), (1, 0))
        affine = global_parameters[:, 3 * self.curve_bins :].reshape(-1, 3, 4)
        decoded = None
        for index in range(3, -1, -1):
            feature = self.lateral[index](features[index])
            if decoded is not None:
                feature = feature + F.interpolate(
                    decoded, size=feature.shape[-2:], mode="bilinear", align_corners=False
                )
            decoded = self.refine[index](feature)
        scale, shift = self.condition(context).chunk(2, dim=1)
        decoded = decoded * (1 + 0.5 * scale.tanh()[:, :, None, None]) + shift[:, :, None, None]
        decoded = F.adaptive_avg_pool2d(decoded, (self.grid_size, self.grid_size))
        grid = (
            self.grid_head(decoded)
            .float()
            .reshape(source.shape[0], 12, self.grid_depth, self.grid_size, self.grid_size)
        )
        return {"curves": curves, "global_affine": affine, "coefficient_grid": grid}

    @staticmethod
    def _affine(
        coefficients: torch.Tensor, image: torch.Tensor, ev: float, cross: float, bias: float
    ) -> torch.Tensor:
        # coefficients: B,3,4 or B,3,4,H,W; diagonal is strictly positive.
        if coefficients.ndim == 3:
            coefficients = coefficients[..., None, None]
        matrix = cross * coefficients[:, :, :3].tanh()
        eye = torch.eye(3, device=image.device)[None, :, :, None, None]
        diagonal = torch.exp(math.log(2) * ev * coefficients[:, :, :3].tanh())
        matrix = matrix * (1 - eye) + diagonal * eye
        return (matrix * image[:, None]).sum(2) + bias * coefficients[:, :, 3].tanh()

    def render(
        self,
        source: torch.Tensor,
        parameters: dict[str, torch.Tensor],
        *,
        local_strength: float = 1.0,
        strength: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        if not 0 <= strength <= 1 or not 0 <= local_strength <= 1:
            raise ValueError("strength and local_strength must be between 0 and 1")
        with torch.autocast(device_type=source.device.type, enabled=False):
            source = source.float()
            base = apply_curves(source, parameters["curves"].float())
            base = self._affine(parameters["global_affine"].float(), base, 2.0, 0.25, 0.10)
            raw = base
            if self.use_local and local_strength > 0:
                coefficients = slice_grid(parameters["coefficient_grid"].float(), source)
                coefficients = coefficients.reshape(source.shape[0], 3, 4, *source.shape[-2:])
                local = self._affine(coefficients, base, 1.5, 0.20, 0.12)
                raw = base + local_strength * (local - base)
            raw = source + strength * (raw - source)
        return {
            **parameters,
            "global_image": base.clamp(0, 1),
            "raw_image": raw,
            "image": raw.clamp(0, 1),
        }

    def forward(
        self,
        source: torch.Tensor,
        teacher: torch.Tensor,
        *,
        local_strength: float = 1.0,
        strength: float = 1.0,
    ):
        return self.render(
            source, self.predict(source, teacher), local_strength=local_strength, strength=strength
        )
