"""Confidence-Aware Correspondence with frozen DINOv2 features."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class FrozenDINO(nn.Module):
    """Frozen DINOv2 features for offline source-teacher correspondence."""

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        *,
        local_files_only: bool = False,
        model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if model is None:
            from transformers import Dinov2Model

            model = Dinov2Model.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def train(self, mode: bool = True) -> FrozenDINO:
        super().train(mode)
        self.model.eval()
        return self

    def extract(self, image: torch.Tensor, grid_size: int = 28) -> torch.Tensor:
        resized = F.interpolate(
            image.float(),
            size=(grid_size * 14, grid_size * 14),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        pixels = (resized - self.mean) / self.std
        tokens = self.model(pixel_values=pixels).last_hidden_state[:, 1:]
        features = tokens.transpose(1, 2).reshape(image.shape[0], -1, grid_size, grid_size)
        return F.normalize(features.float(), dim=1, eps=1e-6)

    def forward(self, image: torch.Tensor, grid_size: int = 28) -> torch.Tensor:
        return self.extract(image, grid_size)


@dataclass(frozen=True)
class CorrespondenceConfig:
    max_displacement: int = 4
    min_cosine: float = 0.55
    min_margin: float = 0.02
    cycle_tolerance: float = 1.5


@torch.no_grad()
def feature_correspondence(
    source_feat: torch.Tensor,
    target_feat: torch.Tensor,
    config: CorrespondenceConfig | Mapping[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Match source cells to target cells using local cosine and reciprocal checks.

    Returns align_corners=False target coordinates [B,H,W,2], soft confidence
    [B,1,H,W], and mean soft confidence [B]. All cache fields are detached.
    """
    settings = (
        CorrespondenceConfig(**config)
        if isinstance(config, Mapping)
        else config or CorrespondenceConfig()
    )
    if source_feat.shape != target_feat.shape or source_feat.ndim != 4:
        raise ValueError("Source and target features must have the same BCHW shape")
    batch, _, height, width = source_feat.shape
    device = source_feat.device
    with torch.autocast(device_type=device.type, enabled=False):
        source = F.normalize(source_feat.detach().float().flatten(2), dim=1, eps=1e-6)
        target = F.normalize(target_feat.detach().float().flatten(2), dim=1, eps=1e-6)
        scores = source.transpose(1, 2) @ target
        yy, xx = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        cells = torch.stack((xx.flatten(), yy.flatten()), dim=-1).float()
        distance_sq = (cells[:, None] - cells[None]).square().sum(-1)
        scores.masked_fill_(distance_sq[None] > settings.max_displacement**2, -torch.inf)
        top = scores.topk(min(2, height * width), dim=-1)
        best_score, forward = top.values[..., 0], top.indices[..., 0]
        if top.values.shape[-1] > 1:
            margin = best_score - top.values[..., 1]
            margin = torch.where(torch.isfinite(margin), margin, torch.ones_like(margin))
        else:
            margin = torch.ones_like(best_score)
        backward = scores.argmax(dim=1)
        returned = backward.gather(1, forward)
        cycle_error = (cells[returned] - cells[None]).square().sum(-1).sqrt()
        valid = (
            (best_score >= settings.min_cosine)
            & (margin >= settings.min_margin)
            & (cycle_error <= settings.cycle_tolerance)
        )
        cosine_weight = (
            (best_score - settings.min_cosine) / max(1 - settings.min_cosine, 1e-6)
        ).clamp(0, 1)
        uniqueness = (margin / max(settings.min_margin * 4, 1e-6)).clamp(0, 1)
        cycle_weight = torch.exp(-cycle_error / max(settings.cycle_tolerance, 1e-6))
        confidence = (valid * cosine_weight * uniqueness * cycle_weight).reshape(
            batch, 1, height, width
        )
        target_cells = cells[forward]
        grid = torch.stack(
            (
                (target_cells[..., 0] + 0.5) * 2 / width - 1,
                (target_cells[..., 1] + 0.5) * 2 / height - 1,
            ),
            dim=-1,
        ).reshape(batch, height, width, 2)
        return {
            "grid": grid.detach(),
            "confidence": confidence.detach(),
            "coverage": confidence.flatten(1).mean(1).detach(),
        }
