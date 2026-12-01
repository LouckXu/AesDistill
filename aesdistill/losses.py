"""Confidence-Weighted Color Supervision and color regularization."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _resize(image: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(
        image, size=(size, size), mode="bilinear", align_corners=False, antialias=True
    )


def _charbonnier(error: torch.Tensor, epsilon: float) -> torch.Tensor:
    return (error.square() + epsilon**2).sqrt() - epsilon


def _identity_coordinates(height: int, width: int, reference: torch.Tensor) -> torch.Tensor:
    y = torch.arange(height, device=reference.device, dtype=reference.dtype) + 0.5
    x = torch.arange(width, device=reference.device, dtype=reference.dtype) + 0.5
    yy, xx = torch.meshgrid(y * 2 / height - 1, x * 2 / width - 1, indexing="ij")
    return torch.stack((xx, yy), dim=-1)[None]


def _projected_quantiles(
    colors: torch.Tensor, weights: torch.Tensor, directions: torch.Tensor, quantiles: int
) -> torch.Tensor:
    """Batched weighted RGB quantiles [B,directions,Q], without ragged GPU indexing.

    Zero-weight points sort last and cannot be selected as quantile endpoints.
    Keeping fixed shapes avoids a device synchronization for each image's mask.
    All-zero examples return finite placeholders; their reliability is zero.
    """
    projected = directions[None] @ colors.transpose(1, 2)
    sortable = torch.where(weights[:, None] > 0, projected, torch.finfo(colors.dtype).max)
    order = sortable.argsort(dim=-1)
    values = projected.gather(-1, order)
    sorted_weights = weights[:, None].expand_as(projected).gather(-1, order)
    centers = (sorted_weights.cumsum(-1) - 0.5 * sorted_weights) / weights.sum(-1)[
        :, None, None
    ].clamp_min(1e-08)
    queries = torch.arange(quantiles, device=colors.device, dtype=colors.dtype) + 0.5
    queries = (
        (queries / quantiles)[None, None]
        .expand(colors.shape[0], directions.shape[0], -1)
        .contiguous()
    )
    last_valid = ((weights > 0).sum(-1) - 1).clamp_min(0)[:, None, None]
    upper = torch.minimum(torch.searchsorted(centers.contiguous(), queries), last_valid)
    lower = (upper - 1).clamp_min(0)
    low_cdf, high_cdf = (centers.gather(-1, lower), centers.gather(-1, upper))
    fraction = ((queries - low_cdf) / (high_cdf - low_cdf).clamp_min(1e-08)).clamp(0, 1)
    low_value, high_value = (values.gather(-1, lower), values.gather(-1, upper))
    return low_value + fraction * (high_value - low_value)


def _color_directions(count: int) -> torch.Tensor:
    anchors = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, -2.0],
        ]
    )
    if count > 6:
        indices = torch.arange(count - 6, dtype=torch.float32) + 0.5
        z = 1 - 2 * indices / (count - 6)
        radius = (1 - z.square()).sqrt()
        angle = indices * (math.pi * (3 - math.sqrt(5)))
        extra = torch.stack((radius * angle.cos(), radius * angle.sin(), z), dim=-1)
        anchors = torch.cat((anchors, extra))
    return F.normalize(anchors[:count], dim=-1)


class ConfidenceWeightedColorSupervision(nn.Module):
    """Confidence-weighted multi-scale color and regional distribution losses."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        self.config = {
            "color_weight": 1.0,
            "distribution_weight": 0.25,
            "grid_smooth_weight": 0.005,
            "curve_smooth_weight": 0.001,
            "gamut_weight": 0.02,
            "color_scales": (32, 64, 128),
            "distribution_size": 64,
            "distribution_max_points": 1024,
            "distribution_directions": 16,
            "distribution_quantiles": 128,
            "distribution_regions": 2,
            "use_matching": True,
            "use_confidence": True,
            "confidence_threshold": 0.05,
            "min_coverage": 0.1,
            "charbonnier_epsilon": 0.001,
            "grid_depth_weight": 1.0,
            "grid_spatial_weight": 1.0,
            **(dict(config) if config is not None else {}),
        }
        if not 0 < self.config["min_coverage"] <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        for name in (
            "distribution_max_points",
            "distribution_directions",
            "distribution_quantiles",
            "distribution_regions",
        ):
            if self.config[name] < 1:
                raise ValueError(f"{name} must be positive")
        if self.config["distribution_regions"] > self.config["distribution_size"]:
            raise ValueError("distribution_regions cannot exceed distribution_size")
        if self.config["distribution_max_points"] < self.config["distribution_regions"] ** 2:
            raise ValueError("distribution_max_points must allow at least one point per region")
        self.register_buffer(
            "directions", _color_directions(self.config["distribution_directions"])
        )

    def _aligned(
        self,
        image: torch.Tensor,
        target: torch.Tensor,
        grid: torch.Tensor,
        confidence: torch.Tensor,
        size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output_small, teacher_small = (_resize(image, size), _resize(target, size))
        displacement = grid - _identity_coordinates(grid.shape[1], grid.shape[2], grid)
        coordinates = F.interpolate(
            displacement.permute(0, 3, 1, 2),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1) + _identity_coordinates(size, size, grid)
        aligned_teacher = F.grid_sample(
            teacher_small, coordinates, mode="bilinear", padding_mode="border", align_corners=False
        )
        mask = F.interpolate(confidence, size=(size, size), mode="nearest")
        mask = torch.where(mask >= self.config["confidence_threshold"], mask, 0.0)
        valid_coordinates = (coordinates.abs() <= 1).all(-1)[:, None]
        return (output_small, aligned_teacher, mask * valid_coordinates)

    def _color(self, image: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        error = _charbonnier(image - target, self.config["charbonnier_epsilon"])
        mass = mask.flatten(1).sum(1) * image.shape[1]
        floor = image[0].numel() * self.config["min_coverage"]
        return ((error * mask).flatten(1).sum(1) / mass.clamp_min(floor)).mean()

    def _distribution(
        self, image: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        regions = self.config["distribution_regions"]
        height, width = image.shape[-2:]
        base_quota, remainder = divmod(self.config["distribution_max_points"], regions**2)
        terms = []
        for row in range(regions):
            for column in range(regions):
                bounds = (
                    slice(None),
                    slice(None),
                    slice(row * height // regions, (row + 1) * height // regions),
                    slice(column * width // regions, (column + 1) * width // regions),
                )
                quota = base_quota + int(row * regions + column < remainder)
                terms.append(
                    self._regional_distribution(image[bounds], target[bounds], mask[bounds], quota)
                )
        return torch.stack(terms).mean()

    def _regional_distribution(
        self, image: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, quota: int
    ) -> torch.Tensor:
        count = min(quota, image.shape[-2] * image.shape[-1])
        positions = (
            torch.linspace(0, image.shape[-2] * image.shape[-1] - 1, count, device=image.device)
            .round()
            .long()
        )
        output_points = image.flatten(2).transpose(1, 2)[:, positions]
        target_points = target.flatten(2).transpose(1, 2)[:, positions]
        weights = mask.flatten(1)[:, positions]
        output_quantiles = _projected_quantiles(
            output_points, weights, self.directions, self.config["distribution_quantiles"]
        )
        target_quantiles = _projected_quantiles(
            target_points, weights, self.directions, self.config["distribution_quantiles"]
        )
        reliability = (weights.sum(-1) / (count * self.config["min_coverage"])).clamp_max(1)
        distances = _charbonnier(
            output_quantiles - target_quantiles, self.config["charbonnier_epsilon"]
        ).mean(dim=(1, 2))
        return (reliability * distances).mean()

    def forward(
        self,
        output: Mapping[str, torch.Tensor],
        source: torch.Tensor,
        target: torch.Tensor,
        correspondence: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=source.device.type, enabled=False):
            image, raw = (output["image"].float(), output["raw_image"].float())
            source, target = (source.detach().float(), target.detach().float())
            grid = correspondence["grid"].detach().float()
            confidence = correspondence["confidence"].detach().float().clamp(0, 1)
            if not self.config["use_matching"]:
                grid = _identity_coordinates(grid.shape[1], grid.shape[2], grid).expand_as(grid)
            if not self.config["use_confidence"]:
                confidence = torch.ones_like(confidence)
            zero = image.sum() * 0
            terms = {}
            if self.config["color_weight"]:
                terms["color"] = torch.stack(
                    [
                        self._color(*self._aligned(image, target, grid, confidence, int(size)))
                        for size in self.config["color_scales"]
                    ]
                ).mean()
            else:
                terms["color"] = zero
            terms["distribution"] = (
                self._distribution(
                    *self._aligned(
                        image, target, grid, confidence, self.config["distribution_size"]
                    )
                )
                if self.config["distribution_weight"]
                else zero
            )
            terms["gamut"] = (F.relu(-raw).square() + F.relu(raw - 1).square()).mean()
            coefficients = output["coefficient_grid"].float()
            for name, axis in (("depth", 2), ("vertical", 3), ("horizontal", 4)):
                terms[f"grid_{name}"] = (
                    torch.diff(coefficients, dim=axis).square().mean()
                    if coefficients.shape[axis] > 1
                    else coefficients.sum() * 0
                )
            terms["grid_smooth"] = (
                self.config["grid_depth_weight"] * terms["grid_depth"]
                + self.config["grid_spatial_weight"]
                * (terms["grid_vertical"] + terms["grid_horizontal"])
                / 2
            )
            curves = output["curves"].float()
            terms["curve_smooth"] = (
                torch.diff(curves, n=2, dim=-1).square().mean()
                if curves.shape[-1] > 2
                else curves.sum() * 0
            )
            terms["loss"] = sum(
                self.config[f"{name}_weight"] * terms[name]
                for name in ("color", "distribution", "gamut", "grid_smooth", "curve_smooth")
            )
            terms["coverage"] = confidence.mean().detach()
            terms["accepted_fraction"] = (
                (confidence >= self.config["confidence_threshold"]).float().mean().detach()
            )
            return terms
