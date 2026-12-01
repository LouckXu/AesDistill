"""Relative-path image pairs and cached source-teacher correspondence."""

import json
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def read_manifest(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        for field in ("source", "target"):
            name = PurePosixPath(row[field])
            if name.is_absolute() or ".." in name.parts or "\\" in row[field] or ":" in row[field]:
                raise ValueError("Manifest images must use paths relative to --data-root.")
    return rows


def load_image(path, size=None):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if size is not None:
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1)


def cache_path(root, row):
    return Path(root) / row["dataset"] / row["source_id"] / (row["teacher"] + ".pt")


class TeacherPairs(Dataset):
    def __init__(self, manifest, data_root, cache_root, config, split):
        self.rows = [r for r in read_manifest(manifest) if r["split"] == split]
        if not self.rows:
            raise ValueError(f"No {split} pairs in the manifest.")
        self.data_root = Path(data_root)
        self.cache_root = Path(cache_root)
        self.teachers = config["teachers"]
        self.size = config["training"]["image_size"]
        self.spec = {"matching": config["matching"], "image_size": self.size}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        cached = torch.load(cache_path(self.cache_root, row), map_location="cpu", weights_only=True)
        if cached["spec"] != self.spec:
            raise ValueError("Cache settings differ. Rebuild correspondence with this config.")
        return {
            "source": load_image(self.data_root / row["source"], self.size),
            "target": load_image(self.data_root / row["target"], self.size),
            "teacher_index": self.teachers.index(row["teacher"]),
            "teacher": row["teacher"],
            "dataset": row["dataset"],
            "source_id": row["source_id"],
            "grid": cached["grid"].float(),
            "confidence": cached["confidence"].float(),
        }
