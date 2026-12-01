"""Cache Confidence-Aware Correspondence before student training."""

import argparse
from itertools import groupby
from pathlib import Path

import torch
import yaml

from aesdistill.correspondence import CorrespondenceConfig, FrozenDINO, feature_correspondence
from aesdistill.data import cache_path, load_image, read_manifest


@torch.inference_mode()
def run(args):
    config = yaml.safe_load(args.config.read_text())
    device = torch.device(args.device)
    matching = config["matching"]
    encoder = FrozenDINO(matching["model_name"], local_files_only=matching["local_files_only"]).to(
        device
    )
    settings = CorrespondenceConfig(
        **{
            k: matching[k]
            for k in ("max_displacement", "min_cosine", "min_margin", "cycle_tolerance")
        }
    )
    size = config["training"]["image_size"]
    spec = {"matching": matching, "image_size": size}
    rows = [r for r in read_manifest(args.manifest) if r["split"] in ("train", "validation")]
    rows.sort(key=lambda r: (r["dataset"], r["source_id"]))
    completed = 0
    for _, group in groupby(rows, key=lambda r: (r["dataset"], r["source_id"])):
        pending = []
        for row in group:
            path = cache_path(args.cache_root, row)
            if path.exists():
                old = torch.load(path, map_location="cpu", weights_only=True)
                if old["spec"] != spec:
                    raise ValueError("Cache settings differ. Use a new cache directory.")
            else:
                pending.append(row)
        if not pending:
            continue
        source = load_image(args.data_root / pending[0]["source"], size)[None].to(device)
        targets = torch.stack([load_image(args.data_root / r["target"], size) for r in pending]).to(
            device
        )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and config["training"]["mixed_precision"],
        ):
            source_features = encoder(source, matching["grid_size"])
            target_features = encoder(targets, matching["grid_size"])
        result = feature_correspondence(
            source_features.expand(len(pending), -1, -1, -1), target_features, settings
        )
        for i, row in enumerate(pending):
            path = cache_path(args.cache_root, row)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({**{k: v[i].cpu() for k, v in result.items()}, "spec": spec}, path)
            completed += 1
        if completed % 200 == 0:
            print(f"Cached {completed} pairs.", flush=True)
    print(f"Cached {completed} new pairs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/aesdistill.yaml")
    parser.add_argument("--manifest", type=Path, default="data/pairs.jsonl")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default="cache")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
