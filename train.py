"""Train the four-condition AesDistill Student from cached teacher pairs."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from aesdistill.data import TeacherPairs
from aesdistill.losses import ConfidenceWeightedColorSupervision
from aesdistill.model import AesDistillStudent


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def autocast(config, device):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and config["training"]["mixed_precision"],
    )


@torch.no_grad()
def validate(model, loader, config, device):
    model.eval()
    criterion = ConfidenceWeightedColorSupervision().to(device)
    buckets = defaultdict(list)
    for host in loader:
        batch = move(host, device)
        with autocast(config, device):
            output = model(batch["source"], batch["teacher_index"], local_strength=1.0)
        for i in range(len(batch["source"])):
            terms = criterion(
                {k: v[i : i + 1] for k, v in output.items()},
                batch["source"][i : i + 1],
                batch["target"][i : i + 1],
                {k: batch[k][i : i + 1] for k in ("grid", "confidence")},
            )
            buckets[(host["dataset"][i], host["teacher"][i])].append(
                float(terms["color"] + 0.25 * terms["distribution"])
            )
    group_means = {"/".join(key): float(np.mean(values)) for key, values in buckets.items()}
    return {"selection_loss": float(np.mean(list(group_means.values()))), "groups": group_means}


def run(args):
    config = yaml.safe_load(args.config.read_text())
    settings = config["training"]
    device = torch.device(args.device)
    seed_all(config["seed"])
    old = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if old and old["config"] != config:
        raise ValueError("Resume with the same training configuration.")
    model = AesDistillStudent(
        config["model"], len(config["teachers"]), load_pretrained=old is None
    ).to(device)
    criterion = ConfidenceWeightedColorSupervision(config["loss"]).to(device)
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    groups = [
        {
            "params": [p for p in model.parameters() if p.requires_grad and id(p) in encoder_ids],
            "lr": settings["encoder_learning_rate"],
        },
        {
            "params": [
                p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids
            ],
            "lr": settings["learning_rate"],
        },
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["epochs"])
    start, best = 0, float("inf")
    if old:
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        scheduler.load_state_dict(old["scheduler"])
        start, best = old["epoch"], old["best_loss"]
    loaders = {}
    for split in ("train", "validation"):
        dataset = TeacherPairs(args.manifest, args.data_root, args.cache_root, config, split)
        loaders[split] = DataLoader(
            dataset,
            batch_size=settings["batch_size"],
            shuffle=split == "train",
            num_workers=settings["workers"],
            persistent_workers=settings["workers"] > 0,
            pin_memory=device.type == "cuda",
        )
    args.output.mkdir(parents=True, exist_ok=True)
    accumulation = settings["accumulation"]
    train_loader = loaders["train"]
    for epoch in range(start + 1, settings["epochs"] + 1):
        seed_all(config["seed"] + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        amount = min(
            1.0,
            max(
                0.0,
                (epoch - settings["global_warmup_epochs"]) / max(1, settings["local_ramp_epochs"]),
            ),
        )
        total, processed = 0.0, 0
        for step, host in enumerate(train_loader):
            batch = move(host, device)
            with autocast(config, device):
                output = model(batch["source"], batch["teacher_index"], local_strength=amount)
            terms = criterion(
                output,
                batch["source"],
                batch["target"],
                {k: batch[k] for k in ("grid", "confidence")},
            )
            if not torch.isfinite(terms["loss"]):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}.")
            group_start = (step // accumulation) * accumulation
            group_samples = min(
                accumulation * train_loader.batch_size,
                len(train_loader.dataset) - group_start * train_loader.batch_size,
            )
            n = len(batch["source"])
            (terms["loss"] * n / group_samples).backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(terms["loss"].detach()) * n
            processed += n
            if (step + 1) % settings["log_every"] == 0:
                print(
                    f"Epoch {epoch}, batch {step + 1}/{len(train_loader)}, loss {total / processed:.5f}",
                    flush=True,
                )
        scheduler.step()
        result = None
        if epoch % settings["validation_every"] == 0 or epoch == settings["epochs"]:
            result = validate(model, loaders["validation"], config, device)
        state = {
            "model": model.state_dict(),
            "model_config": config["model"],
            "teachers": config["teachers"],
            "epoch": epoch,
        }
        if result is not None and result["selection_loss"] < best:
            best = result["selection_loss"]
            torch.save(state, args.output / "best.pt")
        torch.save(
            {
                **state,
                "config": config,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_loss": best,
            },
            args.output / "last.pt",
        )
        record = {
            "epoch": epoch,
            "training_loss": total / processed,
            "local_strength": amount,
            "validation": result,
        }
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/aesdistill.yaml")
    parser.add_argument("--manifest", type=Path, default="data/pairs.jsonl")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default="cache")
    parser.add_argument("--output", type=Path, default="runs/student")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resume", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
