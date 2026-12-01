"""Compute the paper's Joint Score from dataset-level assessment means."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def percentile_scores(raw, pool):
    return 100 * ((pool < raw).mean(axis=0) + 0.5 * (pool == raw).mean(axis=0))


def summarize(data):
    by_method = {}
    for dataset, rows in data["datasets"].items():
        # Rows in the pool represent 20 baselines, four teachers and the source image.
        pool = np.array([r["scores"] for r in rows if r["group"] not in ("student", "expert")])
        if pool.shape != (25, 16):
            raise ValueError(f"Expected 25 reference entries and 16 assessments for {dataset}.")
        for row in rows:
            if row["group"] != "expert":
                by_method.setdefault(row["name"], []).append(percentile_scores(row["scores"], pool))

        # Each expert reference is defined on its own dataset, before calibration.
        raw = np.mean([r["scores"] for r in rows if r["group"] == "expert"], axis=0)
        label = {"fivek": "FiveK", "ppr10k": "PPR10K"}[dataset]
        by_method[f"{label} expert mean"] = [percentile_scores(raw, pool)]

    combined = []
    for name, datasets in by_method.items():
        scores = np.mean(datasets, axis=0)
        combined.append(
            {
                "method": name,
                "joint_score": float(scores.mean()),
                "aesthetic_score": float(scores[:12].mean()),
                "quality_score": float(scores[12:].mean()),
            }
        )
    return sorted(combined, key=lambda row: -row["joint_score"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default="evaluation/assessment_means.json")
    parser.add_argument("--output", type=Path, help="Optional CSV destination.")
    args = parser.parse_args()
    rows = summarize(json.loads(args.input.read_text(encoding="utf-8")))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(f"{row['method']}: {row['joint_score']:.2f}")


if __name__ == "__main__":
    main()
