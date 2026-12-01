"""Build a source–teacher pair manifest from a CSV of source image splits."""

import argparse
import csv
import json
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits", required=True, type=Path, help="CSV with dataset, source_id and split columns."
    )
    parser.add_argument("--config", default="configs/aesdistill.yaml", type=Path)
    parser.add_argument("--output", default="data/pairs.jsonl", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with (
        args.splits.open(newline="", encoding="utf-8") as source,
        args.output.open("w", encoding="utf-8") as dest,
    ):
        for row in csv.DictReader(source):
            for teacher in config["teachers"]:
                pair = {
                    **row,
                    "teacher": teacher,
                    "source": f"{row['dataset']}/sources/{row['source_id']}.png",
                    "target": f"{row['dataset']}/teachers/{teacher}/{row['source_id']}.png",
                }
                dest.write(json.dumps(pair) + "\n")
                count += 1
    print(f"Wrote {count} source-teacher pairs.")


if __name__ == "__main__":
    main()
