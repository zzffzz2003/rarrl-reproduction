"""Pick PPO hyperparameters from a sweep using validation scenarios only.

Criterion: discounted return of the greedy policy at the final checkpoint, averaged over tasks.
"""

import argparse
import csv
import json
from pathlib import Path


def final_row(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        record = {"run": run.name, "width": config["ppo"]["width"],
                  "entropy_coef": config["ppo"]["entropy_coef"]}
        scores = []
        for task in config["tasks"]:
            last = final_row(run / task / "validation_curve.csv")
            record[f"{task}_discounted_return"] = float(last["discounted_return"])
            record[f"{task}_success"] = float(last["success"])
            record[f"{task}_think_steps"] = float(last["think_steps"])
            scores.append(float(last["discounted_return"]))
        record["mean_discounted_return"] = sum(scores) / len(scores)
        rows.append(record)
    best = max(rows, key=lambda r: r["mean_discounted_return"])
    for row in rows:
        row["selected"] = row is best
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['run']:14s} " + " ".join(
            f"{k.split('_')[0][:4]}:{v:+.3f}" if isinstance(v, float) else "" for k, v in row.items()
            if k.endswith("discounted_return")) + ("  <- selected" if row["selected"] else ""))


if __name__ == "__main__":
    main()
