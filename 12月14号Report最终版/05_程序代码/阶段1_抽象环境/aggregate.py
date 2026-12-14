"""Summarize several seeds' comparison runs as mean and standard deviation (Table II style)."""

import argparse
import csv
from pathlib import Path

import numpy as np

from compare import NAMES, TASK_NAMES

COLUMNS = (("success", "成功率 (%)", 100, ".1f"), ("think_steps", "推理步数", 1, ".2f"),
           ("reasoning_units", "推理成本", 1, ".1f"), ("steps", "执行步数", 1, ".1f"),
           ("discounted_return", "折扣回报", 1, ".3f"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="comparison output folders, one per seed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for folder in args.runs:
        with (folder / "comparison.csv").open(encoding="utf-8") as f:
            rows.extend({**row, "run": folder.name} for row in csv.DictReader(f))
    lines = [f"# 多种子汇总（{len(args.runs)} 个种子）", "",
             "每格为配对回放的种子均值 ± 标准差，每个种子 200 个测试场景。"
             "规则与动态规划在各种子间只有选参可能不同；PPO 的差异来自训练种子。", ""]
    table = []
    for task in dict.fromkeys(r["task"] for r in rows):
        lines += [f"## {TASK_NAMES[task]}", "",
                  "| 策略 | " + " | ".join(c[1] for c in COLUMNS) + " | 精确成功率 (%) |",
                  "|---|" + "---:|" * (len(COLUMNS) + 1)]
        for policy in dict.fromkeys(r["policy"] for r in rows if r["task"] == task):
            group = [r for r in rows if r["task"] == task and r["policy"] == policy]
            cells, record = [], {"task": task, "policy": policy, "seeds": len(group)}
            for key, _, scale, fmt in COLUMNS:
                values = scale * np.array([float(r[f"paired_{key}"]) for r in group])
                record[f"{key}_mean"], record[f"{key}_std"] = values.mean(), values.std(ddof=1) if len(values) > 1 else 0.0
                cells.append(f"{values.mean():{fmt}} ± {record[f'{key}_std']:{fmt}}")
            exact = [float(r["exact_success"]) for r in group if r.get("exact_success")]
            cells.append(f"{100 * np.mean(exact):.1f}" if exact else "—")
            lines.append(f"| {NAMES[policy]} | " + " | ".join(cells) + " |")
            table.append(record)
        lines.append("")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "多种子汇总.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (args.output / "seed_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
