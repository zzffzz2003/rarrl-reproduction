"""Summarize C2 runs: per-policy success, cost and time; paired comparisons on the same tasks.

    python c2_summarize.py --runs ../c2_results/run_0.jsonl ../c2_results/run_1.jsonl ../c2_results/run_2.jsonl
"""

import argparse
import json
import random
import statistics
from pathlib import Path

NAMES = {"never": "从不推理", "always1": "总用档位 1", "always2": "总用档位 2", "threshold": "阈值规则",
         "ppo100": "冻结 PPO（种子 100）", "ppo101": "冻结 PPO（种子 101）",
         "always2_unbudgeted": "总用档位 2（不限预算）", "dp_rule": "DP 规则（按预算分配）"}
SHORT = {"pick_and_place_simple": "simple", "pick_heat_then_place_in_recep": "heat",
         "pick_cool_then_place_in_recep": "cool", "pick_clean_then_place_in_recep": "clean"}


def pct(v):
    return f"{100 * statistics.mean(v):.1f}%" if v else "—"


def paired_ci(a, b, rounds=4000, seed=0):
    """Bootstrap 95% CI of mean(a - b) over tasks (a, b are 0/1 lists aligned by task)."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    means = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(rounds))
    return statistics.mean(d), means[int(.025 * rounds)], means[int(.975 * rounds)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(l) for f in args.runs for l in open(f, encoding="utf-8") if l.strip()]
    policies = [p for p in NAMES if any(r["policy"] == p for r in rows)]
    tasks = sorted({r["task"] for r in rows})
    complete = [t for t in tasks if all(any(r["task"] == t and r["policy"] == p for r in rows) for p in policies)]
    by = {(r["task"], r["policy"]): r for r in rows}
    kinds = [k for k in SHORT if any(r["task_type"] == k for r in rows)]
    lines = [f"# C2 results ({len(complete)} tasks with every policy; {len(rows)} episodes)", "",
             "| 策略 | 成功率 | " + " | ".join(f"{SHORT[k]} (n={sum(1 for t in complete if by[(t, policies[0])]['task_type'] == k)})" for k in kinds)
             + " | 选对物体 | 处理方式对 | 选对容器 | 调用次数 | token | LLM 秒 | 总秒 | 超预算 |",
             "|---|---:|" + "---:|" * len(kinds) + "---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in policies:
        g = [by[(t, p)] for t in complete]
        cells = [pct([r["success"] for r in g if r["task_type"] == k]) for k in kinds]
        lines.append(f"| {NAMES[p]} | {pct([r['success'] for r in g])} | " + " | ".join(cells)
                     + f" | {pct([r['target_type_ok'] for r in g])} | {pct([r['process_ok'] for r in g])} | "
                     f"{pct([r['receptacle_type_ok'] for r in g])} | {statistics.mean(r['calls'] for r in g):.2f} | "
                     f"{statistics.mean(r['tokens'] for r in g):.0f} | {statistics.mean(r['llm_seconds'] for r in g):.1f} | "
                     f"{statistics.mean(r['wall_seconds'] for r in g):.1f} | {pct([r.get('overspent', False) for r in g])} |")
    lines += ["", "## 配对比较（同一批任务，成功率差值与 95% bootstrap 置信区间）", "",
              "| 比较 | 差值 | 95% 区间 | 前者赢 / 后者赢 / 平 |", "|---|---:|---:|---:|"]
    pairs = [("ppo100", "threshold"), ("ppo101", "threshold"), ("ppo100", "never"), ("ppo100", "always2"),
             ("threshold", "never"), ("always2", "always1"), ("ppo100", "always2_unbudgeted"),
             ("dp_rule", "ppo100"), ("dp_rule", "threshold"), ("dp_rule", "always2")]
    for a, b in pairs:
        if a not in policies or b not in policies:
            continue
        x = [int(by[(t, a)]["success"]) for t in complete]
        y = [int(by[(t, b)]["success"]) for t in complete]
        m, lo, hi = paired_ci(x, y)
        wins = sum(i > j for i, j in zip(x, y)), sum(i < j for i, j in zip(x, y)), sum(i == j for i, j in zip(x, y))
        lines.append(f"| {NAMES[a]} − {NAMES[b]} | {100 * m:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {wins[0]} / {wins[1]} / {wins[2]} |")
    lines += ["", "## 各阶段的平均档位", "", "| 策略 | 导航 | 检查 | 拿起 | 携带 | 放置 |", "|---|---:|---:|---:|---:|---:|"]
    for p in policies:
        g = [by[(t, p)] for t in complete]
        avg = []
        for phase in ("navigate", "inspect", "pick", "carry", "deliver"):
            lv = [l for r in g for ph, l in r["levels"] if ph == phase]
            avg.append(f"{statistics.mean(lv):.2f}" if lv else "—")
        lines.append(f"| {NAMES[p]} | " + " | ".join(avg) + " |")
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    import sys
    sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
