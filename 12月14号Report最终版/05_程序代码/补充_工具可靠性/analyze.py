"""Summarize kitchen runs into ../runs/结果汇总.md.

    python -B analyze.py --runs ../runs
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

import kitchen as K

RULE_NAMES = {"never": "从不推理", "always": "每步都推理", "tool_always": "用工具就推理",
              "cue": "外观阈值规则", "bayes": "贝叶斯规则（知道模型参数）",
              "clairvoyant": "先知规则（知道工具好坏，作弊）",
              "tool_always_unbudgeted": "用工具就推理（不限预算）"}
VARIANTS = {"full": "PPO 完整观测", "no_cue": "PPO 去掉外观线索", "no_history": "PPO 去掉历史",
            "prior_only": "PPO 两者都去掉（只知道工具种类）"}
TOOL_NAMES = {"knife": "刀", "toaster": "烤面包机", "stove": "灶台", "microwave": "微波炉",
              "coffee": "咖啡机", "sink": "水槽"}
BINS = (0, .1, .2, .4, .6, .8, 1.0001)


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    runs = sorted(p for p in args.runs.iterdir() if (p / "complete.json").exists() and "-s" in p.name)
    by_variant = defaultdict(list)
    for run in runs:
        by_variant[run.name.rsplit("-s", 1)[0]].append(run)
    base = by_variant["full"][0]
    metrics = {r["policy"]: r for r in read(base / "test_metrics.csv")}
    lines = ["# 菜谱实验结果（C3 第 0 步，抽象模拟器）", "",
             f"测试集 200 个场景 × 20 次回放；PPO 为 {len(by_variant['full'])} 个种子的均值 ± 标准差。"
             "所有策略面对同一批工具（好坏和外观分数相同）和同一批随机数。", "",
             "## 一、成功率与推理花费", "",
             "| 策略 | 成功率 | 回报 | 推理次数 | 推理花费 | 毁掉食材 | 工具损坏 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, label in RULE_NAMES.items():
        r = metrics[name]
        lines.append(f"| {label} | {pct(float(r['success']))} | {float(r['return']):+.3f} | "
                     f"{float(r['think_steps']):.2f} | {float(r['reasoning_units']):.1f} | "
                     f"{float(r['ruined']):.2f} | {float(r['broken']):.2f} |")
    for variant, label in VARIANTS.items():
        rows = [next(r for r in read(run / "test_metrics.csv") if r["policy"] == "ppo")
                for run in by_variant.get(variant, [])]
        if not rows:
            continue
        stat = lambda k: (np.mean([float(r[k]) for r in rows]), np.std([float(r[k]) for r in rows]))
        (s, ss), (ret, rs) = stat("success"), stat("return")
        lines.append(f"| **{label}** | **{pct(s)} ± {100 * ss:.1f}** | {ret:+.3f} ± {rs:.3f} | "
                     f"{stat('think_steps')[0]:.2f} | {stat('reasoning_units')[0]:.1f} | "
                     f"{stat('ruined')[0]:.2f} | {stat('broken')[0]:.2f} |")

    # Paired differences, PPO full vs rules, per seed.
    lines += ["", "## 二、配对比较（PPO 完整观测 − 规则，同一批场景与随机数）", "",
              "| 比较 | 成功率差（各种子均值 ± 标准差） | 回报差 |", "|---|---:|---:|"]
    rule_eps = {n: read(base / f"episodes_{n}.csv") for n in ("cue", "bayes", "tool_always", "clairvoyant")}
    for name, eps in rule_eps.items():
        ds, dr = [], []
        for run in by_variant["full"]:
            ppo = read(run / "episodes_ppo.csv")
            ds.append(np.mean([int(a["success"]) - int(b["success"]) for a, b in zip(ppo, eps)]))
            dr.append(np.mean([float(a["return"]) - float(b["return"]) for a, b in zip(ppo, eps)]))
        lines.append(f"| PPO − {RULE_NAMES[name]} | {100 * np.mean(ds):+.1f} ± {100 * np.std(ds):.1f} 个百分点 | "
                     f"{np.mean(dr):+.3f} |")

    # Use-step behaviour by posterior bin.
    uses = defaultdict(list)
    for u in read(base / "use_steps.csv"):
        if u["policy"] in ("cue", "bayes", "clairvoyant"):
            uses[u["policy"]].append(u)
    for run in by_variant["full"]:
        uses["ppo"].extend(u for u in read(run / "use_steps.csv") if u["policy"] == "ppo")
    show = {"ppo": "PPO 完整观测", "bayes": RULE_NAMES["bayes"], "cue": RULE_NAMES["cue"]}
    lines += ["", "## 三、用工具时的推理强度，按“这件工具容易坏”的真实后验概率分组", "",
              "后验概率由先验、外观分数和这件工具之前的成败精确算出，PPO 看不到它。每格为平均档位（0–2）。", "",
              "| 后验概率 | " + " | ".join(show.values()) + " | 步数（PPO） |",
              "|---|" + "---:|" * (len(show) + 1)]
    for lo, hi in zip(BINS, BINS[1:]):
        cells = []
        for key in show:
            g = [int(u["level"]) for u in uses[key] if lo <= float(u["posterior"]) < hi]
            cells.append(f"{np.mean(g):.2f}" if g else "—")
        n = sum(lo <= float(u["posterior"]) < hi for u in uses["ppo"])
        lines.append(f"| {lo:.1f}–{min(hi, 1):.1f} | " + " | ".join(cells) + f" | {n} |")
    lines += ["", "按工具真实好坏分组（平均档位）：", "", "| 工具真实状态 | " + " | ".join(show.values()) + " |",
              "|---|" + "---:|" * len(show)]
    for fragile, label in (("0", "好"), ("1", "容易坏")):
        lines.append(f"| {label} | " + " | ".join(
            f"{np.mean([int(u['level']) for u in uses[k] if u['fragile'] == fragile]):.2f}" for k in show) + " |")

    lines += ["", "## 四、同一件工具失败过之后", "",
              "只看这件工具已经用过至少一次的步骤。每格为平均档位。", "",
              "| 之前 | " + " | ".join(show.values()) + " |", "|---|" + "---:|" * len(show)]
    for cond, label in ((lambda u: int(u["failures_before"]) == 0, "之前都成功"),
                        (lambda u: int(u["failures_before"]) > 0, "之前失败过")):
        lines.append(f"| {label} | " + " | ".join(
            f"{np.mean([int(u['level']) for u in uses[k] if int(u['uses_before']) > 0 and cond(u)]):.2f}"
            for k in show) + " |")

    curves = defaultdict(list)
    for run in by_variant["full"]:
        path = run / "cue_curve.csv"
        if path.exists():
            for r in read(path):
                curves[(r["tool"], float(r["cue"]))].append(float(r["p_level2"]))
    if curves:
        grid = sorted({c for _, c in curves})
        lines += ["", "## 五、外观响应曲线（PPO 完整观测）", "",
                  "每件工具第一次使用时，只把观测里的外观分数改成表头的值，其余不变。每格为选档位 2 的平均概率。"
                  "好工具外观分数均值 0.35，容易坏的均值 0.65。", "",
                  "| 工具（先验） | " + " | ".join(f"{c:.1f}" for c in grid) + " |",
                  "|---|" + "---:|" * len(grid)]
        for tool in sorted(K.TOOLS, key=lambda t: K.TOOL_RISK[t][0]):
            if (tool, grid[0]) in curves:
                lines.append(f"| {TOOL_NAMES[tool]}（{K.TOOL_RISK[tool][0]:.0%}） | " + " | ".join(
                    f"{np.mean(curves[(tool, c)]):.2f}" for c in grid) + " |")
    text = "\n".join(lines) + "\n"
    (args.runs / "结果汇总.md").write_text(text, encoding="utf-8")
    sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
