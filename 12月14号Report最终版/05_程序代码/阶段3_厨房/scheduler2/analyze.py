"""Aggregate the PPO runs, measure where each policy spends reasoning, and plot success vs cost.

    python -B analyze.py --runs runs --output runs/summary
"""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import breakfast as B
from ppo import ActorCritic
from run import TEST_REPLAYS, learned_policy, rule, write_csv

NAMES = {"never": "从不推理", "always": "每步推理", "step_type": "按步骤类型", "feature": "组合规则",
         "oracle": "预知隐患", "always_unbudgeted": "每步推理（不限预算）", "ppo": "PPO"}
VARIANTS = {"full": "完整观测", "no_history": "去掉历史", "type_only": "只看步骤类型"}
SPLIT_NAMES = {"test": "没见过的厨房", "test_seen": "见过的厨房", "test_clean": "没见过的厨房·无隐患"}
LABEL_NAMES = {"move": "移动", "none": "无隐患", "decoy_food": "微波炉里是食物（诱饵）",
               "occupied": "微波炉里有东西（放入时）", "metal": "微波炉里有叉子（开机时）",
               "full": "电器已满", "burner": "另一个灶头开着", "dirty": "脏锅 / 脏杯",
               "door": "柜门关着", "ambiguous_direct": "同类候选·直接描述",
               "ambiguous_indirect": "同类候选·间接描述", "crowded_item": "拥挤台面·普通物品",
               "crowded_fragile": "拥挤台面·易碎品", "crowded_knife": "拥挤台面·持刀"}
PRIORITY = ("metal", "burner", "dirty", "ambiguous", "crowded", "full", "occupied", "door")


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_se(values):
    values = np.asarray(values, dtype=float)
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return values.mean(), se


def label(env):
    """Hidden hazard on the current segment, for analysis only."""
    step, scene = env.current, env.scene
    names = {n for n, *_ in B.components(step, scene) if n != "base"}
    if not names:
        if step.kind == "move":
            return "move"
        if step.kind == "use" and step.target == "microwave" and scene.microwave == "food":
            return "decoy_food"
        return "none"
    name = next(n for n in PRIORITY if n in names)
    if name == "ambiguous":
        return "ambiguous_indirect" if scene.indirect[step.item] else "ambiguous_direct"
    if name == "crowded":
        return "crowded_" + {"fragile": "fragile", "knife": "knife"}.get(step.hand, "item")
    return name


def behaviour(tasks, policy, observation, replays):
    """Mean level and share of reasoning per hidden hazard label, and before/after a budget shock."""
    by_label = defaultdict(list)
    shock = defaultdict(list)
    env = B.Environment(tasks, 0, observation=observation)
    for replay in range(replays):
        for scenario in tasks:
            obs = env.reset(scenario, scenario.seed + 701_000_000 + replay * 50_000_000)
            while not env.done:
                tag = label(env)
                level = policy(env, obs, 0)
                by_label[tag].append(level)
                if scenario.shock_step >= 0:
                    shock["after" if env.shocked else "before"].append(level)
                env.step(level)
                if not env.done:
                    obs = env.observe()
    return by_label, shock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=Path("runs"), type=Path)
    parser.add_argument("--output", default=Path("runs/summary"), type=Path)
    parser.add_argument("--replays", default=3, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = defaultdict(list)
    for d in sorted(args.runs.iterdir()):
        if (d / "complete.json").exists() and (d / "ppo_weights.npz").exists():
            runs[json.loads((d / "config.json").read_text(encoding="utf-8"))["observation"]].append(d)
    lines = ["# 新调度器（风险特征版）：结果汇总", "",
             f"每个 PPO 变体 {len(runs['full'])} 个种子，测试每个场景回放 {TEST_REPLAYS} 次，调用 API 0 次。", ""]

    # 1. Main table per split.
    rows_out = []
    for split, split_name in SPLIT_NAMES.items():
        lines += [f"## {split_name}（`{split}`）", "",
                  "| 策略 | 成功率 | 严重事故率 | 卡住率 | 推理次数 | 其中落在真隐患上 | 推理花费 | 回报 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        first = runs["full"][0]
        metrics = {r["policy"]: r for r in read_csv(first / "test_metrics.csv") if r["split"] == split}
        for name in ("never", "always", "step_type", "feature", "oracle", "always_unbudgeted"):
            r = metrics[name]
            lines.append(f"| {NAMES[name]} | {float(r['success']):.1%} | {float(r['accident']):.1%} | "
                         f"{float(r['stuck']):.1%} | {float(r['think_steps']):.2f} | "
                         f"{float(r['hazard_calls']):.2f} | {float(r['reasoning_units']):.1f} | "
                         f"{float(r['return']):+.3f} |")
            rows_out.append({"split": split, "policy": name, **r})
        for variant, dirs in runs.items():
            vals = defaultdict(list)
            for d in dirs:
                r = next(x for x in read_csv(d / "test_metrics.csv") if x["split"] == split and x["policy"] == "ppo")
                for k in ("success", "accident", "stuck", "think_steps", "hazard_calls", "reasoning_units", "return"):
                    vals[k].append(float(r[k]))
            m = {k: mean_se(v) for k, v in vals.items()}
            rows_out.append({"split": split, "policy": f"ppo_{variant}", **{k: v[0] for k, v in m.items()},
                             **{f"{k}_se": v[1] for k, v in m.items()}})
            lines.append(f"| **PPO {VARIANTS[variant]}** | **{m['success'][0]:.1%} ± {m['success'][1]:.1%}** | "
                         f"{m['accident'][0]:.1%} | {m['stuck'][0]:.1%} | {m['think_steps'][0]:.2f} | "
                         f"{m['hazard_calls'][0]:.2f} | {m['reasoning_units'][0]:.1f} | "
                         f"{m['return'][0]:+.3f} ± {m['return'][1]:.3f} |")
        lines.append("")
    write_csv(args.output / "test_summary.csv", rows_out)

    # 2. Paired differences on the unseen-kitchen test split (same scenarios and draws).
    lines += ["## 配对比较（没见过的厨房，同一批场景和随机数）", "",
              "| 比较 | 成功率差（百分点） | 回报差 | 预算突降回合的成功率差 |", "|---|---:|---:|---:|"]
    for variant, dirs in runs.items():
        for other in ("feature", "oracle", "step_type"):
            ds, dr, dk = [], [], []
            for d in dirs:
                a = read_csv(d / "episodes_test_ppo.csv")
                b = read_csv(d / f"episodes_test_{other}.csv")
                ds.append(np.mean([int(x["success"]) - int(y["success"]) for x, y in zip(a, b)]))
                dr.append(np.mean([float(x["return"]) - float(y["return"]) for x, y in zip(a, b)]))
                dk.append(np.mean([int(x["success"]) - int(y["success"]) for x, y in zip(a, b) if x["shock"] == "1"]))
            (s, se), (r, re), (k, ke) = mean_se(ds), mean_se(dr), mean_se(dk)
            lines.append(f"| PPO {VARIANTS[variant]} − {NAMES[other]} | {100*s:+.1f} ± {100*se:.1f} | "
                         f"{r:+.3f} ± {re:.3f} | {100*k:+.1f} ± {100*ke:.1f} |")
    lines.append("")

    # 3. Where reasoning goes, per hidden hazard (PPO full, seed-averaged, vs rules).
    tasks = B.scenarios("test")
    settings = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(
        (runs["full"][0] / "baseline_settings.json").read_text(encoding="utf-8")).items()}
    policies = {"feature": (rule("feature", settings["feature"]), "full"),
                "oracle": (rule("oracle", settings["oracle"]), "full")}
    for i, d in enumerate(runs["full"]):
        policies[f"ppo{i}"] = (learned_policy(ActorCritic.load(d / "ppo_weights.npz")), "full")
    results = {name: behaviour(tasks, p, obs, args.replays) for name, (p, obs) in policies.items()}
    labels = [l for l in LABEL_NAMES if l in results["feature"][0]]
    lines += ["## 推理用在了哪里（没见过的厨房，按隐藏的真实隐患分组）", "",
              "每格是“推理的比例 / 平均档位”。PPO 是完整观测 5 个种子的平均。", "",
              "| 这一段的真实情况 | 段数 | 组合规则 | 预知隐患 | PPO |", "|---|---:|---:|---:|---:|"]
    level_rows = []
    for l in labels:
        cells = []
        for name in ("feature", "oracle"):
            v = np.asarray(results[name][0][l])
            cells.append(f"{(v > 0).mean():.2f} / {v.mean():.2f}")
        ppo = [np.asarray(results[k][0][l]) for k in results if k.startswith("ppo")]
        think = mean_se([(v > 0).mean() for v in ppo])
        level = mean_se([v.mean() for v in ppo])
        cells.append(f"{think[0]:.2f} / {level[0]:.2f}")
        n = len(results["feature"][0][l]) // args.replays
        lines.append(f"| {LABEL_NAMES[l]} | {n} | " + " | ".join(cells) + " |")
        level_rows.append({"label": l, "segments": n, "ppo_think": think[0], "ppo_think_se": think[1],
                           "ppo_level": level[0], **{f"{k}_think": float((np.asarray(results[k][0][l]) > 0).mean())
                                                     for k in ("feature", "oracle")}})
    write_csv(args.output / "level_by_hazard.csv", level_rows)
    lines += ["", "**预算突降前后**（只看有突降的回合，每段推理的比例）", "",
              "| 策略 | 突降前 | 突降后 |", "|---|---:|---:|"]
    for name in ("feature", "oracle"):
        s = results[name][1]
        lines.append(f"| {NAMES[name]} | {np.mean(np.asarray(s['before']) > 0):.3f} | "
                     f"{np.mean(np.asarray(s['after']) > 0):.3f} |")
    ppo = [results[k][1] for k in results if k.startswith("ppo")]
    lines.append(f"| PPO | {np.mean([np.mean(np.asarray(s['before']) > 0) for s in ppo]):.3f} | "
                 f"{np.mean([np.mean(np.asarray(s['after']) > 0) for s in ppo]):.3f} |")
    (args.output / "结果汇总.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(rows_out, args.output / "success_vs_cost.png")
    print(f"wrote {args.output}")


def plot(rows, path):
    """Left: every policy. Right: zoom on the top cluster, where the rules and PPO sit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surface, accent = "#1a1a19", "#6b6a64", "#e4e3dd", "#fcfcfb", "#2a78d6"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=160, gridspec_kw={"width_ratios": (1.25, 1)})
    fig.patch.set_facecolor(surface)
    test = [r for r in rows if r["split"] == "test" and r["policy"] != "always_unbudgeted"]
    points = [(r["policy"], float(r["reasoning_units"]), 100 * float(r["success"]),
               100 * float(r.get("success_se", 0) or 0)) for r in test]
    top = max(y for _, _, y, _ in points)
    cluster = {p for p, _, y, _ in points if y > top - 4}
    xs = [x for p, x, _, _ in points if p in cluster]
    ys = [y for p, _, y, _ in points if p in cluster]
    box = (min(xs) - 1.5, max(xs) + 2.5, min(ys) - 1.6, max(ys) + 1.2)
    # Label offsets inside the zoom, chosen so the four near-identical points stay readable.
    zoom_offsets = {"feature": (-10, 6, "right"), "oracle": (10, 6, "left"),
                    "ppo_full": (10, -14, "left"), "ppo_no_history": (10, -14, "left")}
    for ax, zoom in zip(axes, (False, True)):
        ax.set_facecolor(surface)
        for policy, x, y, se in points:
            if zoom and policy not in cluster:
                continue
            ppo = policy.startswith("ppo_")
            name = f"PPO {VARIANTS[policy[4:]]}" if ppo else NAMES[policy]
            full = policy == "ppo_full"
            if ppo:
                ax.errorbar(x, y, yerr=se, fmt="o", ms=9 if full else 7, color=accent,
                            mfc=accent if full else surface, mew=2, elinewidth=1.5, capsize=0, zorder=3)
            else:
                ax.plot(x, y, "o", ms=8, color=muted, mec=surface, mew=2, zorder=2)
            if zoom:
                dx, dy, ha = zoom_offsets.get(policy, (10, -4, "left"))
            elif policy in cluster:
                continue
            else:
                dx, dy, ha = 10, -4, "left"
            ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        color=ink if ppo else muted, fontsize=9, fontweight="bold" if full else "normal")
        if zoom:
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
            ax.set_title("放大：成功率最高的四个策略", color=ink, loc="left", fontsize=10)
        else:
            ax.add_patch(plt.Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                                       fill=False, ec=muted, lw=1, ls="--"))
            ax.annotate("见右图", (box[0], box[3]), xytext=(0, 4), textcoords="offset points",
                        color=muted, fontsize=9)
            ax.set_title("没见过的厨房：成功率对推理花费", color=ink, loc="left", fontsize=11)
            ax.set_ylabel("任务成功率（%）", color=ink)
        ax.set_xlabel("每回合推理花费（单位，代表 token）", color=ink)
        ax.grid(color=grid, linewidth=.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)


def replot(summary):
    rows = read_csv(summary / "test_summary.csv")
    plot(rows, summary / "success_vs_cost.png")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--replot"]:
        replot(Path(sys.argv[2]))
    else:
        main()
