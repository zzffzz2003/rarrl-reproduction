"""How well does the aligned simulator predict the 3D results? Same tasks, same policies.

For every task run in 3D (step 4), rebuild the scenario in breakfast3d with the hazards that were
actually placed in 3D, simulate each policy 200 times, and compare with the 3D outcome.

    set SCHED_SIM=breakfast3d&& set SCHED_HAZARD=medium&& python -B sim_vs_3d.py ../align3d/eval_0.jsonl ... --out ../仿真与3D差距.md
"""

import argparse
import collections
import json
import math
import os
from pathlib import Path

os.environ.setdefault("SCHED_SIM", "breakfast3d")
import numpy as np  # noqa: E402

import breakfast3d as B  # noqa: E402
import run as R  # noqa: E402
from ppo import ActorCritic  # noqa: E402

ORDER = ("never", "always", "always_unbudgeted", "heuristic", "step_type", "feature", "ppo")
NAMES = {"never": "从不推理", "always": "每段都推理（有预算）", "always_unbudgeted": "每段都推理（不限预算）",
         "heuristic": "简单启发式", "step_type": "按步骤类型", "feature": "按危险特征组合", "ppo": "PPO"}


def heuristic(env, obs, draw):
    f = R.features(env)
    risky = (f["content"] or f["on"] or f["closed"] or f["dirty"] or f["candidates"] > 1 or f["crowd"] >= .5)
    return B.fallback(2 if risky else 0, env.remaining_resource)


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--tasks", default="runs3d/tasks_medium.json")
    ap.add_argument("--run", default="runs3d/medium-s100")
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--out", default="../仿真与3D差距.md")
    a = ap.parse_args()
    spec = {t["seed"]: t for t in json.load(open(a.tasks))["tasks"]}
    real = [json.loads(line) for p in a.inputs for line in open(p, encoding="utf-8")]
    real = [r for r in real if "decisions" in r]
    settings = json.load(open(Path(a.run) / "baseline_settings.json"))
    settings = {k: tuple(v) if isinstance(v, list) else v for k, v in settings.items()}
    model = ActorCritic.load(Path(a.run) / "ppo_weights.npz")
    policies = {"never": (R.rule("never"), True), "always": (R.rule("always"), True),
                "always_unbudgeted": (R.rule("always"), False), "heuristic": (heuristic, True),
                "step_type": (R.rule("step_type", settings["step_type"]), True),
                "feature": (R.rule("feature", settings["feature"]), True), "ppo": (R.learned_policy(model), True)}
    by_policy = collections.defaultdict(dict)
    for r in real:
        by_policy[r["policy"]][r["task"]] = r
    lines = ["# 仿真与 3D 的差距：同一批任务，抽象环境预测 vs 3D 实测", "",
             f"每个 3D 任务在对齐版抽象环境里重建（同样的厨房、菜、实际布置成功的隐患、预算和预算突降），每种策略模拟 {a.replays} 次，与 3D 的一次实测对比。"
             "PPO 和规则用的是第四步的同一个模型（medium-s100）和同一组调好的参数。", ""]
    summary = {}
    for subset, keep in (("去掉双蛋任务（36 个）", lambda t: not ("fried_egg" in t["dishes"] and "egg_to_bowl" in t["dishes"])),
                         ("双蛋任务（24 个，模拟器没有建模“只有一个鸡蛋”）", lambda t: "fried_egg" in t["dishes"] and "egg_to_bowl" in t["dishes"])):
        lines += [f"## {subset}", "",
                  "| 策略 | 任务 | 3D 成功 | 仿真预测成功 | 差（3D − 仿真） | 3D 致命 / 卡住 | 仿真致命 / 卡住 | 3D token | 仿真 token | 每个任务的预测误差（Brier） |",
                  "|---|---:|---:|---:|---:|---|---|---:|---:|---:|"]
        for pol in ORDER:
            tasks = [t for t in by_policy.get(pol, {}) if t in spec and keep(spec[t])]
            if not tasks:
                continue
            fn, budgeted = policies[pol]
            sc = []
            for t in tasks:
                s = spec[t]
                placed = tuple(sorted(h for h, ok in by_policy[pol][t]["placed_ok"].items() if ok))
                sc.append(B.Scenario(s["seed"], s["kitchen"], tuple(s["dishes"]), tuple(s["spares"]),
                                     s["initial_resource"], s["shock_step"], True, placed))
            rows, _ = R.evaluate(sc, fn, replays=a.replays, budgeted=budgeted)
            per = collections.defaultdict(list)
            for row in rows:
                per[row["scenario_seed"]].append(row)
            real_s = np.array([float(by_policy[pol][t]["success"]) for t in tasks])
            pred_s = np.array([np.mean([x["success"] for x in per[t]]) for t in tasks])
            real_f = np.mean([bool(by_policy[pol][t]["fatal"]) and not by_policy[pol][t]["stuck"] for t in tasks])
            real_k = np.mean([bool(by_policy[pol][t]["stuck"]) for t in tasks])
            pred_f = np.mean([np.mean([x["accident"] for x in per[t]]) for t in tasks])
            pred_k = np.mean([np.mean([x["stuck"] for x in per[t]]) for t in tasks])
            real_tok = np.mean([by_policy[pol][t]["tokens"]["input"] + by_policy[pol][t]["tokens"]["output"] for t in tasks])
            pred_tok = np.mean([np.mean([x["reasoning_units"] for x in per[t]]) for t in tasks]) * B.CAL.get("tokens_per_unit", 100)
            brier = float(np.mean((pred_s - real_s) ** 2))
            summary.setdefault(subset, {})[pol] = {"real": real_s.mean(), "pred": pred_s.mean(), "brier": brier,
                                                    "real_tok": real_tok, "pred_tok": pred_tok}
            lines.append(f"| {NAMES[pol]} | {len(tasks)} | {100 * real_s.mean():.0f}% | {100 * pred_s.mean():.0f}% | "
                         f"{100 * (real_s.mean() - pred_s.mean()):+.0f} | {100 * real_f:.0f}% / {100 * real_k:.0f}% | "
                         f"{100 * pred_f:.0f}% / {100 * pred_k:.0f}% | {real_tok:,.0f} | {pred_tok:,.0f} | {brier:.3f} |")
        lines.append("")
    main_set = summary.get("去掉双蛋任务（36 个）", {})
    if main_set:
        pols = [p for p in ORDER if p in main_set]
        real_rank = sorted(pols, key=lambda p: -main_set[p]["real"])
        pred_rank = sorted(pols, key=lambda p: -main_set[p]["pred"])
        xs = np.array([main_set[p]["pred"] for p in pols])
        ys = np.array([main_set[p]["real"] for p in pols])
        corr = float(np.corrcoef(xs, ys)[0, 1]) if len(pols) > 2 else math.nan
        lines += ["## 策略排序", "",
                  f"- 3D 实测从高到低：{' > '.join(NAMES[p] for p in real_rank)}",
                  f"- 仿真预测从高到低：{' > '.join(NAMES[p] for p in pred_rank)}",
                  f"- 7 种策略的成功率，仿真预测与 3D 实测的相关系数：{corr:.2f}", ""]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(summary, open(Path(a.out).with_suffix(".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
