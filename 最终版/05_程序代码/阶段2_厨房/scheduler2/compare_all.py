"""Full comparison on one split: success, accidents and reasoning cost (units and tokens) for

    reason at every step (no budget), never reason, reason at every step (budgeted),
    threshold on recent failures, naive heuristic, step-type rule, tuned feature rule,
    PPO (full / no history, 5 seeds each), DP with PPO's information, DP that knows everything.

    python -B compare_all.py --runs runs --split test --output runs/compare
    python -B compare_all.py --runs runs --split test --output runs/compare --scenarios 10 --replays 2
    python -B compare_all.py --runs runs runs2 --split test --output runs2/compare

Every policy faces the same scenarios and random draws. 1 unit is about 52 tokens (C1 measurement).
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import time

import numpy as np

import breakfast as B
from dp import Planner, dp_policy
from dp_belief import BeliefPlanner, belief_policy
from ppo import ActorCritic
from run import (TEST_REPLAYS, VALIDATION_REPLAYS, evaluate, features, learned_policy, rule,
                 summarize, write_csv)

TOKENS_PER_UNIT = 52
THRESHOLDS = (.01, .25, .5, .75, 1.0)
NAMES = {
    "always_unbudgeted": "全部推理（不限预算）", "never": "从不推理", "always": "每步推理（有预算）",
    "threshold": "阈值规则（看最近失败）", "heuristic": "简单启发式（见特征就推理）",
    "step_type": "按步骤类型", "feature": "组合规则（调过参）", "ppo_full": "PPO 完整观测",
    "ppo_no_history": "PPO 去掉历史", "ppo_combo": "PPO 三选一 + 4M 步 + 熵 0.01", "ppo_long": "PPO 4M 步",
    "ppo_ent": "PPO 熵 0.01", "ppo_flat": "PPO 三选一", "dp_belief": "DP·同信息（走到才知道隐患，不知突降时间）",
    "dp_informed": "DP·预知后面的隐患和突降（不知叉子/食物）",
    "dp_clairvoyant": "DP·全知（知道一切）",
}


def threshold(setting):
    """Share of failures among the last 4 decisions >= setting -> level 2 (11-11 v6 rule)."""
    def select(env, obs, draw):
        recent = env.history[-B.HISTORY:]
        rate = sum(e != "ok" for e in recent) / len(recent) if recent else 0
        return B.fallback(2 if rate >= setting else 0, env.remaining_resource)
    return select


def heuristic(env, obs, draw):
    """Untuned: any visible risk feature -> level 2."""
    f = features(env)
    risky = (f["content"] or f["on"] or f["closed"] or f["dirty"] or f["candidates"] > 1
             or f["crowd"] >= .5)
    return B.fallback(2 if risky else 0, env.remaining_resource)


def _dp_rows(job):
    scenario, mode, replays = job
    if mode == "belief":
        policy = belief_policy(BeliefPlanner(scenario))
    else:
        policy = dp_policy(Planner(scenario, mode == "informed"))
    rows, _ = evaluate([scenario], policy, replays=replays)
    return rows


def run_dp(tasks, mode, replays, workers):
    with Pool(workers) as pool:
        parts = pool.map(_dp_rows, [(s, mode, replays) for s in tasks], chunksize=1)
    order = {s.seed: i for i, s in enumerate(tasks)}
    rows = [r for part in parts for r in part]
    return sorted(rows, key=lambda r: (r["replay"], order[r["scenario_seed"]]))


def describe(rows):
    s = summarize(rows)
    s["tokens"] = s["reasoning_units"] * TOKENS_PER_UNIT
    s["tokens_per_success"] = s["tokens"] / max(s["success"], 1e-9)
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=[Path("runs")], type=Path, nargs="+")
    parser.add_argument("--skip", default=["type_only"], nargs="*", help="PPO groups to leave out")
    parser.add_argument("--split", default="test", choices=tuple(B.SPLITS))
    parser.add_argument("--output", default=Path("runs/compare"), type=Path)
    parser.add_argument("--replays", default=TEST_REPLAYS, type=int)
    parser.add_argument("--scenarios", type=int)
    parser.add_argument("--workers", default=16, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    tasks = B.scenarios(args.split, args.scenarios)
    dirs = {}   # PPO group (run name without "-s<seed>") -> (observation, run dirs)
    for root in args.runs:
        for d in sorted(root.iterdir()):
            if (d / "ppo_weights.npz").exists():
                group = d.name.rsplit("-s", 1)[0]
                if group in args.skip:
                    continue
                obs = json.loads((d / "config.json").read_text(encoding="utf-8"))["observation"]
                dirs.setdefault(group, (obs, []))[1].append(d)
    first = next(iter(dirs.values()))[1][0]
    settings = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(
        (first / "baseline_settings.json").read_text(encoding="utf-8")).items()}
    validation = B.scenarios("validation")
    tuned = max(THRESHOLDS, key=lambda t: summarize(
        evaluate(validation, threshold(t), replays=VALIDATION_REPLAYS)[0])["return"])

    policies = {
        "always_unbudgeted": (rule("always"), False, "full"), "never": (rule("never"), True, "full"),
        "always": (rule("always"), True, "full"), "threshold": (threshold(tuned), True, "full"),
        "heuristic": (heuristic, True, "full"), "step_type": (rule("step_type", settings["step_type"]), True, "full"),
        "feature": (rule("feature", settings["feature"]), True, "full"),
    }
    results, episodes = [], {}
    for name, (policy, budgeted, obs) in policies.items():
        rows, _ = evaluate(tasks, policy, replays=args.replays, budgeted=budgeted, observation=obs)
        episodes[name] = rows
        results.append({"policy": name, "seeds": 1, **describe(rows)})
    for group, (observation, group_dirs) in dirs.items():
        per_seed = []
        for d in group_dirs:
            rows, _ = evaluate(tasks, learned_policy(ActorCritic.load(d / "ppo_weights.npz")),
                               replays=args.replays, observation=observation)
            per_seed.append(rows)
        name = f"ppo_{group}"
        episodes[name] = per_seed
        seed_stats = [describe(rows) for rows in per_seed]
        mean = {k: float(np.mean([s[k] for s in seed_stats])) for k in seed_stats[0]}
        mean["success_se"] = float(np.std([s["success"] for s in seed_stats], ddof=1) / np.sqrt(len(seed_stats)))
        results.append({"policy": name, "seeds": len(per_seed), **mean})
    for mode in ("belief", "informed", "clairvoyant"):
        name = f"dp_{mode}"
        t0 = time.perf_counter()
        rows = run_dp(tasks, mode, args.replays, args.workers)
        episodes[name] = rows
        results.append({"policy": name, "seeds": 1, **describe(rows), "seconds": time.perf_counter() - t0})
        write_csv(args.output / f"episodes_{args.split}_{name}.csv", rows)

    # Paired success difference against the belief DP (same information as PPO).
    reference = episodes["dp_belief"]
    for r in results:
        eps = episodes[r["policy"]]
        runs = eps if r["policy"].startswith("ppo_") else [eps]
        diffs = [np.mean([a["success"] - b["success"] for a, b in zip(rows, reference)]) for rows in runs]
        r["success_minus_dp_belief"] = float(np.mean(diffs))
        r["success_minus_dp_belief_se"] = (float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
                                           if len(diffs) > 1 else None)
    write_csv(args.output / f"compare_{args.split}.csv", results)
    lines = [f"# 全面对比（`{args.split}`，{len(tasks)} 个场景 × {args.replays} 次回放）", "",
             f"阈值规则在验证集上选的阈值：{tuned}。1 单位 ≈ {TOKENS_PER_UNIT} 个 token。", "",
             "| 策略 | 成功率 | 严重事故 | 推理次数 | 推理 token / 回合 | 每次成功的 token | 回报 | 比 DP·同信息（配对，百分点） |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        se = f" ± {r['success_se']:.1%}" if "success_se" in r else ""
        lines.append(f"| {NAMES.get(r['policy'], 'PPO ' + r['policy'][4:])} | {r['success']:.1%}{se} | {r['accident']:.1%} | "
                     f"{r['think_steps']:.2f} | {r['tokens']:,.0f} | {r['tokens_per_success']:,.0f} | "
                     f"{r['return']:+.3f} | {100 * r['success_minus_dp_belief']:+.1f}"
                     + (f" ± {100 * r['success_minus_dp_belief_se']:.1f}" if r["success_minus_dp_belief_se"] else "") + " |")
    lines.append(f"\n耗时 {time.perf_counter() - start:.0f} 秒。")
    (args.output / f"对比_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
