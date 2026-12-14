"""Compare saved PPO runs with the rule baselines and the exact hard-budget dynamic programme.

Rules and DP do not depend on the PPO seed, so several runs on the same test scenarios share one
exact computation, spread over worker processes.
"""

import argparse
import json
from multiprocessing import Pool
import os
from pathlib import Path
import time

# train sets BLAS thread counts before loading NumPy.
from train import evaluate, learned_policy, rule, summarize, write_csv, write_json

import numpy as np

from oracle import OPTIMA, RULES, oracle_policy, solve, solve_soft
from ppo import ActorCritic
import simulator
from simulator import COST_SCALE, HORIZON, TASKS, Scenario

NAMES = {
    "never": "从不推理", "always": "每步推理（受预算限制）",
    "always_unbudgeted": "每步推理（不限预算）", "fixed": "固定间隔", "threshold": "不确定性阈值",
    "ppo": "PPO（贪心）", "ppo_sampled": "PPO（抽样）", "dp_return": "动态规划·最优回报", "dp_success": "动态规划·最高成功率",
}
TASK_NAMES = {"task_decomposition": "任务分解", "structured_navigation": "结构化导航"}


def load_test_scenarios(path, task):
    tasks = [Scenario.from_record(json.loads(line))
             for line in path.read_text(encoding="utf-8").splitlines()]
    if any(s.task != task for s in tasks):
        raise ValueError(f"Wrong task in {path}")
    if not tasks or len({s.seed for s in tasks}) != len(tasks):
        raise ValueError(f"Expected distinct test scenarios in {path}")
    return tasks


def _oracle_worker(job):
    """Exact metrics for one scenario, plus paired replays of the two DP policies."""
    scenario, settings, weight, gamma, replays, profile = job
    simulator.apply_profile(profile)  # worker processes start from the module defaults
    values, tables = solve(scenario, settings, weight, gamma)
    if values["dp_return"]["discounted_return"] + 1e-12 < max(
        x["discounted_return"] for x in values.values()
    ) or values["dp_success"]["success"] + 1e-12 < max(x["success"] for x in values.values()):
        raise AssertionError(f"Oracle fails to bound baseline on scenario {scenario.seed}")
    values["always_unbudgeted"] = solve_soft(scenario, settings, weight, gamma)[0]["always"]
    replayed = {name: evaluate([scenario], oracle_policy({scenario.seed: tables[name]}), weight,
                               gamma, replays)[0] for name in OPTIMA}
    return values, replayed


def oracle_task(tasks, settings, weight, gamma, replays, workers, profile):
    jobs = [(scenario, settings, weight, gamma, replays, profile) for scenario in tasks]
    with Pool(workers) as pool:
        results = pool.map(_oracle_worker, jobs)
    expected, replayed = {}, {name: [] for name in OPTIMA}
    for scenario, (values, rows) in zip(tasks, results):
        for name, stats in values.items():
            expected.setdefault(name, []).append({
                "policy": name, "scenario_seed": scenario.seed, **stats,
                "total_latency_units": stats["steps"] + stats["reasoning_units"]})
        for name in OPTIMA:
            replayed[name].extend(rows[name])
    # evaluate() orders rows by replay, then scenario; restore that order for the DP replays.
    for name in OPTIMA:
        replayed[name].sort(key=lambda r: (r["replay"], [s.seed for s in tasks].index(r["scenario_seed"])))
    return expected, replayed


def compare_task(run, task, tasks, settings, oracle, gamma, weight, replays, observation,
                 levels=None):
    expected, dp_replays = oracle
    ppo = ActorCritic.load(run / task / "ppo_weights.npz")
    policies = {name: (rule(name, settings.get(name)), True) for name in RULES}
    policies["always_unbudgeted"] = (rule("always"), False)
    policies["ppo"] = (learned_policy(ppo), True)
    policies["ppo_sampled"] = (learned_policy(ppo, greedy=False), True)
    summary, episodes = [], []
    for name in (*policies, *OPTIMA):
        if name in policies:
            policy, budgeted = policies[name]
            replay, _ = evaluate(tasks, policy, weight, gamma, replays, budgeted=budgeted,
                                 observation=observation if name.startswith("ppo") else "full",
                                 levels=levels if name.startswith("ppo") else None)
        else:
            replay = dp_replays[name]
        episodes.extend({"task": task, "policy": name, **row} for row in replay)
        sampled = summarize(replay)
        analytic = summarize(expected[name]) if name in expected else {}
        summary.append({"task": task, "policy": name, "scenarios": len(tasks),
                        **{f"paired_{k}": v for k, v in sampled.items() if k != "episodes"},
                        **{f"exact_{k}": v for k, v in analytic.items() if k != "episodes"}})
    exact = [{"task": task, **row} for rows in expected.values() for row in rows]
    return summary, episodes, exact


def markdown(rows, gamma, weight):
    lines = [
        "# 抽象实验的基线与理论最优值", "",
        f"复用 PPO 权重和原测试场景。折扣因子为 {gamma:g}，推理成本权重 λ 为 {weight:g}，"
        f"每 {COST_SCALE} 个延迟单位折合 1 个奖励单位。"
        "配对回放让所有策略在同一场景、同一回放序号下使用相同的逐步环境抽签。"
        "精确期望对所有可能的执行成败和成本取期望。"
        "PPO（贪心）每步取概率最大的档位，PPO（抽样）按策略分布抽样；论文未说明评估时采用哪一种。"
        "除「每步推理（不限预算）」外，所有策略都受硬预算约束：余额不足以支付某档最高成本时该档不可用，"
        "规则降到可负担的最高档。", "",
    ]
    for task in dict.fromkeys(r["task"] for r in rows):
        group = [r for r in rows if r["task"] == task]
        lines += [
            f"## {TASK_NAMES[task]}", "",
            f"每种策略使用同一批 {group[0]['scenarios']} 个测试场景。成本单位为模拟资源单位。", "",
            "| 策略 | 回放成功率 | 回放平均推理成本 | 回放折扣回报 | 精确成功率 | 精确平均推理成本 | 精确折扣回报 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in group:
            fields = [NAMES[row["policy"]]]
            for mode in ("paired", "exact"):
                fields.extend(format(row[f"{mode}_{key}"], fmt) if f"{mode}_{key}" in row else "—"
                              for key, fmt in (("success", ".2%"), ("reasoning_units", ".2f"),
                                               ("discounted_return", ".3f")))
            lines.append("| " + " | ".join(fields) + " |")
        lines.append("")
    lines += [
        "动态规划用步数、执行进度、最近四步成败和剩余预算做状态。固定执行器每成功一步推进。"
        "失败时按该决策点的致命概率结束回合，否则停在原处重试。", "",
        "最优回报同时权衡任务成功、失败和耗时成本。最高成功率优先完成任务，在成功率相同的动作中选择预期推理成本较低的方案。"
        "两种动态规划都知道当前场景的转移规则，并对未来随机性取期望。PPO 成绩来自配对回放，仍有抽样波动。", "",
        "单种子结果用于核对实验行为。折扣回报和成功率衡量两个不同目标，报告保留两列供比较。",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, help="output folder; only with a single run "
                        "(default: <run>-comparison next to each run)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    if args.output and len(args.run) > 1:
        parser.error("--output works with a single --run")
    outputs = [args.output] if args.output else [r.with_name(r.name + "-comparison") for r in args.run]
    configs = [json.loads((r / "config.json").read_text(encoding="utf-8")) for r in args.run]
    for config in configs:
        if (config["horizon"] != HORIZON or set(config["tasks"]) - set(TASKS)
                or config.get("cost_scale") != COST_SCALE):
            raise ValueError("Saved run does not match the current simulator")
    keys = {(tuple(c["tasks"]), c["ppo"]["gamma"], c["cost_weight"], c.get("test_replays", 1),
             json.dumps(c.get("profile", {}), sort_keys=True)) for c in configs}
    if len(keys) != 1:
        raise ValueError("Runs compared together must share tasks, gamma, cost weight, replays and profile")
    tasks_names, gamma, weight, replays, profile_text = keys.pop()
    profile = json.loads(profile_text)
    simulator.apply_profile(profile)
    for out in outputs:
        out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    results = {out: ([], [], []) for out in outputs}
    for task in tasks_names:
        groups = {}
        for run, out in zip(args.run, outputs):
            tasks = load_test_scenarios(run / task / "test_scenarios.jsonl", task)
            settings = json.loads((run / task / "baseline_settings.json").read_text(encoding="utf-8"))
            key = (tuple(s.seed for s in tasks), json.dumps(settings, sort_keys=True))
            groups.setdefault(key, (tasks, settings, []))[2].append((run, out))
        for tasks, settings, members in groups.values():
            oracle = oracle_task(tasks, settings, weight, gamma, replays, args.workers, profile)
            for run, out in members:
                config = json.loads((run / "config.json").read_text(encoding="utf-8"))
                summary, episodes, exact = compare_task(run, task, tasks, settings, oracle,
                                                        gamma, weight, replays,
                                                        config.get("observation", "full"),
                                                        config.get("levels"))
                for target, rows in zip(results[out], (summary, episodes, exact)):
                    target.extend(rows)
        print(f"{task}: {len(args.run)} runs compared, {len(groups)} exact computation(s)", flush=True)
    for run, out in zip(args.run, outputs):
        summary, episodes, exact = results[out]
        write_csv(out / "comparison.csv", summary)
        write_csv(out / "paired_episodes.csv", episodes)
        write_csv(out / "exact_by_scenario.csv", exact)
        (out / "比较结果.md").write_text(markdown(summary, gamma, weight), encoding="utf-8")
        write_json(out / "complete.json", {"source_run": str(run), "gamma": gamma,
                                          "cost_weight": weight, "replays": replays,
                                          "seconds": time.perf_counter() - start, "api_calls": 0})


if __name__ == "__main__":
    main()
