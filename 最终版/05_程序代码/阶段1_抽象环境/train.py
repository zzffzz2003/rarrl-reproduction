"""Generate tasks, train PPO locally, and compare policies on paired scenarios."""

import argparse
import csv
import json
import os
from pathlib import Path
import time

# Configure BLAS before importing NumPy.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from ppo import sample, train_ppo
import simulator as sim
from simulator import (
    COST_SCALE, COST_WEIGHT, Environment, HORIZON, SPLITS, TASKS, fallback, scenarios,
)

PPO = {"width": 256, "horizon": 64, "lr": .0003, "gamma": .99, "gae": .95,
       "clip": .2, "epochs": 4, "minibatch": 128, "value_coef": .5, "entropy_coef": .01}
LANES = 8
CHECKPOINTS = 16
TEST_REPLAYS = 20
VALIDATION_REPLAYS = 3


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def rule_level(name, setting, step, uncertainty):
    if name == "never":
        return 0
    if name == "always":
        return 2
    if name == "fixed":
        return 2 * ((step + 1) % setting == 0)
    if name == "threshold":
        return 2 * (uncertainty >= setting)
    raise ValueError(name)


def rule(name, setting=None):
    """Rules request a level, then step down to the highest one the budget still covers."""
    def select(env, obs, u):
        level = int(rule_level(name, setting, env.steps, env.uncertainty))
        return fallback(level, env.remaining_resource, env.phase_name) if env.budgeted else level
    return select


def learned_policy(model, greedy=True):
    """Greedy picks the most probable level; otherwise sample from the stochastic policy.

    The paper does not say which it uses at evaluation; greedy is the main result here.
    """
    def select(env, obs, u):
        logp = model.policy(obs[None, :], env.mask[None, :])[0]
        return int(logp[0].argmax()) if greedy else int(sample(logp, np.asarray([u]))[0])
    return select


def evaluate(tasks, policy, cost_weight, gamma=PPO["gamma"], replays=1, budgeted=True,
             observation="full", levels=None, shock=None):
    """Replay every scenario `replays` times; replay r uses the same draws for every policy."""
    rows, first_episode = [], []
    env = Environment(tasks, 0, cost_weight=cost_weight, budgeted=budgeted, observation=observation,
                      levels=levels, shock=shock)
    for index, (replay, scenario) in enumerate(
            (r, s) for r in range(replays) for s in tasks):
        outcome_seed = scenario.seed + 701_000_000 + replay * 50_000_000
        policy_rng = np.random.default_rng(scenario.seed + 721_000_000 + replay * 50_000_000)
        draws = policy_rng.random(HORIZON)
        obs = env.reset(scenario, outcome_seed)
        episode_return = discounted_return = 0
        discount = 1.0
        while not env.done:
            level = policy(env, obs, draws[env.steps])
            reward, _ = env.step(level)
            episode_return += reward
            discounted_return += discount * reward
            discount *= gamma
            if index == 0:
                first_episode.append({"scenario_seed": scenario.seed, **env.last})
            if not env.done:
                obs = env.observe()
        rows.append({
            "scenario_seed": scenario.seed, "replay": replay, "outcome_seed": outcome_seed,
            "success": int(env.success),
            "steps": env.steps, "think_steps": env.calls, "symbolic_module_calls": env.module_calls,
            "reasoning_units": env.spent, "total_latency_units": env.execution_units,
            "execution_failures": env.failures, "fatal_failure": int(env.fatal),
            "initial_resource": scenario.initial_resource,
            "remaining_resource": env.remaining_resource, "budget_cut": env.cut,
            "return": episode_return,
            "discounted_return": discounted_return,
        })
    return rows, first_episode


def summarize(rows):
    metrics = {key: float(np.mean([row[key] for row in rows])) for key in (
        "success", "steps", "think_steps", "symbolic_module_calls", "reasoning_units",
        "total_latency_units", "execution_failures", "return", "discounted_return",
    )}
    return {"episodes": len(rows), **metrics,
            "successes_per_100_total_units": 100 * metrics["success"] / metrics["total_latency_units"]}


def tune(validation, weight):
    tuning = []
    options = {"fixed": (3, 5), "threshold": (.25, .40, .55, .70, .85)}
    selected = {}
    for name, values in options.items():
        family = []
        for value in values:
            scores = summarize(evaluate(validation, rule(name, value), weight)[0])
            family.append({"policy": name, "setting": value, **scores})
        best = max(family, key=lambda row: (row["return"], row["success"], -row["reasoning_units"]))
        selected[name] = best["setting"]
        tuning.extend({**row, "selected": row is best} for row in family)
    return selected, tuning


def run_task(task, args, output):
    start = time.perf_counter()
    config = {**PPO, "width": args.width, "entropy_coef": args.entropy_coef}
    folder = output / task
    folder.mkdir()
    datasets = {split: scenarios(task, split) for split in SPLITS}
    for split, templates in datasets.items():
        write_jsonl(folder / f"{split}_scenarios.jsonl", (s.record() for s in templates))
    validation = datasets["validation"]
    validation_rows = []
    tuning, tuned = tune(validation, args.cost_weight)
    write_csv(folder / "baseline_tuning.csv", tuned)
    write_json(folder / "baseline_settings.json", tuning)
    environments = [Environment(datasets["train"], args.seed, lane, args.cost_weight,
                                observation=args.observation, levels=args.levels)
                    for lane in range(LANES)]

    def checkpoint(step, model, training):
        rows, _ = evaluate(validation, learned_policy(model), args.cost_weight,
                           replays=VALIDATION_REPLAYS, observation=args.observation,
                           levels=args.levels)
        progress = {**training, "training_episodes": training["episodes"]}
        del progress["episodes"]
        validation_rows.append({"step": step, **progress, **summarize(rows)})
        write_csv(folder / "validation_curve.csv", validation_rows)
        if step == args.steps:
            model.save(folder / "ppo_weights.npz")

    batch_size = LANES * PPO["horizon"]
    checkpoints = {args.steps * i // CHECKPOINTS // batch_size * batch_size
                   for i in range(CHECKPOINTS)} | {args.steps}
    model = train_ppo(environments, args.seed, args.steps, checkpoints, config, checkpoint,
                      lambda rows: write_jsonl(folder / "training_episode_sample.jsonl", rows))
    test = datasets["test"]
    policies = {name: rule(name, tuning.get(name)) for name in ("never", "always", "fixed", "threshold")}
    policies["always_unbudgeted"] = rule("always")
    policies["ppo"] = learned_policy(model)
    policies["ppo_sampled"] = learned_policy(model, greedy=False)
    results, episode_rows, traces = [], [], []
    for name, policy in policies.items():
        episodes, trace = evaluate(test, policy, args.cost_weight, replays=args.replays,
                                   budgeted=name != "always_unbudgeted",
                                   observation=args.observation if name.startswith("ppo") else "full",
                                   levels=args.levels if name.startswith("ppo") else None)
        results.append({"task": task, "policy": name, **summarize(episodes)})
        episode_rows.extend({"policy": name, **r} for r in episodes)
        traces.extend({"policy": name, **r} for r in trace)
    write_csv(folder / "test_episodes.csv", episode_rows)
    write_csv(folder / "test_metrics.csv", results)
    write_jsonl(folder / "test_episode_examples.jsonl", traces)
    seconds = time.perf_counter() - start
    write_json(folder / "complete.json", {
        "task": task, "seed": args.seed, "training_steps": args.steps,
        "training_episodes_completed": validation_rows[-1]["training_episodes"],
        "seconds_including_generation_and_evaluation": seconds,
        "api_calls": 0,
    })
    print(f"{task}: {args.steps:,} CPU steps, {seconds:.1f}s including evaluation", flush=True)
    for row in results:
        print(f"  {row['policy']:10s} success {row['success']:.1%}; "
              f"THINK {row['think_steps']:.2f}; cost {row['reasoning_units']:.1f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=16384, type=int)
    parser.add_argument("--seed", default=100, type=int)
    parser.add_argument("--cost-weight", default=COST_WEIGHT, type=float)
    parser.add_argument("--task", choices=(*TASKS, "both"), default="both")
    parser.add_argument("--entropy-coef", default=PPO["entropy_coef"], type=float)
    parser.add_argument("--width", default=PPO["width"], type=int)
    parser.add_argument("--profile", type=Path, help="JSON calibration profile (see simulator.apply_profile)")
    parser.add_argument("--observation", choices=sim.OBSERVATIONS, default="full",
                        help="transfer: only features a 3D deployment can observe; "
                             "no_budget / no_history: ablations without that observation block")
    parser.add_argument("--levels", type=lambda t: tuple(int(x) for x in t.split(",")),
                        help="reasoning levels PPO may use, e.g. 0,1 (planner only) or 0,2 "
                             "(fixed depth); default all")
    parser.add_argument("--replays", default=TEST_REPLAYS, type=int,
                        help="test replays per scenario")
    args = parser.parse_args()
    batch_size = LANES * PPO["horizon"]
    if args.steps < batch_size or args.steps % batch_size:
        parser.error(f"--steps must be a positive multiple of {batch_size}")
    if args.seed < 0 or not np.isfinite(args.cost_weight) or args.cost_weight < 0:
        parser.error("--seed and --cost-weight must be nonnegative")
    profile = json.loads(args.profile.read_text(encoding="utf-8")) if args.profile else {}
    sim.apply_profile(profile)
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = TASKS if args.task == "both" else (args.task,)
    write_json(args.output / "config.json", {
        "tasks": tasks, "seed": args.seed, "steps_per_task": args.steps, "num_envs": LANES,
        "ppo": {**PPO, "width": args.width, "entropy_coef": args.entropy_coef},
        "cost_weight": args.cost_weight, "cost_scale": COST_SCALE, "horizon": HORIZON,
        "test_replays": args.replays, "observation": args.observation, "levels": args.levels,
        "profile": profile, "evaluation": "greedy (ppo) and sampled (ppo_sampled)",
        "scenario_counts": {split: size for split, (size, _) in SPLITS.items()},
        "device": "cpu", "reasoning": "symbolic", "api_calls": 0,
    })
    results = []
    for task in tasks:
        results.extend(run_task(task, args, args.output))
    write_csv(args.output / "test_metrics.csv", results)


if __name__ == "__main__":
    main()
