"""Experiment entry points. Run from the project directory."""

import os

# Set before importing NumPy so independent runs can share the CPU.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import time
import tomllib

import numpy as np

from . import benchmark, four_stage as a, learning, sequence as b
from .io import create_run, provenance, write_csv, write_json

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "a.toml"


def oracle(config, output):
    scores, ranks, audit = [], [], []
    for condition in a.CONDITIONS:
        rules, tuning = a.rules(condition, config["validation_samples"])
        ranks.extend(tuning)
        full, full_policy, _ = a.solve(condition)
        hidden, hidden_policy, _ = a.solve(condition, hidden=True)
        np.testing.assert_allclose(full[[0, 4]], [.7**4, .7375**3 * .775], atol=1e-12)
        np.testing.assert_allclose(full, sorted(full), atol=1e-12)
        if np.any(hidden > full + 1e-12):
            raise AssertionError("Hidden policy exceeds the full-information upper bound")
        if condition == "risk":
            np.testing.assert_allclose(hidden, full, atol=1e-12)
        for label, policy in {"oracle": full_policy, "oracle_hidden": hidden_policy, **rules}.items():
            rows, _ = a.evaluate(condition, policy)
            for row in rows:
                scores.append({**row, "condition": condition, "policy": label,
                               "gap_full_pp": 100 * (full[row["budget"]] - row["success"])})
            if label in ("oracle", "never", "always"):
                samples = config["oracle_samples"]
                for row, sampled in zip(rows, a.monte_carlo(condition, policy, samples)):
                    exact = row["success"]
                    limit = 4 * np.sqrt(exact * (1 - exact) / samples) + 1 / samples
                    audit.append({"condition": condition, "policy": label,
                                  "budget": row["budget"], "exact": exact,
                                  "sampled": sampled, "limit": limit,
                                  "passed": abs(exact - sampled) <= limit})
            np.save(output / f"{condition}-{label}.npy", policy)
    write_csv(output / "baselines.csv", scores)
    write_csv(output / "threshold_validation.csv", ranks)
    write_csv(output / "simulation_audit.csv", audit)
    if not all(row["passed"] for row in audit):
        raise AssertionError(f"Monte Carlo check outside tolerance: {output / 'simulation_audit.csv'}")


def train_one(config, job, root):
    condition, variant, algorithm, seed, setting = job
    label = f"{condition}-{variant}-{algorithm}-{seed}-{setting}"
    folder = create_run(root / label)
    clock = time.perf_counter()
    is_a = config["stage"] == "a"
    hp = dict(config["ppo"] if algorithm == "ppo" else config["q"])
    if setting != "selected":
        hp["lr" if algorithm == "ppo" else "q_k"] = setting
    if config.get("selected") and setting == "selected":
        hp["lr" if algorithm == "ppo" else "q_k"] = config["selected"][algorithm]
    meta = {"condition": condition, "variant": variant, "algorithm": algorithm, "seed": seed,
            "setting": setting, "stage": config["stage"]}
    effective = {**config, **meta, "hyperparameters": hp}
    write_json(folder / "run.json", {**effective, **provenance(effective)})
    steps = config["steps"]
    points = set(config["checkpoints"]) | {steps}
    rows, diagnostics = [], []
    if is_a:
        hidden = variant == "hidden"
        envs = [a.FourStage(condition, hidden, seed, lane) for lane in range(config["lanes"])]
        full, _, advantage = a.solve(condition)
        own = a.solve(condition, hidden=hidden)[0]
    else:
        templates = b.scenarios("train")
        envs = [b.Sequence(templates, seed, lane, variant) for lane in range(config["lanes"])]

    def checkpoint(step, model, diag):
        diagnostics.append({"step": step, "seconds": time.perf_counter() - clock, **diag})
        if algorithm == "ppo":
            model.save(folder / f"policy-{step}.npz")
        if is_a:
            if algorithm == "ppo":
                table = learning.greedy_table(model, hidden)
            else:
                table, values = model
                np.save(folder / f"q-values-{step}.npy", values)
            np.save(folder / f"actions-{step}.npy", table)
            summary, occupancy = a.evaluate(condition, table)
            for row in summary:
                index = row["budget"]
                row["gap_full_pp"] = 100 * (full[index] - row["success"])
                row["gap_own_pp"] = 100 * (own[index] - row["success"])
            if step == steps:
                regret = np.where(table == 0, np.maximum(advantage, 0),
                                  np.maximum(-advantage, 0))
                weighted = occupancy * regret
                np.testing.assert_allclose(weighted.sum(axis=(1, 2, 3, 4)),
                                           full - [r["success"] for r in summary], atol=1e-12)
                write_csv(folder / "decisions.csv", [
                    {"stage": a.STAGES[i], "risk": a.RISKS[risk], "cue": cue, "remaining": budget,
                     "action": int(table[i, risk, cue, budget]),
                     "reach": float(occupancy[1:4, i, risk, cue, budget].mean()),
                     "loss_pp": 100 * float(weighted[1:4, i, risk, cue, budget].mean())}
                    for i, risk, cue, budget in a.STATES
                ])
        else:
            policy = lambda env, obs, mask: model.choose(obs, mask)
            eval_split = "test" if config["mode"] == "train-grid" else "validation"
            paired = benchmark.run_sequence(policy, eval_split, config.get("eval_count"),
                                            variant=variant)
            summary = [{**row, "shock": False} for row in benchmark.summarize_sequence(paired)]
            if step == steps:
                shocked = benchmark.run_sequence(policy, eval_split, config.get("eval_count"),
                                                  shock=True, variant=variant)
                summary += [{**row, "shock": True}
                            for row in benchmark.summarize_sequence(shocked)]
                write_csv(folder / "episodes.csv", paired + shocked)
        rows.extend({**meta, **row, "step": step} for row in summary)
        write_csv(folder / "metrics.csv", rows)
        write_csv(folder / "diagnostics.csv", diagnostics)

    trainer = learning.ppo if algorithm == "ppo" else learning.q_learning
    trainer(envs, seed, steps, points, hp, checkpoint)
    write_json(folder / "complete.json", {"steps": steps, "seconds": time.perf_counter() - clock})
    return label, rows


def run_grid(args, config, output):
    mode = args.command
    config["mode"] = mode
    stage = config["stage"]
    if mode == "smoke":
        config.update(steps=4096, checkpoints=[0, 4096], eval_count=9)
    if mode == "pilot":
        config.update(steps=32768, checkpoints=[16384, 32768])
    if args.steps:
        config["steps"] = args.steps
        config["checkpoints"] = [p for p in config["checkpoints"] if p <= args.steps]
    if args.eval_count:
        config["eval_count"] = args.eval_count
    if args.selection:
        if mode != "train-grid" or stage != "a":
            raise ValueError("Use --selection with a stage A train-grid")
        config["selected"] = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    seeds = args.seed or ([800] if mode == "smoke" else [900, 901] if mode == "pilot"
                          else config["seeds"])
    if stage == "a":
        variants = [args.variant] if args.variant else (
            ["full"] if mode == "pilot" else ["full", "hidden"]
        )
        jobs = [(c, v, algo, seed, setting)
                for c, v, algo, seed in product([args.condition] if args.condition else a.CONDITIONS,
                                                variants,
                                                [args.algorithm] if args.algorithm else ["ppo", "q"],
                                                seeds)
                for setting in ((.0003, .001) if algo == "ppo" else (10, 50))
                ] if mode == "pilot" else [
            (*job, "selected") for job in product(
                [args.condition] if args.condition else a.CONDITIONS, variants,
                [args.algorithm] if args.algorithm else ["ppo", "q"], seeds
            )
        ]
        if set(variants) - {"full", "hidden"}:
            raise ValueError("Stage A variants are full and hidden")
    elif stage == "b":
        variants = [args.variant] if args.variant else ["full", "no_history", "low"]
        if args.condition:
            raise ValueError("The risk and cue gain conditions apply to stage A")
        if set(variants) - {"full", "no_history", "low", "transfer"} or args.algorithm == "q":
            raise ValueError("Stage B uses PPO with full, no_history, low or transfer")
        if mode == "pilot" and not args.seed:
            seeds = [900]
        jobs = [("sequence", variant, "ppo", seed, "selected")
                for variant, seed in product(variants, seeds)]
        b.write_scenarios(output / "manifests")
    else:
        raise ValueError("Training requires a stage A or stage B config")
    if len(set(jobs)) != len(jobs):
        raise ValueError("Duplicate runs in grid")
    write_json(output / "grid.json", {"config": config, "jobs": jobs})
    print(f"{mode}: {len(jobs)} runs, {config['steps']:,} transitions/run", flush=True)
    results = []
    if args.workers == 1:
        for job in jobs:
            label, rows = train_one(config, job, output)
            print(f"  completed {label}", flush=True)
            results.extend(rows)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for label, rows in pool.map(train_one, [config] * len(jobs), jobs, [output] * len(jobs)):
                print(f"  completed {label}", flush=True)
                results.extend(rows)
    write_csv(output / "metrics.csv", results)
    if mode == "pilot" and stage == "a":
        choices = {}
        for algo in {r["algorithm"] for r in results}:
            candidate = {}
            for row in results:
                if row["algorithm"] == algo and row["step"] > 0 and row["budget"] in (1, 2, 3):
                    candidate.setdefault(row["setting"], []).append(row["gap_own_pp"])
            choices[algo] = min(candidate, key=lambda k: (np.mean(candidate[k]), k))
        write_json(output / "selection.json", choices)


def sequence_baselines(output, count, split):
    policies, ranking = benchmark.select_rules(count)
    write_csv(output / "threshold_validation.csv", ranking)
    summary, episodes = [], []
    for name, policy in policies.items():
        for shock in (False, True):
            rows = benchmark.run_sequence(policy, split, count, shock=shock)
            episodes.extend({**row, "policy": name, "split": split} for row in rows)
            summary.extend({**row, "policy": name, "shock": shock, "split": split}
                           for row in benchmark.summarize_sequence(rows))
    write_csv(output / "baselines.csv", summary)
    write_csv(output / "episodes.csv", episodes)
    b.write_scenarios(output / "manifests")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("oracle", "baselines", "smoke", "pilot", "train-grid", "report", "prepare-thor",
                 "eval-thor"):
        p = commands.add_parser(name)
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--output", type=Path, required=True)
        if name in ("smoke", "pilot", "train-grid"):
            p.add_argument("--steps", type=int)
            p.add_argument("--seed", type=int, action="append")
            p.add_argument("--variant")
            p.add_argument("--condition", choices=a.CONDITIONS)
            p.add_argument("--algorithm", choices=("ppo", "q"))
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--selection", type=Path)
        if name in ("baselines", "smoke", "pilot", "train-grid"):
            p.add_argument("--eval-count", type=int)
        if name == "baselines":
            p.add_argument("--split", choices=("validation", "test"), default="test")
        if name == "report":
            p.add_argument("--runs", type=Path, required=True)
            p.add_argument("--baselines", type=Path)
        if name == "eval-thor":
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--weights", type=Path)
            p.add_argument("--backend", choices=("mock", "api"), default="mock")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--split", choices=("calibration", "test"), default="test")
        if name == "prepare-thor":
            p.add_argument("--dataset", type=Path, required=True)
            p.add_argument("--split-file", type=Path, required=True)
            p.add_argument("--calibration-count", type=int, default=5)
            p.add_argument("--test-count", type=int, default=20)
            p.add_argument("--manifest-seed", type=int, default=5100)
    args = parser.parse_args(argv)
    if any(getattr(args, key, None) is not None and getattr(args, key) < 1
           for key in ("steps", "workers", "eval_count")):
        parser.error("steps, workers and eval-count must be positive")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    output = create_run(args.output)
    if args.command == "oracle":
        oracle(config, output)
    elif args.command == "baselines":
        sequence_baselines(output, args.eval_count, args.split)
    elif args.command == "report":
        from .report import report
        report(args.runs, output, args.baselines)
    elif args.command == "prepare-thor":
        from .thor import prepare_alfred
        if min(args.calibration_count, args.test_count) <= 0:
            parser.error("Calibration and test counts must be positive")
        prepare_alfred(args.dataset, args.split_file, output, args.calibration_count,
                       args.test_count, args.manifest_seed)
    elif args.command == "eval-thor":
        from .thor import evaluate_thor
        evaluate_thor(config, args, output)
    else:
        run_grid(args, config, output)
    print(f"Outputs: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
