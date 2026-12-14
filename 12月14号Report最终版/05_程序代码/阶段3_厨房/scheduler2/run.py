"""Train the risk-feature PPO scheduler on the breakfast simulator and compare it with rules.

    python -B run.py --output runs/full-s100 --seed 100
    python -B run.py --output runs/rules --rules-only
    python -B run.py --output runs/type_only-s100 --seed 100 --observation type_only

Rules are tuned on the validation split (training kitchens). Every policy is then replayed on the
same scenarios and random draws in three test splits: seen kitchens, unseen kitchens, and unseen
kitchens with no hazards placed.
"""

import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import importlib

import numpy as np

# SCHED_SIM=breakfast3d selects the simulator aligned with the 3D segment version (default: breakfast).
B = importlib.import_module(os.environ.get("SCHED_SIM", "breakfast"))
from ppo import sample, train_ppo  # noqa: E402

PPO = {"width": 64, "horizon": 64, "lr": .0003, "gamma": .99, "gae": .95, "clip": .2,
       "epochs": 4, "minibatch": 128, "value_coef": .5, "entropy_coef": .003}
LANES = 8
CHECKPOINTS = 16
TEST_REPLAYS = 10
VALIDATION_REPLAYS = 3
TEST_SPLITS = ("test", "test_seen", "test_clean")
STEP_SUBSETS = [s for r in range(1, 6) for s in itertools.combinations(B.STEP_TYPES[1:], r)]
GRIDS = {
    "step_type": STEP_SUBSETS,
    # crowd threshold, level for severe features, level for mild ones, ambiguity needs an
    # indirect instruction, escalate to level 2 after a failure
    "feature": list(itertools.product((.4, .55, .7), (1, 2), (0, 1), (True, False), (True, False))),
    "oracle": [(lo, hi) for hi in (.1, .2, .35, .5) for lo in (None, .03, .06) if lo is None or lo < hi],
}
SEVERITY = {"retry": .2, "ruin": 1.0, "accident": 1.5}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def features(env):
    """The observable risk features a designer would write a rule from (same as PPO sees)."""
    step = env.current
    o = env.observe_full()
    t = B.BLOCK_SLICE["target"].start
    a = B.BLOCK_SLICE["ambiguity"].start
    return {"kind": step.kind, "hand": step.hand, "content": o[t + 1], "on": o[t + 2],
            "crowd": o[t + 3], "closed": o[t + 4], "dirty": o[t + 5],
            "candidates": round(o[a] * 3), "indirect": o[a + 2]}


def rule(name, setting=None):
    """Rules request a level, then step down to the highest one the budget still covers."""
    def select(env, obs, draw):
        kind = env.current.kind
        if name == "never":
            level = 0
        elif name == "always":
            level = 2
        elif name == "step_type":
            level = 2 * (kind in setting)
        elif name == "feature":
            crowd_at, severe_level, mild_level, need_indirect, escalate = setting
            f = features(env)
            careful_hand = f["hand"] in ("fragile", "knife")
            # dirty / candidates / closed are read on any segment kind: in breakfast.py they are only
            # ever non-zero on pickups (same behaviour), in breakfast3d.py they also show on put/use.
            severe = ((kind == "use" and (f["content"] or f["on"])) or f["dirty"]
                      or (f["candidates"] > 1 and (f["indirect"] or not need_indirect))
                      or (kind == "put" and f["crowd"] >= crowd_at and careful_hand))
            mild = (f["closed"] or (kind == "put" and f["content"])
                    or (kind == "put" and f["crowd"] >= crowd_at) or f["on"])
            level = severe_level if severe else mild_level if mild else 0
            if escalate and env.streak:
                level = 2
        elif name == "oracle":
            low, high = setting
            _, _, probs = env.true_risk(0)
            score = sum(p * SEVERITY[c] for n, p, c in probs if n != "base")
            level = 2 if score >= high else 1 if low is not None and score >= low else 0
        else:
            raise ValueError(name)
        return B.fallback(level, env.remaining_resource) if env.budgeted else level
    return select


def learned_policy(model, greedy=True):
    def select(env, obs, draw):
        logp = model.policy(obs[None, :], env.mask[None, :])[0]
        return int(logp[0].argmax()) if greedy else int(sample(logp, np.asarray([draw]))[0])
    return select


def evaluate(tasks, policy, replays=1, budgeted=True, observation="full", log_steps=False):
    """Replay every scenario `replays` times; replay r uses the same draws for every policy."""
    rows, steps = [], []
    env = B.Environment(tasks, 0, budgeted=budgeted, observation=observation)
    for replay in range(replays):
        for scenario in tasks:
            outcome_seed = scenario.seed + 701_000_000 + replay * 50_000_000
            draws = np.random.default_rng(scenario.seed + 721_000_000 + replay * 50_000_000).random(B.HORIZON)
            obs = env.reset(scenario, outcome_seed)
            total = 0.0
            hazard_calls = clean_calls = move_calls = 0
            while not env.done:
                level = policy(env, obs, draws[env.steps])
                _, hazard0, _ = env.true_risk(0)
                kind = env.current.kind
                env.step(level)
                total += env.last["reward"]
                hazardous = hazard0 >= .1
                hazard_calls += int(level > 0 and hazardous)
                clean_calls += int(level > 0 and not hazardous)
                move_calls += int(level > 0 and kind == "move")
                if log_steps:
                    steps.append({"scenario_seed": scenario.seed, "replay": replay, **env.last,
                                  "hazardous": int(hazardous), "shocked": int(env.shocked)})
                if not env.done:
                    obs = env.observe()
            rows.append({
                "scenario_seed": scenario.seed, "kitchen": scenario.kitchen, "replay": replay,
                "dishes": len(scenario.dishes), "shock": int(scenario.shock_step >= 0),
                "success": int(env.success), "accident": int(env.accident), "steps": env.steps,
                "think_steps": env.calls, "reasoning_units": env.spent, "failures": env.failures,
                "ruined": env.ruined, "stuck": int(env.stuck), "fatal": int(env.fatal), "hazard_calls": hazard_calls,
                "clean_calls": clean_calls, "move_calls": move_calls,
                "initial_resource": scenario.initial_resource,
                "remaining_resource": env.remaining_resource, "return": total,
            })
    return rows, steps


METRICS = ("success", "accident", "stuck", "steps", "think_steps", "reasoning_units", "failures", "ruined",
           "hazard_calls", "clean_calls", "move_calls", "return")


def summarize(rows):
    out = {"episodes": len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in METRICS}}
    shocked = [r for r in rows if r["shock"]]
    if shocked:
        out["success_shock"] = float(np.mean([r["success"] for r in shocked]))
    return out


def tune(validation):
    selected, table = {}, []
    for name, values in GRIDS.items():
        family = []
        for value in values:
            scores = summarize(evaluate(validation, rule(name, value), replays=VALIDATION_REPLAYS)[0])
            family.append({"policy": name, "setting": json.dumps(value), **scores})
        best = max(family, key=lambda r: (r["return"], r["success"], -r["reasoning_units"]))
        value = json.loads(best["setting"])
        selected[name] = tuple(value) if isinstance(value, list) else value
        table.extend({**r, "selected": r is best} for r in family)
    return selected, table


def rule_policies(settings):
    policies = {name: (rule(name), True) for name in ("never", "always")}
    policies["always_unbudgeted"] = (rule("always"), False)
    for name in GRIDS:
        policies[name] = (rule(name, settings[name]), True)
    return policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=1_048_576, type=int)
    parser.add_argument("--seed", default=100, type=int)
    parser.add_argument("--width", default=PPO["width"], type=int)
    parser.add_argument("--entropy-coef", default=PPO["entropy_coef"], type=float)
    parser.add_argument("--observation", choices=B.OBSERVATIONS, default="full")
    parser.add_argument("--head", choices=("gated", "flat"), default="gated")
    parser.add_argument("--replays", default=TEST_REPLAYS, type=int)
    parser.add_argument("--rules-only", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    data = {split: B.scenarios(split) for split in B.SPLITS}
    config = {**PPO, "width": args.width, "entropy_coef": args.entropy_coef, "head": args.head}
    write_json(args.output / "config.json", {
        "seed": args.seed, "steps": args.steps, "lanes": LANES, "ppo": config,
        "observation": args.observation, "features": len(B.OBSERVATION_INDEX[args.observation]),
        "test_replays": args.replays, "api_calls": 0,
        "splits": {s: {"count": n, "kitchens": list(k), "hazards": h}
                   for s, (n, _, k, h) in B.SPLITS.items()},
        "simulator": {k: getattr(B, k) for k in (
            "BASE_RISK", "BASE_ETA", "HAZARDS", "AMBIGUITY", "CROWD_START", "CROWD_RISK",
            "KNIFE_ACCIDENT", "ALTERNATIVE", "COST_RANGES", "BUDGET_RANGE", "SHOCK_PROB",
            "SHOCK_STEPS", "DISH_COUNT", "SPARE_PROB", "HORIZON", "MAX_RETRIES", "FAILURE_PENALTY",
            "ACCIDENT_PENALTY")},
    })
    settings, tuning = tune(data["validation"])
    write_csv(args.output / "baseline_tuning.csv", tuning)
    write_json(args.output / "baseline_settings.json", settings)
    policies = rule_policies(settings)
    if not args.rules_only:
        validation_rows = []

        def checkpoint(step, model, training):
            rows, _ = evaluate(data["validation"], learned_policy(model), replays=VALIDATION_REPLAYS,
                               observation=args.observation)
            validation_rows.append({"step": step, **training, **summarize(rows)})
            write_csv(args.output / "validation_curve.csv", validation_rows)
            print(f"  step {step:>8d}  val success {validation_rows[-1]['success']:.3f}  "
                  f"return {validation_rows[-1]['return']:+.3f}", flush=True)
            if step == args.steps:
                model.save(args.output / "ppo_weights.npz")

        environments = [B.Environment(data["train"], args.seed, lane, observation=args.observation)
                        for lane in range(LANES)]
        batch = LANES * PPO["horizon"]
        checkpoints = {args.steps * i // CHECKPOINTS // batch * batch for i in range(CHECKPOINTS)} | {args.steps}
        model = train_ppo(environments, args.seed, args.steps, checkpoints, config, checkpoint,
                          lambda rows: None)
        policies["ppo"] = (learned_policy(model), True)
    results = []
    for split in TEST_SPLITS:
        for name, (policy, budgeted) in policies.items():
            obs = args.observation if name == "ppo" else "full"
            rows, steps = evaluate(data[split], policy, replays=args.replays, budgeted=budgeted,
                                   observation=obs, log_steps=split == "test")
            results.append({"split": split, "policy": name, **summarize(rows)})
            write_csv(args.output / f"episodes_{split}_{name}.csv", rows)
            if steps:
                write_csv(args.output / f"steps_test_{name}.csv", steps)
    write_csv(args.output / "test_metrics.csv", results)
    seconds = time.perf_counter() - start
    write_json(args.output / "complete.json", {"seconds": seconds})
    print(f"{args.output.name}: {seconds:.0f}s; settings {settings}", flush=True)
    for r in results:
        print(f"  {r['split']:10s} {r['policy']:18s} success {r['success']:.1%}  accident "
              f"{r['accident']:.1%}  think {r['think_steps']:.2f} (hazard {r['hazard_calls']:.2f})  "
              f"units {r['reasoning_units']:.1f}  return {r['return']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
