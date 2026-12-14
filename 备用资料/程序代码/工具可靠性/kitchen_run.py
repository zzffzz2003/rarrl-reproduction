"""Train PPO on the kitchen simulator and compare it with rules on paired test replays.

    python -B kitchen_run.py --output ../runs/full-s100 --seed 100 --steps 1048576
    python -B kitchen_run.py --output ../runs/rules --rules-only
"""

import argparse
import csv
import json
import os
from pathlib import Path
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import kitchen as K
from ppo import ActorCritic, sample, train_ppo

PPO = {"width": 64, "horizon": 64, "lr": .0003, "gamma": .99, "gae": .95, "clip": .2,
       "epochs": 4, "minibatch": 128, "value_coef": .5, "entropy_coef": .003}
LANES = 8
CHECKPOINTS = 16
TEST_REPLAYS = 20
VALIDATION_REPLAYS = 3
GRIDS = {"cue": (.3, .4, .5, .6, .7),
         "bayes": tuple((low, high) for high in (.15, .25, .35, .5, .65, .8)
                        for low in (None, .03, .08, .15) if low is None or low < high),
         "clairvoyant": (0, 1)}
CUE_GRID = np.round(np.linspace(0, 1, 11), 2)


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


def rule(name, setting=None):
    """Rules request a level, then step down to the highest one the budget still covers."""
    def select(env, obs, draw):
        kind, tool, _ = env.current
        use = kind == "use"
        if name == "never":
            level = 0
        elif name == "always":
            level = 2
        elif name == "tool_always":
            level = 2 * use
        elif name == "cue":
            level = 2 * (use and env.tools[tool].cue >= setting)
        elif name == "bayes":
            low, high = setting
            q = env.posterior(tool) if use else 0
            level = 2 if use and q >= high else 1 if use and low is not None and q >= low else 0
        elif name == "clairvoyant":
            level = (2 if env.tools[tool].fragile else setting) if use else 0
        else:
            raise ValueError(name)
        return K.fallback(level, env.remaining_resource) if env.budgeted else level
    return select


def learned_policy(model, greedy=True):
    def select(env, obs, draw):
        logp = model.policy(obs[None, :], env.mask[None, :])[0]
        return int(logp[0].argmax()) if greedy else int(sample(logp, np.asarray([draw]))[0])
    return select


def evaluate(tasks, policy, cost_weight=K.COST_WEIGHT, gamma=PPO["gamma"], replays=1,
             budgeted=True, observation="full", log_uses=False):
    """Replay every scenario `replays` times; replay r uses the same draws for every policy."""
    rows, uses = [], []
    env = K.Environment(tasks, 0, cost_weight=cost_weight, budgeted=budgeted,
                        observation=observation)
    for replay in range(replays):
        for scenario in tasks:
            outcome_seed = scenario.seed + 701_000_000 + replay * 50_000_000
            draws = np.random.default_rng(scenario.seed + 721_000_000 + replay * 50_000_000).random(K.HORIZON)
            obs = env.reset(scenario, outcome_seed)
            episode_return = discounted = 0.0
            discount = 1.0
            while not env.done:
                kind, tool, _ = env.current
                if log_uses and kind == "use":
                    state = env.tools[tool]
                    before = {"scenario_seed": scenario.seed, "replay": replay, "tool": tool,
                              "cue": state.cue, "posterior": env.posterior(tool),
                              "fragile": state.fragile, "uses_before": state.uses,
                              "failures_before": state.failures,
                              "remaining_uses": env.remaining_uses(tool),
                              "budget_fraction": env.remaining_resource / scenario.initial_resource}
                level = policy(env, obs, draws[env.steps])
                reward, _ = env.step(level)
                if log_uses and kind == "use":
                    uses.append({**before, "level": level, "ok": int(env.last["success"])})
                episode_return += reward
                discounted += discount * reward
                discount *= gamma
                if not env.done:
                    obs = env.observe()
            rows.append({
                "scenario_seed": scenario.seed, "replay": replay, "success": int(env.success),
                "steps": env.steps, "think_steps": env.calls, "reasoning_units": env.spent,
                "failures": env.failures, "fatal": int(env.fatal), "ruined": env.ruined,
                "broken": env.broken, "initial_resource": scenario.initial_resource,
                "remaining_resource": env.remaining_resource, "return": episode_return,
                "discounted_return": discounted,
            })
    return rows, uses


def summarize(rows):
    keys = ("success", "steps", "think_steps", "reasoning_units", "failures", "fatal", "ruined",
            "broken", "return")
    return {"episodes": len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in keys}}


def tune(validation):
    selected, table = {}, []
    for name, values in GRIDS.items():
        family = []
        for value in values:
            scores = summarize(evaluate(validation, rule(name, value), replays=VALIDATION_REPLAYS)[0])
            family.append({"policy": name, "setting": json.dumps(value), **scores})
        best = max(family, key=lambda r: (r["return"], r["success"], -r["reasoning_units"]))
        selected[name] = json.loads(best["setting"])
        selected[name] = tuple(selected[name]) if isinstance(selected[name], list) else selected[name]
        table.extend({**r, "selected": r is best} for r in family)
    return selected, table


def rule_policies(settings):
    policies = {name: (rule(name), True) for name in ("never", "always", "tool_always")}
    policies["tool_always_unbudgeted"] = (rule("tool_always"), False)
    for name in GRIDS:
        policies[name] = (rule(name, settings[name]), True)
    return policies


def cue_curve(model, observation, test, replays=2):
    """Average level probabilities at a tool's first use, with the cue set to each grid value."""
    if observation not in ("full", "no_history"):
        return []
    index = K.OBSERVATION_INDEX[observation]
    states = {t: [] for t in K.TOOLS}
    env = K.Environment(test, 0, observation="full")
    for replay in range(replays):
        for scenario in test:
            obs = env.reset(scenario, scenario.seed + 701_000_000 + replay * 50_000_000)
            policy = learned_policy(model)
            while not env.done:
                kind, tool, _ = env.current
                if kind == "use" and env.tools[tool].uses == 0:
                    states[tool].append((obs.copy(), env.mask.copy()))
                env.step(policy(env, obs[index], 0))
                if not env.done:
                    obs = env.observe()
    rows = []
    for tool, items in states.items():
        if not items:
            continue
        obs = np.stack([o for o, _ in items])
        masks = np.stack([m for _, m in items])
        for cue in CUE_GRID:
            probe = obs.copy()
            probe[:, K.CUE_START] = cue
            p = np.exp(model.policy(probe[:, index], masks)[0])
            rows.append({"tool": tool, "cue": float(cue), "states": len(items),
                         "p_level0": float(p[:, 0].mean()), "p_level1": float(p[:, 1].mean()),
                         "p_level2": float(p[:, 2].mean()),
                         "expected_level": float((p * np.arange(3)).sum(1).mean())})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=1_048_576, type=int)
    parser.add_argument("--seed", default=100, type=int)
    parser.add_argument("--width", default=PPO["width"], type=int)
    parser.add_argument("--entropy-coef", default=PPO["entropy_coef"], type=float)
    parser.add_argument("--observation", choices=K.OBSERVATIONS, default="full")
    parser.add_argument("--replays", default=TEST_REPLAYS, type=int)
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--profile", choices=tuple(K.PROFILES), default="C")
    args = parser.parse_args()
    K.apply_profile(args.profile)
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    data = {split: K.scenarios(split) for split in K.SPLITS}
    config = {**PPO, "width": args.width, "entropy_coef": args.entropy_coef}
    write_json(args.output / "config.json", {
        "seed": args.seed, "steps": args.steps, "lanes": LANES, "ppo": config,
        "observation": args.observation, "test_replays": args.replays, "profile": args.profile,
        "scenario_counts": {s: n for s, (n, _) in K.SPLITS.items()}, "api_calls": 0,
        "simulator": {k: getattr(K, k) for k in ("TOOL_RISK", "STEP_RISK", "CUE_MEAN", "CUE_NOISE",
                                                  "EFFECTIVENESS", "COST_RANGES", "BUDGET_RANGE",
                                                  "DISH_COUNT", "SPARE_PROB", "HORIZON")},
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
            if step == args.steps:
                model.save(args.output / "ppo_weights.npz")

        environments = [K.Environment(data["train"], args.seed, lane, observation=args.observation)
                        for lane in range(LANES)]
        batch = LANES * PPO["horizon"]
        checkpoints = {args.steps * i // CHECKPOINTS // batch * batch for i in range(CHECKPOINTS)} | {args.steps}
        model = train_ppo(environments, args.seed, args.steps, checkpoints, config, checkpoint,
                          lambda rows: None)
        policies["ppo"] = (learned_policy(model), True)
    results, uses = [], []
    for name, (policy, budgeted) in policies.items():
        obs = args.observation if name == "ppo" else "full"
        rows, logged = evaluate(data["test"], policy, replays=args.replays, budgeted=budgeted,
                                observation=obs, log_uses=True)
        results.append({"policy": name, **summarize(rows)})
        uses.extend({"policy": name, **u} for u in logged)
        write_csv(args.output / f"episodes_{name}.csv", rows)
    write_csv(args.output / "test_metrics.csv", results)
    write_csv(args.output / "use_steps.csv", uses)
    if not args.rules_only:
        write_csv(args.output / "cue_curve.csv", cue_curve(model, args.observation, data["test"]))
    seconds = time.perf_counter() - start
    write_json(args.output / "complete.json", {"seconds": seconds})
    print(f"{args.output.name}: {seconds:.0f}s; settings {settings}", flush=True)
    for r in results:
        print(f"  {r['policy']:24s} success {r['success']:.1%}  think {r['think_steps']:.2f}  "
              f"units {r['reasoning_units']:.1f}  return {r['return']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
