"""Step 4: the frozen scheduler back in 3D, against the two rule families, on the same tasks.

Tasks are the first N scenarios of breakfast3d's `test` split (unseen kitchens, medium hazard level):
same kitchen, dishes, hazards, budget and budget shock. Every policy sees the same 42 features
(obs3d.SchedulerView), pays the real token cost of each Luna call from the same budget, and falls back
to a cheaper level when the budget no longer covers the requested one.

    source ~/.openai_env && ~/thor-venv/bin/python eval3d.py --tasks tasks.json --ppo ppo_weights.npz \
        --settings baseline_settings.json --policies never step_type feature ppo --out eval_0.jsonl --part 0 --parts 2
"""

import argparse
import json
import os
import time

import numpy as np

from obs3d import SchedulerView
from sched_features import BLOCK_SLICE, SEG, item_class
from segment_env import SegmentEnv


def fallback(level, remaining, reserve):
    while level and remaining < reserve[level]:
        level -= 1
    return level


def features(obs, name):
    t, a = BLOCK_SLICE["target"].start, BLOCK_SLICE["ambiguity"].start
    return {"kind": SEG[name][0], "hand": item_class(name), "content": obs[t + 1], "on": obs[t + 2],
            "crowd": obs[t + 3], "closed": obs[t + 4], "dirty": obs[t + 5], "candidates": round(obs[a] * 3),
            "indirect": obs[a + 2]}


def rule_level(name, setting, obs, seg_name, streak):
    """Same logic as scheduler2/run.py rule()."""
    kind = SEG[seg_name][0]
    if name == "never":
        return 0
    if name in ("always", "always_unbudgeted"):
        return 2
    if name == "heuristic":
        # untuned: any visible risk feature -> level 2 (scheduler2/compare_all.py heuristic)
        f = features(obs, seg_name)
        risky = (f["content"] or f["on"] or f["closed"] or f["dirty"] or f["candidates"] > 1 or f["crowd"] >= .5)
        return 2 if risky else 0
    if name == "step_type":
        return 2 * (kind in setting)
    if name == "feature":
        crowd_at, severe_level, mild_level, need_indirect, escalate = setting
        f = features(obs, seg_name)
        careful_hand = f["hand"] in ("fragile", "knife")
        severe = ((kind == "use" and (f["content"] or f["on"])) or f["dirty"]
                  or (f["candidates"] > 1 and (f["indirect"] or not need_indirect))
                  or (kind == "put" and f["crowd"] >= crowd_at and careful_hand))
        mild = (f["closed"] or (kind == "put" and f["content"]) or (kind == "put" and f["crowd"] >= crowd_at) or f["on"])
        level = severe_level if severe else mild_level if mild else 0
        if escalate and streak:
            level = 2
        return level
    raise ValueError(name)


def run_episode(env, task, policy, model, settings, reserve):
    env.reset(task["kitchen"], task["dishes"], task["placed"])
    view = SchedulerView(env, initial_budget=task["initial_resource"], reserve=reserve)
    shocked = False
    steps, decisions = 0, []
    while not env.done and steps < 60:
        obs, cues = view.observe()
        name = env.current()[1].name
        rem = view.remaining
        streak = 0
        for r in reversed(env.history):
            if r["outcome"] == "ok":
                break
            streak += 1
        if policy == "ppo":
            mask = np.array([rem >= reserve[0], rem >= reserve[1], rem >= reserve[2]])
            logp = model.policy(obs[None, :], mask[None, :])[0]
            level = int(logp[0].argmax())
        else:
            level = rule_level(policy, settings.get(policy), obs, name, streak)
        if policy != "always_unbudgeted":
            level = fallback(level, rem, reserve)
        rec = env.step(level)
        view.record(level, rec)
        steps += 1
        if not shocked and steps == task["shock_step"]:
            shocked = True
            view.initial_shock = view.remaining
            view.spent += view.remaining - view.remaining // 2   # halve what is left
        call = rec.get("call") or {}
        decisions.append({"segment": name, "level": level, "outcome": rec["outcome"], "cues": cues,
                          "events": [(e["tier"], e["code"]) for e in rec["events"]],
                          "tokens": call.get("input_tokens", 0) + call.get("output_tokens", 0),
                          "remaining": view.remaining})
    s = env.summary()
    return {"task": task["seed"], "kitchen": task["kitchen"], "dishes": task["dishes"], "placed": task["placed"],
            "placed_ok": env.placed, "policy": policy, "success": s["success"], "fatal": s["fatal"], "stuck": s["stuck"],
            "fatal_events": s["fatal_events"], "penalties": s["penalties"], "tokens": s["tokens"],
            "calls": sum(d["level"] > 0 for d in decisions), "decisions": decisions,
            "end_events": [(e["tier"], e["code"]) for e in (env.history[-1].get("end_events", []) if env.history else [])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="tasks.json")
    ap.add_argument("--ppo", default="ppo_weights.npz")
    ap.add_argument("--settings", default="baseline_settings.json")
    ap.add_argument("--policies", nargs="+", default=["never", "step_type", "feature", "ppo"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--skip-two-egg", action="store_true", help="skip tasks with both fried_egg and egg_to_bowl")
    ap.add_argument("--out", default="eval3d.jsonl")
    a = ap.parse_args()
    spec = json.load(open(a.tasks))
    tasks, reserve = spec["tasks"][:a.n], tuple(spec["reserve"])
    if a.skip_two_egg:
        tasks = [t for t in tasks if not ("fried_egg" in t["dishes"] and "egg_to_bowl" in t["dishes"])]
    settings = json.load(open(a.settings))
    model = None
    if "ppo" in a.policies:
        from ppo import ActorCritic  # noqa: PLC0415
        model = ActorCritic.load(a.ppo)
    with open(a.out + ".pid", "w") as fh:
        fh.write(str(os.getpid()))
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["task"], r["policy"]))
    jobs = [(t, p) for i, t in enumerate(tasks) for p in a.policies if i % a.parts == a.part]
    env = SegmentEnv()
    t0 = time.time()
    with open(a.out, "a") as fh:
        for n, (task, policy) in enumerate(jobs):
            if (task["seed"], policy) in done:
                continue
            try:
                row = run_episode(env, task, policy, model, settings, reserve)
            except Exception as exc:  # noqa: BLE001
                row = {"task": task["seed"], "policy": policy, "exception": f"{type(exc).__name__}: {exc}"[:300]}
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            print(n + 1, "/", len(jobs), policy, task["kitchen"], task["dishes"], task["placed"], "success", row.get("success"),
                  "fatal", row.get("fatal_events"), "calls", row.get("calls"), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
