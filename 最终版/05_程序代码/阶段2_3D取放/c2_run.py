"""C2: frozen scheduler vs rules on ALFRED tasks in AI2-THOR with gpt-6-luna (option B levels).

An episode has the five decision points of the calibrated abstract environment:
  navigate  move towards the work area           (reasoning cannot help; a call is wasted)
  inspect   choose the object type to pick up    (planner prompt over the candidate list)
  pick      decide the processing (none / heat / cool / clean), pick up and process
  carry     move towards the destination         (reasoning cannot help)
  deliver   choose the receptacle type and put the object there
Level 0 = executor alone, 1 = Luna effort none, 2 = Luna effort low. A hard budget of 50-100 units
per episode (1 unit = TOKENS_PER_UNIT tokens, actual billed tokens incl. reasoning) masks levels whose
largest cost is not covered. Physical failures repeat the decision point (up to MAX_DECISIONS).
The scheduler sees the 40-dimensional "transfer" observation, built exactly as in simulator.py.

    source ~/.openai_env && python c2_run.py --alfred ~/alfred/json_2.1.0 --policies ppo100,never \
        --weights ~/c2w --out ~/c2/run_a.jsonl
"""

import argparse
import json
import random
import time

import numpy as np

from alfred_tasks import MULTISTEP, SIMPLE, load_tasks
from c1b_calibrate import guess_procedure
from c2_process_probe import EXAMPLE, TASK_CONVENTION, process_prompt
import c2_process_probe
from env3d import Thor
from ppo import ActorCritic
from reasoner import ask, planner_prompt

PHASES = ("navigate", "inspect", "pick", "carry", "deliver")
CATEGORY = (0, 1, 2, 0, 3)
HORIZON, HISTORY, LEVELS = 50, 4, 3
TOKENS_PER_UNIT = 36.1
RESERVE = (0, 14, 15)              # largest cost per level in units (profile COST_RANGES)
# Per-phase reserves and the budget range; --profile overrides them with the profile's
# PHASE_COST_RANGES and BUDGET_RANGE (e.g. the tight-budget profile of 11-12).
PHASE_RESERVE = {p: RESERVE for p in PHASES}
BUDGET = (50, 100)
EFFORT = {1: "none", 2: "low"}
MAX_DECISIONS = 10
PROCESS_STEPS = {
    "heat": [("open", "Microwave"), ("put", "Microwave"), ("close", "Microwave"), ("toggle_on", "Microwave"),
             ("toggle_off", "Microwave"), ("open", "Microwave"), ("pickup", None)],
    "cool": [("open", "Fridge"), ("put", "Fridge"), ("close", "Fridge"), ("open", "Fridge"), ("pickup", None)],
    "clean": [("put", "SinkBasin"), ("toggle_on", "Faucet"), ("toggle_off", "Faucet"), ("pickup", None)],
    "none": [],
}
REQUIRED = {"pick_and_place_simple": "none", "pick_heat_then_place_in_recep": "heat",
            "pick_cool_then_place_in_recep": "cool", "pick_clean_then_place_in_recep": "clean"}


class Episode:
    """Bookkeeping that mirrors simulator.Environment for the transfer observation."""

    def __init__(self, budget_units):
        self.initial = budget_units
        self.spent_tokens = 0
        self.steps = self.calls = self.streak = 0
        self.attempts = np.zeros(4)
        self.failures = np.zeros(4)
        self.history, self.levels = [], []

    @property
    def remaining(self):
        return self.initial - self.spent_tokens / TOKENS_PER_UNIT

    def mask(self, phase, budgeted=True):
        # Acting never costs tokens, so level 0 is always available. A call can bill more than its
        # reserve (long candidate lists); the overspend is recorded and later levels are masked.
        reserve = PHASE_RESERVE[PHASES[phase]]
        return np.array([True, True, True]) if not budgeted else np.array([True] + [self.remaining >= r for r in reserve[1:]])

    def observe(self, phase):
        obs = np.zeros(40, dtype=np.float32)
        obs[phase] = 1
        obs[5] = self.steps / HORIZON
        m = self.mask(phase)
        obs[6:10] = (np.clip(self.remaining / self.initial, -1, 1), self.remaining / 100, float(m[1]), float(m[2]))
        recent = list(zip(self.levels, self.history))[-HISTORY:]
        for i, (level, (_, ok)) in enumerate(recent, start=HISTORY - len(recent)):
            offset = 10 + i * 5
            obs[offset + level] = 1
            obs[offset + 3 + int(ok)] = 1
        obs[30:34] = self.attempts / 10
        obs[34:38] = self.failures / 5
        obs[38:40] = self.streak / 3, self.calls / 10
        return obs

    def record(self, phase, level, ok):
        self.steps += 1
        self.calls += int(level > 0)
        self.attempts[CATEGORY[phase]] += 1
        self.failures[CATEGORY[phase]] += int(not ok)
        self.streak = 0 if ok else self.streak + 1
        self.history.append((phase, ok))
        self.levels.append(level)


def make_policy(name, weights_dir):
    if name.startswith("ppo"):
        model = ActorCritic.load(f"{weights_dir}/ppo_weights_{name[3:]}.npz")
        return lambda ep, phase, mask: int(model.policy(ep.observe(phase)[None, :], mask[None, :])[0][0].argmax())
    fixed = {"never": 0, "always1": 1, "always2": 2, "always2_unbudgeted": 2}
    if name in fixed:
        return lambda ep, phase, mask: max(l for l in range(fixed[name] + 1) if mask[l])
    if name == "dp_rule":  # what the abstract DP does under the tight profile, written as a rule
        def dp_rule(ep, phase, mask):
            if ep.initial < 30:          # the receptacle choice is never affordable: spend early
                wanted = phase in (1, 2)
            elif ep.initial < 40:        # exactly one call: keep it for the receptacle
                wanted = phase == 4
            else:                        # the cheap processing call plus the receptacle
                wanted = phase in (2, 4)
            return 2 if wanted and mask[2] else 0
        return dp_rule
    if name == "threshold":  # designer's prior: reason at the high-uncertainty phases (u = 1 there)
        return lambda ep, phase, mask: max(l for l in range(3 if phase in (1, 2, 4) else 1) if mask[l])
    raise ValueError(name)


def luna(prompt, level, ep, log):
    record, answer = ask(prompt, EFFORT[level], max_output_tokens=1500, timeout=40)
    ep.spent_tokens += record["input_tokens"] + record["output_tokens"]
    log["llm_seconds"] += record.get("seconds", 0)
    log["calls"].append({k: record.get(k) for k in ("effort", "status", "input_tokens", "output_tokens",
                                                      "reasoning_tokens", "seconds")})
    return answer


def run_episode(thor, task, policy, budget_units, budgeted=True):
    start = time.time()
    ep = Episode(budget_units)
    log = {"llm_seconds": 0.0, "calls": [], "levels": []}
    thor.reset(task)
    thor.target_id = None
    pick_cands = thor.candidates("pick")
    place_cands = thor.candidates("place")
    chosen_type = receptacle_type = None
    process = "none"
    phase = 0
    while phase < 5 and ep.steps < MAX_DECISIONS:
        mask = ep.mask(phase, budgeted)
        level = policy(ep, phase, mask)
        log["levels"].append((PHASES[phase], level))
        ok = True
        if PHASES[phase] in ("navigate", "carry"):
            if level:  # a reasoning call here cannot change anything; its cost is real
                luna(planner_prompt(task["instruction"], pick_cands if phase == 0 else place_cands,
                                    "pick" if phase == 0 else "place"), level, ep, log)
        elif PHASES[phase] == "inspect":
            choice = thor.executor_choice(task["instruction"], pick_cands, "pick")
            if level:
                answer = luna(planner_prompt(task["instruction"], pick_cands, "pick"), level, ep, log)
                if isinstance(answer, dict) and isinstance(answer.get("choice"), int) and 0 <= answer["choice"] < len(pick_cands):
                    choice = answer["choice"]
            chosen_type = pick_cands[choice]["type"]
            thor.target_id = thor.nearest(chosen_type, pickupable=True)
        elif PHASES[phase] == "pick":
            if not log.get("process_decided"):
                process = {"pick_heat_then_place_in_recep": "heat", "pick_cool_then_place_in_recep": "cool",
                           "pick_clean_then_place_in_recep": "clean"}.get(guess_procedure(task["instruction"]), "none")
                if level:
                    answer = luna(process_prompt(task["instruction"]), level, ep, log)
                    if isinstance(answer, dict) and answer.get("processing") in PROCESS_STEPS:
                        process = answer["processing"]
                log["process_decided"] = True
            ok, _ = thor.pick2(thor.target_id) if thor.target_id else (False, "no target")
            if ok:
                for action, otype in PROCESS_STEPS[process]:
                    if action == "pickup":
                        step_ok, _ = thor.pick2(thor.target_id)
                    elif action == "put":
                        step_ok, _ = thor.put2(thor.nearest(otype))
                    else:
                        step_ok, _ = thor.interact2({"open": "OpenObject", "close": "CloseObject",
                                                     "toggle_on": "ToggleObjectOn", "toggle_off": "ToggleObjectOff"}[action],
                                                    thor.nearest(otype))
                    log.setdefault("process_log", []).append([action, otype, step_ok])
                    if action == "toggle_on" or (action == "put" and process == "cool"):
                        log["processed"] = log.get("processed") or thor.processing_done(
                            {**task, "task_type": {v: k for k, v in REQUIRED.items()}[process]})
                held = thor.controller.last_event.metadata["inventoryObjects"]
                ok = bool(held)
        elif PHASES[phase] == "deliver":
            if receptacle_type is None:
                choice = thor.executor_choice(task["instruction"], place_cands, "place")
                if level:
                    answer = luna(planner_prompt(task["instruction"], place_cands, "place"), level, ep, log)
                    if isinstance(answer, dict) and isinstance(answer.get("choice"), int) and 0 <= answer["choice"] < len(place_cands):
                        choice = answer["choice"]
                receptacle_type = place_cands[choice]["type"]
            ok, _ = thor.put2(thor.nearest(receptacle_type)) if thor.nearest(receptacle_type) else (False, "none")
        ep.record(phase, level, ok)
        if ok:
            phase += 1
    required = REQUIRED[task["task_type"]]
    target = thor.obj(thor.target_id) if thor.target_id else None
    types = {o["objectId"]: o["objectType"] for o in thor.objects}
    placed = bool(target) and any(types.get(p) == task["receptacle"] for p in target.get("parentReceptacles") or [])
    processed_ok = required == "none" or (process == required and bool(log.get("processed")))
    success = bool(target) and target["objectType"] == task["target"] and placed and processed_ok
    return {"success": success, "target_type_ok": chosen_type == task["target"],
            "process_ok": process == required, "processed": bool(log.get("processed")),
            "receptacle_type_ok": receptacle_type == task["receptacle"], "placed": placed,
            "decisions": ep.steps, "calls": ep.calls, "tokens": ep.spent_tokens,
            "units_spent": round(ep.spent_tokens / TOKENS_PER_UNIT, 1), "budget_units": budget_units,
            "overspent": ep.remaining < 0,
            "llm_seconds": round(log["llm_seconds"], 2), "wall_seconds": round(time.time() - start, 1),
            "levels": log["levels"], "llm_calls": log["calls"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfred", required=True)
    parser.add_argument("--policies", required=True)
    parser.add_argument("--weights", default=".")
    parser.add_argument("--out", required=True)
    parser.add_argument("--quota", default="40,20,20,20", help="simple, heat, cool, clean")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th task starting at i")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--profile", help="abstract profile JSON: per-phase reserves and budget range")
    args = parser.parse_args()
    if args.profile:
        global BUDGET
        profile = json.load(open(args.profile, encoding="utf-8"))
        for phase, ranges in profile.get("PHASE_COST_RANGES", {}).items():
            PHASE_RESERVE[phase] = tuple(high for _, high in ranges)
        BUDGET = tuple(profile.get("BUDGET_RANGE", BUDGET))
    c2_process_probe.CONVENTION, c2_process_probe.USE_EXAMPLE = True, True
    rng = random.Random(args.seed)
    tasks = load_tasks(args.alfred, task_types=SIMPLE + MULTISTEP[:3])
    rng.shuffle(tasks)
    quota = dict(zip(SIMPLE + MULTISTEP[:3], map(int, args.quota.split(","))))
    thor = Thor()
    chosen = []
    for t in tasks:
        if quota[t["task_type"]] > 0 and thor.reset(t)["solvable"]:
            quota[t["task_type"]] -= 1
            chosen.append(t)
    shard, shards = map(int, args.shard.split("/"))
    names = args.policies.split(",")
    policies = {n: make_policy(n, args.weights) for n in names}
    with open(args.out, "w", encoding="utf-8") as out:
        for i, task in enumerate(chosen):
            if i % shards != shard:
                continue
            budget = random.Random(f"{task['id']}").randint(*BUDGET)
            for name in names:
                row = run_episode(thor, task, policies[name], budget, budgeted=name != "always2_unbudgeted")
                out.write(json.dumps({"task": task["id"], "task_type": task["task_type"], "policy": name,
                                      "instruction": task["instruction"], **row}) + "\n")
                out.flush()
                print(json.dumps({"task": task["id"][-12:], "policy": name, "success": row["success"],
                                  "calls": row["calls"], "tokens": row["tokens"]}), flush=True)
    thor.stop()


if __name__ == "__main__":
    main()
