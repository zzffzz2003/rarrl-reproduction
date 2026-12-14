"""C1b: does more reasoning effort help on harder decisions?

Part "instance" (pick_and_place_simple): choose the exact object and receptacle the ALFRED expert
used, among all candidates (several may share a type). Ground truth = the instance of the target
type nearest to the expert's coordinates in the restored layout. The executor's own choice is
keyword grounding + nearest instance. Also re-measures physics with executor v2.

Part "plan" (heat / cool / clean / look-at tasks): write the full step list. The executor's own plan
is a keyword template; Luna writes the plan itself. Each plan is executed in AI2-THOR from a fresh
reset and checked (target processed and placed).

    source ~/.openai_env && python c1b_calibrate.py --alfred ~/alfred/json_2.1.0 --part instance --out ~/c1b
"""

import argparse
import json
import random
import re
import statistics
import time
from pathlib import Path

from alfred_tasks import MULTISTEP, SIMPLE, load_tasks
from env3d import Thor, words
from reasoner import ACTIONS, ask, instance_prompt, plan_prompt

EFFORTS = ("none", "low", "high", "xhigh")
PROCESS_WORDS = {
    "pick_heat_then_place_in_recep": {"heat", "heated", "warm", "warmed", "hot", "microwave", "cook", "cooked"},
    "pick_cool_then_place_in_recep": {"cool", "cooled", "cold", "chill", "chilled", "fridge", "refrigerator", "freeze"},
    "pick_clean_then_place_in_recep": {"clean", "cleaned", "wash", "washed", "rinse", "rinsed", "sink"},
    "look_at_obj_in_light": {"look", "examine", "lamp", "light", "inspect", "check", "view"},
}


def write(out, row):
    out.write(json.dumps(row) + "\n")
    out.flush()


# ---------------- part 1: instance-level grounding ----------------
def instance_part(thor, tasks, args, out):
    episodes, done = [], 0
    for task in tasks:
        if done >= args.limit:
            break
        info = thor.reset(task)
        if not info["solvable"]:
            continue
        done += 1
        target_id, receptacle_id = thor.set_ground_truth(task)
        episode = {"task": task["id"], "instruction": task["instruction"], **info}
        for kind, truth, wanted in (("pick", target_id, task["target"]), ("place", receptacle_id, task["receptacle"])):
            cands = thor.candidates_detailed(kind)
            index = {c["id"]: i for i, c in enumerate(cands)}
            same_type = sum(c["type"] == wanted for c in cands)
            simple = [{"type": c["type"], "distance": c["distance"]} for c in cands]
            ex = thor.executor_choice(task["instruction"], simple, kind)
            ex_type = cands[ex]["type"]
            nearest = min((i for i, c in enumerate(cands) if c["type"] == ex_type), key=lambda i: cands[i]["distance"])
            row = {"task": task["id"], "kind": kind, "candidates": len(cands), "same_type": same_type,
                   "truth_type": wanted, "executor": {"type_ok": ex_type == wanted,
                                                      "instance_ok": cands[nearest]["id"] == truth},
                   "configs": {}}
            for effort in EFFORTS:
                record, answer = ask(instance_prompt(task["instruction"], cands, kind), effort)
                choice = answer.get("choice") if isinstance(answer, dict) else None
                valid = isinstance(choice, int) and 0 <= choice < len(cands)
                if record["status"] == "ok" and not valid:
                    record["status"] = "parse_error"
                row["configs"][effort] = {"type_ok": valid and cands[choice]["type"] == wanted,
                                          "instance_ok": valid and cands[choice]["id"] == truth, "call": record}
            write(out, row)
            if kind == "pick":
                ok, error = thor.pick2(target_id)
                episode.update(picked=ok, pick_error=error[:80])
                if not ok:
                    break
            else:
                ok, error = thor.put2(receptacle_id)
                episode.update(placed=ok, place_error=error[:80], goal_met=thor.goal_met(task))
        episodes.append(episode)
        print(json.dumps({k: episode.get(k) for k in ("task", "picked", "placed", "goal_met")}), flush=True)
    return episodes


# ---------------- part 2: multi-step planning ----------------
def template_plan(task_text, scene, kind_guess):
    """The executor's keyword plan: guess the procedure, ground types by keywords."""
    pick_c = [{"type": t, "distance": 0} for t in sorted(scene["pickupable"])]
    rec_c = [{"type": t, "distance": 0} for t in sorted(scene["receptacles"])]
    target = pick_c[Thor.executor_choice(task_text, pick_c, "pick")]["type"]
    receptacle = rec_c[Thor.executor_choice(task_text, rec_c, "place")]["type"]
    lamp = next((t for t in ("DeskLamp", "FloorLamp") if t in scene["toggleable"]), "DeskLamp")
    steps = [{"action": "pickup", "object": target}]
    if kind_guess == "pick_heat_then_place_in_recep":
        steps += [{"action": a, "object": "Microwave"} for a in ("open", "put", "close", "toggle_on", "toggle_off", "open")]
        steps += [{"action": "pickup", "object": target}]
    elif kind_guess == "pick_cool_then_place_in_recep":
        steps += [{"action": a, "object": "Fridge"} for a in ("open", "put", "close", "open")]
        steps += [{"action": "pickup", "object": target}]
    elif kind_guess == "pick_clean_then_place_in_recep":
        steps += [{"action": "put", "object": "SinkBasin"}, {"action": "toggle_on", "object": "Faucet"},
                  {"action": "toggle_off", "object": "Faucet"}, {"action": "pickup", "object": target}]
    elif kind_guess == "look_at_obj_in_light":
        return steps + [{"action": "toggle_on", "object": lamp}]
    return steps + [{"action": "put", "object": receptacle}]


def guess_procedure(text):
    tokens = set(words(text))
    for kind, keys in PROCESS_WORDS.items():
        if tokens & keys:
            return kind
    return "pick_and_place_simple"


def simulate(steps):
    """Symbolic plan simulation over types: where each type ends up, what was held when lamps went
    on, and which containers held which types while switched on (order-independent checks)."""
    location, holding, on, events = {}, None, set(), []
    for s in steps:
        if not isinstance(s, dict):
            continue
        a, o = s.get("action"), s.get("object")
        if a == "pickup":
            holding = o
            location[o] = "hand"
        elif a == "put" and holding:
            location[holding] = o
            holding = None
        elif a == "toggle_on":
            on.add(o)
            events.append(("on", o, holding, dict(location)))
        elif a == "toggle_off":
            on.discard(o)
    return location, events


def plan_symbolically_ok(steps, task):
    """Plan-level check by simulating the plan: right target, right processing, right final place."""
    location, events = simulate(steps)
    kind, target, recep = task["task_type"], task["target"], task["receptacle"]
    if kind == "pick_two_obj_and_place":
        seq = [(s.get("action"), s.get("object")) for s in steps if isinstance(s, dict)]
        return seq.count(("pickup", target)) >= 2 and seq.count(("put", recep)) >= 2
    if kind == "pick_and_place_with_movable_recep":
        return location.get(target) == task.get("mrecep") and location.get(task.get("mrecep")) == recep
    if kind == "look_at_obj_in_light":
        return any(e[1] == task["toggle"] and e[2] == target for e in events) or \
            (location.get(target) == "hand" and any(e[1] == task["toggle"] for e in events))
    if kind == "pick_heat_then_place_in_recep":
        processed = any(e[1] == "Microwave" and e[3].get(target) == "Microwave" for e in events)
    elif kind == "pick_cool_then_place_in_recep":
        processed = any(s.get("action") == "put" and s.get("object") == "Fridge" for s in steps if isinstance(s, dict))
    elif kind == "pick_clean_then_place_in_recep":
        processed = any(e[1] == "Faucet" and e[3].get(target) == "SinkBasin" for e in events)
    else:
        processed = True
    return processed and location.get(target) == recep


def plan_part(thor, tasks, args, out):
    by_type = {}
    for t in tasks:
        by_type.setdefault(t["task_type"], []).append(t)
    for kind, pool in by_type.items():
        done = 0
        for task in pool:
            if done >= args.per_type:
                break
            info = thor.reset(task)
            if not info["solvable"]:
                continue
            done += 1
            scene = {"pickupable": {o["objectType"] for o in thor.objects if o["pickupable"]},
                     "receptacles": {o["objectType"] for o in thor.objects if o["receptacle"]},
                     "toggleable": {o["objectType"] for o in thor.objects if o.get("toggleable")}}
            plans = {"executor": (template_plan(task["instruction"], scene, guess_procedure(task["instruction"])), None)}
            prompt = plan_prompt(task["instruction"], scene["pickupable"], scene["receptacles"], scene["toggleable"])
            for effort in EFFORTS:
                record, answer = ask(prompt, effort)
                steps = answer.get("steps") if isinstance(answer, dict) else None
                if record["status"] == "ok" and not isinstance(steps, list):
                    record["status"] = "parse_error"
                plans[effort] = (steps if isinstance(steps, list) else [], record)
            row = {"task": task["id"], "task_type": kind, "instruction": task["instruction"],
                   "target": task["target"], "receptacle": task["receptacle"], "toggle": task["toggle"],
                   "layout": info["layout"], "configs": {}}
            for name, (steps, record) in plans.items():
                thor.reset(task)
                thor.set_ground_truth(task)
                start = time.time()
                log, processed = thor.execute(steps, task)
                row["configs"][name] = {"plan_ok": plan_symbolically_ok(steps, task), "steps": steps,
                                        "executed_ok": thor.task_done(task, processed), "processed": processed,
                                        "failed_steps": sum(not s["ok"] for s in log), "exec_seconds": round(time.time() - start, 1),
                                        "call": record}
            write(out, row)
            print(json.dumps({"task": task["id"], "type": kind, **{n: (c["plan_ok"], c["executed_ok"])
                                                                   for n, c in row["configs"].items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfred", required=True)
    parser.add_argument("--part", choices=("instance", "plan"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=36, help="instance part: hostable tasks")
    parser.add_argument("--per-type", type=int, default=8, help="plan part: hostable tasks per type")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    thor = Thor()
    if args.part == "instance":
        tasks = load_tasks(args.alfred, task_types=SIMPLE)
        random.Random(args.seed).shuffle(tasks)
        with open(args.out / "instance.jsonl", "w", encoding="utf-8") as out:
            episodes = instance_part(thor, tasks, args, out)
        with open(args.out / "instance_episodes.jsonl", "w", encoding="utf-8") as f:
            for e in episodes:
                f.write(json.dumps(e) + "\n")
    else:
        tasks = load_tasks(args.alfred, task_types=MULTISTEP)
        random.Random(args.seed).shuffle(tasks)
        with open(args.out / "plan.jsonl", "w", encoding="utf-8") as out:
            plan_part(thor, tasks, args, out)
    thor.stop()


if __name__ == "__main__":
    main()
