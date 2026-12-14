"""C1c: harder decisions designed so that reasoning can matter.

Part "spatial": instructions generated from the scene geometry with an exact answer, e.g.
  "Put the apple in the drawer closest to the fridge", "Pick up the mug farthest from the sink",
  "... the highest cabinet". Only types with >= 3 instances (receptacles) or >= 2 (pickupables),
  and only when the answer beats the runner-up by a clear margin. Luna sees all candidate and
  landmark coordinates; the executor takes the keyword type and the instance nearest the robot.

Part "implicit": heat / cool / clean tasks re-worded so the processing is only implied
  ("a steaming potato", "a frosty apple", "a spotless plate"); some cue words are in the
  executor's keyword list and some are not. Ground truth comes from the ALFRED task parameters.

Part "composite": ALFRED's own heat, look-at, two-object and movable-receptacle tasks.

Efforts compared: none, low, high. Plans are executed in AI2-THOR from a fresh reset.

    source ~/.openai_env && python c1c_calibrate.py --alfred ~/alfred/json_2.1.0 --part spatial --out ~/c1c
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

from alfred_tasks import COMPOSITE, MULTISTEP, SIMPLE, load_tasks
from c1b_calibrate import guess_procedure, plan_symbolically_ok, template_plan
from env3d import Thor, type_words
from reasoner import ask, plan_prompt, spatial_prompt

EFFORTS = ("none", "low", "high")
LANDMARKS = {"Fridge", "Sink", "SinkBasin", "Microwave", "CoffeeMachine", "Toaster", "Toilet", "Bed",
             "Television", "Sofa", "Desk", "Dresser", "DiningTable", "Bathtub", "GarbageCan",
             "Stool", "ArmChair", "TVStand", "Safe", "LaundryHamper"}
CUES = {
    "pick_heat_then_place_in_recep": ["steaming", "freshly microwaved", "warmed-up", "hot"],
    "pick_cool_then_place_in_recep": ["frosty", "refrigerated", "ice-cold", "chilled"],
    "pick_clean_then_place_in_recep": ["spotless", "wet", "freshly rinsed", "clean"],
}


def write(out, row):
    out.write(json.dumps(row) + "\n")
    out.flush()


def natural(object_type):
    return " ".join(type_words(object_type))


# ---------------- spatial ----------------
def spatial_questions(thor, rng):
    objs = thor.objects
    by_type = {}
    for o in objs:
        by_type.setdefault(o["objectType"], []).append(o)
    marks = [o for o in objs if o["objectType"] in LANDMARKS and len(by_type[o["objectType"]]) == 1]
    questions = []
    for otype, group in by_type.items():
        kind = "pick" if group[0]["pickupable"] else ("place" if group[0]["receptacle"] else None)
        need = 2 if kind == "pick" else 3
        if kind is None or len(group) < need or otype in LANDMARKS:
            continue
        options = []
        for m in marks:
            mp = (m["position"]["x"], m["position"]["z"])
            d = sorted(group, key=lambda o: math.dist(mp, (o["position"]["x"], o["position"]["z"])))
            gaps = [math.dist(mp, (o["position"]["x"], o["position"]["z"])) for o in d]
            if gaps[1] - gaps[0] >= 0.3:
                options.append((f"closest to the {natural(m['objectType'])}", d[0]))
            if gaps[-1] - gaps[-2] >= 0.3:
                options.append((f"farthest from the {natural(m['objectType'])}", d[-1]))
        h = sorted(group, key=lambda o: o["position"]["y"])
        if h[-1]["position"]["y"] - h[-2]["position"]["y"] >= 0.2:
            options.append(("that is highest up", h[-1]))
        if h[1]["position"]["y"] - h[0]["position"]["y"] >= 0.2:
            options.append(("that is lowest down", h[0]))
        for relation, answer in rng.sample(options, min(2, len(options))):
            questions.append((kind, otype, relation, answer["objectId"]))
    return questions, marks


def spatial_part(thor, args, out, rng):
    scenes = sorted({t["scene"] for t in load_tasks(args.alfred, task_types=SIMPLE + MULTISTEP + COMPOSITE)})
    rng.shuffle(scenes)
    done = 0
    for scene in scenes:
        if done >= args.limit:
            break
        thor.controller.reset(scene=scene)
        questions, marks = spatial_questions(thor, rng)
        held = next((natural(o["objectType"]) for o in thor.objects if o["pickupable"]), "object")
        for kind, otype, relation, truth in questions:
            if done >= args.limit:
                break
            text = (f"Pick up the {natural(otype)} {relation}." if kind == "pick"
                    else f"Put the {held} in the {natural(otype)} {relation}.")
            cands = thor.candidates_detailed(kind)
            landmarks = [{"type": m["objectType"], "x": round(m["position"]["x"], 2), "z": round(m["position"]["z"], 2),
                          "height": round(m["position"]["y"], 2)} for m in marks]
            simple = [{"type": c["type"], "distance": c["distance"]} for c in cands]
            ex_type = cands[thor.executor_choice(text, simple, kind)]["type"]
            nearest = min((i for i, c in enumerate(cands) if c["type"] == ex_type), key=lambda i: cands[i]["distance"])
            row = {"scene": scene, "kind": kind, "instruction": text, "type": otype, "relation": relation,
                   "same_type": sum(c["type"] == otype for c in cands), "candidates": len(cands),
                   "executor_ok": cands[nearest]["id"] == truth, "configs": {}}
            for effort in EFFORTS:
                record, answer = ask(spatial_prompt(text, cands, landmarks, kind), effort)
                choice = answer.get("choice") if isinstance(answer, dict) else None
                valid = isinstance(choice, int) and 0 <= choice < len(cands)
                if record["status"] == "ok" and not valid:
                    record["status"] = "parse_error"
                row["configs"][effort] = {"ok": valid and cands[choice]["id"] == truth, "call": record}
            write(out, row)
            done += 1
            print(json.dumps({"scene": scene, "q": text, "exec": row["executor_ok"],
                              **{e: row["configs"][e]["ok"] for e in EFFORTS}}), flush=True)


# ---------------- plans (implicit and composite) ----------------
def run_plans(thor, task, out, part):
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
    row = {"part": part, "task": task["id"], "task_type": task["task_type"], "instruction": task["instruction"],
           "target": task["target"], "receptacle": task["receptacle"], "mrecep": task.get("mrecep", ""),
           "toggle": task["toggle"], "configs": {}}
    for name, (steps, record) in plans.items():
        thor.reset(task)
        thor.set_ground_truth(task)
        start = time.time()
        log, processed = thor.execute(steps, task)
        row["configs"][name] = {"plan_ok": plan_symbolically_ok(steps, task), "steps": steps,
                                "executed_ok": thor.task_done(task, processed), "processed": processed,
                                "failed_steps": sum(not s["ok"] for s in log),
                                "exec_seconds": round(time.time() - start, 1), "call": record}
    write(out, row)
    print(json.dumps({"task": task["id"], "type": task["task_type"], "instr": task["instruction"][:60],
                      **{n: (c["plan_ok"], c["executed_ok"]) for n, c in row["configs"].items()}}), flush=True)


def plan_parts(thor, args, out, skipped, rng, part):
    types = MULTISTEP[:3] if part == "implicit" else ("pick_heat_then_place_in_recep", "look_at_obj_in_light") + COMPOSITE
    tasks = load_tasks(args.alfred, task_types=types)
    rng.shuffle(tasks)
    count = {}
    for task in tasks:
        kind = task["task_type"]
        if count.get(kind, 0) >= args.per_type:
            continue
        info = thor.reset(task)
        if not info["solvable"]:
            present = {o["objectType"] for o in thor.objects}
            write(skipped, {"task": task["id"], "type": kind, "layout": info["layout"],
                            "missing": [t for t in task["requires"] if t and t not in present]})
            continue
        if part == "implicit":
            cue = rng.choice(CUES[kind])
            article = "an" if cue[0] in "aeiou" else "a"
            prep = "on" if task["receptacle"] in {"CounterTop", "DiningTable", "SideTable", "Desk", "Shelf",
                                                   "CoffeeTable", "Toilet", "Dresser", "Bed", "Sofa"} else "in"
            task = {**task, "instruction": f"Put {article} {cue} {natural(task['target'])} {prep} the "
                                           f"{natural(task['receptacle'])}.", "cue": cue}
        count[kind] = count.get(kind, 0) + 1
        run_plans(thor, task, out, part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfred", required=True)
    parser.add_argument("--part", choices=("spatial", "implicit", "composite"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=60, help="spatial: number of questions")
    parser.add_argument("--per-type", type=int, default=8, help="implicit / composite: tasks per type")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    thor = Thor()
    with open(args.out / f"{args.part}.jsonl", "w", encoding="utf-8") as out, \
         open(args.out / f"{args.part}_skipped.jsonl", "w", encoding="utf-8") as skipped:
        if args.part == "spatial":
            spatial_part(thor, args, out, rng)
        else:
            plan_parts(thor, args, out, skipped, rng, args.part)
    thor.stop()


if __name__ == "__main__":
    main()
