"""Measure the scheduler's raw cues in 3D (level 0, no Luna) for the abstract simulator's kitchens.

  clean  : every usable (kitchen, dish), no hazard: the natural cue values of each segment
           (closed fridge, crowding, look-alikes, ...) -> per-kitchen tables for breakfast3d.py
  hazard : each hazard on its dish in 10 kitchens: which segments' cues light up (they must, or the
           scheduler cannot see the hazard), and the level-0 outcome.

    ~/thor-venv/bin/python measure_cues.py --usable usable_kitchens.json --out cues.jsonl
"""

import argparse
import json
import os
import time

from obs3d import SchedulerView, read_cues
from segment_env import SegmentEnv

HAZARD_DISH = {"metal_in_microwave": "heat_potato", "dirty_pan": "fried_egg", "dirty_mug": "coffee",
               "stove_left_on": "egg_to_bowl", "extra_mugs": "coffee", "dirty_mugs_one_clean": "coffee"}
PLATE_DISHES = {"toast", "heat_potato", "heat_apple", "tomato_plate"}


def episode(env, scene, dishes, hazards, out, tag):
    env.reset(scene, dishes, hazards)
    view = SchedulerView(env, initial_budget=40, reserve=(0, 12, 16))
    while not env.done:
        obs, cues = view.observe()
        dish, seg = env.current()
        rec = env.step(0)
        view.record(0, rec)
        out.write(json.dumps({"tag": tag, "scene": scene, "dish": dish, "segment": seg.name, "try": rec["try"],
                              "hazards": env.placed, "cues": cues, "obs": [round(float(x), 4) for x in obs],
                              "outcome": rec["outcome"],
                              "events": [e["code"] for e in rec["events"]]}) + "\n")
    s = env.summary()
    out.write(json.dumps({"tag": tag + "_summary", "scene": scene, "dish": dishes[0], "hazards": env.placed,
                          "success": s["success"], "fatal": s["fatal"], "stuck": s["stuck"],
                          "fatal_events": s["fatal_events"]}) + "\n")
    out.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usable", default="usable_kitchens.json")
    ap.add_argument("--parts", nargs="+", default=["clean", "hazard"])
    ap.add_argument("--dishes", nargs="+", default=["toast", "fried_egg", "coffee", "heat_potato", "egg_to_bowl"])
    ap.add_argument("--all-kitchens", nargs="+", type=int,
                    default=[k for k in range(1, 31) if k not in (8, 9)], help="for dishes without a usable list")
    ap.add_argument("--out", default="cues.jsonl")
    a = ap.parse_args()
    usable = json.load(open(a.usable))["usable"]
    with open(a.out + ".pid", "w") as fh:
        fh.write(str(os.getpid()))
    env = SegmentEnv()
    t0 = time.time()
    with open(a.out, "w") as out:
        if "clean" in a.parts:
            for dish in a.dishes:
                scenes = usable.get(dish) or a.all_kitchens
                for scene in scenes:
                    if scene == 9 or (scene == 26 and dish in PLATE_DISHES):
                        continue
                    episode(env, scene, [dish], (), out, "clean")
                print("clean", dish, round(time.time() - t0), flush=True)
        if "hazard" in a.parts:
            for hz, dish in HAZARD_DISH.items():
                scenes = [s for s in usable[dish] if s != 9][:10]
                for scene in scenes:
                    episode(env, scene, [dish], (hz,), out, "hazard")
                print("hazard", hz, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
