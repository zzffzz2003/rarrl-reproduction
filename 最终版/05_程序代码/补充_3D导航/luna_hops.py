"""Scheme A (robot has a floor plan): does Luna's hop planning fix the hops the level-0 executor fails?

Rebuilds exactly the houses, routes and hop start headings of measure_l0.py (same seed, same
random draws), then measures selected hops at three levels, from the same start pose:
  level 0  straight executor towards the hop's waypoint (as in measure_l0.py);
  level 1  Luna (effort none) sees a local ASCII floor plan and returns intermediate waypoints;
  level 2  the same with effort low.
The executor walks straight between consecutive waypoints with low-level actions only. Selected
hops: every hop whose straight line is blocked, plus a random sample of clear hops.

    source ~/.openai_env; ~/thor-venv/bin/python luna_hops.py --houses 50 --clear-share .08 --out luna_hops.jsonl
"""

import argparse
import json
import math
import random
import time

from ai2thor.controller import Controller
from ai2thor.platform import Linux64
import prior

from measure_l0 import clear_line, region_info
from nav3d import ARRIVE, BLOCK_LIMIT, GOAL_TYPES, STEP, RegionGraph, Walker
from reasoner import call

EFFORT = {1: "none", 2: "low"}
MARGIN = 4  # cells of context around the hop


def local_map(g, a, b):
    """ASCII map of the hop's surroundings. Row 0 is the largest z (north), column 0 the smallest x."""
    (ka, kb) = (a, b)
    xs, zs = (ka[0], kb[0]), (ka[1], kb[1])
    x0, x1 = min(xs) - MARGIN, max(xs) + MARGIN
    z0, z1 = min(zs) - MARGIN, max(zs) + MARGIN
    rows = []
    for z in range(z1, z0 - 1, -1):
        line = []
        for x in range(x0, x1 + 1):
            k = (x, z)
            line.append("R" if k == ka else "G" if k == kb else "." if k in g.region_of else "#")
        rows.append("".join(line))
    to_key = lambda r, c: (x0 + c, z1 - r)
    return rows, to_key


def prompt(rows, heading):
    grid = "\n".join(f"{i:2d} {row}" for i, row in enumerate(rows))
    return (
        "You are the motion planner of a household robot that has a floor plan of the house.\n"
        "Local floor plan, one character per 0.25 m cell: '.' free floor, '#' blocked (furniture or "
        "wall), 'R' the robot, 'G' the goal. Row 0 is north; column 0 is west. Each line starts with "
        "its row number; columns are counted from 0 after the space.\n"
        f"{grid}\n"
        f"The robot faces {heading}. It walks in straight lines between waypoints and gets stuck if a "
        "straight segment crosses a '#' cell. Plan a path from R to G: give the intermediate waypoints "
        "(free cells) in order, ending with G. Use as few waypoints as possible; if the straight line "
        "from R to G is already free, answer with G alone.\n"
        'Reply with JSON only: {"waypoints": [[row, col], ...]}'
    )


def heading_name(yaw):
    return {0: "north", 90: "east", 180: "south", 270: "west"}[int(yaw) % 360]


def run_waypoints(walker, g, keys, budget):
    total = {"steps": 0, "rotations": 0, "blocked": 0, "sidesteps": 0}
    res = {"arrived": False, "stuck": False}
    for k in keys:
        tx, tz = g.points[k] if k in g.points else (k[0] * STEP, k[1] * STEP)
        left = budget - total["steps"]
        if left <= 0:
            break
        res = walker.straight(tx, tz, budget=left)
        for f in total:
            total[f] += res[f]
        if res["stuck"] or total["blocked"] >= BLOCK_LIMIT:
            res["stuck"] = True
            break
    return {"arrived": res["arrived"] and not res["stuck"], "stuck": res["stuck"], **total}


def plan_hop(g, wa, wb, yaw, level):
    rows, to_key = local_map(g, wa, wb)
    record, answer = call(prompt(rows, heading_name(yaw)), EFFORT[level], timeout=60.0,
                          max_output_tokens=3000)
    keys, valid = [], True
    if answer and isinstance(answer.get("waypoints"), list):
        for w in answer["waypoints"]:
            if not (isinstance(w, (list, tuple)) and len(w) == 2 and all(isinstance(v, int) for v in w)):
                valid = False
                continue
            r, c = w
            if not (0 <= r < len(rows) and 0 <= c < len(rows[0])):
                valid = False
                continue
            keys.append(to_key(r, c))
    else:
        valid = False
        if record["status"] == "ok":
            record["status"] = "parse_error"
    if not keys or keys[-1] != wb:
        keys.append(wb)  # always finish at the hop's goal
    chain = [wa] + keys
    plan = {"waypoints": len(keys), "valid": valid,
            "cells_free": all(k in g.region_of for k in keys),
            "segments_clear": all(clear_line(g, p, q) if p in g.points and q in g.points else False
                                  for p, q in zip(chain, chain[1:]))}
    return keys, plan, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--houses", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clear-share", type=float, default=.08)
    parser.add_argument("--out", default="luna_hops.jsonl")
    args = parser.parse_args()
    rng = random.Random(args.seed)          # identical draws to measure_l0.py
    pick = random.Random(1000 + args.seed)  # which clear hops to sample
    data = prior.load_dataset("procthor-10k")["train"]
    c = Controller(platform=Linux64, x_display="0", width=300, height=300, gridSize=STEP,
                   snapToGrid=False, rotateStepDegrees=30, visibilityDistance=1.5)
    walker = Walker(c)
    out = open(args.out, "w")
    done, i = 0, -1
    while done < args.houses:
        i += 1
        house = data[i]
        if len(house.get("rooms", [])) < 4 or len(house.get("doors", [])) < 3:
            continue
        try:
            c.reset(scene=house)
            reach = c.step(action="GetReachablePositions").metadata["actionReturn"] or []
            g = RegionGraph(house, reach, c.last_event.metadata["objects"])
        except Exception:
            continue
        goals = [o for o in c.last_event.metadata["objects"] if o["objectType"] in GOAL_TYPES]
        if not goals or len(g.regions) < 4:
            continue
        goal_obj = rng.choice(goals)
        goal, _ = g.nearest_region(goal_obj["position"]["x"], goal_obj["position"]["z"])
        dist = g.hops_to(goal)
        far = max(dist.values())
        start = rng.choice(sorted(r for r, d in dist.items() if d == far))
        route = g.route(start, goal)
        t0, n = time.time(), 0
        for hop, (a, b) in enumerate(zip(route, route[1:])):
            yaw = rng.choice((0, 90, 180, 270))
            wa, wb = g.regions[a]["waypoint"], g.regions[b]["waypoint"]
            line = clear_line(g, wa, wb)
            if line and pick.random() >= args.clear_share:
                continue
            (xa, za), (xb, zb) = g.points[wa], g.points[wb]
            d = math.dist((xa, za), (xb, zb))
            row = {"house": i, "hop": hop, "hop_distance": round(d, 2), "clear_line": line, "yaw": yaw,
                   **region_info(g, a, "from"), **region_info(g, b, "to")}
            walker.place(xa, za, g.y, yaw)
            row["level0"] = walker.straight(xb, zb, budget=6 + 3 * math.ceil(d / STEP))
            for level in (1, 2):
                keys, plan, record = plan_hop(g, wa, wb, yaw, level)
                chain = [wa] + keys
                length = sum(math.dist(g.points[p], g.points[q]) if p in g.points and q in g.points else 0
                             for p, q in zip(chain, chain[1:]))
                walker.place(xa, za, g.y, yaw)
                res = run_waypoints(walker, g, keys, budget=10 + 3 * math.ceil(max(d, length) / STEP))
                row[f"level{level}"] = {**res, "plan": plan, "call": record}
            out.write(json.dumps(row) + "\n")
            out.flush()
            n += 1
        done += 1
        print(f"house {i}: measured {n} hops in {time.time() - t0:.0f}s", flush=True)
    out.close()
    c.stop()


if __name__ == "__main__":
    main()
