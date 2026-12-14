"""Level-0 measurement in ProcTHOR houses (no LLM): what fails, where, how often.

For each house: build the region graph, pick a goal object, start from the region farthest from
it, take the shortest region route. Then every hop of the route is measured on its own (teleport
to the hop's start waypoint with a random heading, then walk with low-level actions only):
  * straight executor (level 0), and
  * grid shortest-path executor (reference for a well planned hop).
At every decision point we also record whether the greedy straight-line region choice is on a
shortest route.

    ~/thor-venv/bin/python measure_l0.py --houses 50 --out l0.jsonl
"""

import argparse
import json
import math
import random
import time

from ai2thor.controller import Controller
from ai2thor.platform import Linux64
import prior

from nav3d import GOAL_TYPES, STEP, RegionGraph, Walker, key


def clear_line(graph, a, b):
    (x0, z0), (x1, z1) = graph.points[a], graph.points[b]
    n = max(2, int(math.dist((x0, z0), (x1, z1)) / (STEP / 2)))
    for i in range(n + 1):
        t = i / n
        k = (round((x0 + t * (x1 - x0)) / STEP), round((z0 + t * (z1 - z0)) / STEP))
        if k not in graph.region_of:
            return False
    return True


def region_info(g, i, prefix):
    r = g.regions[i]
    return {f"{prefix}_kind": r["kind"], f"{prefix}_room": r["room_type"], f"{prefix}_degree": r["degree"],
            f"{prefix}_openness": round(r["openness"], 3), f"{prefix}_furniture": r["furniture_near"],
            f"{prefix}_area": round(r["area"], 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--houses", type=int, default=50)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="l0.jsonl")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    data = prior.load_dataset("procthor-10k")["train"]
    c = Controller(platform=Linux64, x_display="0", width=300, height=300, gridSize=STEP,
                   snapToGrid=False, rotateStepDegrees=30, visibilityDistance=1.5)
    walker = Walker(c)
    out = open(args.out, "w")
    done = 0
    i = args.start - 1
    while done < args.houses:
        i += 1
        house = data[i]
        if len(house.get("rooms", [])) < 4 or len(house.get("doors", [])) < 3:
            continue
        t0 = time.time()
        try:
            c.reset(scene=house)
            reach = c.step(action="GetReachablePositions").metadata["actionReturn"] or []
            g = RegionGraph(house, reach, c.last_event.metadata["objects"])
        except Exception as exc:
            out.write(json.dumps({"house": i, "error": f"{type(exc).__name__}: {exc}"[:200]}) + "\n")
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
        # Greedy region choice along the true route, and a full greedy walk on the graph.
        decisions = []
        for here in route[:-1]:
            nxt = g.greedy_next(here, goal)
            decisions.append({"degree": g.regions[here]["degree"], "kind": g.regions[here]["kind"],
                              "greedy_correct": dist.get(nxt, 99) == dist[here] - 1})
        here, seen, steps = start, {start}, 0
        while here != goal and steps < 3 * len(route):
            here = g.greedy_next(here, goal)
            steps += 1
            if here in seen:
                break
            seen.add(here)
        house_row = {"house": i, "rooms": [r.get("roomType") for r in house["rooms"]],
                     "doors": len(house["doors"]), "regions": len(g.regions),
                     "door_regions": sum(r["kind"] == "door" for r in g.regions),
                     "junctions": sum(r["degree"] >= 3 for r in g.regions),
                     "goal": goal_obj["objectType"], "route_hops": len(route) - 1,
                     "greedy_graph_success": here == goal, "decisions": decisions}
        hops = []
        for a, b in zip(route, route[1:]):
            wa, wb = g.regions[a]["waypoint"], g.regions[b]["waypoint"]
            (xa, za), (xb, zb) = g.points[wa], g.points[wb]
            d = math.dist((xa, za), (xb, zb))
            row = {"house": i, "hop_distance": round(d, 2), "clear_line": clear_line(g, wa, wb),
                   **region_info(g, a, "from"), **region_info(g, b, "to")}
            yaw = rng.choice((0, 90, 180, 270))
            for mode in ("straight", "astar"):
                walker.place(xa, za, g.y, yaw)
                if mode == "straight":
                    res = walker.straight(xb, zb, budget=6 + 3 * math.ceil(d / STEP))
                else:
                    path = g.grid_path(wa, wb)
                    res = walker.follow(g, path, budget=3 * len(path) + 10) if path else {"arrived": False, "stuck": False, "steps": 0}
                x, z, _ = walker.pose()
                ended, _ = g.nearest_region(x, z)
                row[mode] = {**res, "ended_in_target": ended == b}
            hops.append(row)
        house_row["seconds"] = round(time.time() - t0, 1)
        out.write(json.dumps({**house_row, "hops": hops}) + "\n")
        out.flush()
        done += 1
        s_ok = sum(h["straight"]["arrived"] for h in hops)
        a_ok = sum(h["astar"]["arrived"] for h in hops)
        print(f"house {i}: regions {len(g.regions)} route {len(route) - 1} straight {s_ok}/{len(hops)} "
              f"astar {a_ok}/{len(hops)} greedy_graph {here == goal} {house_row['seconds']}s", flush=True)
    out.close()
    c.stop()


if __name__ == "__main__":
    main()
