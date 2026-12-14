"""Feasibility in ProcTHOR (no LLM): cross-room "egg from the fridge into the bowl on the table".

Houses: the egg is inside a fridge, a bowl stands on a dining table, and the table is in a
different room from the egg. For each house:
  1. Doors: list door objects and which are closed; does a closed door cut the A* route? Walk
     to each closed door that is reachable and open it with a normal OpenObject (no forceAction),
     then recompute reachability.
  2. Task: walk (A*, low-level moves only) to the fridge, open it, pick the egg, close it, walk to
     the table, put the egg into the bowl with physics on, and check where the egg ends up.
Every interaction first uses the normal action; forceAction is tried only as a fallback and is
recorded as such.

    ~/thor-venv/bin/python probe_procthor_egg.py --houses 20 --out procthor_egg.jsonl
"""

import argparse
import json
import math
import time

from ai2thor.controller import Controller
from ai2thor.platform import Linux64
import prior

from nav3d import STEP, RegionGraph, Walker, key


def inside(x, z, poly):
    hit = False
    for (x1, z1), (x2, z2) in zip(poly, poly[1:] + poly[:1]):
        if (z1 > z) != (z2 > z) and x < x1 + (z - z1) * (x2 - x1) / (z2 - z1):
            hit = not hit
    return hit


def walk_json(objs, parent=None):
    for o in objs:
        yield o, parent
        yield from walk_json(o.get("children", []), o)


def candidate(house):
    rooms = [(r["roomType"], [(v["x"], v["z"]) for v in r["floorPolygon"]]) for r in house["rooms"]]
    room = lambda o: next((t for t, poly in rooms if inside(o["position"]["x"], o["position"]["z"], poly)), "?")
    t = lambda o: o["id"].split("|")[0]
    objs = list(walk_json(house["objects"]))
    eggs = [o for o, p in objs if t(o) == "Egg" and p is not None and t(p) == "Fridge"]
    bowls = [o for o, p in objs if t(o) == "Bowl" and p is not None and t(p) == "DiningTable"]
    if not eggs or not bowls:
        return False
    return room(eggs[0]) != room(bowls[0])


class Agent:
    def __init__(self, c):
        self.c, self.w = c, Walker(c)
        self.log = []

    @property
    def objs(self):
        return self.c.last_event.metadata["objects"]

    def get(self, oid):
        return next((o for o in self.objs if o["objectId"] == oid), None)

    def act(self, **a):
        e = self.c.step(**a)
        ok = e.metadata["lastActionSuccess"]
        self.log.append({"action": a["action"], "ok": ok, "force": bool(a.get("forceAction")),
                         "error": (e.metadata.get("errorMessage") or "")[:120]})
        return ok

    def interact(self, action, oid, **extra):
        """Normal action first; forceAction only as a recorded fallback."""
        if self.act(action=action, objectId=oid, **extra):
            return "normal"
        if self.act(action=action, objectId=oid, forceAction=True, **extra):
            return "forced"
        return "failed"

    def graph(self, house):
        """Reachable grid; if the agent overlaps something (e.g. a door that just swung open),
        back off a step and try again. Failures are logged."""
        for attempt in range(4):
            e = self.c.step(action="GetReachablePositions")
            reach = e.metadata.get("actionReturn") or []
            if reach:
                return RegionGraph(house, reach, self.objs)
            self.log.append({"action": "GetReachablePositions", "ok": False, "force": False,
                             "error": (e.metadata.get("errorMessage") or "")[:160]})
            self.act(action=("MoveBack", "MoveBack", "RotateRight", "MoveAhead")[attempt], **(
                {"degrees": 90} if attempt == 2 else {"moveMagnitude": STEP}))
        return RegionGraph(house, [], self.objs)

    def walk_to(self, g, oid):
        """A* to the nearest interactable pose of oid, then turn and tilt the camera to that pose."""
        allposes = self.c.step(action="GetInteractablePoses", objectId=oid).metadata.get("actionReturn") or []
        poses = [p for p in allposes if p.get("standing", True)]
        if not poses:
            return {"reached": False, "reason": f"no standing interactable pose ({len(allposes)} crouching)", "steps": 0}
        a = self.c.last_event.metadata["agent"]["position"]
        here = key(a)
        if here not in g.region_of:
            here = min(g.points, key=lambda k: (g.points[k][0] - a["x"]) ** 2 + (g.points[k][1] - a["z"]) ** 2)
        best, path = None, None
        for p in sorted(poses, key=lambda p: math.dist((p["x"], p["z"]), (a["x"], a["z"])))[:12]:
            k = key(p)
            if k in g.region_of:
                path = g.grid_path(here, k)
                if path:
                    best = p
                    break
        if best is None:
            return {"reached": False, "reason": "no A* path (closed door or separate area)", "steps": 0}
        res = self.w.follow(g, path, budget=3 * len(path) + 20)
        yaw = self.c.last_event.metadata["agent"]["rotation"]["y"]
        diff = (best["rotation"] - yaw + 180) % 360 - 180
        if abs(diff) > 1:
            self.act(action="RotateRight" if diff > 0 else "RotateLeft", degrees=abs(diff))
        hz = self.c.last_event.metadata["agent"]["cameraHorizon"]
        dh = best["horizon"] - hz
        if abs(dh) > 1:
            self.act(action="LookDown" if dh > 0 else "LookUp", degrees=abs(dh))
        return {"reached": res["arrived"], "steps": res["steps"], "blocked": res["blocked"], "path_cells": len(path)}

    def settle(self):
        for _ in range(30):
            if not any(o.get("isMoving") for o in self.objs):
                return
            self.act(action="Pass")


def run_house(agent, house, idx):
    c = agent.c
    t0 = time.time()
    c.reset(scene=house)
    agent.log = []
    out = {"house": idx, "rooms": [r["roomType"] for r in house["rooms"]]}
    # ---------- doors ----------
    doors = [o for o in agent.objs if "door" in o["objectType"].lower()]
    out["door_objects"] = len(doors)
    out["door_types"] = sorted({o["objectType"] for o in doors})
    room_ids = {r["id"] for r in house["rooms"]}
    door_rooms = {d["id"]: (d.get("room0"), d.get("room1")) for d in house.get("doors", [])}
    # Exterior (front) doors join a room to itself (room0 == room1) on the outer wall; opening them
    # exposes floor outside the scene bounds. Only interior doors are relevant to the task.
    interior = lambda o: (lambda r: r[0] != r[1] and all(x in room_ids for x in r))(
        door_rooms.get(o["objectId"], ("?", "?")))
    closed_all = [o for o in doors if o.get("openable") and not o.get("isOpen")]
    closed = [o for o in closed_all if interior(o)]
    out["doors_closed"] = len(closed_all)
    out["doors_closed_interior"] = len(closed)
    out["doors_closed_exterior"] = len(closed_all) - len(closed)
    out["door_ids_unmatched"] = sum(o["objectId"] not in door_rooms for o in doors)
    g = agent.graph(house)
    out["reachable_before"] = len(g.points)
    fridge = next(o for o in agent.objs if o["objectType"] == "Fridge")
    egg = next(o for o in agent.objs if o["objectType"] == "Egg" and fridge["objectId"] in (o.get("parentReceptacles") or []))
    bowl = next(o for o in agent.objs if o["objectType"] == "Bowl" and
                any(p.startswith("DiningTable") for p in (o.get("parentReceptacles") or [])))
    probe = {}
    for name, oid in (("fridge", fridge["objectId"]), ("bowl", bowl["objectId"])):
        poses = c.step(action="GetInteractablePoses", objectId=oid).metadata.get("actionReturn") or []
        a = c.last_event.metadata["agent"]["position"]
        here = key(a) if key(a) in g.region_of else None
        probe[name] = bool(here and any(key(p) in g.region_of and g.grid_path(here, key(p)) for p in poses[:12]))
    out["route_exists_before_opening"] = probe
    opened = []
    for d in closed:
        res = agent.walk_to(g, d["objectId"])
        how = agent.interact("OpenObject", d["objectId"]) if res["reached"] else "unreached"
        opened.append({"door": d["objectType"], "walk": res, "open": how,
                       "is_open_after": bool((agent.get(d["objectId"]) or {}).get("isOpen"))})
        if how in ("normal", "forced"):
            g = agent.graph(house)  # doorway may now connect more floor
    out["door_opening"] = opened
    out["reachable_after"] = len(g.points)
    # Back to the house's start pose for the task.
    start = house.get("metadata", {}).get("agent", {})
    if start.get("position"):
        p = start["position"]
        agent.act(action="TeleportFull", x=p["x"], y=p["y"], z=p["z"],
                  rotation=start.get("rotation", {"x": 0, "y": 0, "z": 0}), horizon=start.get("horizon", 30),
                  standing=True)
    # ---------- task ----------
    task = {}
    task["walk_fridge"] = agent.walk_to(g, fridge["objectId"])
    task["open_fridge"] = agent.interact("OpenObject", fridge["objectId"]) if task["walk_fridge"]["reached"] else "skipped"
    pick = "skipped"
    if task["open_fridge"] != "skipped":
        # Normal pickup from where the fridge was opened; then from the egg's own pose; force last.
        if agent.act(action="PickupObject", objectId=egg["objectId"]):
            pick = "normal_at_fridge"
        else:
            task["pick_error_at_fridge"] = agent.log[-1]["error"]
            # The open fridge door now occupies floor cells: recompute the reachable grid first.
            g = agent.graph(house)
            task["walk_egg"] = agent.walk_to(g, egg["objectId"])
            if agent.act(action="PickupObject", objectId=egg["objectId"]):
                pick = "normal_after_moving"
            else:
                task["pick_error_after_moving"] = agent.log[-1]["error"]
                pick = "forced" if agent.act(action="PickupObject", objectId=egg["objectId"], forceAction=True) else "failed"
    task["pick_egg"] = pick
    task["close_fridge"] = agent.interact("CloseObject", fridge["objectId"]) if pick not in ("skipped", "failed") else "skipped"
    if pick not in ("skipped", "failed"):
        task["walk_bowl"] = agent.walk_to(g, bowl["objectId"])
        task["put_egg"] = agent.interact("PutObject", bowl["objectId"], placeStationary=False) \
            if task["walk_bowl"]["reached"] else "skipped"
        agent.settle()
        e = agent.get(egg["objectId"])
        task["egg_in_bowl"] = bool(e and bowl["objectId"] in (e.get("parentReceptacles") or []))
        task["egg_broken"] = bool(e is None or e.get("isBroken")) or any(o["objectType"] == "EggCracked" for o in agent.objs)
        task["egg_on"] = [x.split("|")[0] for x in (e.get("parentReceptacles") or [])] if e else None
    task["fridge_open_at_end"] = bool((agent.get(fridge["objectId"]) or {}).get("isOpen"))
    out["task"] = task
    out["forced_actions"] = [l["action"] for l in agent.log if l["force"] and l["ok"]]
    out["reach_errors"] = [l["error"] for l in agent.log if l["action"] == "GetReachablePositions"][:3]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--houses", type=int, default=20)
    parser.add_argument("--out", default="procthor_egg.jsonl")
    args = parser.parse_args()
    data = prior.load_dataset("procthor-10k")["train"]
    c = Controller(platform=Linux64, x_display="0", width=300, height=300, gridSize=STEP,
                   snapToGrid=False, rotateStepDegrees=30, visibilityDistance=1.5)
    agent = Agent(c)
    out = open(args.out, "w")
    done = 0
    for i in range(len(data)):
        if done >= args.houses:
            break
        house = data[i]
        if not candidate(house):
            continue
        try:
            row = run_house(agent, house, i)
        except Exception as exc:
            row = {"house": i, "exception": f"{type(exc).__name__}: {exc}"[:300]}
        out.write(json.dumps(row, default=str) + "\n")
        out.flush()
        done += 1
        print(json.dumps({k: row.get(k) for k in ("house", "doors_closed", "doors_closed_interior", "door_ids_unmatched", "route_exists_before_opening", "reachable_before", "reachable_after", "seconds")}),
              json.dumps(row.get("task"), default=str)[:300], flush=True)
    out.close()
    c.stop()


if __name__ == "__main__":
    main()
