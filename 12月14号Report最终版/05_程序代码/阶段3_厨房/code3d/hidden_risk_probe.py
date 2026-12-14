"""Can AI2-THOR kitchens give risk that is hidden and varies naturally? Probe over randomized layouts.

Every layout comes from AI2-THOR's own InitialRandomSpawn (seed 0 = the scene's default layout); no
outcome is injected. For each (kitchen, seed):

  A. layout  - where every recipe object ended up, whether it is hidden inside a closed container,
               every openable container, and how full each table / counter is. Search strategies
               (nearest-first vs. "where this type usually is" vs. oracle) are scored offline from this.
  B. egg     - the egg flow executed for real: a level-0 searcher opens the nearest closed container
               until the egg is visible, picks it up (no force), then the egg is put down three ways
               (table + physics, nearest bowl + physics, table stationary). Records what happened.

    ~/thor-venv/bin/python hidden_risk_probe.py --scenes 1 2 --seeds 0 1 --out smoke.jsonl
"""

import argparse
import json
import math
import os
import time

from probe_physics import Probe

TARGETS = ("Egg", "Apple", "Tomato", "Potato", "Bread", "Lettuce", "Mug", "Bowl", "Plate", "Cup",
           "Knife", "ButterKnife", "Fork", "Spoon", "Pan", "Pot", "SaltShaker", "PepperShaker",
           "DishSponge", "Kettle", "Spatula", "Ladle")
SURFACES = ("DiningTable", "CounterTop", "SideTable", "CoffeeTable", "Shelf", "Stool", "Chair")
PLACE_MODES = ("table_physics", "bowl_physics", "table_stationary")


def xyz(o):
    q = o["position"]
    return [round(q["x"], 3), round(q["y"], 3), round(q["z"], 3)]


def spawn(p, scene, seed):
    p.c.reset(scene=f"FloorPlan{scene}")
    ok = True
    if seed:
        ok = p.step(action="InitialRandomSpawn", randomSeed=seed, forceVisible=False,
                    numPlacementAttempts=5, placeStationary=True)
    p.settle(30)
    return ok


def is_closed(o):
    return bool(o and o.get("openable") and not o.get("isOpen"))


def hidden_by(p, o):
    return [x for x in o.get("parentReceptacles") or [] if is_closed(p.get(x))]


def layout(p):
    by = {o["objectId"]: o for o in p.objs}
    agent = p.c.last_event.metadata["agent"]["position"]
    containers = [{"id": o["objectId"], "type": o["objectType"], "pos": xyz(o), "open": o.get("isOpen"),
                   "n_inside": len(o.get("receptacleObjectIds") or [])}
                  for o in p.objs if o.get("receptacle") and o.get("openable")]
    targets = []
    for o in p.objs:
        if o["objectType"] not in TARGETS:
            continue
        parents = o.get("parentReceptacles") or []
        targets.append({"id": o["objectId"], "type": o["objectType"], "pos": xyz(o),
                        "parents": [x.split("|")[0] for x in parents], "parent_ids": parents,
                        "hidden_in": [x for x in parents if is_closed(by.get(x))],
                        "material": o.get("salientMaterials"), "breakable": o.get("breakable"),
                        "fell_through": o["position"]["y"] < -0.5})
    surfaces = [{"id": o["objectId"], "type": o["objectType"], "pos": xyz(o),
                 "n_items": len(o.get("receptacleObjectIds") or []),
                 "items": [x.split("|")[0] for x in o.get("receptacleObjectIds") or []]}
                for o in p.objs if o["objectType"] in SURFACES]
    return {"agent": [round(agent["x"], 3), round(agent["y"], 3), round(agent["z"], 3)],
            "containers": containers, "targets": targets, "surfaces": surfaces,
            "n_fell_through": sum(o["position"]["y"] < -0.5 for o in p.objs)}


def agent_xz(p):
    a = p.c.last_event.metadata["agent"]["position"]
    return a["x"], a["z"]


def naive_search(p, otype, max_opens=40):
    """Level-0 search: while no instance of otype is outside closed containers, open the nearest
    closed container (greedy from the agent's current position). Returns (object, n_opens, log)."""
    opens, log = 0, []
    while True:
        free = [o for o in p.objs if o["objectType"] == otype and not hidden_by(p, o)]
        if free:
            ax, az = agent_xz(p)
            return min(free, key=lambda o: math.dist((ax, az), (o["position"]["x"], o["position"]["z"]))), opens, log
        closed = [o for o in p.objs if o.get("receptacle") and is_closed(o)]
        if not closed or opens >= max_opens:
            return None, opens, log
        ax, az = agent_xz(p)
        c = min(closed, key=lambda o: math.dist((ax, az), (o["position"]["x"], o["position"]["z"])))
        reached = p.go(c["objectId"])
        ok = p.step(action="OpenObject", objectId=c["objectId"])
        forced = False
        if not ok:
            forced = p.step(action="OpenObject", objectId=c["objectId"], forceAction=True)
        if not (ok or forced):
            # Cannot be opened at all: treat as searched so the loop terminates.
            p.step(action="OpenObject", objectId=c["objectId"], forceAction=True, openness=1.0)
        opens += 1
        log.append({"type": c["objectType"], "reached": reached, "ok": ok, "forced": forced})
        if is_closed(p.get(c["objectId"])):
            return None, opens, log + [{"stuck": c["objectType"]}]


def table_of(p):
    return p.first("DiningTable") or p.first("CounterTop")


def put_down(p, mode):
    t = table_of(p)
    before = {o["objectId"]: (o["position"], o.get("isBroken")) for o in p.objs}
    bowls = [o for o in p.objs if o["objectType"] == "Bowl"]
    ax, az = agent_xz(p)
    bowl = min(bowls, key=lambda o: math.dist((ax, az), (o["position"]["x"], o["position"]["z"])), default=None)
    dest = bowl if mode == "bowl_physics" else t
    if dest is None:
        return {"mode": mode, "skip": "no bowl"}
    reached = p.go(dest["objectId"])
    ok = p.step(action="PutObject", objectId=dest["objectId"], placeStationary=(mode == "table_stationary"))
    err = "" if ok else p.log[-1]["error"][:90]
    p.settle(60)
    eggs = [o for o in p.objs if o["objectType"].startswith("Egg")]
    whole = next((o for o in eggs if o["objectType"] == "Egg"), None)
    on = [x.split("|")[0] for x in (whole.get("parentReceptacles") or [])] if whole else []
    knocked = [o["objectType"] for o in p.objs if o["objectId"] in before and not o["objectType"].startswith("Egg")
               and o.get("pickupable") and abs(o["position"]["y"] - before[o["objectId"]][0]["y"]) > .05]
    newly_broken = [o["objectType"] for o in p.objs if o.get("isBroken") and o["objectId"] in before
                    and not before[o["objectId"]][1] and not o["objectType"].startswith("Egg")]
    return {"mode": mode, "dest": dest["objectType"], "reached": reached, "place_ok": ok, "place_error": err,
            "still_held": bool(whole and whole.get("isPickedUp")),
            "egg_cracked": any(o["objectType"] == "EggCracked" for o in eggs) or bool(whole and whole.get("isBroken")),
            "egg_on": on, "egg_on_floor": "Floor" in on,
            "fell_through": bool(whole and whole["position"]["y"] < -0.5),
            "bowl_on_table": bool(bowl and t and t["objectId"] in (bowl.get("parentReceptacles") or [])),
            "knocked": knocked, "newly_broken": newly_broken}


def egg_flow(p, scene, seed):
    out = {"place": []}
    for i, mode in enumerate(PLACE_MODES):
        spawn(p, scene, seed)
        p.log = []
        t0 = time.time()
        if i == 0:
            egg, opens, log = naive_search(p, "Egg")
            out.update(naive_opens=opens, open_log=log, search_found=egg is not None)
        else:  # placement only: go straight for the egg
            egg = next((o for o in p.objs if o["objectType"] == "Egg"), None)
            if egg is not None:
                p.open_parent(egg)
                egg = p.get(egg["objectId"])
        if egg is None:
            out["place"].append({"mode": mode, "skip": "egg not found"})
            continue
        reached = p.go(egg["objectId"])
        normal = p.step(action="PickupObject", objectId=egg["objectId"])
        forced = False if normal else p.step(action="PickupObject", objectId=egg["objectId"], forceAction=True)
        if i == 0:
            out.update(pick_reached=reached, pick_normal=normal, pick_forced=forced,
                       pick_error="" if normal else (p.log[-2]["error"][:90] if len(p.log) > 1 else ""))
        if not (normal or forced):
            out["place"].append({"mode": mode, "skip": "pickup failed"})
            continue
        if any(o["objectType"] == "EggCracked" for o in p.objs):
            out["place"].append({"mode": mode, "skip": "egg cracked on pickup"})
            continue
        r = put_down(p, mode)
        r["sec"] = round(time.time() - t0, 1)
        out["place"].append(r)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", type=int, default=[s for s in range(1, 31) if s != 8])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(0, 10)))
    parser.add_argument("--no-egg", action="store_true", help="layout only (part A)")
    parser.add_argument("--out", default="hidden_risk.jsonl")
    args = parser.parse_args()
    with open(args.out + ".pid", "w") as f:
        f.write(str(os.getpid()))
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["scene"], r["seed"]))
    p = Probe()
    with open(args.out, "a") as f:
        for scene in args.scenes:
            for seed in args.seeds:
                if (scene, seed) in done:
                    continue
                t0 = time.time()
                row = {"scene": scene, "seed": seed}
                try:
                    row["spawn_ok"] = spawn(p, scene, seed)
                    row["layout"] = layout(p)
                    if not args.no_egg:
                        row["egg"] = egg_flow(p, scene, seed)
                except Exception as exc:
                    row["exception"] = f"{type(exc).__name__}: {exc}"[:300]
                row["sec"] = round(time.time() - t0, 1)
                f.write(json.dumps(row, default=str) + "\n")
                f.flush()
                egg = row.get("egg", {})
                print(scene, seed, row["sec"], "opens", egg.get("naive_opens"),
                      [(q.get("mode"), q.get("egg_on"), q.get("skip")) for q in egg.get("place", [])], flush=True)
    p.c.stop()


if __name__ == "__main__":
    main()
