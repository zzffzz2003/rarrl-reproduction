"""Feasibility checks for the redesigned scheduler scenarios (AI2-THOR 5.0.0, default kitchens).

  dup      : can we get several mugs in one kitchen (numDuplicatesOfType), keep everything else at its
             default pose, and move a duplicate to a chosen counter spot (PlaceObjectAtPoint)?
  dirty    : DirtyObject on Pan / Mug; does a dirty mug still fill with coffee, a dirty pan still cook?
  toaster  : toaster already holding a bread slice - can a second slice go in?
  spawn    : can a new asset (e.g. a plastic bowl) be added to an iTHOR kitchen (SpawnAsset / CreateObject)?
  clutter  : fill a counter with objects; does PutObject(plate) fail from every pose (real), or only some?

    ~/thor-venv/bin/python feasibility_probe.py --scenes 1 2 3 4 5 --out feas.json
"""

import argparse
import json
import traceback

from probe_physics import Probe


def count(p, t):
    return sum(o["objectType"] == t for o in p.objs)


def default_poses(p):
    return [{"objectName": o["name"], "position": o["position"], "rotation": o["rotation"]}
            for o in p.objs if o.get("pickupable") or o.get("moveable")]


def t_dup(p, scene):
    p.c.reset(scene=f"FloorPlan{scene}")
    base = count(p, "Mug")
    poses = default_poses(p)
    ok_spawn = p.step(action="InitialRandomSpawn", randomSeed=1, forceVisible=True, numPlacementAttempts=5,
                      placeStationary=True, numDuplicatesOfType=[{"objectType": "Mug", "count": 3}])
    after = count(p, "Mug")
    names_default = {q["objectName"] for q in poses}
    dups = [o for o in p.objs if o["objectType"] == "Mug" and o["name"] not in names_default]
    # restore every default object, keep duplicates where they are
    keep = poses + [{"objectName": o["name"], "position": o["position"], "rotation": o["rotation"]} for o in dups]
    ok_restore = p.step(action="SetObjectPoses", objectPoses=keep)
    err_restore = "" if ok_restore else p.log[-1]["error"]
    p.settle()
    moved_back = 0
    by_name = {o["name"]: o for o in p.objs}
    for q in poses:
        o = by_name.get(q["objectName"])
        if o and abs(o["position"]["x"] - q["position"]["x"]) < .02 and abs(o["position"]["z"] - q["position"]["z"]) < .02:
            moved_back += 1
    # move one duplicate onto a counter near the sink
    sink = p.first("SinkBasin") or p.first("Sink")
    counters = [o for o in p.objs if o["objectType"] == "CounterTop"]
    placed = None
    if dups and sink and counters:
        e = p.c.step(action="GetSpawnCoordinatesAboveReceptacle", objectId=counters[0]["objectId"], anywhere=True)
        pts = e.metadata.get("actionReturn") or []
        pts.sort(key=lambda q: (q["x"] - sink["position"]["x"]) ** 2 + (q["z"] - sink["position"]["z"]) ** 2)
        dup_id = next(o["objectId"] for o in p.objs if o["name"] == dups[0]["name"])
        for q in pts[:20]:
            if p.step(action="PlaceObjectAtPoint", objectId=dup_id, position=q):
                placed = {"ok": True, "dist_to_sink": round(((q["x"] - sink["position"]["x"]) ** 2 +
                                                              (q["z"] - sink["position"]["z"]) ** 2) ** .5, 2)}
                break
        placed = placed or {"ok": False, "n_points": len(pts), "error": p.log[-1]["error"] if p.log else ""}
    return {"mugs_before": base, "spawn_ok": ok_spawn, "mugs_after": after, "duplicates": len(dups),
            "restore_ok": ok_restore, "restore_error": err_restore[:120],
            "default_objects_back_in_place": f"{moved_back}/{len(poses)}", "place_dup_near_sink": placed}


def t_dirty(p, scene):
    p.c.reset(scene=f"FloorPlan{scene}")
    out = {}
    for t in ("Mug", "Pan", "Plate", "Bowl"):
        o = p.first(t)
        ok = p.step(action="DirtyObject", objectId=o["objectId"], forceAction=True) if o else None
        out[f"dirty_{t}"] = {"ok": ok, "isDirty": (p.get(o["objectId"]) or {}).get("isDirty") if o else None}
    # dirty mug on coffee machine
    mug = p.pick("Mug")
    cm = p.first("CoffeeMachine")
    if mug and cm:
        p.go(cm["objectId"])
        put = p.step(action="PutObject", objectId=cm["objectId"], forceAction=True)
        p.step(action="ToggleObjectOn", objectId=cm["objectId"], forceAction=True)
        for _ in range(5):
            p.step(action="Pass")
        m = p.get(mug)
        out["dirty_mug_coffee"] = {"put": put, "filled": m.get("isFilledWithLiquid"), "liquid": m.get("fillLiquid"),
                                   "still_dirty": m.get("isDirty")}
        p.step(action="ToggleObjectOff", objectId=cm["objectId"], forceAction=True)
    # dirty pan on a burner with a cracked egg
    p.c.reset(scene=f"FloorPlan{scene}")
    pan = p.first("Pan")
    p.step(action="DirtyObject", objectId=pan["objectId"], forceAction=True)
    burner = p.first("StoveBurner")
    pan_id = p.pick("Pan")
    if pan_id and burner:
        p.go(burner["objectId"])
        p.step(action="PutObject", objectId=burner["objectId"], forceAction=True)
        egg = p.pick("Egg")
        if egg:
            p.go(pan_id)
            p.step(action="PutObject", objectId=pan_id, forceAction=True)
            p.step(action="BreakObject", objectId=egg, forceAction=True)
        knob = next((o for o in p.objs if o["objectType"] == "StoveKnob"
                     and burner["objectId"] in (o.get("controlledObjects") or [])), None)
        if knob:
            p.step(action="ToggleObjectOn", objectId=knob["objectId"], forceAction=True)
            for _ in range(10):
                p.step(action="Pass")
        cracked = next((o for o in p.objs if o["objectType"] == "EggCracked"), None)
        out["dirty_pan_cook"] = {"knob": bool(knob), "egg_cracked_exists": bool(cracked),
                                 "cooked": cracked.get("isCooked") if cracked else None,
                                 "pan_dirty": (p.get(pan_id) or {}).get("isDirty")}
    return out


def t_toaster(p, scene):
    p.c.reset(scene=f"FloorPlan{scene}")
    toaster = p.first("Toaster")
    bread = p.first("Bread")
    knife = p.pick("Knife")
    if not (toaster and bread):
        return {"skip": "no toaster/bread"}
    p.go(bread["objectId"])
    p.step(action="SliceObject", objectId=bread["objectId"], forceAction=True)
    if knife:
        p.step(action="DropHandObject", forceAction=True)
    res = []
    slices = [o["objectId"] for o in p.objs if o["objectType"] == "BreadSliced"][:3]
    for sid in slices:
        p.go(sid)
        got = p.step(action="PickupObject", objectId=sid, forceAction=True)
        p.go(toaster["objectId"])
        put = p.step(action="PutObject", objectId=toaster["objectId"])
        res.append({"picked": got, "put_ok": put, "error": "" if put else p.log[-1]["error"][:100],
                    "toaster_contains": len((p.get(toaster["objectId"]) or {}).get("receptacleObjectIds") or [])})
        if not put:
            p.step(action="DropHandObject", forceAction=True)
    return {"slices": res}


def t_spawn(p, scene):
    p.c.reset(scene=f"FloorPlan{scene}")
    out = {}
    for action, kw in (("SpawnAsset", {"assetId": "Bowl_3", "generatedId": "Bowl|new|1"}),
                       ("CreateObject", {"objectType": "Bowl", "randomizeObjectAppearance": False})):
        ok = p.step(action=action, **kw)
        out[action] = {"ok": ok, "error": "" if ok else p.log[-1]["error"][:140], "bowls": count(p, "Bowl")}
    new = [o for o in p.objs if o["objectType"] == "Bowl"]
    out["bowl_materials"] = [o.get("salientMaterials") for o in new]
    return out


def t_clutter(p, scene):
    p.c.reset(scene=f"FloorPlan{scene}")
    plate = p.first("Plate")
    if plate is None:
        return {"skip": "no plate"}
    counters = sorted([o for o in p.objs if o["objectType"] == "CounterTop"],
                      key=lambda o: o["axisAlignedBoundingBox"]["size"]["x"] * o["axisAlignedBoundingBox"]["size"]["z"])
    target = counters[0]
    # crowd the smallest counter with small objects (stationary placement)
    movers = [o for o in p.objs if o.get("pickupable") and o["objectType"] not in ("Plate",)
              and target["objectId"] not in (o.get("parentReceptacles") or [])][:12]
    crowd = 0
    for o in movers:
        if p.pick(o["objectType"]):
            p.go(target["objectId"])
            if p.step(action="PutObject", objectId=target["objectId"], placeStationary=True):
                crowd += 1
            else:
                p.step(action="DropHandObject", forceAction=True)
    n_items = len((p.get(target["objectId"]) or {}).get("receptacleObjectIds") or [])
    p.pick("Plate")
    e = p.c.step(action="GetInteractablePoses", objectId=target["objectId"])
    poses = e.metadata.get("actionReturn") or []
    ok_poses = tried = 0
    for q in poses[:25]:
        if not p.step(action="TeleportFull", x=q["x"], y=q["y"], z=q["z"], rotation={"x": 0, "y": q["rotation"], "z": 0},
                      horizon=q["horizon"], standing=q["standing"]):
            continue
        tried += 1
        if p.step(action="PutObject", objectId=target["objectId"], placeStationary=True):
            ok_poses += 1
            p.step(action="PickupObject", objectId=plate["objectId"], forceAction=True)
    return {"counter_area": round(target["axisAlignedBoundingBox"]["size"]["x"] * target["axisAlignedBoundingBox"]["size"]["z"], 2),
            "added": crowd, "items_on_counter": n_items, "poses_tried": tried, "poses_where_plate_fits": ok_poses}


TESTS = {"dup": t_dup, "dirty": t_dirty, "toaster": t_toaster, "spawn": t_spawn, "clutter": t_clutter}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--tests", nargs="+", default=list(TESTS))
    parser.add_argument("--out", default="feas.json")
    args = parser.parse_args()
    p = Probe()
    res = []
    for t in args.tests:
        for s in args.scenes:
            p.log = []
            try:
                r = TESTS[t](p, s)
            except Exception as exc:
                r = {"exception": f"{type(exc).__name__}: {exc}"[:200], "tb": traceback.format_exc()[-300:]}
            res.append({"test": t, "scene": s, **r})
            print(t, s, json.dumps(r, default=str)[:400], flush=True)
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    p.c.stop()


if __name__ == "__main__":
    main()
