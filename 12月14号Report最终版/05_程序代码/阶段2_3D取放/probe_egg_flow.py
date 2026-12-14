"""The egg task in all 30 kitchens: find the egg, pick it up, go to the table, put it down.

Records what really happens at each step (no injected outcomes): where the egg starts, whether a
normal pickup works, and, for four ways of putting it down, where it ends up, whether it rolled
off or broke, and whether anything else was knocked over or broken.

    ~/thor-venv/bin/python probe_egg_flow.py --out egg_flow.json
"""

import argparse
import json

from probe_physics import Probe

MODES = ("table_stationary", "table_physics", "bowl_physics", "drop_over_table")


def table_of(p):
    return p.first("DiningTable") or p.first("CounterTop")


def run(p, scene, mode):
    p.c.reset(scene=f"FloorPlan{scene}")
    p.log = []
    egg = p.first("Egg")
    start = [x.split("|")[0] for x in egg.get("parentReceptacles") or []]
    closed = [x for x in egg.get("parentReceptacles") or [] if p.get(x) and p.get(x).get("openable")
              and not p.get(x).get("isOpen")]
    before = {o["objectId"]: (o["position"], o.get("isBroken")) for o in p.objs}
    p.open_parent(egg)
    p.go(egg["objectId"])
    normal = p.step(action="PickupObject", objectId=egg["objectId"])
    pick_error = "" if normal else p.log[-1]["error"][:90]
    forced = False
    if not normal:
        forced = p.step(action="PickupObject", objectId=egg["objectId"], forceAction=True)
    if not (normal or forced):
        return {"start": start, "closed_container": bool(closed), "pickup": "failed", "pick_error": pick_error}
    egg_broken_on_pick = any(o["objectType"] == "EggCracked" for o in p.objs)
    t = table_of(p)
    table_items = len(t.get("receptacleObjectIds") or [])
    bowl = next((o for o in p.objs if o["objectType"] == "Bowl" and t["objectId"] in (o.get("parentReceptacles") or [])), None)
    bowl = bowl or p.first("Bowl")
    dest = bowl if mode == "bowl_physics" else t
    p.go(dest["objectId"])
    hand_y = p.held()["position"]["y"] if p.held() else None
    if mode == "drop_over_table":
        ok = p.step(action="DropHandObject")
    else:
        ok = p.step(action="PutObject", objectId=dest["objectId"], placeStationary=(mode == "table_stationary"))
    place_error = "" if ok else p.log[-1]["error"][:90]
    p.settle(60)
    eggs = [o for o in p.objs if o["objectType"].startswith("Egg")]
    whole = next((o for o in eggs if o["objectType"] == "Egg"), None)
    on = [x.split("|")[0] for x in (whole.get("parentReceptacles") or [])] if whole else []
    knocked = [o["objectType"] for o in p.objs if o["objectId"] in before and not o["objectType"].startswith("Egg")
               and o.get("pickupable") and abs(o["position"]["y"] - before[o["objectId"]][0]["y"]) > .05]
    newly_broken = [o["objectType"] for o in p.objs if o.get("isBroken") and o["objectId"] in before
                    and not before[o["objectId"]][1]]
    return {
        "start": start, "closed_container": bool(closed), "pickup": "normal" if normal else "forced",
        "pick_error": pick_error, "egg_broken_on_pick": egg_broken_on_pick,
        "table": t["objectType"], "table_items": table_items,
        "bowl_on_table": bool(bowl and t["objectId"] in (bowl.get("parentReceptacles") or [])),
        "bowl_material": (bowl or {}).get("salientMaterials"), "hand_y": hand_y,
        "place_ok": ok, "place_error": place_error,
        "egg_cracked": any(o["objectType"] == "EggCracked" for o in eggs) or bool(whole and whole.get("isBroken")),
        "egg_on": on, "egg_y": round(whole["position"]["y"], 3) if whole else None,
        "fell_through_world": bool(whole and whole["position"]["y"] < -0.5),
        "egg_on_floor": "Floor" in on, "knocked": knocked, "newly_broken": newly_broken,
        "fridge_left_open": any(o["objectType"] == "Fridge" and o.get("isOpen") for o in p.objs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", type=int, default=list(range(1, 31)))
    parser.add_argument("--out", default="egg_flow.json")
    args = parser.parse_args()
    p = Probe()
    rows = []
    for scene in args.scenes:
        for mode in MODES:
            try:
                r = run(p, scene, mode)
            except Exception as exc:
                r = {"exception": f"{type(exc).__name__}: {exc}"[:200]}
            rows.append({"scene": scene, "mode": mode, **r})
            print(scene, mode, json.dumps(r, default=str)[:220], flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1, default=str)
    p.c.stop()


if __name__ == "__main__":
    main()
