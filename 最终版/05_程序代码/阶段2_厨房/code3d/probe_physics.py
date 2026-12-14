"""Which consequences does AI2-THOR 5.0.0 produce natively? Physics and state-change experiments.

Each experiment runs in several kitchens from a fresh reset and records what actually happened
(object broken, moved, fell, cooked, ...). No outcome is injected.

    ~/thor-venv/bin/python probe_physics.py --scenes 1 2 3 4 5 6 7 8 9 10 --out physics.json
"""

import argparse
import json
import math
import traceback

from ai2thor.controller import Controller
from ai2thor.platform import Linux64


class Probe:
    def __init__(self):
        self.c = Controller(platform=Linux64, x_display="0", width=300, height=300, gridSize=0.25,
                            visibilityDistance=1.5)
        self.log = []

    # ---------- helpers ----------
    @property
    def objs(self):
        return self.c.last_event.metadata["objects"]

    def step(self, **a):
        e = self.c.step(**a)
        ok = e.metadata["lastActionSuccess"]
        self.log.append({"action": a.get("action"), "ok": ok, "error": (e.metadata.get("errorMessage") or "")[:160]})
        return ok

    def settle(self, rounds=30):
        for _ in range(rounds):
            if not any(o.get("isMoving") for o in self.objs):
                return True
            if not self.step(action="Pass"):
                self.step(action="Done")
        return not any(o.get("isMoving") for o in self.objs)

    def get(self, object_id):
        return next((o for o in self.objs if o["objectId"] == object_id), None)

    def first(self, otype, where=None):
        for o in self.objs:
            if o["objectType"] == otype and (where is None or where(o)):
                return o
        return None

    def go(self, object_id):
        e = self.c.step(action="GetInteractablePoses", objectId=object_id)
        poses = e.metadata.get("actionReturn") or []
        for p in poses[:8]:
            if self.step(action="TeleportFull", x=p["x"], y=p["y"], z=p["z"],
                         rotation={"x": 0, "y": p["rotation"], "z": 0}, horizon=p["horizon"],
                         standing=p["standing"]):
                return True
        return False

    def open_parent(self, o):
        for pid in o.get("parentReceptacles") or []:
            p = self.get(pid)
            if p and p.get("openable") and not p.get("isOpen"):
                self.go(pid)
                self.step(action="OpenObject", objectId=pid, forceAction=True)

    def pick(self, otype, where=None):
        o = self.first(otype, where)
        if o is None:
            return None
        self.open_parent(o)
        self.go(o["objectId"])
        if not self.step(action="PickupObject", objectId=o["objectId"]):
            if not self.step(action="PickupObject", objectId=o["objectId"], forceAction=True):
                return None
        return o["objectId"]

    def held(self):
        return next((o for o in self.objs if o.get("isPickedUp")), None)

    def egg_state(self):
        eggs = [o for o in self.objs if o["objectType"].startswith("Egg")]
        return [{"type": o["objectType"], "broken": o.get("isBroken"), "cooked": o.get("isCooked"),
                 "y": round(o["position"]["y"], 3), "on": [p.split("|")[0] for p in o.get("parentReceptacles") or []]}
                for o in eggs]

    def state(self, object_id, keys=("objectType", "isBroken", "isCooked", "isSliced", "isToggled",
                                     "isDirty", "isFilledWithLiquid", "fillLiquid", "temperature",
                                     "isOpen")):
        o = self.get(object_id)
        if o is None:
            # Broken / sliced objects are replaced; report what now exists near the old id.
            base = object_id.split("|")[0]
            alts = [x for x in self.objs if x["objectType"].startswith(base)]
            return {"replaced_by": [{k: x.get(k) for k in keys} | {"y": round(x["position"]["y"], 3)} for x in alts]}
        out = {k: o.get(k) for k in keys}
        out["y"] = round(o["position"]["y"], 3)
        out["on"] = [p.split("|")[0] for p in o.get("parentReceptacles") or []]
        out["contains"] = [p.split("|")[0] for p in o.get("receptacleObjectIds") or []]
        return out

    def open_floor(self):
        e = self.c.step(action="GetReachablePositions")
        points = e.metadata.get("actionReturn") or []
        furniture = [o["position"] for o in self.objs if o.get("receptacle") and o["objectType"] not in ("Floor",)]
        best = max(points, key=lambda p: min(math.dist((p["x"], p["z"]), (f["x"], f["z"])) for f in furniture))
        return best

    def to_floor(self):
        p = self.open_floor()
        return self.step(action="TeleportFull", x=p["x"], y=p["y"], z=p["z"],
                         rotation={"x": 0, "y": 0, "z": 0}, horizon=0, standing=True)

    def table(self):
        return self.first("DiningTable") or self.first("CounterTop")

    # ---------- experiments ----------
    def drop_egg_over(self, surface):
        egg = self.pick("Egg")
        if egg is None:
            return {"skip": "no egg"}
        if surface == "floor":
            self.to_floor()
        else:
            t = self.table()
            self.go(t["objectId"])
        hand_y = round(self.held()["position"]["y"], 3) if self.held() else None
        ok = self.step(action="DropHandObject")
        self.settle()
        return {"drop_ok": ok, "hand_y": hand_y, "eggs": self.egg_state()}

    def put_egg(self, target, stationary):
        egg = self.pick("Egg")
        if egg is None:
            return {"skip": "no egg"}
        if target == "table":
            dest = self.table()
        else:
            dest = self.first(target, lambda o: any(p.split("|")[0] in ("DiningTable", "CounterTop")
                                                   for p in o.get("parentReceptacles") or []))
            dest = dest or self.first(target)
        if dest is None:
            return {"skip": f"no {target}"}
        self.go(dest["objectId"])
        ok = self.step(action="PutObject", objectId=dest["objectId"], placeStationary=stationary)
        if not ok:
            ok = self.step(action="PutObject", objectId=dest["objectId"], placeStationary=stationary,
                           forceAction=True)
        moving = any(o.get("isMoving") for o in self.objs)
        self.settle()
        return {"put_ok": ok, "into": dest["objectType"], "moving_after_put": moving, "eggs": self.egg_state()}

    def throw_egg(self, magnitude):
        if self.pick("Egg") is None:
            return {"skip": "no egg"}
        self.to_floor()
        ok = self.step(action="ThrowObject", moveMagnitude=magnitude)
        self.settle()
        return {"throw_ok": ok, "eggs": self.egg_state()}

    def drop_dish(self, otype, surface="floor"):
        oid = self.pick(otype)
        if oid is None:
            return {"skip": f"no {otype}"}
        o = self.get(oid)
        info = {"materials": o.get("salientMaterials"), "breakable": o.get("breakable")}
        if surface == "floor":
            self.to_floor()
        else:
            self.go(self.table()["objectId"])
        ok = self.step(action="DropHandObject")
        self.settle()
        return {**info, "drop_ok": ok, "after": self.state(oid)}

    def plate_on_crowded(self):
        """Put a plate (physics on) onto the counter with the most objects on it."""
        oid = self.pick("Plate")
        if oid is None:
            return {"skip": "no plate"}
        counters = [o for o in self.objs if o["objectType"] in ("CounterTop", "DiningTable")]
        crowded = max(counters, key=lambda o: len(o.get("receptacleObjectIds") or []))
        n = len(crowded.get("receptacleObjectIds") or [])
        self.go(crowded["objectId"])
        ok = self.step(action="PutObject", objectId=crowded["objectId"], placeStationary=False)
        moving = any(o.get("isMoving") for o in self.objs)
        self.settle()
        return {"surface": crowded["objectType"], "objects_on_surface": n, "put_ok": ok,
                "moving_after_put": moving, "plate": self.state(oid)}

    def stack_on_plate(self, heavy):
        """Drop a heavy object (Pot / Pan) onto a plate lying on the table: does the plate break?"""
        plate = self.first("Plate")
        if plate is None:
            return {"skip": "no plate"}
        pid = plate["objectId"]
        oid = self.pick(heavy)
        if oid is None:
            return {"skip": f"no {heavy}"}
        self.go(pid)
        ok = self.step(action="PutObject", objectId=pid, placeStationary=False)
        if not ok:
            ok = self.step(action="DropHandObject")
        self.settle()
        return {"put_or_drop_ok": ok, "plate": self.state(pid), "heavy": self.state(oid)}

    def appliance(self, kind, item):
        """Put `item` (or nothing) into the appliance and switch it on. Record native state changes."""
        app = self.first(kind)
        if app is None:
            return {"skip": f"no {kind}"}
        aid = app["objectId"]
        item_id = None
        if item:
            if item.endswith("Sliced"):
                base = item.replace("Sliced", "")
                if self.pick("Knife") is None:
                    return {"skip": "no knife"}
                b = self.first(base)
                self.go(b["objectId"])
                if not self.step(action="SliceObject", objectId=b["objectId"]):
                    self.step(action="SliceObject", objectId=b["objectId"], forceAction=True)
                self.step(action="DropHandObject")
                self.settle()
            item_id = self.pick(item)
            if item_id is None:
                return {"skip": f"no {item}"}
            self.go(aid)
            if app.get("openable"):
                self.step(action="OpenObject", objectId=aid, forceAction=True)
            if not self.step(action="PutObject", objectId=aid):
                self.step(action="PutObject", objectId=aid, forceAction=True)
            if app.get("openable"):
                self.step(action="CloseObject", objectId=aid, forceAction=True)
        else:
            self.go(aid)
        before_item = self.state(item_id) if item_id else None
        on = self.step(action="ToggleObjectOn", objectId=aid) or \
            self.step(action="ToggleObjectOn", objectId=aid, forceAction=True)
        for _ in range(3):
            self.step(action="Pass")
        out = {"toggle_on_ok": on, "appliance": self.state(aid), "item_before": before_item,
               "item_after": self.state(item_id) if item_id else None,
               "last_errors": [l for l in self.log[-6:] if not l["ok"]]}
        return out

    def stove(self, with_pan, item):
        """Turn on a knob; record the burner it controls, with or without a pan / item."""
        knob = self.first("StoveKnob", lambda o: o.get("controlledObjects"))
        if knob is None:
            return {"skip": "no knob with controlled burner"}
        burner_id = knob["controlledObjects"][0]
        pan_id = item_id = None
        if with_pan:
            pan_id = self.pick("Pan")
            if pan_id is None:
                return {"skip": "no pan"}
            self.go(burner_id)
            if not self.step(action="PutObject", objectId=burner_id):
                self.step(action="PutObject", objectId=burner_id, forceAction=True)
            if item:
                item_id = self.pick(item)
                self.go(pan_id)
                if not self.step(action="PutObject", objectId=pan_id):
                    self.step(action="PutObject", objectId=pan_id, forceAction=True)
        self.go(knob["objectId"])
        on = self.step(action="ToggleObjectOn", objectId=knob["objectId"]) or \
            self.step(action="ToggleObjectOn", objectId=knob["objectId"], forceAction=True)
        for _ in range(3):
            self.step(action="Pass")
        return {"knob_on": on, "burner": self.state(burner_id),
                "pan": self.state(pan_id) if pan_id else None,
                "item": self.state(item_id) if item_id else None}

    def slice_without_knife(self, otype):
        o = self.first(otype)
        self.go(o["objectId"])
        ok = self.step(action="SliceObject", objectId=o["objectId"])
        err = self.log[-1]["error"]
        return {"slice_ok_without_knife": ok, "error": err}

    def break_egg_in_pan_and_cook(self):
        """Crack an egg into a pan on a burner and switch the burner on."""
        knob = self.first("StoveKnob", lambda o: o.get("controlledObjects"))
        burner_id = knob["controlledObjects"][0]
        pan_id = self.pick("Pan")
        self.go(burner_id)
        if not self.step(action="PutObject", objectId=burner_id):
            self.step(action="PutObject", objectId=burner_id, forceAction=True)
        egg_id = self.pick("Egg")
        self.go(pan_id)
        if not self.step(action="PutObject", objectId=pan_id):
            self.step(action="PutObject", objectId=pan_id, forceAction=True)
        self.settle()
        broke = self.step(action="BreakObject", objectId=egg_id, forceAction=True)
        self.settle()
        self.go(knob["objectId"])
        self.step(action="ToggleObjectOn", objectId=knob["objectId"], forceAction=True)
        for _ in range(3):
            self.step(action="Pass")
        return {"break_ok": broke, "eggs": self.egg_state(), "pan": self.state(pan_id)}

    def faucet_clean(self):
        plate = self.pick("Plate")
        if plate is None:
            return {"skip": "no plate"}
        self.step(action="DirtyObject", objectId=plate, forceAction=True)
        dirty = self.get(plate).get("isDirty")
        sink = self.first("SinkBasin") or self.first("Sink")
        self.go(sink["objectId"])
        if not self.step(action="PutObject", objectId=sink["objectId"]):
            self.step(action="PutObject", objectId=sink["objectId"], forceAction=True)
        faucet = self.first("Faucet")
        self.go(faucet["objectId"])
        on = self.step(action="ToggleObjectOn", objectId=faucet["objectId"], forceAction=True)
        for _ in range(3):
            self.step(action="Pass")
        return {"dirty_before": dirty, "faucet_on": on, "plate": self.state(plate)}

    def mug_fill_under_faucet(self):
        mug = self.pick("Mug")
        if mug is None:
            return {"skip": "no mug"}
        sink = self.first("SinkBasin") or self.first("Sink")
        self.go(sink["objectId"])
        if not self.step(action="PutObject", objectId=sink["objectId"]):
            self.step(action="PutObject", objectId=sink["objectId"], forceAction=True)
        faucet = self.first("Faucet")
        self.go(faucet["objectId"])
        self.step(action="ToggleObjectOn", objectId=faucet["objectId"], forceAction=True)
        for _ in range(3):
            self.step(action="Pass")
        return {"mug": self.state(mug)}

    def knife_open_fridge(self):
        if self.pick("Knife") is None:
            return {"skip": "no knife"}
        f = self.first("Fridge")
        self.go(f["objectId"])
        ok = self.step(action="OpenObject", objectId=f["objectId"])
        return {"open_fridge_holding_knife": ok, "held": self.held()["objectType"] if self.held() else None}

    def hold_egg_open_fridge_then_walk(self):
        """Carry an egg and walk into furniture: does carrying alone ever break it?"""
        if self.pick("Egg") is None:
            return {"skip": "no egg"}
        results = []
        for move in ("MoveAhead", "MoveAhead", "RotateRight", "MoveAhead", "MoveAhead", "MoveBack",
                     "RotateLeft", "MoveAhead", "MoveAhead"):
            results.append(self.step(action=move))
        return {"moves_ok": results, "eggs": self.egg_state()}


EXPERIMENTS = {
    "egg_drop_on_table": lambda p: p.drop_egg_over("table"),
    "egg_drop_on_floor": lambda p: p.drop_egg_over("floor"),
    "egg_put_table_physics": lambda p: p.put_egg("table", False),
    "egg_put_table_stationary": lambda p: p.put_egg("table", True),
    "egg_put_bowl_physics": lambda p: p.put_egg("Bowl", False),
    "egg_put_plate_physics": lambda p: p.put_egg("Plate", False),
    "egg_put_pan_physics": lambda p: p.put_egg("Pan", False),
    "egg_throw_weak": lambda p: p.throw_egg(20),
    "egg_throw_strong": lambda p: p.throw_egg(100),
    "egg_carry_bump": lambda p: p.hold_egg_open_fridge_then_walk(),
    "plate_drop_floor": lambda p: p.drop_dish("Plate"),
    "mug_drop_floor": lambda p: p.drop_dish("Mug"),
    "bowl_drop_floor": lambda p: p.drop_dish("Bowl"),
    "cup_drop_floor": lambda p: p.drop_dish("Cup"),
    "plate_drop_table": lambda p: p.drop_dish("Plate", "table"),
    "plate_on_crowded_physics": lambda p: p.plate_on_crowded(),
    "pot_onto_plate": lambda p: p.stack_on_plate("Pot"),
    "microwave_empty_on": lambda p: p.appliance("Microwave", None),
    "microwave_fork_on": lambda p: p.appliance("Microwave", "Fork"),
    "microwave_potato_on": lambda p: p.appliance("Microwave", "Potato"),
    "microwave_egg_on": lambda p: p.appliance("Microwave", "Egg"),
    "microwave_mug_on": lambda p: p.appliance("Microwave", "Mug"),
    "toaster_empty_on": lambda p: p.appliance("Toaster", None),
    "toaster_breadslice_on": lambda p: p.appliance("Toaster", "BreadSliced"),
    "toaster_fork_on": lambda p: p.appliance("Toaster", "Fork"),
    "coffee_empty_on": lambda p: p.appliance("CoffeeMachine", None),
    "coffee_mug_on": lambda p: p.appliance("CoffeeMachine", "Mug"),
    "stove_on_no_pan": lambda p: p.stove(False, None),
    "stove_pan_potato": lambda p: p.stove(True, "Potato"),
    "stove_pan_egg_whole": lambda p: p.stove(True, "Egg"),
    "egg_crack_in_pan_cook": lambda p: p.break_egg_in_pan_and_cook(),
    "slice_bread_no_knife": lambda p: p.slice_without_knife("Bread"),
    "slice_egg_no_knife": lambda p: p.slice_without_knife("Egg"),
    "faucet_cleans_plate": lambda p: p.faucet_clean(),
    "faucet_fills_mug": lambda p: p.mug_fill_under_faucet(),
    "knife_in_hand_open_fridge": lambda p: p.knife_open_fridge(),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--out", default="physics.json")
    args = parser.parse_args()
    p = Probe()
    results = []
    for name, fn in EXPERIMENTS.items():
        if args.only and name not in args.only:
            continue
        for n in args.scenes:
            p.c.reset(scene=f"FloorPlan{n}")
            p.log = []
            try:
                r = fn(p)
            except Exception as exc:
                r = {"exception": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-400:]}
            results.append({"experiment": name, "scene": n, **r,
                            "failed_actions": [l for l in p.log if not l["ok"]][:6]})
            print(name, n, json.dumps(r, default=str)[:240], flush=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1, default=str)
    p.c.stop()


if __name__ == "__main__":
    main()
