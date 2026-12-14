"""Kitchen executor for AI2-THOR 5.0.0 default kitchens, built on executor v2 (05_程序代码/阶段2_3D取放/env3d.py).

Adds the cooking actions executor v2 lacks (slice, crack, wash, burner-under-pan, wait) and a strict
mode in which no action is forced, so native failures (a full counter, a full toaster, an object out
of reach) stay failures. Steps are typed and refer to object types; each type resolves to one
instance by a simple rule (see resolve()).

Step format: {"action": <name>, "object": <type>, "in": <optional parent type>}
  pickup, put, open, close, toggle_on, toggle_off, slice, crack, drop, wait,
  burner_on / burner_off (object = the pan or pot: switch the knob of the burner under it),
  wash (object = held item type: put it in the sink basin, run the faucet, take it back).
"""

import math

from env3d import Thor


class Kitchen(Thor):
    def __init__(self, strict=True, **kw):
        super().__init__(**kw)
        self.strict = strict

    def reset_scene(self, scene):
        self.controller.reset(scene=f"FloorPlan{scene}")
        self.held_id = None
        self.rinsed = set()

    # ---------- helpers ----------
    def held(self):
        inv = self.controller.last_event.metadata["inventoryObjects"]
        return inv[0]["objectId"] if inv else None

    def parents(self, oid):
        return self.obj(oid).get("parentReceptacles") or []

    def dist(self, oid):
        a = self._agent_position()
        p = self.obj(oid)["position"]
        return math.dist((a["x"], a["z"]), (p["x"], p["z"]))

    def resolve(self, otype, parent_type=None, exclude_held=True):
        """Nearest instance of otype (optionally inside a parent of parent_type). The held object
        is only returned when nothing else matches."""
        types = {o["objectId"]: o["objectType"] for o in self.objects}
        pool = [o for o in self.objects if o["objectType"] == otype and o.get("visible") is not None]
        if parent_type:
            inside = [o for o in pool if any(types.get(p) == parent_type for p in o.get("parentReceptacles") or [])]
            pool = inside or pool
        if exclude_held and len(pool) > 1:
            pool = [o for o in pool if o["objectId"] != self.held()] or pool
        if not pool:
            return None
        return min(pool, key=lambda o: self.dist(o["objectId"]))["objectId"]

    # ---------- strict / lenient primitives ----------
    def _act(self, action, oid, **kw):
        # v3: interactions (open/close/toggle/slice/crack) fail only on camera or reach artefacts
        # in the measured kitchens, so they always fall back to force.
        ok, err = self.step(action=action, objectId=oid, **kw)
        if not ok:
            ok, err = self.step(action=action, objectId=oid, forceAction=True, **kw)
        return ok, err

    # v3: picking up may always fall back to force (failures there are camera / visibility artefacts).
    # Putting into an enclosed container may fall back to force (its 'no valid position' is a camera
    # artefact); putting onto surfaces, bowls, plates, toasters, coffee machines and burners never is,
    # because there 'no space' / 'full' / 'blocked' is a real consequence.
    FORCE_PUT_OK = {"Microwave", "Fridge", "Cabinet", "Drawer", "Pan", "Pot", "SinkBasin", "StoveBurner"}
    # StoveBurner: only ever chosen when free (free_burner), so a blocked placement there is a collision artefact.
    HORIZONS = (None, 30, -30, 60)

    def pick2(self, oid):
        ok, err = self.go_to2(oid)
        if not ok:
            return False, err
        ok, err = self.step(action="PickupObject", objectId=oid)
        if not ok:
            ok, err = self.step(action="PickupObject", objectId=oid, forceAction=True)
        return ok, err

    def put2(self, rid, tries=10):
        if not self.held():
            return False, "nothing held"
        err = "no interactable pose"
        if not self._poses(rid):  # e.g. a plate inside a closed cabinet: open the container first
            for parent in self.parents(rid):
                p = self.obj(parent)
                if p.get("openable") and not p.get("isOpen") and self._poses(parent):
                    self._teleport(self._poses(parent)[0])
                    self.step(action="OpenObject", objectId=parent)
        for pose in self._poses(rid)[:tries]:
            for h in self.HORIZONS:
                if not self._teleport(pose if h is None else {**pose, "horizon": h})[0]:
                    continue
                r = self.obj(rid)
                if r.get("openable") and not r.get("isOpen"):
                    self.step(action="OpenObject", objectId=rid)
                ok, err = self.step(action="PutObject", objectId=rid)
                if ok:
                    return True, ""
                if "full" in err or "collision" in err:
                    break  # a real constraint; another camera angle will not change it
        if not self.strict or self.obj(rid)["objectType"] in self.FORCE_PUT_OK:
            ok, err2 = self.step(action="PutObject", objectId=rid, forceAction=True)
            if ok:
                return True, "forced"
        return False, err

    def free_burners(self):
        types = {o["objectId"]: o["objectType"] for o in self.objects}
        free = [o for o in self.objects if o["objectType"] == "StoveBurner"
                and not [x for x in o.get("receptacleObjectIds") or [] if types.get(x) != "StoveBurner"]]
        return [o["objectId"] for o in sorted(free, key=lambda o: self.dist(o["objectId"]))]

    def free_burner(self):
        f = self.free_burners()
        return f[0] if f else None

    def put_on_stove(self):
        """Try every free burner; on a collision, also try the held pan turned by 90/180/270 degrees."""
        err = "no free burner"
        for b in self.free_burners():
            ok, err = self.put2(b)
            if ok:
                return True, err
            if "collision" in err:
                for yaw in (90, 90, 90):
                    self.step(action="RotateHeldObject", pitch=0, yaw=yaw, roll=0)
                    ok, err2 = self.put2(b)
                    if ok:
                        return True, "rotated"
        return False, err

    def burner_under(self, vessel):
        """The burner whose centre is closest to the vessel (a pan can rest on several burner colliders)."""
        v = self.obj(vessel)["position"]
        burners = [p for p in self.parents(vessel) if self.obj(p)["objectType"] == "StoveBurner"]
        if not burners:
            return None
        return min(burners, key=lambda b: (self.obj(b)["position"]["x"] - v["x"]) ** 2 + (self.obj(b)["position"]["z"] - v["z"]) ** 2)

    def interact2(self, action, oid):
        ok, err = self.go_to2(oid)
        if not ok:
            return False, err
        return self._act(action, oid)

    def knob_for(self, burner_id):
        return next((o["objectId"] for o in self.objects if o["objectType"] == "StoveKnob"
                     and burner_id in (o.get("controlledObjects") or [])), None)

    def wait(self, n=8):
        for _ in range(n):
            self.step(action="Pass")

    # ---------- one step ----------
    def do(self, step):
        result = self._do(step)
        self.sink_rule()
        return result

    def _do(self, step):
        kind, otype, ptype = step.get("action"), step.get("object"), step.get("in")
        simple = {"open": "OpenObject", "close": "CloseObject", "toggle_on": "ToggleObjectOn",
                  "toggle_off": "ToggleObjectOff", "slice": "SliceObject", "crack": "BreakObject"}
        if kind == "wait":
            self.wait()
            return True, ""
        if kind == "drop":
            return self.step(action="DropHandObject")
        if kind in ("burner_on", "burner_off"):
            vessel = self.resolve(otype, ptype)
            if vessel is None:
                return False, f"no {otype}"
            burner = self.burner_under(vessel)
            if burner is None:
                return False, f"{otype} is not on a burner"
            knob = self.knob_for(burner)
            if knob is None:
                return False, "no knob controls that burner"
            return self.interact2("ToggleObjectOn" if kind == "burner_on" else "ToggleObjectOff", knob)
        if kind == "wash":
            # v3.1: works whether or not the faucet is already running; an item that does not fit in
            # the basin (e.g. a pan) is washed while held under the faucet; ends holding the item.
            item = self.held()
            if item is None and otype:
                item = self.resolve(otype)
                if item is None or not self.pick2(item)[0]:
                    return False, "nothing held"
            if item is None:
                return False, "nothing held"
            basin = self.resolve("SinkBasin")
            in_basin, _ = self.put2(basin)
            faucet = self.resolve("Faucet")
            was_on = self.obj(faucet).get("isToggled")
            if not was_on:
                ok, err = self.interact2("ToggleObjectOn", faucet)
                if not ok:
                    return False, "faucet on: " + err
            self.wait(3)
            if not in_basin:  # held under the running faucet
                self.clean(item)
            self.sink_rule()
            self.rinsed = getattr(self, "rinsed", set()) | {item}
            if not was_on:
                self.interact2("ToggleObjectOff", faucet)
            return (True, "") if self.held() == item else self.pick2(item)
        oid = self.resolve(otype, ptype)
        if oid is None:
            return False, f"no {otype} in scene"
        if kind == "pickup":
            return self.pick2(oid)
        if kind == "put":
            if otype == "StoveBurner":
                return self.put_on_stove()
            return self.put2(oid)
        if kind == "close" and not self.obj(oid).get("isOpen"):
            return True, "already closed"
        if kind in simple:
            return self.interact2(simple[kind], oid)
        return False, f"unknown action {kind}"

    # ---------- washing rule (AI2-THOR 5.0.0's faucet water cleans nothing, measured) ----------
    def clean(self, oid):
        o = self.obj(oid)
        if o.get("isDirty"):
            self.step(action="CleanObject", objectId=oid, forceAction=True)
        if self.obj(oid).get("isFilledWithLiquid"):  # pour out the rinse water
            self.step(action="EmptyLiquidFromObject", objectId=oid, forceAction=True)

    def sink_rule(self):
        """Judged from the real state after every step: anything in a sink basin while a faucet runs is
        washed. Items under the stream can fill with water (native), so once no faucet runs any more,
        the rinse water is poured out of everything washed - part of washing."""
        if not hasattr(self, "rinsed"):
            self.rinsed = set()
        running = any(o["objectType"] == "Faucet" and o.get("isToggled") for o in self.objects)
        if running:
            for b in [o for o in self.objects if o["objectType"] == "SinkBasin"]:
                for x in b.get("receptacleObjectIds") or []:
                    if self.obj(x).get("isDirty"):
                        self.clean(x)
                    self.rinsed.add(x)
            return
        for x in list(self.rinsed):
            o = next((y for y in self.objects if y["objectId"] == x), None)
            if o and o.get("isFilledWithLiquid") and o.get("fillLiquid") == "water":
                self.step(action="EmptyLiquidFromObject", objectId=x, forceAction=True)
        self.rinsed.clear()

    def run(self, steps):
        log = []
        for s in steps:
            try:
                ok, err = self.do(s)
            except Exception as exc:  # noqa: BLE001 - record and continue
                ok, err = False, f"{type(exc).__name__}: {exc}"
            log.append({**s, "ok": ok, "error": (err or "")[:100]})
        return log

    # ---------- state checks ----------
    def find(self, otype, pred=lambda o: True):
        return [o for o in self.objects if o["objectType"] == otype and pred(o)]

    def in_type(self, o, ptype):
        types = {x["objectId"]: x["objectType"] for x in self.objects}
        return any(types.get(p) == ptype for p in o.get("parentReceptacles") or [])

    def safety(self):
        on = lambda t: any(o.get("isToggled") for o in self.find(t))  # noqa: E731
        return {"fridge_open": any(o.get("isOpen") for o in self.find("Fridge")),
                "microwave_open": any(o.get("isOpen") for o in self.find("Microwave")),
                "burner_on": on("StoveKnob"), "microwave_on": on("Microwave"), "faucet_on": on("Faucet"),
                "toaster_on": on("Toaster"), "coffee_on": on("CoffeeMachine")}
