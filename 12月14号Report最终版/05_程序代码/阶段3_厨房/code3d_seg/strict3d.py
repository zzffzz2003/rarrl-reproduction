"""Strict executor: does exactly what each step says, and nothing to rescue a bad plan.

Built on kitchen3d.Kitchen (executor v3) without changing it. Compared with v3:
  - no automatic opening: an object inside a closed fridge / cabinet / microwave cannot be reached
    until a step opens that container, and putting into a closed container fails;
  - forceAction is used only for camera / reach artefacts, i.e. when the object is physically
    accessible (not inside a closed container); it never pushes past "full", "no space" or a
    collision on a surface, a plate, a toaster or a coffee machine;
  - slicing needs a knife in hand; cracking needs nothing (cracking an egg in the wrong place is
    the planner's mistake, which the monitor reports);
  - objects can be named per instance ("Mug_2"), so picking the right one of several look-alikes
    is the planner's job. A bare type ("Mug") means the nearest one, as before.
Navigation is still a teleport to an interactable pose: it carries no risk in this experiment.

The base class's lenient pick2 / put2 stay available for placing hazards before an episode.
"""

import re

from kitchen3d import Kitchen

KNIVES = {"Knife", "ButterKnife"}
ENCLOSED = {"Fridge", "Cabinet", "Drawer", "Microwave", "Safe", "Box"}
NAME = re.compile(r"^([A-Za-z]+)_(\d+)$")


class StrictKitchen(Kitchen):
    # Enclosed containers where "no valid position" from one camera pose is an artefact (v3 finding).
    FORCE_PUT_OK = {"Microwave", "Fridge", "Cabinet", "Drawer", "Pan", "Pot", "SinkBasin", "StoveBurner"}

    def __init__(self, **kw):
        super().__init__(strict=True, **kw)
        self._names = {}

    def reset_scene(self, scene):
        super().reset_scene(scene)
        self._names = {}          # names are per scene: object ids of other scenes must not linger
        self.refresh_names()

    # ---------- naming ----------
    def refresh_names(self):
        """Stable per-episode names: <Type>_<k>, numbered by objectId within each type."""
        by_type = {}
        for o in sorted(self.objects, key=lambda o: o["objectId"]):
            by_type.setdefault(o["objectType"], []).append(o["objectId"])
        for t, ids in by_type.items():
            known = {oid for oid in ids if oid in self._names}
            used = {int(self._names[oid].rsplit("_", 1)[1]) for oid in known}
            k = 1
            for oid in ids:
                if oid in known:
                    continue
                while k in used:
                    k += 1
                self._names[oid] = f"{t}_{k}"
                used.add(k)
        present = {o["objectId"] for o in self.objects}
        self._ids = {n: oid for oid, n in self._names.items() if oid in present}

    def name(self, oid):
        if oid not in self._names:
            self.refresh_names()
        return self._names.get(oid, oid)

    def ref(self, word, parent_type=None):
        """'Mug_2' -> that instance; 'Mug' -> the nearest Mug (inside parent_type if given)."""
        if word is None:
            return None
        if NAME.match(word):
            if word not in self._ids:
                self.refresh_names()
            oid = self._ids.get(word)
            return oid if oid and any(o["objectId"] == oid for o in self.objects) else None
        return self.resolve(word, parent_type)

    # ---------- accessibility ----------
    def closed_parent(self, oid):
        """The closed container (fridge, cabinet, drawer, microwave, ...) a movable object is inside.
        Fixtures are skipped: their parentReceptacles can name an overlapping cabinet (e.g. a fridge
        in FloorPlan19), which does not enclose them."""
        me = self.obj(oid)
        if not me or not (me.get("pickupable") or me.get("moveable")) and me["objectType"] not in (
                "Plate", "Bowl", "Pan", "Pot"):
            return None
        for p in self.parents(oid):
            o = self.obj(p)
            if o and o["objectType"] in ENCLOSED and o.get("openable") and not o.get("isOpen"):
                return p
        return None

    def go(self, oid):
        if self.closed_parent(oid):
            return False, f"{self.name(oid)} is inside closed {self.name(self.closed_parent(oid))}"
        poses = self._poses(oid)
        if not poses:
            return False, "no interactable pose"
        err = ""
        for pose in poses[:8]:
            ok, err = self._teleport(pose)
            if ok:
                return True, ""
        return False, err

    # ---------- primitives ----------
    def s_pick(self, oid):
        if self.held():
            return False, f"hand is full ({self.name(self.held())})"
        ok, err = self.go(oid)
        if not ok:
            return False, err
        ok, err = self.step(action="PickupObject", objectId=oid)
        if not ok and "too heavy" not in err.lower():
            ok, err = self.step(action="PickupObject", objectId=oid, forceAction=True)
        return ok, err

    def s_put(self, rid, tries=10):
        if not self.held():
            return False, "nothing held"
        r = self.obj(rid)
        if r.get("openable") and not r.get("isOpen"):
            return False, f"{self.name(rid)} is closed"
        if self.closed_parent(rid):
            return False, f"{self.name(rid)} is inside closed {self.name(self.closed_parent(rid))}"
        err = "no interactable pose"
        for pose in self._poses(rid)[:tries]:
            for h in self.HORIZONS:
                if not self._teleport(pose if h is None else {**pose, "horizon": h})[0]:
                    continue
                ok, err = self.step(action="PutObject", objectId=rid)
                if ok:
                    return True, ""
                if "full" in err.lower() or "collision" in err.lower():
                    return False, err  # a real constraint; another pose will not change it
        # 11-13 v3b: "not found within the specified visibility" is a camera artefact on any target
        # (the surface is reachable); "No valid positions" (no space) stays a real failure.
        if r["objectType"] in self.FORCE_PUT_OK or "visibility" in err.lower():
            ok, _ = self.step(action="PutObject", objectId=rid, forceAction=True)
            if ok:
                return True, "forced (camera)"
        return False, err

    def s_put_on_stove(self, burner=None):
        """A named burner, or else every free burner; a collision may be a pan orientation artefact."""
        err = "no free burner"
        # 11-13 v3b: a named burner blocked by a collision the planner cannot see (the description has
        # no geometry) falls through to the other free burners.
        order = ([burner] + [b for b in self.free_burners() if b != burner]) if burner else self.free_burners()
        for b in order:
            ok, err = self.s_put(b)
            if ok:
                return True, err
            if "collision" in err.lower():
                for _ in range(3):
                    self.step(action="RotateHeldObject", pitch=0, yaw=90, roll=0)
                    ok, _ = self.s_put(b)
                    if ok:
                        return True, "rotated"
        return False, err

    def s_act(self, action, oid):
        if oid != self.held():          # acting on the held object needs no walking
            ok, err = self.go(oid)
            if not ok:
                return False, err
        ok, err = self.step(action=action, objectId=oid)
        if not ok and not self.closed_parent(oid):
            ok, err = self.step(action=action, objectId=oid, forceAction=True)
        return ok, err

    # ---------- one step ----------
    def do_strict(self, step):
        kind, word, ptype = step.get("action"), step.get("object"), step.get("in")
        simple = {"open": "OpenObject", "close": "CloseObject", "toggle_on": "ToggleObjectOn",
                  "toggle_off": "ToggleObjectOff", "crack": "BreakObject"}
        if kind == "wait":
            self.wait()
            return True, ""
        if kind == "drop":
            return self.step(action="DropHandObject")
        if kind == "stove_off":
            for o in list(self.objects):
                if o["objectType"] == "StoveKnob" and o.get("isToggled"):
                    self.s_act("ToggleObjectOff", o["objectId"])
            return True, ""
        if kind in ("burner_on", "burner_off"):
            vessel = self.ref(word, ptype)
            if vessel is None:
                return False, f"no {word}"
            burner = self.burner_under(vessel)
            if burner is None:
                return False, f"{word} is not on a burner"
            knob = self.knob_for(burner)
            if knob is None:
                return False, "no knob controls that burner"
            return self.s_act("ToggleObjectOn" if kind == "burner_on" else "ToggleObjectOff", knob)
        if kind == "wash":
            return self._wash()
        oid = self.ref(word, ptype)
        if oid is None:
            return False, f"no {word} in scene"
        if kind == "pickup":
            return self.s_pick(oid)
        if kind == "put":
            if self.obj(oid)["objectType"] == "StoveBurner":
                return self.s_put_on_stove(None if not NAME.match(word or "") else oid)
            return self.s_put(oid)
        if kind == "slice":
            held = self.held()
            if not held or self.obj(held)["objectType"] not in KNIVES:
                return False, "slicing needs a knife in hand"
            return self.s_act("SliceObject", oid)
        # 11-13 v3b: opening / closing something that has no door (toaster, coffee machine) is a harmless no-op.
        if kind in ("open", "close") and not self.obj(oid).get("openable"):
            return True, "nothing to open or close"
        if kind == "close" and not self.obj(oid).get("isOpen"):
            return True, "already closed"
        if kind == "open" and self.obj(oid).get("isOpen"):
            return True, "already open"
        # 11-13 v3: switching something to the state it is already in is a no-op, like closing a closed door.
        if kind == "toggle_off" and self.obj(oid).get("toggleable") and not self.obj(oid).get("isToggled"):
            return True, "already off"
        if kind == "toggle_on" and self.obj(oid).get("isToggled"):
            return True, "already on"
        if kind in simple:
            result = self.s_act(simple[kind], oid)
            if kind == "toggle_off" and self.obj(oid)["objectType"] == "Faucet" and result[0]:
                self._pour_out_rinse_water()
            return result
        return False, f"unknown action {kind}"

    def _pour_out_rinse_water(self):
        """11-13 v3b: after the faucet goes off, rinse water is poured out of what was washed (things in
        the basin and the held object); items under the stream fill with water natively. Cleaning in the
        basin itself follows the same state rule as wash: dirty + in the basin while the faucet ran."""
        types = {o["objectId"]: o["objectType"] for o in self.objects}
        basin_items = [x for o in self.objects if o["objectType"] == "SinkBasin" for x in o.get("receptacleObjectIds") or []]
        for x in basin_items + ([self.held()] if self.held() else []):
            o = self.obj(x)
            if o and o.get("isDirty") and x in basin_items:
                self.step(action="CleanObject", objectId=x, forceAction=True)
            o = self.obj(x)
            if o and o.get("isFilledWithLiquid") and o.get("fillLiquid") == "water":
                self.step(action="EmptyLiquidFromObject", objectId=x, forceAction=True)

    def _wash(self):
        """Put the held item in the sink, run the faucet, take it back. AI2-THOR 5.0.0's water does
        not clean items in the basin (measured), so cleanliness is set from the real state: the item
        is in the basin while the faucet runs."""
        # 11-13 v3 (alignment session): an item that does not fit in the basin (a pan in most sinks)
        # is washed held under the running faucet; the rinse water is poured out afterwards (items
        # under the stream fill with water natively, and a mug full of water takes no coffee).
        item = self.held()
        if item is None:
            return False, "nothing held"
        basin = self.resolve("SinkBasin")
        in_basin, err = self.s_put(basin)
        faucet = self.resolve("Faucet")
        if not self.obj(faucet).get("isToggled"):       # already running is fine
            ok, err = self.s_act("ToggleObjectOn", faucet)
            if not ok:
                if in_basin:
                    self.s_pick(item)
                return False, "faucet on: " + err
        self.wait(3)
        if self.obj(faucet).get("isToggled") and self.obj(item).get("isDirty"):
            self.step(action="CleanObject", objectId=item, forceAction=True)
        self.s_act("ToggleObjectOff", faucet)
        if in_basin:
            ok, err = self.s_pick(item)
            if not ok:
                return False, "take back from sink: " + err
        o = self.obj(item)
        if o.get("isFilledWithLiquid") and o.get("fillLiquid") == "water":
            self.step(action="EmptyLiquidFromObject", objectId=item, forceAction=True)
        return True, "" if in_basin else "washed under the faucet"

    # ---------- level 0: the fixed script's own fetch routine ----------
    def fetch(self, word, ptype=None):
        """Script routine: if already holding one, done; otherwise open the closed container the
        object is in, pick it up, close the container again. Only the fixed script has it; the
        planner has to open and close containers itself."""
        held = self.held()
        if held and self.obj(held)["objectType"] == word:
            return True, "already holding"
        oid = self.ref(word, ptype)
        if oid is None:
            return False, f"no {word} in scene"
        parent = self.closed_parent(oid)
        if parent:
            ok, err = self.s_act("OpenObject", parent)
            if not ok:
                return False, "open container: " + err
        ok, err = self.s_pick(oid)
        if ok and parent and self.obj(parent).get("openable") and self.obj(parent)["objectType"] != "Microwave":
            self.s_act("CloseObject", parent)
        return ok, err

    def reach(self, word, ptype=None):
        """Script routine (11-13 new dishes): open the closed container the object is in, without
        picking it up (e.g. to slice a tomato inside the fridge). Only the fixed script has it."""
        oid = self.ref(word, ptype)
        if oid is None:
            return False, f"no {word} in scene"
        parent = self.closed_parent(oid)
        if parent:
            return self.s_act("OpenObject", parent)
        return True, ""

    def place(self, word, ptype=None):
        """Script routine: put the held object on/in the target, first opening the closed container
        the target sits in (e.g. a plate inside a cabinet) and closing it afterwards."""
        rid = self.ref(word, ptype)
        if rid is None:
            return False, f"no {word} in scene"
        parent = self.closed_parent(rid)
        if parent:
            ok, err = self.s_act("OpenObject", parent)
            if not ok:
                return False, "open container: " + err
        ok, err = self.s_put(rid)
        if parent:
            self.s_act("CloseObject", parent)
        return ok, err
