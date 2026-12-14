"""AI2-THOR 5.0.0 wrapper. code3d/kitchen3d.py builds the kitchen executor on this class.

It was first written for simple pick-and-place tasks; the helpers that restore task files are not
used by the kitchen experiment. Original notes:

Decision points mirror the abstract environment: choose and reach the target object (navigate +
inspect), pick it up, choose and reach the receptacle (carry), and place it (deliver).

The executor's weakness is language grounding: it maps instruction words to object types by
keyword overlap only. Reasoning (the LLM) helps by choosing among the same candidate list.
Navigation is abstracted to teleporting onto an interactable pose, as in region-level Navigate(r).
"""

import math
import re

from ai2thor.controller import Controller
from ai2thor.platform import Linux64

STOP = {"the", "a", "an", "of", "to", "in", "on", "into", "onto", "and", "it", "put", "place", "pick",
        "up", "take", "move", "grab", "set", "then", "from", "with", "at", "that", "is", "for"}


def words(text):
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]


def type_words(object_type):
    """'CounterTop' -> ['counter', 'top']; 'SinkBasin' -> ['sink', 'basin']."""
    return [w.lower() for w in re.findall(r"[A-Z][a-z]*", object_type)]


class Thor:
    def __init__(self, width=300, height=300, keep_unlisted=True):
        # keep_unlisted=False removes movable objects that the task file does not list.
        self.keep_unlisted = keep_unlisted
        self.target_id = self.receptacle_id = None
        self.used = set()
        self.controller = Controller(platform=Linux64, x_display="0", width=width, height=height,
                                     gridSize=0.25, visibilityDistance=1.5)

    @property
    def objects(self):
        return self.controller.last_event.metadata["objects"]

    def step(self, **action):
        event = self.controller.step(**action)
        return event.metadata["lastActionSuccess"], event.metadata.get("errorMessage", "")

    def reset(self, task):
        """Load the scene and restore ALFRED's object poses where possible. Returns diagnostics.

        ALFRED object names (e.g. 'Vase_23b546a6') do not exist in AI2-THOR 5.0.0, so each ALFRED
        pose is assigned to an object of the same type in the current scene. If restoring still
        fails, the scene is reloaded with its default layout, which hosts the task as long as the
        target and receptacle types exist. The layout used is reported."""
        self.controller.reset(scene=task["scene"])
        free = {}
        for o in self.objects:
            if o["pickupable"] or o.get("moveable"):
                free.setdefault(o["objectType"], []).append(o["name"])
        poses = []
        for p in task["object_poses"]:
            kind = p["objectName"].split("_")[0]
            if free.get(kind):
                poses.append({"objectName": free[kind].pop(0), "position": p["position"],
                              "rotation": p["rotation"]})
        if self.keep_unlisted:
            # SetObjectPoses removes every movable object that is not listed. ALFRED (built on
            # AI2-THOR 2.1.0) does not list objects that only became movable later, such as
            # microwaves, lamps, tables and bins, so keep every unlisted object in place, except
            # extra copies of a type ALFRED does list.
            listed = {p["objectName"].split("_")[0] for p in task["object_poses"]}
            for kind, names in free.items():
                if kind in listed:
                    continue
                for name in names:
                    o = next(x for x in self.objects if x["name"] == name)
                    poses.append({"objectName": name, "position": o["position"], "rotation": o["rotation"]})
        restored, error = self.step(action="SetObjectPoses", objectPoses=poses) if poses else (False, "no match")
        layout = "alfred"
        types = {o["objectType"] for o in self.objects}
        if not restored or task["target"] not in types:
            self.controller.reset(scene=task["scene"])
            layout = "default"
            types = {o["objectType"] for o in self.objects}
        if self.keep_unlisted:
            # Apply ALFRED's initial switch states (e.g. lamps start off; in 5.0.0 they start on).
            for spec in task.get("object_toggles", []):
                for o in self.objects:
                    if o["objectType"] == spec["objectType"] and o.get("toggleable") and o.get("isToggled") != spec["isOn"]:
                        self.step(action="ToggleObjectOn" if spec["isOn"] else "ToggleObjectOff",
                                  objectId=o["objectId"], forceAction=True)
        needed = task.get("requires") or [task["target"], task["receptacle"]]
        if task.get("task_type") == "pick_two_obj_and_place" and \
                sum(o["objectType"] == task["target"] for o in self.objects) < 2:
            needed = needed + ["__two_instances__"]
        return {"poses": len(task["object_poses"]), "names_matched": len(poses), "restored": restored,
                "restore_error": error[:120], "layout": layout,
                "solvable": all(t in types for t in needed if t)}

    # ----- candidate lists shown to the executor and to the LLM -----
    def _agent_position(self):
        return self.controller.last_event.metadata["agent"]["position"]

    def _describe(self, obj):
        parents = obj.get("parentReceptacles") or []
        where = ", ".join(sorted({p.split("|")[0] for p in parents})) or "floor/standalone"
        a = self._agent_position()
        distance = math.dist((a["x"], a["z"]), (obj["position"]["x"], obj["position"]["z"]))
        return {"id": obj["objectId"], "type": obj["objectType"], "on": where, "distance": round(distance, 1)}

    def candidates(self, kind):
        if kind == "pick":
            chosen = [o for o in self.objects if o["pickupable"]]
        else:
            chosen = [o for o in self.objects if o["receptacle"]]
        return sorted((self._describe(o) for o in chosen), key=lambda c: (c["type"], c["distance"]))

    LANDMARK_SKIP = {"Floor", "Wall", "Ceiling", "Window", "Curtains", "Painting", "Poster", "LightSwitch"}

    def candidates_detailed(self, kind):
        """Candidates with the information needed to tell same-type objects apart: what they are
        in or on, position, height and the nearest large landmark (C1b instance-level grounding)."""
        pool = [o for o in self.objects if (o["pickupable"] if kind == "pick" else o["receptacle"])]
        fixed = [o for o in self.objects if not o["pickupable"] and o["objectType"] not in self.LANDMARK_SKIP]
        a = self._agent_position()
        rows = []
        for o in pool:
            pos = o["position"]
            parents = o.get("parentReceptacles") or []
            near = [f for f in fixed if f["objectId"] != o["objectId"] and f["objectId"] not in parents]
            landmark = min(near, key=lambda f: math.dist((pos["x"], pos["z"]), (f["position"]["x"], f["position"]["z"])),
                           default=None)
            rows.append({
                "id": o["objectId"], "type": o["objectType"],
                "on": ", ".join(sorted({x.split("|")[0] for x in parents})) or "floor/standalone",
                "x": round(pos["x"], 2), "z": round(pos["z"], 2), "height": round(pos["y"], 2),
                "near": landmark["objectType"] if landmark else "-",
                "distance": round(math.dist((a["x"], a["z"]), (pos["x"], pos["z"])), 1),
            })
        return sorted(rows, key=lambda c: (c["type"], c["x"], c["z"]))

    # ----- the weak executor's own choice -----
    @staticmethod
    def executor_choice(instruction, candidates, kind):
        """Keyword grounding: highest word overlap between the instruction and the type name;
        for receptacles the words after the last 'in/on/into/onto/inside/to/at' count double. Ties: nearest."""
        text = instruction.lower()
        split = r"\b(?:in|on|into|onto|inside|to|at)\b"
        tail = re.split(split, text)[-1] if kind == "place" else text
        head = re.split(split, text)[0] if kind == "pick" else text
        focus = set(words(tail if kind == "place" else head))
        everything = set(words(text))

        def score(c):
            tw = type_words(c["type"])
            return (sum(2 * (w in focus) + (w in everything) for w in tw), -c["distance"])

        return max(range(len(candidates)), key=lambda i: score(candidates[i]))

    # ----- physical execution -----
    def go_to(self, object_id):
        event = self.controller.step(action="GetInteractablePoses", objectId=object_id)
        poses = event.metadata.get("actionReturn") or []
        if not poses:
            return False, "no interactable pose"
        a = self._agent_position()
        pose = min(poses, key=lambda p: math.dist((a["x"], a["z"]), (p["x"], p["z"])))
        return self.step(action="TeleportFull", x=pose["x"], y=pose["y"], z=pose["z"],
                         rotation={"x": 0, "y": pose["rotation"], "z": 0}, horizon=pose["horizon"],
                         standing=pose.get("standing", True))

    def pick(self, object_id):
        return self.step(action="PickupObject", objectId=object_id)

    def place(self, receptacle_id):
        obj = next(o for o in self.objects if o["objectId"] == receptacle_id)
        if obj.get("openable") and not obj.get("isOpen"):
            self.step(action="OpenObject", objectId=receptacle_id)
        return self.step(action="PutObject", objectId=receptacle_id)

    # ===== Executor v2 (after C1): more robust physics, used by C1b and C2 =====
    def obj(self, object_id):
        return next(o for o in self.objects if o["objectId"] == object_id)

    def nearest(self, object_type, point=None, pickupable=None):
        """Nearest object of a type to a point (default: the agent)."""
        if point is None:
            a = self._agent_position()
            point = (a["x"], a["y"], a["z"])
        pool = [o for o in self.objects if o["objectType"] == object_type
                and (pickupable is None or o["pickupable"] == pickupable)]
        if not pool:
            return None
        return min(pool, key=lambda o: math.dist(point, (o["position"]["x"], o["position"]["y"], o["position"]["z"])))["objectId"]

    def _poses(self, object_id):
        event = self.controller.step(action="GetInteractablePoses", objectId=object_id)
        poses = event.metadata.get("actionReturn") or []
        a = self._agent_position()
        return sorted(poses, key=lambda p: math.dist((a["x"], a["z"]), (p["x"], p["z"])))

    def _teleport(self, pose):
        return self.step(action="TeleportFull", x=pose["x"], y=pose["y"], z=pose["z"],
                         rotation={"x": 0, "y": pose["rotation"], "z": 0}, horizon=pose["horizon"],
                         standing=pose.get("standing", True))

    def go_to2(self, object_id):
        """Reach an interactable pose; if the object sits in a closed container, open it first."""
        poses = self._poses(object_id)
        if not poses:
            for parent in self.obj(object_id).get("parentReceptacles") or []:
                p = self.obj(parent)
                if p.get("openable") and not p.get("isOpen") and self._poses(parent):
                    self._teleport(self._poses(parent)[0])
                    self.step(action="OpenObject", objectId=parent, forceAction=True)
                    poses = self._poses(object_id)
                    break
        if not poses:
            return False, "no interactable pose"
        error = ""
        for pose in poses[:8]:  # a held object can block some poses (hand collision)
            ok, error = self._teleport(pose)
            if ok:
                return True, ""
        return False, error

    def pick2(self, object_id):
        ok, error = self.go_to2(object_id)
        if not ok:
            return False, error
        ok, error = self.step(action="PickupObject", objectId=object_id)
        if not ok:
            ok, error = self.step(action="PickupObject", objectId=object_id, forceAction=True)
        return ok, error

    def put2(self, receptacle_id, tries=6):
        """Try several interactable poses; open closed containers; fall back to forceAction."""
        held = self.controller.last_event.metadata["inventoryObjects"]
        if not held:
            return False, "nothing held"
        error = "no interactable pose"
        for pose in self._poses(receptacle_id)[:tries]:
            self._teleport(pose)
            r = self.obj(receptacle_id)
            if r.get("openable") and not r.get("isOpen"):
                self.step(action="OpenObject", objectId=receptacle_id, forceAction=True)
            for force in (False, True):
                ok, error = self.step(action="PutObject", objectId=receptacle_id, forceAction=force)
                if ok:
                    return True, ""
        return False, error

    def interact2(self, action, object_id):
        ok, error = self.go_to2(object_id)
        if not ok:
            return False, error
        ok, error = self.step(action=action, objectId=object_id)
        if not ok:
            ok, error = self.step(action=action, objectId=object_id, forceAction=True)
        return ok, error

    def execute(self, steps, task):
        """Run a typed step list. Each step: {"action": pickup|put|open|close|toggle_on|toggle_off,
        "object": <type>}. The target type resolves to the task's ground-truth instance when it is
        picked up; other types resolve to the nearest instance. Tracks whether the processing a task
        needs (heating, cooling, cleaning, lamp on) happened while the target was in place."""
        log, processed = [], False
        self.used = set()
        actions = {"open": "OpenObject", "close": "CloseObject", "toggle_on": "ToggleObjectOn",
                   "toggle_off": "ToggleObjectOff"}
        for step in steps[:30]:
            kind, otype = step.get("action"), step.get("object")
            if kind == "pickup":
                oid = self._resolve_pickup(otype, task)
            else:
                oid = self.nearest(otype)
            if oid is None:
                log.append({**step, "ok": False, "error": "type not in scene"})
                continue
            if kind == "pickup":
                ok, error = self.pick2(oid)
                if ok:
                    self.used.add(oid)
            elif kind == "put":
                ok, error = self.put2(oid)
            elif kind in actions:
                ok, error = self.interact2(actions[kind], oid)
            else:
                ok, error = False, "unknown action"
            log.append({**step, "ok": ok, "error": error[:80]})
            processed = processed or self.processing_done(task)
        return log, processed

    def _resolve_pickup(self, otype, task):
        """First pickup of the target type takes the expert's instance; later ones take the nearest
        unused instance (two-object tasks). A movable receptacle prefers the one holding the target."""
        if otype == task["target"]:
            if self.target_id and self.target_id not in self.used:
                return self.target_id
            pool = [o for o in self.objects if o["objectType"] == otype and o["pickupable"]
                    and o["objectId"] not in self.used]
            if not pool:
                return self.nearest(otype, pickupable=True)
            a = self._agent_position()
            return min(pool, key=lambda o: math.dist((a["x"], a["z"]), (o["position"]["x"], o["position"]["z"])))["objectId"]
        if otype == task.get("mrecep") and self.target_id:
            for parent in self.obj(self.target_id).get("parentReceptacles") or []:
                if parent.split("|")[0] == otype or self.obj(parent)["objectType"] == otype:
                    return parent
        return self.nearest(otype, pickupable=True)

    def processing_done(self, task):
        """Has the task's processing happened in the current state (checked after every step)?"""
        kind = task["task_type"]
        target = self.obj(self.target_id) if self.target_id else None
        if target is None:
            return False
        types = {o["objectId"]: o["objectType"] for o in self.objects}
        # Use the parents' object types: e.g. a sink basin's id is 'Sink|...|SinkBasin'.
        inside = {types.get(p, p.split("|")[-1]) for p in target.get("parentReceptacles") or []}
        if kind == "pick_heat_then_place_in_recep":
            return ("Microwave" in inside and any(o["objectType"] == "Microwave" and o.get("isToggled")
                                                  for o in self.objects)) or target.get("temperature") == "Hot"
        if kind == "pick_cool_then_place_in_recep":
            return "Fridge" in inside or target.get("temperature") == "Cold"
        if kind == "pick_clean_then_place_in_recep":
            return "SinkBasin" in inside and any(o["objectType"] == "Faucet" and o.get("isToggled")
                                                 for o in self.objects)
        if kind == "look_at_obj_in_light":
            held = [o["objectId"] for o in self.controller.last_event.metadata["inventoryObjects"]]
            return self.target_id in held and any(o["objectType"] == task["toggle"] and o.get("isToggled")
                                                  for o in self.objects)
        return True

    def task_done(self, task, processed):
        if task["task_type"] == "look_at_obj_in_light":
            return processed
        types = {o["objectId"]: o["objectType"] for o in self.objects}
        if task["task_type"] == "pick_two_obj_and_place":
            return sum(o["objectType"] == task["target"] and any(types.get(p) == task["receptacle"]
                       for p in o.get("parentReceptacles") or []) for o in self.objects) >= 2
        if task["task_type"] == "pick_and_place_with_movable_recep":
            target = self.obj(self.target_id) if self.target_id else None
            if not target:
                return False
            holders = [p for p in target.get("parentReceptacles") or [] if types.get(p) == task["mrecep"]]
            return any(types.get(q) == task["receptacle"]
                       for h in holders for q in self.obj(h).get("parentReceptacles") or [])
        receptacles = {o["objectId"] for o in self.objects if o["objectType"] == task["receptacle"]}
        target = self.obj(self.target_id) if self.target_id else None
        placed = bool(target and set(target.get("parentReceptacles") or []) & receptacles)
        return placed and processed

    def set_ground_truth(self, task):
        """Identify the expert's instances from ALFRED coordinates (same layout after restoring)."""
        self.target_id = self.nearest(task["target"], task.get("target_xyz"), pickupable=True) if task.get("target_xyz") \
            else self.nearest(task["target"], pickupable=True)
        self.receptacle_id = self.nearest(task["receptacle"], task.get("receptacle_xyz")) \
            if task.get("receptacle") and task.get("receptacle_xyz") else None
        return self.target_id, self.receptacle_id

    def goal_met(self, task):
        receptacles = {o["objectId"] for o in self.objects if o["objectType"] == task["receptacle"]}
        return any(o["objectType"] == task["target"] and set(o.get("parentReceptacles") or []) & receptacles
                   for o in self.objects)

    def stop(self):
        self.controller.stop()
