"""3D -> scheduler observation: read the raw cues of the coming segment from AI2-THOR metadata and
encode them with the SAME function as the abstract simulator (scheduler2/sched_features.py).

    view = SchedulerView(env, initial_budget=40, reserve=(0, 12, 16))
    obs, cues = view.observe()          # before env.step(level)
    record = env.step(level); view.record(level, record)

Only real 3D state is read; no hazard flag or hidden truth is used.
"""

from sched_features import (APPLIANCES, CANDIDATE_TYPES, CROWD_FULL, SEG, SURFACES, encode)

# Which container the segment's item is expected in (to pick the right instance of e.g. BreadSliced).
ITEM_IN = {"toast": "Toaster", "toast_to_plate": "Toaster", "heat": "Microwave", "potato_to_plate": "Microwave",
           "heat_apple": "Microwave", "apple_to_plate": "Microwave",
           "cook_egg": "Pan", "brew": "CoffeeMachine"}
VESSEL_IN = {"brew": "CoffeeMachine"}


def _type(k, oid):
    o = k.obj(oid) if oid else None
    return o["objectType"] if o else None


def read_cues(k, name):
    kind, item, target, vessel, _ = SEG[name]
    held = k.held()
    item_id = held if held and _type(k, held) == item else k.resolve(item, ITEM_IN.get(name))
    if kind in ("pickup", "slice") and target == item:
        target_id = item_id
    elif target == "StoveBurner":
        pan = k.resolve("Pan")
        target_id = (k.burner_under(pan) if pan else None) or k.free_burner()
    else:
        target_id = k.resolve(target)
    t = k.obj(target_id) if target_id else {}
    tt = t.get("objectType")
    skip = {item_id, held}
    contents = [x for x in t.get("receptacleObjectIds") or []
                if x not in skip and _type(k, x) not in (item, "StoveBurner", None)]
    appliance = tt in APPLIANCES and kind in ("put", "use")
    # Only appliances: a surface always holds things (that is what `crowd` measures).
    content = bool(contents) and appliance and tt != "StoveBurner"
    is_on = bool(t.get("isToggled")) or any(o.get("isToggled") for o in k.find("StoveKnob"))
    crowd = 0.0
    if tt in SURFACES and kind == "put":
        size = t.get("axisAlignedBoundingBox", {}).get("size", {})
        area = max(size.get("x", 0) * size.get("z", 0), 1e-3)
        crowd = min(1.0, len(contents) / area / CROWD_FULL)
    # Not on 'use' segments: there the item is meant to be inside the closed appliance (e.g. heating).
    closed = kind != "use" and (bool(item_id and item_id != held and k.closed_parent(item_id)) or bool(
        kind == "put" and target_id and tt in ("Plate", "Bowl", "Pan", "Pot") and k.closed_parent(target_id)))
    dirty_ids = [item_id] + ([k.resolve(vessel, VESSEL_IN.get(name))] if vessel else [])
    dirty = any(oid and (k.obj(oid) or {}).get("isDirty") for oid in dirty_ids)
    candidates = len(k.find(item)) if item in CANDIDATE_TYPES else 1
    return {"holding": held is not None, "appliance": appliance, "content": content, "is_on": is_on,
            "crowd": round(crowd, 3), "closed": closed, "dirty": bool(dirty), "candidates": candidates,
            "raw_items_on_target": len(contents), "target": tt}


class SchedulerView:
    """Budget and history bookkeeping around a SegmentEnv, in the abstract simulator's units."""

    def __init__(self, env, initial_budget, reserve, tokens_per_unit=100):
        self.env, self.initial, self.reserve, self.tpu = env, initial_budget, reserve, tokens_per_unit
        self.spent = 0
        self.levels = []

    @property
    def remaining(self):
        return self.initial - self.spent

    def observe(self):
        env = self.env
        name = env.current()[1].name
        cues = read_cues(env.k, name)
        remaining = [s.name for _, s in env.segments[env.i:]]
        outcomes = [(r["level"], r["outcome"]) for r in env.history]
        failures = sum(o != "ok" for _, o in outcomes)
        streak = 0
        for _, o in reversed(outcomes):
            if o == "ok":
                break
            streak += 1
        calls = sum(level > 0 for level, _ in outcomes)
        budget = (self.remaining, self.initial, self.remaining >= self.reserve[1], self.remaining >= self.reserve[2])
        obs = encode(name, cues, (env.i, len(env.segments), remaining), budget,
                     (outcomes, failures, streak, calls))
        return obs, cues

    def record(self, level, record):
        call = record.get("call") or {}
        tokens = call.get("input_tokens", 0) + call.get("output_tokens", 0)
        self.spent += round(tokens / self.tpu) if level else 0
