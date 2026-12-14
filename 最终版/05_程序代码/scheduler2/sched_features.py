"""Shared scheduler observation (42 features) for the abstract simulator AND the 3D kitchen.

Both sides call encode() with the same raw cues, so one state gives one vector. The raw cues are
defined so that each can be read from AI2-THOR metadata (see code3d_seg/obs3d.py) and simulated
in breakfast3d.py. Segment specs mirror code3d_seg/segments.py (5 dishes, 18 segments).

Raw cues of the coming segment (all task-agnostic: no dish or segment name reaches the vector):
  kind          step type: pickup / put / slice / use (move, clean exist as slots but are unused)
  holding       the robot holds something now
  item_class    what the segment handles: None / "item" / "fragile" / "knife"
  appliance     the target is an appliance (Toaster, StoveBurner, CoffeeMachine, Microwave, SinkBasin)
  content       an appliance target holds something other than the segment's own item
  is_on         the target is switched on, or any stove burner is on
  crowd         0..1, items per m^2 on a target surface / CROWD_FULL (counter, table, plate, bowl)
  closed        the item or the destination sits inside a closed container (not on use segments)
  dirty         the item, or the vessel the segment uses, is dirty
  candidates    look-alikes of the item in the kitchen (1 = unique)
  irreversible  the segment makes an irreversible change (slice, crack, cook)
"""

import numpy as np

STEP_TYPES = ("move", "pickup", "put", "slice", "use", "clean")
HISTORY = 4
BLOCKS = {"type": 6, "progress": 3, "budget": 4, "hand": 3, "target": 6, "ambiguity": 3,
          "irreversible": 2, "history": 3 * HISTORY + 3}
_offsets = np.cumsum([0] + list(BLOCKS.values()))
BLOCK_SLICE = {name: slice(int(a), int(b)) for name, a, b in zip(BLOCKS, _offsets, _offsets[1:])}
FEATURES = int(_offsets[-1])

APPLIANCES = {"Toaster", "StoveBurner", "CoffeeMachine", "Microwave", "SinkBasin"}
SURFACES = {"CounterTop", "DiningTable", "Plate", "Bowl"}
FRAGILE = {"Egg", "EggCracked", "Mug", "Cup", "Plate", "Bowl"}
KNIVES = {"Knife", "ButterKnife"}
CANDIDATE_TYPES = {"Mug", "Cup", "Knife", "ButterKnife", "Egg", "Potato", "Pan", "Pot", "Plate", "Bowl"}
CROWD_FULL = 20.0   # items per m^2 that count as fully crowded (calibrated in measure_cues.py)

# name: (kind, item type, target type, vessel type or None, irreversible)
SEG = {
    "get_knife": ("pickup", "Knife", "Knife", None, False),
    "slice_bread": ("slice", "Bread", "Bread", None, True),
    "put_knife_down": ("put", "Knife", "CounterTop", None, False),
    "bread_into_toaster": ("put", "BreadSliced", "Toaster", None, False),
    "toast": ("use", "BreadSliced", "Toaster", None, True),
    "toast_to_plate": ("put", "BreadSliced", "Plate", None, False),
    "pan_on_stove": ("put", "Pan", "StoveBurner", "Pan", False),
    "get_egg": ("pickup", "Egg", "Egg", None, False),
    "crack_egg": ("slice", "Egg", "Pan", "Pan", True),
    "cook_egg": ("use", "EggCracked", "StoveBurner", "Pan", True),
    "mug_into_machine": ("put", "Mug", "CoffeeMachine", "Mug", False),
    "brew": ("use", "Mug", "CoffeeMachine", "Mug", False),
    "get_potato": ("pickup", "Potato", "Potato", None, False),
    "potato_into_microwave": ("put", "Potato", "Microwave", None, False),
    "heat": ("use", "Potato", "Microwave", None, True),
    "potato_to_plate": ("put", "Potato", "Plate", None, False),
    "egg_into_bowl": ("put", "Egg", "Bowl", "Bowl", False),
    # new dishes (3D transfer test only; not part of DISHES, so never in training)
    "get_apple": ("pickup", "Apple", "Apple", None, False),
    "apple_into_microwave": ("put", "Apple", "Microwave", None, False),
    "heat_apple": ("use", "Apple", "Microwave", None, True),
    "apple_to_plate": ("put", "Apple", "Plate", None, False),
    "slice_tomato": ("slice", "Tomato", "Tomato", None, True),
    "tomato_to_plate": ("put", "TomatoSliced", "Plate", None, False),
}
DISHES = {
    "toast": ("get_knife", "slice_bread", "put_knife_down", "bread_into_toaster", "toast", "toast_to_plate"),
    "fried_egg": ("pan_on_stove", "get_egg", "crack_egg", "cook_egg"),
    "coffee": ("mug_into_machine", "brew"),
    "heat_potato": ("get_potato", "potato_into_microwave", "heat", "potato_to_plate"),
    "egg_to_bowl": ("get_egg", "egg_into_bowl"),
}
NEW_DISHES = {
    "heat_apple": ("get_apple", "apple_into_microwave", "heat_apple", "apple_to_plate"),
    "tomato_plate": ("get_knife", "slice_tomato", "put_knife_down", "tomato_to_plate"),
}
# What the robot holds when the segment starts, on the no-failure path (the knife is held while slicing).
HOLDING_AT_START = {"slice_bread", "put_knife_down", "slice_tomato"}


def item_class(name):
    t = SEG[name][1]
    if t in KNIVES or name in ("slice_bread", "slice_tomato"):
        return "knife"
    if t in FRAGILE:
        return "fragile"
    return "item"


def kind(name):
    return SEG[name][0]


def risk_type(name):
    """Risky by step type alone (never by hazard): slicing, appliances, putting a fragile or a knife."""
    k = kind(name)
    return k in ("slice", "use") or (k == "put" and item_class(name) in ("fragile", "knife"))


def encode(name, cues, progress, budget, history):
    """name: segment name; cues: dict of the raw cues above (holding, appliance, content, is_on,
    crowd, closed, dirty, candidates); progress: (segments done, total segments, names of the remaining
    segments incl. this one); budget: (remaining, initial, afford level 1, afford level 2);
    history: (list of (level, outcome) with outcome in ok/redo, failures, streak, calls)."""
    obs = np.zeros(FEATURES, dtype=np.float32)
    b = BLOCK_SLICE
    obs[b["type"].start + STEP_TYPES.index(kind(name))] = 1
    done, total, remaining = progress
    obs[b["progress"]] = (done / total, len(remaining) / 25, sum(map(risk_type, remaining)) / 10)
    rem, initial, a1, a2 = budget
    obs[b["budget"]] = (rem / initial, rem / 100, a1, a2)
    cls = item_class(name)
    obs[b["hand"]] = (bool(cues["holding"]), cls == "fragile", cls == "knife")
    obs[b["target"]] = (bool(cues["appliance"]), bool(cues["content"]), bool(cues["is_on"]),
                        float(np.clip(cues["crowd"], 0, 1)), bool(cues["closed"]), bool(cues["dirty"]))
    # tools: one appliance per function in this kitchen task set; indirect: segment goals are direct.
    obs[b["ambiguity"]] = (min(cues["candidates"], 3) / 3, 1 / 2, 0.0)
    obs[b["irreversible"]] = (SEG[name][4], 0.0)   # spare: none (an irreversible loss is fatal)
    recent, failures, streak, calls = history
    start = b["history"].start
    recent = recent[-HISTORY:]
    for j, (level, outcome) in enumerate(recent, start=HISTORY - len(recent)):
        obs[start + 3 * j: start + 3 * j + 3] = (level / 2, outcome == "redo", 0.0)
    obs[start + 3 * HISTORY: b["history"].stop] = (failures / 5, streak / 3, calls / 10)
    return obs
