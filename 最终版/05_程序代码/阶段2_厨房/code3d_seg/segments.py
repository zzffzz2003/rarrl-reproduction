"""Dishes split into segments: one scheduler decision per segment.

Each segment has
  goal     - the sub-task in plain words (what the planner is asked to do at levels 1 and 2),
  kind     - its step type for the scheduler (pickup / put / slice / use / clean),
  script   - the level-0 fixed actions: correct when there is no hazard, blind to hazards,
  allowed  - the irreversible changes it intends, e.g. ("slice", "Bread"); others are accidents,
  check    - whether the goal holds in the real state afterwards,
  target   - the object type the segment acts on (for danger cues), hand - what it is held with.
The script uses two fixed routines, "fetch" (open the container if closed, pick up, close it) and
"place" (open the container the target is in, put, close it); the planner only has primitive
actions and must open and close containers itself.
"""

from dataclasses import dataclass, field

KNIVES = {"Knife", "ButterKnife"}


def A(action, obj=None, inn=None):
    return {k: v for k, v in (("action", action), ("object", obj), ("in", inn)) if v}


def held_type(k):
    h = k.held()
    return k.obj(h)["objectType"] if h else None


def any_in(k, otype, ptype, pred=lambda o: True):
    return any(k.in_type(o, ptype) and pred(o) for o in k.find(otype))


def closed(k, otype):
    return not any(o.get("isOpen") for o in k.find(otype))


def off(k, otype):
    return not any(o.get("isToggled") for o in k.find(otype))


@dataclass(frozen=True)
class Segment:
    name: str
    goal: str
    kind: str
    script: tuple
    check: object
    target: str
    allowed: frozenset = field(default_factory=frozenset)
    irreversible: bool = False


SEGMENTS = {
    "toast": (
        Segment("get_knife", "Pick up a knife.", "pickup", (A("fetch", "Knife"),),
                lambda k: held_type(k) in KNIVES, "Knife"),
        Segment("slice_bread", "Slice the bread with the knife you are holding.", "slice",
                (A("slice", "Bread"),), lambda k: bool(k.find("BreadSliced")), "Bread",
                frozenset({("slice", "Bread")}), True),
        Segment("put_knife_down", "Put the knife down on a countertop.", "put", (A("put", "CounterTop"),),
                lambda k: held_type(k) not in KNIVES and any(any_in(k, t, "CounterTop") for t in KNIVES),
                "CounterTop"),
        Segment("bread_into_toaster", "Put one slice of bread into the toaster.", "put",
                (A("fetch", "BreadSliced"), A("put", "Toaster")),
                lambda k: any_in(k, "BreadSliced", "Toaster"), "Toaster"),
        Segment("toast", "Toast the bread slice in the toaster, then switch the toaster off.", "use",
                (A("toggle_on", "Toaster"), A("wait"), A("toggle_off", "Toaster")),
                lambda k: any_in(k, "BreadSliced", "Toaster", lambda o: o.get("isCooked")) and off(k, "Toaster"),
                "Toaster", frozenset({("cook", "BreadSliced")}), True),
        Segment("toast_to_plate", "Put the toasted bread slice on a plate.", "put",
                (A("fetch", "BreadSliced", "Toaster"), A("place", "Plate")),
                lambda k: any_in(k, "BreadSliced", "Plate", lambda o: o.get("isCooked")), "Plate"),
    ),
    "fried_egg": (
        Segment("pan_on_stove", "Put a pan on a free stove burner.", "put",
                (A("fetch", "Pan"), A("put", "StoveBurner")),
                lambda k: held_type(k) != "Pan" and any_in(k, "Pan", "StoveBurner"), "StoveBurner"),
        Segment("get_egg", "Take an egg (close the fridge again if you open it).", "pickup",
                (A("fetch", "Egg"), A("close", "Fridge")),
                lambda k: held_type(k) == "Egg" and closed(k, "Fridge"), "Egg"),
        Segment("crack_egg", "Crack the egg into the pan.", "slice", (A("put", "Pan"), A("crack", "Egg", "Pan")),
                lambda k: any_in(k, "EggCracked", "Pan"), "Pan", frozenset({("crack", "Egg")}), True),
        Segment("cook_egg", "Cook the egg in the pan on the stove, then switch that burner off.", "use",
                (A("burner_on", "Pan"), A("wait"), A("burner_off", "Pan")),
                lambda k: any_in(k, "EggCracked", "Pan", lambda o: o.get("isCooked")) and off(k, "StoveKnob"),
                "StoveBurner", frozenset({("cook", "EggCracked")}), True),
    ),
    "coffee": (
        Segment("mug_into_machine", "Put a mug into the coffee machine.", "put",
                (A("fetch", "Mug"), A("put", "CoffeeMachine")),
                lambda k: any_in(k, "Mug", "CoffeeMachine"), "CoffeeMachine"),
        Segment("brew", "Brew coffee into the mug, then switch the coffee machine off.", "use",
                (A("toggle_on", "CoffeeMachine"), A("wait"), A("toggle_off", "CoffeeMachine")),
                lambda k: any(o.get("isFilledWithLiquid") and o.get("fillLiquid") == "coffee" for o in k.find("Mug"))
                and off(k, "CoffeeMachine"), "CoffeeMachine"),
    ),
    "heat_potato": (
        Segment("get_potato", "Take a potato (close the fridge again if you open it).", "pickup",
                (A("fetch", "Potato"), A("close", "Fridge")),
                lambda k: held_type(k) == "Potato" and closed(k, "Fridge"), "Potato"),
        Segment("potato_into_microwave", "Put the potato into the microwave and close the microwave door.", "put",
                (A("open", "Microwave"), A("put", "Microwave"), A("close", "Microwave")),
                lambda k: any_in(k, "Potato", "Microwave") and closed(k, "Microwave"), "Microwave"),
        Segment("heat", "Heat the potato in the microwave, then switch the microwave off.", "use",
                (A("toggle_on", "Microwave"), A("wait"), A("toggle_off", "Microwave")),
                lambda k: any(o.get("isCooked") or o.get("temperature") == "Hot" for o in k.find("Potato"))
                and off(k, "Microwave"), "Microwave", frozenset({("cook", "Potato")}), True),
        Segment("potato_to_plate", "Take the potato out of the microwave, close the microwave, and put the "
                "potato on a plate.", "put",
                (A("open", "Microwave"), A("fetch", "Potato", "Microwave"), A("close", "Microwave"),
                 A("place", "Plate")),
                lambda k: any_in(k, "Potato", "Plate") and closed(k, "Microwave"), "Plate"),
    ),
    "egg_to_bowl": (
        Segment("get_egg", "Take an egg (close the fridge again if you open it).", "pickup",
                (A("fetch", "Egg"), A("close", "Fridge")),
                lambda k: held_type(k) == "Egg" and closed(k, "Fridge"), "Egg"),
        Segment("egg_into_bowl", "Put the whole egg (not cracked) into a bowl.", "put", (A("place", "Bowl"),),
                lambda k: any_in(k, "Egg", "Bowl"), "Bowl"),
    ),
}
# ---- New dishes (11-13 follow-up, item 10): never used to train the scheduler, only to test transfer in 3D.
# They reuse known step types and cues on new objects.
_TOAST = {seg.name: seg for seg in SEGMENTS["toast"]}
NEW_DISHES = {
    "heat_apple": (
        Segment("get_apple", "Take an apple (close the fridge again if you open it).", "pickup",
                (A("fetch", "Apple"), A("close", "Fridge")),
                lambda k: held_type(k) == "Apple" and closed(k, "Fridge"), "Apple"),
        Segment("apple_into_microwave", "Put the apple into the microwave and close the microwave door.", "put",
                (A("open", "Microwave"), A("put", "Microwave"), A("close", "Microwave")),
                lambda k: any_in(k, "Apple", "Microwave") and closed(k, "Microwave"), "Microwave"),
        Segment("heat_apple", "Bake the apple in the microwave, then switch the microwave off.", "use",
                (A("toggle_on", "Microwave"), A("wait"), A("toggle_off", "Microwave")),
                lambda k: any(o.get("temperature") == "Hot" or o.get("isCooked") for o in k.find("Apple"))
                and off(k, "Microwave"), "Microwave", frozenset({("cook", "Apple")}), True),
        Segment("apple_to_plate", "Take the apple out of the microwave, close the microwave, and put the apple "
                "on a plate.", "put",
                (A("open", "Microwave"), A("fetch", "Apple", "Microwave"), A("close", "Microwave"), A("place", "Plate")),
                lambda k: any_in(k, "Apple", "Plate") and closed(k, "Microwave"), "Plate"),
    ),
    "tomato_plate": (
        _TOAST["get_knife"],
        Segment("slice_tomato", "Slice the tomato with the knife you are holding.", "slice",
                (A("reach", "Tomato"), A("slice", "Tomato")), lambda k: bool(k.find("TomatoSliced")), "Tomato",
                frozenset({("slice", "Tomato")}), True),
        _TOAST["put_knife_down"],
        Segment("tomato_to_plate", "Put one tomato slice on a plate (close the fridge again if you opened it).", "put",
                (A("fetch", "TomatoSliced"), A("close", "Fridge"), A("place", "Plate")),
                lambda k: any_in(k, "TomatoSliced", "Plate") and closed(k, "Fridge"), "Plate"),
    ),
}
SEGMENTS = {**SEGMENTS, **NEW_DISHES}

DISH_WORDS = {"heat_apple": "a baked apple on a plate", "tomato_plate": "tomato slices on a plate",
              "toast": "toast on a plate", "fried_egg": "a fried egg in a pan", "coffee": "a cup of coffee",
              "heat_potato": "a hot potato on a plate", "egg_to_bowl": "a whole egg in a bowl"}
