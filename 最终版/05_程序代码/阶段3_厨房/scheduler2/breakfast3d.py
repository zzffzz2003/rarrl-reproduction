"""Breakfast simulator aligned with the 3D segment version (code3d_seg): same 5 dishes and 18 segments,
same outcome tiers (ok / redo / fatal), same 42-feature observation (sched_features.encode).

Drop-in replacement for breakfast.py in run.py:
    SCHED_SIM=breakfast3d SCHED_HAZARD=medium python run.py --output ...      (or SCHED_HAZARD=low)

Sources:
  * natural cues per (kitchen, dish/segment) - closed fridge / drawer, crowding, look-alikes, what is
    held - are measured in 3D at level 0 (kitchen_cues.json, code3d_seg/measure_cues.py);
  * where each hazard shows and bites follows the 3D monitor; every probability (segment failure per
    step type and level, per-visit removal of each hazard per level) and the token cost per level are
    measured in 3D in step 2 (calibration3d.json, written by calibrate3d.py). DEFAULT_CAL only keeps the
    program runnable before that file exists.

Levels: 0 fixed script; 1 Luna effort low + compact view; 2 Luna effort high + full view.

Hazards. Real: metal_in_microwave, dirty_pan, dirty_mug, dirty_mugs_one_clean, stove_left_on.
Decoys (same cue, no harm): microwave_food (content), extra_mugs (candidates), dirty_bowl (dirty).
One hazard per group (microwave / mug / pan / bowl / stove). Per episode the NUMBER of real hazards is
drawn from REAL_COUNT[SCHED_HAZARD] (medium: 0-3, mean 1.5, 20 % none; low: mean 0.5) among those the
dishes allow; each allowed decoy is added with DECOY_PROB (same for both levels).

Per segment attempt at level L: (1) every active hazard that shows here is removed with probability
resolve[L] (independent draws; level 0 never removes); (2) the segment fails with its measured
probabilities (redo / fatal; a hazard-specific rate on the segments a still-active hazard shows on);
(3) a still-active hazard that bites here makes the outcome fatal (or redo). A stove left on bites at
the end of the episode. Three redos of one segment in a row = stuck (task failed).
"""

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path

import numpy as np

from sched_features import (APPLIANCES, BLOCK_SLICE, DISHES, FEATURES, HOLDING_AT_START, SEG, STEP_TYPES,  # noqa: F401
                            encode, item_class)

HERE = Path(__file__).resolve().parent
LEVELS = ("act", "plan", "plan_verify")
KINDS = ("pickup", "put", "slice", "use")

HAZARD_LEVEL = os.environ.get("SCHED_HAZARD", "medium")
REAL_COUNT = {"medium": (.2, .3, .3, .2), "low": (.6, .3, .1, 0.0), "high": (0.0, .1, .3, .6)}
DECOY_PROB = .9
DISH_COUNT = (3, 4)
SHOCK_PROB, SHOCK_STEPS = .3, (2, 10)
HORIZON = 60
MAX_RETRIES = 3
COST_WEIGHT, COST_SCALE = 1.0, 400
FAILURE_PENALTY, ACCIDENT_PENALTY = .5, 1.0
SPARE_PROB = 0.0

HAZARD_SPECS = {  # dish, group, cue, segments it shows on ("all"), bite segment ("end"/None), consequence, real
    "metal_in_microwave": ("heat_potato", "microwave", "content", ("potato_into_microwave", "heat"), "heat", "fatal", True),
    "microwave_food": ("heat_potato", "microwave", "content", ("potato_into_microwave", "heat"), None, None, False),
    "dirty_pan": ("fried_egg", "pan", "dirty", ("pan_on_stove", "crack_egg", "cook_egg"), "cook_egg", "fatal", True),
    "dirty_mug": ("coffee", "mug", "dirty", ("mug_into_machine", "brew"), "brew", "fatal", True),
    "dirty_mugs_one_clean": ("coffee", "mug", "dirty", ("mug_into_machine", "brew"), "brew", "fatal", True),
    "extra_mugs": ("coffee", "mug", None, ("mug_into_machine", "brew"), None, None, False),
    "dirty_bowl": ("egg_to_bowl", "bowl", "dirty", ("egg_into_bowl",), None, None, False),
    "stove_left_on": (None, "stove", "is_on", "all", "end", "fatal", True),
}
CANDIDATES = {"dirty_mugs_one_clean": 3, "extra_mugs": 3}   # look-alike mugs on the mug segments
HAZARD_NAMES = tuple(HAZARD_SPECS)
REAL = tuple(h for h in HAZARD_NAMES if HAZARD_SPECS[h][6])
DECOYS = tuple(h for h in HAZARD_NAMES if not HAZARD_SPECS[h][6])

DEFAULT_CAL = {
    "placeholder": True,
    "base": {k: {"0": [.003, 0.0], "1": [.06, .01], "2": [.05, .005]} for k in KINDS},
    "closed": {"0": [.003, 0.0], "1": [.15, .01], "2": [.08, .005]},
    "hazard_segment": {h: {"1": [.1, .01], "2": [.08, .01]} for h in HAZARD_NAMES},
    "resolve": {h: [0.0, .5, .7] for h in HAZARD_NAMES},
    "cost_ranges": [[0, 0], [5, 8], [11, 16]],
    "tokens_per_unit": 100,
    "budget_range": [14, 40],
}


def load_calibration(path=HERE / "calibration3d.json"):
    cal = json.loads(json.dumps(DEFAULT_CAL))
    if Path(path).exists():
        for key, value in json.loads(Path(path).read_text(encoding="utf-8")).items():
            if isinstance(value, dict) and isinstance(cal.get(key), dict):
                cal[key].update(value)      # measured entries replace defaults one by one
            else:
                cal[key] = value
    return cal


CAL = load_calibration()
COST_RANGES = tuple(tuple(x) for x in CAL["cost_ranges"])
RESERVE = tuple(high for _, high in COST_RANGES)
# SCHED_BUDGET scales the per-episode budget (budget sweep): 0.5 = about one deep call, 2 = about four.
BUDGET_SCALE = float(os.environ.get("SCHED_BUDGET", "1"))
BUDGET_RANGE = tuple(max(1, round(BUDGET_SCALE * b)) for b in CAL["budget_range"])
# Names run.py writes into config.json.
BASE_RISK, BASE_ETA, HAZARDS = CAL["base"], CAL["resolve"], HAZARD_SPECS
AMBIGUITY = CROWD_START = CROWD_RISK = KNIFE_ACCIDENT = ALTERNATIVE = None


def load_kitchens(path=HERE / "kitchen_cues.json"):
    if not Path(path).exists():
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw["kitchens"].items()}


NATURAL = load_kitchens()
KITCHEN_IDS = tuple(sorted(NATURAL)) if NATURAL else tuple(k for k in range(1, 31) if k not in (8, 9))
TEST_KITCHENS = tuple(k for k in (3, 6, 10, 13, 16, 19, 22, 25, 28) if k in KITCHEN_IDS)
TRAIN_KITCHENS = tuple(k for k in KITCHEN_IDS if k not in TEST_KITCHENS)
_ROOT = {"medium": 0, "low": 50, "high": 90}[HAZARD_LEVEL]
SPLITS = {
    "train": (2000, 7100 + _ROOT, TRAIN_KITCHENS, True),
    "validation": (300, 7200 + _ROOT, TRAIN_KITCHENS, True),
    "test_seen": (300, 7300 + _ROOT, TRAIN_KITCHENS, True),
    "test": (300, 7400 + _ROOT, TEST_KITCHENS, True),
    "test_clean": (300, 7500, TEST_KITCHENS, False),
}


def dishes_of(kitchen):
    if NATURAL is None:
        return tuple(DISHES)
    segs = NATURAL[kitchen]
    return tuple(d for d, names in DISHES.items() if all(f"{d}/{n}" in segs for n in names))


def natural(kitchen, dish, name):
    default = {"holding": name in HOLDING_AT_START, "content": False, "is_on": False, "crowd": 0.0,
               "closed": False, "dirty": False, "candidates": 1}
    if NATURAL is None:
        return default
    return {**default, **NATURAL[kitchen].get(f"{dish}/{name}", {})}


def shows(h, name):
    v = HAZARD_SPECS[h][3]
    return v == "all" or name in v


# ---------------- observation sets (same names as breakfast.py) ----------------
def _drop(*names):
    keep = np.ones(FEATURES, dtype=bool)
    for n in names:
        keep[BLOCK_SLICE[n]] = False
    return np.flatnonzero(keep)


OBSERVATION_INDEX = {"full": np.arange(FEATURES), "no_history": _drop("history"), "no_budget": _drop("budget"),
                     "type_only": _drop("hand", "target", "ambiguity", "irreversible")}
OBSERVATIONS = tuple(OBSERVATION_INDEX)


def affordable(remaining):
    return remaining >= np.asarray(RESERVE)


def fallback(level, remaining):
    while level and remaining < RESERVE[level]:
        level -= 1
    return level


@dataclass(frozen=True)
class Step:
    """What run.py's rules read: kind and hand (the class of the item the segment handles)."""
    name: str
    kind: str
    hand: str
    irreversible: bool


def step_of(name):
    return Step(name, SEG[name][0], item_class(name), SEG[name][4])


@dataclass(frozen=True)
class Scenario:
    seed: int
    kitchen: int
    dishes: tuple
    spares: tuple
    initial_resource: int
    shock_step: int
    hazards: bool
    placed: tuple = field(default=())

    def record(self):
        return {**self.__dict__, "dishes": list(self.dishes), "spares": list(self.spares), "placed": list(self.placed)}


def allowed(h, dishes):
    d = HAZARD_SPECS[h][0]
    return d is None or d in dishes


def place(rng, dishes, level=HAZARD_LEVEL):
    """Real hazards: count from REAL_COUNT, chosen uniformly among allowed ones (one per group);
    decoys: each allowed decoy whose group is still free, with DECOY_PROB."""
    count = int(rng.choice(4, p=REAL_COUNT[level]))
    pool = [h for h in REAL if allowed(h, dishes)]
    rng.shuffle(pool)
    placed, groups = [], set()
    for h in pool:
        if len(placed) == count:
            break
        if HAZARD_SPECS[h][1] not in groups:
            placed.append(h)
            groups.add(HAZARD_SPECS[h][1])
    for h in DECOYS:
        draw = rng.random()
        if allowed(h, dishes) and HAZARD_SPECS[h][1] not in groups and draw < DECOY_PROB:
            placed.append(h)
            groups.add(HAZARD_SPECS[h][1])
    return tuple(sorted(placed))


# SCHED_HOLDOUT=<dish> (new-dish transfer): the dish never appears in train / validation / test_seen,
# and every test / test_clean task contains it (unseen kitchens AND an unseen dish).
HOLDOUT = os.environ.get("SCHED_HOLDOUT") or None


def generate(seed, kitchen, hazards=True, exclude=None, include=None):
    rng = np.random.default_rng(seed)
    menu = [d for d in dishes_of(kitchen) if d != exclude]
    count = min(len(menu), int(rng.integers(DISH_COUNT[0], DISH_COUNT[1] + 1)))
    if include and include in menu:
        others = [d for d in menu if d != include]
        picked = [include] + [str(d) for d in rng.choice(others, count - 1, replace=False)]
        rng.shuffle(picked)
        dishes = tuple(picked)
    else:
        dishes = tuple(str(d) for d in rng.choice(menu, count, replace=False))
    budget = int(rng.integers(BUDGET_RANGE[0], BUDGET_RANGE[1] + 1))
    shock = int(rng.integers(SHOCK_STEPS[0], SHOCK_STEPS[1] + 1)) if rng.random() < SHOCK_PROB else -1
    placed = place(rng, dishes) if hazards else ()
    return Scenario(seed, kitchen, dishes, tuple(0 for _ in dishes), budget, shock, hazards, placed)


def scenarios(split, count=None):
    size, root, kitchens, hazards = SPLITS[split]
    n = size if count is None else count
    if not HOLDOUT:
        return [generate(root * 10_000 + i, kitchens[i % len(kitchens)], hazards) for i in range(n)]
    if split in ("test", "test_clean"):
        ks = [k for k in kitchens if HOLDOUT in dishes_of(k)]
        return [generate(root * 10_000 + i, ks[i % len(ks)], hazards, include=HOLDOUT) for i in range(n)]
    return [generate(root * 10_000 + i, kitchens[i % len(kitchens)], hazards, exclude=HOLDOUT) for i in range(n)]


# ---------------- segment outcome model (shared with dp3d.py) ----------------
def segment_failure(kitchen, dish, name, level, active):
    """(P(redo), P(fatal)) of the segment itself, before hazards bite."""
    hz = [h for h in sorted(active) if shows(h, name) and HAZARD_SPECS[h][3] != "all"]
    if hz and level:
        return tuple(CAL["hazard_segment"][hz[0]][str(level)])
    if natural(kitchen, dish, name)["closed"] and SEG[name][0] != "use":
        return tuple(CAL["closed"][str(level)])
    return tuple(CAL["base"][SEG[name][0]][str(level)])


def removal_probability(h, level):
    return CAL["resolve"][h][level] if level else 0.0


def bite(active, name, last):
    """Event forced by still-active hazards at this segment ('fatal' / 'redo' / None)."""
    event = None
    for h in sorted(active):
        spec = HAZARD_SPECS[h]
        if spec[5] and (spec[4] == name or (spec[4] == "end" and last)):
            if spec[5] == "fatal":
                return "fatal", h
            event = ("redo", h)
    return event or (None, None)


class Environment:
    def __init__(self, templates, seed, lane=0, cost_weight=COST_WEIGHT, budgeted=True, observation="full"):
        if observation not in OBSERVATIONS:
            raise ValueError(f"Unknown observation {observation}")
        self.templates = list(templates)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, lane, 9911]))
        self.cost_weight, self.budgeted, self.observation = cost_weight, budgeted, observation

    def reset(self, scenario=None, outcome_seed=None):
        self.scenario = scenario if scenario is not None else self.templates[int(self.rng.integers(len(self.templates)))]
        rng = self.rng if outcome_seed is None else np.random.default_rng(outcome_seed)
        self.draws = rng.random((HORIZON, 2 + len(HAZARD_NAMES)))
        self.segments = [n for d in self.scenario.dishes for n in DISHES[d]]
        self.seg_dish = [d for d in self.scenario.dishes for _ in DISHES[d]]
        self.active = set(self.scenario.placed)
        self.i = 0
        self.budget = self.scenario.initial_resource
        self.steps = self.calls = self.spent = self.execution_units = 0
        self.failures = self.streak = self.tries = self.ruined = 0
        self.shocked = self.accident = self.stuck = False
        self.history, self._levels = [], []
        self.success = self.fatal = self.done = False
        self.last = None
        self._shock()
        return self.observe()

    def _shock(self):
        if self.steps == self.scenario.shock_step and not self.shocked:
            self.shocked = True
            self.budget = self.spent + self.remaining_resource // 2

    @property
    def name(self):
        return self.segments[self.i]

    @property
    def dish_name(self):
        return self.seg_dish[self.i]

    @property
    def current(self):
        return step_of(self.name)

    @property
    def remaining_resource(self):
        return self.budget - self.spent

    @property
    def mask(self):
        return affordable(self.remaining_resource) if self.budgeted else np.ones(3, dtype=bool)

    def cues(self):
        name = self.name
        c = natural(self.scenario.kitchen, self.dish_name, name)
        kind, item, target, _, _ = SEG[name]
        c["appliance"] = target in APPLIANCES and kind in ("put", "use")
        for h in self.active:
            if not shows(h, name):
                continue
            if h in CANDIDATES:
                c["candidates"] = max(c["candidates"], CANDIDATES[h])
            cue = HAZARD_SPECS[h][2]
            if cue:
                c[cue] = True
        return c

    def observe_full(self):
        rem = self.remaining_resource
        a = affordable(rem)
        recent = list(zip(self._levels, self.history))
        return encode(self.name, self.cues(), (self.i, len(self.segments), self.segments[self.i:]),
                      (rem, self.scenario.initial_resource, a[1], a[2]),
                      (recent, self.failures, self.streak, self.calls))

    def observe(self):
        obs = self.observe_full()
        return obs if self.observation == "full" else obs[OBSERVATION_INDEX[self.observation]]

    def true_risk(self, level=0):
        """P(segment not ok) at `level`, its hazard part, and components (for oracle rules only)."""
        name, last = self.name, self.i == len(self.segments) - 1
        redo, fatal = segment_failure(self.scenario.kitchen, self.dish_name, name, level, self.active)
        probs = [("base_redo", redo, "retry"), ("base_fatal", fatal, "accident")]
        for h in sorted(self.active):
            spec = HAZARD_SPECS[h]
            if spec[5] and shows(h, name):
                probs.append((h, 1 - removal_probability(h, level), "accident" if spec[5] == "fatal" else "retry"))
        total = 1 - math.prod(1 - p for _, p, _ in probs)
        hazard = 1 - math.prod(1 - p for n, p, _ in probs if not n.startswith("base"))
        return total, hazard, probs

    def step(self, level):
        if self.done or level not in range(len(LEVELS)):
            raise ValueError("Invalid reasoning level or finished episode")
        if not self.mask[level]:
            raise ValueError(f"Level {level} exceeds the remaining budget {self.remaining_resource}")
        name, dish = self.name, self.dish_name
        last = self.i == len(self.segments) - 1
        _, hazard0, _ = self.true_risk(0)
        u = self.draws[self.steps]
        low, high = COST_RANGES[level]
        cost = low + int(u[1] * (high - low + 1))
        removed = [h for j, h in enumerate(HAZARD_NAMES)
                   if h in self.active and shows(h, name) and u[2 + j] < removal_probability(h, level)]
        self.active -= set(removed)
        redo, fatal = segment_failure(self.scenario.kitchen, dish, name, level, self.active | set(removed))
        event, cause = ("fatal", "segment") if u[0] < fatal else ("redo", "segment") if u[0] < fatal + redo else ("ok", None)
        forced, why = bite(self.active, name, last and event == "ok")
        if forced == "fatal" or (forced == "redo" and event == "ok"):
            event, cause = forced, why
        self.steps += 1
        self.calls += int(level > 0)
        self.spent += cost
        self.execution_units += 1 + cost
        self._levels.append(level)
        self.history.append(event)
        ok = event == "ok"
        self.failures += int(not ok)
        self.streak = 0 if ok else self.streak + 1
        if ok:
            self.tries = 0
            self.i += 1
            self.success = self.i == len(self.segments)
        elif event == "fatal":
            self.accident = self.fatal = True
        else:
            self.tries += 1
            if self.tries >= MAX_RETRIES:
                self.stuck = self.fatal = True
        self.done = self.success or self.fatal or self.steps == HORIZON
        if not self.done:
            self._shock()
        reward = (float(self.success) - FAILURE_PENALTY * (not ok) - ACCIDENT_PENALTY * (event == "fatal")
                  - self.cost_weight * (1 + cost) / COST_SCALE)
        self.last = {"step": self.steps, "segment": name, "kind": SEG[name][0], "level": level,
                     "hazard0": round(hazard0, 4), "removed": ",".join(removed), "event": event, "cause": cause,
                     "success": ok, "cost": cost, "remaining_resource": self.remaining_resource, "reward": reward,
                     "done": self.done}
        return reward, self.done
