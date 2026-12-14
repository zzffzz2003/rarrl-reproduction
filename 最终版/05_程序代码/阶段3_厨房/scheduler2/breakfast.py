"""Breakfast simulator for the risk-feature scheduler (11-13 plan, scenarios 1 + 3 + 4).

An episode cooks 3-4 dishes in one kitchen, 15-24 segments in all. Each segment has a step type
(move, pickup, put, slice, use an appliance, clean). Before the episode starts, hazards are placed
in the default layout at random: a closed drawer or cabinet, extra look-alike mugs or knives, a
dirty pan or mug, extra clutter on the counter or table, something already in the microwave
(a fork or harmless food), a full toaster or coffee machine, another burner left on. Some
episodes have none, some have several. With probability 0.3 the remaining budget is halved
partway through (scenario 4).

The scheduler sees only what 3D metadata gives: the step type, what is held, the state of the
target (appliance, has something inside, switched on, crowding, closed door, dirty), how many
look-alike candidates there are and whether the instruction is indirect, whether the step is
irreversible and whether a spare exists, plus budget and recent outcomes. It never sees whether
the thing in the microwave is metal, which candidate is right, or any probability.

Every segment has failure components (base risk plus one per active hazard). Reasoning level 1 or
2 removes a share eta of each component. A failure is
  retry    - the segment is attempted again (the hazard is still there),
  ruin     - the dish restarts from its first segment if a spare is left, otherwise the task fails,
  accident - a severe accident: the task fails at once.
A segment that fails MAX_RETRIES times in a row ends the task (the fixed script is stuck).
When a segment succeeds the hazard it carried is resolved (door opened, fork removed, ...).
"""

from dataclasses import dataclass
import math

import numpy as np

LEVELS = ("act", "plan", "plan_verify")
STEP_TYPES = ("move", "pickup", "put", "slice", "use", "clean")
CONSEQUENCES = ("retry", "ruin", "accident")


@dataclass(frozen=True)
class Step:
    kind: str
    item: str = None        # object picked up, sliced or cleaned
    target: str = None      # surface or appliance the step acts on
    hand: str = None        # held during the step: None, "item", "fragile", "knife"
    irreversible: bool = False


def S(kind, item=None, target=None, hand=None, irreversible=False):
    return Step(kind, item, target, hand, irreversible)


DISHES = {
    "toast": (S("move", target="counter"), S("pickup", "knife"),
              S("slice", "bread", hand="knife", irreversible=True),
              S("put", "knife", "counter", hand="knife"), S("put", "bread", "toaster", hand="item"),
              S("use", target="toaster", irreversible=True)),
    "egg": (S("move", target="stove"), S("pickup", "pan"), S("put", "pan", "stove", hand="item"),
            S("pickup", "egg"), S("slice", "egg", hand="fragile", irreversible=True),
            S("use", target="stove", irreversible=True)),
    "coffee": (S("move", target="coffee"), S("pickup", "mug"),
               S("put", "mug", "coffee", hand="fragile"), S("use", target="coffee"),
               S("put", "mug", "table", hand="fragile")),
    "potato": (S("move", target="fridge"), S("pickup", "potato"),
               S("put", "potato", "microwave", hand="item"),
               S("use", target="microwave", irreversible=True),
               S("put", "potato", "counter", hand="item")),
    "salad": (S("move", target="sink"), S("pickup", "lettuce"),
              S("clean", "lettuce", "sink", hand="item"), S("pickup", "knife"),
              S("slice", "lettuce", hand="knife", irreversible=True),
              S("put", "knife", "counter", hand="knife")),
}
DISH_NAMES = tuple(DISHES)
SOURCE = {"knife": "drawer", "pan": "cabinet", "egg": "fridge", "mug": "counter",
          "potato": "fridge", "lettuce": "fridge"}
APPLIANCES = ("toaster", "stove", "coffee", "microwave", "sink")
SURFACES = ("counter", "table")
# Number of tools able to do what the appliance does (stove can toast, heat, fry; microwave can fry).
TOOL_CHOICES = {"toaster": 2, "stove": 2, "coffee": 1, "microwave": 2, "sink": 1}

# Failure components: probability at level 0, consequence, eta at levels 1 and 2.
BASE_RISK = {"move": 0.0, "pickup": .02, "put": .02, "slice": .03, "use": .03, "clean": .03}
BASE_ETA = (.50, .85)
HAZARDS = {
    "door": (.35, "retry", (.80, .95)),        # source drawer / cabinet is closed
    "ambiguous": (None, "ruin", (.45, .80)),   # wrong look-alike picked; probability below
    "dirty": (.80, "ruin", (.60, .90)),        # dirty pan / mug used without washing
    "crowded": (None, None, (.50, .80)),       # put on a crowded surface; see crowd_failure
    "full": (.95, "retry", (.70, .90)),        # toaster / coffee machine already holds something
    "occupied": (.30, "retry", (.70, .90)),    # microwave already holds something (any kind)
    "metal": (.90, "accident", (.55, .90)),    # starting the microwave with a fork inside
    "burner": (.50, "ruin", (.60, .90)),       # another burner on: the script turns the wrong knob
}
AMBIGUITY = (.20, .85)       # P(wrong pick) x (n - 1) / n, for a direct / indirect instruction
CROWD_START, CROWD_RISK = .45, .90
KNIFE_ACCIDENT = .30         # share of crowded knife drops that injure (accident)
ALTERNATIVE = .6             # residual appliance risk after reasoning is x0.6 if another tool exists
EFFECTIVENESS_INDEX = {0: None, 1: 0, 2: 1}

COST_RANGES = ((0, 0), (5, 10), (11, 20))
RESERVE = tuple(high for _, high in COST_RANGES)
BUDGET_RANGE = (30, 60)
SHOCK_PROB, SHOCK_STEPS = .3, (2, 12)
DISH_COUNT = (3, 4)
SPARE_PROB = .3
HORIZON = 60
MAX_RETRIES = 3            # a segment failing this many times in a row ends the task (stuck)
HISTORY = 4
COST_WEIGHT, COST_SCALE = 1.0, 400
FAILURE_PENALTY, ACCIDENT_PENALTY = .5, 1.0

# Kitchens: AI2-THOR FloorPlan 1-30 without 8. Each has its own layout crowding and hazard odds.
KITCHEN_IDS = tuple(k for k in range(1, 31) if k != 8)
TEST_KITCHENS = (3, 6, 10, 13, 16, 19, 22, 25, 28)
TRAIN_KITCHENS = tuple(k for k in KITCHEN_IDS if k not in TEST_KITCHENS)


def _kitchen(k):
    r = np.random.default_rng(9000 + k)
    u = lambda lo, hi: float(r.uniform(lo, hi))
    return {"crowd_base": u(.10, .55), "p_clutter": u(.20, .50), "p_door": u(.10, .50),
            "p_dup_mug": u(.25, .65), "p_dup_knife": u(.10, .40), "p_dirty": u(.10, .35),
            "p_microwave": u(.15, .45), "p_toaster": u(.10, .35), "p_coffee": u(.05, .25),
            "p_burner": u(.05, .30)}


KITCHENS = {k: _kitchen(k) for k in KITCHEN_IDS}
SPLITS = {  # name: (count, seed root, kitchens, hazards placed)
    "train": (2000, 6100, TRAIN_KITCHENS, True),
    "validation": (300, 6200, TRAIN_KITCHENS, True),
    "test_seen": (300, 6300, TRAIN_KITCHENS, True),
    "test": (300, 6400, TEST_KITCHENS, True),
    "test_clean": (300, 6500, TEST_KITCHENS, False),
}

# Observation blocks (42 features).
BLOCKS = {"type": 6, "progress": 3, "budget": 4, "hand": 3, "target": 6, "ambiguity": 3,
          "irreversible": 2, "history": 3 * HISTORY + 3}
_offsets = np.cumsum([0] + list(BLOCKS.values()))
BLOCK_SLICE = {name: slice(int(a), int(b)) for name, a, b in zip(BLOCKS, _offsets, _offsets[1:])}
FEATURES = int(_offsets[-1])


def _drop(*names):
    keep = np.ones(FEATURES, dtype=bool)
    for name in names:
        keep[BLOCK_SLICE[name]] = False
    return np.flatnonzero(keep)


OBSERVATION_INDEX = {
    "full": np.arange(FEATURES),
    "no_history": _drop("history"),
    # Step type, progress, budget and history only: what a step-type rule knows.
    "type_only": _drop("hand", "target", "ambiguity", "irreversible"),
}
OBSERVATIONS = tuple(OBSERVATION_INDEX)


def affordable(remaining):
    return remaining >= np.asarray(RESERVE)


def fallback(level, remaining):
    while level and remaining < RESERVE[level]:
        level -= 1
    return level


def risk_type(step):
    """Risky by step type alone (not by hazard): slicing, appliances, putting a fragile or a knife."""
    return step.kind in ("slice", "use") or (step.kind == "put" and step.hand in ("fragile", "knife"))


@dataclass(frozen=True)
class Scenario:
    seed: int
    kitchen: int
    dishes: tuple
    spares: tuple
    initial_resource: int
    shock_step: int        # -1: no budget shock
    hazards: bool

    def record(self):
        return {**self.__dict__, "dishes": list(self.dishes), "spares": list(self.spares)}


def generate(seed, kitchen, hazards=True):
    rng = np.random.default_rng(seed)
    count = int(rng.integers(DISH_COUNT[0], DISH_COUNT[1] + 1))
    dishes = tuple(str(d) for d in rng.choice(DISH_NAMES, count, replace=False))
    spares = tuple(int(x) for x in rng.random(count) < SPARE_PROB)
    budget = int(rng.integers(BUDGET_RANGE[0], BUDGET_RANGE[1] + 1))
    shock = int(rng.integers(SHOCK_STEPS[0], SHOCK_STEPS[1] + 1)) if rng.random() < SHOCK_PROB else -1
    return Scenario(seed, kitchen, dishes, spares, budget, shock, hazards)


def scenarios(split, count=None):
    size, root, kitchens, hazards = SPLITS[split]
    n = size if count is None else count
    return [generate(root * 10_000 + i, kitchens[i % len(kitchens)], hazards) for i in range(n)]


class Scene:
    """Hazard placement for one scenario; fixed across replays, mutated as hazards get resolved."""

    def __init__(self, scenario):
        p = KITCHENS[scenario.kitchen]
        rng = np.random.default_rng(np.random.SeedSequence([scenario.seed, 4242]))
        draws = rng.random(16)
        noise = rng.normal(0, .05, 2)
        on = scenario.hazards
        self.closed = {"drawer": bool(on and draws[0] < p["p_door"]),
                       "cabinet": bool(on and draws[1] < p["p_door"]), "fridge": False}
        mugs = 1 + int(draws[2] < p["p_dup_mug"]) * (1 + int(draws[3] < .4))
        knives = 1 + int(draws[4] < p["p_dup_knife"])
        self.candidates = {"mug": mugs if on else 1, "knife": knives if on else 1}
        self.indirect = {"mug": bool(on and mugs > 1 and draws[5] < .6),
                         "knife": bool(on and knives > 1 and draws[6] < .6)}
        self.dirty = {"pan": bool(on and draws[7] < p["p_dirty"]),
                      "mug": bool(on and draws[8] < p["p_dirty"])}
        self.crowd = {s: float(np.clip(p["crowd_base"] + .35 * (on and draws[9 + i] < p["p_clutter"])
                                       + noise[i], 0, 1)) for i, s in enumerate(SURFACES)}
        self.microwave = (("metal" if draws[12] < .5 else "food") if on and draws[11] < p["p_microwave"]
                          else None)
        self.full = {"toaster": bool(on and draws[13] < p["p_toaster"]),
                     "coffee": bool(on and draws[14] < p["p_coffee"])}
        self.burner = bool(on and draws[15] < p["p_burner"])

    def summary(self):
        return {"closed": sum(self.closed.values()), "ambiguous": sum(n > 1 for n in self.candidates.values()),
                "dirty": sum(self.dirty.values()), "microwave": self.microwave,
                "full": sum(self.full.values()), "burner": int(self.burner),
                "crowd": {k: round(v, 2) for k, v in self.crowd.items()}}


def crowd_failure(c):
    return CROWD_RISK * min(1.0, max(0.0, (c - CROWD_START) / (1 - CROWD_START)))


def components(step, scene):
    """Failure components (name, p at level 0, consequence, (eta1, eta2), appliance hazard)."""
    out = [("base", BASE_RISK[step.kind], "ruin" if step.kind == "slice" else "retry", BASE_ETA, False)]
    h = lambda name, p=None, consequence=None, appliance=False: out.append(
        (name, HAZARDS[name][0] if p is None else p, consequence or HAZARDS[name][1],
         HAZARDS[name][2], appliance))
    if step.kind == "pickup":
        if scene.closed.get(SOURCE[step.item], False):
            h("door")
        n = scene.candidates.get(step.item, 1)
        if n > 1:
            h("ambiguous", AMBIGUITY[scene.indirect[step.item]] * (n - 1) / n)
        if scene.dirty.get(step.item, False):
            h("dirty")
    elif step.kind == "put":
        if step.target in SURFACES:
            p = crowd_failure(scene.crowd[step.target])
            if p > 0:
                if step.hand == "knife":
                    h("crowded", p * KNIFE_ACCIDENT, "accident")
                    h("crowded", p * (1 - KNIFE_ACCIDENT), "retry")
                else:
                    h("crowded", p, "ruin" if step.hand == "fragile" else "retry")
        elif step.target in scene.full and scene.full[step.target]:
            h("full", appliance=True)
        elif step.target == "microwave" and scene.microwave:
            h("occupied", appliance=True)
    elif step.kind == "use":
        if step.target == "microwave" and scene.microwave == "metal":
            h("metal", appliance=True)
        if step.target == "stove" and scene.burner:
            h("burner", appliance=True)
    return out


def failure_probabilities(step, scene, level):
    probs = []
    for name, p, consequence, eta, appliance in components(step, scene):
        if level:
            p = p * (1 - eta[level - 1])
            if appliance and TOOL_CHOICES.get(step.target, 1) > 1:
                p *= ALTERNATIVE
        probs.append((name, p, consequence))
    return probs


def resolve(step, scene):
    """A successful segment clears the hazard it carried."""
    if step.kind == "pickup":
        scene.closed[SOURCE[step.item]] = False
        scene.dirty[step.item] = False
    elif step.kind == "put" and step.target in scene.full:
        scene.full[step.target] = False
    elif step.kind == "use" and step.target == "microwave":
        scene.microwave = None
    elif step.kind == "use" and step.target == "stove":
        scene.burner = False


class Environment:
    def __init__(self, templates, seed, lane=0, cost_weight=COST_WEIGHT, budgeted=True,
                 observation="full"):
        if observation not in OBSERVATIONS:
            raise ValueError(f"Unknown observation {observation}")
        self.templates = list(templates)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, lane, 9900]))
        self.cost_weight, self.budgeted, self.observation = cost_weight, budgeted, observation

    def reset(self, scenario=None, outcome_seed=None):
        self.scenario = scenario if scenario is not None else self.templates[
            int(self.rng.integers(len(self.templates)))]
        rng = self.rng if outcome_seed is None else np.random.default_rng(outcome_seed)
        self.draws = rng.random((HORIZON, 3))
        self.scene = Scene(self.scenario)
        self.recipe = [DISHES[d] for d in self.scenario.dishes]
        self.total_segments = sum(map(len, self.recipe))
        self.dish = self.k = 0
        self.spares = list(self.scenario.spares)
        self.budget = self.scenario.initial_resource
        self.steps = self.calls = self.spent = self.execution_units = 0
        self.failures = self.streak = self.ruined = 0
        self.shocked = self.accident = self.stuck = False
        self.segment_failures = 0
        self.history, self.levels = [], []
        self.success = self.fatal = self.done = False
        self.last = None
        self._shock()
        return self.observe()

    def _shock(self):
        if self.steps == self.scenario.shock_step and not self.shocked:
            self.shocked = True
            self.budget = self.spent + self.remaining_resource // 2

    @property
    def current(self):
        return self.recipe[self.dish][self.k]

    @property
    def remaining_resource(self):
        return self.budget - self.spent

    @property
    def mask(self):
        return affordable(self.remaining_resource) if self.budgeted else np.ones(3, dtype=bool)

    def remaining_steps(self):
        steps = list(self.recipe[self.dish][self.k:])
        for dish in self.recipe[self.dish + 1:]:
            steps.extend(dish)
        return steps

    def true_risk(self, level=0):
        """Level-0 failure probability of the current segment and of its hazards (oracle only)."""
        probs = failure_probabilities(self.current, self.scene, level)
        total = 1 - math.prod(1 - p for _, p, _ in probs)
        hazard = 1 - math.prod(1 - p for name, p, _ in probs if name != "base")
        return total, hazard, probs

    def observe(self):
        obs = self.observe_full()
        return obs if self.observation == "full" else obs[OBSERVATION_INDEX[self.observation]]

    def observe_full(self):
        obs = np.zeros(FEATURES, dtype=np.float32)
        step, scene = self.current, self.scene
        b = BLOCK_SLICE
        obs[b["type"].start + STEP_TYPES.index(step.kind)] = 1
        remaining = self.remaining_steps()
        done_segments = sum(map(len, self.recipe[:self.dish])) + self.k
        obs[b["progress"]] = (done_segments / self.total_segments, len(remaining) / 25,
                              sum(map(risk_type, remaining)) / 10)
        mask = affordable(self.remaining_resource)
        obs[b["budget"]] = (self.remaining_resource / self.scenario.initial_resource,
                            self.remaining_resource / 100, mask[1], mask[2])
        obs[b["hand"]] = (step.hand is not None, step.hand == "fragile", step.hand == "knife")
        target = step.target
        appliance = target in APPLIANCES
        if step.kind == "put" and target in scene.full:
            content = scene.full[target]
        elif target == "microwave":
            content = scene.microwave is not None   # metal or food look the same here
        else:
            content = False
        is_on = step.kind == "use" and target == "stove" and scene.burner
        crowd = scene.crowd[target] if step.kind == "put" and target in SURFACES else 0.0
        closed = step.kind == "pickup" and scene.closed.get(SOURCE[step.item], False)
        dirty = step.kind == "pickup" and scene.dirty.get(step.item, False)
        obs[b["target"]] = (appliance, content, is_on, crowd, closed, dirty)
        n = scene.candidates.get(step.item, 1) if step.kind == "pickup" else 1
        tools = TOOL_CHOICES.get(target, 1) if step.kind == "use" else 1
        indirect = step.kind == "pickup" and scene.indirect.get(step.item, False)
        obs[b["ambiguity"]] = (n / 3, tools / 2, indirect)
        obs[b["irreversible"]] = (step.irreversible, self.spares[self.dish] > 0)
        recent = list(zip(self.levels, self.history))[-HISTORY:]
        start = b["history"].start
        for j, (level, event) in enumerate(recent, start=HISTORY - len(recent)):
            obs[start + 3 * j: start + 3 * j + 3] = (level / 2, event == "retry", event == "ruin")
        obs[start + 3 * HISTORY: b["history"].stop] = (self.failures / 5, self.streak / 3, self.calls / 10)
        return obs

    def step(self, level):
        if self.done or level not in range(len(LEVELS)):
            raise ValueError("Invalid reasoning level or finished episode")
        if not self.mask[level]:
            raise ValueError(f"Level {level} exceeds the remaining budget {self.remaining_resource}")
        step = self.current
        level0, hazard0, _ = self.true_risk(0)
        probs = failure_probabilities(step, self.scene, level)
        failure = 1 - math.prod(1 - p for _, p, _ in probs)
        outcome, which, cost_draw = self.draws[self.steps]
        low, high = COST_RANGES[level]
        cost = low + int(cost_draw * (high - low + 1))
        ok = bool(outcome >= failure)
        cause, event = None, "ok"
        if not ok:
            weights = np.asarray([p for _, p, _ in probs])
            pick = int(np.searchsorted(np.cumsum(weights) / weights.sum(), which, side="right"))
            cause, _, event = probs[min(pick, len(probs) - 1)]
        dish = self.scenario.dishes[self.dish]
        self.steps += 1
        self.calls += int(level > 0)
        self.spent += cost
        self.execution_units += 1 + cost
        self.failures += int(not ok)
        self.streak = 0 if ok else self.streak + 1
        self.history.append(event)
        self.levels.append(level)
        self.segment_failures = 0 if ok or event != "retry" else self.segment_failures + 1
        if ok:
            resolve(step, self.scene)
            self.k += 1
            if self.k == len(self.recipe[self.dish]):
                self.dish, self.k = self.dish + 1, 0
                self.success = self.dish == len(self.recipe)
        elif event == "ruin":
            self.ruined += 1
            if self.spares[self.dish]:
                self.spares[self.dish] -= 1
                self.k = 0
            else:
                self.fatal = True
        elif event == "accident":
            self.accident = self.fatal = True
        elif self.segment_failures >= MAX_RETRIES:
            self.stuck = self.fatal = True
        self.done = self.success or self.fatal or self.steps == HORIZON
        if not self.done:
            self._shock()
        reward = (float(self.success) - FAILURE_PENALTY * (not ok) - ACCIDENT_PENALTY * (event == "accident")
                  - self.cost_weight * (1 + cost) / COST_SCALE)
        self.last = {
            "step": self.steps, "dish": dish, "kind": step.kind, "item": step.item,
            "target": step.target, "level": level, "risk0": round(level0, 4),
            "hazard0": round(hazard0, 4), "failure_probability": round(failure, 4), "success": ok,
            "event": event, "cause": cause, "cost": cost,
            "remaining_resource": self.remaining_resource, "reward": reward, "done": self.done,
        }
        return reward, self.done
