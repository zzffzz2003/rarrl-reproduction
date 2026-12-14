"""Kitchen recipe simulator (C3 stage 0): recipe graph, hidden tool reliability, chained failures.

A task is 3-4 dishes cooked in order; each dish is a chain of steps (fetch an ingredient, use a
tool for a function such as slicing or heating, plate). Tools are shared across dishes.

Each tool is robust or fragile for the whole episode, and the scheduler never sees which. The
prior chance of a fragile tool depends on the tool type. The first time a tool is needed the
robot acquires it, and at that step a noisy cue of the tool's condition (appearance, age) becomes
visible, so the scheduler can judge each tool when it gets it.

A fragile tool fails far more often. Reasoning (levels 1 / 2) multiplies the failure probability
by (1 - eta). A failed tool step is
  - retried in place, or
  - ruins the ingredient: the dish restarts from its first step if a spare is left, otherwise
    the task fails, or
  - breaks the tool: the robot switches to an alternative tool that can do the same job (which
    must be acquired first), otherwise the task fails.
Fragile tools break far more often when they fail. Reasoning costs come from a hard budget.
"""

from dataclasses import dataclass
import math

import numpy as np

LEVELS = ("act", "plan", "plan_verify")
KINDS = ("fetch", "acquire", "use", "plate")
TOOLS = ("knife", "toaster", "stove", "microwave", "coffee", "sink")
# Tools able to perform each function, in order of preference.
FUNCTIONS = {"slice": ("knife",), "toast": ("toaster", "stove"), "heat": ("microwave", "stove"),
             "fry": ("stove", "microwave"), "brew": ("coffee",), "wash": ("sink",)}
# Recipe of each dish: (kind, ingredient or function).
DISHES = {
    "toast": (("fetch", "bread"), ("use", "slice"), ("use", "toast"), ("plate", None)),
    "egg": (("fetch", "pan"), ("fetch", "egg"), ("use", "fry"), ("plate", None)),
    "potato": (("fetch", "potato"), ("use", "slice"), ("use", "heat"), ("plate", None)),
    "coffee": (("fetch", "mug"), ("use", "brew"), ("plate", None)),
    "salad": (("fetch", "lettuce"), ("use", "wash"), ("use", "slice"), ("fetch", "tomato"),
              ("use", "slice"), ("plate", None)),
}
DISH_NAMES = tuple(DISHES)
# Per tool: prior P(fragile), base failure (robust, fragile), P(break | failure) (robust, fragile),
# P(ruin | failure without break).
TOOL_RISK = {
    "knife": (.20, (.05, .40), (.03, .20), .50),
    "toaster": (.45, (.05, .55), (.10, .50), .50),
    "stove": (.30, (.05, .50), (.05, .40), .50),
    "microwave": (.40, (.05, .50), (.05, .45), .40),
    "coffee": (.50, (.05, .55), (.10, .55), .30),
    "sink": (.10, (.03, .25), (.00, .10), .20),
}
# Steps without a tool only fail transiently (retried in place).
STEP_RISK = {"fetch": .03, "acquire": .02, "plate": .03}
# Cue of a tool's condition: normal with this mean for (robust, fragile) and this spread.
CUE_MEAN = (.35, .65)
CUE_NOISE = .18
EFFECTIVENESS = (0.0, .50, .85)
COST_RANGES = ((0, 0), (5, 10), (11, 20))
RESERVE = tuple(high for _, high in COST_RANGES)
BUDGET_RANGE = (30, 80)
DISH_COUNT = (3, 4)
SPARE_PROB = .3
HORIZON = 60
HISTORY = 4
COST_WEIGHT = 1.0
COST_SCALE = 400
FAILURE_PENALTY = .5
SPLITS = {"train": (1000, 5100), "validation": (200, 5200), "test": (200, 5300)}

# Parameter sets. C is the default (round 1). F makes robust tools reliable (1% failure) and
# fragile ones worse (x1.2), with budget 40-90, so judging a tool matters more.
PROFILE_KEYS = ("TOOL_RISK", "BUDGET_RANGE")
PROFILES = {
    "C": {},
    "F": {"TOOL_RISK": {
        "knife": (.20, (.01, .48), (.03, .20), .50),
        "toaster": (.45, (.01, .66), (.10, .50), .50),
        "stove": (.30, (.01, .60), (.05, .40), .50),
        "microwave": (.40, (.01, .60), (.05, .45), .40),
        "coffee": (.50, (.01, .66), (.10, .55), .30),
        "sink": (.10, (.01, .30), (.00, .10), .20),
    }, "BUDGET_RANGE": (40, 90)},
}
_DEFAULTS = {k: globals()[k] for k in PROFILE_KEYS}


def apply_profile(name):
    for key, value in {**_DEFAULTS, **PROFILES[name]}.items():
        globals()[key] = value


# Observation blocks.
TASK_FEATURES = len(KINDS) + 1 + len(TOOLS) + 7
CUE_FEATURES = 2
TOOL_HISTORY_FEATURES = 2
BUDGET_FEATURES = 4
RECENT_FEATURES = HISTORY * (len(LEVELS) + 2)
POOLED_FEATURES = 3
FEATURES = (TASK_FEATURES + CUE_FEATURES + TOOL_HISTORY_FEATURES + BUDGET_FEATURES
            + RECENT_FEATURES + POOLED_FEATURES)
CUE_START = TASK_FEATURES
TOOL_HISTORY_START = CUE_START + CUE_FEATURES
BUDGET_START = TOOL_HISTORY_START + TOOL_HISTORY_FEATURES
HISTORY_START = BUDGET_START + BUDGET_FEATURES
_cue = np.arange(CUE_START, TOOL_HISTORY_START)
_history = np.r_[TOOL_HISTORY_START:BUDGET_START, HISTORY_START:FEATURES]
OBSERVATION_INDEX = {
    "full": np.arange(FEATURES),
    "no_cue": np.setdiff1d(np.arange(FEATURES), _cue),
    "no_history": np.setdiff1d(np.arange(FEATURES), _history),
    "prior_only": np.setdiff1d(np.arange(FEATURES), np.r_[_cue, _history]),
}
OBSERVATIONS = tuple(OBSERVATION_INDEX)


def step_reward(completed, failed, cost, cost_weight):
    return completed - FAILURE_PENALTY * failed - cost_weight * (1 + cost) / COST_SCALE


def affordable(remaining):
    return remaining >= np.asarray(RESERVE)


def fallback(level, remaining):
    while level and remaining < RESERVE[level]:
        level -= 1
    return level


def failure_probability(tool, fragile, level):
    return TOOL_RISK[tool][1][fragile] * (1 - EFFECTIVENESS[level])


@dataclass(frozen=True)
class Scenario:
    seed: int
    dishes: tuple
    spares: tuple
    initial_resource: int

    def record(self):
        return {"seed": self.seed, "dishes": list(self.dishes), "spares": list(self.spares),
                "initial_resource": self.initial_resource}

    @classmethod
    def from_record(cls, row):
        return cls(row["seed"], tuple(row["dishes"]), tuple(row["spares"]), row["initial_resource"])


def generate(seed):
    rng = np.random.default_rng(seed)
    count = int(rng.integers(DISH_COUNT[0], DISH_COUNT[1] + 1))
    dishes = tuple(str(d) for d in rng.choice(DISH_NAMES, count, replace=False))
    spares = tuple(int(x) for x in rng.random(count) < SPARE_PROB)
    return Scenario(seed, dishes, spares, int(rng.integers(BUDGET_RANGE[0], BUDGET_RANGE[1] + 1)))


def scenarios(split, count=None):
    size, root = SPLITS[split]
    return [generate(root * 10_000 + i) for i in range(size if count is None else count)]


class Tool:
    __slots__ = ("fragile", "cue", "seen", "acquired", "broken", "uses", "failures", "events")

    def __init__(self, fragile, cue):
        self.fragile, self.cue = fragile, cue
        self.seen = self.acquired = self.broken = False
        self.uses = self.failures = 0
        self.events = []


class Environment:
    def __init__(self, templates, seed, lane=0, cost_weight=COST_WEIGHT, budgeted=True,
                 observation="full"):
        if observation not in OBSERVATIONS:
            raise ValueError(f"Unknown observation {observation}")
        self.templates = list(templates)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, lane, 8800]))
        self.cost_weight, self.budgeted, self.observation = cost_weight, budgeted, observation

    def reset(self, scenario=None, outcome_seed=None):
        self.scenario = scenario if scenario is not None else self.templates[
            int(self.rng.integers(len(self.templates)))]
        rng = self.rng if outcome_seed is None else np.random.default_rng(outcome_seed)
        # Tool conditions and cues come first, so every policy faces the same tools.
        condition, noise = rng.random(len(TOOLS)), rng.standard_normal(len(TOOLS))
        self.draws = rng.random((HORIZON, 3))
        self.tools = {}
        for i, name in enumerate(TOOLS):
            fragile = int(condition[i] < TOOL_RISK[name][0])
            self.tools[name] = Tool(fragile, CUE_MEAN[fragile] + CUE_NOISE * noise[i])
        self.dish = self.k = 0
        self.spares = list(self.scenario.spares)
        self.steps = self.calls = self.spent = self.execution_units = 0
        self.failures = self.streak = self.ruined = self.broken = 0
        self.history, self.levels = [], []
        self.success = self.fatal = self.done = False
        self.last = None
        self._settle()
        return self.observe()

    def tool_for(self, function):
        return next((t for t in FUNCTIONS[function] if not self.tools[t].broken), None)

    def _settle(self):
        """Set the current decision; a needed function with no working tool ends the task."""
        kind, arg = DISHES[self.scenario.dishes[self.dish]][self.k]
        if kind != "use":
            self.current = (kind, None, arg)
            return
        tool = self.tool_for(arg)
        if tool is None:
            self.fatal = self.done = True
            self.current = ("use", None, arg)
            return
        state = self.tools[tool]
        if state.acquired:
            self.current = ("use", tool, arg)
        else:
            state.seen = True
            self.current = ("acquire", tool, arg)

    @property
    def remaining_resource(self):
        return self.scenario.initial_resource - self.spent

    @property
    def mask(self):
        return affordable(self.remaining_resource) if self.budgeted else np.ones(3, dtype=bool)

    def remaining_steps(self):
        """(kind, function) of the current and all later recipe steps."""
        dishes = self.scenario.dishes
        steps = list(DISHES[dishes[self.dish]][self.k:])
        for d in dishes[self.dish + 1:]:
            steps.extend(DISHES[d])
        return steps

    def remaining_uses(self, tool=None):
        uses = [f for kind, f in self.remaining_steps() if kind == "use"]
        return len(uses) if tool is None else sum(self.tool_for(f) == tool for f in uses)

    def posterior(self, tool):
        """P(fragile | prior, cue, outcomes so far): Bayes with the simulator's own parameters."""
        state = self.tools[tool]
        prior, base, brk, _ = TOOL_RISK[tool]
        log_odds = math.log(prior / (1 - prior))
        if state.seen:
            c = state.cue
            log_odds += ((c - CUE_MEAN[0]) ** 2 - (c - CUE_MEAN[1]) ** 2) / (2 * CUE_NOISE ** 2)
        for level, event in state.events:
            like = []
            for fragile in (0, 1):
                p = base[fragile] * (1 - EFFECTIVENESS[level])
                like.append(1 - p if event == "ok" else
                            p * brk[fragile] if event == "break" else p * (1 - brk[fragile]))
            log_odds += math.log(max(like[1], 1e-300) / max(like[0], 1e-300))
        return 1 / (1 + math.exp(-max(-50.0, min(50.0, log_odds))))

    def observe(self):
        obs = np.zeros(FEATURES, dtype=np.float32)
        kind, tool, function = self.current
        obs[KINDS.index(kind)] = 1
        i = len(KINDS)
        obs[i + (TOOLS.index(tool) + 1 if tool else 0)] = 1
        i += 1 + len(TOOLS)
        dish_steps = DISHES[self.scenario.dishes[self.dish]]
        alternative = (function is not None and tool is not None and
                       any(t != tool and not self.tools[t].broken for t in FUNCTIONS[function]))
        obs[i:i + 7] = (
            self.spares[self.dish], float(alternative), (len(dish_steps) - self.k) / 6,
            (len(self.scenario.dishes) - self.dish) / 3, self.remaining_uses() / 10,
            (self.remaining_uses(tool) / 5) if tool else 0, self.steps / HORIZON,
        )
        if tool and self.tools[tool].seen:
            obs[CUE_START:CUE_START + 2] = self.tools[tool].cue, 1
        if tool:
            obs[TOOL_HISTORY_START:TOOL_HISTORY_START + 2] = (self.tools[tool].uses / 4,
                                                              self.tools[tool].failures / 3)
        mask = affordable(self.remaining_resource)
        obs[BUDGET_START:BUDGET_START + 4] = (self.remaining_resource / self.scenario.initial_resource,
                                              self.remaining_resource / 100, mask[1], mask[2])
        width = len(LEVELS) + 2
        recent = list(zip(self.levels, self.history))[-HISTORY:]
        for j, (level, ok) in enumerate(recent, start=HISTORY - len(recent)):
            offset = HISTORY_START + j * width
            obs[offset + level] = 1
            obs[offset + len(LEVELS) + int(ok)] = 1
        start = HISTORY_START + RECENT_FEATURES
        obs[start:start + 3] = self.failures / 5, self.streak / 3, self.calls / 10
        return obs if self.observation == "full" else obs[OBSERVATION_INDEX[self.observation]]

    def step(self, level):
        if self.done or level not in range(len(LEVELS)):
            raise ValueError("Invalid reasoning level or finished episode")
        if not self.mask[level]:
            raise ValueError(f"Level {level} exceeds the remaining budget {self.remaining_resource}")
        kind, tool, function = self.current
        state = self.tools[tool] if tool else None
        fragile = state.fragile if state else None
        base = TOOL_RISK[tool][1][fragile] if kind == "use" else STEP_RISK[kind]
        failure = base * (1 - EFFECTIVENESS[level])
        outcome, consequence, cost_draw = self.draws[self.steps]
        low, high = COST_RANGES[level]
        cost = low + int(cost_draw * (high - low + 1))
        ok = bool(outcome >= failure)
        dish = self.scenario.dishes[self.dish]
        self.steps += 1
        self.calls += int(level > 0)
        self.spent += cost
        self.execution_units += 1 + cost
        self.failures += int(not ok)
        self.streak = 0 if ok else self.streak + 1
        self.history.append(ok)
        self.levels.append(level)
        event = "ok" if ok else "retry"
        if ok:
            if kind == "acquire":
                state.acquired = True
            else:
                self.k += 1
                if self.k == len(DISHES[dish]):
                    self.dish, self.k = self.dish + 1, 0
                    self.success = self.dish == len(self.scenario.dishes)
        elif kind == "use":
            breaks = TOOL_RISK[tool][2][fragile]
            if consequence < breaks:
                event = "break"
                state.broken = True
                self.broken += 1
            elif consequence < breaks + (1 - breaks) * TOOL_RISK[tool][3]:
                event = "ruin"
                self.ruined += 1
                if self.spares[self.dish]:
                    self.spares[self.dish] -= 1
                    self.k = 0
                else:
                    self.fatal = True
        if kind == "use":
            state.uses += 1
            state.failures += int(not ok)
            state.events.append((level, event))
        self.done = self.success or self.fatal or self.steps == HORIZON
        if not self.done:
            self._settle()
        reward = step_reward(float(self.success), not ok, cost, self.cost_weight)
        self.last = {
            "step": self.steps, "dish": dish, "kind": kind, "tool": tool, "function": function,
            "fragile": fragile, "cue": None if state is None else round(state.cue, 3),
            "level": LEVELS[level], "failure_probability": round(failure, 4), "success": ok,
            "event": event, "cost": cost, "fatal": self.fatal,
            "remaining_resource": self.remaining_resource, "reward": reward, "done": self.done,
        }
        return reward, self.done
