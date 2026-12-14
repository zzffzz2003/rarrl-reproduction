"""Generated symbolic delivery tasks with retry and reasoning budgets."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

SPLITS = {"train": (1000, 3100), "validation": (200, 3200), "test": (200, 3300)}
BUDGETS = (50, 75, 100)
COST = (0, 5, 12)
EFFECT = (0.0, .35, .60)
HISTORY = 4
FEATURES = 11 + HISTORY * 6


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    stages: tuple
    risk: tuple
    cue: tuple
    budget: int


def scenarios(split, count=None):
    size, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    result = []
    for index in range(size if count is None else count):
        length = int(rng.choice((8, 12, 16)))
        stages = (0, *map(int, rng.choice((0, 1, 2), length - 2, p=(.45, .4, .15))), 3)
        result.append(Scenario(
            f"{split}-{index:04d}", stages,
            tuple(map(int, rng.integers(2, size=length))),
            tuple(map(int, rng.integers(2, size=length))), BUDGETS[index % len(BUDGETS)],
        ))
    return result


def write_scenarios(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        path.write_text("".join(json.dumps(asdict(s)) + "\n" for s in scenarios(split)),
                        encoding="utf-8")


def features(stage, progress, elapsed, budget_fraction, history, risk=None, cue=None):
    values = np.zeros(FEATURES, dtype=np.float32)
    values[stage] = 1
    values[4:7] = progress, elapsed, budget_fraction
    if risk is not None:
        values[7 + risk] = 1
    if cue is not None:
        values[9 + cue] = 1
    for index, (previous_stage, success) in enumerate(history[-HISTORY:]):
        offset = 11 + 6 * (index + HISTORY - min(len(history), HISTORY))
        values[offset + previous_stage] = 1
        values[offset + 4 + int(success)] = 1
    return values


class Sequence:
    actions = 3

    def __init__(self, templates, seed, lane, variant="full", shock=False):
        self.templates = templates
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, lane]))
        self.variant = variant
        self.shock = shock
        self.done = True

    def reset(self, scenario=None, draws=None):
        self.scenario = scenario if scenario is not None else self.templates[
            int(self.rng.integers(len(self.templates)))
        ]
        size = len(self.scenario.stages)
        self.draws = draws if draws is not None else self.rng.random((size, 3))
        self.budget = self.initial_budget = self.scenario.budget
        self.position = self.attempt = self.steps = self.spent = 0
        self.history = []
        self.done = self.success = False
        self.shock_reached = False
        return self.observe()

    @property
    def stage(self):
        return self.scenario.stages[self.position]

    @property
    def uncertainty(self):
        recent = self.history[-HISTORY:]
        failure = sum(not ok for _, ok in recent) / len(recent) if recent else 0
        return .5 * (self.scenario.cue[self.position] + failure)

    def observe(self):
        max_action = 1 if self.variant == "low" else 2
        transferable = self.variant == "transfer"
        obs = features(
            self.stage, self.position / len(self.scenario.stages), self.steps / 50,
            self.budget / self.initial_budget,
            [] if self.variant == "no_history" else self.history,
            None if transferable else self.scenario.risk[self.position],
            None if transferable else self.scenario.cue[self.position],
        )
        return obs, tuple(i <= max_action and cost <= self.budget for i, cost in enumerate(COST))

    def step(self, action):
        if self.done or action not in range(self.actions) or not self.observe()[1][action]:
            raise ValueError("Illegal reasoning level or terminal episode")
        cost = COST[action]
        self.budget -= cost
        self.spent += cost
        p_fail = (.2 + .2 * self.scenario.risk[self.position]) * (
            1 - EFFECT[action] * self.uncertainty
        )
        ok = bool(self.draws[self.position, self.attempt] < 1 - p_fail)
        self.history.append((self.stage, ok))
        self.steps += 1
        if ok:
            self.position += 1
            self.attempt = 0
        else:
            self.attempt += 1
        self.success = self.position == len(self.scenario.stages)
        self.done = self.success or self.attempt == 3 or self.steps == 50
        if self.shock and self.steps == 7 and not self.done:
            self.budget //= 2
            self.shock_reached = True
        return float(self.success) - .002 * cost - .02 * (not ok), self.done
