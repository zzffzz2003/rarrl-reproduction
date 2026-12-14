"""Two symbolic RARRL environments on procedurally generated region graphs.

Navigation is region-level, as in the paper's Navigate(r): each decision moves the robot one hop
to an adjacent region along the fixed executor's shortest route. Task decomposition is the
paper's delivery example: navigate to the workspace, inspect candidates, pick the confirmed
object, navigate to the target zone and place it. Structured navigation is a single route.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

TASKS = ("task_decomposition", "structured_navigation")
SPLITS = {"train": (1000, 3100), "validation": (200, 3200), "test": (200, 3300)}
LEVELS = ("act", "plan", "plan_verify")
PHASES = ("navigate", "inspect", "pick", "carry", "deliver")
# Action categories for the cumulative history: carrying the object is navigation.
CATEGORY = (0, 1, 2, 0, 3)
CATEGORIES = 4
HORIZON = 50
HISTORY = 4

# Region graphs: number of regions and the hop-count range of each navigation leg.
REGION_COUNTS = {"task_decomposition": (10, 17), "structured_navigation": (18, 27)}
LEG_RANGES = {"task_decomposition": (3, 5), "structured_navigation": (8, 13)}
# The spanning tree attaches each region to one of the previous few, which gives long routes.
PARENT_WINDOW = {"task_decomposition": 3, "structured_navigation": 2}
EXTRA_EDGES = .25     # extra edges per region, creating junctions and alternative routes
HARD_FRACTION = .30   # share of regions that are hard to traverse
JUNCTION_DEGREE = 3   # a region with this many neighbours makes the next hop ambiguous

COST_RANGES = ((0, 0), (5, 10), (11, 20))
# Optional per-phase cost ranges {phase: [[lo, hi] per level]}; phases not listed use COST_RANGES.
# In 3D the cost of a call depends on the prompt (e.g. choosing a receptacle lists more candidates).
PHASE_COST_RANGES = {}
# Initial budget of each scenario: integers in [low, high].
BUDGET_RANGE = (50, 100)
# Hard budget: a level is available only if the remaining budget covers its largest possible
# cost, so the balance never goes negative (paper Appendix C treats tokens as a hard budget).
RESERVE = tuple(high for _, high in COST_RANGES)
EFFECTIVENESS = (0.0, 0.50, 0.90)
# Execution risk per decision: (base failure probability, probability that a failure is fatal).
# A fatal failure ends the episode (e.g. dropped or misidentified object); otherwise the robot
# stays in place and may retry. Navigation risk depends on the region being entered.
NAV_RISK = {"clear": (.06, .05), "hard": (.36, .55)}
TASK_RISK = {"inspect": (.12, .50), "pick": (.15, .50), "deliver": (.10, .60)}
# Local uncertainty u(s) before mixing in recent failures. Navigation uses the first value for
# a clear region reached from a non-junction and the second otherwise; inspection uses the
# second when the workspace holds three or more candidates.
LOCAL_UNCERTAINTY = {"navigate": (.20, 1.0), "inspect": (.60, 1.0), "pick": 1.0, "deliver": 1.0}
# Weight of the local uncertainty in u(s); the remainder is the recent failure fraction.
LOCAL_WEIGHT = .85
# Reward weight lambda on latency (paper Sec. IV-A: lambda = 1.0, mu = 0.5). The paper does not
# state how latency units convert to reward; here COST_SCALE latency units equal one reward unit.
COST_WEIGHT = 1.0
COST_SCALE = 400
FAILURE_PENALTY = .5

# Observation = task state o_t, resource state b_t, execution history h_t (paper Appendix A-B).
# History is pooled: a window of recent (level, outcome) pairs plus whole-episode counts.
TASK_FEATURES = len(PHASES) + 8
RESOURCE_FEATURES = 4
RECENT_FEATURES = HISTORY * (len(LEVELS) + 2)
POOLED_FEATURES = 2 * CATEGORIES + 2
FEATURES = TASK_FEATURES + RESOURCE_FEATURES + RECENT_FEATURES + POOLED_FEATURES
# "transfer" keeps only what a 3D deployment can observe without simulator internals: the phase,
# elapsed steps, the budget block and the execution history. It drops the route length, the
# hard/junction/degree structure, the inspection progress and the uncertainty signal u(s)
# (paper Appendix A: no privileged information and no explicit uncertainty estimates).
TRANSFER_INDEX = np.r_[0:len(PHASES), len(PHASES) + 6, TASK_FEATURES:FEATURES]
# Ablations (paper Table IV) drop one block of the full observation.
HISTORY_START = TASK_FEATURES + RESOURCE_FEATURES
OBSERVATION_INDEX = {
    "full": np.arange(FEATURES),
    "transfer": TRANSFER_INDEX,
    "no_budget": np.r_[0:TASK_FEATURES, HISTORY_START:FEATURES],
    "no_history": np.arange(HISTORY_START),
    # The same ablations on the transfer view, where the history is the only risk signal.
    "transfer_no_budget": np.r_[0:len(PHASES), len(PHASES) + 6, HISTORY_START:FEATURES],
    "transfer_no_history": np.r_[0:len(PHASES), len(PHASES) + 6, TASK_FEATURES:HISTORY_START],
}
OBSERVATIONS = tuple(OBSERVATION_INDEX)
OBSERVATION_SIZE = {name: len(index) for name, index in OBSERVATION_INDEX.items()}


def mix_uncertainty(local, recent_failure):
    return LOCAL_WEIGHT * local + (1 - LOCAL_WEIGHT) * recent_failure


def failure_probability(base, uncertainty, effectiveness):
    return base * (1 - effectiveness * uncertainty)


def step_reward(completed, failed, cost, cost_weight):
    return completed - FAILURE_PENALTY * failed - cost_weight * (1 + cost) / COST_SCALE


PROFILE_KEYS = ("NAV_RISK", "TASK_RISK", "LOCAL_UNCERTAINTY", "EFFECTIVENESS", "COST_RANGES",
                "LEG_RANGES", "SLOT_RANGE", "PHASE_EFFECTIVENESS", "PHASE_COST_RANGES",
                "BUDGET_RANGE")
# Candidates per workspace: integers in [low, high).
SLOT_RANGE = (2, 5)
# Optional per-phase reasoning effect {phase: [eta_0, eta_1, eta_2]}; phases not listed use
# EFFECTIVENESS. Needed when reasoning helps unequally across decision types (C2 profile).
PHASE_EFFECTIVENESS = {}


def apply_profile(profile):
    """Override environment parameters, e.g. with values measured in the 3D calibration (C1).

    Keys: NAV_RISK, TASK_RISK, LOCAL_UNCERTAINTY, EFFECTIVENESS, COST_RANGES. Lists are converted
    to the tuples the simulator uses; RESERVE follows COST_RANGES. Returns the applied profile."""
    global NAV_RISK, TASK_RISK, LOCAL_UNCERTAINTY, EFFECTIVENESS, COST_RANGES, RESERVE
    global LEG_RANGES, SLOT_RANGE, PHASE_EFFECTIVENESS, PHASE_COST_RANGES, BUDGET_RANGE
    unknown = set(profile) - set(PROFILE_KEYS) - {"note"}
    if unknown:
        raise ValueError(f"Unknown profile keys: {sorted(unknown)}")
    if "NAV_RISK" in profile:
        NAV_RISK = {k: tuple(v) for k, v in profile["NAV_RISK"].items()}
    if "TASK_RISK" in profile:
        TASK_RISK = {k: tuple(v) for k, v in profile["TASK_RISK"].items()}
    if "LOCAL_UNCERTAINTY" in profile:
        LOCAL_UNCERTAINTY = {k: tuple(v) if isinstance(v, list) else v
                             for k, v in profile["LOCAL_UNCERTAINTY"].items()}
    if "EFFECTIVENESS" in profile:
        EFFECTIVENESS = tuple(profile["EFFECTIVENESS"])
    if "LEG_RANGES" in profile:
        LEG_RANGES = {k: tuple(v) for k, v in profile["LEG_RANGES"].items()}
    if "SLOT_RANGE" in profile:
        SLOT_RANGE = tuple(profile["SLOT_RANGE"])
    if "PHASE_EFFECTIVENESS" in profile:
        PHASE_EFFECTIVENESS = {k: tuple(v) for k, v in profile["PHASE_EFFECTIVENESS"].items()}
    if "COST_RANGES" in profile:
        COST_RANGES = tuple(tuple(int(x) for x in r) for r in profile["COST_RANGES"])
        RESERVE = tuple(high for _, high in COST_RANGES)
    if "PHASE_COST_RANGES" in profile:
        PHASE_COST_RANGES = {k: tuple(tuple(int(x) for x in r) for r in v)
                             for k, v in profile["PHASE_COST_RANGES"].items()}
    if "BUDGET_RANGE" in profile:
        BUDGET_RANGE = tuple(int(x) for x in profile["BUDGET_RANGE"])
    return profile


def effectiveness(phase):
    return PHASE_EFFECTIVENESS.get(phase, EFFECTIVENESS)


def cost_ranges(phase=None):
    """Cost range [low, high] of every level at this phase."""
    return PHASE_COST_RANGES.get(phase, COST_RANGES)


def reserve(phase=None):
    """Largest possible cost of every level at this phase (what the hard budget must cover)."""
    return tuple(high for _, high in cost_ranges(phase))


def affordable(remaining, phase=None):
    """Boolean mask of the levels whose largest cost the remaining budget covers."""
    return np.array([remaining >= r for r in reserve(phase)])


def fallback(level, remaining, phase=None):
    """Highest affordable level not above the requested one."""
    limits = reserve(phase)
    while level > 0 and remaining < limits[level]:
        level -= 1
    return level


def adjacency(regions, edges):
    neighbours = {r: [] for r in range(regions)}
    for a, b in sorted(edges):
        neighbours[a].append(b)
        neighbours[b].append(a)
    return {r: tuple(sorted(n)) for r, n in neighbours.items()}


def hops(source, neighbours):
    result = {source: 0}
    queue = deque([source])
    while queue:
        region = queue.popleft()
        for nxt in neighbours[region]:
            if nxt not in result:
                result[nxt] = result[region] + 1
                queue.append(nxt)
    return result


@dataclass(frozen=True)
class Scenario:
    task: str
    seed: int
    regions: int
    edges: frozenset
    hard: frozenset
    start: int
    goal: int
    work: int | None
    target_slot: int
    slots: int
    initial_resource: int

    def record(self):
        return {
            "task": self.task, "seed": self.seed, "regions": self.regions,
            "edges": sorted(map(list, self.edges)), "hard": sorted(self.hard),
            "start": self.start, "goal": self.goal, "work": self.work,
            "target_slot": self.target_slot, "slots": self.slots,
            "initial_resource": self.initial_resource,
        }

    @classmethod
    def from_record(cls, row):
        return cls(row["task"], row["seed"], row["regions"],
                   frozenset(tuple(e) for e in row["edges"]), frozenset(row["hard"]),
                   row["start"], row["goal"], row["work"], row["target_slot"], row["slots"],
                   row["initial_resource"])


def generate(task, seed):
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    rng = np.random.default_rng(seed)
    low, high = LEG_RANGES[task]
    delivery = task == "task_decomposition"
    for _ in range(256):
        regions = int(rng.integers(*REGION_COUNTS[task]))
        window = PARENT_WINDOW[task]
        edges = {(int(rng.integers(max(0, i - window), i)), i) for i in range(1, regions)}
        for _ in range(int(round(EXTRA_EDGES * regions))):
            a, b = sorted(map(int, rng.choice(regions, 2, replace=False)))
            edges.add((a, b))
        neighbours = adjacency(regions, edges)
        hard = frozenset(int(r) for r in np.flatnonzero(rng.random(regions) < HARD_FRACTION))
        start = int(rng.integers(regions))
        first = hops(start, neighbours)
        targets = sorted(r for r, d in first.items() if low <= d <= high)
        if not targets:
            continue
        endpoint = targets[int(rng.integers(len(targets)))]
        work, goal = None, endpoint
        if delivery:
            work = endpoint
            onward = hops(work, neighbours)
            exits = sorted(r for r, d in onward.items() if low <= d <= high and r != start)
            if not exits:
                continue
            goal = exits[int(rng.integers(len(exits)))]
        slots = int(rng.integers(*SLOT_RANGE)) if delivery else 0
        return Scenario(task, seed, regions, frozenset(edges), hard, start, goal, work,
                        int(rng.integers(slots)) if delivery else -1, slots,
                        int(rng.integers(BUDGET_RANGE[0], BUDGET_RANGE[1] + 1)))
    raise RuntimeError(f"No feasible scenario generated for {task} seed {seed}")


def scenarios(task, split, count=None):
    size, root = SPLITS[split]
    count = size if count is None else count
    task_offset = TASKS.index(task) * 100_000
    return tuple(generate(task, task_offset + root * 10_000 + i) for i in range(count))


@dataclass(frozen=True)
class Decision:
    executor_action: str
    target: int
    movement: int | None
    remaining_hops: int
    base_failure: float
    local_uncertainty: float
    fatal: float
    hard: bool = False
    junction: bool = False
    degree: int = 0


class Environment:
    def __init__(self, templates, seed, lane=0, cost_weight=COST_WEIGHT, budgeted=True,
                 observation="full", levels=None, shock=None):
        """levels: reasoning levels the policy may use (ablations), e.g. (0, 1); default all.
        shock: (first step, last step, kept fraction): once, after a decision step drawn uniformly
        from [first, last], the remaining budget is cut to the kept fraction (paper Table III)."""
        if observation not in OBSERVATIONS:
            raise ValueError(f"Unknown observation {observation}")
        self.observation = observation
        self.allowed = np.zeros(len(LEVELS), dtype=bool)
        self.allowed[list(range(len(LEVELS)) if levels is None else levels)] = True
        if not self.allowed[0]:
            raise ValueError("Level 0 (act) must stay available")
        self.shock = shock
        self.templates = templates
        self.budgeted = budgeted
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, lane]))
        self.cost_weight = cost_weight
        self.done = True
        self._graphs = {}

    def _graph(self, scenario):
        key = scenario.seed, scenario.task
        if key not in self._graphs:
            neighbours = adjacency(scenario.regions, scenario.edges)
            to = {t: hops(t, neighbours) for t in {scenario.goal, scenario.work} - {None}}
            self._graphs[key] = neighbours, to
        return self._graphs[key]

    def reset(self, scenario=None, outcome_seed=None):
        self.scenario = scenario if scenario is not None else self.templates[
            int(self.rng.integers(len(self.templates)))
        ]
        self.neighbours, self.hops_to = self._graph(self.scenario)
        rng = self.rng if outcome_seed is None else np.random.default_rng(outcome_seed)
        # An ACT step consumes the same indexed draws as a THINK step.
        self.draws = rng.random((HORIZON, 3))
        self.cut = 0
        self.shock_step = None
        if self.shock is not None:
            # Separate stream, so a shock never changes the outcome and cost draws.
            first, last, _ = self.shock
            shock_seed = None if outcome_seed is None else outcome_seed + 9_000_000
            self.shock_step = int(np.random.default_rng(shock_seed).integers(first, last + 1)
                                  if shock_seed is not None else self.rng.integers(first, last + 1))
        self.position = self.scenario.start
        self.phase = 0
        self.slot = self.steps = self.calls = self.module_calls = self.spent = 0
        self.execution_units = self.failures = self.streak = 0
        self.attempts = np.zeros(CATEGORIES)
        self.category_failures = np.zeros(CATEGORIES)
        self.history = []
        self.levels = []
        self.success = self.done = self.fatal = False
        self.last = None
        self.decision = self._decision()
        return self.observe()

    def _decision(self):
        s = self.scenario
        if self.phase in (0, 3):
            target = s.work if s.work is not None and self.phase == 0 else s.goal
            distance = self.hops_to[target]
            options = self.neighbours[self.position]
            step = min(options, key=lambda r: (distance[r], r))
            hard = step in s.hard
            junction = len(options) >= JUNCTION_DEGREE
            base, fatal = NAV_RISK["hard" if hard else "clear"]
            return Decision(f"go_{step}", target, step, distance[self.position], base,
                            LOCAL_UNCERTAINTY["navigate"][hard or junction], fatal, hard,
                            junction, len(options))
        if self.phase == 1:
            difficulty = LOCAL_UNCERTAINTY["inspect"][s.slots >= 3]
            return Decision(f"inspect_{self.slot + 1}", self.position, None, 0,
                            TASK_RISK["inspect"][0], difficulty, TASK_RISK["inspect"][1])
        if self.phase == 2:
            return Decision("pick", self.position, None, 0, TASK_RISK["pick"][0],
                            LOCAL_UNCERTAINTY["pick"], TASK_RISK["pick"][1])
        return Decision("place", self.position, None, 0, TASK_RISK["deliver"][0],
                        LOCAL_UNCERTAINTY["deliver"], TASK_RISK["deliver"][1])

    @property
    def uncertainty(self):
        recent = self.history[-HISTORY:]
        failure = sum(not ok for _, ok in recent) / len(recent) if recent else 0
        return mix_uncertainty(self.decision.local_uncertainty, failure)

    @property
    def remaining_resource(self):
        return self.scenario.initial_resource - self.spent - self.cut

    @property
    def phase_name(self):
        return PHASES[self.phase]

    @property
    def mask(self):
        if not self.budgeted:
            return self.allowed.copy()
        return affordable(self.remaining_resource, self.phase_name) & self.allowed

    def observe(self):
        full = self._observe_full()
        return full if self.observation == "full" else full[OBSERVATION_INDEX[self.observation]]

    def _observe_full(self):
        obs = np.zeros(FEATURES, dtype=np.float32)
        d, s = self.decision, self.scenario
        # o_t: task state and local structure.
        obs[self.phase] = 1
        obs[len(PHASES):TASK_FEATURES] = (
            d.remaining_hops / 10, float(d.hard), float(d.junction), d.degree / 4,
            self.slot / max(1, s.slots - 1), s.slots / 4, self.steps / HORIZON, self.uncertainty,
        )
        # b_t: remaining budget, relative and absolute, and which reasoning levels it covers.
        start = TASK_FEATURES
        mask = affordable(self.remaining_resource, self.phase_name)
        obs[start:start + RESOURCE_FEATURES] = (
            np.clip(self.remaining_resource / s.initial_resource, -1, 1),
            self.remaining_resource / 100, float(mask[1]), float(mask[2]),
        )
        # h_t, recent window: reasoning level and outcome of the last HISTORY decisions.
        start += RESOURCE_FEATURES
        recent = list(zip(self.levels, self.history))[-HISTORY:]
        width = len(LEVELS) + 2
        for i, (level, (_, ok)) in enumerate(recent, start=HISTORY - len(recent)):
            offset = start + i * width
            obs[offset + level] = 1
            obs[offset + len(LEVELS) + int(ok)] = 1
        # h_t, pooled over the episode: attempts and failures per action category.
        start += RECENT_FEATURES
        obs[start:start + CATEGORIES] = self.attempts / 10
        obs[start + CATEGORIES:start + 2 * CATEGORIES] = self.category_failures / 5
        obs[start + 2 * CATEGORIES:] = self.streak / 3, self.calls / 10
        return obs

    def _advance(self):
        s = self.scenario
        if self.phase in (0, 3):
            self.position = self.decision.movement
            if self.position == self.decision.target:
                if s.work is None:
                    self.success = True
                else:
                    self.phase += 1
        elif self.phase == 1:
            if self.slot == s.target_slot:
                self.phase = 2
            else:
                self.slot += 1
        elif self.phase == 2:
            self.phase = 3
        else:
            self.success = True

    def step(self, level):
        if self.done or level not in range(len(LEVELS)):
            raise ValueError("Invalid reasoning level or finished episode")
        if not self.mask[level]:
            raise ValueError(f"Level {level} exceeds the remaining budget {self.remaining_resource}")
        phase = self.phase
        base_failure = self.decision.base_failure
        uncertainty = self.uncertainty
        failure = failure_probability(base_failure, uncertainty, effectiveness(PHASES[phase])[level])
        outcome, cost_draw, fatal_draw = self.draws[self.steps]
        low, high = cost_ranges(PHASES[phase])[level]
        cost = low + int(cost_draw * (high - low + 1))
        ok = bool(outcome >= failure)
        executor_action = self.decision.executor_action
        category = CATEGORY[phase]
        self.steps += 1
        self.calls += int(level > 0)
        self.module_calls += level
        self.spent += cost
        self.execution_units += 1 + cost
        self.failures += int(not ok)
        self.attempts[category] += 1
        self.category_failures[category] += int(not ok)
        self.streak = 0 if ok else self.streak + 1
        self.history.append((phase, ok))
        self.levels.append(level)
        if self.shock_step is not None and self.steps == self.shock_step:
            self.cut += self.remaining_resource - int(self.remaining_resource * self.shock[2])
        if ok:
            self._advance()
        else:
            self.fatal = bool(fatal_draw < self.decision.fatal)
        self.done = self.success or self.fatal or self.steps == HORIZON
        reward = step_reward(float(self.success), not ok, cost, self.cost_weight)
        self.last = {
            "step": self.steps, "phase": PHASES[phase], "executor_action": executor_action,
            "level": LEVELS[level], "success": ok, "base_failure": base_failure,
            "uncertainty": uncertainty, "failure_probability": failure, "cost": cost,
            "fatal": self.fatal, "remaining_resource": self.remaining_resource,
            "reward": reward, "done": self.done,
        }
        if not self.done:
            self.decision = self._decision()
        return reward, self.done
