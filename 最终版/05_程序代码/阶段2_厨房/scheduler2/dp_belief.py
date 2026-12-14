"""Belief dynamic programming: the best scheduler that only learns hazards when it reaches them.

dp.py plans with the whole hazard placement and the shock step known in advance, which PPO never
sees. Here each hazard variable is unknown until the first segment that shows it (the same moment
the observation shows it), and is then remembered. Unknown variables follow their frequency over
the training scenarios; the budget shock is unknown until it happens and follows its prior
(probability 0.3, uniform over steps 2-12). The fork-or-food question stays hidden throughout.

Approximations, all in the direction of giving this planner slightly *less* than it could use:
  - hazard variables are independent of each other apart from counter / table crowding, which are
    drawn jointly (the kitchen behind them is not inferred);
  - crowding is binned (5 bins, the lowest one carries no risk);
  - the 60-step horizon is ignored.
It still knows the recipe ahead and the simulator parameters, which PPO does not.
"""

from collections import Counter, defaultdict
import sys

import numpy as np

import breakfast as B
from dp import EVENTS

sys.setrecursionlimit(100_000)
VARS = ("drawer", "cabinet", "knife", "pan", "mug", "mugdirty", "counter", "table", "toaster",
        "coffee", "microwave", "burner")
INDEX = {v: i for i, v in enumerate(VARS)}
GONE = "x"                     # variable no remaining segment needs
CROWD_EDGES = (B.CROWD_START, .6, .75, .9)
CROWD_CENTERS = (.3, .525, .675, .825, .95)
SHOCK_SPAN = B.SHOCK_STEPS[1] - B.SHOCK_STEPS[0] + 1


def crowd_bin(c):
    return int(np.searchsorted(CROWD_EDGES, c, side="right"))


def reveals(step):
    if step.kind == "pickup":
        return {"knife": ("drawer", "knife"), "pan": ("cabinet", "pan"),
                "mug": ("mug", "mugdirty")}.get(step.item, ())
    if step.kind == "put":
        return {"counter": ("counter",), "table": ("table",), "toaster": ("toaster",),
                "coffee": ("coffee",), "microwave": ("microwave",)}.get(step.target, ())
    if step.kind == "use":
        return {"stove": ("burner",), "microwave": ("microwave",)}.get(step.target, ())
    return ()


def scene_values(scene):
    return {"drawer": scene.closed["drawer"], "cabinet": scene.closed["cabinet"],
            "knife": (scene.candidates["knife"], scene.indirect["knife"]), "pan": scene.dirty["pan"],
            "mug": (scene.candidates["mug"], scene.indirect["mug"]), "mugdirty": scene.dirty["mug"],
            "counter": crowd_bin(scene.crowd["counter"]), "table": crowd_bin(scene.crowd["table"]),
            "toaster": scene.full["toaster"], "coffee": scene.full["coffee"],
            "microwave": "occupied" if scene.microwave else "none", "burner": scene.burner}


def build_prior(count=2000):
    single = defaultdict(Counter)
    crowd = Counter()
    for s in B.scenarios("train", count):
        values = scene_values(B.Scene(s))
        for v in VARS:
            if v not in ("counter", "table"):
                single[v][values[v]] += 1
        crowd[(values["counter"], values["table"])] += 1
    prior = {v: [(x, n / count) for x, n in c.items()] for v, c in single.items()}
    return prior, {k: n / count for k, n in crowd.items()}


PRIOR, CROWD_JOINT = build_prior()


def reveal_distribution(var, known):
    if var not in ("counter", "table"):
        return PRIOR[var]
    other = known[INDEX["table" if var == "counter" else "counter"]]
    mine = 0 if var == "counter" else 1
    weights = Counter()
    for pair, p in CROWD_JOINT.items():
        if other in (None, GONE) or pair[1 - mine] == other:
            weights[pair[mine]] += p
    total = sum(weights.values())
    return [(x, p / total) for x, p in weights.items()]


def shock_hazard(s):
    """P(the shock happens after step s | it has not happened before)."""
    if not B.SHOCK_STEPS[0] <= s <= B.SHOCK_STEPS[1]:
        return 0.0
    before = B.SHOCK_PROB * (s - B.SHOCK_STEPS[0]) / SHOCK_SPAN
    return (B.SHOCK_PROB / SHOCK_SPAN) / (1 - before)


class BeliefPlanner:
    def __init__(self, scenario):
        self.scenario = scenario
        self.recipe = [B.DISHES[d] for d in scenario.dishes]
        self.scene = B.Scene(scenario)
        self.decide_memo, self.enter_memo, self.dist_memo = {}, {}, {}
        self.revealed = set()

    # ----- helpers -------------------------------------------------------------------------
    def _needed(self, dish, k, spare):
        start = 0 if spare else k
        steps = list(self.recipe[dish][start:])
        for d in self.recipe[dish + 1:]:
            steps.extend(d)
        return {v for step in steps for v in reveals(step)}

    def _canon(self, dish, k, spare, values):
        needed = self._needed(dish, k, spare)
        return tuple(x if VARS[i] in needed else GONE for i, x in enumerate(values))

    def _scene_for(self, values, microwave):
        s, v = self.scene, dict(zip(VARS, values))
        get = lambda name, default: default if v[name] in (None, GONE) else v[name]
        s.closed["drawer"], s.closed["cabinet"] = get("drawer", False), get("cabinet", False)
        s.candidates["knife"], s.indirect["knife"] = get("knife", (1, False))
        s.candidates["mug"], s.indirect["mug"] = get("mug", (1, False))
        s.dirty["pan"], s.dirty["mug"] = get("pan", False), get("mugdirty", False)
        s.crowd["counter"] = CROWD_CENTERS[get("counter", 0)]
        s.crowd["table"] = CROWD_CENTERS[get("table", 0)]
        s.full["toaster"], s.full["coffee"] = get("toaster", False), get("coffee", False)
        s.microwave = microwave if get("microwave", "none") == "occupied" else None
        s.burner = get("burner", False)
        return s

    def _distribution(self, dish, k, values, level):
        key = (dish, k, values, level)
        if key in self.dist_memo:
            return self.dist_memo[key]
        step = self.recipe[dish][k]
        out = dict.fromkeys(EVENTS, 0.0)
        for weight, content in ((.5, "metal"), (.5, "food")):
            probs = B.failure_probabilities(step, self._scene_for(values, content), level)
            fail = 1 - np.prod([1 - p for _, p, _ in probs])
            total = sum(p for _, p, _ in probs)
            out["ok"] += weight * (1 - fail)
            for _, p, consequence in probs:
                if total > 0:
                    out[consequence] += weight * fail * p / total
        dist = tuple((e, p) for e, p in out.items() if p > 0)
        self.dist_memo[key] = dist
        return dist

    @staticmethod
    def _resolve(step, values):
        v = list(values)
        def clear(name, cleared):
            if v[INDEX[name]] not in (None, GONE):
                v[INDEX[name]] = cleared
        if step.kind == "pickup":
            if step.item == "knife":
                clear("drawer", False)
            elif step.item == "pan":
                clear("cabinet", False)
                clear("pan", False)
            elif step.item == "mug":
                clear("mugdirty", False)
        elif step.kind == "put" and step.target in ("toaster", "coffee"):
            clear(step.target, False)
        elif step.kind == "use" and step.target == "microwave":
            clear("microwave", "none")
        elif step.kind == "use" and step.target == "stove":
            clear("burner", False)
        return tuple(v)

    # ----- values --------------------------------------------------------------------------
    def enter(self, state):
        """Value on arriving at a segment, before the hazards it shows are revealed."""
        if state in self.enter_memo:
            return self.enter_memo[state]
        dish, k, spare, remaining, streak, values, phase = state
        unknown = [v for v in reveals(self.recipe[dish][k]) if values[INDEX[v]] is None]
        outcomes = [(1.0, values)]
        for var in unknown:
            nxt = []
            for p, vals in outcomes:
                for x, q in reveal_distribution(var, vals):
                    w = list(vals)
                    w[INDEX[var]] = x
                    nxt.append((p * q, tuple(w)))
            outcomes = nxt
        total = sum(p * self.decide((dish, k, spare, remaining, streak, vals, phase))[0]
                    for p, vals in outcomes)
        self.enter_memo[state] = total
        return total

    def decide(self, state):
        if state in self.decide_memo:
            return self.decide_memo[state]
        dish, k, spare, remaining, streak, values, phase = state
        step = self.recipe[dish][k]
        best = (-np.inf, 0)
        for level in np.flatnonzero(B.affordable(remaining)):
            level = int(level)
            low, high = B.COST_RANGES[level]
            dist = self._distribution(dish, k, values, level)
            q = 0.0
            for cost in range(low, high + 1):
                weight = 1 / (high - low + 1)
                left = remaining - cost
                if phase >= 0:
                    s = phase + 1
                    h = shock_hazard(s)
                    after = s if s < B.SHOCK_STEPS[1] else -1
                    branches = [(1 - h, left, after)] + ([(h, left // 2, -1)] if h > 0 else [])
                else:
                    branches = [(1.0, left, -1)]
                base = -B.COST_WEIGHT * (1 + cost) / B.COST_SCALE
                for event, p in dist:
                    r = base - (event != "ok") * B.FAILURE_PENALTY - (event == "accident") * B.ACCIDENT_PENALTY
                    if event == "ok":
                        d2, k2 = dish, k + 1
                        if k2 == len(self.recipe[dish]):
                            d2, k2 = dish + 1, 0
                            if d2 == len(self.recipe):
                                q += weight * p * (r + 1.0)
                                continue
                            s2 = self.scenario.spares[d2]
                        else:
                            s2 = spare
                        vals, st = self._resolve(step, values), 0
                    elif event == "retry" and streak + 1 < B.MAX_RETRIES:
                        d2, k2, s2, vals, st = dish, k, spare, values, streak + 1
                    elif event == "ruin" and spare:
                        d2, k2, s2, vals, st = dish, 0, spare - 1, values, 0
                    else:
                        q += weight * p * r
                        continue
                    vals = self._canon(d2, k2, s2, vals)
                    future = sum(pb * self.enter((d2, k2, s2, lb, st, vals, ph)) for pb, lb, ph in branches)
                    q += weight * p * (r + future)
            if q > best[0] + 1e-12:
                best = (q, level)
        self.decide_memo[state] = best
        return best

    # ----- acting in the simulator ---------------------------------------------------------
    def state(self, env):
        if env.steps == 0:
            self.revealed = set()
        self.revealed.update(reveals(env.current))
        truth = scene_values(env.scene)
        values = tuple(truth[v] if v in self.revealed else None for v in VARS)
        spare = env.spares[env.dish]
        values = self._canon(env.dish, env.k, spare, values)
        # Only what PPO could know: no shock yet and one is still possible (not the true step).
        phase = env.steps if not env.shocked and env.steps < B.SHOCK_STEPS[1] else -1
        return (env.dish, env.k, spare, env.remaining_resource, env.segment_failures, values, phase)


def belief_policy(planner):
    def select(env, obs, draw):
        return planner.decide(planner.state(env))[1]
    return select
