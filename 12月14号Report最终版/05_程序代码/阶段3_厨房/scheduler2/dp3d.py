"""Exact dynamic programming on breakfast3d: the best any scheduler could do.

  clairvoyant  knows which hazards were placed (including fork vs. apple) and when the budget shock
               comes. An upper bound no real scheduler can reach.
  informed     the same information as PPO: hazards are unknown until their cue shows (a fork and an
               apple look the same), the shock is unknown until it happens. It holds a belief over
               which hazards are still active, built from the hazard generator's prior for this menu
               (Monte Carlo, 20 000 draws) and updated with every cue and outcome it observes. It does
               know the simulator's probabilities, which PPO does not - so it is still an upper bound
               for PPO, but a fair one.

Both maximise the simulator's expected return (the same reward PPO is trained on).
"""

from collections import Counter, defaultdict
import functools

import numpy as np

import breakfast3d as B

PRIOR_DRAWS = 20_000


@functools.lru_cache(maxsize=None)
def placement_prior(dishes, level):
    rng = np.random.default_rng(12345)
    c = Counter(B.place(rng, dishes, level) for _ in range(PRIOR_DRAWS))
    return tuple((frozenset(k), v / PRIOR_DRAWS) for k, v in c.items())


def shock_probability(steps, shocked):
    """P(the shock happens right after this many steps | it has not happened yet), under the prior."""
    lo, hi = B.SHOCK_STEPS
    if shocked or steps < lo or steps > hi:
        return 0.0
    before = B.SHOCK_PROB * (steps - lo) / (hi - lo + 1)
    return B.SHOCK_PROB / (hi - lo + 1) / (1 - before)


def signature(active, name):
    """What the scheduler can see of the hazards at this segment (fork and apple look the same)."""
    sig = []
    for h in sorted(active):
        if B.shows(h, name):
            spec = B.HAZARD_SPECS[h]
            sig.append((spec[2] or "", B.CANDIDATES.get(h, 1)))
    return tuple(sorted(set(sig)))


class Planner:
    def __init__(self, scenario, mode):
        self.sc, self.mode = scenario, mode
        self.segments = [n for d in scenario.dishes for n in B.DISHES[d]]
        self.dishes_of_seg = [d for d in scenario.dishes for _ in B.DISHES[d]]
        self.costs = [list(range(lo, hi + 1)) for lo, hi in B.COST_RANGES]
        self.memo = {}

    # -------- outcome model (mirrors breakfast3d.Environment.step) --------
    def outcomes(self, i, active, level):
        """[(next active, event, p)] for one attempt of segment i."""
        name, dish = self.segments[i], self.dishes_of_seg[i]
        last = i == len(self.segments) - 1
        can = [h for h in sorted(active) if B.shows(h, name) and B.removal_probability(h, level) > 0]
        out = defaultdict(float)
        for mask in range(1 << len(can)):
            removed = {h for j, h in enumerate(can) if mask >> j & 1}
            p = 1.0
            for j, h in enumerate(can):
                r = B.removal_probability(h, level)
                p *= r if mask >> j & 1 else 1 - r
            if p == 0:
                continue
            left = frozenset(active - removed)
            redo, fatal = B.segment_failure(self.sc.kitchen, dish, name, level, active)
            for event, q in (("fatal", fatal), ("redo", redo), ("ok", 1 - fatal - redo)):
                if q <= 0:
                    continue
                forced, _ = B.bite(left, name, last and event == "ok")
                e = forced if forced == "fatal" or (forced == "redo" and event == "ok") else event
                out[(left, e)] += p * q
        return [(a, e, p) for (a, e), p in out.items()]

    # -------- value over a belief {active set: probability} --------
    def value(self, i, steps, rem, tries, shocked, belief):
        """Expected return from here; belief is a tuple of (frozenset, p) summing to 1, already
        conditioned on what has been seen before this segment's cues."""
        groups = defaultdict(list)
        for a, p in belief:
            groups[signature(a, self.segments[i])].append((a, p))
        total = 0.0
        for members in groups.values():
            mass = sum(p for _, p in members)
            b = tuple(sorted(((a, p / mass) for a, p in members), key=lambda x: sorted(x[0])))
            total += mass * self.decide(i, steps, rem, tries, shocked, b)[1]
        return total

    def decide(self, i, steps, rem, tries, shocked, belief):
        key = (i, steps, rem, tries, shocked, tuple((tuple(sorted(a)), round(p, 9)) for a, p in belief))
        if key in self.memo:
            return self.memo[key]
        best = (0, -np.inf)
        for level in range(3):
            if rem < B.RESERVE[level]:
                continue
            q = self.q_value(i, steps, rem, tries, shocked, belief, level)
            if q > best[1] + 1e-12:
                best = (level, q)
        self.memo[key] = best
        return best

    def q_value(self, i, steps, rem, tries, shocked, belief, level):
        by_event = defaultdict(lambda: defaultdict(float))
        for a, pa in belief:
            for left, e, p in self.outcomes(i, a, level):
                by_event[e][left] += pa * p
        n = len(self.segments)
        q = 0.0
        costs = self.costs[level]
        for e, nxt in by_event.items():
            pe = sum(nxt.values())
            if pe <= 0:
                continue
            nb = tuple(sorted(((a, p / pe) for a, p in nxt.items()), key=lambda x: sorted(x[0])))
            ok = e == "ok"
            success = ok and i + 1 == n
            ntries = 0 if ok else tries + 1
            stuck = e == "redo" and ntries >= B.MAX_RETRIES
            done = success or e == "fatal" or stuck or steps + 1 == B.HORIZON
            base_r = float(success) - B.FAILURE_PENALTY * (not ok) - B.ACCIDENT_PENALTY * (e == "fatal")
            for c in costs:
                r = base_r - (1 + c) / B.COST_SCALE
                future = 0.0
                if not done:
                    left_budget = rem - c
                    ni = i + 1 if ok else i
                    future = self.after_shock(ni, steps + 1, left_budget, ntries, shocked, nb)
                q += pe * (r + future) / len(costs)
        return q

    def after_shock(self, i, steps, rem, tries, shocked, belief):
        if self.mode == "clairvoyant":
            if not shocked and steps == self.sc.shock_step:
                return self.value(i, steps, rem // 2, tries, True, belief)
            return self.value(i, steps, rem, tries, shocked, belief)
        p = shock_probability(steps, shocked)
        v = (1 - p) * self.value(i, steps, rem, tries, shocked, belief) if p < 1 else 0.0
        if p > 0:
            v += p * self.value(i, steps, rem // 2, tries, True, belief)
        return v


class DPPolicy:
    """run.py policy interface: select(env, obs, draw) -> level. Keeps the belief between calls."""

    def __init__(self, mode):
        self.mode = mode
        self.planners = {}
        self.belief = None
        self.prev = None

    def __call__(self, env, obs, draw):
        sc = env.scenario
        if env.steps == 0:
            if sc.seed not in self.planners:
                self.planners[sc.seed] = Planner(sc, self.mode)
            if self.mode == "clairvoyant":
                self.belief = ((frozenset(sc.placed), 1.0),)
            else:
                self.belief = placement_prior(sc.dishes, B.HAZARD_LEVEL) if sc.hazards else ((frozenset(), 1.0),)
            self.prev = None
        planner = self.planners[sc.seed]
        if self.prev is not None:          # condition on the outcome of the previous attempt
            i, level, belief = self.prev
            e = env.history[-1]
            nxt = defaultdict(float)
            for a, pa in belief:
                for left, ev, p in planner.outcomes(i, a, level):
                    if ev == e:
                        nxt[left] += pa * p
            mass = sum(nxt.values())
            self.belief = tuple((a, p / mass) for a, p in nxt.items()) if mass > 0 else belief
        # condition on this segment's cues
        if self.mode == "clairvoyant":
            self.belief = ((frozenset(env.active), 1.0),)
        else:
            sig = signature(env.active, env.name)
            kept = [(a, p) for a, p in self.belief if signature(a, env.name) == sig]
            mass = sum(p for _, p in kept)
            self.belief = tuple((a, p / mass) for a, p in kept) if mass > 0 else ((frozenset(env.active), 1.0),)
        b = tuple(sorted(self.belief, key=lambda x: sorted(x[0])))
        level, _ = planner.decide(env.i, env.steps, env.remaining_resource, env.tries, env.shocked, b)
        self.prev = (env.i, level, b)
        return level
