"""Exact dynamic programming on the breakfast simulator: the best any scheduler could do.

For one scenario the planner knows the recipe, the hazard placement and every simulator
parameter, and maximises the same expected reward PPO is trained on, by memoised recursion over

    (dish, segment, spare left for this dish, remaining budget, failures in a row on this segment,
     unresolved hazards, steps taken while the budget shock is still ahead)

Two versions:
  clairvoyant - also knows whether the thing in the microwave is a fork or food (upper bound);
  informed    - treats it as fork or food with equal odds, like PPO, which cannot tell them apart.
                It is the optimum for PPO's own information (given the parameters). The tiny
                belief update after a retry at the microwave is ignored.

The 60-step horizon is ignored (episodes almost never reach it). Each step's reasoning cost is
uniform over its range, exactly as in the simulator.
"""

import sys

import numpy as np

import breakfast as B

sys.setrecursionlimit(100_000)
EVENTS = ("ok", "retry", "ruin", "accident")


def flags_of(scene, informed):
    mw = scene.microwave
    if informed and mw is not None:
        mw = "unknown"
    return (scene.closed["drawer"], scene.closed["cabinet"], scene.dirty["pan"], scene.dirty["mug"],
            scene.full["toaster"], scene.full["coffee"], mw, scene.burner)


def _apply(scene, flags):
    (scene.closed["drawer"], scene.closed["cabinet"], scene.dirty["pan"], scene.dirty["mug"],
     scene.full["toaster"], scene.full["coffee"], scene.microwave, scene.burner) = flags
    return scene


def _resolve(step, flags):
    f = list(flags)
    if step.kind == "pickup":
        source = B.SOURCE[step.item]
        if source == "drawer":
            f[0] = False
        elif source == "cabinet":
            f[1] = False
        if step.item == "pan":
            f[2] = False
        elif step.item == "mug":
            f[3] = False
    elif step.kind == "put" and step.target == "toaster":
        f[4] = False
    elif step.kind == "put" and step.target == "coffee":
        f[5] = False
    elif step.kind == "use" and step.target == "microwave":
        f[6] = None
    elif step.kind == "use" and step.target == "stove":
        f[7] = False
    return tuple(f)


class Planner:
    def __init__(self, scenario, informed):
        self.scenario = scenario
        self.informed = informed
        self.scene = B.Scene(scenario)
        self.recipe = [B.DISHES[d] for d in scenario.dishes]
        self.memo, self.dist_memo = {}, {}

    def _distribution(self, dish, k, flags, level):
        key = (dish, k, flags, level)
        if key in self.dist_memo:
            return self.dist_memo[key]
        step = self.recipe[dish][k]
        if flags[6] == "unknown":
            parts = [(.5, flags[:6] + ("metal",) + flags[7:]), (.5, flags[:6] + ("food",) + flags[7:])]
        else:
            parts = [(1.0, flags)]
        out = dict.fromkeys(EVENTS, 0.0)
        for weight, f in parts:
            probs = B.failure_probabilities(step, _apply(self.scene, f), level)
            fail = 1 - np.prod([1 - p for _, p, _ in probs])
            total = sum(p for _, p, _ in probs)
            out["ok"] += weight * (1 - fail)
            for _, p, consequence in probs:
                if total > 0:
                    out[consequence] += weight * fail * p / total
        dist = tuple((e, p) for e, p in out.items() if p > 0)
        self.dist_memo[key] = dist
        return dist

    def value(self, state):
        """Best expected future reward from a decision state, and the level that achieves it."""
        if state in self.memo:
            return self.memo[state]
        dish, k, spare, remaining, streak, flags, pre = state
        step = self.recipe[dish][k]
        shock = self.scenario.shock_step
        best = (-np.inf, 0)
        for level in np.flatnonzero(B.affordable(remaining)):
            level = int(level)
            low, high = B.COST_RANGES[level]
            dist = self._distribution(dish, k, flags, level)
            q = 0.0
            for cost in range(low, high + 1):
                weight = 1 / (high - low + 1)
                left = remaining - cost
                pre2 = -1 if pre < 0 else pre + 1
                if pre2 >= 0 and pre2 == shock:
                    left2, pre2 = left // 2, -1
                else:
                    left2 = left
                base = -B.COST_WEIGHT * (1 + cost) / B.COST_SCALE
                for event, p in dist:
                    if event == "ok":
                        d2, k2 = dish, k + 1
                        if k2 == len(self.recipe[dish]):
                            d2, k2 = dish + 1, 0
                            if d2 == len(self.recipe):
                                q += weight * p * (base + 1.0)
                                continue
                            s2 = self.scenario.spares[d2]
                        else:
                            s2 = spare
                        nxt = (d2, k2, s2, left2, 0, _resolve(step, flags), pre2)
                        q += weight * p * (base + self.value(nxt)[0])
                    elif event == "retry":
                        r = base - B.FAILURE_PENALTY
                        if streak + 1 >= B.MAX_RETRIES:
                            q += weight * p * r
                        else:
                            q += weight * p * (r + self.value((dish, k, spare, left2, streak + 1, flags, pre2))[0])
                    elif event == "ruin":
                        r = base - B.FAILURE_PENALTY
                        if spare:
                            q += weight * p * (r + self.value((dish, 0, spare - 1, left2, 0, flags, pre2))[0])
                        else:
                            q += weight * p * r
                    else:
                        q += weight * p * (base - B.FAILURE_PENALTY - B.ACCIDENT_PENALTY)
            if q > best[0] + 1e-12:
                best = (q, level)
        self.memo[state] = best
        return best

    def state(self, env):
        pre = env.steps if self.scenario.shock_step >= 0 and not env.shocked else -1
        return (env.dish, env.k, env.spares[env.dish], env.remaining_resource, env.segment_failures,
                flags_of(env.scene, self.informed), pre)


def dp_policy(planner):
    def select(env, obs, draw):
        return planner.value(planner.state(env))[1]
    return select
