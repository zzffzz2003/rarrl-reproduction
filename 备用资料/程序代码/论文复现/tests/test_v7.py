"""Per-phase costs (DP vs enumeration), budget range, ablation masks/observations, budget shock."""

from dataclasses import replace
from functools import lru_cache
import unittest

import numpy as np

import simulator
from oracle import solve, solve_soft, success_path
from simulator import Environment, Scenario, scenarios
from train import evaluate, rule

KEYS = ("PHASE_COST_RANGES", "BUDGET_RANGE", "COST_RANGES", "RESERVE", "PHASE_EFFECTIVENESS",
        "LEG_RANGES", "SLOT_RANGE", "TASK_RISK", "NAV_RISK", "EFFECTIVENESS", "LOCAL_UNCERTAINTY")
PHASE_COSTS = {"navigate": [[0, 0], [2, 4], [3, 6]], "inspect": [[0, 0], [1, 2], [2, 3]],
               "pick": [[0, 0], [1, 1], [1, 3]], "carry": [[0, 0], [3, 5], [4, 7]],
               "deliver": [[0, 0], [6, 9], [7, 12]]}


class Saved:
    def __enter__(self):
        self.saved = {k: getattr(simulator, k) for k in KEYS}

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(simulator, k, v)


def delivery(budget):
    """0-1-2: pick up at region 1, deliver at region 2; two inspection slots."""
    return Scenario("task_decomposition", 7, 3, frozenset({(0, 1), (1, 2)}), frozenset({1}),
                    0, 2, 1, 1, 2, budget)


class PhaseCostTests(unittest.TestCase):
    def test_budgeted_dp_matches_enumeration_with_phase_costs(self):
        with Saved():
            simulator.apply_profile({"PHASE_COST_RANGES": PHASE_COSTS})
            scenario = delivery(22)
            horizon = 7
            decisions, _ = success_path(scenario, horizon)
            phases = success_path.phases
            eff = simulator.EFFECTIVENESS

            @lru_cache(None)
            def value(t, p, failures, b, objective, threshold=None):
                if p == len(decisions) or t == horizon:
                    return 0.0
                ratio = sum(failures) / len(failures) if failures else 0
                u = .85 * decisions[p].local_uncertainty + .15 * ratio
                survive = 1 - decisions[p].fatal
                ranges = PHASE_COSTS[phases[p]]
                options = []
                for level in range(3):
                    lo, hi = ranges[level]
                    if b < hi:
                        continue
                    f = decisions[p].base_failure * (1 - eff[level] * u)
                    bonus = int(p + 1 == len(decisions))
                    g = .99 if objective == "return" else 1
                    total = 0.0
                    for cost in range(lo, hi + 1):
                        win = bonus + g * value(t + 1, p + 1, (*failures, 0)[-4:], b - cost, objective, threshold)
                        lose = survive * g * value(t + 1, p, (*failures, 1)[-4:], b - cost, objective, threshold)
                        step = -(.5 * f + (1 + cost) / 400) if objective == "return" else 0
                        total += ((1 - f) * win + f * lose + step) / (hi - lo + 1)
                    options.append((level, total))
                if threshold is not None:
                    wanted = 2 if u >= threshold else 0
                    return dict(options)[min(wanted, max(l for l, _ in options))]
                return max(v for _, v in options)

            values, _ = solve(scenario, {"fixed": 3, "threshold": .4}, horizon=horizon)
            self.assertAlmostEqual(values["dp_return"]["discounted_return"], value(0, 0, (), 22, "return"))
            self.assertAlmostEqual(values["dp_success"]["success"], value(0, 0, (), 22, "success"))
            self.assertAlmostEqual(values["threshold"]["success"], value(0, 0, (), 22, "success", .4))

    def test_environment_uses_phase_costs_and_reserves(self):
        with Saved():
            simulator.apply_profile({"PHASE_COST_RANGES": PHASE_COSTS})
            env = Environment((delivery(9),), 0)
            env.reset(outcome_seed=1)
            # navigate: level 2 needs 6, level 1 needs 4
            np.testing.assert_array_equal(env.mask, [True, True, True])
            env.spent = 4
            np.testing.assert_array_equal(env.mask, [True, True, False])
            self.assertEqual(rule("always")(env, None, 0), 1)
            env.spent = 0
            env.draws[:, 0] = 1.0
            env.step(2)
            self.assertTrue(3 <= env.spent <= 6)

    def test_paid_dp_equals_soft_when_budget_never_binds(self):
        with Saved():
            simulator.apply_profile({"PHASE_COST_RANGES": PHASE_COSTS})
            scenario = delivery(200)
            hard, _ = solve(scenario, {"fixed": 3, "threshold": .4}, horizon=8)
            soft, _ = solve_soft(scenario, {"fixed": 3, "threshold": .4}, horizon=8)
            for name in hard:
                for metric in hard[name]:
                    self.assertAlmostEqual(hard[name][metric], soft[name][metric], msg=(name, metric))


class BudgetRangeTests(unittest.TestCase):
    def test_budget_range_changes_only_the_budget(self):
        with Saved():
            before = scenarios("task_decomposition", "test", 20)
            simulator.apply_profile({"BUDGET_RANGE": [20, 30]})
            after = scenarios("task_decomposition", "test", 20)
            for a, b in zip(before, after):
                self.assertEqual(replace(a, initial_resource=0), replace(b, initial_resource=0))
                self.assertTrue(20 <= b.initial_resource <= 30)


class AblationTests(unittest.TestCase):
    def test_observation_blocks(self):
        env = Environment(scenarios("task_decomposition", "test", 1), 0)
        full = env.reset(outcome_seed=3)
        for name, size in (("no_budget", 43), ("no_history", 17), ("transfer_no_budget", 36),
                           ("transfer_no_history", 10)):
            e = Environment(scenarios("task_decomposition", "test", 1), 0, observation=name)
            obs = e.reset(outcome_seed=3)
            self.assertEqual(obs.shape, (size,))
        e = Environment(scenarios("task_decomposition", "test", 1), 0, observation="no_budget")
        np.testing.assert_array_equal(e.reset(outcome_seed=3), np.r_[full[:13], full[17:]])

    def test_level_restriction(self):
        env = Environment(scenarios("task_decomposition", "test", 1), 0, levels=(0, 1))
        env.reset(outcome_seed=3)
        self.assertFalse(env.mask[2])
        with self.assertRaises(ValueError):
            env.step(2)
        with self.assertRaises(ValueError):
            Environment((), 0, levels=(1, 2))


class ShockTests(unittest.TestCase):
    def test_shock_halves_remaining_once_and_keeps_draws(self):
        tasks = scenarios("task_decomposition", "test", 30)
        plain, _ = evaluate(tasks, rule("never"), 1.0)
        shocked, _ = evaluate(tasks, rule("never"), 1.0, shock=(2, 2, .5))
        for a, b in zip(plain, shocked):
            self.assertEqual(a["success"], b["success"])          # same outcome draws
            if b["steps"] >= 2:
                self.assertEqual(b["budget_cut"], a["initial_resource"] - a["initial_resource"] // 2)
            else:
                self.assertEqual(b["budget_cut"], 0)
        always, _ = evaluate(tasks, rule("always"), 1.0, shock=(1, 3, .5))
        self.assertTrue(all(r["remaining_resource"] >= 0 for r in always))
        self.assertTrue(any(r["budget_cut"] > 0 for r in always))


if __name__ == "__main__":
    unittest.main()
