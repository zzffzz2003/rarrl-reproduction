from dataclasses import replace
from functools import lru_cache
import unittest

import numpy as np

from oracle import history_index, solve, solve_soft, success_path
from simulator import COST_RANGES, EFFECTIVENESS, RESERVE, Scenario, scenarios
from train import rule_level

SETTINGS = {"fixed": 5, "threshold": .7}


def straight_line():
    return Scenario("structured_navigation", 1, 2, frozenset({(0, 1)}), frozenset(),
                    0, 1, None, -1, 0, 50)


class OracleTests(unittest.TestCase):
    def test_one_step_has_different_return_and_success_optima(self):
        expected, tables = solve(straight_line(), SETTINGS, horizon=1)
        self.assertEqual(tables["dp_return"][0, 0, 0, 50], 0)
        self.assertEqual(tables["dp_success"][0, 0, 0, 50], 2)
        # Clear cell: base failure .06, u = .85 * .2 = .17, lambda = 1 per 400 latency units.
        self.assertAlmostEqual(expected["dp_return"]["success"], .94)
        self.assertAlmostEqual(expected["dp_return"]["discounted_return"], .94 - .03 - .0025)
        self.assertAlmostEqual(expected["dp_success"]["success"], 1 - .06 * (1 - .9 * .17))
        self.assertAlmostEqual(expected["dp_success"]["reasoning_units"], 15.5)

    def test_independent_branch_enumeration(self):
        scenario = replace(straight_line(), regions=3, goal=2,
                           edges=frozenset({(0, 1), (1, 2)}), hard=frozenset({1}))
        horizon = 4
        decisions, completes = success_path(scenario, horizon)
        self.assertTrue(completes)

        @lru_cache(None)
        def best(t, p, failures, reward):
            if p == len(decisions) or t == horizon:
                return 0.0
            ratio = sum(failures) / len(failures) if failures else 0
            uncertainty = .85 * decisions[p].local_uncertainty + .15 * ratio
            survive = 1 - decisions[p].fatal
            outcomes = []
            for level, effect in enumerate(EFFECTIVENESS):
                f = decisions[p].base_failure * (1 - effect * uncertainty)
                lo, hi = COST_RANGES[level]
                cost = (lo + hi) / 2
                bonus = int(p + 1 == len(decisions))
                win = bonus + (.99 if reward else 1) * best(
                    t + 1, p + 1, (*failures, 0)[-4:], reward
                )
                lose = survive * (.99 if reward else 1) * best(t + 1, p, (*failures, 1)[-4:], reward)
                outcomes.append((1 - f) * win + f * lose
                                - (.5 * f + (1 + cost) / 400 if reward else 0))
            return max(outcomes)

        values, _ = solve_soft(scenario, SETTINGS, horizon=horizon)
        self.assertAlmostEqual(values["dp_return"]["discounted_return"], best(0, 0, (), True))
        self.assertAlmostEqual(values["dp_success"]["success"], best(0, 0, (), False))

    def test_budgeted_solver_matches_cost_enumeration(self):
        scenario = replace(straight_line(), regions=3, goal=2, initial_resource=35,
                           edges=frozenset({(0, 1), (1, 2)}), hard=frozenset({1}))
        horizon = 5
        decisions, _ = success_path(scenario, horizon)

        @lru_cache(None)
        def value(t, p, failures, b, objective, rule=None):
            """objective: 'return' or 'success'; rule: fixed level request, or None for optimal."""
            if p == len(decisions) or t == horizon:
                return 0.0
            ratio = sum(failures) / len(failures) if failures else 0
            u = .85 * decisions[p].local_uncertainty + .15 * ratio
            survive = 1 - decisions[p].fatal
            options = []
            for level, effect in enumerate(EFFECTIVENESS):
                if b < RESERVE[level]:
                    continue
                f = decisions[p].base_failure * (1 - effect * u)
                lo, hi = COST_RANGES[level]
                bonus = int(p + 1 == len(decisions))
                total = 0.0
                for cost in range(lo, hi + 1):
                    g = .99 if objective == "return" else 1
                    win = bonus + g * value(t + 1, p + 1, (*failures, 0)[-4:], b - cost, objective, rule)
                    lose = survive * g * value(t + 1, p, (*failures, 1)[-4:], b - cost, objective, rule)
                    step = -(.5 * f + (1 + cost) / 400) if objective == "return" else 0
                    total += ((1 - f) * win + f * lose + step) / (hi - lo + 1)
                options.append((level, total))
            if rule is not None:
                wanted = min(rule_level("threshold", rule, t, u), max(l for l, _ in options))
                return dict(options)[wanted]
            return max(v for _, v in options)

        values, tables = solve(scenario, {**SETTINGS, "threshold": .4}, horizon=horizon)
        self.assertAlmostEqual(values["dp_return"]["discounted_return"], value(0, 0, (), 35, "return"))
        self.assertAlmostEqual(values["dp_success"]["success"], value(0, 0, (), 35, "success"))
        self.assertAlmostEqual(values["threshold"]["success"], value(0, 0, (), 35, "success", .4))
        self.assertEqual(tables["dp_return"].shape[-1], 36)

    def test_budget_never_binding_matches_soft_solver(self):
        scenario = replace(straight_line(), regions=3, goal=2, initial_resource=100,
                           edges=frozenset({(0, 1), (1, 2)}), hard=frozenset({1}))
        hard, _ = solve(scenario, SETTINGS, horizon=4)   # at most 4 x 20 = 80 units
        soft, _ = solve_soft(scenario, SETTINGS, horizon=4)
        for name in hard:
            for metric in hard[name]:
                self.assertAlmostEqual(hard[name][metric], soft[name][metric], msg=(name, metric))

    def test_soft_resource_and_history_encoding(self):
        scenario = scenarios("task_decomposition", "test", 1)[0]
        a, _ = solve_soft(scenario, SETTINGS)
        b, _ = solve_soft(replace(scenario, initial_resource=100), SETTINGS)
        self.assertEqual(a, b)
        poor, _ = solve(replace(scenario, initial_resource=50), SETTINGS)
        rich, _ = solve(replace(scenario, initial_resource=100), SETTINGS)
        self.assertLessEqual(poor["dp_success"]["success"], rich["dp_success"]["success"] + 1e-12)
        self.assertEqual(history_index([(0, False), (1, False), (2, True),
                                        (3, False), (4, True)]), 0b1010)

    def test_rule_metrics_match_when_the_rules_are_identical(self):
        scenario = scenarios("structured_navigation", "test", 1)[0]
        exact, _ = solve(scenario, {"fixed": 1, "threshold": 0})
        self.assertEqual(exact["always"], exact["fixed"])
        self.assertEqual(exact["always"], exact["threshold"])
        self.assertGreaterEqual(exact["dp_success"]["success"], exact["always"]["success"] - 1e-12)
        soft, _ = solve_soft(scenario, {"fixed": 1, "threshold": 0})
        np.testing.assert_allclose(soft["always"]["symbolic_module_calls"], 2 * soft["always"]["steps"])


class PhaseEffectivenessTests(unittest.TestCase):
    def test_phase_specific_effect_reaches_env_and_dp(self):
        import simulator
        keys = ("PHASE_EFFECTIVENESS", "LEG_RANGES", "SLOT_RANGE")
        saved = {k: getattr(simulator, k) for k in keys}
        try:
            scenario = scenarios("task_decomposition", "test", 1)[0]
            base, _ = solve(scenario, SETTINGS)
            # Reasoning useless everywhere: thinking can only cost, never help.
            simulator.apply_profile({"PHASE_EFFECTIVENESS": {p: [0, 0, 0] for p in
                                     ("navigate", "inspect", "pick", "carry", "deliver")}})
            useless, _ = solve(scenario, SETTINGS)
            self.assertAlmostEqual(useless["dp_success"]["success"], useless["never"]["success"])
            self.assertLessEqual(useless["dp_success"]["success"], base["dp_success"]["success"] + 1e-12)
            self.assertAlmostEqual(useless["dp_return"]["think_steps"], 0.0)
            soft, _ = solve_soft(scenario, SETTINGS)
            self.assertAlmostEqual(soft["always"]["success"], soft["never"]["success"])
        finally:
            for k, v in saved.items():
                setattr(simulator, k, v)
