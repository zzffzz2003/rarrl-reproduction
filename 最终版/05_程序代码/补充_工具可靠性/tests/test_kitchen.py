"""Kitchen simulator: recipe progress, chained failures, cue / posterior, paired draws, masks."""

import math
import unittest

import numpy as np

import kitchen as K
from kitchen import Environment, Scenario
from kitchen_run import evaluate, rule


def env_for(dishes, spares=None, budget=80, outcome_seed=0):
    s = Scenario(1, tuple(dishes), tuple(spares or [0] * len(dishes)), budget)
    env = Environment([s], 0)
    env.reset(s, outcome_seed)
    return env


def force(env, ok=True, consequence=.99):
    """Make the next step succeed (or fail with the given consequence draw)."""
    env.draws[env.steps] = (.999 if ok else 0.0, consequence, 0.0)


class Recipe(unittest.TestCase):
    def test_all_success_walks_the_recipe(self):
        env = env_for(["toast", "coffee"])
        kinds = []
        while not env.done:
            kinds.append(env.current[:2])
            force(env)
            env.step(0)
        self.assertTrue(env.success)
        self.assertEqual(kinds, [("fetch", None), ("acquire", "knife"), ("use", "knife"),
                                 ("acquire", "toaster"), ("use", "toaster"), ("plate", None),
                                 ("fetch", None), ("acquire", "coffee"), ("use", "coffee"),
                                 ("plate", None)])

    def test_shared_tool_is_acquired_once(self):
        env = env_for(["salad"])
        seen = []
        while not env.done:
            seen.append(env.current[:2])
            force(env)
            env.step(0)
        self.assertEqual(seen.count(("acquire", "knife")), 1)
        self.assertEqual(seen.count(("use", "knife")), 2)

    def test_success_reward_once(self):
        env = env_for(["coffee"])
        total = 0
        while not env.done:
            force(env)
            r, _ = env.step(0)
            total += r
        self.assertAlmostEqual(total, 1 - env.steps / K.COST_SCALE)


class Failures(unittest.TestCase):
    def advance_to_use(self, env, tool):
        while env.current[:2] != ("use", tool):
            force(env)
            env.step(0)

    def test_retry_stays_in_place(self):
        env = env_for(["coffee"])
        self.advance_to_use(env, "coffee")
        force(env, ok=False, consequence=.999)
        r, done = env.step(0)
        self.assertFalse(done)
        self.assertEqual(env.current[:2], ("use", "coffee"))
        self.assertEqual(env.last["event"], "retry")
        self.assertAlmostEqual(r, -K.FAILURE_PENALTY - 1 / K.COST_SCALE)

    def test_ruin_restarts_dish_with_spare_else_fatal(self):
        env = env_for(["toast"], spares=[1])
        self.advance_to_use(env, "toaster")
        brk = K.TOOL_RISK["toaster"][2][env.tools["toaster"].fragile]
        force(env, ok=False, consequence=brk + 1e-6)
        env.step(0)
        self.assertEqual(env.last["event"], "ruin")
        self.assertFalse(env.done)
        self.assertEqual((env.k, env.spares[0]), (0, 0))
        # The knife and toaster stay acquired: the restart goes fetch -> use knife.
        force(env)
        env.step(0)
        self.assertEqual(env.current[:2], ("use", "knife"))
        self.advance_to_use(env, "toaster")
        force(env, ok=False, consequence=brk + 1e-6)
        env.step(0)
        self.assertTrue(env.fatal and env.done and not env.success)

    def test_break_switches_to_alternative(self):
        env = env_for(["toast"])
        self.advance_to_use(env, "toaster")
        force(env, ok=False, consequence=0.0)
        env.step(0)
        self.assertEqual(env.last["event"], "break")
        self.assertTrue(env.tools["toaster"].broken)
        self.assertEqual(env.current[:2], ("acquire", "stove"))
        self.assertFalse(env.done)

    def test_break_without_alternative_is_fatal(self):
        env = env_for(["coffee"])
        self.advance_to_use(env, "coffee")
        force(env, ok=False, consequence=0.0)
        env.step(0)
        self.assertTrue(env.fatal and env.done)

    def test_reasoning_lowers_failure(self):
        env = env_for(["coffee"])
        self.advance_to_use(env, "coffee")
        state = env.tools["coffee"]
        env.step(2)
        expected = K.TOOL_RISK["coffee"][1][state.fragile] * (1 - K.EFFECTIVENESS[2])
        self.assertAlmostEqual(env.last["failure_probability"], round(expected, 4))


class Information(unittest.TestCase):
    def test_cue_visible_from_acquire_only(self):
        env = env_for(["coffee"])
        obs = env.observe()
        self.assertEqual(obs[K.CUE_START + 1], 0)
        force(env)
        env.step(0)
        self.assertEqual(env.current[:2], ("acquire", "coffee"))
        obs = env.observe()
        self.assertEqual(obs[K.CUE_START + 1], 1)
        self.assertAlmostEqual(obs[K.CUE_START], env.tools["coffee"].cue, places=5)

    def test_posterior_matches_monte_carlo(self):
        # P(fragile | cue in a bin, one failure at level 0) by simulation vs the exact formula.
        rng = np.random.default_rng(0)
        prior, base, brk, _ = K.TOOL_RISK["toaster"]
        n = 400_000
        fragile = rng.random(n) < prior
        cue = np.where(fragile, K.CUE_MEAN[1], K.CUE_MEAN[0]) + K.CUE_NOISE * rng.standard_normal(n)
        fail = rng.random(n) < np.where(fragile, base[1], base[0])
        no_break = rng.random(n) >= np.where(fragile, brk[1], brk[0])
        pick = (np.abs(cue - .5) < .01) & fail & no_break
        env = env_for(["toast"])
        state = env.tools["toaster"]
        state.seen, state.cue, state.events = True, .5, [(0, "retry")]
        self.assertAlmostEqual(env.posterior("toaster"), fragile[pick].mean(), delta=.02)

    def test_posterior_prior_only(self):
        env = env_for(["toast"])
        self.assertAlmostEqual(env.posterior("toaster"), K.TOOL_RISK["toaster"][0])

    def test_observation_sizes(self):
        env = env_for(["toast"])
        for name, index in K.OBSERVATION_INDEX.items():
            env.observation = name
            self.assertEqual(env.observe().shape, (len(index),))
        self.assertEqual(len(K.OBSERVATION_INDEX["no_cue"]), K.FEATURES - K.CUE_FEATURES)


class Budget(unittest.TestCase):
    def test_mask_and_fallback(self):
        env = env_for(["toast"], budget=15)
        self.assertEqual(list(env.mask), [True, True, False])
        self.assertEqual(K.fallback(2, 15), 1)
        self.assertEqual(K.fallback(2, 9), 0)
        with self.assertRaises(ValueError):
            env.step(2)

    def test_budget_never_negative(self):
        for seed in range(30):
            s = K.generate(seed)
            env = Environment([s], 0)
            env.reset(s, seed)
            while not env.done:
                env.step(int(np.flatnonzero(env.mask)[-1]))
                self.assertGreaterEqual(env.remaining_resource, 0)


class Profiles(unittest.TestCase):
    def test_apply_and_restore(self):
        c_risk, c_budget = K.TOOL_RISK, K.BUDGET_RANGE
        K.apply_profile("F")
        try:
            self.assertEqual(K.TOOL_RISK["coffee"][1], (.01, .66))
            self.assertEqual(K.BUDGET_RANGE, (40, 90))
            # Budget only: dishes and spares are the same scenario draws.
            self.assertEqual(K.generate(7).dishes, K.generate(7).dishes)
            self.assertTrue(40 <= K.generate(7).initial_resource <= 90)
        finally:
            K.apply_profile("C")
        self.assertEqual((K.TOOL_RISK, K.BUDGET_RANGE), (c_risk, c_budget))


class Pairing(unittest.TestCase):
    def test_tools_same_for_every_policy(self):
        tasks = K.scenarios("validation", 20)
        a = evaluate(tasks, rule("never"), log_uses=True)[1]
        b = evaluate(tasks, rule("tool_always"), log_uses=True)[1]
        first = lambda rows: {(r["scenario_seed"], r["tool"]): (r["fragile"], round(r["cue"], 6))
                              for r in rows if r["uses_before"] == 0}
        fa, fb = first(a), first(b)
        common = fa.keys() & fb.keys()
        self.assertGreater(len(common), 20)
        self.assertTrue(all(fa[k] == fb[k] for k in common))

    def test_same_seed_same_episode(self):
        tasks = K.scenarios("validation", 10)
        self.assertEqual(evaluate(tasks, rule("cue", .5))[0], evaluate(tasks, rule("cue", .5))[0])


if __name__ == "__main__":
    unittest.main()
