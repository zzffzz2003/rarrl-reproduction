from dataclasses import replace
import tempfile
from pathlib import Path
import unittest

import numpy as np

from ppo import ActorCritic, gae, sample
from simulator import (
    CATEGORIES, FEATURES, HISTORY, HORIZON, LEVELS, PHASES, RESOURCE_FEATURES, TASK_FEATURES,
    Environment, Scenario, adjacency, hops, scenarios,
)
from train import evaluate, rule


HARD_FLAG = len(PHASES) + 1
JUNCTION_FLAG = len(PHASES) + 2
POOLED = TASK_FEATURES + RESOURCE_FEATURES + HISTORY * (len(LEVELS) + 2)


def corridor(delivery, hard=()):
    """Regions 0-1-2-3-4 in a line; delivery picks up at region 2."""
    return Scenario("task_decomposition" if delivery else "structured_navigation", 1, 5,
                    frozenset({(0, 1), (1, 2), (2, 3), (3, 4)}), frozenset(hard), 0, 4,
                    2 if delivery else None, 1 if delivery else -1, 2 if delivery else 0, 50)


class SimulatorTests(unittest.TestCase):
    def test_decomposition_requires_confirmation_and_delivery(self):
        template = corridor(True)
        env = Environment((template,), 0)
        obs = env.reset()
        env.draws[:, 0] = .99
        actions = []
        self.assertEqual(obs.shape, (FEATURES,))
        while not env.done:
            env.step(0)
            actions.append((env.last["phase"], env.last["executor_action"]))
        self.assertTrue(env.success)
        self.assertEqual(actions, [
            ("navigate", "go_1"), ("navigate", "go_2"), ("inspect", "inspect_1"),
            ("inspect", "inspect_2"), ("pick", "pick"), ("carry", "go_3"),
            ("carry", "go_4"), ("deliver", "place"),
        ])
        self.assertEqual(env.position, template.goal)

    def test_navigation_ends_on_reaching_goal(self):
        env = Environment((corridor(False),), 0)
        env.reset()
        env.draws[:, 0] = .99
        for i in range(4):
            _, done = env.step(0)
            self.assertEqual(done, i == 3)
        self.assertTrue(env.success)
        self.assertEqual(env.steps, 4)

    def test_executor_follows_shortest_route_and_flags_junctions(self):
        # 0 connects to 1 and 2 and 3; only 3 leads to the goal 4.
        template = Scenario("structured_navigation", 1, 5,
                            frozenset({(0, 1), (0, 2), (0, 3), (3, 4)}), frozenset({3}),
                            0, 4, None, -1, 0, 50)
        env = Environment((template,), 0)
        obs = env.reset()
        self.assertEqual(env.decision.movement, 3)
        self.assertEqual((obs[HARD_FLAG], obs[JUNCTION_FLAG]), (1, 1))
        self.assertEqual(env.decision.remaining_hops, 2)

    def test_failures_retry_until_horizon_without_budget(self):
        env = Environment((corridor(True),), 0, budgeted=False)
        env.reset()
        env.draws[:] = (0, .99, .99)  # every step fails, none fatally
        for i in range(HORIZON):
            reward, done = env.step(2)
            self.assertLess(reward, 0)
            self.assertEqual(done, i == HORIZON - 1)
            self.assertEqual(env.position, 0)
        self.assertFalse(env.success)
        self.assertLess(env.remaining_resource, 0)
        self.assertEqual((env.calls, env.module_calls), (50, 100))

    def test_hard_budget_masks_levels_and_never_goes_negative(self):
        env = Environment((corridor(True),), 0)
        obs = env.reset()
        env.draws[:] = (0, .99, .99)  # every step fails at the maximal cost
        budget = TASK_FEATURES
        self.assertEqual(tuple(obs[budget + 2:budget + 4]), (1, 1))
        while env.mask[2]:
            env.step(2)
        self.assertEqual(env.remaining_resource, 10)  # 50 - 20 - 20
        self.assertEqual(tuple(env.mask), (True, True, False))
        self.assertEqual(tuple(env.observe()[budget + 2:budget + 4]), (1, 0))
        with self.assertRaises(ValueError):
            env.step(2)
        env.step(1)
        self.assertEqual(tuple(env.mask), (True, False, False))
        self.assertGreaterEqual(env.remaining_resource, 0)
        self.assertEqual(rule("threshold", 0)(env, None, .5), 0)

    def test_rules_step_down_to_affordable_level(self):
        env = Environment((corridor(True),), 0)
        env.reset()
        env.spent = 35  # 15 left: plan is affordable, plan-and-verify is not
        self.assertEqual(rule("always")(env, None, .5), 1)
        env.budgeted = False
        self.assertEqual(rule("always")(env, None, .5), 2)

    def test_pooled_history_counts_attempts_failures_and_streak(self):
        env = Environment((corridor(True),), 0)
        env.reset()
        env.draws[:3] = ((0, .5, .99), (0, .5, .99), (.99, .5, .99))
        for level in (1, 2, 0):
            env.step(level)
        obs = env.observe()
        np.testing.assert_allclose(obs[POOLED:POOLED + CATEGORIES], [.3, 0, 0, 0])
        np.testing.assert_allclose(obs[POOLED + CATEGORIES:POOLED + 2 * CATEGORIES], [.4, 0, 0, 0])
        np.testing.assert_allclose(obs[POOLED + 2 * CATEGORIES:], [0, .2])
        recent = obs[TASK_FEATURES + RESOURCE_FEATURES:POOLED].reshape(HISTORY, -1)
        np.testing.assert_array_equal(recent, [[0, 0, 0, 0, 0], [0, 1, 0, 1, 0],
                                               [0, 0, 1, 1, 0], [1, 0, 0, 0, 1]])

    def test_maps_and_splits_reproducible(self):
        train = scenarios("task_decomposition", "train", 8)
        held_out = scenarios("task_decomposition", "test", 8)
        self.assertEqual(train, scenarios("task_decomposition", "train", 8))
        self.assertFalse({s.seed for s in train} & {s.seed for s in held_out})
        for s in train:
            graph = adjacency(s.regions, s.edges)
            self.assertEqual(len(hops(0, graph)), s.regions)
            self.assertIn(hops(s.start, graph)[s.work], range(3, 6))
            self.assertIn(hops(s.work, graph)[s.goal], range(3, 6))
            self.assertEqual(Scenario.from_record(s.record()), s)
        self.assertEqual(evaluate(held_out, rule("never"), 1), evaluate(held_out, rule("never"), 1))

    def test_think_uses_same_draw_with_lower_failure_rate(self):
        template = corridor(False)
        direct = Environment((template,), 1)
        aided = Environment((template,), 1)
        for env in (direct, aided):
            env.reset()
            # Clear region: ACT fails below .06; plan-and-verify lowers that to about .051.
            env.draws[0] = (.055, .5, .99)
        direct.step(0)
        aided.step(2)
        self.assertFalse(direct.last["success"])
        self.assertTrue(aided.last["success"])
        self.assertGreater(aided.spent, 0)

    def test_fatal_failure_ends_episode_but_recoverable_one_retries(self):
        template = corridor(False, hard={1})
        for fatal_draw, ended in ((.1, True), (.9, False)):
            env = Environment((template,), 0)
            env.reset()
            env.draws[0] = (0, .5, fatal_draw)
            _, done = env.step(0)
            self.assertFalse(env.last["success"])
            self.assertEqual((done, env.fatal, env.success), (ended, ended, False))
            self.assertEqual(env.position, 0)

    def test_hard_flag_is_observed(self):
        env = Environment((corridor(False, hard={1}),), 0)
        self.assertEqual(env.reset()[HARD_FLAG], 1)
        env.draws[0] = (.99, .5, .99)
        env.step(0)
        self.assertEqual(env.observe()[HARD_FLAG], 0)


    def test_transfer_observation_hides_structure_and_uncertainty(self):
        from simulator import OBSERVATION_SIZE, TRANSFER_INDEX
        hard = corridor(False, hard={1})
        full = Environment((hard,), 0)
        transfer = Environment((hard,), 0, observation="transfer")
        f, t = full.reset(), transfer.reset()
        self.assertEqual(t.shape, (OBSERVATION_SIZE["transfer"],))
        np.testing.assert_array_equal(f[TRANSFER_INDEX], t)
        # The hard flag, junction flag and u(s) are present in the full view only.
        self.assertEqual(f[HARD_FLAG], 1)
        clear = Environment((corridor(False),), 0, observation="transfer").reset()
        np.testing.assert_array_equal(clear, t)


    def test_calibration_profile_overrides_and_restores(self):
        import json
        import simulator
        keys = ("NAV_RISK", "TASK_RISK", "LOCAL_UNCERTAINTY", "EFFECTIVENESS", "COST_RANGES", "RESERVE")
        saved = {k: getattr(simulator, k) for k in keys}
        try:
            profile = json.loads((Path(__file__).parents[1] / "profiles" / "c1_profile.json").read_text())
            simulator.apply_profile(profile)
            self.assertEqual(simulator.TASK_RISK["deliver"], tuple(profile["TASK_RISK"]["deliver"]))
            self.assertEqual(simulator.RESERVE, tuple(r[1] for r in profile["COST_RANGES"]))
            env = Environment((corridor(True),), 0)
            env.reset()
            self.assertEqual(env.decision.base_failure, profile["NAV_RISK"]["clear"][0])
            with self.assertRaises(ValueError):
                simulator.apply_profile({"UNKNOWN": 1})
        finally:
            for k, v in saved.items():
                setattr(simulator, k, v)


class PPOTests(unittest.TestCase):
    def test_gae_does_not_cross_terminals(self):
        reward = np.array([[1.], [0.]])
        value = np.array([[.2], [.4]])
        following = np.array([[.4], [.8]])
        terminal = np.array([[True], [False]])
        np.testing.assert_allclose(gae(reward, value, following, terminal, 1)[:, 0], [.8, .4])

    def test_factorized_policy_and_gradient(self):
        rng = np.random.default_rng(3)
        model = ActorCritic(3, 4, rng)
        for b in model.params[1::2]:
            b += .09
        x = rng.normal(size=(6, 3)).astype(np.float32)
        action = np.array([0, 1, 2, 1, 2, 0])
        logp = model.policy(x)[0]
        np.testing.assert_allclose(np.exp(logp).sum(axis=1), 1, atol=2e-7)
        old = logp[np.arange(6), action].copy()
        old[[0, 4]] -= .4
        advantage = np.array([.3, -.2, .6, -.4, -.5, .2], dtype=np.float32)
        target = rng.normal(size=6).astype(np.float32)
        masks = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 1], [1, 0, 1], [1, 0, 0]], dtype=bool)
        args = (x, action, old, advantage, target, masks)
        gradients, _ = model.loss_gradient(*args)
        epsilon = 1e-3
        for param, grad in zip(model.params, gradients):
            for index in np.ndindex(param.shape):
                old_value = param[index].item()
                param[index] = old_value + epsilon
                plus = model.loss_gradient(*args)[1][0]
                param[index] = old_value - epsilon
                minus = model.loss_gradient(*args)[1][0]
                param[index] = old_value
                self.assertAlmostEqual((plus - minus) / (2 * epsilon), grad[index], delta=3e-4)

    def test_masked_policy_never_picks_masked_levels(self):
        rng = np.random.default_rng(5)
        model = ActorCritic(3, 4, rng)
        x = rng.normal(size=(4, 3)).astype(np.float32)
        mask = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 0, 1]], dtype=bool)
        probs = np.exp(model.policy(x, mask)[0])
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
        self.assertTrue(np.all(probs[~mask] == 0))
        draws = np.linspace(0, .999, 200)
        for row in range(4):
            picked = sample(np.repeat(model.policy(x[row:row + 1], mask[row:row + 1])[0], 200, 0), draws)
            self.assertTrue(np.all(mask[row, picked]))

    def test_checkpoint_roundtrip(self):
        x = np.ones((1, 3), dtype=np.float32)
        model = ActorCritic(3, 4, np.random.default_rng(1))
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            path = Path(root) / "policy.npz"
            model.save(path)
            loaded = ActorCritic.load(path)
            np.testing.assert_array_equal(model.policy(x)[0], loaded.policy(x)[0])
            np.testing.assert_array_equal(model.value(x), loaded.value(x))
