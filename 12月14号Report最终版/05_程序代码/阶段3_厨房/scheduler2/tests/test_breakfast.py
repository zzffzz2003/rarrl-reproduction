"""Breakfast simulator: recipe walk, consequences, hazard resolution, no leakage, budget shock."""

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import breakfast as B
from breakfast import Environment, Scenario
from run import evaluate, rule


def env_for(dishes, spares=None, budget=60, shock=-1, hazards=False, kitchen=1, **scene):
    s = Scenario(1, kitchen, tuple(dishes), tuple(spares or [0] * len(dishes)), budget, shock, hazards)
    env = Environment([s], 0)
    env.reset(s, 0)
    for key, value in scene.items():
        setattr(env.scene, key, value)
    return env


def force(env, ok=True, which=.0):
    env.draws[env.steps] = (.999 if ok else 0.0, which, 0.0)


class Recipe(unittest.TestCase):
    def test_observation_size(self):
        self.assertEqual(B.FEATURES, 42)
        self.assertEqual(len(env_for(["toast"]).observe()), 42)

    def test_all_success_walks_the_recipe(self):
        env = env_for(["coffee", "potato"])
        kinds = []
        while not env.done:
            kinds.append(env.current.kind)
            force(env)
            env.step(0)
        self.assertTrue(env.success)
        self.assertEqual(kinds, ["move", "pickup", "put", "use", "put"] * 2)

    def test_segment_counts(self):
        lengths = [sum(len(B.DISHES[d]) for d in s.dishes) for s in B.scenarios("train", 300)]
        self.assertGreaterEqual(min(lengths), 15)
        self.assertLessEqual(max(lengths), 24)

    def test_move_is_riskless(self):
        env = env_for(["toast"], hazards=True)
        self.assertEqual(env.current.kind, "move")
        self.assertEqual(env.true_risk(0)[0], 0.0)


class Consequences(unittest.TestCase):
    def test_retry_stays_on_segment(self):
        env = env_for(["toast"])
        force(env)
        env.step(0)
        force(env, ok=False)
        env.step(0)
        self.assertEqual((env.k, env.last["event"]), (1, "retry"))

    def test_stuck_after_repeated_retries(self):
        env = env_for(["toast"])
        force(env)
        env.step(0)
        for _ in range(B.MAX_RETRIES):
            force(env, ok=False)
            env.step(0)
        self.assertTrue(env.stuck and env.fatal and env.done)

    def test_ruin_restarts_with_spare_and_fails_without(self):
        for spare, fatal in ((1, False), (0, True)):
            env = env_for(["toast"], spares=[spare])
            for _ in range(2):
                force(env)
                env.step(0)
            force(env, ok=False)                     # slice: base risk ruins the ingredient
            env.step(0)
            self.assertEqual(env.last["event"], "ruin")
            self.assertEqual(env.fatal, fatal)
            if not fatal:
                self.assertEqual(env.k, 0)

    def test_metal_in_microwave_is_an_accident_and_food_is_not(self):
        for content in ("metal", "food"):
            env = env_for(["potato"], microwave=content)
            for _ in range(3):
                force(env)
                env.step(0)
            self.assertEqual(env.current.target, "microwave")
            names = [n for n, *_ in B.components(env.current, env.scene)]
            self.assertEqual("metal" in names, content == "metal")
            force(env, ok=False, which=.99)
            env.step(0)
            self.assertEqual(env.accident, content == "metal")

    def test_success_resolves_hazard(self):
        env = env_for(["toast"], full={"toaster": True, "coffee": False})
        while env.current.target != "toaster":
            force(env)
            env.step(0)
        self.assertGreater(env.true_risk(0)[1], .9)
        force(env)
        env.step(0)
        self.assertFalse(env.scene.full["toaster"])

    def test_reasoning_reduces_failure(self):
        env = env_for(["potato"], microwave="metal")
        for _ in range(3):
            force(env)
            env.step(0)
        p0, p1, p2 = (env.true_risk(level)[0] for level in range(3))
        self.assertGreater(p0, p1)
        self.assertGreater(p1, p2)


class Observation(unittest.TestCase):
    def test_metal_and_food_look_the_same(self):
        obs = []
        for content in ("metal", "food"):
            env = env_for(["potato"], microwave=content)
            for _ in range(3):
                force(env)
                env.step(0)
            obs.append(env.observe())
        np.testing.assert_array_equal(*obs)

    def test_progress_counts_risk_types_not_hazards(self):
        a = env_for(["potato", "coffee"], microwave="metal").observe()
        b = env_for(["potato", "coffee"]).observe()
        np.testing.assert_array_equal(a[B.BLOCK_SLICE["progress"]], b[B.BLOCK_SLICE["progress"]])

    def test_type_only_drops_risk_features(self):
        env = env_for(["toast"])
        env.observation = "type_only"
        self.assertEqual(len(env.observe()), 42 - 3 - 6 - 3 - 2)

    def test_clean_split_has_no_hazards(self):
        for s in B.scenarios("test_clean", 50):
            scene = B.Scene(s)
            self.assertFalse(any(scene.closed.values()) or any(scene.dirty.values())
                             or scene.microwave or any(scene.full.values()) or scene.burner)
            self.assertEqual(set(scene.candidates.values()), {1})

    def test_kitchen_splits_disjoint(self):
        self.assertFalse(set(B.TRAIN_KITCHENS) & set(B.TEST_KITCHENS))
        self.assertEqual(len(B.TRAIN_KITCHENS) + len(B.TEST_KITCHENS), 29)
        self.assertNotIn(8, B.KITCHEN_IDS)


class Budget(unittest.TestCase):
    def test_shock_halves_remaining(self):
        env = env_for(["toast"], budget=60, shock=2)
        force(env)
        env.step(2)
        spent = env.spent
        force(env)
        env.step(0)
        self.assertEqual(env.remaining_resource, (60 - spent) // 2)

    def test_mask_and_fallback(self):
        env = env_for(["toast"], budget=12)
        np.testing.assert_array_equal(env.mask, [True, True, False])
        with self.assertRaises(ValueError):
            env.step(2)
        self.assertEqual(B.fallback(2, 12), 1)

    def test_paired_replays_are_deterministic(self):
        tasks = B.scenarios("validation", 20)
        a = evaluate(tasks, rule("never"), replays=2)[0]
        b = evaluate(tasks, rule("never"), replays=2)[0]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
