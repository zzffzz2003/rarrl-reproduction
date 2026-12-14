import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from robot_reasoning import benchmark, four_stage as a, learning, sequence as b
from robot_reasoning.thor import (Budget, FixtureController, MockReasoner, ThorExecutor, decide,
                                  prepare_alfred)


class FourStageTests(unittest.TestCase):
    def test_reference_and_occupancy(self):
        for condition in a.CONDITIONS:
            full, policy, _ = a.solve(condition)
            hidden, hidden_policy, _ = a.solve(condition, hidden=True)
            self.assertAlmostEqual(full[0], .2401)
            self.assertAlmostEqual(full[4], .310876416015625)
            self.assertTrue(np.all(full >= hidden - 1e-12))
            np.testing.assert_allclose(hidden_policy[:, :, 0], hidden_policy[:, :, 1])
            np.testing.assert_allclose(
                [r["success"] for r in a.evaluate(condition, hidden_policy)[0]], hidden
            )
            if condition == "risk":
                np.testing.assert_allclose(full, hidden)
            else:
                np.testing.assert_allclose((full - hidden)[1:4] * 100,
                                           [.3215625, .6564328125, .5295], atol=1e-6)

    def test_failure_consumes_call_and_hidden_keeps_dynamics(self):
        full, hidden = [a.FourStage("cue", mode, 100, 0) for mode in (False, True)]
        for env in (full, hidden):
            env.reset()
            env.budget = 1
            env.draws[0] = .999
            self.assertEqual(env.step(1), (0.0, True))
            self.assertEqual(env.budget, 0)
        self.assertEqual(full.context, hidden.context)
        with self.assertRaises(ValueError):
            full.step(0)


class LearningTests(unittest.TestCase):
    def test_gae_respects_real_termination_and_bootstraps_truncation(self):
        observed = learning.gae(np.array([[1.], [0.]]), np.array([[.2], [.4]]),
                                np.array([[.4], [.8]]), np.array([[True], [False]]), 1., .95)
        np.testing.assert_allclose(observed[:, 0], [.8, .4])

    def test_manual_ppo_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(66)
        model = learning.ActorCritic(3, 3, 4, rng)
        obs = rng.normal(size=(6, 3)).astype(np.float32)
        mask = np.array([[True, True, False], [True, False, False], [True, True, True]] * 2)
        actions = np.array([1, 0, 2, 0, 0, 1])
        probability = model.forward(obs, mask)[0][np.arange(6), actions]
        # Move a positive advantage past the upper clipping boundary.
        old = np.log(probability) - np.array([.45, 0, 0, 0, 0, 0])
        args = (obs, mask, actions, old, rng.random(6) + .2, rng.random(6), .2, .5, .01)
        gradients, *_ = model.loss_gradient(*args)
        epsilon = .001
        for param, gradient in zip(model.params, gradients):
            for pos in np.ndindex(param.shape):
                initial = param[pos].item()
                param[pos] = initial + epsilon
                plus = model.loss_gradient(*args)[1]
                param[pos] = initial - epsilon
                minus = model.loss_gradient(*args)[1]
                param[pos] = initial
                self.assertAlmostEqual((plus - minus) / (2 * epsilon), gradient[pos], delta=5e-5)


class SequenceTests(unittest.TestCase):
    def test_retries_and_budget_shock(self):
        template = b.Scenario("fixed", (0,) * 7 + (3,), (1,) * 8, (0,) * 8, 50)
        env = b.Sequence([template], 1, 0, variant="low", shock=True)
        env.reset(template, np.zeros((8, 3)))
        for _ in range(7):
            self.assertFalse(env.step(1)[1])
        self.assertEqual(env.budget, 7)
        self.assertTrue(env.shock_reached)
        self.assertFalse(env.observe()[1][2])
        self.assertTrue(env.step(0)[1])
        self.assertTrue(env.success)
        env.reset(template, np.ones((8, 3)))
        for _ in range(2):
            self.assertFalse(env.step(0)[1])
            self.assertEqual(env.position, 0)
        self.assertTrue(env.step(0)[1])
        self.assertFalse(env.success)

    def test_deterministic_paired_scenarios(self):
        policy = lambda env, obs, mask: 0
        self.assertEqual(benchmark.run_sequence(policy, "test", 6),
                         benchmark.run_sequence(policy, "test", 6))
        self.assertNotEqual(b.scenarios("test", 1), b.scenarios("train", 1))


class ThorTests(unittest.TestCase):
    def test_alfred_imports_and_separates_scenes(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            path = Path(root)
            partitions = {"valid_seen": [], "valid_unseen": []}
            for i in (1, 2):
                identifier = f"pick_and_place_simple-Apple-Bowl-{i}/trial"
                partitions["valid_seen"].append({"task": identifier})
                folder = path / "valid_seen" / identifier
                folder.mkdir(parents=True)
                traj = {"scene": {"scene_num": i, "init_action": {
                    "x": 0, "y": 1, "z": 0, "rotation": 90, "horizon": 30}},
                    "pddl_params": {"object_target": "Apple", "parent_target": "Bowl"},
                    "turk_annotations": {"anns": [{"task_desc": "Put the apple in the bowl."}]}}
                (folder / "traj_data.json").write_text(json.dumps(traj), encoding="utf-8")
            splits = path / "splits.json"
            splits.write_text(json.dumps(partitions), encoding="utf-8")
            prepare_alfred(path, splits, path, 1, 1, 7)
            rows = [json.loads(line) for line in
                    (path / "thor_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["split"] for row in rows], ["calibration", "test"])
            self.assertNotEqual(rows[0]["scene"], rows[1]["scene"])
            self.assertEqual(rows[0]["init"][0]["rotation"], {"x": 0, "y": 90, "z": 0})

    def test_invalid_reasoning_falls_back_and_is_charged(self):
        class Bad(MockReasoner):
            def request(self, role, prompt, context, cap):
                return '{"choice":"illegal"}', None, None, self.model

        budget = Budget(2, 1024)
        logged = []
        choice, failed = decide(2, budget, Bad(), {"candidates": [{"id": "0"}]}, logged.append)
        self.assertEqual((choice, failed), ("0", True))
        self.assertEqual((budget.used_requests, budget.used_tokens), (1, 512))
        self.assertEqual(logged[0]["status"], "invalid_output")
        self.assertFalse(budget.mask()[2])

    def test_mock_verifier_and_environment_goal(self):
        budget = Budget(2, 1024)
        logged = []
        self.assertEqual(decide(2, budget, MockReasoner(), {"candidates": [{"id": "0"}]},
                                logged.append), ("0", False))
        self.assertEqual([call["role"] for call in logged], ["planner", "verifier"])
        self.assertEqual(budget.used_requests, 2)
        executor = ThorExecutor(FixtureController())
        executor.reset({"id": "x", "scene": "fixture", "object_type": "apple",
                        "receptacle_type": "bowl"})
        self.assertFalse(executor.success)
        self.assertTrue(executor.step(executor.candidates()[0]))
        self.assertFalse(executor.success)
        self.assertTrue(executor.step(executor.candidates()[0]))
        self.assertTrue(executor.success)
