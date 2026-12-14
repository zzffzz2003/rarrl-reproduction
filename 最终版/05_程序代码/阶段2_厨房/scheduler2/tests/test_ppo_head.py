"""PPO heads: analytic actor gradient matches finite differences; save / load keeps the head."""

import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppo import ActorCritic


def loss(model, batch):
    obs, actions, old_logp, adv, target, masks = batch
    logp = model.policy(obs, masks)[0]
    probs = np.exp(logp)
    idx = np.arange(len(actions))
    ratio = np.exp(logp[idx, actions] - old_logp)
    clipped = np.clip(ratio, .8, 1.2)
    entropy = -(probs * logp).sum(axis=1)
    error = model.value(obs) - target
    return (-np.minimum(ratio * adv, clipped * adv) + .5 * error ** 2 - .01 * entropy).mean()


class Heads(unittest.TestCase):
    def check(self, head):
        rng = np.random.default_rng(0)
        model = ActorCritic(5, 8, rng, head=head)
        for p in model.params:
            p[...] = p.astype(np.float64)
        model.params = [p.astype(np.float64) for p in model.params]
        model.actor.params = model.params[:8]
        model.critic.params = model.params[8:]
        n = 16
        obs = rng.normal(size=(n, 5))
        masks = np.ones((n, 3), dtype=bool)
        masks[:4, 2] = False
        logp = model.policy(obs, masks)[0]
        actions = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
        old = logp[np.arange(n), actions] + rng.normal(0, .05, n)
        batch = (obs, actions, old, rng.normal(size=n), rng.normal(size=n), masks)
        grads, _ = model.loss_gradient(*batch, clip=.2, value_coef=.5, entropy_coef=.01)
        for i in (0, 6, 7):                       # first and last actor layers
            p, g = model.params[i], grads[i]
            for j in range(3):
                ix = np.unravel_index(j * 7 % p.size, p.shape)
                old_value = p[ix]
                p[ix] = old_value + 1e-6
                up = loss(model, batch)
                p[ix] = old_value - 1e-6
                down = loss(model, batch)
                p[ix] = old_value
                self.assertAlmostEqual((up - down) / 2e-6, g[ix], places=5)

    def test_gated_gradient(self):
        self.check("gated")

    def test_flat_gradient(self):
        self.check("flat")

    def test_masked_level_has_zero_probability(self):
        model = ActorCritic(5, 8, np.random.default_rng(1), head="flat")
        p = np.exp(model.policy(np.ones((1, 5)), np.array([[True, True, False]]))[0])
        self.assertEqual(p[0, 2], 0.0)

    def test_save_load_keeps_head(self):
        model = ActorCritic(5, 8, np.random.default_rng(2), head="flat")
        with tempfile.TemporaryDirectory() as d:
            model.save(Path(d) / "w.npz")
            self.assertEqual(ActorCritic.load(Path(d) / "w.npz").head, "flat")


if __name__ == "__main__":
    unittest.main()
