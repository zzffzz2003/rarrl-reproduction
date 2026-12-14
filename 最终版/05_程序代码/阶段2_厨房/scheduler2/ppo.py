"""CPU PPO-Clip with separate three-layer ReLU actor and critic.

Copied from the recipe experiment; the only change is the optional "flat" head: three logits,
one per level, instead of the gated head (act vs think, then plan vs plan_verify).
"""

import numpy as np

# Logit given to levels the budget does not cover. A finite value keeps 0 * logp at zero.
MASKED = -1e9


def gae(rewards, values, next_values, terminal, gamma=.99, lam=.95):
    advantage = np.empty_like(values)
    carry = np.zeros_like(values[0])
    for t in reversed(range(len(rewards))):
        alive = ~terminal[t]
        delta = rewards[t] + gamma * alive * next_values[t] - values[t]
        carry = delta + gamma * lam * alive * carry
        advantage[t] = carry
    return advantage


class MLP:
    def __init__(self, inputs, width, outputs, rng):
        dims = (inputs, width, width, width, outputs)
        self.params = []
        for index, (left, right) in enumerate(zip(dims, dims[1:])):
            scale = np.sqrt(2 / left) if index < 3 else .1 / np.sqrt(left)
            self.params.extend((rng.normal(0, scale, (left, right)).astype(np.float32),
                                np.zeros(right, dtype=np.float32)))

    def forward(self, inputs):
        features = [inputs]
        for w, b in zip(self.params[:-2:2], self.params[1:-2:2]):
            features.append(np.maximum(features[-1] @ w + b, 0))
        return features[-1] @ self.params[-2] + self.params[-1], features

    def backward(self, gradient, features):
        pairs = []
        for i in reversed(range(len(features))):
            pairs.append((features[i].T @ gradient, gradient.sum(axis=0)))
            if i:
                gradient = (gradient @ self.params[2 * i].T) * (features[i] > 0)
        return [array for pair in reversed(pairs) for array in pair]


class ActorCritic:
    def __init__(self, inputs, width, rng, head="gated"):
        if head not in ("gated", "flat"):
            raise ValueError(head)
        self.head = head
        self.actor = MLP(inputs, width, 2 if head == "gated" else 3, rng)
        self.critic = MLP(inputs, width, 1, rng)
        self.params = self.actor.params + self.critic.params
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.updates = 0

    def policy(self, obs, mask=None):
        raw, features = self.actor.forward(obs)
        if self.head == "flat":
            logits = raw if mask is None else np.where(mask, raw, MASKED)
            logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
            return logp, None, features
        gate, depth = raw.T
        log_lower = -np.logaddexp(0, depth)
        log_upper = -np.logaddexp(0, -depth)
        # ACT vs THINK gate, followed by a conditional choice of reasoning depth.
        logits = np.column_stack((np.zeros_like(gate), gate + log_lower, gate + log_upper))
        if mask is not None:
            logits = np.where(mask, logits, MASKED)
        logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        return logp, np.exp(log_upper), features

    def value(self, obs):
        return self.critic.forward(obs)[0][:, 0]

    def loss_gradient(self, obs, actions, old_logp, advantage, target, masks=None, clip=.2,
                      value_coef=.5, entropy_coef=.01):
        logp, upper, actor_features = self.policy(obs, masks)
        raw_values, critic_features = self.critic.forward(obs)
        probs = np.exp(logp)
        idx = np.arange(len(actions))
        ratio = np.exp(logp[idx, actions] - old_logp)
        clipped = np.clip(ratio, 1 - clip, 1 + clip)
        active = ratio * advantage <= clipped * advantage
        entropy = -(probs * logp).sum(axis=1)
        onehot = np.zeros_like(probs)
        onehot[idx, actions] = 1
        dlogit = -(ratio * advantage * active)[:, None] * (onehot - probs)
        dlogit += entropy_coef * probs * (logp + entropy[:, None])
        n = len(actions)
        error = raw_values[:, 0] - target
        if self.head == "flat":
            if masks is not None:
                dlogit = np.where(masks, dlogit, 0.0)
            actor_gradient = self.actor.backward(dlogit / n, actor_features)
        else:
            gate = dlogit[:, 1] + dlogit[:, 2]
            depth = (1 - upper) * dlogit[:, 2] - upper * dlogit[:, 1]
            actor_gradient = self.actor.backward(np.column_stack((gate, depth)) / n, actor_features)
        critic_gradient = self.critic.backward((2 * value_coef / n * error)[:, None],
                                                critic_features)
        loss = (-np.minimum(ratio * advantage, clipped * advantage)
                + value_coef * error**2 - entropy_coef * entropy).mean()
        return actor_gradient + critic_gradient, (float(loss), float(entropy.mean()),
                                                   float(np.mean(ratio != clipped)))

    def update(self, gradients, lr):
        norm = np.sqrt(sum(float(np.vdot(g, g)) for g in gradients))
        if not np.isfinite(norm):
            raise FloatingPointError("Non-finite PPO gradient")
        scale = .5 / max(norm, .5)
        self.updates += 1
        first_bias = 1 - .9**self.updates
        second_bias = 1 - .999**self.updates
        for p, m, v, g in zip(self.params, self.m, self.v, gradients):
            g = scale * g
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g * g
            p -= (lr / first_bias) * m / (np.sqrt(v / second_bias) + 1e-8)

    def save(self, path):
        np.savez_compressed(path, **{f"weight_{i}": p for i, p in enumerate(self.params)})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            head = "flat" if archive["weight_6"].shape[1] == 3 else "gated"
            model = cls(*archive["weight_0"].shape, np.random.default_rng(0), head=head)
            for i, param in enumerate(model.params):
                param[...] = archive[f"weight_{i}"]
        return model


def sample(logp, draws):
    cumulative = np.exp(logp).cumsum(axis=1, dtype=np.float64)
    cumulative /= cumulative[:, -1:]
    return (draws[:, None] >= cumulative).sum(axis=1)


def train_ppo(environments, seed, steps, checkpoints, config, on_checkpoint, on_first_episode):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7100]))
    obs = np.asarray([env.reset() for env in environments])
    mask = np.asarray([env.mask for env in environments])
    model = ActorCritic(obs.shape[1], config["width"], rng, head=config.get("head", "gated"))
    lanes, horizon = len(environments), config["horizon"]
    batch_size = lanes * horizon
    if steps % batch_size or any(t % batch_size for t in checkpoints):
        raise ValueError(f"Steps and checkpoints must be multiples of {batch_size}")
    observations = np.empty((horizon, lanes, obs.shape[1]), dtype=np.float32)
    values, log_probs, rewards = (np.empty((horizon, lanes), dtype=np.float32) for _ in range(3))
    actions = np.empty((horizon, lanes), dtype=np.int64)
    masks = np.empty((horizon, lanes, 3), dtype=bool)
    terminal = np.empty((horizon, lanes), dtype=bool)
    episodes = 0
    example = []
    saved_example = False
    if 0 in checkpoints:
        on_checkpoint(0, model, {"episodes": 0, "updates": 0})
    for end in range(batch_size, steps + 1, batch_size):
        for t in range(horizon):
            logp = model.policy(obs, mask)[0]
            action = sample(logp, rng.random(lanes))
            observations[t] = obs
            masks[t] = mask
            values[t] = model.value(obs)
            actions[t] = action
            log_probs[t] = logp[np.arange(lanes), action]
            for i, (env, level) in enumerate(zip(environments, action)):
                rewards[t, i], terminal[t, i] = env.step(int(level))
                if i == 0 and not saved_example:
                    example.append({"scenario_seed": env.scenario.seed, **env.last})
                    if terminal[t, i]:
                        on_first_episode(example)
                        saved_example = True
                if terminal[t, i]:
                    episodes += 1
                    obs[i] = env.reset()
                else:
                    obs[i] = env.observe()
                mask[i] = env.mask
        next_values = np.vstack((values[1:], model.value(obs)))
        advantage = gae(rewards, values, next_values, terminal, config["gamma"], config["gae"])
        target = (values + advantage).ravel()
        normalized = ((advantage - advantage.mean()) / (advantage.std() + 1e-8)).ravel()
        batch = (observations.reshape(batch_size, -1), actions.ravel(), log_probs.ravel(),
                 normalized, target, masks.reshape(batch_size, -1))
        diagnostics = []
        for _ in range(config["epochs"]):
            order = rng.permutation(batch_size)
            for start in range(0, batch_size, config["minibatch"]):
                ix = order[start:start + config["minibatch"]]
                gradients, diag = model.loss_gradient(
                    *(x[ix] for x in batch), clip=config["clip"], value_coef=config["value_coef"],
                    entropy_coef=config["entropy_coef"],
                )
                model.update(gradients, config["lr"])
                diagnostics.append(diag)
        if end in checkpoints:
            loss, entropy, clip_fraction = np.mean(diagnostics, axis=0)
            on_checkpoint(end, model, {"episodes": episodes, "updates": model.updates,
                                       "loss": float(loss), "entropy": float(entropy),
                                       "clip_fraction": float(clip_fraction)})
    return model
