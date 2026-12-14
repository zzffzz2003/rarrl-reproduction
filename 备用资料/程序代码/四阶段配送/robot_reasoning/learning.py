"""Masked PPO with a NumPy actor-critic, and tabular Q-learning."""

import numpy as np

from .four_stage import STATES, observation


def gae(rewards, values, next_values, terminal, gamma, lam):
    advantage = np.empty_like(values)
    carry = np.zeros(values.shape[1], dtype=values.dtype)
    for t in reversed(range(len(rewards))):
        alive = ~terminal[t]
        delta = rewards[t] + gamma * alive * next_values[t] - values[t]
        carry = delta + gamma * lam * alive * carry
        advantage[t] = carry
    return advantage


class ActorCritic:
    def __init__(self, inputs, actions, width, rng):
        self.rng = rng
        self.params = []
        for left, right, scale in ((inputs, width, 1), (width, width, 1),
                                   (width, actions + 1, .1)):
            self.params.extend([
                rng.normal(0, scale / np.sqrt(left), (left, right)).astype(np.float32),
                np.zeros(right, dtype=np.float32),
            ])
        self.m = [np.zeros_like(x) for x in self.params]
        self.v = [np.zeros_like(x) for x in self.params]
        self.updates = 0

    def forward(self, obs, masks):
        w1, b1, w2, b2, w3, b3 = self.params
        h1 = np.tanh(obs @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        out = h2 @ w3 + b3
        logits = np.where(masks, out[:, :-1], -np.inf)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        return probs, out[:, -1], h1, h2

    def choose(self, obs, mask):
        probs, *_ = self.forward(np.asarray(obs)[None, :], np.asarray(mask)[None, :])
        return int(probs[0].argmax())

    def loss_gradient(self, obs, masks, actions, old_logp, adv, targets, clip, value_coef,
                      entropy_coef):
        probs, values, h1, h2 = self.forward(obs, masks)
        logp = np.log(np.maximum(probs, 1e-30))
        idx = np.arange(len(actions))
        ratio = np.exp(logp[idx, actions] - old_logp)
        clipped = ratio.clip(1 - clip, 1 + clip)
        active = (ratio * adv <= clipped * adv)
        entropy = -(probs * logp).sum(axis=1)
        onehot = np.zeros_like(probs)
        onehot[idx, actions] = 1
        d_logits = -(adv * ratio * active)[:, None] * (onehot - probs)
        d_logits += entropy_coef * probs * (logp + entropy[:, None])
        error = values - targets
        d_out = np.column_stack((d_logits, 2 * value_coef * error)) / len(actions)
        w1, _, w2, _, w3, _ = self.params
        d_h2 = (d_out @ w3.T) * (1 - h2**2)
        d_h1 = (d_h2 @ w2.T) * (1 - h1**2)
        gradients = [obs.T @ d_h1, d_h1.sum(axis=0), h1.T @ d_h2, d_h2.sum(axis=0),
                     h2.T @ d_out, d_out.sum(axis=0)]
        loss = (-np.minimum(ratio * adv, clipped * adv) + value_coef * error**2
                - entropy_coef * entropy).mean()
        return gradients, float(loss), float(entropy.mean()), float((ratio != clipped).mean())

    def update(self, gradients, lr):
        norm = np.sqrt(sum(float(np.sum(g**2)) for g in gradients))
        if not np.isfinite(norm):
            raise FloatingPointError("Non-finite PPO gradient")
        scale = .5 / max(.5, norm)
        self.updates += 1
        for param, m, v, grad in zip(self.params, self.m, self.v, gradients):
            grad = scale * grad
            m *= .9
            m += .1 * grad
            v *= .999
            v += .001 * grad**2
            param -= lr * (m / (1 - .9**self.updates)) / (
                np.sqrt(v / (1 - .999**self.updates)) + 1e-8
            )

    def save(self, path):
        np.savez(path, **{f"p{i}": p for i, p in enumerate(self.params)})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            weights = [saved[f"p{i}"] for i in range(6)]
        network = cls(weights[0].shape[0], weights[-1].size - 1, weights[0].shape[1],
                      np.random.default_rng(0))
        network.params = weights
        return network


def ppo(envs, seed, steps, checkpoints, hp, callback):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1001]))
    initial = [env.reset() for env in envs]
    obs, mask = map(np.asarray, zip(*initial))
    model = ActorCritic(obs.shape[1], envs[0].actions, hp["width"], rng)
    lanes = len(envs)
    horizon = hp["horizon"]
    rollout = lanes * horizon
    if steps % rollout or any(t % rollout for t in checkpoints):
        raise ValueError(f"PPO steps and checkpoints must be multiples of {rollout}")
    episodes = 0
    if 0 in checkpoints:
        callback(0, model, {"episodes": 0, "updates": 0})
    for end in range(rollout, steps + 1, rollout):
        observations, masks, actions, rewards = [], [], [], []
        values, terminals, log_probs = [], [], []
        for _ in range(horizon):
            prob, val, *_ = model.forward(obs, mask)
            cumulative = prob.cumsum(axis=1, dtype=np.float64)
            cumulative /= cumulative[:, -1:]
            choice = (rng.random(lanes)[:, None] >= cumulative).sum(axis=1)
            observations.append(obs)
            masks.append(mask)
            actions.append(choice)
            values.append(val)
            log_probs.append(np.log(np.maximum(prob[np.arange(lanes), choice], 1e-30)))
            transitions = [env.step(int(a)) for env, a in zip(envs, choice)]
            reward, done = zip(*transitions)
            rewards.append(reward)
            terminals.append(done)
            episodes += sum(done)
            following = [env.reset() if terminal else env.observe()
                         for env, terminal in zip(envs, done)]
            obs, mask = map(np.asarray, zip(*following))
        last = model.forward(obs, mask)[1]
        raw = gae(np.asarray(rewards), np.asarray(values), np.asarray([*values[1:], last]),
                  np.asarray(terminals), hp["gamma"], hp["gae"])
        target = (raw + values).ravel()
        norm = ((raw - raw.mean()) / (raw.std() + 1e-8)).ravel()
        batch = (np.reshape(observations, (rollout, -1)), np.reshape(masks, (rollout, -1)),
                 np.ravel(actions), np.ravel(log_probs), norm, target)
        diagnostics = []
        for _ in range(hp["epochs"]):
            order = rng.permutation(rollout)
            for start in range(0, rollout, hp["minibatch"]):
                sub = order[start:start + hp["minibatch"]]
                gradient, *diag = model.loss_gradient(
                    *(x[sub] for x in batch), hp["clip"], hp["value_coef"], hp["entropy_coef"]
                )
                model.update(gradient, hp["lr"])
                diagnostics.append(diag)
        if end in checkpoints:
            loss, entropy, clip_fraction = np.mean(diagnostics, axis=0)
            callback(end, model, {"episodes": episodes, "updates": model.updates,
                                  "loss": float(loss), "entropy": float(entropy),
                                  "clip_fraction": float(clip_fraction)})


def greedy_table(model, hidden):
    obs = np.asarray([observation(state, hidden) for state in STATES])
    masks = np.asarray([(True, state[-1] > 0) for state in STATES])
    return model.forward(obs, masks)[0].argmax(axis=1).reshape(4, 2, 2, 5)


def q_learning(envs, seed, steps, checkpoints, hp, callback):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1002]))
    hidden = envs[0].hidden
    shape = (4, 2, 1 if hidden else 2, 5, 2)
    q = np.zeros(shape)
    visits = np.zeros(shape, dtype=np.int64)

    def key(env):
        i, risk, cue, budget = env.state
        return i, risk, 0 if hidden else cue, budget

    def report(step, episodes):
        table = q.argmax(axis=-1)
        table = np.repeat(table, 2, axis=2) if hidden else table
        callback(step, (table, q),
                 {"episodes": episodes, "updates": step,
                  "visited_state_actions": int(np.count_nonzero(visits))})

    for env in envs:
        env.reset()
    episodes = 0
    if 0 in checkpoints:
        report(0, 0)
    for step in range(1, steps + 1):
        env = envs[(step - 1) % len(envs)]
        state = key(env)
        legal = 2 if state[-1] else 1
        eps = 1 - .95 * min((step - 1) / hp["epsilon_steps"], 1)
        action = int(rng.integers(legal) if rng.random() < eps else q[state][:legal].argmax())
        reward, terminal = env.step(action)
        target = reward
        if not terminal:
            next_state = key(env)
            target += q[next_state][:2 if next_state[-1] else 1].max()
        index = (*state, action)
        visits[index] += 1
        alpha = (1 + visits[index] / hp["q_k"]) ** -.6
        q[index] += alpha * (target - q[index])
        if terminal:
            episodes += 1
            env.reset()
        if step in checkpoints:
            report(step, episodes)
