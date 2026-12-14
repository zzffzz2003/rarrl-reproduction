"""The four-stage proposal environment and independent exact evaluators."""

from itertools import product

import numpy as np

STAGES = ("navigate", "inspect", "pick", "deliver")
RISKS = (0.20, 0.40)
CONDITIONS = ("risk", "cue")
CONTEXTS = tuple(product(range(2), repeat=2))
STATES = tuple(product(range(4), range(2), range(2), range(5)))


def gain(condition, stage, risk, cue):
    low = 0.03 if stage == 1 else 0.015
    return low * (4 if (risk if condition == "risk" else cue) else 1)


def observation(state, hidden=False):
    stage, risk, cue, budget = state
    obs = np.zeros(13, dtype=np.float32)
    obs[[stage, 4 + risk, 8 + budget]] = 1
    if not hidden:
        obs[6 + cue] = 1
    return obs


class FourStage:
    actions = 2

    def __init__(self, condition, hidden, seed, lane):
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown gain condition: {condition}")
        self.condition = condition
        self.hidden = hidden
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, lane]))
        self.done = True

    def reset(self):
        self.initial_budget = self.budget = int(self.rng.integers(5))
        self.context = self.rng.integers(2, size=(4, 2)).tolist()
        self.draws = self.rng.random(4)
        self.stage = 0
        self.done = False
        return self.observe()

    @property
    def state(self):
        risk, cue = self.context[self.stage]
        return self.stage, risk, cue, self.budget

    def observe(self):
        return observation(self.state, self.hidden), (True, self.budget > 0)

    def step(self, action):
        if self.done or action not in (0, 1) or action > self.budget:
            raise ValueError("Illegal action or terminal episode")
        stage, risk, cue, _ = self.state
        success = self.draws[stage] < 1 - RISKS[risk] + action * gain(
            self.condition, stage, risk, cue
        )
        self.budget -= action
        delivered = bool(success and stage == 3)
        self.done = bool(not success or delivered)
        if not self.done:
            self.stage += 1
        return float(delivered), self.done


def solve(condition, *, hidden=False, policy=None):
    """Backward induction. A fixed policy is evaluated on the true context."""
    value = np.ones((5, 5))
    actions = np.zeros((4, 2, 2, 5), dtype=np.int8)
    advantages = np.zeros_like(actions, dtype=float)
    for stage in reversed(range(4)):
        for budget in range(5):
            total = 0.0
            for risk, cue in CONTEXTS:
                state = stage, risk, cue, budget
                act = (1 - RISKS[risk]) * value[stage + 1, budget]
                g = gain(condition, stage, risk, cue)
                if hidden:
                    g = sum(gain(condition, stage, risk, z) for z in range(2)) / 2
                think = (1 - RISKS[risk] + g) * value[stage + 1, budget - 1]
                if policy is None:
                    action = int(budget > 0 and think > act + 1e-14)
                else:
                    action = int(policy[state])
                    if action not in (0, 1) or action > budget:
                        raise ValueError(f"Illegal policy action {action} in {state}")
                actions[state] = action
                advantages[state] = think - act if budget else 0.0
                total += think if action else act
            value[stage, budget] = total / 4
    return value[0], actions, advantages


def evaluate(condition, policy):
    """Forward state occupancy, including calls on steps that fail."""
    rows = []
    occupancy = np.zeros((5, *policy.shape))
    for initial in range(5):
        live = np.eye(5)[initial]
        row = {"budget": initial, "mean_calls": 0.0}
        for stage, name in enumerate(STAGES):
            reached = float(live.sum())
            calls = 0.0
            following = np.zeros(5)
            for risk, cue, budget in product(range(2), range(2), range(5)):
                state = stage, risk, cue, budget
                action = int(policy[state])
                if action not in (0, 1) or action > budget:
                    raise ValueError(f"Illegal policy action {action} in {state}")
                mass = live[budget] / 4
                occupancy[(initial, *state)] = mass
                calls += mass * action
                p = 1 - RISKS[risk] + action * gain(condition, stage, risk, cue)
                following[budget - action] += mass * p
            row[f"reach_{name}"] = reached
            row[f"call_rate_{name}"] = calls / reached if reached else 0.0
            row["mean_calls"] += calls
            live = following
        row["success"] = float(live.sum())
        rows.append(row)
    backward, _, _ = solve(condition, policy=policy)
    np.testing.assert_allclose([row["success"] for row in rows], backward, atol=1e-12)
    return rows, occupancy


def table_from_rule(rule):
    return np.array([rule(*state) for state in STATES], dtype=np.int8).reshape(4, 2, 2, 5)


def rules(condition, samples=50_000):
    rng = np.random.default_rng(np.random.SeedSequence([710, CONDITIONS.index(condition)]))
    draws = rng.integers(2, size=(3, samples, 4, 2))
    score_rows = []
    selected = {
        "never": table_from_rule(lambda i, r, z, b: 0),
        "always": table_from_rule(lambda i, r, z, b: b > 0),
    }
    for rule, candidates in (("risk", (0, .30, .50)), ("gain", (0, .02, .04, .09, .13))):
        scores = []
        for threshold in candidates:
            b = np.broadcast_to(np.arange(1, 4)[:, None], (3, samples)).copy()
            success = np.ones((3, samples))
            for i in range(4):
                r, z = np.moveaxis(draws[:, :, i], -1, 0)
                u = .2 + .2 * r
                g = (.03 if i == 1 else .015) * (1 + 3 * (r if condition == "risk" else z))
                act = (b > 0) & ((u if rule == "risk" else g) >= threshold)
                b -= act
                success *= 1 - u + act * g
            scores.append((float(success.mean()), threshold))
        _, winner = max(scores)
        score_rows.extend(
            {"condition": condition, "rule": rule, "threshold": t, "validation_success": s,
             "selected": t == winner}
            for s, t in scores
        )
        selected[f"{rule}_threshold"] = table_from_rule(
            lambda i, r, z, b: b > 0 and (
                RISKS[r] if rule == "risk" else gain(condition, i, r, z)
            ) >= winner
        )
    return selected, score_rows


def monte_carlo(condition, policy, samples):
    """Independent simulator draws for checking the analytic evaluator."""
    rng = np.random.default_rng(np.random.SeedSequence([700, CONDITIONS.index(condition)]))
    results = []
    for initial in range(5):
        context = rng.integers(2, size=(4, 2, samples))
        draws = rng.random((4, samples))
        alive = np.ones(samples, dtype=bool)
        budget = np.full(samples, initial)
        for i, (r, z) in enumerate(context):
            a = policy[i, r, z, budget]
            g = (.03 if i == 1 else .015) * (1 + 3 * (r if condition == "risk" else z))
            alive &= draws[i] < .8 - .2 * r + a * g
            budget -= a
        results.append(float(alive.mean()))
    return results
