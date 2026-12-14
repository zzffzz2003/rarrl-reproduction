"""Exact finite-horizon policies for the symbolic simulator.

solve() enforces the hard budget: the state adds the remaining budget, a level is available only
if the budget covers its largest cost, and rules step down to the highest affordable level.
solve_soft() is the earlier unbudgeted solver, kept for the unbudgeted every-step reference.
"""

import numpy as np

import simulator as sim
from simulator import (
    COST_WEIGHT, HISTORY, HORIZON, PHASES, Environment,
    failure_probability, mix_uncertainty, step_reward,
)
from train import rule_level

RULES = ("never", "always", "fixed", "threshold")
OPTIMA = ("dp_return", "dp_success")
POLICIES = RULES + OPTIMA
METRICS = ("discounted_return", "success", "think_steps", "symbolic_module_calls",
           "reasoning_units", "steps", "execution_failures", "return")
DISCOUNTED, SUCCESS, THINK, MODULES, COST, STEPS, FAILURES, RETURN = range(len(METRICS))


def success_path(scenario, horizon):
    """Map a progress index to the executor state reached after that many successes."""
    env = Environment((scenario,), 0, budgeted=False)
    env.reset(scenario, outcome_seed=0)
    env.draws[:, 0] = 1.0
    decisions = []
    phases = []
    for _ in range(horizon):
        decisions.append(env.decision)
        phases.append(PHASES[env.phase])
        env.step(0)
        if env.done:
            break
    success_path.phases = phases
    return decisions, env.success


def history_index(history):
    index = 0
    for _, ok in history[-HISTORY:]:
        index = (index << 1) | int(not ok)
    return index


def oracle_policy(action_tables):
    def choose(env, obs, draw):
        progress = env.steps - env.failures
        return int(action_tables[env.scenario.seed][
            env.steps, progress, history_index(env.history), env.remaining_resource])
    return choose


def _paid(values, ranges, pad):
    """For each level, E over its uniform cost k of values[..., b - k] (budget on the last axis).

    Entries with b below the level's largest cost are never used: those levels are masked.
    """
    cumulative = np.cumsum(np.concatenate((np.zeros((*values.shape[:-1], pad)), values), axis=-1),
                           axis=-1)
    size = values.shape[-1]
    result = []
    for low, high in ranges:
        if high == 0:
            result.append(values)
            continue
        # sum_{k=low..high} values[b - k] = C[pad + b - low] - C[pad + b - high - 1]
        upper = cumulative[..., pad - low:pad - low + size]
        lower = cumulative[..., pad - high - 1:pad - high - 1 + size]
        result.append((upper - lower) / (high - low + 1))
    return result


def solve(scenario, settings, cost_weight=COST_WEIGHT, gamma=.99, horizon=HORIZON):
    """Hard-budget exact metrics for every policy and the two Bellman action tables.

    State: (step, progress, last-four outcomes, remaining budget). Tables are indexed the same way.
    """
    if not 1 <= horizon <= HORIZON:
        raise ValueError("Oracle horizon must be within the simulator horizon")
    path, completes = success_path(scenario, horizon)
    phases = success_path.phases
    size = len(path)
    budget = scenario.initial_resource
    budgets = np.arange(budget + 1)
    # Costs may differ by phase: every progress index uses the ranges of its decision's phase.
    ranges = [sim.cost_ranges(phases[i]) for i in range(size)]
    reserves = np.array([[high for _, high in r] for r in ranges])          # (size, levels)
    affordable = budgets[None, :, None] >= reserves[:, None, :]             # (size, B, levels)
    allowed = affordable[:, None]                                           # (size, 1, B, levels)
    top = affordable.sum(axis=-1) - 1                                       # (size, B)
    groups = {}
    for i, r in enumerate(ranges):
        groups.setdefault(r, []).append(i)
    pad = int(reserves.max()) + 1
    rows = np.arange(size)
    num_histories = 1 << HISTORY
    history = np.arange(num_histories)
    success_history = (history << 1) & (num_histories - 1)
    failure_history = success_history | 1
    mean_cost = np.array([[(a + b) / 2 for a, b in r] for r in ranges])   # (size, levels)
    base = np.array([d.base_failure for d in path])[:, None]
    local = np.array([d.local_uncertainty for d in path])[:, None]
    survive = 1 - np.array([d.fatal for d in path])[:, None, None]       # (size, 1, 1)
    eff = np.array([sim.effectiveness(phases[i]) for i in range(size)])[:, None, :]  # (size, 1, levels)
    completes_here = np.zeros((size, 1, 1))
    completes_here[-1] = completes
    levels = len(sim.COST_RANGES)
    policies, metrics = len(POLICIES), len(METRICS)
    tables = np.zeros((len(OPTIMA), horizon, size, num_histories, budget + 1), dtype=np.uint8)
    # Layout (policy, progress, history, metric, budget): the budget axis is contiguous.
    value = np.zeros((policies, size + 1, num_histories, metrics, budget + 1))
    R, S = POLICIES.index("dp_return"), POLICIES.index("dp_success")

    for t in reversed(range(horizon)):
        recent = min(t, HISTORY)
        low_bits = (1 << recent) - 1
        rates = np.array([int(h & low_bits).bit_count() for h in history]) / max(1, recent)
        uncertainty = mix_uncertainty(local, rates)                       # (size, H)
        fail = failure_probability(base[..., None], uncertainty[..., None], eff)
        win = 1 - fail                                                    # (size, H, levels)
        # Expected continuation per level, before choosing: (P, size, H, M, B).
        continuation = []
        paid_by_group = {r: _paid(value, r, pad) for r in groups}
        for level in range(levels):
            good = np.empty_like(value[:, 1:])
            bad = np.empty_like(value[:, 1:])
            for r, idx in groups.items():
                paid = paid_by_group[r][level]
                idx = np.asarray(idx)
                good[:, idx] = paid[:, idx + 1]
                bad[:, idx] = paid[:, idx]
            good = good[:, :, success_history]
            bad = bad[:, :, failure_history]
            w = win[None, :, :, level, None, None]
            f = (fail[..., level] * survive[..., 0])[None, :, :, None, None]
            continuation.append(w * good + f * bad)
        win_b, fail_b = win[:, :, None, :], fail[:, :, None, :]           # (size, H, 1, levels)
        cost_b = mean_cost[:, None, None, :]                              # (size, 1, 1, levels)
        immediate = step_reward(win_b * completes_here[..., None], fail_b, cost_b, cost_weight)
        stack = lambda policy, metric: np.stack([c[policy, :, :, metric] for c in continuation], -1)
        q_return = np.where(allowed, immediate + gamma * stack(R, DISCOUNTED), -np.inf)
        q_success = np.where(allowed, win_b * completes_here[..., None] + stack(S, SUCCESS), -np.inf)
        q_cost = np.where(allowed, cost_b + stack(S, COST), np.inf)
        return_action = q_return.argmax(axis=-1)                          # (size, H, B)
        best = q_success.max(axis=-1, keepdims=True)
        success_action = np.where(q_success >= best - 1e-12, q_cost, np.inf).argmin(axis=-1)
        tables[:, t] = return_action, success_action
        requested = [np.broadcast_to(rule_level(name, settings.get(name), t, uncertainty),
                                     uncertainty.shape)[..., None] for name in RULES]
        choices = np.stack([*(np.minimum(r, top[:, None, :]) for r in requested), return_action,
                            success_action])

        current = np.zeros((policies, size, num_histories, metrics, budget + 1))
        selected_fail = np.zeros(choices.shape)
        for level in range(levels):
            chosen = choices == level                                     # (P, size, H, B)
            current += chosen[:, :, :, None, :] * continuation[level]
            selected_fail += chosen * fail[None, :, :, level, None]
        selected_win = 1 - selected_fail
        selected_cost = mean_cost[rows[None, :, None, None], choices]
        completed = selected_win * completes_here
        reward = step_reward(completed, selected_fail, selected_cost, cost_weight)
        current[:, :, :, DISCOUNTED] = reward + gamma * current[:, :, :, DISCOUNTED]
        current[:, :, :, SUCCESS] += completed
        current[:, :, :, THINK] += choices > 0
        current[:, :, :, MODULES] += choices
        current[:, :, :, COST] += selected_cost
        current[:, :, :, STEPS] += 1
        current[:, :, :, FAILURES] += selected_fail
        current[:, :, :, RETURN] += reward
        value[:, :-1] = current

    exact = {name: dict(zip(METRICS, map(float, values[0, 0, :, budget])))
             for name, values in zip(POLICIES, value)}
    return exact, dict(zip(OPTIMA, tables))


def solve_soft(scenario, settings, cost_weight=COST_WEIGHT, gamma=.99, horizon=HORIZON):
    """Return each policy's exact metrics and the two Bellman action tables."""
    if not 1 <= horizon <= HORIZON:
        raise ValueError("Oracle horizon must be within the simulator horizon")
    path, completes = success_path(scenario, horizon)
    phases = success_path.phases
    eff = np.array([sim.effectiveness(phases[i]) for i in range(len(path))])[:, None, :]
    size = len(path)
    num_histories = 1 << HISTORY
    history = np.arange(num_histories)
    success_history = (history << 1) & (num_histories - 1)
    failure_history = success_history | 1
    mean_cost = np.array([[(a + b) / 2 for a, b in sim.cost_ranges(phases[i])]
                          for i in range(size)])                          # (size, levels)
    rows = np.arange(size)
    base = np.array([d.base_failure for d in path])[:, None]
    local = np.array([d.local_uncertainty for d in path])[:, None]
    survive = 1 - np.array([d.fatal for d in path])[:, None]
    completes_here = np.zeros((size, 1))
    completes_here[-1] = completes
    tables = np.empty((len(OPTIMA), horizon, size, num_histories), dtype=np.uint8)
    value = np.zeros((len(POLICIES), size + 1, num_histories, len(METRICS)))

    for t in reversed(range(horizon)):
        recent = min(t, HISTORY)
        low_bits = (1 << recent) - 1
        rates = np.array([int(h & low_bits).bit_count() for h in history]) / max(1, recent)
        uncertainty = mix_uncertainty(local, rates)
        fail = failure_probability(base[..., None], uncertainty[..., None], eff)
        win = 1 - fail
        immediate = step_reward(win * completes_here[..., None], fail, mean_cost[:, None, :],
                                cost_weight)
        after_success = value[:, 1:, success_history]
        after_failure = value[:, :-1, failure_history]

        q_return = immediate + gamma * (
            win * after_success[-2, :, :, DISCOUNTED, None]
            + fail * survive[..., None] * after_failure[-2, :, :, DISCOUNTED, None]
        )
        q_success = (
            win * (completes_here + after_success[-1, :, :, SUCCESS])[..., None]
            + fail * survive[..., None] * after_failure[-1, :, :, SUCCESS, None]
        )
        q_cost = mean_cost[:, None, :] + (
            win * after_success[-1, :, :, COST, None]
            + fail * survive[..., None] * after_failure[-1, :, :, COST, None]
        )
        return_action = q_return.argmax(axis=-1)
        success_action = np.where(q_success == q_success.max(axis=-1, keepdims=True),
                                  q_cost, np.inf).argmin(axis=-1)
        tables[:, t] = return_action, success_action
        choices = np.stack([
            *(np.broadcast_to(rule_level(name, settings.get(name), t, uncertainty), uncertainty.shape)
              for name in RULES),
            return_action, success_action,
        ])
        selected_fail = np.take_along_axis(
            np.broadcast_to(fail, (len(POLICIES), *fail.shape)), choices[..., None], axis=-1
        )[..., 0]
        selected_win = 1 - selected_fail
        selected_cost = mean_cost[rows[None, :, None], choices]
        completed = selected_win * completes_here
        reward = step_reward(completed, selected_fail, selected_cost, cost_weight)
        current = (selected_win[..., None] * after_success
                   + (selected_fail * survive)[..., None] * after_failure)
        current[..., DISCOUNTED] = reward + gamma * current[..., DISCOUNTED]
        current[..., SUCCESS] += completed
        current[..., THINK] += choices > 0
        current[..., MODULES] += choices
        current[..., COST] += selected_cost
        current[..., STEPS] += 1
        current[..., FAILURES] += selected_fail
        current[..., RETURN] += reward
        value[:, :-1] = current

    exact = {name: dict(zip(METRICS, map(float, values[0, 0])))
             for name, values in zip(POLICIES, value)}
    return exact, dict(zip(OPTIMA, tables))
