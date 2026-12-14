"""Paired validation and evaluation for the symbolic sequence environment."""

import numpy as np

from .sequence import Sequence, scenarios


def best_level(mask):
    return max(i for i, legal in enumerate(mask) if legal)


def run_sequence(policy, split, count=None, draws_per_task=2, shock=False, variant="full"):
    templates = scenarios(split, count)
    env = Sequence(templates, 0, 0, variant=variant, shock=shock)
    root = 4200 if split == "validation" else 4300
    rows = []
    for index, template in enumerate(templates):
        for replicate in range(draws_per_task):
            rng = np.random.default_rng(np.random.SeedSequence([root, index, replicate]))
            obs, mask = env.reset(template, rng.random((len(template.stages), 3)))
            reward_sum = 0.0
            before = after = before_calls = after_calls = 0
            calls = 0
            while not env.done:
                action = policy(env, obs, mask)
                calls += int(action > 0)
                if env.steps < 7:
                    before += 1
                    before_calls += int(action > 0)
                else:
                    after += 1
                    after_calls += int(action > 0)
                reward, done = env.step(action)
                reward_sum += reward
                if not done:
                    obs, mask = env.observe()
            rows.append({"scenario": template.scenario_id, "replicate": replicate,
                         "budget": template.budget, "success": int(env.success),
                         "spent": env.spent, "remaining": env.budget, "calls": calls,
                         "steps": env.steps, "reward": reward_sum, "shock": shock,
                         "reached_8": before == 7 and after > 0,
                         "before": before, "after": after, "before_calls": before_calls,
                         "after_calls": after_calls})
    return rows


def summarize_sequence(rows):
    output = []
    for budget in sorted({r["budget"] for r in rows}):
        subset = [r for r in rows if r["budget"] == budget]
        summary = {"budget": budget, "episodes": len(subset)}
        for field in ("success", "spent", "calls", "steps", "reward", "reached_8"):
            summary[field] = float(np.mean([r[field] for r in subset]))
        for field in ("before", "after"):
            denominator = sum(r[field] for r in subset)
            summary[f"call_rate_{field}"] = (
                sum(r[f"{field}_calls"] for r in subset) / denominator if denominator else 0
            )
        output.append(summary)
    return output


def select_rules(count=None):
    policies = {"never": lambda env, obs, mask: 0,
                "highest_legal": lambda env, obs, mask: best_level(mask)}
    tuning = []
    for family, options in (("interval", (3, 5)), ("threshold", (.25, .50, .75))):
        scores = []
        for option in options:
            if family == "interval":
                policy = lambda env, obs, mask, k=option: best_level(mask) if (
                    (env.steps + 1) % k == 0
                ) else 0
            else:
                policy = lambda env, obs, mask, t=option: best_level(mask) if (
                    env.uncertainty >= t
                ) else 0
            rows = run_sequence(policy, "validation", count, draws_per_task=1)
            summary = summarize_sequence(rows)
            success = float(np.mean([r["success"] for r in summary]))
            spent = float(np.mean([r["spent"] for r in summary]))
            scores.append((success, -spent, option, policy))
        best = max(scores, key=lambda x: x[:3])
        policies[family] = best[-1]
        tuning.extend({"family": family, "setting": option, "success": success,
                       "spent": -negative_cost, "selected": option == best[2]}
                      for success, negative_cost, option, _ in scores)
    return policies, tuning
