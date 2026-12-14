"""Regenerate tables and plots from completed runs."""

from collections import defaultdict
from itertools import product
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from .four_stage import CONDITIONS, solve
from .io import read_csv, write_csv, write_json


def interval(values):
    n = len(values)
    average = float(np.mean(values))
    if n < 2:
        return {"n": n, "mean": average, "ci_low": "", "ci_high": ""}
    radius = float(t.ppf(.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n))
    return {"n": n, "mean": average, "ci_low": average - radius,
            "ci_high": average + radius}


def group(rows, *fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    return result


def mean(rows, field):
    return float(np.mean([float(row[field]) for row in rows]))


def report_a(rows, final, output, baselines):
    aggregate = []
    for (condition, variant, algo, budget), items in group(
        final, "condition", "variant", "algorithm", "budget"
    ).items():
        aggregate.append({"condition": condition, "variant": variant, "algorithm": algo,
                          "budget": budget, **interval([float(row["success"]) for row in items]),
                          "gap_pp": mean(items, "gap_own_pp"), "mean_calls": mean(items, "mean_calls")})
    write_csv(output / "final_by_budget.csv", aggregate)
    matched = {}
    for key, items in group(final, "condition", "variant", "algorithm", "seed").items():
        middle = [r for r in items if r["budget"] in ("1", "2", "3")]
        matched[key] = (100 * mean(middle, "success"), mean(middle, "gap_own_pp"))
    paired = defaultdict(list)
    points = []
    for seed in sorted({key[3] for key in matched}):
        for condition, variant in product(CONDITIONS, ("full", "hidden")):
            ppo = matched.get((condition, variant, "ppo", seed))
            q = matched.get((condition, variant, "q", seed))
            if ppo and q:
                paired[("ppo_minus_q_success_pp", condition, variant)].append((seed, ppo[0] - q[0]))
        for algorithm in ("ppo", "q"):
            effects = {}
            for condition in CONDITIONS:
                full = matched.get((condition, "full", algorithm, seed))
                hidden = matched.get((condition, "hidden", algorithm, seed))
                if full and hidden:
                    effects[condition] = full[0] - hidden[0]
                    paired[("full_minus_hidden_pp", condition, algorithm)].append(
                        (seed, effects[condition]))
            if len(effects) == 2:
                paired[("cue_minus_risk_information_effect_pp", "both", algorithm)].append(
                    (seed, effects["cue"] - effects["risk"]))
    paired_rows = []
    for (name, condition, variant), entries in paired.items():
        meta = {"contrast": name, "condition": condition, "group": variant}
        points.extend({**meta, "seed": seed, "delta_pp": delta} for seed, delta in entries)
        paired_rows.append({**meta, **interval([delta for _, delta in entries])})
    write_csv(output / "paired.csv", paired_rows)
    write_csv(output / "paired_points.csv", points)
    convergence = []
    for key, items in group(rows, "condition", "variant", "algorithm", "seed").items():
        series = sorted((int(step), mean([r for r in rs if r["budget"] in ("1", "2", "3")],
                                         "gap_own_pp"))
                        for (step,), rs in group(items, "step").items())
        hit = next((step for i, (step, gap) in enumerate(series)
                    if all(g <= .25 for _, g in series[i:])), None)
        convergence.append(dict(zip(("condition", "variant", "algorithm", "seed"), key)) |
                           {"first_sustained_step": hit, "final_gap_pp": series[-1][1],
                            "final_within_0_25_pp": series[-1][1] <= .25})
    write_csv(output / "convergence.csv", convergence)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for condition, axis in zip(CONDITIONS, axes):
        for (algo, variant), items in group(
            [r for r in rows if r["condition"] == condition and r["budget"] in ("1", "2", "3")],
            "algorithm", "variant"
        ).items():
            x, y, spread = [], [], []
            for (step,), sub in sorted(group(items, "step").items(), key=lambda p: int(p[0][0])):
                scores = [mean(seed_rows, "gap_own_pp")
                          for seed_rows in group(sub, "seed").values()]
                x.append(int(step))
                y.append(np.mean(scores))
                spread.append(np.std(scores, ddof=1) if len(scores) > 1 else 0)
            axis.plot(x, y, label=f"{algo} / {variant}")
            axis.fill_between(x, np.array(y) - spread, np.array(y) + spread, alpha=.13)
        axis.axhline(.25, linestyle=":", color=".45")
        axis.set(title=condition.title(), xlabel="Training transitions", ylabel="Gap to own oracle (pp)")
        axis.legend(fontsize=8)
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for condition, axis in zip(CONDITIONS, axes):
        for (algo, variant), items in group([r for r in aggregate if r["condition"] == condition],
                                            "algorithm", "variant").items():
            items.sort(key=lambda r: int(r["budget"]))
            axis.plot([r["mean_calls"] for r in items], [100 * r["mean"] for r in items],
                      marker="o", label=f"{algo} / {variant}")
        for (label,), items in group([r for r in baselines if r["condition"] == condition],
                                     "policy").items():
            items.sort(key=lambda r: int(r["budget"]))
            axis.plot([float(r["mean_calls"]) for r in items],
                      [100 * float(r["success"]) for r in items], "--", alpha=.6, label=label)
        axis.set(title=condition.title(), xlabel="Expected calls per episode", ylabel="Success (%)")
        axis.legend(fontsize=7)
    fig.savefig(output / "success_vs_calls.png", dpi=170)
    plt.close(fig)


def decisions_a(runs, output):
    rows = []
    for path in sorted(runs.glob("*/decisions.csv")):
        if not path.with_name("complete.json").exists():
            continue
        config = json.loads(path.with_name("run.json").read_text(encoding="utf-8"))
        rows.extend({**{field: config[field] for field in ("condition", "variant", "algorithm", "seed")},
                     **row} for row in read_csv(path))
    write_csv(output / "state_decisions.csv", rows)
    focus = [r for r in rows if r["condition"] == "cue" and r["stage"] == "inspect"
             and r["remaining"] == "1"]
    if not focus:
        return
    panels = []
    for (algorithm, variant), items in group(focus, "algorithm", "variant").items():
        cells = group(items, "risk", "cue")
        panels.append((f"{algorithm} / {variant}",
                       np.array([[mean(cells[(risk, z)], "action") for z in ("0", "1")]
                                 for risk in ("0.2", "0.4")]),
                       np.array([[mean(cells[(risk, z)], "reach") for z in ("0", "1")]
                                 for risk in ("0.2", "0.4")])))
    oracle = solve("cue")[1][1, :, :, 1]
    panels.insert(0, ("Full oracle", oracle, np.ones_like(oracle)))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.5 * len(panels), 3), squeeze=False,
                             constrained_layout=True)
    for axis, (name, actions, reach) in zip(axes[0], panels):
        axis.imshow(np.ma.masked_where(reach == 0, actions), vmin=0, vmax=1, cmap="Blues")
        for i, j in product(range(2), repeat=2):
            axis.text(j, i, f"{actions[i, j]:.0%}" if reach[i, j] else "unseen",
                      ha="center", va="center", color="white" if actions[i, j] > .6 and reach[i, j]
                      else "black")
        axis.set(xticks=[0, 1], xticklabels=["disturb.", "ambiguity"], yticks=[0, 1],
                 yticklabels=["20%", "40%"], title=name)
    fig.suptitle("THINK frequency at inspection with one call remaining")
    fig.savefig(output / "cue_decisions.png", dpi=170)
    plt.close(fig)


def report_b(final, output, baselines):
    fields = ("success", "spent", "steps", "calls", "reached_8", "call_rate_before",
              "call_rate_after")
    summary = []
    for (variant, shock, budget), items in group(final, "variant", "shock", "budget").items():
        summary.append({"variant": variant, "shock": shock, "budget": budget,
                        **{field: mean(items, field) for field in fields}, "seeds": len(items)})
    write_csv(output / "sequence_summary.csv", summary)
    contrasts = []
    for (budget,), items in group(final, "budget").items():
        seeds = group(items, "seed")
        for variant, shocked in (("no_history", "False"), ("low", "False"), ("full", "True")):
            for field in fields:
                changes = []
                for seed_rows in seeds.values():
                    by_cell = {(r["variant"], r["shock"]): r for r in seed_rows}
                    base, other = by_cell.get(("full", "False")), by_cell.get((variant, shocked))
                    if base and other:
                        changes.append(float(base[field]) - float(other[field]))
                if changes:
                    contrasts.append({"budget": budget, "contrast": f"full_minus_{variant}_{shocked}",
                                      "metric": field, **interval(changes)})
    write_csv(output / "sequence_paired.csv", contrasts)
    fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for label, items in group([r for r in summary if r["shock"] == "False"], "variant").items():
        items.sort(key=lambda r: int(r["budget"]))
        axis.plot([r["spent"] for r in items], [r["success"] for r in items], "o-", label=label[0])
    for label, items in group([r for r in baselines if r["shock"] == "False"], "policy").items():
        items.sort(key=lambda r: int(r["budget"]))
        axis.plot([float(r["spent"]) for r in items], [float(r["success"]) for r in items],
                  "x--", label=label[0])
    axis.set(xlabel="Mean budget spent", ylabel="Task success")
    axis.legend(fontsize=8)
    fig.savefig(output / "sequence_tradeoff.png", dpi=170)
    plt.close(fig)


def report(runs, output, baseline_path):
    config = json.loads((runs / "grid.json").read_text(encoding="utf-8"))["config"]
    rows = read_csv(runs / "metrics.csv")
    if config["mode"] == "pilot" and config["stage"] == "a":
        raise ValueError("A pilot compares settings. Use selection.json or report the formal grid.")
    final = [row for row in rows if int(row["step"]) == config["steps"]]
    baselines = read_csv(baseline_path) if baseline_path else []
    write_json(output / "source.json", {"runs": str(runs), "config": config,
                                        "baselines": str(baseline_path) if baseline_path else None})
    if config["stage"] == "a":
        report_a(rows, final, output, baselines)
        decisions_a(runs, output)
    else:
        split = "test" if config["mode"] == "train-grid" else "validation"
        baselines = [r for r in baselines if r.get("split", "test") == split]
        report_b(final, output, baselines)
