"""Figures for the PPT from the step-4 3D episodes (align3d/eval_*.jsonl, evalx_*.jsonl).

  fig1_episodes_tokens.png   one dot per episode: tokens used (x) per policy (row); shape + color = outcome
  fig2_success_vs_tokens.png one point per policy: mean tokens vs. success rate, 95 % bootstrap interval
  fig3_episode_timeline.png  one task, every policy: which segment attempts used which level, where the hazard was
  fig4_ppo_reasoning_map.png PPO over all tasks: level per segment, hazard segments outlined
  fig5_where_reasoning_goes.png share of reasoning on real-hazard / decoy-only / normal segments, per policy
  episodes.csv              every episode: policy, outcome, tokens, calls, score (same reward as training)

    python -B plot_eval3d.py ../align3d/eval_0.jsonl ... --out ../PPT_figures
"""

import argparse
import collections
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
GOOD, SERIOUS, CRITICAL = "#0ca30c", "#ec835a", "#d03b3b"          # status colors (outcome is a state)
LEVEL = {0: "#e8e7e2", 1: "#86b6ef", 2: "#1c5cab"}                    # ordinal blue ramp
HIGHLIGHT = "#2a78d6"
# Categorical slots 1-7 (validated: validate_palette.js, light mode), fixed per policy, never by rank.
POLICY_COLOR = {"ppo": "#2a78d6", "feature": "#eb6834", "step_type": "#1baf7a", "heuristic": "#eda100",
                "always": "#e87ba4", "always_unbudgeted": "#008300", "never": "#6250d6"}
ORDER = ("never", "always", "always_unbudgeted", "heuristic", "step_type", "feature", "ppo")
NAMES = {"never": "Never think", "always": "Always think (budgeted)", "always_unbudgeted": "Always think (unbudgeted)",
         "heuristic": "Simple heuristic", "step_type": "Step-type rule", "feature": "Risk-feature rule", "ppo": "PPO scheduler"}
SHOWS = {"metal_in_microwave": {"potato_into_microwave", "heat"}, "microwave_food": {"potato_into_microwave", "heat"},
         "dirty_pan": {"pan_on_stove", "crack_egg", "cook_egg"}, "dirty_mug": {"mug_into_machine", "brew"},
         "dirty_mugs_one_clean": {"mug_into_machine", "brew"}, "extra_mugs": {"mug_into_machine", "brew"},
         "dirty_bowl": {"egg_into_bowl"}, "stove_left_on": "all"}
REAL = {"metal_in_microwave", "dirty_pan", "dirty_mug", "dirty_mugs_one_clean", "stove_left_on"}
HZ_NAMES = {"metal_in_microwave": "fork in microwave", "microwave_food": "apple in microwave (decoy)", "dirty_pan": "dirty pan",
            "dirty_mug": "dirty mug", "dirty_mugs_one_clean": "only one clean mug", "extra_mugs": "extra clean mugs (decoy)",
            "dirty_bowl": "dirty bowl (decoy)", "stove_left_on": "burner left on"}
SEG_CN = {"get_knife": "get knife", "slice_bread": "slice bread", "put_knife_down": "put knife down",
          "bread_into_toaster": "bread into toaster", "toast": "toast", "toast_to_plate": "toast to plate",
          "pan_on_stove": "pan on stove", "get_egg": "get egg", "crack_egg": "crack egg", "cook_egg": "cook egg",
          "mug_into_machine": "mug into machine", "brew": "brew", "get_potato": "get potato",
          "potato_into_microwave": "potato into microwave", "heat": "heat", "potato_to_plate": "potato to plate",
          "egg_into_bowl": "egg into bowl", "get_apple": "get apple", "apple_into_microwave": "apple into microwave",
          "heat_apple": "bake apple", "apple_to_plate": "apple to plate", "slice_tomato": "slice tomato",
          "tomato_to_plate": "tomato to plate"}


EVENT_CN = {"metal_in_running_microwave": "metal in running microwave", "fragile_dropped": "fragile item dropped",
            "knife_dropped": "knife dropped", "broken": "object broken", "egg_cracked_outside_vessel": "egg cracked outside pan",
            "unintended_slice": "sliced the wrong item", "unintended_crack": "cracked the wrong egg",
            "cooked_in_dirty_vessel": "cooked in a dirty pan", "drink_in_dirty_cup": "coffee in a dirty mug",
            "stove_left_on": "burner left on"}


def outcome(r):
    return "Success" if r["success"] else "Fatal" if r["fatal"] and not r["stuck"] else "Stuck" if r["stuck"] else "Fatal"


def score(r):
    """The training reward, recomputed: +1 success, -0.5 per failed attempt, -1 fatal, -(1 + cost) / 400 per step."""
    s = float(r["success"])
    for d in r["decisions"]:
        s -= .5 * (d["outcome"] != "ok") + 1.0 * (d["outcome"] == "fatal") + (1 + round(d["tokens"] / 100)) / 400
    if not r["success"] and r["fatal"] and all(d["outcome"] != "fatal" for d in r["decisions"]):
        s -= 1.0                                           # fatal at the episode end (a burner left on)
    return s


def hazard_segment(r, seg, stove=True):
    return any(h in REAL and (SHOWS[h] == "all" and stove or SHOWS[h] != "all" and seg in SHOWS[h])
               for h, ok in r["placed_ok"].items() if ok)


def decoy_segment(r, seg):
    """A decoy shows here and no real hazard does (the stove counts only for its own check)."""
    placed = {h for h, ok in r["placed_ok"].items() if ok}
    return (any(h not in REAL and seg in SHOWS[h] for h in placed)
            and not hazard_segment(r, seg, stove=False))


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def fig_dots(rows, pols, out, n_tasks):
    fig, ax = plt.subplots(figsize=(13, 5.8), facecolor=SURFACE)
    style(ax)
    rng = random.Random(0)
    marks = {"Success": dict(marker="o", s=46, facecolor=GOOD, edgecolor=SURFACE, linewidth=1.2),
             "Fatal": dict(marker="X", s=58, facecolor=CRITICAL, edgecolor=SURFACE, linewidth=1.0),
             "Stuck": dict(marker="s", s=40, facecolor="none", edgecolor=SERIOUS, linewidth=1.8)}
    xmax = max(r["tok"] for r in rows) * 1.02
    for y, p in enumerate(reversed(pols)):
        rs = [r for r in rows if r["policy"] == p]
        for o, m in marks.items():
            pts = [r for r in rs if r["out"] == o]
            ax.scatter([r["tok"] for r in pts], [y + rng.uniform(-.28, .28) for _ in pts], zorder=3, **m)
        mean_tok = sum(r["tok"] for r in rs) / len(rs)
        ax.plot([mean_tok, mean_tok], [y - .38, y + .38], color=INK, linewidth=2, zorder=4)
        succ = sum(r["out"] == "Success" for r in rs)
        ax.text(1.01, y, f"{succ}/{len(rs)} succeeded · mean {mean_tok:,.0f} tokens", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=10, color=INK, fontweight="bold" if p == "ppo" else "normal")
    ax.set_yticks(range(len(pols)))
    ax.set_yticklabels([NAMES[p] for p in reversed(pols)], fontsize=11, color=INK)
    for lbl, p in zip(ax.get_yticklabels(), reversed(pols)):
        if p == "ppo":
            lbl.set_fontweight("bold")
    if xmax > 8000:     # one policy uses ~10x the tokens: linear up to 1,000, log above
        ax.set_xscale("symlog", linthresh=1000, linscale=1.2)
        ticks = [t for t in (0, 500, 1000, 2000, 5000, 10000, 20000, 40000) if t <= xmax * 1.05]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:,}" for t in ticks])
        ax.set_xlim(-60, xmax * 1.05)
    else:
        ax.set_xlim(-xmax * .02, xmax)
    ax.set_xlabel("LLM tokens used in the episode (input + output; log scale above 1,000)" if xmax > 8000 else
                  "LLM tokens used in the episode (input + output)", color=INK2, fontsize=11)
    ax.set_title(f"Every 3D episode: {n_tasks} tasks × {len(pols)} policies (one dot = one episode; bar = mean tokens)",
                 loc="left", fontsize=13, color=INK, pad=12)
    handles = [plt.scatter([], [], **m) for m in marks.values()]
    ax.legend(handles, list(marks), loc="lower center", bbox_to_anchor=(.5, -.24), ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.18, right=.72, bottom=.2, top=.9)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def bootstrap(xs, n=4000, seed=0):
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return bs[int(.025 * n)], bs[int(.975 * n)]


def fig_summary(rows, pols, out, n_tasks):
    fig, ax = plt.subplots(figsize=(9, 5.6), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    for p in pols:
        rs = [r for r in rows if r["policy"] == p]
        xs = [float(r["out"] == "Success") for r in rs]
        m, (lo, hi) = sum(xs) / len(xs), bootstrap(xs)
        tok = sum(r["tok"] for r in rs) / len(rs)
        color = HIGHLIGHT if p == "ppo" else INK2
        ax.errorbar(tok, 100 * m, yerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt="o", color=color, ecolor=color,
                    elinewidth=1.5, capsize=4, markersize=9 if p == "ppo" else 7, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(NAMES[p], (tok, 100 * m), xytext=(8, 6), textcoords="offset points", fontsize=10,
                    color=INK, fontweight="bold" if p == "ppo" else "normal")
    ax.set_xlabel("Mean LLM tokens per episode (left = cheaper)", color=INK2, fontsize=11)
    ax.set_ylabel("Success rate (%, bars = 95% CI)", color=INK2, fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_title(f"Success vs. reasoning cost (3D, {n_tasks} tasks, unseen kitchens)", loc="left", fontsize=13, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def pick_task(by_task, pols):
    """A task with a real hazard and a decoy where PPO succeeds and never-think fails."""
    best = None
    for t, rs in by_task.items():
        if not all(p in rs for p in pols):
            continue
        placed = {h for h, ok in rs["ppo"]["placed_ok"].items() if ok}
        real, decoy = placed & REAL, placed - REAL
        good = rs["ppo"]["success"] and not rs["never"]["success"]
        key = (good, bool(real and decoy), "metal_in_microwave" in placed or "microwave_food" in placed,
               -len(rs["ppo"]["decisions"]))
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


def fig_timeline(by_task, pols, task, out):
    rs = by_task[task]
    placed = {h for h, ok in rs["ppo"]["placed_ok"].items() if ok}
    width = max(len(rs[p]["decisions"]) for p in pols)
    fig, ax = plt.subplots(figsize=(max(11, .62 * width + 3.5), .62 * len(pols) + 2.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for y, p in enumerate(reversed(pols)):
        for x, d in enumerate(rs[p]["decisions"]):
            ax.add_patch(Rectangle((x + .06, y + .12), .88, .76, facecolor=LEVEL[d["level"]],
                                   edgecolor=SURFACE, linewidth=2, zorder=2))
            if hazard_segment(rs[p], d["segment"]):
                ax.add_patch(Rectangle((x + .06, y + .12), .88, .76, facecolor="none", edgecolor=SERIOUS,
                                       linewidth=2.2, zorder=3))
            if d["outcome"] == "fatal":
                ax.text(x + .5, y + .5, "✕", ha="center", va="center", color=CRITICAL, fontsize=16, fontweight="bold", zorder=4)
            elif d["outcome"] == "redo":
                ax.text(x + .5, y + .5, "↻", ha="center", va="center", color=INK, fontsize=12, zorder=4)
        r = rs[p]
        why = ", ".join(dict.fromkeys(EVENT_CN.get(e, e) for e in r["fatal_events"]))
        end = "Success" if r["success"] else ("Fatal: " + why) if r["fatal"] and not r["stuck"] else "Stuck"
        ax.text(len(r["decisions"]) + .2, y + .5, end, va="center", fontsize=10,
                color=GOOD if r["success"] else CRITICAL)
    ax.set_yticks([y + .5 for y in range(len(pols))])
    ax.set_yticklabels([NAMES[p] for p in reversed(pols)], fontsize=11, color=INK)
    ppo = rs["ppo"]["decisions"]
    ax.set_xticks([x + .5 for x in range(len(ppo))])
    ax.set_xticklabels([SEG_CN.get(d["segment"], d["segment"]) for d in ppo], rotation=40, ha="right", fontsize=9, color=INK2)
    ax.set_xlim(0, width + 5)
    ax.set_ylim(0, len(pols))
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    hz = ", ".join(HZ_NAMES[h] for h in sorted(placed))
    ax.set_title(f"Same task, every policy: where it reasoned\nTask {task}, kitchen {rs['ppo']['kitchen']}; hazards placed: {hz}",
                 loc="left", fontsize=12, color=INK, pad=12)
    legend = [Rectangle((0, 0), 1, 1, facecolor=LEVEL[0]), Rectangle((0, 0), 1, 1, facecolor=LEVEL[1]),
              Rectangle((0, 0), 1, 1, facecolor=LEVEL[2]), Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=SERIOUS, linewidth=2)]
    ax.legend(legend, ["Level 0: act (no LLM)", "Level 1: LLM low + compact view", "Level 2: LLM high + full view", "Real-hazard cue shown"],
              loc="lower center", bbox_to_anchor=(.5, .045), bbox_transform=fig.transFigure, ncol=4, frameon=False, fontsize=10)
    fig.text(.02, .015, "✕ fatal   ↻ segment redone   (x-axis labels follow the PPO row; other rows in their own attempt order)",
             fontsize=9, color=INK2)
    fig.subplots_adjust(left=.2, right=.98, bottom=.36, top=.86)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_ppo_map(by_task, out):
    tasks = [t for t in by_task if "ppo" in by_task[t]]
    width = max(len(by_task[t]["ppo"]["decisions"]) for t in tasks)
    fig, ax = plt.subplots(figsize=(.42 * width + 3, .26 * len(tasks) + 2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    on_hz = off_hz = calls_hz = calls_off = 0
    stove_eps = stove_fixed = 0
    for y, t in enumerate(tasks):
        r = by_task[t]["ppo"]
        stove = r["placed_ok"].get("stove_left_on")
        if stove:
            stove_eps += 1
            stove_fixed += any(d["level"] > 0 for d in r["decisions"])
            ax.text(-.15, y + .5, "burner on", ha="right", va="center", fontsize=7, color=SERIOUS)
        for x, d in enumerate(r["decisions"]):
            hz = hazard_segment(r, d["segment"], stove=False)
            ax.add_patch(Rectangle((x + .05, y + .08), .9, .84, facecolor=LEVEL[d["level"]], edgecolor=SURFACE, linewidth=1))
            if hz:
                ax.add_patch(Rectangle((x + .05, y + .08), .9, .84, facecolor="none", edgecolor=SERIOUS, linewidth=1.3))
            on_hz += hz
            off_hz += not hz
            calls_hz += hz and d["level"] > 0
            calls_off += (not hz) and d["level"] > 0
        ax.text(len(r["decisions"]) + .3, y + .5, "Success" if r["success"] else "Fail", va="center", fontsize=7,
                color=GOOD if r["success"] else CRITICAL)
    ax.set_xlim(-2.2, width + 2)
    ax.set_ylim(0, len(tasks))
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Where PPO reasons: {len(tasks)} tasks, one row per episode, one cell per segment attempt\n"
                 f"Segments showing fork / dirty pan / dirty mug: reasoned on {calls_hz} of {on_hz} ({100 * calls_hz / max(on_hz, 1):.0f}%); "
                 f"other segments: {calls_off} of {off_hz} ({100 * calls_off / max(off_hz, 1):.0f}%)\n"
                 f"'Burner left on' is visible on every segment (marked at row start): reasoned at least once in {stove_fixed} of {stove_eps} episodes",
                 loc="left", fontsize=11, color=INK)
    legend = [Rectangle((0, 0), 1, 1, facecolor=LEVEL[0]), Rectangle((0, 0), 1, 1, facecolor=LEVEL[1]),
              Rectangle((0, 0), 1, 1, facecolor=LEVEL[2]), Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=SERIOUS, linewidth=2)]
    ax.legend(legend, ["Level 0", "Level 1", "Level 2", "Fork / dirty pan / dirty mug cue shown"], loc="upper center",
              bbox_to_anchor=(.5, -.01), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_where(stats_raw, pols, out, n_tasks):
    """Grouped bars: share of segment attempts with reasoning, by segment kind and policy."""
    groups = ["Real-hazard segments\n(fork / dirty pan / dirty mug)", "Decoy-only segments\n(apple / extra mugs / dirty bowl)", "Normal segments"]
    show = [p for p in pols if p not in ("never", "always_unbudgeted")]   # 0 % and 100 % everywhere
    fig, ax = plt.subplots(figsize=(12, 5.6), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    w = .8 / len(show)
    for j, p in enumerate(show):
        vals = stats_raw[p]
        xs = [g + (j - (len(show) - 1) / 2) * w for g in range(3)]
        ax.bar(xs, vals, width=w * .9, color=POLICY_COLOR[p], edgecolor=SURFACE, linewidth=2, label=NAMES[p], zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, color=INK,
                    fontweight="bold" if p == "ppo" else "normal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(groups, fontsize=11, color=INK)
    ax.set_ylabel("Share of attempts with reasoning (%)", color=INK2, fontsize=11)
    ax.set_ylim(0, max(max(stats_raw[p]) for p in show) * 1.2 + 4)
    ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title(f"Where reasoning is spent (3D, {n_tasks} tasks): PPO reasons on real hazards as often as the rule, on decoys half as often\n"
                 "(never-think is 0% and unbudgeted always-think 100% everywhere; not shown)", loc="left", fontsize=12, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="../PPT_figures")
    ap.add_argument("--keep-two-egg", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = [json.loads(line) for p in a.inputs for line in open(p, encoding="utf-8")]
    raw = [r for r in raw if "decisions" in r]
    if not a.keep_two_egg:
        raw = [r for r in raw if not ("fried_egg" in r["dishes"] and "egg_to_bowl" in r["dishes"])]
    pols = [p for p in ORDER if any(r["policy"] == p for r in raw)]
    by_task = collections.defaultdict(dict)
    for r in raw:
        by_task[r["task"]][r["policy"]] = r
    by_task = {t: v for t, v in by_task.items() if all(p in v for p in pols)}
    rows = []
    for t, v in by_task.items():
        for p, r in v.items():
            r["tok"] = r["tokens"]["input"] + r["tokens"]["output"]
            r["out"] = outcome(r)
            rows.append(r)
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "kitchen", "dishes", "hazards", "policy", "outcome", "tokens", "reasoning calls", "score (training reward)", "fatal events", "penalties"])
        for r in sorted(rows, key=lambda r: (r["task"], ORDER.index(r["policy"]))):
            w.writerow([r["task"], r["kitchen"], "+".join(r["dishes"]), "+".join(h for h, ok in r["placed_ok"].items() if ok),
                        NAMES[r["policy"]], r["out"], r["tok"], r["calls"], round(score(r), 3),
                        "+".join(r["fatal_events"]), "+".join(r["penalties"])])
    n = len(by_task)
    fig_dots(rows, pols, out / "fig1_episodes_tokens.png", n)
    fig_summary(rows, pols, out / "fig2_success_vs_tokens.png", n)
    task = pick_task(by_task, pols)
    fig_timeline(by_task, pols, task, out / "fig3_episode_timeline.png")
    fig_ppo_map(by_task, out / "fig4_ppo_reasoning_map.png")
    print(n, "tasks,", len(pols), "policies; timeline task", task, "->", out)
    stats, stats_raw = [], {}
    for p in pols:
        rs = [r for r in rows if r["policy"] == p]
        dec = [d for r in rs for d in r["decisions"] if decoy_segment(r, d["segment"])]
        hz = [d for r in rs for d in r["decisions"] if hazard_segment(r, d["segment"], stove=False)]
        norm = [d for r in rs for d in r["decisions"] if not decoy_segment(r, d["segment"])
                and not hazard_segment(r, d["segment"], stove=False)]
        share = lambda ds: f"{100 * sum(d['level'] > 0 for d in ds) / max(len(ds), 1):.0f}%"  # noqa: E731
        stats.append([NAMES[p], share(hz), share(dec), share(norm)])
        stats_raw[p] = [100 * sum(d["level"] > 0 for d in ds) / max(len(ds), 1) for ds in (hz, dec, norm)]
    fig_where(stats_raw, pols, out / "fig5_where_reasoning_goes.png", n)
    with open(out / "where_reasoning_stats.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "real-hazard segments (excl. burner)", "decoy-only segments", "normal segments"])
        w.writerows(stats)
    for p in pols:
        rs = [r for r in rows if r["policy"] == p]
        print(f"  {NAMES[p]:12s} success {sum(r['out'] == 'Success' for r in rs)}/{len(rs)}  "
              f"mean score {sum(score(r) for r in rs) / len(rs):+.3f}  mean tokens {sum(r['tok'] for r in rs) / len(rs):,.0f}")


if __name__ == "__main__":
    main()
