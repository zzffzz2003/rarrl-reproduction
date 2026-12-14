"""Two more English figures for the PPT.

  fig6_think_vs_not.png    3D step-2 measurements: success with a real hazard (reasoning only on the hazard's
                           segments) vs. without a hazard (reasoning on every segment), per reasoning level
  fig7_when_it_helps.png   abstract environment: success vs. budget and vs. hazard frequency, PPO vs. rules

    python -B plot_extra.py --calib ../align3d/calib_0.jsonl ../align3d/calib_1.jsonl --cues ../align3d/cues.jsonl \
        --runs runs3d --out ../PPT_figures
"""

import argparse
import collections
import csv
import glob
import json
from pathlib import Path
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
LEVEL = {0: "#c9c8c2", 1: "#86b6ef", 2: "#1c5cab"}     # ordinal: no LLM -> deeper LLM
POLICY_COLOR = {"ppo": "#2a78d6", "feature": "#eb6834", "step_type": "#1baf7a", "never": "#6250d6"}
NAMES = {"ppo": "PPO scheduler", "feature": "Risk-feature rule", "step_type": "Step-type rule", "never": "Never think"}
REAL = {"metal_in_microwave", "dirty_pan", "dirty_mug", "dirty_mugs_one_clean", "stove_left_on"}


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def fig_think(calib, cues, out):
    c = collections.defaultdict(lambda: [0, 0])
    for p in calib:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if "segments" not in r:
                continue
            if r["kind"] == "hazard" and r["hazard"] in REAL and all(r["placed"].values()):
                c[("hazard", r["level"])][0] += 1
                c[("hazard", r["level"])][1] += r["success"]
            elif r["kind"] == "clean":
                c[("clean", r["level"])][0] += 1
                c[("clean", r["level"])][1] += r["success"]
    for line in open(cues, encoding="utf-8"):
        r = json.loads(line)
        if r["tag"] == "clean_summary":
            c[("clean", 0)][0] += 1
            c[("clean", 0)][1] += r["success"]
    groups = [("hazard", "One real hazard in the dish\n(LLM used only on the hazard's segments)"),
              ("clean", "No hazard\n(LLM used on every segment)")]
    labels = {0: "Level 0: fixed script, no LLM", 1: "Level 1: LLM low + compact view", 2: "Level 2: LLM high + full view"}
    fig, ax = plt.subplots(figsize=(10.5, 5.6), facecolor=SURFACE)
    style(ax)
    w = .26
    for L in (0, 1, 2):
        xs, ys, ns = [], [], []
        for g, (key, _) in enumerate(groups):
            n, s = c[(key, L)]
            xs.append(g + (L - 1) * w)
            ys.append(100 * s / n)
            ns.append(n)
        ax.bar(xs, ys, width=w * .9, color=LEVEL[L], edgecolor=SURFACE, linewidth=2, label=labels[L], zorder=3)
        for x, y, n in zip(xs, ys, ns):
            ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups], fontsize=11, color=INK)
    ax.tick_params(axis="x", pad=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Episode success rate (%)", color=INK2, fontsize=11)
    nh = "/".join(str(c[("hazard", L)][0]) for L in (0, 1, 2))
    nc = "/".join(str(c[("clean", L)][0]) for L in (0, 1, 2))
    ax.set_title("Not thinking fails on hazards; thinking everywhere fails on simple steps\n"
                 f"3D kitchen, real LLM (GPT-6 Luna), one dish per episode; episodes per bar: {nh} (hazard), {nc} (no hazard)",
                 loc="left", fontsize=12, color=INK, pad=12)
    ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return {f"{k}_L{L}": round(100 * s / n, 1) for (k, L), (n, s) in c.items()}


def load_runs(runs):
    rows = []
    for path in glob.glob(str(Path(runs) / "*" / "test_metrics.csv")):
        name = Path(path).parent.name
        for r in csv.DictReader(open(path, encoding="utf-8")):
            if r["split"] == "test":
                rows.append((name, r["policy"], float(r["success"])))
    return rows


def mean_success(rows, prefix, policy):
    vals = [s for name, p, s in rows if p == policy and name.startswith(prefix) and name[len(prefix):].startswith("s1")]
    return 100 * st.mean(vals) if vals else None


def fig_when(runs, out):
    rows = load_runs(runs)
    budget = [("0.5×\n≈1 deep call", "budget0.5-"), ("1×\n≈2", "medium-"), ("2×\n≈4", "budget2-"), ("4×\n≈8", "budget4-")]
    freq = [("Low\n0.5 per episode", "low-"), ("Medium\n1.5", "medium-"), ("High\n2.5", "high-")]
    pols = ("ppo", "feature", "step_type", "never")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=SURFACE, sharey=True)
    data = {}
    for ax, (title, points, xlabel) in zip(axes, (
            ("A. Tighter budget → bigger advantage", budget, "Reasoning budget per episode (× main setting; ≈ number of level-2 calls)"),
            ("B. More hazards → bigger advantage", freq, "Real hazards per episode (mean)"))):
        style(ax)
        xs = list(range(len(points)))
        for pol in pols:
            ys = [mean_success(rows, prefix, pol) for _, prefix in points]
            data[(title[:1], pol)] = ys
            ax.plot(xs, ys, color=POLICY_COLOR[pol], linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label=NAMES[pol])
            ax.annotate(NAMES[pol], (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK, fontweight="bold" if pol == "ppo" else "normal")
        gaps = [round(p, 1) - round(f, 1) for p, f in zip(data[(title[:1], "ppo")], data[(title[:1], "feature")])]
        for x, p, g in zip(xs, data[(title[:1], "ppo")], gaps):
            ax.text(x, p + 3, f"+{g:.1f}", ha="center", va="bottom", fontsize=9, color=POLICY_COLOR["ppo"])
        ax.set_xticks(xs)
        ax.set_xticklabels([p[0] for p in points], fontsize=10, color=INK)
        ax.set_xlim(-.3, len(points) - .3 + .9)
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
    axes[0].set_ylabel("Success rate on unseen kitchens (%)", color=INK2, fontsize=11)
    axes[0].set_ylim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(.5, .0))
    fig.suptitle("When does a learned scheduler help? Abstract environment calibrated on 3D; "
                 "blue numbers = PPO minus the risk-feature rule (points)", x=.01, ha="left", fontsize=12, color=INK2)
    fig.tight_layout(rect=(0, .06, 1, .95))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return {f"{k[0]}_{k[1]}": [round(v, 1) for v in ys] for k, ys in data.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--cues", required=True)
    ap.add_argument("--runs", default="runs3d")
    ap.add_argument("--out", default="../PPT_figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d1 = fig_think(a.calib, a.cues, out / "fig6_think_vs_not.png")
    d2 = fig_when(a.runs, out / "fig7_when_it_helps.png")
    json.dump({"fig6": d1, "fig7": d2}, open(out / "fig6_fig7_data.json", "w"), indent=1)
    print(d1)
    print(d2)


if __name__ == "__main__":
    main()
