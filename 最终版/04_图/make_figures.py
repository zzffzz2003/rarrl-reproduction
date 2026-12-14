"""Draw the report figures from ../03_数据总结/tables/all_tables.json (run make_tables.py first).

fig09 (episode timeline) and fig12 (PPO reasoning map) come from
05_程序代码/阶段2_厨房/scheduler2/plot_eval3d.py and are kept as they are.
"""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
T = json.load(open(HERE.parent / "03_数据总结/tables/all_tables.json", encoding="utf-8"))
A3 = HERE.parent / "01_程序运行结果/阶段2_厨房任务/抽象环境_52次训练"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {"ppo": "#2a78d6", "feature": "#eb6834", "step_type": "#1baf7a", "never": "#6250d6"}
LEVEL = {0: "#c9c8c2", 1: "#86b6ef", 2: "#1c5cab"}
NAME = {"never": "Never think", "always": "Always think (budgeted)", "always_unbudgeted": "Always think (no budget)", "heuristic": "Simple heuristic",
        "step_type": "Step-type rule", "feature": "Risk-feature rule", "ppo": "PPO scheduler", "ppo_mean": "PPO scheduler", "dp_informed": "DP, same information", "dp_clairvoyant": "DP, clairvoyant"}
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.edgecolor": "#b9b8b2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.unicode_minus": False, "legend.frameon": False, "legend.fontsize": 8.5})


def ax_style(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def done(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white"); fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight"); plt.close(fig); print(name)


def rows(t, **kw): return [r for r in T[t] if all(r[k] == v for k, v in kw.items())]
def one(t, **kw): return rows(t, **kw)[0]
def ci(s): return [float(x) for x in s.strip("[]").split(",")]
def bars(ax, x, v, w, color, label=None, fmt="{:.0f}", bold=False, dy=1.2):
    ax.bar(x, v, w, color=color, label=label, edgecolor="white", lw=1)
    for a, b in zip(x, v): ax.text(a, b + dy, fmt.format(b), ha="center", fontsize=8, color=INK, weight="bold" if bold else "normal")


# 1 architecture
fig, ax = plt.subplots(figsize=(7.2, 3.5)); ax.set_xlim(0, 144); ax.set_ylim(0, 70); ax.axis("off")
def box(x, y, w, h, title, sub, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 4, title, ha="center", va="center", weight="bold", fontsize=8.8, color=INK); ax.text(x + w / 2, y + (h - 6.5) / 2, sub, ha="center", va="center", fontsize=7.3, color=INK2, linespacing=1.35)
def arrow(a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, shrinkA=0, shrinkB=1))
GREY, GE, BLUE = "#f4f3ef", "#b9b8b2", "#e3eefb"
box(1, 37, 36, 31, "Observation", "42 risk features:\nstep type, progress, budget,\ntarget state, ambiguity,\nirreversibility, history", GREY, GE)
box(47, 37, 32, 31, "Scheduler (PPO)", "picks a reasoning level\nfor the next segment;\nunaffordable levels\nare masked", BLUE, C["ppo"])
box(92, 50, 47, 18, "Planner: GPT-6 Luna", "level 1: low effort, compact view\nlevel 2: high effort, full view", BLUE, "#1c5cab")
box(92, 29, 43, 14, "Fixed script", "level 0: no LLM, blind to hazards", GREY, GE)
box(47, 2, 82, 15, "Executor and monitor (AI2-THOR)", "runs the steps literally; grades the segment ok / redo / fatal", GREY, GE)
arrow((37, 52.5), (47, 52.5)); arrow((79, 59), (92, 59)); arrow((79, 42), (92, 37)); arrow((112, 29), (112, 17))
ax.text(85.5, 61, "level 1, 2", ha="center", fontsize=7.3, color=INK2); ax.text(84, 33.5, "level 0", ha="center", fontsize=7.3, color=INK2)
ax.plot((137.5, 137.5), (50, 9.5), color=INK2, lw=1.2); arrow((137.5, 9.5), (129, 9.5))
ax.plot((19, 47), (9.5, 9.5), color=INK2, lw=1.2); arrow((19, 9.5), (19, 37)); ax.text(21, 23, "new scene state,\noutcome, tokens spent", fontsize=7.3, color=INK2, va="center")
done(fig, "fig01_architecture")

# 2 reproduction
paper = {"task_decomposition": (45.2, 72.1, 82.3), "structured_navigation": (52.1, 75.4, 84.6)}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, t, title in zip(axs, paper, ("Task decomposition", "Structured navigation")):
    ours = [one("T01_stage1_main", task=t, policy=p)["success_%"] for p in ("never", "threshold", "ppo")]
    bars(ax, np.arange(3) - .19, paper[t], .36, "#c9c8c2", "Paper (RARRL, Table II)", "{:.1f}"); bars(ax, np.arange(3) + .19, ours, .36, C["ppo"], "Ours", "{:.1f}")
    bars(ax, [3], [one("T03_stage1_budget_shock", task=t, policy="dp_return")["no_shock_%"]], .36, "#8b8a84", "Ours: DP upper bound", "{:.1f}")
    ax.set_xticks(range(4), ("No\nreasoning", "Threshold\nrule", "Learned\nscheduler", "DP\nbound")); ax.set_title(title); ax.set_ylim(0, 100); ax_style(ax)
axs[0].set_ylabel("Success rate (%)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08)); fig.tight_layout(); done(fig, "fig02_stage1_reproduction")

# 3 think vs not
fig, ax = plt.subplots(figsize=(5.2, 2.8)); R = T["T07_think_vs_not"]
for r in R:
    l = r["level"]
    for g, (v, c) in enumerate((("with_real_hazard_%", "ci1"), ("no_hazard_%", "ci2"))):
        x = g + (l - 1) * .26; lo, hi = ci(r[c]); ax.bar(x, r[v], .24, color=LEVEL[l], label=("Level 0: fixed script", "Level 1: LLM, low effort", "Level 2: LLM, high effort")[l] if g == 0 else None)
        ax.errorbar(x, r[v], [[r[v] - lo], [hi - r[v]]], color=INK2, lw=1, capsize=2.5); ax.text(x, hi + 2, f"{r[v]:.0f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks((0, 1), (f"One real hazard (n = {R[0]['n1']} per level)", f"No hazard (n = {R[0]['n2']} / {R[1]['n2']} / {R[2]['n2']})")); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 25)); ax.set_ylabel("Episode success (%)"); ax_style(ax)
fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(.5, -.07)); fig.tight_layout(); done(fig, "fig03_think_vs_not")

# 4 abstract main vs DP
order = ["never", "always", "heuristic", "step_type", "always_unbudgeted", "feature", "ppo_mean", "dp_informed", "dp_clairvoyant"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True, gridspec_kw={"width_ratios": (1.25, 1)}); D = {r["policy"]: r for r in rows("T11_abstract_vs_DP", hazards="medium", split="test")}
for i, p in enumerate(order[::-1]):
    col = C["ppo"] if p == "ppo_mean" else "#8b8a84" if p.startswith("dp") else "#c9c8c2"
    for ax, k, f in ((axs[0], "success_%", "{:.1f}"), (axs[1], "tokens", "{:,.0f}")):
        v = D[p][k]; ax.barh(i, v, .62, color=col); ax.text(v + (1.2 if k != "tokens" else 250), i, f.format(v), va="center", fontsize=8.2, color=INK, weight="bold" if p == "ppo_mean" else "normal")
axs[0].set_yticks(range(len(order)), [NAME[p] for p in order[::-1]]); axs[0].set_xlim(0, 100); axs[1].set_xlim(0, 19500); axs[1].set_xticks((0, 5000, 10000, 15000), ("0", "5,000", "10,000", "15,000"))
axs[0].set_xlabel("Success rate (%)"); axs[1].set_xlabel("LLM tokens per episode"); [ax_style(a, "x") for a in axs]; fig.tight_layout(); done(fig, "fig04_abstract_vs_dp")

# 5 when it helps
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, t, key, lab, title in ((axs[0], "T13_budget_sweep", "budget", "Budget relative to the main setting", "(a) Tighter budget, larger advantage"), (axs[1], "T14_hazard_frequency", "real_hazards", "Mean real hazards per episode", "(b) More hazards, larger advantage")):
    R = T[t]; x = np.arange(len(R))
    for p in ("never", "step_type", "feature", "ppo"):
        y = [r[f"{p}_%"] for r in R]; ax.plot(x, y, color=C[p], lw=2, marker="o", ms=5.5, mec="white", mew=1, label=NAME[p])
        if p == "ppo": ax.fill_between(x, [a - r["ppo_sd"] for a, r in zip(y, R)], [a + r["ppo_sd"] for a, r in zip(y, R)], color=C[p], alpha=.15, lw=0)
    for a, r in zip(x, R): ax.text(a, r["ppo_%"] + 4, f"+{r['ppo_minus_feature_pp']:.1f}", ha="center", fontsize=8.2, color=INK)
    ax.set_xticks(x, [r[key].replace("x", "×") if t[1:3] == "13" else r[key].split()[1] for r in R]); ax.set_xlabel(lab); ax.set_title(title); ax.set_ylim(-3, 100); ax.margins(x=.12); ax_style(ax)
axs[0].set_ylabel("Success rate (%)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, bbox_to_anchor=(.5, -.07)); fig.tight_layout(); done(fig, "fig05_when_it_helps")

# 6 ablation + unseen dishes
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": (1, 1.35)}); R = T["T12_abstract_ablation"]
axs[0].bar(range(4), [r["success_%"] for r in R], .55, color=[C["ppo"], "#86b6ef", "#86b6ef", "#86b6ef"]); axs[0].errorbar(range(4), [r["success_%"] for r in R], [r["sd"] for r in R], fmt="none", ecolor=INK2, lw=1, capsize=2.5)
for i, r in enumerate(R): axs[0].text(i, 62, f"{r['success_%']:.1f}", ha="center", fontsize=8.5, color="white" if i == 0 else INK)
f = one("T14_hazard_frequency", real_hazards="medium 1.5")["feature_%"]; axs[0].axhline(f, color=INK2, lw=1.3, ls=(0, (6, 4))); axs[0].text(3.45, 92, f"dashed: risk-feature rule {f:.1f}", ha="right", fontsize=7.8, color=INK2)
axs[0].set_xticks(range(4), ("Full", "No\nhistory", "No budget\nstate", "No risk\ncues")); axs[0].set_title("(a) What the scheduler observes"); R = T["T15_unseen_dish"]
bars(axs[1], np.arange(5) - .19, [r["feature_%"] for r in R], .36, C["feature"], NAME["feature"]); bars(axs[1], np.arange(5) + .19, [r["ppo_%"] for r in R], .36, C["ppo"], NAME["ppo"], bold=True)
axs[1].set_xticks(range(5), ("Toast", "Fried egg", "Coffee", "Egg to\nbowl", "Heated\npotato")); axs[1].set_title("(b) Dish never seen in training"); axs[1].legend(loc="upper right", ncol=2, bbox_to_anchor=(1.02, 1.0), columnspacing=1)
for a in axs: a.set_ylim(0, 100); ax_style(a)
axs[0].set_ylabel("Success rate (%)"); fig.tight_layout(); done(fig, "fig06_ablation_and_unseen_dish")

# 7 3D outcomes
order = ["never", "heuristic", "always", "step_type", "always_unbudgeted", "feature", "ppo"]; D = {r["policy"]: r for r in T["T17_3D_main_36_tasks"]}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"width_ratios": (1.4, 1)})
for i, p in enumerate(order[::-1]):
    left = 0
    for k, col, lab, tc in (("success", "#2a78d6", "Success", "white"), ("stuck", "#f2b48f", "Stuck", INK), ("fatal_not_stuck", "#b5362f", "Fatal", "white")):
        v = D[p][k]; axs[0].barh(i, v, .62, left=left, color=col, edgecolor="white", lw=1.5, label=lab if i == 0 else None); axs[0].text(left + v / 2, i, v, ha="center", va="center", fontsize=8.2, color=tc); left += v
    v = D[p]["tokens"]; axs[1].barh(i, v, .62, color=C["ppo"] if p == "ppo" else "#c9c8c2"); axs[1].text(v + 250, i, f"{v:,}", va="center", fontsize=8.2, weight="bold" if p == "ppo" else "normal")
axs[0].set_yticks(range(7), [NAME[p] for p in order[::-1]]); axs[0].set_xlabel("Episodes (36 tasks per policy)"); axs[0].set_xlim(0, 36.3); axs[1].set_xlim(0, 20500); axs[1].set_xticks((0, 5000, 10000, 15000), ("0", "5,000", "10,000", "15,000")); axs[1].set_xlabel("LLM tokens per episode")
[ax_style(a, "x") for a in axs]; fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(.45, -.07)); fig.tight_layout(); done(fig, "fig07_3d_outcomes")

# 8 where reasoning goes
fig, ax = plt.subplots(figsize=(5.2, 2.7)); D = {r["policy"]: r for r in T["T18_3D_where_reasoning"]}
for j, p in enumerate(("step_type", "feature", "ppo")): bars(ax, np.arange(3) + (j - 1) * .26, [D[p][k] for k in ("real_%", "decoy_%", "normal_%")], .24, C[p], NAME[p], "{:.1f}", bold=p == "ppo")
ax.set_xticks(range(3), ("Real hazard cue", "Decoy cue only", "No cue")); ax.set_ylim(0, 62); ax.set_ylabel("Segment attempts with\nreasoning (%)"); ax_style(ax); fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(.5, -.07)); fig.tight_layout(); done(fig, "fig08_where_reasoning_goes")

# 10 training curves
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, k, lab, s in ((axs[0], "success", "Validation success (%)", 100), (axs[1], "return", "Validation return", 1)):
    ys = []
    for seed in range(100, 105):
        r = list(csv.DictReader(open(A3 / f"medium-s{seed}/validation_curve.csv", encoding="utf-8"))); x = [float(a["step"]) / 1e6 for a in r]; y = [s * float(a[k]) for a in r]; ys.append(y); ax.plot(x, y, color=C["ppo"], lw=.8, alpha=.35)
    ax.plot(x, np.mean(ys, 0), color=C["ppo"], lw=2); ax.set_xlabel("Training decisions (millions)"); ax.set_ylabel(lab); ax_style(ax)
fig.tight_layout(); done(fig, "fig10_training_curves")

# 11 sim vs 3D
fig, ax = plt.subplots(figsize=(3.7, 3.5)); ax.plot((15, 95), (15, 95), color=INK2, lw=1.2, ls=(0, (6, 4)))
off = {"never": (6, -3), "always": (-24, 8, "center"), "heuristic": (6, -10), "step_type": (7, -3), "always_unbudgeted": (7, -3), "feature": (7, -9), "ppo": (7, -3)}
for p in off:
    r = one("T22_sim_vs_3D", policy=p); ax.scatter(r["sim_%"], r["3D_%"], s=46, color=C["ppo"] if p == "ppo" else "#8b8a84", edgecolor="white", lw=1, zorder=3); o = off[p]; ax.annotate(NAME[p], (r["sim_%"], r["3D_%"]), o[:2], textcoords="offset points", fontsize=7.8, ha=o[2] if len(o) > 2 else "left", color=INK)
ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.set_ylim(15, 95); ax.set_xlabel("Predicted by the abstract simulator (%)"); ax.set_ylabel("Measured in 3D (%)"); ax.text(17, 89, f"Pearson r = {T['T22_sim_vs_3D'][-1]['3D_%']:.2f}", fontsize=8.5); ax_style(ax, "both"); done(fig, "fig11_sim_vs_3d")

# 13 four-stage task from the proposal
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, c, title in zip(axs, ("risk", "cue"), ("(a) Gain follows the failure risk", "(b) Gain follows the cue")):
    R = rows("T00_stage0_four_stage", condition=c)
    for k, col, lab in (("risk_threshold_gap_pp", "#eda100", "Threshold on risk"), ("gain_threshold_gap_pp", C["feature"], "Threshold on immediate gain"), ("q_gap_pp", C["step_type"], "Tabular Q-learning"), ("ppo_gap_pp", C["ppo"], "PPO")):
        ax.plot(range(5), [r[k] for r in R], color=col, lw=2, marker="o", ms=5.5, mec="white", mew=1, label=lab)
    ax.set_title(title); ax.set_xlabel("Initial reasoning calls"); ax.set_xticks(range(5)); ax.set_ylim(-.05, 1.8); ax_style(ax)
axs[0].set_ylabel("Gap to the exact optimum\n(percentage points)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, bbox_to_anchor=(.5, -.08)); fig.tight_layout(); done(fig, "fig13_four_stage_gap")
