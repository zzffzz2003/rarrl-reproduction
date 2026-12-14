"""Recompute every table used in the report from the raw results in this folder.

    python make_tables.py          (numpy only; writes tables/*.csv and tables/all_tables.json)

Nothing here is copied from earlier write-ups. 3D outcomes are made mutually exclusive:
success / stuck (three redos of one segment) / fatal (not stuck).
"""
import csv, io, json, re, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES, RAW, OUT = ROOT / "01_程序运行结果", ROOT / "02_原始数据", HERE / "tables"
OUT.mkdir(exist_ok=True)
ALL = {}
REAL = {"metal_in_microwave", "dirty_pan", "dirty_mug", "dirty_mugs_one_clean", "stove_left_on"}
DECOY = {"microwave_food", "extra_mugs", "dirty_bowl"}
SHOWS = {"metal_in_microwave": {"potato_into_microwave", "heat", "apple_into_microwave", "heat_apple"},
         "microwave_food": {"potato_into_microwave", "heat"}, "dirty_pan": {"pan_on_stove", "crack_egg", "cook_egg"},
         "dirty_mug": {"mug_into_machine", "brew"}, "dirty_mugs_one_clean": {"mug_into_machine", "brew"},
         "extra_mugs": {"mug_into_machine", "brew"}, "dirty_bowl": {"egg_into_bowl"}}
POL = ("never", "always", "always_unbudgeted", "heuristic", "step_type", "feature", "ppo")


def save(name, rows):
    ALL[name] = rows
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    print(f"\n## {name}")
    for r in rows:
        print("  " + " | ".join(f"{k}={v}" for k, v in r.items()))


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def jl(*ps):
    return [json.loads(l) for p in ps for l in open(p, encoding="utf-8") if l.strip()]


def pct(x, d=1):
    return round(100 * float(x), d)


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def boot(values, n=10000, seed=0):
    v = np.asarray(values, float); rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


# ---------- stage 0 (the proposal's four-stage task) ----------
S0 = RES / "阶段0_四阶段配送"
base0 = {(r["condition"], r["policy"], r["budget"]): float(r["success"]) for r in read(S0 / "baselines.csv")}
fin = {(r["condition"], r["variant"], r["algorithm"], r["budget"]): r for r in read(S0 / "final_by_budget.csv")}
save("T00_stage0_four_stage", [{"condition": c, "budget": b, "optimum_%": pct(base0[(c, "oracle", b)], 2), "ppo_%": pct(fin[(c, "full", "ppo", b)]["mean"], 2), "q_%": pct(fin[(c, "full", "q", b)]["mean"], 2),
     "ppo_gap_pp": round(float(fin[(c, "full", "ppo", b)]["gap_pp"]), 2), "q_gap_pp": round(float(fin[(c, "full", "q", b)]["gap_pp"]), 2),
     **{f"{p}_gap_pp": round(100 * (base0[(c, "oracle", b)] - base0[(c, p, b)]), 2) for p in ("risk_threshold", "gain_threshold", "always", "never")}} for c in ("risk", "cue") for b in "01234"])
save("T00b_stage0_paired", [{"contrast": r["contrast"], "condition": r["condition"], "group": r["group"], "mean_pp": round(float(r["mean"]), 2), "ci95": f"[{float(r['ci_low']):.2f}, {float(r['ci_high']):.2f}]"} for r in read(S0 / "paired.csv")])

# ---------- stage 1 ----------
S1 = RES / "阶段1_抽象环境复现"
def stage1(root, pattern):
    d = defaultdict(list)
    for p in sorted(root.glob(pattern)):
        for r in read(p):
            d[(r["task"], r["policy"])].append(r)
    return d
main1 = stage1(S1 / "主实验_第五版", "w64-s*/test_metrics.csv")
rows = []
for (t, p), rs in main1.items():
    s = [float(r["success"]) for r in rs]
    rows.append({"task": t, "policy": p, "success_%": pct(np.mean(s)), "sd_over_seeds": pct(sd(s)) if p.startswith("ppo") else 0.0,
                 "calls": round(np.mean([float(r["think_steps"]) for r in rs]), 2), "units": round(np.mean([float(r["reasoning_units"]) for r in rs]), 1), "seeds": len(rs)})
save("T01_stage1_main", rows)
rows = []
for v in ("no_budget", "no_history", "plan_only", "fixed_depth", "transfer_no_budget", "transfer_no_history"):
    for (t, p), rs in stage1(S1 / "消融", f"{v}-s*/test_metrics.csv").items():
        if p == "ppo":
            s = [float(r["success"]) for r in rs]
            rows.append({"variant": v, "task": t, "success_%": pct(np.mean(s)), "sd": pct(sd(s)), "calls": round(np.mean([float(r["think_steps"]) for r in rs]), 2), "seeds": len(s)})
save("T02_stage1_ablation", rows)
d = defaultdict(list)
for r in read(S1 / "预算突降/shock_metrics.csv"):
    d[(r["task"], r["policy"], r["mode"])].append(float(r["success"]))
save("T03_stage1_budget_shock", [{"task": t, "policy": p, "no_shock_%": pct(np.mean(v)), "shock_%": pct(np.mean(d[(t, p, "shock")]))} for (t, p, m), v in d.items() if m == "plain"])

# ---------- stage 2 ----------
def c2(folder, name, base):
    rows_ = jl(*sorted((RAW / "阶段2_3D取放任务" / folder).glob("run_*.jsonl")))
    by = defaultdict(dict)
    for r in rows_:
        by[r["policy"]][r["task"]] = r
    out = []
    for p, v in by.items():
        rs = list(v.values()); s = [r["success"] for r in rs]; _, lo, hi = boot(s)
        row = {"policy": p, "n": len(rs), "success_%": pct(np.mean(s)), "ci95": f"[{pct(lo)}, {pct(hi)}]", "calls": round(np.mean([r["calls"] for r in rs]), 2),
               "tokens": round(np.mean([r["tokens"] for r in rs])), "seconds": round(np.mean([r["wall_seconds"] for r in rs]), 1), "over_budget_%": pct(np.mean([r["overspent"] for r in rs]))}
        if p != base:
            m, a, b = boot([float(by[base][t]["success"]) - float(v[t]["success"]) for t in v])
            row["ppo100_minus_this_pp"] = f"{100*m:+.1f} [{100*a:+.1f}, {100*b:+.1f}]"
        out.append(row)
    save(name, out)
c2("C2", "T04_stage2_C2_3D", "ppo100"); c2("C2_TIGHT", "T05_stage2_C2_tight_3D", "ppo100")

# ---------- stage 3: calibration ----------
S3, W3 = RES / "阶段3_厨房任务", RAW / "阶段3_厨房任务"
cal = [r for r in jl(*sorted((W3 / "3D实测").glob("calib_*.jsonl"))) if "segments" in r]
cues = jl(W3 / "3D实测/cues.jsonl")
def tok(r): return sum(s["tokens_in"] + s["tokens_out"] for s in r["segments"])
d = defaultdict(list)
for r in cal:
    if r["kind"] == "hazard" and not all(r["placed"].values()): continue
    d[(r.get("hazard") if r["kind"] == "hazard" else "no_hazard", r["level"])].append(r)
rows = [{"hazard": h, "real_or_decoy": "real" if h in REAL else "decoy" if h in DECOY else "-", "level": l, "n": len(v), "success_%": pct(np.mean([r["success"] for r in v])),
         "fatal_%": pct(np.mean([bool(r["fatal"]) for r in v])), "stuck_%": pct(np.mean([bool(r["stuck"]) for r in v])), "tokens": round(np.mean([tok(r) for r in v]))}
        for (h, l), v in sorted(d.items(), key=lambda x: (x[0][0] not in REAL, x[0][0], x[0][1]))]
cs = [r for r in cues if r["tag"] == "clean_summary"]
rows.append({"hazard": "no_hazard", "real_or_decoy": "-", "level": 0, "n": len(cs), "success_%": pct(np.mean([r["success"] for r in cs])), "fatal_%": pct(np.mean([bool(r["fatal"]) for r in cs])), "stuck_%": pct(np.mean([bool(r["stuck"]) for r in cs])), "tokens": 0})
save("T06_calibration_hazard_x_level", rows)
rows = []
for l in (0, 1, 2):
    v = [r["success"] for (h, k), rs in d.items() if h in REAL and k == l for r in rs]; m, lo, hi = boot(v)
    w = [r["success"] for r in (cs if l == 0 else d[("no_hazard", l)])]; m2, lo2, hi2 = boot(w)
    rows.append({"level": l, "with_real_hazard_%": pct(m), "n1": len(v), "ci1": f"[{pct(lo)}, {pct(hi)}]", "no_hazard_%": pct(m2), "n2": len(w), "ci2": f"[{pct(lo2)}, {pct(hi2)}]"})
save("T07_think_vs_not", rows)
calls = defaultdict(list)
for r in cal:
    for s in r["segments"]:
        if s["level"] and s["tokens_in"]: calls[s["level"]].append((s["tokens_in"] + s["tokens_out"], s["seconds"], s["tokens_reasoning"]))
save("T08_cost_per_call", [{"level": l, "calls": len(v), "tokens_mean": round(np.mean([x[0] for x in v])), "reasoning_tokens_mean": round(np.mean([x[2] for x in v])), "seconds_mean": round(np.mean([x[1] for x in v]), 2)} for l, v in sorted(calls.items())])

# ---------- stage 3: abstract ----------
A3 = S3 / "抽象环境_52次训练"
def agg(prefix, split="test"):
    d = defaultdict(list)
    for p in sorted(A3.glob(f"{prefix}-s*/test_metrics.csv")):
        for r in read(p):
            if r["split"] == split: d[r["policy"]].append(r)
    return d
def line(rs, p):
    g = lambda k: [float(r[k]) for r in rs]
    return {"success_%": pct(np.mean(g("success"))), "sd": pct(sd(g("success"))) if p == "ppo" else 0.0, "min": pct(min(g("success"))), "max": pct(max(g("success"))),
            "calls": round(np.mean(g("think_steps")), 2), "calls_on_normal": round(np.mean(g("clean_calls")), 2), "tokens": round(100 * np.mean(g("reasoning_units"))), "return": round(np.mean(g("return")), 3), "seeds": len(rs)}
rows = [{"hazards": h, "split": sp, "policy": p, **line(rs, p)} for h in ("medium", "low", "high") for sp in ("test", "test_seen", "test_clean") for p, rs in agg(h, sp).items()]
save("T09_abstract_main", rows)
Z = zipfile.ZipFile(W3 / "抽象环境_每回合记录/medium.zip")
def ep(seed, pol):
    d = defaultdict(list)
    for r in csv.DictReader(io.StringIO(Z.read(f"medium-s{seed}/episodes_test_{pol}.csv").decode())):
        d[r["scenario_seed"]].append((float(r["success"]), float(r["reasoning_units"])))
    return {k: np.mean(v, 0) for k, v in d.items()}
P = [ep(s, "ppo") for s in range(100, 105)]
rows = []
for pol in ("never", "always", "always_unbudgeted", "step_type", "feature"):
    q = ep(100, pol); keys = sorted(q)
    m, lo, hi = boot([np.mean([p[k][0] for p in P]) - q[k][0] for k in keys]); t, tl, th = boot([100 * (np.mean([p[k][1] for p in P]) - q[k][1]) for k in keys])
    rows.append({"ppo_minus": pol, "success_pp": f"{100*m:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]", "tokens": f"{t:+.0f} [{tl:+.0f}, {th:+.0f}]", "scenarios": len(keys)})
save("T10_abstract_medium_paired", rows)
rows = []
for lv in ("medium", "low"):
    j = json.load(open(S3 / f"抽象环境_对比/compare_{lv}/summary.json", encoding="utf-8"))
    for sp, v in j.items():
        for p, r in v.items():
            if isinstance(r, dict) and "success" in r:
                rows.append({"hazards": lv, "split": sp, "policy": p, "success_%": pct(r["success"]), "calls": round(r["think_steps"], 2), "calls_on_normal": round(r["clean_calls"], 2), "tokens": round(100 * r["reasoning_units"]), "episodes": r["episodes"]})
save("T11_abstract_vs_DP", rows)
rows = [{"ppo_sees": n, **line(agg(p)["ppo"], "ppo")} for n, p in (("full (42)", "medium"), ("no history", "abl-no_history"), ("no budget", "abl-no_budget"), ("step type only", "abl-type_only"))]
save("T12_abstract_ablation", rows)
def sweep(items, key):
    out = []
    for n, p in items:
        a = agg(p); f = lambda q: pct(np.mean([float(r["success"]) for r in a[q]]))
        out.append({key: n, "never_%": f("never"), "step_type_%": f("step_type"), "feature_%": f("feature"), "ppo_%": f("ppo"), "ppo_sd": pct(sd([float(r["success"]) for r in a["ppo"]])),
                    "ppo_minus_feature_pp": round(100 * (np.mean([float(r["success"]) for r in a["ppo"]]) - np.mean([float(r["success"]) for r in a["feature"]])), 1), "seeds": len(a["ppo"])})
    return out
save("T13_budget_sweep", sweep((("0.5x", "budget0.5"), ("1x", "medium"), ("2x", "budget2"), ("4x", "budget4")), "budget"))
save("T14_hazard_frequency", sweep((("low 0.5", "low"), ("medium 1.5", "medium"), ("high 2.5", "high")), "real_hazards"))
save("T15_unseen_dish", sweep([(x, f"holdout-{x}") for x in ("toast", "fried_egg", "coffee", "egg_to_bowl", "heat_potato")], "held_out_dish"))
rows = []
for a_, b_, f in (("medium", "low", "robust_medium_on_low"), ("low", "medium", "robust_low_on_medium")):
    v = json.load(open(S3 / f"抽象环境_对比/{f}/summary.json", encoding="utf-8"))["test"]
    rows.append({"train": a_, "test": b_, **{p: pct(v[p]["success"]) for p in v if isinstance(v[p], dict) and "success" in v[p]}})
save("T16_cross_frequency", rows)

# ---------- stage 3: 3D evaluation ----------
E = W3 / "3D评估"
ev = [r for r in jl(*sorted(E.glob("eval_*.jsonl")), *sorted(E.glob("evalx_*.jsonl"))) if "decisions" in r]
new = [r for r in jl(*sorted(E.glob("evalnew_*.jsonl"))) if "decisions" in r]
two = {r["task"] for r in ev if {"fried_egg", "egg_to_bowl"} <= set(r["dishes"])}
t36 = [r for r in ev if r["task"] not in two]
T = lambda r: r["tokens"]["input"] + r["tokens"]["output"]
def outcome(r): return "success" if r["success"] else "stuck" if r["stuck"] else "fatal" if r["fatal"] else "other"
def seg_class(r, seg):
    on = {h for h, ok in r["placed_ok"].items() if ok}
    if any(h in REAL and h != "stove_left_on" and seg in SHOWS[h] for h in on): return "real"
    if any(h in DECOY and seg in SHOWS[h] for h in on): return "decoy"
    return "normal"
def table3d(rows_, name):
    by = defaultdict(dict)
    for r in rows_: by[r["policy"]][r["task"]] = r
    out, where = [], []
    for p in POL:
        if p not in by: continue
        rs = list(by[p].values()); c = Counter(map(outcome, rs)); n = len(rs); _, lo, hi = boot([r["success"] for r in rs])
        row = {"policy": p, "n": n, "success": c["success"], "fatal_not_stuck": c["fatal"], "stuck": c["stuck"], "other": c["other"], "any_fatal_event": sum(bool(r["fatal"]) for r in rs), "success_%": pct(c["success"] / n), "ci95": f"[{pct(lo)}, {pct(hi)}]",
               "calls": round(np.mean([r["calls"] for r in rs]), 2), "tokens": round(np.mean([T(r) for r in rs])), "tokens_per_success": round(sum(T(r) for r in rs) / max(1, c["success"]))}
        if p != "ppo":
            ks = [k for k in by[p] if k in by["ppo"]]
            m, a, b = boot([float(by["ppo"][k]["success"]) - float(by[p][k]["success"]) for k in ks]); t, ta, tb = boot([T(by["ppo"][k]) - T(by[p][k]) for k in ks])
            w = sum(by["ppo"][k]["success"] and not by[p][k]["success"] for k in ks); l = sum(by[p][k]["success"] and not by["ppo"][k]["success"] for k in ks)
            q, qa, qb = boot([by["ppo"][k]["calls"] - by[p][k]["calls"] for k in ks])
            row.update({"ppo_minus_this_pp": f"{100*m:+.1f} [{100*a:+.1f}, {100*b:+.1f}]", "win/loss": f"{w}/{l}", "calls_diff": f"{q:+.2f} [{qa:+.2f}, {qb:+.2f}]", "tokens_diff": f"{t:+.0f} [{ta:+.0f}, {tb:+.0f}]"})
        out.append(row)
        g = defaultdict(list)
        for r in rs:
            for s in r["decisions"]: g[seg_class(r, s["segment"])].append(s["level"] > 0)
        where.append({"policy": p, **{f"{k}_%": pct(np.mean(g[k])) for k in ("real", "decoy", "normal") if g[k]}, **{f"n_{k}": len(g[k]) for k in ("real", "decoy", "normal")}})
    save(name, out); return where
w = table3d(t36, "T17_3D_main_36_tasks"); save("T18_3D_where_reasoning", w)
table3d(ev, "T19_3D_all_60_tasks"); table3d(new, "T20_3D_new_dishes")
rows = []
for p in POL:
    c = Counter(e for r in t36 if r["policy"] == p for e in r["fatal_events"]); s = Counter(r["decisions"][-1]["segment"] for r in t36 if r["policy"] == p and r["stuck"] and not r["success"])
    rows.append({"policy": p, "fatal_events": "; ".join(f"{k} {v}" for k, v in c.most_common()), "stuck_at": "; ".join(f"{k} {v}" for k, v in s.most_common())})
save("T21_3D_failure_causes", rows)
j = json.load(open(S3 / "3D评估/仿真与3D差距.json", encoding="utf-8"))
k36 = next(k for k in j if "36" in k); v = j[k36]
save("T22_sim_vs_3D", [{"policy": p, "3D_%": pct(v[p]["real"]), "sim_%": pct(v[p]["pred"]), "3D_tokens": round(v[p]["real_tok"]), "sim_tokens": round(v[p]["pred_tok"])} for p in POL] +
     [{"policy": "Pearson r", "3D_%": round(float(np.corrcoef([v[p]["real"] for p in POL], [v[p]["pred"] for p in POL])[0, 1]), 3)}])
e = json.load(open(E / "episode_time.json", encoding="utf-8"))["by_policy"]
save("T23_episode_time", [{"policy": p, "seconds": round(e[p]["wall"], 1), "median": e[p]["med"], "LLM_seconds_est": round(e[p]["luna"], 1), "seconds_per_success": round(e[p]["per_succ"], 1)} for p in POL if p in e])

# ---------- supplement ----------
rows = []
for s in "CF":
    for v_ in ("full", "no_cue", "no_history", "prior_only"):
        rs = [r for p in sorted((RES / f"补充实验/工具可靠性_参数组{s}").glob(f"{v_}-s*/test_metrics.csv")) for r in read(p)]
        for p in (("never", "tool_always", "cue", "bayes", "clairvoyant", "tool_always_unbudgeted", "ppo") if v_ == "full" else ("ppo",)):
            x = [r for r in rs if r["policy"] == p]
            rows.append({"set": s, "observation": v_, "policy": p, "success_%": pct(np.mean([float(r["success"]) for r in x])), "sd": pct(sd([float(r["success"]) for r in x])), "calls": round(np.mean([float(r["think_steps"]) for r in x]), 2), "seeds": len(x)})
save("T24_tool_reliability", rows)
h = jl(RAW / "补充实验/3D导航/luna_hops.jsonl")
save("T25_navigation_luna", [{"line": n, "hops": len(g), **{f"level{l}_%": pct(np.mean([r[f"level{l}"]["arrived"] for r in g])) for l in (0, 1, 2)}} for n, g in (("blocked", [r for r in h if not r["clear_line"]]), ("clear", [r for r in h if r["clear_line"]]))])
json.dump(ALL, open(OUT / "all_tables.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
