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


# ---------- calibration ----------
cal = [r for r in jl(*sorted((RAW / "3D实测").glob("calib_*.jsonl"))) if "segments" in r]
cues = jl(RAW / "3D实测/cues.jsonl")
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
save("T01_calibration_hazard_x_level", rows)
rows = []
for l in (0, 1, 2):
    v = [r["success"] for (h, k), rs in d.items() if h in REAL and k == l for r in rs]; m, lo, hi = boot(v)
    w = [r["success"] for r in (cs if l == 0 else d[("no_hazard", l)])]; m2, lo2, hi2 = boot(w)
    rows.append({"level": l, "with_real_hazard_%": pct(m), "n1": len(v), "ci1": f"[{pct(lo)}, {pct(hi)}]", "no_hazard_%": pct(m2), "n2": len(w), "ci2": f"[{pct(lo2)}, {pct(hi2)}]"})
save("T02_think_vs_not", rows)
calls = defaultdict(list)
for r in cal:
    for s in r["segments"]:
        if s["level"] and s["tokens_in"]: calls[s["level"]].append((s["tokens_in"] + s["tokens_out"], s["seconds"], s["tokens_reasoning"]))
save("T03_cost_per_call", [{"level": l, "calls": len(v), "tokens_mean": round(np.mean([x[0] for x in v])), "reasoning_tokens_mean": round(np.mean([x[2] for x in v])), "seconds_mean": round(np.mean([x[1] for x in v]), 2)} for l, v in sorted(calls.items())])

# ---------- abstract ----------
A3 = RES / "抽象环境_52次训练"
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
save("T04_abstract_main", rows)
Z = zipfile.ZipFile(RAW / "抽象环境_每回合记录/medium.zip")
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
save("T05_abstract_medium_paired", rows)
rows = []
for lv in ("medium", "low"):
    j = json.load(open(RES / f"抽象环境_对比/compare_{lv}/summary.json", encoding="utf-8"))
    for sp, v in j.items():
        for p, r in v.items():
            if isinstance(r, dict) and "success" in r:
                rows.append({"hazards": lv, "split": sp, "policy": p, "success_%": pct(r["success"]), "calls": round(r["think_steps"], 2), "calls_on_normal": round(r["clean_calls"], 2), "tokens": round(100 * r["reasoning_units"]), "episodes": r["episodes"]})
save("T06_abstract_vs_DP", rows)
rows = [{"ppo_sees": n, **line(agg(p)["ppo"], "ppo")} for n, p in (("full (42)", "medium"), ("no history", "abl-no_history"), ("no budget", "abl-no_budget"), ("step type only", "abl-type_only"))]
save("T07_abstract_ablation", rows)
def sweep(items, key):
    out = []
    for n, p in items:
        a = agg(p); f = lambda q: pct(np.mean([float(r["success"]) for r in a[q]]))
        out.append({key: n, "never_%": f("never"), "step_type_%": f("step_type"), "feature_%": f("feature"), "ppo_%": f("ppo"), "ppo_sd": pct(sd([float(r["success"]) for r in a["ppo"]])),
                    "ppo_minus_feature_pp": round(100 * (np.mean([float(r["success"]) for r in a["ppo"]]) - np.mean([float(r["success"]) for r in a["feature"]])), 1), "seeds": len(a["ppo"])})
    return out
save("T08_budget_sweep", sweep((("0.5x", "budget0.5"), ("1x", "medium"), ("2x", "budget2"), ("4x", "budget4")), "budget"))
save("T09_hazard_frequency", sweep((("low 0.5", "low"), ("medium 1.5", "medium"), ("high 2.5", "high")), "real_hazards"))
save("T10_unseen_dish", sweep([(x, f"holdout-{x}") for x in ("toast", "fried_egg", "coffee", "egg_to_bowl", "heat_potato")], "held_out_dish"))
rows = []
for a_, b_, f in (("medium", "low", "robust_medium_on_low"), ("low", "medium", "robust_low_on_medium")):
    v = json.load(open(RES / f"抽象环境_对比/{f}/summary.json", encoding="utf-8"))["test"]
    rows.append({"train": a_, "test": b_, **{p: pct(v[p]["success"]) for p in v if isinstance(v[p], dict) and "success" in v[p]}})
save("T11_cross_frequency", rows)

# ---------- 3D evaluation ----------
E = RAW / "3D评估"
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
w = table3d(t36, "T12_3D_main_36_tasks"); save("T13_3D_where_reasoning", w)
table3d(ev, "T14_3D_all_60_tasks"); table3d(new, "T15_3D_new_dishes")
rows = []
for p in POL:
    c = Counter(e for r in t36 if r["policy"] == p for e in r["fatal_events"]); s = Counter(r["decisions"][-1]["segment"] for r in t36 if r["policy"] == p and r["stuck"] and not r["success"])
    rows.append({"policy": p, "fatal_events": "; ".join(f"{k} {v}" for k, v in c.most_common()), "stuck_at": "; ".join(f"{k} {v}" for k, v in s.most_common())})
save("T16_3D_failure_causes", rows)
j = json.load(open(RES / "3D评估/仿真与3D差距.json", encoding="utf-8"))
k36 = next(k for k in j if "36" in k); v = j[k36]
save("T17_sim_vs_3D", [{"policy": p, "3D_%": pct(v[p]["real"]), "sim_%": pct(v[p]["pred"]), "3D_tokens": round(v[p]["real_tok"]), "sim_tokens": round(v[p]["pred_tok"])} for p in POL] +
     [{"policy": "Pearson r", "3D_%": round(float(np.corrcoef([v[p]["real"] for p in POL], [v[p]["pred"] for p in POL])[0, 1]), 3)}])
e = json.load(open(E / "episode_time.json", encoding="utf-8"))["by_policy"]
save("T18_episode_time", [{"policy": p, "seconds": round(e[p]["wall"], 1), "median": e[p]["med"], "LLM_seconds_est": round(e[p]["luna"], 1), "seconds_per_success": round(e[p]["per_succ"], 1)} for p in POL if p in e])

json.dump(ALL, open(OUT / "all_tables.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
