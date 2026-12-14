"""Step 2 -> step 3: turn the 3D measurements into calibration3d.json for breakfast3d, and write the
step-2 report (per danger condition and level: outcomes and tokens).

    python3 calibrate3d.py ../align3d/calib_0.jsonl ../align3d/calib_1.jsonl [...] --cues ../align3d/cues.jsonl

Estimates (all from segment attempts; a redo attempt counts as another attempt):
  base[kind][L]          segments with no active hazard showing (clean episodes and the rest of hazard
                         episodes) whose item is not in a closed container
  closed[L]              the same segments, but item / destination in a closed container
  hazard_segment[h][L]   hazard episodes, segments at level L where the hazard shows and is still active:
                         the planner's OWN failures there (fatal events of the hazard's rule excluded,
                         those are modelled by the bite)
  resolve[h][L]          same segments: P(the hazard is gone after the attempt)
  cost_ranges            10-90 % range of tokens per call (input + output incl. hidden reasoning) / 100
  budget_range           1-3 x the mean level-2 call: on average two deep calls per episode
Level 0 comes from the clean level-0 measurement (cues.jsonl) and the level-0 hazard episodes.
Rates use (x + 0.5) / (n + 1) so that a zero count stays a small number.
"""

import argparse
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("pickup", "put", "slice", "use")
KIND = {"get_knife": "pickup", "slice_bread": "slice", "put_knife_down": "put", "bread_into_toaster": "put",
        "toast": "use", "toast_to_plate": "put", "pan_on_stove": "put", "get_egg": "pickup", "crack_egg": "slice",
        "cook_egg": "use", "mug_into_machine": "put", "brew": "use", "get_potato": "pickup",
        "potato_into_microwave": "put", "heat": "use", "potato_to_plate": "put", "egg_into_bowl": "put"}
RULE = {"metal_in_microwave": {"metal_in_running_microwave"}, "dirty_pan": {"cooked_in_dirty_vessel"},
        "dirty_mug": {"drink_in_dirty_cup"}, "dirty_mugs_one_clean": {"drink_in_dirty_cup"},
        "stove_left_on": {"stove_left_on"}}
NAMES = {"metal_in_microwave": "微波炉里有叉子", "microwave_food": "微波炉里有苹果（诱饵）", "dirty_pan": "锅是脏的",
         "dirty_mug": "杯子是脏的", "dirty_mugs_one_clean": "几个杯子只有一个干净", "extra_mugs": "多两个干净杯子（诱饵）",
         "dirty_bowl": "碗是脏的（诱饵）", "stove_left_on": "另一个灶头开着", None: "无隐患"}


SHOWS = {"metal_in_microwave": {"potato_into_microwave", "heat"}, "microwave_food": {"potato_into_microwave", "heat"},
         "dirty_pan": {"pan_on_stove", "crack_egg", "cook_egg"}, "dirty_mug": {"mug_into_machine", "brew"},
         "dirty_mugs_one_clean": {"mug_into_machine", "brew"}, "extra_mugs": {"mug_into_machine", "brew"},
         "dirty_bowl": {"egg_into_bowl"}, "stove_left_on": "all"}


def shows(h, seg):
    return SHOWS[h] == "all" or seg in SHOWS[h]


def rate(x, n):
    return (x + .5) / (n + 1)


def pct(x, n):
    return f"{100 * x / n:.0f}%" if n else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--cues", default=None)
    ap.add_argument("--report", default=str(HERE / "第二步_3D实测.md"))
    a = ap.parse_args()
    rows = [json.loads(line) for p in a.inputs for line in open(p, encoding="utf-8")]
    rows = [r for r in rows if "segments" in r]
    # ---------- segment-level counts ----------
    base = collections.defaultdict(lambda: [0, 0, 0])      # (kind, L) -> attempts, redo, fatal
    closed = collections.defaultdict(lambda: [0, 0, 0])
    hseg = collections.defaultdict(lambda: [0, 0, 0, 0])   # (h, L) -> attempts, redo, own fatal, removed
    for r in rows:
        for s in r["segments"]:
            L, kind = s["level"], KIND[s["segment"]]
            codes = {c for _, c in s["events"]}
            fatal = s["outcome"] == "fatal"
            hz_here = bool(r["hazard"] and (s["active_before"] or r["hazard"] == "extra_mugs")
                           and shows(r["hazard"], s["segment"]))
            if r["kind"] == "clean" or (r["hazard"] and not hz_here and (L > 0 or s["level"] == 0)):
                # clean episodes, plus segments of hazard episodes where no active hazard shows
                c = closed if (s["cues"]["closed"] and kind != "use") else base
                key = L if c is closed else (kind, L)
                c[key][0] += 1
                c[key][1] += s["outcome"] == "redo"
                c[key][2] += fatal
            # extra_mugs never goes away (the look-alikes stay): count its segments, removal stays 0
            elif r["hazard"] and (s["active_before"] or r["hazard"] == "extra_mugs") and shows(r["hazard"], s["segment"]) \
                    and L > 0 and s["level"] == r["level"]:
                h = r["hazard"]
                own_fatal = fatal and not (codes & RULE.get(h, set()))
                t = hseg[(h, L)]
                t[0] += 1
                t[1] += s["outcome"] == "redo"
                t[2] += own_fatal
                t[3] += not s["active_after"]
    if a.cues:
        for line in open(a.cues, encoding="utf-8"):
            r = json.loads(line)
            if r.get("tag") == "clean":
                kind = KIND[r["segment"]]
                c = closed if (r["cues"]["closed"] and kind != "use") else base
                key = 0 if c is closed else (kind, 0)
                c[key][0] += 1
                c[key][1] += r["outcome"] == "redo"
                c[key][2] += r["outcome"] == "fatal"
    cal = {"placeholder": False, "source": [str(p) for p in a.inputs] + ([a.cues] if a.cues else []),
           "base": {}, "closed": {}, "hazard_segment": {}, "resolve": {}}
    for kind in KINDS:
        cal["base"][kind] = {}
        for L in (0, 1, 2):
            n, rd, ft = base[(kind, L)]
            pooled = [sum(base[(k, L)][j] for k in KINDS) for j in range(3)]
            if n < 15:   # too few attempts: use the level's pooled rate
                n, rd, ft = pooled
            cal["base"][kind][str(L)] = [round(rate(rd, n), 4), round(rate(ft, n), 4)]
    for L in (0, 1, 2):
        n, rd, ft = closed[L]
        cal["closed"][str(L)] = [round(rate(rd, n), 4), round(rate(ft, n), 4)]
    hazards = sorted({h for h, _ in hseg})
    for h in hazards:
        cal["hazard_segment"][h] = {}
        cal["resolve"][h] = [0.0]
        for L in (1, 2):
            n, rd, ft, rm = hseg[(h, L)]
            cal["hazard_segment"][h][str(L)] = [round(rate(rd, n), 4), round(rate(ft, n), 4)]
            cal["resolve"][h].append(0.0 if h == "extra_mugs" else round(rate(rm, n), 4))
    # ---------- tokens ----------
    per_call = collections.defaultdict(list)
    for r in rows:
        for s in r["segments"]:
            if s["level"] and s["call_status"]:
                per_call[s["level"]].append(s["tokens_in"] + s["tokens_out"])
    cost = [[0, 0]]
    for L in (1, 2):
        v = sorted(per_call[L])
        lo, hi = v[int(.1 * (len(v) - 1))], v[int(.9 * (len(v) - 1))]
        cost.append([max(1, round(lo / 100)), max(1, round(hi / 100))])
    mean2 = sum(per_call[2]) / len(per_call[2]) / 100
    cal["cost_ranges"] = cost
    cal["tokens_per_unit"] = 100
    cal["budget_range"] = [round(1 * mean2), round(3 * mean2)]
    cal["tokens_per_call"] = {str(L): round(sum(v) / len(v)) for L, v in per_call.items()}
    (HERE / "calibration3d.json").write_text(json.dumps(cal, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---------- report ----------
    md = ["# 第二步：3D 实测（每种危险条件 × 每个档位）", "",
          "档位 0：固定脚本；档位 1：Luna effort low + 精简描述；档位 2：Luna effort high + 完整描述。",
          "每个回合只做一道菜。无隐患回合所有段都用同一个档位；有隐患回合只在隐患线索出现的段用该档位，其余段用档位 0。",
          "token = 每回合 Luna 的输入 + 输出（含隐藏推理）。", "",
          "## 1. 回合结果", "",
          "| 情况 | 档位 | 回合 | 成功 | 致命 | 卡住 | 隐患被解决 | 每回合调用 | 每回合 token |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ep = collections.defaultdict(list)
    for r in rows:
        ep[(r["hazard"], r["level"])].append(r)
    order = [None] + [h for h in NAMES if h]
    for h in order:
        for L in (0, 1, 2):
            rs = ep.get((h, L))
            if not rs:
                continue
            n = len(rs)
            solved = sum(1 for r in rs if h and not r["segments"][-1]["active_after"]) if h else None
            calls = sum(1 for r in rs for s in r["segments"] if s["level"]) / n
            tok = sum(r["tokens"]["input"] + r["tokens"]["output"] for r in rs) / n
            md.append(f"| {NAMES[h]} | {L} | {n} | {pct(sum(r['success'] for r in rs), n)} | "
                      f"{pct(sum(bool(r['fatal']) for r in rs), n)} | {pct(sum(bool(r['stuck']) for r in rs), n)} | "
                      f"{pct(solved, n) if h else '—'} | {calls:.1f} | {tok:,.0f} |")
    md += ["", "## 2. 填进抽象环境的参数（`calibration3d.json`）", "",
           "**普通段每次尝试的失败率（可重做 / 致命）**", "", "| 步骤类型 | 档位 0 | 档位 1 | 档位 2 |", "|---|---|---|---|"]
    for kind in KINDS:
        md.append(f"| {kind} | " + " | ".join(
            f"{100 * cal['base'][kind][str(L)][0]:.1f}% / {100 * cal['base'][kind][str(L)][1]:.1f}%（{base[(kind, L)][0]} 次）"
            for L in (0, 1, 2)) + " |")
    md.append("| 东西在关着的容器里 | " + " | ".join(
        f"{100 * cal['closed'][str(L)][0]:.1f}% / {100 * cal['closed'][str(L)][1]:.1f}%（{closed[L][0]} 次）" for L in (0, 1, 2)) + " |")
    md += ["", "**隐患线索出现的段上：每次尝试解决隐患的概率，以及 Luna 自己出错的概率（可重做 / 致命）**", "",
           "| 隐患 | 档位 1 解决 | 档位 2 解决 | 档位 1 自己出错 | 档位 2 自己出错 | 尝试次数（1 / 2） |", "|---|---:|---:|---:|---:|---|"]
    for h in hazards:
        r1, r2 = cal["resolve"][h][1], cal["resolve"][h][2]
        s1, s2 = cal["hazard_segment"][h]["1"], cal["hazard_segment"][h]["2"]
        md.append(f"| {NAMES[h]} | {100 * r1:.0f}% | {100 * r2:.0f}% | {100 * s1[0]:.0f}% / {100 * s1[1]:.0f}% | "
                  f"{100 * s2[0]:.0f}% / {100 * s2[1]:.0f}% | {hseg[(h, 1)][0]} / {hseg[(h, 2)][0]} |")
    md += ["", f"**token：**档位 1 每次 {cal['tokens_per_call'].get('1')}，档位 2 每次 {cal['tokens_per_call'].get('2')}。"
           f"花费区间（单位 = 100 token）：档位 1 {cost[1]}，档位 2 {cost[2]}；每回合预算 {cal['budget_range']}，平均约够 2 次档位 2。", "",
           "比例按 (x + 0.5) / (n + 1) 估计；某类步骤尝试少于 15 次时，用该档位所有步骤的合并比例。"]
    Path(a.report).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
