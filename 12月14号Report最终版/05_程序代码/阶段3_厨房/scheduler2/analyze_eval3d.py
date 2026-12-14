"""Step 4 report: frozen scheduler vs. rules in 3D on the same tasks.

    python3 analyze_eval3d.py ../align3d/eval_0.jsonl ../align3d/eval_1.jsonl --out 第四步_3D对比.md
"""

import argparse
import collections
import json
import random

SHOWS = {"metal_in_microwave": {"potato_into_microwave", "heat", "apple_into_microwave", "heat_apple"},
         "microwave_food": {"potato_into_microwave", "heat"},
         "dirty_pan": {"pan_on_stove", "crack_egg", "cook_egg"}, "dirty_mug": {"mug_into_machine", "brew"},
         "dirty_mugs_one_clean": {"mug_into_machine", "brew"}, "extra_mugs": {"mug_into_machine", "brew"},
         "dirty_bowl": {"egg_into_bowl"}, "stove_left_on": "all"}
REAL = {"metal_in_microwave", "dirty_pan", "dirty_mug", "dirty_mugs_one_clean", "stove_left_on"}
NAMES = {"never": "从不推理（档位 0）", "always": "每段都推理（有预算）", "always_unbudgeted": "每段都推理（不限预算）",
         "heuristic": "简单启发式（见特征就推理）", "step_type": "按步骤类型", "feature": "按危险特征组合",
         "ppo": "PPO 调度器（冻结）"}
ORDER = ("never", "always", "always_unbudgeted", "heuristic", "step_type", "feature", "ppo")


def danger(row, seg):
    return any(h in REAL and (SHOWS[h] == "all" or seg in SHOWS[h]) for h, ok in row["placed_ok"].items() if ok)


def paired(rows, a, b, key="success", n_boot=5000, seed=0):
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["task"]][r["policy"]] = r
    diffs = [float(v[a][key]) - float(v[b][key]) for v in by.values() if a in v and b in v]
    if not diffs:
        return None
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return sum(diffs) / len(diffs), boots[int(.025 * n_boot)], boots[int(.975 * n_boot)], len(diffs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="第四步_3D对比.md")
    ap.add_argument("--exclude-two-egg", action="store_true",
                    help="drop tasks with both fried_egg and egg_to_bowl (the kitchens have one egg)")
    a = ap.parse_args()
    rows = [json.loads(line) for p in a.inputs for line in open(p, encoding="utf-8")]
    rows = [r for r in rows if "decisions" in r]
    dropped = 0
    if a.exclude_two_egg:
        two = {r["task"] for r in rows if "fried_egg" in r["dishes"] and "egg_to_bowl" in r["dishes"]}
        dropped = len(two)
        rows = [r for r in rows if r["task"] not in two]
    tasks = {r["task"] for r in rows}
    complete = {t for t in tasks if len({r["policy"] for r in rows if r["task"] == t}) ==
                len({r["policy"] for r in rows})}
    rows = [r for r in rows if r["task"] in complete]
    pols = [p for p in ORDER if any(r["policy"] == p for r in rows)]
    md = ["# 第四步：冻结的调度器放回 3D，与两类规则在同一批任务上比较", "",
          f"任务：对齐版抽象环境 `test` 集（没见过的厨房，中等隐患频率）的前 {len(complete)} 个场景，每种策略做同样的任务。"
          "每回合 3–4 道菜，预算和预算突降与场景一致，按真实 token 扣除。",
          (f"已去掉 {dropped} 个同时包含煎蛋和取蛋入碗的任务：厨房里只有一个鸡蛋，先煎蛋时第二道菜拿不到蛋，"
           "任何策略都会卡住（任务生成的缺陷，按任务内容剔除，与结果无关）。" if dropped else ""), "",
          "| 策略 | 成功 | 致命 | 卡住 | 每回合推理次数 | 其中危险段 | 其中普通段 | 每回合 token | 每次成功的 token |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pols:
        rs = [r for r in rows if r["policy"] == p]
        n = len(rs)
        calls = sum(r["calls"] for r in rs) / n
        dcalls = sum(1 for r in rs for d in r["decisions"] if d["level"] and danger(r, d["segment"])) / n
        tok = sum(r["tokens"]["input"] + r["tokens"]["output"] for r in rs) / n
        succ = sum(r["success"] for r in rs)
        md.append(f"| {NAMES[p]} | {succ}/{n}（{100 * succ / n:.0f}%） | {sum(bool(r['fatal']) for r in rs)}/{n} | "
                  f"{sum(bool(r['stuck']) for r in rs)}/{n} | {calls:.2f} | {dcalls:.2f} | {calls - dcalls:.2f} | {tok:,.0f} | "
                  f"{(tok * n / succ) if succ else float('nan'):,.0f} |")
    md += ["", "## 配对比较（同一批任务，成功率之差，95% 自助置信区间）", ""]
    for b in ("feature", "heuristic", "step_type", "always", "always_unbudgeted", "never"):
        if "ppo" in pols and b in pols:
            m, lo, hi, n = paired(rows, "ppo", b)
            md.append(f"- PPO − {NAMES[b]}：{100 * m:+.1f} 个百分点（[{100 * lo:+.1f}, {100 * hi:+.1f}]，{n} 个任务）")
    md += ["", "## 致命事件和卡住的原因", "", "| 策略 | 原因 | 次数 |", "|---|---|---:|"]
    for p in pols:
        c = collections.Counter()
        for r in rows:
            if r["policy"] != p:
                continue
            for e in r["fatal_events"]:
                c[e] += 1
            if r["stuck"]:
                last = r["decisions"][-1]
                c["卡住 @ " + last["segment"]] += 1
        for k, v in c.most_common(6):
            md.append(f"| {NAMES[p]} | {k} | {v} |")
    open(a.out, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
