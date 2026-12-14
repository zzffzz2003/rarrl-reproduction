"""Summarize scheme-A hop planning (luna_hops.jsonl) against the level-0 baseline.

    python3 analyze_luna.py --data ../probe/luna_hops.jsonl --l0 ../probe/l0.jsonl --out ../probe/方案A_Luna实测.md
"""

import argparse
import json
import statistics


def pct(v):
    return f"{100 * statistics.mean(v):.1f}%" if v else "—"


def mean(v, f="{:.0f}"):
    return f.format(statistics.mean(v)) if v else "—"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--l0", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    l0 = {}
    for h in (json.loads(l) for l in open(args.l0, encoding="utf-8") if l.strip()):
        for j, x in enumerate(h.get("hops", [])):
            l0[(h["house"], j)] = x
    same = [r["level0"]["arrived"] == l0[(r["house"], r["hop"])]["straight"]["arrived"]
            for r in rows if (r["house"], r["hop"]) in l0]
    groups = (("直线被挡", [r for r in rows if not r["clear_line"]]),
              ("直线畅通（抽样）", [r for r in rows if r["clear_line"]]))
    lines = ["# 方案 A 实测：Luna 规划每一跳（有平面图）", "",
             f"共 {len(rows)} 跳。每一跳从同一起点、同一朝向，用三个档位各走一次。",
             f"档位 0 与第一次实测（`l0.jsonl`）逐跳一致：{sum(same)}/{len(same)}。", "",
             "## 一、到达率", "",
             "| 跳的类型 | 跳数 | 档位 0 | 档位 1（effort none） | 档位 2（effort low） |",
             "|---|---:|---:|---:|---:|"]
    for name, g in groups:
        lines.append(f"| {name} | {len(g)} | {pct([r['level0']['arrived'] for r in g])} | "
                     f"{pct([r['level1']['arrived'] for r in g])} | {pct([r['level2']['arrived'] for r in g])} |")
    lines += ["", "## 二、推理效果 η（失败率下降的比例）", "",
              "η = 1 − 该档失败率 / 档位 0 失败率。", "",
              "| 跳的类型 | 档位 0 失败率 | 档位 1 失败率 | η₁ | 档位 2 失败率 | η₂ |", "|---|---:|---:|---:|---:|---:|"]
    eta = {}
    for name, g in groups:
        f0 = 1 - statistics.mean(r["level0"]["arrived"] for r in g) if g else 0
        f1 = 1 - statistics.mean(r["level1"]["arrived"] for r in g) if g else 0
        f2 = 1 - statistics.mean(r["level2"]["arrived"] for r in g) if g else 0
        e1 = 1 - f1 / f0 if f0 else float("nan")
        e2 = 1 - f2 / f0 if f0 else float("nan")
        eta[name] = (e1, e2)
        lines.append(f"| {name} | {100 * f0:.1f}% | {100 * f1:.1f}% | {e1:.2f} | {100 * f2:.1f}% | {e2:.2f} |")
    blocked = groups[0][1]
    lines += ["", "## 三、被挡的跳：配对比较", "", "| 比较 | 前者成功、后者失败 | 前者失败、后者成功 | 相同 |", "|---|---:|---:|---:|"]
    for a, b in (("level1", "level0"), ("level2", "level0"), ("level2", "level1")):
        x = [(r[a]["arrived"], r[b]["arrived"]) for r in blocked]
        lines.append(f"| {a} 对 {b} | {sum(p and not q for p, q in x)} | {sum(q and not p for p, q in x)} | "
                     f"{sum(p == q for p, q in x)} |")
    lines += ["", "## 四、Luna 给出的路线", "",
              "| 跳的类型 | 档位 | 格式有效 | 路点都在空地上 | 每一段直线都畅通 | 平均路点数 |",
              "|---|---|---:|---:|---:|---:|"]
    for name, g in groups:
        for lv in ("level1", "level2"):
            p = [r[lv]["plan"] for r in g]
            lines.append(f"| {name} | {lv} | {pct([x['valid'] for x in p])} | {pct([x['cells_free'] for x in p])} | "
                         f"{pct([x['segments_clear'] for x in p])} | {mean([x['waypoints'] for x in p], '{:.1f}')} |")
    lines += ["", "按路线是否全程畅通分组（被挡的跳）：", "", "| 档位 | 路线全程畅通时到达 | 路线有一段穿过障碍时到达 |", "|---|---:|---:|"]
    for lv in ("level1", "level2"):
        ok = [r[lv]["arrived"] for r in blocked if r[lv]["plan"]["segments_clear"]]
        bad = [r[lv]["arrived"] for r in blocked if not r[lv]["plan"]["segments_clear"]]
        lines.append(f"| {lv} | {pct(ok)}（{len(ok)} 跳） | {pct(bad)}（{len(bad)} 跳） |")
    lines += ["", "## 五、花费", "", "| 档位 | 调用状态正常 | 输入 token | 输出 token | 其中推理 token | 秒（均值） | 秒（P95） |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for lv in ("level1", "level2"):
        cs = [r[lv]["call"] for r in rows]
        secs = sorted(c.get("seconds", 0) for c in cs)
        lines.append(f"| {lv} | {pct([c['status'] == 'ok' for c in cs])} | {mean([c['input_tokens'] for c in cs])} | "
                     f"{mean([c['output_tokens'] for c in cs])} | {mean([c['reasoning_tokens'] for c in cs])} | "
                     f"{mean(secs, '{:.1f}')} | {secs[int(.95 * (len(secs) - 1))]:.1f} |")
    lines += ["", "## 六、执行步数（到达的跳）", "", "| 跳的类型 | 档位 0 | 档位 1 | 档位 2 |", "|---|---:|---:|---:|"]
    for name, g in groups:
        lines.append(f"| {name} | " + " | ".join(
            mean([r[lv]["steps"] for r in g if r[lv]["arrived"]], "{:.1f}") for lv in ("level0", "level1", "level2")) + " |")
    text = "\n".join(lines) + "\n"
    open(args.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
