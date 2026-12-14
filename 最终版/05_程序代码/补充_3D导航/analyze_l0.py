"""Summarize level-0 measurements (l0.jsonl) into a Markdown report.

    python3 analyze_l0.py --data ../probe/l0.jsonl --out ../probe/档位0实测.md
"""

import argparse
from collections import defaultdict
import json
import statistics


def pct(v):
    return f"{100 * statistics.mean(v):.1f}%" if v else "—"


def table(title, rows, groups):
    lines = [f"### {title}", "", "| 分组 | 跳数 | 直线执行器到达 | 卡住 | 停在错误区域 | 最短路走法到达 | 直线平均动作数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, pred in groups:
        g = [h for h in rows if pred(h)]
        if not g:
            continue
        lines.append(f"| {label} | {len(g)} | {pct([h['straight']['arrived'] for h in g])} | "
                     f"{pct([h['straight']['stuck'] for h in g])} | "
                     f"{pct([not h['straight']['ended_in_target'] for h in g])} | "
                     f"{pct([h['astar']['arrived'] for h in g])} | "
                     f"{statistics.mean(h['straight']['steps'] for h in g):.1f} |")
    return lines + [""]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    houses = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    errors = [h for h in houses if "error" in h]
    houses = [h for h in houses if "error" not in h]
    hops = [x for h in houses for x in h["hops"]]
    decisions = [d for h in houses for d in h["decisions"]]
    lines = ["# 档位 0 实测：ProcTHOR 多房间导航（不调用 LLM）", "",
             f"{len(houses)} 套房子（至少 4 个房间、3 扇门），{len(hops)} 跳，{len(decisions)} 个决策点。"
             f"加载失败 {len(errors)} 套。", "",
             "每一跳单独测量：传送到这一跳的起点，朝向随机，然后只用底层动作走到相邻区域的路点。",
             "直线执行器 = 档位 0；最短路走法 = 沿可到达网格的最短路，作为规划完美时的参照。", "",
             "## 一、房子与路线", ""]
    med = lambda k: statistics.median(h[k] for h in houses)
    lines += [f"- 区域数中位数 {med('regions')}，其中门口区域中位数 {med('door_regions')}，路口（连 3 个以上区域）中位数 {med('junctions')}。",
              f"- 路线跳数：中位数 {med('route_hops')}，范围 {min(h['route_hops'] for h in houses)}–{max(h['route_hops'] for h in houses)}。",
              f"- 每套房子耗时中位数 {med('seconds')} 秒。", ""]
    # Whole route with independent hops: all hops must arrive.
    full_ok = [all(x["straight"]["arrived"] for x in h["hops"]) for h in houses]
    full_astar = [all(x["astar"]["arrived"] for x in h["hops"]) for h in houses]
    lines += ["## 二、整条路线", "",
              "| 指标 | 值 |", "|---|---:|",
              f"| 直线执行器：路线上每一跳都到达的房子 | {pct(full_ok)} |",
              f"| 最短路走法：路线上每一跳都到达的房子 | {pct(full_astar)} |",
              f"| 按直线方向选区域（贪心），能在图上走到目标的房子 | {pct([h['greedy_graph_success'] for h in houses])} |", ""]
    lines += ["## 三、每一跳的移动", ""]
    lines += table("全部", hops, [("全部", lambda h: True)])
    lines += table("按目标区域类型", hops, [("走向门口", lambda h: h["to_kind"] == "door"),
                                       ("走向房间内区域", lambda h: h["to_kind"] == "room")])
    lines += table("按直线路径上有没有障碍", hops, [("直线畅通", lambda h: h["clear_line"]),
                                           ("直线被挡（要绕）", lambda h: not h["clear_line"])])
    lines += table("按目标区域的空旷程度", hops, [("空旷（≥ 0.9）", lambda h: h["to_openness"] >= .9),
                                          ("一般（0.8–0.9）", lambda h: .8 <= h["to_openness"] < .9),
                                          ("狭窄或拥挤（< 0.8）", lambda h: h["to_openness"] < .8)])
    lines += table("按目标区域周围家具数", hops, [("0–2 件", lambda h: h["to_furniture"] <= 2),
                                          ("3–5 件", lambda h: 3 <= h["to_furniture"] <= 5),
                                          ("6 件以上", lambda h: h["to_furniture"] >= 6)])
    lines += table("按出发区域是否路口", hops, [("出发区域连 3 个以上区域", lambda h: h["from_degree"] >= 3),
                                         ("其他", lambda h: h["from_degree"] < 3)])
    lines += table("按距离", hops, [("< 1.5 米", lambda h: h["hop_distance"] < 1.5),
                                  ("1.5–2.5 米", lambda h: 1.5 <= h["hop_distance"] < 2.5),
                                  ("≥ 2.5 米", lambda h: h["hop_distance"] >= 2.5)])
    lines += ["## 四、决策点上选下一个区域", "",
              "贪心 = 选质心离目标最近（直线距离）的相邻区域；正确 = 它在一条最短路线上。", "",
              "| 分组 | 决策点 | 贪心选对 |", "|---|---:|---:|"]
    for label, pred in (("全部", lambda d: True), ("连 2 个区域（不是路口）", lambda d: d["degree"] <= 2),
                        ("连 3 个区域", lambda d: d["degree"] == 3), ("连 4 个以上区域", lambda d: d["degree"] >= 4),
                        ("在门口区域", lambda d: d["kind"] == "door"), ("在房间内区域", lambda d: d["kind"] == "room")):
        g = [d["greedy_correct"] for d in decisions if pred(d)]
        if g:
            lines.append(f"| {label} | {len(g)} | {pct(g)} |")
    text = "\n".join(lines) + "\n"
    open(args.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
