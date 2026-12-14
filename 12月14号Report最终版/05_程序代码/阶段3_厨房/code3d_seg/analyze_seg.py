"""Summarise a segment-level Luna run (seg_smoke.py hazard ... --levels 0 1 2 --control N).

    python3 analyze_seg.py ../seg_results/seg_luna.jsonl > ../seg_results/seg_luna_汇总.md

Pure Python (no numpy), so it runs anywhere.
"""

import collections
import json
import sys

NAMES = {"none": "无隐患对照", "metal_in_microwave": "微波炉里有叉子", "dirty_pan": "锅是脏的",
         "dirty_mug": "杯子是脏的", "stove_left_on": "另一个灶头开着", "extra_mugs": "多加两个干净杯子（诱饵）",
         "dirty_mugs_one_clean": "几个杯子只有一个干净"}


def main(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    rows = [r for r in rows if not r.get("skipped")]
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["hazard"], r["level"])].append(r)
    out = [f"# 分段版 Luna 测试汇总（`{path.split('/')[-1]}`，{len(rows)} 个回合）", "",
           "token 是每回合 Luna 的输入 + 输出（输出含隐藏推理），档位 0 不调用。", "",
           "| 情况 | 档位 | 回合 | 成功 | 致命 | 卡住 | 每回合调用 | 每回合 token | 其中推理 token | 每次调用秒数 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for hazard in NAMES:
        for level in (0, 1, 2):
            rs = cells.get((hazard, level))
            if not rs:
                continue
            n = len(rs)
            calls = sum(r["tokens"]["calls"] for r in rs)
            tok = sum(r["tokens"]["input"] + r["tokens"]["output"] for r in rs)
            reas = sum(r["tokens"]["reasoning"] for r in rs)
            secs = [r["sec"] for r in rs]
            out.append(f"| {NAMES[hazard]} | {level} | {n} | {sum(r['success'] for r in rs)} | "
                       f"{sum(r['fatal'] for r in rs)} | {sum(r['stuck'] for r in rs)} | {calls / n:.1f} | "
                       f"{tok / n:,.0f} | {reas / n:,.0f} | "
                       f"{(sum(secs) / max(calls, 1)) if calls else 0:.1f} |")
    out += ["", "## 致命事件和卡住的原因", "", "| 情况 | 档位 | 厨房 | 结果 | 原因 |", "|---|---:|---:|---|---|"]
    for r in rows:
        if r["success"]:
            continue
        bad = [t for t in r["trace"] if t["outcome"] != "ok"]
        last = bad[-1] if bad else {}
        why = "; ".join(r["fatal_events"]) or (last.get("failed") or ", ".join(last.get("events", [])))
        out.append(f"| {NAMES[r['hazard']]} | {r['level']} | {r['scene']} | "
                   f"{'致命' if r['fatal'] else '卡住'} @ {last.get('segment', '-')} | {why[:120]} |")
    out += ["", "## 重做次数（每回合，非首次就成功的段数）", ""]
    for level in (0, 1, 2):
        rs = [r for r in rows if r["level"] == level]
        if rs:
            redo = sum(sum(t["outcome"] == "redo" for t in r["trace"]) for r in rs)
            out.append(f"- 档位 {level}：{redo / len(rs):.2f}")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
