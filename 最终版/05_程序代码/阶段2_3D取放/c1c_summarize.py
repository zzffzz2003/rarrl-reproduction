"""Summarize C1c (spatial references, implicit requirements, composite ALFRED tasks).

    python c1c_summarize.py --c1c ../c1c_results
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

# Same keyword lists as c1b_calibrate.PROCESS_WORDS (copied to avoid importing AI2-THOR).
PROCESS_WORDS = {
    "heat": {"heat", "heated", "warm", "warmed", "hot", "microwave", "cook", "cooked"},
    "cool": {"cool", "cooled", "cold", "chill", "chilled", "fridge", "refrigerator", "freeze"},
    "clean": {"clean", "cleaned", "wash", "washed", "rinse", "rinsed", "sink"},
}


def read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(v):
    return f"{100 * statistics.mean(v):.1f}%" if v else "—"


def q95(values):
    values = sorted(values)
    return values[min(len(values) - 1, int(0.95 * len(values)))] if values else 0


def usage(calls):
    calls = [c for c in calls if c]
    if not calls:
        return "—", "—", "—", "—"
    secs = [c.get("seconds", 0) for c in calls]
    return (f"{statistics.mean(secs):.1f} / {q95(secs):.1f}",
            f"{statistics.mean(c['input_tokens'] + c['output_tokens'] for c in calls):.0f}",
            f"{statistics.mean(c['reasoning_tokens'] for c in calls):.0f}",
            str(sum(c["status"] != "ok" for c in calls)))


def plan_table(rows, title, groups):
    settings = list(rows[0]["configs"])
    head = " | ".join(f"{g} plan / exec (n={sum(1 for r in rows if key(r) == g)})" for g, key in groups)
    lines = [f"## {title} ({len(rows)} tasks)", "",
             f"| setting | plan correct | executed | {head} | seconds mean / p95 | tokens | reasoning tokens | failed calls |",
             "|---|---:|---:|" + "---:|" * len(groups) + "---:|---:|---:|---:|"]
    for name in settings:
        cells = []
        for g, key in groups:
            sub = [r["configs"][name] for r in rows if key(r) == g]
            cells.append(f"{pct([c['plan_ok'] for c in sub])} / {pct([c['executed_ok'] for c in sub])}")
        s, t, rt, f = usage([r["configs"][name].get("call") for r in rows])
        lines.append(f"| {name} | {pct([r['configs'][name]['plan_ok'] for r in rows])} | "
                     f"{pct([r['configs'][name]['executed_ok'] for r in rows])} | " + " | ".join(cells)
                     + f" | {s} | {t} | {rt} | {f} |")
    return lines + [""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1c", type=Path, required=True)
    args = parser.parse_args()
    lines = ["# C1c summary", ""]

    spatial = read(args.c1c / "spatial.jsonl")
    if spatial:
        efforts = list(spatial[0]["configs"])
        relations = lambda r: ("closest" if r["relation"].startswith("closest") else
                               "farthest" if r["relation"].startswith("farthest") else "height")
        lines += [f"## Spatial references ({len(spatial)} questions; mean {statistics.mean(r['same_type'] for r in spatial):.1f} "
                  f"same-type candidates; {Counter(r['kind'] for r in spatial)})", "",
                  "| setting | correct | closest | farthest | highest / lowest | seconds mean / p95 | tokens | reasoning tokens | failed calls |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                  f"| executor | {pct([r['executor_ok'] for r in spatial])} | "
                  + " | ".join(pct([r["executor_ok"] for r in spatial if relations(r) == g]) for g in ("closest", "farthest", "height"))
                  + " | — | 0 | 0 | — |"]
        for e in efforts:
            s, t, rt, f = usage([r["configs"][e]["call"] for r in spatial])
            lines.append(f"| {e} | {pct([r['configs'][e]['ok'] for r in spatial])} | "
                         + " | ".join(pct([r["configs"][e]["ok"] for r in spatial if relations(r) == g])
                                      for g in ("closest", "farthest", "height"))
                         + f" | {s} | {t} | {rt} | {f} |")
        lines.append("")

    implicit = read(args.c1c / "implicit.jsonl")
    if implicit:
        keywords = set().union(*PROCESS_WORDS.values())
        cue_known = lambda r: ("cue in executor keywords" if any(w in keywords for w in
                               r["instruction"].lower().replace("-", " ").split()) else "cue not in keywords")
        short = lambda r: r["task_type"].split("_")[1]
        lines += plan_table(implicit, "Implicit requirements",
                            [(g, cue_known) for g in ("cue in executor keywords", "cue not in keywords")]
                            + [(k, short) for k in ("heat", "cool", "clean")])

    composite = read(args.c1c / "composite.jsonl")
    if composite:
        kinds = sorted({r["task_type"] for r in composite})
        lines += plan_table(composite, "Composite ALFRED tasks", [(k, lambda r: r["task_type"]) for k in kinds])

    for part in ("implicit", "composite"):
        skipped = read(args.c1c / f"{part}_skipped.jsonl")
        if skipped:
            missing = Counter(m for s in skipped for m in s["missing"])
            lines += [f"Skipped in {part}: {len(skipped)} tasks ({Counter(s['type'] for s in skipped)}); "
                      f"most often missing types: {missing.most_common(8)}", ""]
    text = "\n".join(lines) + "\n"
    (args.c1c / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
