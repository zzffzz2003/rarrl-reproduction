"""Summarize C1b: instance-level grounding and multi-step planning, per reasoning effort.

    python c1b_summarize.py --c1b ../c1b_results
"""

import argparse
import json
import statistics
from pathlib import Path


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
    total = [c["input_tokens"] + c["output_tokens"] for c in calls]
    return (f"{statistics.mean(secs):.1f} / {q95(secs):.1f}", f"{statistics.mean(total):.0f}",
            f"{statistics.mean(c['reasoning_tokens'] for c in calls):.0f}",
            str(sum(c["status"] != "ok" for c in calls)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1b", type=Path, required=True)
    args = parser.parse_args()
    lines = ["# C1b summary", ""]

    rows = read(args.c1b / "instance.jsonl")
    episodes = read(args.c1b / "instance_episodes.jsonl")
    if rows:
        efforts = list(rows[0]["configs"])
        for kind in ("pick", "place"):
            group = [r for r in rows if r["kind"] == kind]
            ambiguous = [r for r in group if r["same_type"] > 1]
            lines += [f"## Instance grounding: {kind} ({len(group)} decisions; {len(ambiguous)} with several "
                      f"same-type candidates; mean {statistics.mean(r['candidates'] for r in group):.0f} candidates)", "",
                      "| setting | type correct | instance correct | instance correct when ambiguous | seconds mean / p95 | tokens | reasoning tokens | failed calls |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|",
                      f"| executor | {pct([r['executor']['type_ok'] for r in group])} | "
                      f"{pct([r['executor']['instance_ok'] for r in group])} | "
                      f"{pct([r['executor']['instance_ok'] for r in ambiguous])} | — | 0 | 0 | — |"]
            for e in efforts:
                s, t, rt, f = usage([r["configs"][e]["call"] for r in group])
                lines.append(f"| {e} | {pct([r['configs'][e]['type_ok'] for r in group])} | "
                             f"{pct([r['configs'][e]['instance_ok'] for r in group])} | "
                             f"{pct([r['configs'][e]['instance_ok'] for r in ambiguous])} | {s} | {t} | {rt} | {f} |")
            lines.append("")
        if episodes:
            picked = [e for e in episodes if "picked" in e]
            placed = [e for e in picked if e.get("picked")]
            lines += ["## Executor v2 physics (ground-truth instances)", "",
                      f"- picked: {sum(e['picked'] for e in picked)}/{len(picked)}",
                      f"- placed: {sum(e.get('placed', False) for e in placed)}/{len(placed)}",
                      f"- goal met: {sum(e.get('goal_met', False) for e in placed)}/{len(placed)}", ""]

    plans = read(args.c1b / "plan.jsonl")
    if plans:
        settings = list(plans[0]["configs"])
        kinds = sorted({p["task_type"] for p in plans})
        lines += [f"## Multi-step planning ({len(plans)} tasks)", "",
                  "Plan correct = right target, right processing, right final receptacle (symbolic). "
                  "Executed = the plan, run in AI2-THOR from a fresh reset, achieves the goal.", "",
                  "| setting | plan correct | executed | " + " | ".join(f"{k.split('_')[1]} plan / exec" for k in kinds)
                  + " | seconds mean / p95 | tokens | reasoning tokens | failed calls |",
                  "|---|---:|---:|" + "---:|" * len(kinds) + "---:|---:|---:|---:|"]
        for name in settings:
            per_kind = []
            for k in kinds:
                g = [p["configs"][name] for p in plans if p["task_type"] == k]
                per_kind.append(f"{pct([c['plan_ok'] for c in g])} / {pct([c['executed_ok'] for c in g])}")
            s, t, rt, f = usage([p["configs"][name].get("call") for p in plans])
            lines.append(f"| {name} | {pct([p['configs'][name]['plan_ok'] for p in plans])} | "
                         f"{pct([p['configs'][name]['executed_ok'] for p in plans])} | " + " | ".join(per_kind)
                         + f" | {s} | {t} | {rt} | {f} |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (args.c1b / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
