"""C1 calibration: what reasoning buys and costs at real 3D decision points.

For each ALFRED pick-and-place task that AI2-THOR 5.0.0 can host, at both grounding decisions
(which object to pick, which receptacle to use) record:
  * whether the weak executor's keyword grounding picks the right type (no reasoning),
  * whether gpt-6-luna does, under several reasoning configurations, with latency and tokens,
  * whether the physical actions succeed once the right object is chosen.

    source ~/.openai_env && python c1_calibrate.py --alfred ~/alfred/json_2.1.0 --out ~/c1 --limit 40
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from alfred_tasks import load_tasks
from env3d import Thor
from reasoner import reason

CONFIGS = {  # name: (level, planner effort, verifier effort)
    "plan_none": (1, "none", None),
    "plan_low": (1, "low", None),
    "plan_medium": (1, "medium", None),
    "plan_low_verify_low": (2, "low", "low"),
}


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def decide(thor, task, kind, out):
    candidates = thor.candidates(kind)
    wanted = task["target"] if kind == "pick" else task["receptacle"]
    correct = {i for i, c in enumerate(candidates) if c["type"] == wanted}
    executor = thor.executor_choice(task["instruction"], candidates, kind)
    row = {"task": task["id"], "kind": kind, "wanted": wanted, "candidates": len(candidates),
           "executor_type": candidates[executor]["type"], "executor_correct": executor in correct,
           "configs": {}}
    for name, (level, plan_effort, verify_effort) in CONFIGS.items():
        choice, calls = reason(level, task["instruction"], candidates, kind, executor,
                               plan_effort=plan_effort, verify_effort=verify_effort or "low")
        row["configs"][name] = {"choice_type": candidates[choice]["type"], "correct": choice in correct,
                                "calls": calls}
    out.write(json.dumps(row) + "\n")
    out.flush()
    nearest = min(correct, key=lambda i: candidates[i]["distance"]) if correct else None
    return row, (candidates[nearest]["id"] if nearest is not None else None)


def summarize(rows, path):
    lines = ["# C1 results", ""]
    for kind in ("pick", "place"):
        group = [r for r in rows if r["kind"] == kind]
        if not group:
            continue
        lines += [f"## {kind} ({len(group)} decisions, mean {statistics.mean(r['candidates'] for r in group):.0f} candidates)", "",
                  "| setting | correct | calls/decision | seconds mean / median / p95 | output tokens mean / p95 | reasoning tokens mean | input tokens mean | failed calls |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|",
                  f"| executor only | {sum(r['executor_correct'] for r in group) / len(group):.1%} | 0 | — | — | — | — | — |"]
        for name in CONFIGS:
            results = [r["configs"][name] for r in group]
            calls = [c for res in results for c in res["calls"]]
            per_decision = [sum(c.get("seconds", 0) for c in res["calls"]) for res in results]
            out_tokens = [sum(c["output_tokens"] for c in res["calls"]) for res in results]
            failed = sum(c["status"] != "ok" for c in calls)
            lines.append(
                f"| {name} | {sum(r['correct'] for r in results) / len(results):.1%} | {len(calls) / len(results):.1f} | "
                f"{statistics.mean(per_decision):.2f} / {statistics.median(per_decision):.2f} / {pct(per_decision, .95):.2f} | "
                f"{statistics.mean(out_tokens):.0f} / {pct(out_tokens, .95)} | "
                f"{statistics.mean(sum(c['reasoning_tokens'] for c in res['calls']) for res in results):.0f} | "
                f"{statistics.mean(sum(c['input_tokens'] for c in res['calls']) for res in results):.0f} | {failed} |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfred", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=40, help="number of hostable tasks to run")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args.alfred)
    random.Random(args.seed).shuffle(tasks)
    thor = Thor()
    rows, episodes = [], []
    with open(args.out / "decisions.jsonl", "w", encoding="utf-8") as out:
        for task in tasks:
            if sum(not e.get("skipped") for e in episodes) >= args.limit:
                break
            start = time.time()
            info = thor.reset(task)
            episode = {"task": task["id"], "scene": task["scene"], "target": task["target"],
                       "receptacle": task["receptacle"], "instruction": task["instruction"], **info}
            if not info["solvable"]:
                episode["skipped"] = True
                episodes.append(episode)
                continue
            row, target_id = decide(thor, task, "pick", out)
            rows.append(row)
            reached, _ = thor.go_to(target_id)
            picked, error = thor.pick(target_id) if reached else (False, "unreachable")
            episode.update(reach_target=reached, picked=picked, pick_error=error[:100])
            if picked:
                row, receptacle_id = decide(thor, task, "place", out)
                rows.append(row)
                reached, _ = thor.go_to(receptacle_id)
                placed, error = thor.place(receptacle_id) if reached else (False, "unreachable")
                episode.update(reach_receptacle=reached, placed=placed, place_error=error[:100],
                               goal_met=thor.goal_met(task))
            episode["seconds"] = round(time.time() - start, 1)
            episodes.append(episode)
            print(json.dumps({k: episode.get(k) for k in ("task", "layout", "names_matched", "poses", "restored",
                                                         "picked", "placed", "goal_met", "seconds")}), flush=True)
    thor.stop()
    with open(args.out / "episodes.jsonl", "w", encoding="utf-8") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")
    summarize(rows, args.out / "summary.md")


if __name__ == "__main__":
    main()
