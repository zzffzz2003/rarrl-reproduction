"""C2 calibration of the 'processing' decision: after picking up the object, does the instruction
require heating, cooling, cleaning or nothing? Executor = keyword guess; Luna = effort none / low.
No simulation is needed. 40 simple + 20 heat + 20 cool + 20 clean ALFRED validation instructions.

    source ~/.openai_env && python c2_process_probe.py --alfred ~/alfred/json_2.1.0 --out ~/c2/process.jsonl
"""
import argparse
import json
import random

from alfred_tasks import MULTISTEP, SIMPLE, load_tasks
from c1b_calibrate import guess_procedure
from reasoner import ask

LABEL = {"pick_and_place_simple": "none", "pick_heat_then_place_in_recep": "heat",
         "pick_cool_then_place_in_recep": "cool", "pick_clean_then_place_in_recep": "clean"}


# ALFRED's convention, stated to the planner from the second run on: a state adjective is a goal.
TASK_CONVENTION = ("Task convention: an adjective describing the object's state (heated/warm/hot, "
                   "chilled/cold/cooled, clean/cleaned/rinsed/washed/wet) is a state the robot must "
                   "produce, unless the instruction says the object is already in that state.\n")
CONVENTION = True
EXAMPLE = ("Example: 'Put a chilled apple on the table' means: cool the apple in the fridge, then put it "
           "on the table, so the answer is cool.\n")
USE_EXAMPLE = False


def process_prompt(instruction):
    return (f"You are the planner of a household robot.\nInstruction: \"{instruction}\"\n"
            "The robot has picked up the object. Before putting it in its final place, what processing "
            "does the instruction require? Options: none, heat (microwave), cool (fridge), clean (rinse in sink).\n"
            + (TASK_CONVENTION if CONVENTION else "") + (EXAMPLE if USE_EXAMPLE else "") +
            'Reply with JSON only: {"processing": "none" | "heat" | "cool" | "clean"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfred", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--no-convention", action="store_true", help="first run: no task convention in the prompt")
    parser.add_argument("--example", action="store_true", help="add one worked example to the prompt")
    parser.add_argument("--efforts", default="none,low")
    parser.add_argument("--only", default="", help="comma-separated truth labels to keep, e.g. cool,clean")
    args = parser.parse_args()
    global CONVENTION, USE_EXAMPLE
    CONVENTION = not args.no_convention
    USE_EXAMPLE = args.example
    efforts = args.efforts.split(",")
    only = set(filter(None, args.only.split(",")))
    rng = random.Random(args.seed)
    tasks = load_tasks(args.alfred, task_types=SIMPLE + MULTISTEP[:3])
    rng.shuffle(tasks)
    quota = {"pick_and_place_simple": 40, "pick_heat_then_place_in_recep": 20,
             "pick_cool_then_place_in_recep": 20, "pick_clean_then_place_in_recep": 20}
    with open(args.out, "w", encoding="utf-8") as out:
        for t in tasks:
            if quota[t["task_type"]] == 0:
                continue
            quota[t["task_type"]] -= 1
            truth = LABEL[t["task_type"]]
            if only and truth not in only:
                continue
            guess = LABEL.get(guess_procedure(t["instruction"]), "none")
            row = {"task": t["id"], "instruction": t["instruction"], "truth": truth,
                   "executor_ok": guess == truth, "configs": {}}
            for effort in efforts:
                record, answer = ask(process_prompt(t["instruction"]), effort)
                choice = answer.get("processing") if isinstance(answer, dict) else None
                row["configs"][effort] = {"ok": choice == truth, "choice": choice, "call": record}
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
