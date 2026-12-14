"""Item 10: 3D tasks with a NEW dish (never used in training) plus two known dishes, unseen kitchens.

    set SCHED_SIM=breakfast3d&& set SCHED_HAZARD=medium&& python -B make_tasks_newdish.py ../align3d/cues_new.jsonl runs3d/tasks_newdish.json

Hazards follow breakfast3d's medium generator. The new dishes count as the known dish with the same
hazards for placement: heat_apple uses the microwave like heat_potato (fork); tomato_plate allows only
the stove hazard. With heat_apple in a task the apple decoy (microwave_food) is never placed.
"""

import json
import sys

import numpy as np

import breakfast3d as B

ALIAS = {"heat_apple": "heat_potato"}
EGG_PAIR = {"fried_egg", "egg_to_bowl"}


def main(cues_path, out_path, per_dish=15):
    ok = {}
    for line in open(cues_path, encoding="utf-8"):
        r = json.loads(line)
        if r["tag"] == "clean_summary" and r["success"]:
            ok.setdefault(r["dish"], set()).add(r["scene"])
    tasks = []
    for j, new in enumerate(("heat_apple", "tomato_plate")):
        kitchens = [k for k in B.TEST_KITCHENS if k in ok.get(new, set())]
        print(new, "usable unseen kitchens:", kitchens)
        for i in range(per_dish):
            seed = 79_000_000 + j * 10_000 + i
            rng = np.random.default_rng(seed)
            k = kitchens[i % len(kitchens)]
            known = [d for d in B.dishes_of(k)]
            while True:
                pick = [str(d) for d in rng.choice(known, 2, replace=False)]
                if not EGG_PAIR <= set(pick):
                    break
            dishes = [new] + pick
            rng.shuffle(dishes)
            alias = tuple(ALIAS.get(d, d) for d in dishes)
            placed = [h for h in B.place(rng, alias) if not (new == "heat_apple" and h == "microwave_food")]
            budget = int(rng.integers(B.BUDGET_RANGE[0], B.BUDGET_RANGE[1] + 1))
            shock = int(rng.integers(B.SHOCK_STEPS[0], B.SHOCK_STEPS[1] + 1)) if rng.random() < B.SHOCK_PROB else -1
            tasks.append({"seed": seed, "kitchen": k, "dishes": dishes, "spares": [0] * 3, "initial_resource": budget,
                          "shock_step": shock, "hazards": True, "placed": sorted(placed), "new_dish": new})
    json.dump({"hazard_level": B.HAZARD_LEVEL, "reserve": list(B.RESERVE), "cost_ranges": B.COST_RANGES,
               "tasks": tasks}, open(out_path, "w"), indent=1)
    print(len(tasks), "tasks; e.g.", tasks[0], tasks[-1], sep="\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
