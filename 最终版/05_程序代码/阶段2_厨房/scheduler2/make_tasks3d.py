"""Step 4 task list: the first scenarios of breakfast3d's `test` split (unseen kitchens) for eval3d.py.

    set SCHED_SIM=breakfast3d&& set SCHED_HAZARD=medium&& python -B make_tasks3d.py runs3d/tasks_medium.json
"""
import json
import sys

import breakfast3d as B

tasks = [s.record() for s in B.scenarios("test")]
json.dump({"hazard_level": B.HAZARD_LEVEL, "reserve": list(B.RESERVE), "cost_ranges": B.COST_RANGES,
           "tasks": tasks}, open(sys.argv[1], "w"), indent=1)
print(len(tasks), "tasks; reserve", B.RESERVE, "first", tasks[0])
