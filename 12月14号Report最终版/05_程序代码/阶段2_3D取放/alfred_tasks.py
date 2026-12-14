"""Load ALFRED task definitions (instruction, scene, target types, initial object poses).

Only the task definitions are used; ALFRED's expert action sequences are not replayed, so the
newer AI2-THOR 5.0.0 can host the tasks. Layout: <root>/<split>/<task>/<trial>/traj_data.json.
The expert's coordinates identify which instance was picked up and where it was put
(ALFRED stores [x, x, z, z, y, y] in quarter-metre units).
"""

import glob
import json
import os

SIMPLE = ("pick_and_place_simple",)
MULTISTEP = ("pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep",
             "pick_clean_then_place_in_recep", "look_at_obj_in_light")
COMPOSITE = ("pick_two_obj_and_place", "pick_and_place_with_movable_recep")
APPLIANCE = {"pick_heat_then_place_in_recep": ["Microwave"], "pick_cool_then_place_in_recep": ["Fridge"],
             "pick_clean_then_place_in_recep": ["SinkBasin", "Faucet"]}


def _xyz(coordinates):
    c = coordinates[1]
    return (c[0] * 0.25, c[4] * 0.25, c[2] * 0.25)


def load_tasks(root, splits=("valid_seen", "valid_unseen"), task_types=SIMPLE, sliced=False):
    tasks = []
    for split in splits:
        for path in sorted(glob.glob(os.path.join(root, split, "*", "*", "traj_data.json"))):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if data["task_type"] not in task_types:
                continue
            params = data["pddl_params"]
            if params.get("object_sliced") and not sliced:
                continue
            annotation = data["turk_annotations"]["anns"][0]  # one instruction per trajectory
            plan = [h["planner_action"] for h in data["plan"]["high_pddl"]]
            picks = [a for a in plan if a["action"] == "PickupObject" and a.get("coordinateObjectId")
                     and a["coordinateObjectId"][0] == params["object_target"]]
            puts = [a for a in plan if a["action"] == "PutObject" and a.get("coordinateReceptacleObjectId")]
            toggle = params.get("toggle_target") or ""
            mrecep = params.get("mrecep_target") or ""
            receptacle = params.get("parent_target") or ""
            tasks.append({
                "id": f"{split}/{data['task_id']}",
                "split": split,
                "scene": data["scene"]["floor_plan"],
                "task_type": data["task_type"],
                "target": params["object_target"],
                "receptacle": receptacle,
                "toggle": toggle,
                "mrecep": mrecep,
                "instruction": annotation["task_desc"].strip(),
                "steps": [s.strip() for s in annotation["high_descs"]],
                "object_poses": data["scene"]["object_poses"],
                "object_toggles": data["scene"].get("object_toggles") or [],
                "target_xyz": _xyz(picks[0]["coordinateObjectId"]) if picks else None,
                "receptacle_xyz": _xyz(puts[-1]["coordinateReceptacleObjectId"]) if puts and receptacle else None,
                "requires": [params["object_target"], receptacle, toggle, mrecep,
                             *APPLIANCE.get(data["task_type"], [])],
            })
    return tasks
